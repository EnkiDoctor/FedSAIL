"""Raw-Dice pooling and fixed layer selection used by the DDDT method.

Callers supply calibration directions and the snapshot window. This module
has no model, task, client-pair, threshold, or training-schedule presets.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch


@torch.no_grad()
def pooled_dice_snapshots(
    directions: torch.Tensor, client_pairs: Sequence[tuple[int, int]]
) -> torch.Tensor:
    """Mean rank-one Dice per snapshot/layer, with equal weight per cell.

    Shape: [snapshots, layers, clients, projections, token regimes, features].
    Directions must come from nonzero action spectra; a zero-energy action
    has no identified leading direction and must be rejected by the caller.
    Nonzero vectors are normalized here. Client pairs are explicit, unordered,
    distinct pairs; they need not cover every possible client combination.
    """
    if directions.ndim != 6 or any(d == 0 for d in directions.shape):
        raise ValueError("directions must have six nonempty dimensions")
    if not directions.is_floating_point() or not bool(torch.isfinite(directions).all()):
        raise ValueError("directions must be finite real floating point")
    if not client_pairs:
        raise ValueError("at least one client pair is required")
    seen = set()
    for left, right in client_pairs:
        if type(left) is not int or type(right) is not int:
            raise ValueError("client indices must be integers")
        if left == right or min(left, right) < 0 or max(left, right) >= directions.shape[2]:
            raise ValueError("invalid client pair")
        pair = tuple(sorted((left, right)))
        if pair in seen:
            raise ValueError("duplicate unordered client pair")
        seen.add(pair)
    vectors = directions if directions.dtype == torch.float64 else directions.float()
    norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    if bool((norms == 0).any()):
        raise ValueError("zero directions cannot define rank-one subspaces")
    vectors = vectors / norms
    cells = [
        (vectors[:, :, left] * vectors[:, :, right]).sum(dim=-1).square().clamp(0, 1)
        for left, right in client_pairs
    ]
    # Mean within each snapshot first; no chance adjustment or min(Q,V).
    return torch.stack(cells, dim=2).mean(dim=(2, 3, 4))


@torch.no_grad()
def fixed_layer_mask(
    snapshot_scores: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mask, temporal-median scores), using score >= threshold.

    Scores have shape [snapshots, layers]. The caller freezes this mask for
    subsequent communication. No contiguity rule, target count or fallback
    is imposed. An empty mask means no sharing, not a lowered threshold.
    """
    if snapshot_scores.ndim != 2 or any(d == 0 for d in snapshot_scores.shape):
        raise ValueError("scores must be a nonempty snapshot-by-layer matrix")
    if not snapshot_scores.is_floating_point() or not bool(torch.isfinite(snapshot_scores).all()):
        raise ValueError("scores must be finite real floating point")
    if bool(((snapshot_scores < 0) | (snapshot_scores > 1)).any()):
        raise ValueError("raw Dice scores must lie in [0, 1]")
    if not math.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    scores = snapshot_scores if snapshot_scores.dtype == torch.float64 else snapshot_scores.float()
    # quantile uses the midpoint for an even number of snapshots, as does
    # the ordinary statistical median; torch.median would take the lower one.
    medians = torch.quantile(scores, 0.5, dim=0)
    return (medians >= threshold).clone(), medians.clone()
