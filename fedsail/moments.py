"""Uncentered input moments, without dataset or calibration schedules."""
from __future__ import annotations

import math

import torch

from .core import _require_real_matrix, _working_dtype


@torch.no_grad()
def uncentered_second_moment(
    inputs: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    """Compute mean(h h^T) over caller-selected input positions, not covariance.

    ``inputs`` has shape (..., features). A boolean mask, when supplied, has
    shape inputs.shape[:-1]. For streaming data, combine batch moments with
    their valid-position counts before applying shrinkage.
    """
    if not isinstance(inputs, torch.Tensor) or not inputs.is_floating_point():
        raise TypeError("inputs must be a real floating-point tensor")
    if inputs.ndim < 2 or inputs.shape[-1] == 0:
        raise ValueError("inputs must have position and feature dimensions")
    flat = inputs.detach().reshape(-1, inputs.shape[-1])
    if mask is not None:
        if mask.shape != inputs.shape[:-1] or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean and match the input positions")
        if mask.device != inputs.device:
            raise ValueError("mask and inputs must share a device")
        flat = flat[mask.reshape(-1)]
    if len(flat) == 0 or not bool(torch.isfinite(flat).all()):
        raise ValueError("at least one finite input position is required")
    flat = flat.to(dtype=_working_dtype(flat))
    return (flat.mT @ flat) / len(flat)


@torch.no_grad()
def shrink_second_moment(moment: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """Return (1-gamma) S + gamma tr(S)/p I; gamma is caller-supplied."""
    _require_real_matrix("moment", moment)
    if moment.shape[0] != moment.shape[1]:
        raise ValueError("moment must be square")
    if not math.isfinite(float(shrinkage)) or not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be finite and in [0, 1]")
    moment = moment.to(dtype=_working_dtype(moment))
    moment = (moment + moment.mT) / 2
    identity = torch.eye(moment.shape[0], dtype=moment.dtype, device=moment.device)
    return (1 - shrinkage) * moment + shrinkage * moment.trace() / len(moment) * identity
