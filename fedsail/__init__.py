"""Core algorithms for input-aware subspace alignment in federated LoRA."""

from .core import (
    action_residual_penalty,
    aggregate_subspaces,
    projector_dice,
    spectral_message,
    symmetric_psd_sqrt,
)
from .moments import shrink_second_moment, uncentered_second_moment
from .selection import fixed_layer_mask, pooled_dice_snapshots

__all__ = [
    "action_residual_penalty", "aggregate_subspaces", "projector_dice",
    "spectral_message", "symmetric_psd_sqrt", "shrink_second_moment",
    "uncentered_second_moment", "fixed_layer_mask", "pooled_dice_snapshots",
]
