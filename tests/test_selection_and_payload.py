"""Synthetic selector and byte-accounting checks; no experimental presets."""
import pytest
import torch

from fedsail.selection import fixed_layer_mask, pooled_dice_snapshots
from fedsail.communication import (
    mask_delivery_bytes, parameter_exchange_bytes, spectral_exchange_bytes,
)


def test_pool_cells_then_median_snapshots():
    # Two snapshots with unequal projection-level similarities. The expected
    # pooling is a mean, not a minimum over projections.
    directions = torch.zeros(2, 1, 2, 2, 1, 3, dtype=torch.float64)
    directions[:, :, 0, :, :, 0] = 1
    directions[0, :, 1, 0, :, 0] = 1
    directions[0, :, 1, 1, :, 1] = 1
    directions[1, :, 1, :, :, 0] = 1
    scores = pooled_dice_snapshots(directions, [(0, 1)])
    torch.testing.assert_close(scores, torch.tensor([[0.5], [1.]], dtype=scores.dtype))
    mask, medians = fixed_layer_mask(scores, 0.73)
    torch.testing.assert_close(medians, torch.tensor([0.75], dtype=scores.dtype))
    assert mask.tolist() == [True]


def test_pair_and_token_regime_pooling_is_equal_weight():
    directions = torch.zeros(1, 1, 4, 1, 2, 3)
    directions[:, :, :, :, :, 0] = 1
    directions[:, :, 3, :, :, 0] = 0
    directions[:, :, 3, :, :, 1] = 1
    scores = pooled_dice_snapshots(directions, [(0, 1), (2, 3)])
    assert scores.item() == pytest.approx(0.5)


def test_mask_has_no_contiguity_fallback_or_fixed_count():
    scores = torch.tensor([[0.9, 0.1, 0.8], [0.9, 0.1, 0.8]])
    mask, _ = fixed_layer_mask(scores, 0.8)
    assert mask.tolist() == [True, False, True]
    empty, _ = fixed_layer_mask(scores, 1.)
    assert not empty.any()
    scores.zero_()
    assert mask.tolist() == [True, False, True]


@pytest.mark.parametrize("pairs", [[], [(0, 0)], [(0, 2)], [(0, 1), (1, 0)]])
def test_invalid_client_pairs_rejected(pairs):
    with pytest.raises(ValueError):
        pooled_dice_snapshots(torch.ones(1, 1, 2, 1, 1, 3), pairs)


def test_zero_directions_rejected():
    with pytest.raises(ValueError, match="zero directions"):
        pooled_dice_snapshots(torch.zeros(1, 1, 2, 1, 1, 3), [(0, 1)])


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        fixed_layer_mask(torch.ones(1, 3), threshold)


def test_payload_formulas_include_each_recipient():
    result = spectral_exchange_bytes(5, 3, 2, 3, 8, 2)
    assert result == {"upload": 292, "download": 360, "total": 652}
    assert mask_delivery_bytes(9, 3) == 6
    baseline = parameter_exchange_bytes(7, 2, 3, 8)
    assert baseline == {"upload": 112, "download": 168, "total": 280}
    assert spectral_exchange_bytes(5, 3, 0, 0, 8, 2)["total"] == 0


def test_invalid_payload_counts_rejected():
    with pytest.raises(ValueError):
        spectral_exchange_bytes(5, 6, 1, 1, 8, 2)
    with pytest.raises(ValueError):
        mask_delivery_bytes(9, -1)


def test_half_precision_selection_is_promoted():
    directions = torch.ones(1, 1, 2, 1, 1, 3, dtype=torch.float16)
    scores = pooled_dice_snapshots(directions, [(0, 1)])
    assert scores.dtype == torch.float32
    assert scores.item() == pytest.approx(1)
    mask, medians = fixed_layer_mask(torch.ones(1, 1, dtype=torch.float16), 1.)
    assert medians.dtype == torch.float32
    assert mask.tolist() == [True]
