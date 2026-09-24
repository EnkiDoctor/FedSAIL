"""Synthetic dense-oracle checks, without benchmark training settings."""
import pytest
import torch

from fedsail.core import (
    action_residual_penalty, aggregate_subspaces, projector_dice,
    spectral_message, symmetric_psd_sqrt,
)
from fedsail.moments import uncentered_second_moment, shrink_second_moment


def factors():
    a = torch.tensor([[1., 2., -1., 0., 3.], [0., 1., 2., -1., 1.],
                      [2., -1., 0., 1., 2.]], dtype=torch.float64)
    b = torch.tensor([[1., 2., 0.], [-1., 1., 2.], [3., 0., 1.],
                      [2., -1., 1.]], dtype=torch.float64)
    root = torch.diag(torch.tensor([1., 3., 2., 4., 1.], dtype=torch.float64))
    return a, b, root


@pytest.mark.parametrize("rank", [1, 3])
def test_compact_spectrum_matches_dense_action(rank):
    a, b, root = factors()
    scale = 1.7
    basis, values = spectral_message(a, b, root, rank, scale)
    action = scale * b @ a @ root
    _, singular, vh = torch.linalg.svd(action, full_matrices=False)
    oracle = vh[:rank].mT
    torch.testing.assert_close(values, singular[:rank].square())
    torch.testing.assert_close(basis @ basis.mT, oracle @ oracle.mT)
    torch.testing.assert_close(basis.mT @ basis, torch.eye(rank, dtype=basis.dtype))


def test_invertible_reparameterization_preserves_message():
    a, b, root = factors()
    transform = torch.tensor([[2., 1., 0.], [0., 3., 1.], [0., 0., 2.]], dtype=a.dtype)
    first, x = spectral_message(a, b, root, 1, 1.7)
    second, y = spectral_message(transform @ a, b @ torch.linalg.inv(transform), root, 1, 1.7)
    torch.testing.assert_close(first @ first.mT, second @ second.mT)
    torch.testing.assert_close(x, y)


def test_server_matches_dense_psd_consensus_and_sign_changes():
    a, b, root = factors()
    first = spectral_message(a, b, root, 1, 1.7)
    second = spectral_message(a.flip(1), b, root, 1, 1.7)
    eps = torch.finfo(a.dtype).eps
    messages, counts = [first, second], [3, 5]
    gram = sum(count / sum(counts) * (q * (v / (v.sum() + eps))) @ q.mT
               for (q, v), count in zip(messages, counts))
    _, eigenvectors = torch.linalg.eigh(gram)
    oracle = eigenvectors[:, -1:]
    actual = aggregate_subspaces(messages, counts, 1, eps)
    signs = aggregate_subspaces([(-q, v) for q, v in messages], counts, 1, eps)
    torch.testing.assert_close(actual @ actual.mT, oracle @ oracle.mT)
    torch.testing.assert_close(actual @ actual.mT, signs @ signs.mT)


def test_penalty_and_gradients_match_dense_residual():
    a, b, root = factors()
    basis, _ = spectral_message(a.flip(1), b, root, 1, 1.7)
    a.requires_grad_(); b.requires_grad_()
    actual = action_residual_penalty(a, b, root, basis, 1.7)
    projector = torch.eye(a.shape[1], dtype=a.dtype) - basis @ basis.mT
    expected = (1.7 * b @ a @ root @ projector).square().sum()
    torch.testing.assert_close(actual, expected)
    for x, y in zip(torch.autograd.grad(actual, (a, b)), torch.autograd.grad(expected, (a, b))):
        torch.testing.assert_close(x, y)


def test_messages_and_consensus_are_detached():
    a, b, root = factors()
    a.requires_grad_(); b.requires_grad_()
    message = spectral_message(a, b, root, 1, 1.7)
    assert all(not value.requires_grad for value in message)
    assert not aggregate_subspaces([message], [3], 1, torch.finfo(a.dtype).eps).requires_grad


def test_zero_action_does_not_become_meaningful_consensus():
    a, b, root = factors()
    message = spectral_message(a, torch.zeros_like(b), root, 1, 1.7)
    torch.testing.assert_close(message[1], torch.zeros_like(message[1]))
    with pytest.raises(ValueError, match="non-zero energy"):
        aggregate_subspaces([message], [3], 1, torch.finfo(a.dtype).eps)


def test_masked_moments_are_uncentered_and_detached():
    data = torch.tensor([[[1., 3.], [4., 2.], [100., 200.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    moment = uncentered_second_moment(data, mask)
    x = data[0, :2].detach()
    torch.testing.assert_close(moment, x.mT @ x / len(x))
    assert not moment.requires_grad
    assert not torch.allclose(moment, (x - x.mean(0)).mT @ (x - x.mean(0)) / len(x))
    shrunk = shrink_second_moment(moment, 0.23)
    torch.testing.assert_close(shrunk, 0.77 * moment + 0.23 * moment.trace() / len(moment) * torch.eye(len(moment)))
    root = symmetric_psd_sqrt(shrunk)
    torch.testing.assert_close(root @ root, shrunk)


def test_half_precision_is_promoted_for_linalg():
    a, b, root = (x.half() for x in factors())
    basis, values = spectral_message(a, b, root, 1, 1.7)
    assert basis.dtype == values.dtype == torch.float32


def test_dice_uses_projectors_not_signs():
    basis = torch.eye(5, dtype=torch.float64)[:, :3]
    assert projector_dice(basis, -basis) == pytest.approx(1)
    assert projector_dice(basis[:, :1], basis[:, 1:2]) == pytest.approx(0)


@pytest.mark.parametrize("rank", [0, -1, True, 1.2])
def test_invalid_rank(rank):
    with pytest.raises(ValueError):
        spectral_message(*factors(), rank, 1.7)


@pytest.mark.parametrize("weights", [[], [0], [-1], [float("nan")], [1, 1]])
def test_invalid_aggregation_weights(weights):
    a, b, root = factors()
    with pytest.raises(ValueError):
        aggregate_subspaces([spectral_message(a, b, root, 1, 1.7)], weights, 1, torch.finfo(a.dtype).eps)


def test_empty_calibration_and_bad_mask_rejected():
    with pytest.raises(ValueError):
        uncentered_second_moment(torch.ones(3, 5), torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError):
        uncentered_second_moment(torch.ones(3, 5), torch.ones(5, dtype=torch.bool))


def test_rotations_within_tied_spectral_block_preserve_consensus():
    basis = torch.eye(5, dtype=torch.float64)[:, :2]
    rotation = torch.tensor([[3., -4.], [4., 3.]], dtype=basis.dtype) / 5
    values = torch.ones(2, dtype=basis.dtype)
    eps = torch.finfo(basis.dtype).eps
    first = aggregate_subspaces([(basis, values)], [3], 2, eps)
    rotated = aggregate_subspaces([(basis @ rotation, values)], [3], 2, eps)
    torch.testing.assert_close(first @ first.mT, rotated @ rotated.mT)


def test_zero_weight_message_does_not_change_consensus():
    a, b, root = factors()
    first = spectral_message(a, b, root, 1, 1.7)
    other = spectral_message(a.flip(1), b, root, 1, 1.7)
    result = aggregate_subspaces([first, other], [3, 0], 1, torch.finfo(a.dtype).eps)
    torch.testing.assert_close(result @ result.mT, first[0] @ first[0].mT)


def test_streamed_moments_use_position_count_weights():
    inputs = torch.arange(35, dtype=torch.float64).reshape(7, 5)
    first, second = inputs[:3], inputs[3:]
    combined = (len(first) * uncentered_second_moment(first, None)
                + len(second) * uncentered_second_moment(second, None)) / len(inputs)
    torch.testing.assert_close(combined, uncentered_second_moment(inputs, None))


def test_overflowing_weight_sum_rejected():
    a, b, root = factors()
    message = spectral_message(a, b, root, 1, 1.7)
    with pytest.raises(ValueError):
        aggregate_subspaces([message, message], [1e308, 1e308], 1, torch.finfo(a.dtype).eps)
