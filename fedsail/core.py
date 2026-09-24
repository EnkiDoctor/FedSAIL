"""Model-independent input-aware action geometry for FedSAIL."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

SpectralMessage = tuple[torch.Tensor, torch.Tensor]


def _require_real_matrix(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    if value.shape[0] == 0:
        raise ValueError(f"{name} must have a nonempty ambient dimension")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a real floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _working_dtype(*values: torch.Tensor) -> torch.dtype:
    dtype = values[0].dtype
    for value in values[1:]:
        dtype = torch.promote_types(dtype, value.dtype)
    # CPU linear algebra does not support half precision, and float32 is a
    # safer minimum for the small eigendecompositions used here on any device.
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _require_same_device(*values: torch.Tensor) -> None:
    devices = {value.device for value in values}
    if len(devices) != 1:
        raise ValueError("all tensors must be on the same device")


def symmetric_psd_sqrt(matrix: torch.Tensor) -> torch.Tensor:
    """Return the symmetric square root of a positive-semidefinite matrix.

    The input is symmetrized and tiny negative eigenvalues from numerical
    roundoff are clipped to zero.  Half-precision inputs are decomposed in
    float32 and the result is returned in float32 so that the subsequent SVD
    does not immediately discard that extra precision.
    """

    _require_real_matrix("matrix", matrix)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    dtype = _working_dtype(matrix)
    symmetric = matrix.to(dtype=dtype)
    symmetric = 0.5 * (symmetric + symmetric.mT)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    root = (eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(0)) @ eigenvectors.mT
    return 0.5 * (root + root.mT)


@torch.no_grad()
def spectral_message(
    A: torch.Tensor,
    B: torch.Tensor,
    Sigma_sqrt: torch.Tensor,
    rank: int,
    scaling: float,
) -> SpectralMessage:
    """Construct the rank-``rank`` FedSAIL right-action spectral message.

    For ``Delta = scaling * B @ A`` this computes the leading right singular
    vectors and squared singular values of

    ``C = ((scaling*B)^T(scaling*B))^(1/2) A Sigma_sqrt``.

    Consequently ``C^T C`` equals the input-weighted action Gram
    ``Sigma_sqrt^T Delta^T Delta Sigma_sqrt``.  The returned message is thus
    invariant to any invertible LoRA gauge transform ``A <- R A`` and
    ``B <- B R^{-1}`` (up to the usual basis rotation within tied eigenspaces).
    """

    _require_real_matrix("A", A)
    _require_real_matrix("B", B)
    _require_real_matrix("Sigma_sqrt", Sigma_sqrt)
    _require_same_device(A, B, Sigma_sqrt)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if not math.isfinite(float(scaling)):
        raise ValueError("scaling must be finite")
    if B.shape[1] != A.shape[0]:
        raise ValueError("B.shape[1] must equal A.shape[0]")
    if Sigma_sqrt.shape != (A.shape[1], A.shape[1]):
        raise ValueError("Sigma_sqrt must be square with width A.shape[1]")

    dtype = _working_dtype(A, B, Sigma_sqrt)
    A_work = A.to(dtype=dtype)
    B_work = B.to(dtype=dtype) * float(scaling)
    Sigma_work = Sigma_sqrt.to(dtype=dtype)
    left_gram_sqrt = symmetric_psd_sqrt(B_work.mT @ B_work)
    compact = left_gram_sqrt @ A_work @ Sigma_work
    _, singular_values, vh = torch.linalg.svd(compact, full_matrices=False)
    selected_rank = min(rank, vh.shape[0])
    basis = vh[:selected_rank].mT.contiguous()
    eigenvalues = singular_values[:selected_rank].square().contiguous()
    return basis, eigenvalues


@torch.no_grad()
def aggregate_subspaces(
    messages: Sequence[SpectralMessage],
    weights: Sequence[int | float],
    rank: int,
    epsilon: float,
) -> torch.Tensor:
    """Aggregate trace-normalized spectral messages into a shared basis.

    If client ``k`` sends ``(Q_k, lambda_k)``, the target operator is

    ``sum_k w_k Q_k diag(lambda_k / (sum(lambda_k) + epsilon)) Q_k^T``.

    Rather than materializing this ambient ``p x p`` matrix, the function
    concatenates weighted low-rank factors and takes their thin left SVD.
    A zero-energy message contributes a zero factor; at least one positive
    energy message is required.
    """

    if not messages:
        raise ValueError("at least one spectral message is required")
    if len(messages) != len(weights):
        raise ValueError("messages and weights must have the same length")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    weight_tensor = torch.as_tensor(weights, dtype=torch.float64)
    if weight_tensor.ndim != 1 or not bool(torch.isfinite(weight_tensor).all()):
        raise ValueError("weights must be a finite one-dimensional sequence")
    if (bool((weight_tensor < 0).any())
            or not bool(torch.isfinite(weight_tensor.sum()))
            or float(weight_tensor.sum()) <= 0):
        raise ValueError("weights must be non-negative with a positive sum")
    normalized_weights = weight_tensor / weight_tensor.sum()

    bases = [message[0] for message in messages]
    eigenvalues = [message[1] for message in messages]
    for index, (basis, values) in enumerate(zip(bases, eigenvalues)):
        _require_real_matrix(f"messages[{index}].basis", basis)
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"messages[{index}].eigenvalues must be a torch.Tensor")
        if values.numel() == 0:
            raise ValueError("spectral messages cannot have empty spectra")
        if values.ndim != 1:
            raise ValueError(f"messages[{index}].eigenvalues must be a vector")
        if basis.shape[1] != values.numel():
            raise ValueError(f"messages[{index}] has incompatible basis/eigenvalue shapes")
        if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
            raise ValueError(f"messages[{index}].eigenvalues must be finite floating point")

    ambient = bases[0].shape[0]
    device = bases[0].device
    if any(basis.shape[0] != ambient for basis in bases):
        raise ValueError("all message bases must share an ambient dimension")
    if any(basis.device != device or values.device != device for basis, values in messages):
        raise ValueError("all spectral messages must be on the same device")
    dtype = _working_dtype(*(bases + eigenvalues))

    factors: list[torch.Tensor] = []
    total_positive_energy = 0.0
    for weight, (basis, values) in zip(normalized_weights.tolist(), messages):
        if weight == 0.0:
            continue
        values_work = values.to(dtype=dtype)
        negative_tolerance = epsilon * max(1.0, float(values_work.abs().max()))
        if bool((values_work < -negative_tolerance).any()):
            raise ValueError("spectral eigenvalues must be non-negative")
        values_work = values_work.clamp_min(0)
        trace = values_work.sum()
        trace_value = float(trace)
        total_positive_energy += weight * trace_value
        normalized = values_work / (trace + epsilon)
        column_scale = torch.sqrt(normalized * weight)
        factors.append(basis.to(dtype=dtype) * column_scale.unsqueeze(0))

    if not factors or total_positive_energy <= epsilon:
        raise ValueError("at least one positive-weight message must have non-zero energy")
    factor = torch.cat(factors, dim=1)
    left_vectors, _, _ = torch.linalg.svd(factor, full_matrices=False)
    selected_rank = min(rank, left_vectors.shape[1])
    return left_vectors[:, :selected_rank].contiguous()


def action_residual_penalty(
    A: torch.Tensor,
    B: torch.Tensor,
    Sigma_sqrt: torch.Tensor,
    shared_basis: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Return ``||scaling*B*A*Sigma_sqrt*(I-QQ^T)||_F^2``.

    ``shared_basis`` is expected to have orthonormal columns.  The computation
    contracts through the small LoRA Gram ``B^T B`` instead of forming the
    dense adapter action ``B @ A``.
    """

    _require_real_matrix("A", A)
    _require_real_matrix("B", B)
    _require_real_matrix("Sigma_sqrt", Sigma_sqrt)
    _require_real_matrix("shared_basis", shared_basis)
    _require_same_device(A, B, Sigma_sqrt, shared_basis)
    if B.shape[1] != A.shape[0]:
        raise ValueError("B.shape[1] must equal A.shape[0]")
    if Sigma_sqrt.shape != (A.shape[1], A.shape[1]):
        raise ValueError("Sigma_sqrt must be square with width A.shape[1]")
    if shared_basis.shape[0] != A.shape[1]:
        raise ValueError("shared_basis must have ambient dimension A.shape[1]")
    if not math.isfinite(float(scaling)):
        raise ValueError("scaling must be finite")

    dtype = _working_dtype(A, B, Sigma_sqrt, shared_basis)
    A_work = A.to(dtype=dtype)
    B_work = B.to(dtype=dtype) * float(scaling)
    Sigma_work = Sigma_sqrt.to(dtype=dtype)
    basis_work = shared_basis.to(dtype=dtype)
    weighted_rows = A_work @ Sigma_work
    residual = weighted_rows - (weighted_rows @ basis_work) @ basis_work.mT
    left_gram = B_work.mT @ B_work
    penalty = torch.sum((left_gram @ residual) * residual)
    # The expression is non-negative analytically; clipping only removes a
    # possible negative last bit from floating-point contraction.
    return penalty.clamp_min(0)


def projector_dice(left_basis: torch.Tensor, right_basis: torch.Tensor) -> float:
    """Projector Dice similarity between two orthonormal subspace bases."""

    _require_real_matrix("left_basis", left_basis)
    _require_real_matrix("right_basis", right_basis)
    _require_same_device(left_basis, right_basis)
    if left_basis.shape[0] != right_basis.shape[0]:
        raise ValueError("subspace bases must have the same ambient dimension")
    left_rank = left_basis.shape[1]
    right_rank = right_basis.shape[1]
    if left_rank == 0 or right_rank == 0:
        return 0.0
    dtype = _working_dtype(left_basis, right_basis)
    overlap = (
        left_basis.to(dtype=dtype).mT @ right_basis.to(dtype=dtype)
    ).square().sum()
    score = 2.0 * overlap / (left_rank + right_rank)
    return float(score.clamp(0.0, 1.0))
