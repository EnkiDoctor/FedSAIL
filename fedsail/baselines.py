"""Federated adapter aggregation and fixed-mixture dual-adapter primitives.

No training loop, optimizer, experiment settings, or dataset assumptions are
included. All aggregation weights and algorithm choices come from the caller.
Unselected parameters, including classifier heads, remain client-private.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch


TensorState = Mapping[str, torch.Tensor]


def _factor_and_adapter(key: str) -> tuple[str, str] | None:
    """Recognize plain and PEFT-style LoRA parameter names exactly."""
    parts = key.split(".")
    for index, part in enumerate(parts):
        if part not in {"lora_A", "lora_B"}:
            continue
        suffix = parts[index + 1 :]
        if suffix == ["weight"]:
            return part, "default"
        if len(suffix) == 2 and suffix[1] == "weight" and suffix[0]:
            return part, suffix[0]
    return None


def _weights(sample_counts: Sequence[int | float], clients: int) -> torch.Tensor:
    if len(sample_counts) != clients or clients == 0:
        raise ValueError("one weight is required for each client")
    weights = torch.as_tensor(sample_counts, dtype=torch.float64, device="cpu")
    if weights.ndim != 1 or not bool(torch.isfinite(weights).all()):
        raise ValueError("weights must be a finite vector")
    if bool((weights < 0).any()) or not bool(torch.isfinite(weights.sum())):
        raise ValueError("weights must be nonnegative with a finite sum")
    if float(weights.sum()) <= 0:
        raise ValueError("weights must have a positive sum")
    return weights / weights.sum()


def _aggregate(
    client_states: Sequence[TensorState],
    sample_counts: Sequence[int | float],
    factors: frozenset[str],
    adapter_name: str,
) -> list[dict[str, torch.Tensor]]:
    weights = _weights(sample_counts, len(client_states))
    if not adapter_name or "." in adapter_name:
        raise ValueError("adapter name must be a nonempty name without dots")
    keys = set(client_states[0])
    if not keys or any(set(state) != keys for state in client_states):
        raise ValueError("client states must have identical nonempty key sets")
    selected = [
        key for key in sorted(keys)
        if _factor_and_adapter(key) in {(factor, adapter_name) for factor in factors}
    ]
    if not selected:
        raise ValueError("no matching adapter factors were found")
    for key in keys:
        reference = client_states[0][key]
        if not isinstance(reference, torch.Tensor):
            raise TypeError("state values must be tensors")
        for state in client_states:
            value = state[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError("state values must be tensors")
            if (value.shape != reference.shape or value.dtype != reference.dtype
                    or value.device != reference.device):
                raise ValueError("corresponding client tensors must match shape, dtype and device")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("state tensors must be finite")
        if key in selected and (reference.ndim != 2 or not reference.is_floating_point()):
            raise ValueError("shared LoRA factors must be floating-point matrices")

    shared = {}
    with torch.no_grad():
        for key in selected:
            reference = client_states[0][key]
            # Match the original aggregation's high-precision accumulation.
            value = torch.zeros_like(reference, dtype=torch.float64)
            for weight, state in zip(weights, client_states):
                value.add_(state[key].to(dtype=torch.float64), alpha=float(weight))
            shared[key] = value.to(dtype=reference.dtype)
    return [
        {key: shared.get(key, value).detach().clone() for key, value in state.items()}
        for state in client_states
    ]


def aggregate_lora(
    client_states: Sequence[TensorState], sample_counts: Sequence[int | float],
    *, adapter_name: str,
) -> list[dict[str, torch.Tensor]]:
    """Average A and B independently; keep non-adapter parameters private.

    This is parameter-factor averaging, not averaging the products B @ A and
    not full-model FedAvg. Equal weights implement uniform client averaging.
    """
    return _aggregate(client_states, sample_counts, frozenset({"lora_A", "lora_B"}), adapter_name)


def aggregate_fedsa(
    client_states: Sequence[TensorState], sample_counts: Sequence[int | float],
    *, adapter_name: str,
) -> list[dict[str, torch.Tensor]]:
    """FedSA-LoRA: average A, retaining B and other parameters per client."""
    return _aggregate(client_states, sample_counts, frozenset({"lora_A"}), adapter_name)


def aggregate_ffa(
    client_states: Sequence[TensorState], sample_counts: Sequence[int | float],
    *, adapter_name: str,
) -> list[dict[str, torch.Tensor]]:
    """FFA-LoRA aggregation: average B and retain each frozen A.

    A must be frozen during local training (see ``freeze_ffa_a``). Canonical
    shared-A use additionally requires identical initial A across clients.
    Using independently initialized, frozen A is the independent-initialization
    stress test, not a canonical shared-A FFA-LoRA reproduction. This function
    deliberately does not replace or synchronize the caller's A matrices.
    """
    return _aggregate(client_states, sample_counts, frozenset({"lora_B"}), adapter_name)


def aggregate_feddpa(
    client_states: Sequence[TensorState], sample_counts: Sequence[int | float],
    *, global_adapter_name: str,
) -> list[dict[str, torch.Tensor]]:
    """Average the global adapter's A/B; retain private local adapters.

    This is only the aggregation step of the tested fixed-mixture FedDPA-style
    adaptation. Its ordering is global local-training, aggregation/broadcast,
    then private local-adapter training. Use ``configure_feddpa_phase`` and
    ``feddpa_residual`` for its phase and residual rules. This is not the
    canonical instance-dependent dual-adapter inference algorithm.
    """
    return aggregate_lora(client_states, sample_counts, adapter_name=global_adapter_name)


def freeze_ffa_a(parameters: Mapping[str, torch.nn.Parameter], *, adapter_name: str) -> None:
    """Freeze the chosen A parameters in place; leave all other flags intact."""
    chosen = [p for name, p in parameters.items()
              if _factor_and_adapter(name) == ("lora_A", adapter_name)]
    if not chosen:
        raise ValueError("no A factors were found for the requested adapter")
    for parameter in chosen:
        parameter.requires_grad_(False)


def configure_feddpa_phase(
    parameters: Mapping[str, torch.nn.Parameter], *, phase: str,
    global_adapter_name: str, local_adapter_name: str,
) -> None:
    """Set dual-adapter trainability in place, preserving non-adapter flags.

    ``global`` trains only global factors; ``local`` trains only private factors;
    ``eval`` freezes both. The caller activates the global residual alone in the
    global phase and the fixed residual mixture in the local/evaluation phases.
    Private classifier trainability remains the caller's responsibility.
    """
    if phase not in {"global", "local", "eval"}:
        raise ValueError("phase must be global, local or eval")
    if global_adapter_name == local_adapter_name:
        raise ValueError("global and local adapters must have distinct names")
    grouped = {global_adapter_name: [], local_adapter_name: []}
    found = {name: set() for name in grouped}
    for key, parameter in parameters.items():
        item = _factor_and_adapter(key)
        if item is not None and item[1] in grouped:
            grouped[item[1]].append(parameter)
            found[item[1]].add(item[0])
    if any(factors != {"lora_A", "lora_B"} for factors in found.values()):
        raise ValueError("both global and local adapters require A and B factors")
    for name, values in grouped.items():
        trainable = ((phase == "global" and name == global_adapter_name)
                     or (phase == "local" and name == local_adapter_name))
        for parameter in values:
            parameter.requires_grad_(trainable)


def feddpa_residual(
    global_residual: torch.Tensor, local_residual: torch.Tensor,
    *, phase: str, local_weight: float,
) -> torch.Tensor:
    """Combine projection residuals, not final classification logits.

    The caller computes each branch's scaled LoRA residual (with its intended
    dropout). Global training uses the global branch alone. Local training and
    evaluation use (1 - local_weight) * global + local_weight * local.
    The pretrained projection is added once, outside this function.
    """
    if phase not in {"global", "local", "eval"}:
        raise ValueError("phase must be global, local or eval")
    if not math.isfinite(local_weight) or not 0 <= local_weight <= 1:
        raise ValueError("local weight must be finite and in [0, 1]")
    if (global_residual.shape != local_residual.shape
            or global_residual.dtype != local_residual.dtype
            or global_residual.device != local_residual.device):
        raise ValueError("dual residuals must match shape, dtype and device")
    if not global_residual.is_floating_point():
        raise ValueError("residuals must be floating-point tensors")
    if phase == "global":
        return global_residual
    return (1 - local_weight) * global_residual + local_weight * local_residual
