"""Small synthetic algorithm checks; these are not training configurations."""

import pytest
import torch

from fedsail.baselines import (
    aggregate_feddpa,
    aggregate_fedsa,
    aggregate_ffa,
    aggregate_lora,
    configure_feddpa_phase,
    feddpa_residual,
    freeze_ffa_a,
)


def client_state(offset):
    return {
        "projection.lora_A.default.weight": torch.tensor([[offset + 1.0, offset + 2.0]]),
        "projection.lora_B.default.weight": torch.tensor([[offset + 3.0], [offset + 4.0]]),
        "projection.lora_A.local.weight": torch.tensor([[offset + 5.0, offset + 6.0]]),
        "projection.lora_B.local.weight": torch.tensor([[offset + 7.0], [offset + 8.0]]),
        "classifier.weight": torch.tensor([[offset + 9.0, offset + 10.0]]),
        "not_lora_A.default.weight": torch.tensor([offset + 11.0]),
    }


@pytest.mark.parametrize(
    "aggregate,shared",
    [(aggregate_lora, {"lora_A", "lora_B"}), (aggregate_fedsa, {"lora_A"}),
     (aggregate_ffa, {"lora_B"})],
)
def test_aggregation_rule_privacy_and_no_mutation(aggregate, shared):
    states = [client_state(0), client_state(4)]
    before = [{key: value.clone() for key, value in state.items()} for state in states]
    result = aggregate(states, [1, 3], adapter_name="default")
    for index, state in enumerate(states):
        for key, value in state.items():
            shared_key = any(f"projection.{factor}.default.weight" == key for factor in shared)
            expected = (before[0][key] + 3 * before[1][key]) / 4 if shared_key else before[index][key]
            torch.testing.assert_close(result[index][key], expected)
            torch.testing.assert_close(value, before[index][key])
            assert result[index][key].data_ptr() != value.data_ptr()
            assert result[0][key].data_ptr() != result[1][key].data_ptr()
            assert not result[index][key].requires_grad
    result[0]["projection.lora_A.default.weight"].zero_()
    torch.testing.assert_close(states[0]["projection.lora_A.default.weight"], before[0]["projection.lora_A.default.weight"])


def test_feddpa_global_only_private_local_and_head():
    states = [client_state(0), client_state(4)]
    result = aggregate_feddpa(states, [1, 1], global_adapter_name="default")
    expected = aggregate_lora(states, [1, 1], adapter_name="default")
    for index in range(len(states)):
        for key in states[index]:
            torch.testing.assert_close(result[index][key], expected[index][key])


def test_plain_factor_names_and_zero_weight_client():
    states = [{"lora_A.weight": torch.tensor([[1.0]]), "lora_B.weight": torch.tensor([[2.0]])},
              {"lora_A.weight": torch.tensor([[7.0]]), "lora_B.weight": torch.tensor([[9.0]])}]
    result = aggregate_lora(states, [0, 1], adapter_name="default")
    for state in result:
        for key in states[1]:
            torch.testing.assert_close(state[key], states[1][key])


@pytest.mark.parametrize("counts", [[], [1], [1, 1, 1], [0, 0], [-1, 2],
                                   [float("nan"), 1], [float("inf"), 1]])
def test_invalid_aggregation_weights(counts):
    with pytest.raises(ValueError):
        aggregate_lora([client_state(0), client_state(2)], counts, adapter_name="default")


def test_empty_states_rejected():
    with pytest.raises(ValueError):
        aggregate_lora([], [], adapter_name="default")


@pytest.mark.parametrize("problem", ["keys", "shape", "dtype", "nan", "missing_adapter"])
def test_invalid_states_rejected(problem):
    states = [client_state(0), client_state(2)]
    key = "projection.lora_A.default.weight"
    if problem == "keys":
        del states[1][key]
    elif problem == "shape":
        states[1][key] = torch.ones(2, 2)
    elif problem == "dtype":
        states[1][key] = states[1][key].double()
    elif problem == "nan":
        states[1][key][0, 0] = float("nan")
    with pytest.raises(ValueError):
        aggregate_lora(states, [1, 1], adapter_name="missing" if problem == "missing_adapter" else "default")


def parameter_state():
    return {key: torch.nn.Parameter(value) for key, value in client_state(0).items()}


def test_ffa_freezes_only_requested_a():
    parameters = parameter_state()
    freeze_ffa_a(parameters, adapter_name="default")
    for key, parameter in parameters.items():
        assert parameter.requires_grad == (key != "projection.lora_A.default.weight")


def test_ffa_missing_a_rejected():
    with pytest.raises(ValueError):
        freeze_ffa_a(parameter_state(), adapter_name="absent")


@pytest.mark.parametrize("phase", ["global", "local", "eval"])
def test_feddpa_phase_trainability(phase):
    parameters = parameter_state()
    parameters["classifier.weight"].requires_grad_(False)
    configure_feddpa_phase(parameters, phase=phase, global_adapter_name="default", local_adapter_name="local")
    for factor in ("lora_A", "lora_B"):
        assert parameters[f"projection.{factor}.default.weight"].requires_grad == (phase == "global")
        assert parameters[f"projection.{factor}.local.weight"].requires_grad == (phase == "local")
    assert not parameters["classifier.weight"].requires_grad
    assert parameters["not_lora_A.default.weight"].requires_grad


def test_feddpa_phases_validate_before_mutation():
    parameters = parameter_state()
    del parameters["projection.lora_B.local.weight"]
    with pytest.raises(ValueError):
        configure_feddpa_phase(parameters, phase="local", global_adapter_name="default", local_adapter_name="local")
    assert all(parameter.requires_grad for parameter in parameters.values())


@pytest.mark.parametrize("phase", ["global", "local", "eval"])
def test_feddpa_residual_mixture_and_gradients(phase):
    global_residual = torch.tensor([[2.0, 4.0]], requires_grad=True)
    local_residual = torch.tensor([[6.0, 8.0]], requires_grad=True)
    weight = 0.25
    actual = feddpa_residual(global_residual, local_residual, phase=phase, local_weight=weight)
    expected = global_residual if phase == "global" else (1 - weight) * global_residual + weight * local_residual
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(global_residual.grad, torch.full_like(global_residual, 1 if phase == "global" else 1 - weight))
    if phase == "global":
        assert local_residual.grad is None
    else:
        torch.testing.assert_close(local_residual.grad, torch.full_like(local_residual, weight))


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_mixture_weights(weight):
    with pytest.raises(ValueError):
        feddpa_residual(torch.ones(1), torch.ones(1), phase="local", local_weight=weight)


def test_invalid_mixture_phase_and_shape():
    with pytest.raises(ValueError):
        feddpa_residual(torch.ones(1), torch.ones(1), phase="unknown", local_weight=0.25)
    with pytest.raises(ValueError):
        feddpa_residual(torch.ones(1), torch.ones(2), phase="local", local_weight=0.25)


def test_ffa_independent_a_is_not_silently_synchronized():
    states = [client_state(0), client_state(4)]
    result = aggregate_ffa(states, [1, 1], adapter_name="default")
    assert not torch.equal(result[0]["projection.lora_A.default.weight"], result[1]["projection.lora_A.default.weight"])
