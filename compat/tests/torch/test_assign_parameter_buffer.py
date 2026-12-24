"""Assign loading must keep Torch's Parameter-valued buffer role transition."""
import numpy as np
import pytest
import torch
import jittor as jt


@pytest.fixture(autouse=True)
def cpu_policy():
    with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
        yield


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("kind", ["tensor", "frozen_parameter", "trainable_parameter"])
def test_assign_respects_parameter_valued_buffer_roles(nested, assign, kind):
    module = torch.nn.Module()
    owner = module
    if nested:
        module.child = torch.nn.Module()
        owner = module.child
    value = torch.zeros(4, dtype=torch.float32, device="cpu")
    if kind != "tensor":
        value = torch.nn.Parameter(value, requires_grad=kind == "trainable_parameter")
    owner.register_buffer("tracked", value)
    key = "child.tracked" if nested else "tracked"
    assert key not in dict(module.named_parameters())
    assert key in dict(module.named_buffers())
    state = {key: torch.tensor([2., 3., 4., 5.], dtype=torch.float32, device="cpu")}
    result = module.load_state_dict(state, strict=True, assign=assign)
    assert not result.missing_keys and not result.unexpected_keys
    parameters = dict(module.named_parameters())
    buffers = dict(module.named_buffers())
    if assign and kind != "tensor":
        assert key in parameters and key not in buffers
        assert isinstance(parameters[key], torch.nn.Parameter)
        assert type(parameters[key]) is type(value)
        assert parameters[key].requires_grad == (kind == "trainable_parameter")
        loaded = parameters[key]
    else:
        assert key in buffers and key not in parameters
        loaded = buffers[key]
    np.testing.assert_array_equal(loaded.detach().cpu().numpy(), np.array([2., 3., 4., 5.], dtype=np.float32))
    assert set(module.state_dict()) == {key}
    assert tuple(state) == (key,)


def test_assign_parameter_buffer_preserves_nonpersistent_buffer_cleanup():
    module = torch.nn.Module()
    module.register_buffer("tracked", torch.nn.Parameter(torch.zeros(3)), persistent=False)
    # A nonpersistent destination is not checkpoint state; strict=False must
    # leave it a buffer rather than promote it for an unexpected incoming key.
    result = module.load_state_dict({"tracked": torch.ones(3)}, strict=False, assign=True)
    assert result.unexpected_keys == ["tracked"]
    assert not result.missing_keys
    assert "tracked" not in dict(module.named_parameters())
    assert "tracked" in dict(module.named_buffers())
    assert "tracked" not in module.state_dict()
