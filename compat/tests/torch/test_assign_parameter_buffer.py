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



@pytest.mark.parametrize("use_meta", [False, True])
@pytest.mark.parametrize("bias_trainable", [True, False])
@pytest.mark.parametrize("incoming_is_param", [False, True])
def test_assign_wraps_conv1d_parameter_slots(use_meta, bias_trainable, incoming_is_param):
    import contextlib

    ctx = torch.device("meta") if use_meta else contextlib.nullcontext()
    with ctx:
        conv = torch.nn.Conv1d(4, 3, 2, bias=True)
        conv.bias.requires_grad_(bias_trainable)

    w_val = torch.full((3, 4, 2), 0.25, dtype=torch.float32)
    b_val = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    if incoming_is_param:
        w_val = torch.nn.Parameter(w_val, requires_grad=not bias_trainable)
        b_val = torch.nn.Parameter(b_val, requires_grad=not bias_trainable)

    res = conv.load_state_dict({"weight": w_val, "bias": b_val}, strict=True, assign=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert isinstance(conv.weight, torch.nn.Parameter)
    assert isinstance(conv.bias, torch.nn.Parameter)
    assert conv.weight.requires_grad is True
    assert conv.bias.requires_grad is bias_trainable
    np.testing.assert_array_equal(conv.bias.detach().cpu().numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    out = conv(torch.zeros((1, 4, 4), dtype=torch.float32))
    np.testing.assert_allclose(out.detach().cpu().numpy()[0, :, 0], np.array([1.0, 2.0, 3.0], dtype=np.float32), atol=1e-6)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("target_requires_grad", [True, False])
@pytest.mark.parametrize("incoming_is_param", [False, True])
def test_assign_wraps_plain_jt_var_in_parameter_names_slot(nested, target_requires_grad, incoming_is_param):
    root = torch.nn.Module()
    owner = root
    if nested:
        root.child = torch.nn.Module()
        owner = root.child
    raw_var = torch.zeros(3, dtype=torch.float32)
    raw_var.requires_grad_(target_requires_grad)
    object.__setattr__(owner, "bias", raw_var)
    owner.__dict__.setdefault("_parameter_names", set()).add("bias")

    incoming = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32, requires_grad=not target_requires_grad)
    if incoming_is_param:
        incoming = torch.nn.Parameter(incoming, requires_grad=not target_requires_grad)
    key = "child.bias" if nested else "bias"
    res = root.load_state_dict({key: incoming}, strict=True, assign=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert isinstance(owner.bias, torch.nn.Parameter)
    assert owner.bias.requires_grad is target_requires_grad
    np.testing.assert_array_equal(owner.bias.detach().cpu().numpy(), np.array([4.0, 5.0, 6.0], dtype=np.float32))


def test_assign_matches_pytorch_for_none_parameter_slots_and_requires_grad():
    lin = torch.nn.Linear(3, 2, bias=True)
    lin.weight.requires_grad_(True)
    lin.bias.requires_grad_(False)
    res = lin.load_state_dict(
        {
            "weight": torch.ones((2, 3), dtype=torch.float32, requires_grad=False),
            "bias": torch.ones((2,), dtype=torch.float32, requires_grad=True),
        },
        strict=True,
        assign=True,
    )
    assert not res.missing_keys and not res.unexpected_keys
    assert isinstance(lin.weight, torch.nn.Parameter) and lin.weight.requires_grad is True
    assert isinstance(lin.bias, torch.nn.Parameter) and lin.bias.requires_grad is False

    # Registered None parameter slots (e.g. bias=False or register_parameter('p', None))
    # are not part of state_dict: PyTorch reports them as unexpected keys and keeps None.
    lin_nb = torch.nn.Linear(3, 2, bias=False)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        lin_nb.load_state_dict({"weight": torch.ones((2, 3)), "bias": torch.ones((2,))}, strict=True, assign=True)
    res_nb = lin_nb.load_state_dict({"weight": torch.ones((2, 3)), "bias": torch.ones((2,))}, strict=False, assign=True)
    assert res_nb.unexpected_keys == ["bias"] and not res_nb.missing_keys
    assert lin_nb.bias is None

    mod_none = torch.nn.Module()
    mod_none.register_parameter("p", None)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        mod_none.load_state_dict({"p": torch.ones((2,))}, strict=True, assign=True)
    res_none = mod_none.load_state_dict({"p": torch.ones((2,))}, strict=False, assign=True)
    assert res_none.unexpected_keys == ["p"] and not res_none.missing_keys
    assert mod_none.p is None
