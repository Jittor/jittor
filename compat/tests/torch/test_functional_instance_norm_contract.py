"""Regression tests for torch.nn.functional.instance_norm signature and semantics."""
import inspect
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_instance_norm_public_signature_and_defaults():
    sig = inspect.signature(F.instance_norm)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == [
        "input",
        "running_mean",
        "running_var",
        "weight",
        "bias",
        "use_input_stats",
        "momentum",
        "eps",
    ]
    assert params[1].default is None
    assert params[2].default is None
    assert params[3].default is None
    assert params[4].default is None
    assert params[5].default is True
    assert params[6].default == 0.1
    assert params[7].default == 1e-5


def test_instance_norm_use_input_stats_and_positional_contract():
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) / 8.0
    w = torch.full((2,), 2.0)
    b = torch.full((2,), -1.0)
    rm = torch.zeros(2)
    rv = torch.ones(2)

    out_default = F.instance_norm(x)
    ref_norm = np.array([-1.341297, -0.447099, 0.447099, 1.341298,
                         -1.341298, -0.447099, 0.447099, 1.341297], dtype=np.float32).reshape(1, 2, 2, 2)
    np.testing.assert_allclose(out_default.numpy(), ref_norm, atol=1e-5)

    out_wb = F.instance_norm(x, weight=w, bias=b)
    np.testing.assert_allclose(out_wb.numpy(), ref_norm * 2.0 - 1.0, atol=1e-5)

    out_none_wb = F.instance_norm(x, weight=None, bias=None)
    np.testing.assert_allclose(out_none_wb.numpy(), ref_norm, atol=1e-5)

    out_true_kw = F.instance_norm(x, use_input_stats=True)
    np.testing.assert_allclose(out_true_kw.numpy(), ref_norm, atol=1e-5)

    # use_input_stats=True with running stats normalizes using input stats and updates buffers in place.
    rm_tr = rm.clone()
    rv_tr = rv.clone()
    out_running_true = F.instance_norm(x, running_mean=rm_tr, running_var=rv_tr)
    np.testing.assert_allclose(out_running_true.numpy(), ref_norm, atol=1e-5)
    np.testing.assert_allclose(rm_tr.numpy(), [0.01875, 0.06875], atol=1e-6)
    np.testing.assert_allclose(rv_tr.numpy(), [0.90260416, 0.90260416], atol=1e-6)

    # 6 positional arguments (train path with running stats + affine).
    rm_pos6 = rm.clone()
    rv_pos6 = rv.clone()
    out_pos6 = F.instance_norm(x, rm_pos6, rv_pos6, w, b, True)
    np.testing.assert_allclose(out_pos6.numpy(), ref_norm * 2.0 - 1.0, atol=1e-5)
    np.testing.assert_allclose(rm_pos6.numpy(), [0.01875, 0.06875], atol=1e-6)

    # use_input_stats=False uses running stats and leaves them unmodified.
    rm_ev = torch.tensor([0.25, 0.5], dtype=torch.float32)
    rv_ev = torch.tensor([2.0, 4.0], dtype=torch.float32)
    out_false_kw = F.instance_norm(x, use_input_stats=False, running_mean=rm_ev, running_var=rv_ev)
    expected_ev = (x.numpy() - rm_ev.numpy().reshape(1, 2, 1, 1)) / np.sqrt(
        rv_ev.numpy().reshape(1, 2, 1, 1) + 1e-5
    )
    np.testing.assert_allclose(out_false_kw.numpy(), expected_ev, atol=1e-5)
    np.testing.assert_allclose(rm_ev.numpy(), [0.25, 0.5], atol=1e-6)
    np.testing.assert_allclose(rv_ev.numpy(), [2.0, 4.0], atol=1e-6)

    # Full 8 positional arguments matching PyTorch signature.
    out_pos8 = F.instance_norm(x, rm_ev, rv_ev, w, b, False, 0.1, 1e-5)
    np.testing.assert_allclose(out_pos8.numpy(), expected_ev * 2.0 - 1.0, atol=1e-5)

    # Positional weight/bias lands on running_mean/running_var slots (matching PyTorch).
    rm_wb = w.clone()
    rv_wb = b.clone()
    out_wb_pos = F.instance_norm(x, rm_wb, rv_wb)
    np.testing.assert_allclose(out_wb_pos.numpy(), ref_norm, atol=1e-5)


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 4, 5), (2, 3, 2, 3, 4)])
def test_instance_norm_3d_4d_5d_and_autograd(shape):
    n = int(np.prod(shape))
    x_np = (np.arange(n, dtype=np.float32) / 10.0).reshape(shape)
    rm_np = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    rv_np = np.array([1.2, 0.8, 1.5], dtype=np.float32)
    w_np = np.array([2.0, 0.5, -1.5], dtype=np.float32)
    b_np = np.array([-1.0, 0.25, 0.75], dtype=np.float32)
    bcast = (1, 3) + (1,) * (len(shape) - 2)
    spatial = tuple(range(2, len(shape)))

    x = torch.tensor(x_np, requires_grad=True)
    w = torch.tensor(w_np, requires_grad=True)
    b = torch.tensor(b_np, requires_grad=True)
    rm = torch.tensor(rm_np)
    rv = torch.tensor(rv_np)

    out_eval = F.instance_norm(x, rm, rv, w, b, False, 0.1, 1e-5)
    ref_eval = (x_np - rm_np.reshape(bcast)) / np.sqrt(rv_np.reshape(bcast) + 1e-5) * w_np.reshape(bcast) + b_np.reshape(bcast)
    np.testing.assert_allclose(out_eval.detach().numpy(), ref_eval, atol=1e-5)
    out_eval.sum().backward()
    assert x.grad is not None and w.grad is not None and b.grad is not None

    # use_input_stats=True with batch > 1 running-stat update.
    x2 = torch.tensor(x_np)
    rm2 = torch.zeros(3)
    rv2 = torch.ones(3)
    out_tr = F.instance_norm(x2, rm2, rv2, torch.tensor(w_np), torch.tensor(b_np), True, 0.1, 1e-5)
    mean_sp = x_np.mean(axis=spatial, keepdims=True)
    var_sp = x_np.var(axis=spatial, keepdims=True)
    ref_tr = (x_np - mean_sp) / np.sqrt(var_sp + 1e-5) * w_np.reshape(bcast) + b_np.reshape(bcast)
    np.testing.assert_allclose(out_tr.numpy(), ref_tr, atol=1e-5)
    s_n = int(np.prod(shape[2:]))
    ref_rm = 0.1 * mean_sp.mean(axis=0).reshape(3)
    ref_rv = 0.9 + 0.1 * (var_sp * s_n / (s_n - 1)).mean(axis=0).reshape(3)
    np.testing.assert_allclose(rm2.numpy(), ref_rm, atol=1e-5)
    np.testing.assert_allclose(rv2.numpy(), ref_rv, atol=1e-5)


def test_instance_norm_validation_errors_and_module_non_regression():
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) / 8.0
    rm = torch.zeros(2)
    rv = torch.ones(2)

    with pytest.raises(RuntimeError, match="running_mean and running_var to be defined"):
        F.instance_norm(x, None, rv, use_input_stats=False)
    with pytest.raises(RuntimeError, match="running_mean and running_var to be defined"):
        F.instance_norm(x, rm, None, use_input_stats=False)
    with pytest.raises(RuntimeError, match="running_mean and running_var to be defined"):
        F.instance_norm(x, None, None, use_input_stats=False)
    with pytest.raises(ValueError, match="either both be None or neither be None"):
        F.instance_norm(x, running_mean=rm, use_input_stats=True)
    with pytest.raises(ValueError, match="either both be None or neither be None"):
        F.instance_norm(x, running_var=rv, use_input_stats=True)
    with pytest.raises(ValueError, match="Expected more than 1 spatial element"):
        F.instance_norm(torch.ones(1, 2, 1, 1), use_input_stats=True)
    # Spatial size 1 is valid when use_input_stats=False.
    out_s1 = F.instance_norm(torch.ones(1, 2, 1, 1), rm, rv, use_input_stats=False)
    assert tuple(out_s1.shape) == (1, 2, 1, 1)

    # Module path non-regression.
    m = nn.InstanceNorm2d(2, affine=True, track_running_stats=True)
    m.running_mean.fill_(0.25)
    m.running_var.fill_(2.0)
    m.eval()
    expected = (x.numpy() - 0.25) / np.sqrt(2.0 + 1e-5)
    np.testing.assert_allclose(m(x).detach().numpy(), expected, atol=1e-5)


def test_instance_norm_torch_function_dispatch():
    called = []

    class TrackedTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            called.append(func)
            return "intercepted"

    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2).as_subclass(TrackedTensor)
    assert F.instance_norm(x) == "intercepted"
    assert called == [F.instance_norm]
