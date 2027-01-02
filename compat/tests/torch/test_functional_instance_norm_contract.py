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


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize(
    "dtype,atol",
    [
        (torch.float32, 1e-5),
        (torch.float16, 5e-3),
        (torch.bfloat16, 2e-2),
        (torch.float64, 1e-10),
    ],
)
@pytest.mark.parametrize("shape", [(2, 4, 8), (2, 4, 6, 7), (2, 4, 3, 4, 5)])
def test_instance_norm_fused_dtypes_ranks_and_autograd(device, dtype, atol, shape):
    rng = np.random.RandomState(42 + len(shape))
    x_np = rng.randn(*shape).astype(np.float64)
    w_np = (rng.randn(shape[1]) + 1.0).astype(np.float64)
    b_np = rng.randn(shape[1]).astype(np.float64)
    g_np = rng.randn(*shape).astype(np.float64)

    x = torch.tensor(x_np, dtype=dtype, device=device, requires_grad=True)
    w = torch.tensor(w_np, dtype=dtype, device=device, requires_grad=True)
    b = torch.tensor(b_np, dtype=dtype, device=device, requires_grad=True)
    g = torch.tensor(g_np, dtype=dtype, device=device)

    y = F.instance_norm(x, weight=w, bias=b, eps=1e-5)
    assert y.dtype == dtype
    assert y.device.type == device
    gx, gw, gb = torch.autograd.grad((y * g).sum(), (x, w, b))
    assert gx.dtype == dtype and gw.dtype == dtype and gb.dtype == dtype

    axes = tuple(range(2, len(shape)))
    bcast = (1, shape[1]) + (1,) * (len(shape) - 2)
    n_sp = float(np.prod(shape[2:]))
    mean = x_np.mean(axis=axes, keepdims=True)
    var = x_np.var(axis=axes, keepdims=True)
    rstd = 1.0 / np.sqrt(var + 1e-5)
    xhat = (x_np - mean) * rstd
    y_ref = xhat * w_np.reshape(bcast) + b_np.reshape(bcast)
    gw_ref = (g_np * xhat).sum(axis=(0,) + axes)
    gb_ref = g_np.sum(axis=(0,) + axes)
    dg = g_np * w_np.reshape(bcast)
    gx_ref = rstd * (
        dg - dg.sum(axis=axes, keepdims=True) / n_sp
        - xhat * (dg * xhat).sum(axis=axes, keepdims=True) / n_sp
    )

    np.testing.assert_allclose(y.detach().double().cpu().numpy(), y_ref, atol=atol, rtol=atol)
    np.testing.assert_allclose(gx.detach().double().cpu().numpy(), gx_ref, atol=atol * 5, rtol=atol * 5)
    np.testing.assert_allclose(gw.detach().double().cpu().numpy(), gw_ref, atol=atol * 5, rtol=atol * 5)
    np.testing.assert_allclose(gb.detach().double().cpu().numpy(), gb_ref, atol=atol * 5, rtol=atol * 5)


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_instance_norm_edge_cases_and_higher_order_grad(device):
    # Higher-order gradient (create_graph=True)
    rng = np.random.RandomState(19)
    x = torch.tensor(rng.randn(2, 4, 6, 6), dtype=torch.float32, device=device, requires_grad=True)
    w = torch.tensor(rng.randn(4) + 1.0, dtype=torch.float32, device=device, requires_grad=True)
    b = torch.tensor(rng.randn(4), dtype=torch.float32, device=device, requires_grad=True)
    y = F.instance_norm(x, weight=w, bias=b)
    gx, gw, gb = torch.autograd.grad((y * y).sum(), (x, w, b), create_graph=True)
    ggx, ggw = torch.autograd.grad(gx.sum() + gw.sum() + gb.sum(), (x, w))
    assert np.isfinite(ggx.detach().cpu().numpy()).all()
    assert np.isfinite(ggw.detach().cpu().numpy()).all()

    # Non-contiguous input, eps=0.0, empty batch N=0, affine=False module
    x_nc = torch.tensor(rng.randn(2, 6, 8, 5), dtype=torch.float32, device=device).transpose(2, 3)
    assert not x_nc.is_contiguous()
    y_nc = F.instance_norm(x_nc)
    y_c = F.instance_norm(x_nc.contiguous())
    np.testing.assert_allclose(y_nc.detach().cpu().numpy(), y_c.detach().cpu().numpy(), atol=1e-5)

    y_eps0 = F.instance_norm(x.detach(), eps=0.0)
    assert np.isfinite(y_eps0.detach().cpu().numpy()).all()

    y_empty = F.instance_norm(torch.empty(0, 4, 6, 6, dtype=torch.float32, device=device))
    assert tuple(y_empty.shape) == (0, 4, 6, 6)

    mod = nn.InstanceNorm2d(4, affine=False).to(device)
    y_mod = mod(x.detach())
    np.testing.assert_allclose(
        y_mod.detach().cpu().numpy(),
        F.instance_norm(x.detach()).detach().cpu().numpy(),
        atol=1e-6,
    )

    if device == "cuda":
        # Mixed dtype: fp16 input with fp32 affine parameters safely falls back without compile error
        x16 = torch.randn(2, 4, 6, 6, dtype=torch.float16, device="cuda", requires_grad=True)
        w32 = torch.ones(4, dtype=torch.float32, device="cuda", requires_grad=True)
        b32 = torch.zeros(4, dtype=torch.float32, device="cuda", requires_grad=True)
        ym = F.instance_norm(x16, weight=w32, bias=b32)
        ym.sum().backward()
        assert x16.grad is not None and w32.grad is not None and b32.grad is not None

        with torch.autocast("cuda", dtype=torch.float16):
            y_amp = nn.InstanceNorm2d(4, affine=True).cuda()(x.detach())
            assert np.isfinite(y_amp.detach().float().cpu().numpy()).all()


def test_instance_norm_meta_device_tensors():
    import jittor as jt

    for use_cuda in ([0, 1] if torch.cuda.is_available() else [0]):
        with jt.flag_scope(use_cuda=use_cuda):
            x = torch.empty(2, 4, 6, 8, device="meta", dtype=torch.float32)
            w = torch.empty(4, device="meta", dtype=torch.float32)
            b = torch.empty(4, device="meta", dtype=torch.float32)

            y = F.instance_norm(x)
            assert y.is_meta and tuple(y.shape) == (2, 4, 6, 8) and y.dtype == torch.float32

            y_wb = F.instance_norm(x, weight=w, bias=b)
            assert y_wb.is_meta and tuple(y_wb.shape) == (2, 4, 6, 8) and y_wb.dtype == torch.float32

            x_nc = torch.empty(2, 4, 8, 6, device="meta", dtype=torch.float32).transpose(2, 3)
            assert x_nc.is_meta and not x_nc.is_contiguous()
            y_nc = F.instance_norm(x_nc, weight=w, bias=b)
            assert y_nc.is_meta and tuple(y_nc.shape) == (2, 4, 6, 8) and y_nc.dtype == torch.float32

            mod = nn.InstanceNorm2d(4, affine=True, device="meta")
            y_mod = mod(x)
            assert y_mod.is_meta and tuple(y_mod.shape) == (2, 4, 6, 8)

            if use_cuda == 1:
                with torch.autocast("cuda", dtype=torch.float16):
                    y_amp = F.instance_norm(x, weight=w, bias=b)
                    assert y_amp.is_meta and tuple(y_amp.shape) == (2, 4, 6, 8)
