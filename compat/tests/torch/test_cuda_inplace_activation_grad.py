"""Regression tests for CUDA & CPU in-place activation and clamping autograd.

Verifies that non-leaf trainable in-place activations and unary clamping/math
ops succeed on both CPU and CUDA with:
- Exact object identity (`y is z`) and live alias visibility (`z.view_as(z)`).
- Exact forward and backward gradients across fp32, fp16, bf16, boundaries,
  `min_val == max_val`, non-exact half/bf16 bounds, `+-inf`, `NaN`, non-uniform
  `grad_output`, chained affine ops, and `retain_graph` / `create_graph`.
- Intact PyTorch autograd safety: trainable leaf mutation, view-of-leaf
  mutation, and earlier saved-tensor conflicts still raise `RuntimeError`.
- No training peak VRAM regression vs out-of-place and intact `no_grad` fusion.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
_FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

_GENERAL_VALS = [-3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.5, 6.0, 7.0]
_POS_VALS = [0.25, 0.5, 1.0, 2.0, 4.0]


def _inplace_op_cases():
    return [
        ("F.hardtanh_inplace", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), False),
        ("F.hardtanh_", lambda z: F.hardtanh_(z, -0.5, 0.5),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), False),
        ("nn.Hardtanh_inplace", lambda z: nn.Hardtanh(-0.5, 0.5, inplace=True)(z),
         lambda z: nn.Hardtanh(-0.5, 0.5, inplace=False)(z), False),
        ("F.relu_", lambda z: F.relu_(z), lambda z: F.relu(z), False),
        ("torch.relu_", lambda z: torch.relu_(z), lambda z: torch.relu(z), False),
        ("tensor.relu_", lambda z: z.relu_(), lambda z: z.relu(), False),
        ("F.leaky_relu_pos", lambda z: F.leaky_relu_(z, 0.1),
         lambda z: F.leaky_relu(z, 0.1), False),
        ("F.leaky_relu_zero", lambda z: F.leaky_relu_(z, 0.0),
         lambda z: F.leaky_relu(z, 0.0), False),
        ("F.leaky_relu_neg", lambda z: F.leaky_relu_(z, -0.1),
         lambda z: F.leaky_relu(z, -0.1), False),
        ("F.elu_pos", lambda z: F.elu_(z, 1.0), lambda z: F.elu(z, 1.0), False),
        ("F.elu_zero", lambda z: F.elu_(z, 0.0), lambda z: F.elu(z, 0.0), False),
        ("F.elu_neg", lambda z: F.elu_(z, -1.0), lambda z: F.elu(z, -1.0), False),
        ("F.celu_inplace", lambda z: F.celu(z, 1.0, inplace=True),
         lambda z: F.celu(z, 1.0, inplace=False), False),
        ("F.celu_alpha2", lambda z: F.celu(z, 2.0, inplace=True),
         lambda z: F.celu(z, 2.0, inplace=False), False),
        ("F.celu_", lambda z: F.celu_(z, 1.0),
         lambda z: F.celu(z, 1.0, inplace=False), False),
        ("F.celu_neg", lambda z: F.celu_(z, -1.0),
         lambda z: F.celu(z, -1.0, inplace=False), False),
        ("nn.CELU_inplace", lambda z: nn.CELU(1.0, inplace=True)(z),
         lambda z: nn.CELU(1.0, inplace=False)(z), False),
        ("F.selu_inplace", lambda z: F.selu(z, inplace=True),
         lambda z: F.selu(z, inplace=False), False),
        ("F.selu_", lambda z: F.selu_(z), lambda z: F.selu(z, inplace=False), False),
        ("torch.selu_", lambda z: torch.selu_(z), lambda z: torch.selu(z), False),
        ("nn.SELU_inplace", lambda z: nn.SELU(inplace=True)(z),
         lambda z: nn.SELU(inplace=False)(z), False),
        ("F.threshold_inplace", lambda z: F.threshold(z, 0.0, 0.0, inplace=True),
         lambda z: F.threshold(z, 0.0, 0.0, inplace=False), False),
        ("F.rrelu_", lambda z: F.rrelu_(z, 0.1, 0.3, training=False),
         lambda z: F.rrelu(z, 0.1, 0.3, training=False), False),
        ("tensor.clamp_", lambda z: z.clamp_(-0.5, 0.5),
         lambda z: z.clamp(-0.5, 0.5), False),
        ("torch.clamp_", lambda z: torch.clamp_(z, -0.5, 0.5),
         lambda z: torch.clamp(z, -0.5, 0.5), False),
        ("tensor.clip_", lambda z: z.clip_(-0.5, 0.5),
         lambda z: z.clip(-0.5, 0.5), False),
        ("tensor.clamp_min_", lambda z: z.clamp_min_(-0.5),
         lambda z: torch.clamp_min(z, -0.5), False),
        ("tensor.clamp_max_", lambda z: z.clamp_max_(0.5),
         lambda z: torch.clamp_max(z, 0.5), False),
        ("tensor.hardsigmoid_", lambda z: z.hardsigmoid_(),
         lambda z: F.hardsigmoid(z), False),
        ("tensor.hardswish_", lambda z: z.hardswish_(),
         lambda z: F.hardswish(z), False),
        ("tensor.rsqrt_", lambda z: z.rsqrt_(),
         lambda z: torch.rsqrt(z), True),
        ("tensor.log2_", lambda z: z.log2_(),
         lambda z: torch.log2(z), True),
        ("tensor.log1p_", lambda z: z.log1p_(),
         lambda z: torch.log1p(z), True),
        ("tensor.square_", lambda z: z.square_(),
         lambda z: torch.square(z), False),
    ]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("producer", ["mul", "add"])
def test_hardtanh_nonleaf_repro_exact(device, producer):
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device, requires_grad=True)
    z = x * 1.0 if producer == "mul" else x + 0.0
    alias = z.view_as(z)
    y = F.hardtanh(z, -0.5, 0.5, inplace=True)
    assert y is z
    np.testing.assert_allclose(y.detach().cpu().numpy(), [-0.5, -0.5, 0.0, 0.5, 0.5], atol=0)
    np.testing.assert_allclose(alias.detach().cpu().numpy(), [-0.5, -0.5, 0.0, 0.5, 0.5], atol=0)
    (g,) = torch.autograd.grad(y.sum(), x)
    assert g.device.type == device
    np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 1.0, 0.0, 0.0], atol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", _inplace_op_cases(), ids=lambda c: c[0])
def test_all_inplace_activations_nonleaf_grad_and_alias(device, case):
    name, fn_ip, fn_oop, pos_only = case
    vals = _POS_VALS if pos_only else _GENERAL_VALS
    go_vals = [float(i + 2) * 0.5 for i in range(len(vals))]

    x_ip = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
    x_oop = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
    go = torch.tensor(go_vals, device=device, dtype=torch.float32)

    z_ip = x_ip * 1.0
    alias = z_ip.view_as(z_ip)
    y_ip = fn_ip(z_ip)
    assert y_ip is z_ip, f"{name} on {device} did not return self"

    y_oop = fn_oop(x_oop * 1.0)
    (g_ip,) = torch.autograd.grad(y_ip, x_ip, grad_outputs=go)
    (g_oop,) = torch.autograd.grad(y_oop, x_oop, grad_outputs=go)

    assert y_ip.device.type == g_ip.device.type == device
    np.testing.assert_allclose(
        y_ip.detach().cpu().numpy(), y_oop.detach().cpu().numpy(), rtol=1e-5, atol=1e-6,
        err_msg=f"fwd mismatch for {name} on {device}",
    )
    np.testing.assert_allclose(
        alias.detach().cpu().numpy(), y_ip.detach().cpu().numpy(), rtol=0, atol=0,
        err_msg=f"alias mismatch for {name} on {device}",
    )
    np.testing.assert_allclose(
        g_ip.cpu().numpy(), g_oop.cpu().numpy(), rtol=1e-5, atol=1e-5,
        err_msg=f"grad mismatch for {name} on {device}",
    )

    if device == "cuda":
        x_cpu = torch.tensor(vals, device="cpu", dtype=torch.float32, requires_grad=True)
        go_cpu = torch.tensor(go_vals, device="cpu", dtype=torch.float32)
        y_cpu = fn_ip(x_cpu * 1.0)
        (g_cpu,) = torch.autograd.grad(y_cpu, x_cpu, grad_outputs=go_cpu)
        np.testing.assert_allclose(
            g_ip.cpu().numpy(), g_cpu.numpy(), rtol=1e-5, atol=1e-5,
            err_msg=f"CUDA vs CPU grad mismatch for {name}",
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_inplace_activations_low_precision_and_boundaries(device, dtype):
    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (2e-2, 2e-2)
    vals = [-2.0, -0.5, -0.25, 0.0, 0.25, 0.5, 2.0]
    go_vals = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]

    ops = [
        ("hardtanh", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False)),
        ("hardtanh_eq", lambda z: F.hardtanh(z, 0.5, 0.5, inplace=True),
         lambda z: F.hardtanh(z, 0.5, 0.5, inplace=False)),
        ("leaky_relu_", lambda z: F.leaky_relu_(z, 0.1),
         lambda z: F.leaky_relu(z, 0.1)),
        ("elu_", lambda z: F.elu_(z, 1.0), lambda z: F.elu(z, 1.0)),
        ("celu", lambda z: F.celu(z, 1.0, inplace=True),
         lambda z: F.celu(z, 1.0, inplace=False)),
        ("selu", lambda z: F.selu(z, inplace=True),
         lambda z: F.selu(z, inplace=False)),
        ("clamp_", lambda z: z.clamp_(-0.5, 0.5), lambda z: z.clamp(-0.5, 0.5)),
        ("hardsigmoid_", lambda z: z.hardsigmoid_(), lambda z: F.hardsigmoid(z)),
        ("hardswish_", lambda z: z.hardswish_(), lambda z: F.hardswish(z)),
    ]
    for name, fn_ip, fn_oop in ops:
        x_ip = torch.tensor(vals, device=device, dtype=dtype, requires_grad=True)
        x_oop = torch.tensor(vals, device=device, dtype=dtype, requires_grad=True)
        go = torch.tensor(go_vals, device=device, dtype=dtype)
        y_ip = fn_ip(x_ip * 1.0)
        y_oop = fn_oop(x_oop * 1.0)
        (g_ip,) = torch.autograd.grad(y_ip, x_ip, grad_outputs=go)
        (g_oop,) = torch.autograd.grad(y_oop, x_oop, grad_outputs=go)
        np.testing.assert_allclose(
            y_ip.detach().float().cpu().numpy(), y_oop.detach().float().cpu().numpy(),
            rtol=rtol, atol=atol, err_msg=f"fwd {name} {dtype} {device}",
        )
        np.testing.assert_allclose(
            g_ip.float().cpu().numpy(), g_oop.float().cpu().numpy(),
            rtol=rtol, atol=atol, err_msg=f"grad {name} {dtype} {device}",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_hardtanh_inplace_nonexact_half_bounds(device):
    # Bounds that do not round losslessly in fp16/bf16 must still differentiate
    # accurately against the pre-mutation input in opmath precision.
    half = torch.tensor([0.5, 0.501], dtype=torch.float16, device=device, requires_grad=True)
    z = half * 1.0
    y = F.hardtanh(z, -0.5, 0.5001, inplace=True)
    assert y is z
    (g_half,) = torch.autograd.grad(y.sum(), half)
    np.testing.assert_allclose(g_half.float().cpu().numpy(), [1.0, 0.0], atol=0)

    lo_bf = torch.tensor(0.3, dtype=torch.bfloat16).item()
    bf = torch.tensor([0.2, lo_bf, 0.5, 1.0], dtype=torch.bfloat16, device=device, requires_grad=True)
    zb = bf * 1.0
    yb = F.hardtanh(zb, 0.3, 1.0, inplace=True)
    assert yb is zb
    (g_bf,) = torch.autograd.grad(yb.sum(), bf)
    np.testing.assert_allclose(g_bf.float().cpu().numpy(), [0.0, 1.0, 1.0, 0.0], atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_special_values_inf_nan_and_equal_bounds(device):
    arr = [-float("inf"), -3.0, -0.5, 0.0, 0.5, 3.0, float("inf"), float("nan")]
    go = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], device=device)

    # Hardtanh: exact boundary -> 0, interior -> go, NaN -> go
    x = torch.tensor(arr, device=device, requires_grad=True)
    y = F.hardtanh(x * 1.0, -0.5, 0.5, inplace=True)
    (g,) = torch.autograd.grad(y, x, grad_outputs=go)
    np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 9.0], atol=0)

    # Hardtanh min_val == max_val: all finite -> 0, NaN -> go
    x = torch.tensor(arr, device=device, requires_grad=True)
    y = F.hardtanh(x * 1.0, 0.5, 0.5, inplace=True)
    (g,) = torch.autograd.grad(y, x, grad_outputs=go)
    np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0], atol=0)

    # Clamp: exact boundary -> go, outside -> 0, NaN -> 0 (matches CPU & PyTorch)
    x = torch.tensor(arr, device=device, requires_grad=True)
    z = x * 1.0
    z.clamp_(-0.5, 0.5)
    (g,) = torch.autograd.grad(z, x, grad_outputs=go)
    np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0], atol=0)

    # Clamp min == max: exact match -> go, everything else (incl. NaN) -> 0
    x = torch.tensor(arr, device=device, requires_grad=True)
    z = x * 1.0
    z.clamp_(0.5, 0.5)
    (g,) = torch.autograd.grad(z, x, grad_outputs=go)
    np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0], atol=0)

    # Hardsigmoid: in-place matches out-of-place on both devices, and on CUDA
    # matches PyTorch exact boundary zero-subgradient at +-3 and NaN.
    x = torch.tensor(arr, device=device, requires_grad=True)
    x_ref = torch.tensor(arr, device=device, requires_grad=True)
    z = x * 1.0
    z.hardsigmoid_()
    (g,) = torch.autograd.grad(z, x, grad_outputs=go)
    (g_ref,) = torch.autograd.grad(F.hardsigmoid(x_ref), x_ref, grad_outputs=go)
    np.testing.assert_allclose(g.cpu().numpy(), g_ref.cpu().numpy(), rtol=1e-6, atol=1e-6)
    if device == "cuda":
        np.testing.assert_allclose(
            g.cpu().numpy(),
            [0.0, 0.0, 4.0 / 6.0, 5.0 / 6.0, 6.0 / 6.0, 0.0, 0.0, 0.0],
            rtol=1e-6, atol=1e-6,
        )

    # ELU / CELU / SELU at -inf give grad 0
    for fn in (lambda z: F.elu_(z, 1.0), lambda z: F.celu_(z, 2.0), lambda z: F.selu_(z)):
        x = torch.tensor([-float("inf"), -0.5, 0.0, 0.5, float("inf")], device=device, requires_grad=True)
        z = x * 1.0
        y = fn(z)
        (g,) = torch.autograd.grad(y.sum(), x)
        assert g.cpu().numpy()[0] == 0.0


@pytest.mark.parametrize("device", _DEVICES)
def test_chained_affine_and_noncontiguous_inplace_grad(device):
    x = torch.tensor([[-1.2, -0.4, 0.1], [0.4, 0.8, 1.5]], device=device, requires_grad=True)
    w = torch.tensor([[0.8, 1.2, -0.5], [1.0, 0.5, -0.7]], device=device, requires_grad=True)
    b = torch.tensor([0.1, -0.2, 0.3], device=device, requires_grad=True)

    z = x * w + b
    y = F.hardtanh(z, -0.5, 0.5, inplace=True)
    assert y is z
    out = y * 2.0
    gx, gw, gb = torch.autograd.grad(out.sum(), [x, w, b])

    out_ref = F.hardtanh(x * w + b, -0.5, 0.5, inplace=False) * 2.0
    gx_r, gw_r, gb_r = torch.autograd.grad(out_ref.sum(), [x, w, b])
    np.testing.assert_allclose(gx.cpu().numpy(), gx_r.cpu().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gw.cpu().numpy(), gw_r.cpu().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gb.cpu().numpy(), gb_r.cpu().numpy(), rtol=1e-6, atol=1e-6)

    # Non-contiguous slice view of non-leaf
    root = x * 1.0
    sl = root[:, ::2]
    y_sl = F.hardtanh(sl, -0.5, 0.5, inplace=True)
    assert y_sl is sl
    (g_root,) = torch.autograd.grad(root.sum(), x)
    # Columns 0 & 2 passed through hardtanh(-0.5, 0.5); column 1 untouched (grad=1)
    expected_root_g = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(g_root.cpu().numpy(), expected_root_g, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", _inplace_op_cases(), ids=lambda c: c[0])
def test_leaf_view_of_leaf_and_earlier_saved_tensor_safety(device, case):
    name, fn_ip, _, pos_only = case
    vals = _POS_VALS if pos_only else _GENERAL_VALS

    # 1. Leaf tensor requiring grad MUST raise RuntimeError
    leaf = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError):
        fn_ip(leaf)

    # 2. View of trainable leaf MUST raise RuntimeError
    leaf2 = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
    view = leaf2[:]
    with pytest.raises(RuntimeError):
        fn_ip(view)

    # 3. Earlier op saving z before in-place mutation MUST still raise RuntimeError
    x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
    z = x * 1.0
    p = z * z
    y = fn_ip(z)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(p.sum() + y.sum(), x)


@pytest.mark.parametrize("device", _DEVICES)
def test_retain_graph_and_double_backward(device):
    for name, fn_ip, fn_oop, vals in [
        ("hardtanh", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), [-1.0, -0.2, 0.2, 1.0]),
        ("elu_", lambda z: F.elu_(z, 1.0), lambda z: F.elu(z, 1.0), [-1.0, -0.2, 0.2, 1.0]),
        ("celu", lambda z: F.celu(z, 1.5, inplace=True),
         lambda z: F.celu(z, 1.5, inplace=False), [-1.0, -0.2, 0.2, 1.0]),
        ("selu", lambda z: F.selu(z, inplace=True),
         lambda z: F.selu(z, inplace=False), [-1.0, -0.2, 0.2, 1.0]),
        ("leaky_relu_", lambda z: F.leaky_relu_(z, 0.1),
         lambda z: F.leaky_relu(z, 0.1), [-1.0, -0.2, 0.2, 1.0]),
        ("rsqrt_", lambda z: z.rsqrt_(), lambda z: torch.rsqrt(z), [0.25, 0.5, 1.0, 2.0]),
    ]:
        # retain_graph=True
        x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        y = fn_ip(x * 1.0)
        (g1a,) = torch.autograd.grad(y.sum(), x, retain_graph=True)
        (g1b,) = torch.autograd.grad(y.sum(), x)
        np.testing.assert_allclose(g1a.cpu().numpy(), g1b.cpu().numpy(), rtol=1e-6, atol=1e-6)

        # Double backward (create_graph=True)
        piecewise_linear = name in ("hardtanh", "leaky_relu_")
        x_ip = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        x_oop = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        (g1_ip,) = torch.autograd.grad(fn_ip(x_ip * 1.0).sum(), x_ip, create_graph=True)
        (g2_ip,) = torch.autograd.grad(
            g1_ip.sum(), x_ip, materialize_grads=piecewise_linear,
        )
        (g1_oop,) = torch.autograd.grad(fn_oop(x_oop * 1.0).sum(), x_oop, create_graph=True)
        (g2_oop,) = torch.autograd.grad(
            g1_oop.sum(), x_oop, materialize_grads=piecewise_linear,
        )
        np.testing.assert_allclose(
            g2_ip.cpu().numpy(), g2_oop.cpu().numpy(), rtol=1e-5, atol=1e-5,
            err_msg=f"2nd-order grad mismatch for {name} on {device}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_training_peak_vram_and_no_grad_parity():
    def measure_peak(fn):
        jt.sync_all(True)
        jt.gc()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        res = fn()
        jt.sync_all(True)
        peak = torch.cuda.max_memory_allocated() - base
        del res
        jt.sync_all(True)
        jt.gc()
        return peak

    n = 4 * 1024 * 1024  # 16 MiB float32
    x0 = torch.linspace(0.25, 2.0, n, device="cuda", dtype=torch.float32)
    x0.sync()

    for name, fn_oop, fn_ip in [
        ("hardtanh", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True)),
        ("selu", lambda z: F.selu(z, inplace=False), lambda z: F.selu(z, inplace=True)),
        ("celu", lambda z: F.celu(z, 1.0, inplace=False), lambda z: F.celu(z, 1.0, inplace=True)),
        ("elu_", lambda z: F.elu(z, 1.0), lambda z: F.elu_(z, 1.0)),
        ("leaky_relu_", lambda z: F.leaky_relu(z, 0.1), lambda z: F.leaky_relu_(z, 0.1)),
        ("hardsigmoid_", lambda z: F.hardsigmoid(z), lambda z: z.hardsigmoid_()),
        ("rsqrt_", lambda z: torch.rsqrt(z), lambda z: z.rsqrt_()),
        ("clamp_", lambda z: z.clamp(-0.5, 0.5), lambda z: z.clamp_(-0.5, 0.5)),
    ]:
        def run_train(f):
            xt = x0.detach().clone().requires_grad_(True)
            y = f(xt * 1.0)
            (g,) = torch.autograd.grad(y.sum(), xt)
            return g

        # Warm up kernels
        run_train(fn_oop).sync()
        run_train(fn_ip).sync()
        jt.gc()
        peak_oop = measure_peak(lambda: run_train(fn_oop))
        peak_ip = measure_peak(lambda: run_train(fn_ip))
        assert peak_ip <= peak_oop, (
            f"{name} training peak VRAM regressed: ip={peak_ip} > oop={peak_oop}"
        )

    # Verify no_grad alias visibility & Wave 1A fusion remain intact
    with torch.no_grad():
        x = torch.randn(4, 16, 16, 16, device="cuda")
        s = torch.randn(1, 16, 1, 1, device="cuda")
        b = torch.randn(1, 16, 1, 1, device="cuda")
        z = x * s + b
        alias = z.view_as(z)
        y = F.hardtanh(z, -0.5, 0.5, inplace=True)
        assert y is z
        ref = torch.clamp(x * s + b, -0.5, 0.5)
        np.testing.assert_allclose(y.cpu().numpy(), ref.cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(alias.cpu().numpy(), ref.cpu().numpy(), rtol=1e-5, atol=1e-6)
