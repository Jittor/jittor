"""Regression tests for CUDA & CPU in-place activation and clamping autograd.

Verifies PyTorch-faithful forward, backward, higher-order backward, and
version-counter semantics across both CPU and CUDA:
- Non-leaf trainable in-place ops preserve identity (`y is z`) and live alias
  visibility (`z.view_as(z)`).
- Out-of-place ELU/CELU/SELU stay input-based with exact FP32-opmath accuracy
  on extreme negatives, `-inf`, `NaN`, and non-unit `alpha` across fp32/fp16/bf16.
- Hardsigmoid (out-of-place & in-place) preserves `1/6` at `nextafter(3.0, -inf)`
  and `0.0` at `+-3.0` and `NaN`.
- Hardtanh handles exact/non-exact fp16/bf16 bounds, `min_val == max_val`,
  `+-inf`, `NaN` input, and `NaN` bounds identically to PyTorch.
- In-place `leaky_relu_`/`elu_`/`celu_` with negative or `NaN` slope/alpha
  succeed in `no_grad` forward and raise `RuntimeError` when backward runs.
- Exact PyTorch input-mutation (`z.add_(1)`) and output-mutation (`y.add_(1)`)
  version-counter matrix for OOP & IP variants (including `reciprocal_`).
- Default double backward (`create_graph=True` without `materialize_grads`).
- Trainable leaf, view-of-leaf, and earlier saved-tensor conflicts raise
  `RuntimeError`, with zero training peak VRAM regression vs out-of-place.
"""

import math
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

_SELU_SCALE = 1.0507009873554804934193349852946
_SELU_ALPHA = 1.6732632423543772848170429916717


def _inplace_op_cases():
    return [
        ("F.hardtanh_inplace", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), False),
        ("F.hardtanh_", lambda z: F.hardtanh_(z, -0.5, 0.5),
         lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), False),
        ("nn.Hardtanh_inplace", lambda z: nn.Hardtanh(-0.5, 0.5, inplace=True)(z),
         lambda z: nn.Hardtanh(-0.5, 0.5, inplace=False)(z), False),
        ("F.relu_inplace", lambda z: F.relu(z, inplace=True), lambda z: F.relu(z), False),
        ("F.relu_", lambda z: F.relu_(z), lambda z: F.relu(z), False),
        ("torch.relu_", lambda z: torch.relu_(z), lambda z: torch.relu(z), False),
        ("tensor.relu_", lambda z: z.relu_(), lambda z: z.relu(), False),
        ("F.leaky_relu_pos", lambda z: F.leaky_relu_(z, 0.1),
         lambda z: F.leaky_relu(z, 0.1), False),
        ("F.leaky_relu_zero", lambda z: F.leaky_relu_(z, 0.0),
         lambda z: F.leaky_relu(z, 0.0), False),
        ("F.elu_pos", lambda z: F.elu_(z, 1.0), lambda z: F.elu(z, 1.0), False),
        ("F.elu_zero", lambda z: F.elu_(z, 0.0), lambda z: F.elu(z, 0.0), False),
        ("F.celu_inplace", lambda z: F.celu(z, 1.0, inplace=True),
         lambda z: F.celu(z, 1.0, inplace=False), False),
        ("F.celu_alpha2", lambda z: F.celu(z, 2.0, inplace=True),
         lambda z: F.celu(z, 2.0, inplace=False), False),
        ("F.celu_", lambda z: F.celu_(z, 1.0),
         lambda z: F.celu(z, 1.0, inplace=False), False),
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
        ("tensor.reciprocal_", lambda z: z.reciprocal_(),
         lambda z: torch.reciprocal(z), True),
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_cuda_oop_elu_celu_selu_analytic_precision_and_nan(dtype):
    """Independent analytic / LibTorch reference check for OOP ELU/CELU/SELU.

    Guards against P0.1 (output-rounding cancellation in OOP ELU/CELU/SELU on
    deep negatives / `-inf` / non-unit alpha) and P1.3 (`NaN` branch selection).
    """
    vals = [-20.0, -10.0, -8.0, -float("inf"), 0.0, float("nan")]
    x = torch.tensor(vals, device="cuda", dtype=dtype, requires_grad=True)
    xq = x.detach().float().cpu().numpy()

    def quant(arr):
        return torch.tensor(arr, dtype=dtype).float().numpy()

    # Exact analytic derivatives in FP32 opmath, then rounded to target dtype:
    # ELU(alpha=1.1): 1.1 * exp(x) for x <= 0, 1.0 for x > 0 or NaN
    elu_ref = quant([1.1 * math.exp(float(v)) if v <= 0.0 else 1.0 for v in xq])
    (g_elu,) = torch.autograd.grad(F.elu(x, 1.1).sum(), x)
    np.testing.assert_allclose(
        g_elu.float().cpu().numpy(), elu_ref,
        rtol=(1e-5 if dtype == torch.float32 else 2e-2),
        atol=(1e-12 if dtype == torch.float32 else 1e-7),
    )
    # Specifically verify non-zero & strictly positive gradients at -10/-8 (and -20 for f32/bf16)
    g_elu_np = g_elu.float().cpu().numpy()
    assert g_elu_np[1] > 0.0 and g_elu_np[2] > 0.0
    if dtype in (torch.float32, torch.bfloat16):
        assert g_elu_np[0] > 0.0
    assert g_elu_np[3] == 0.0  # -inf
    assert g_elu_np[5] == 1.0  # NaN -> positive branch

    # CELU(alpha=1.1): exp(x / 1.1) for x <= 0, 1.0 for x > 0 or NaN
    celu_ref = quant([math.exp(float(v) / 1.1) if v <= 0.0 else 1.0 for v in xq])
    (g_celu,) = torch.autograd.grad(F.celu(x, 1.1).sum(), x)
    np.testing.assert_allclose(
        g_celu.float().cpu().numpy(), celu_ref,
        rtol=(1e-5 if dtype == torch.float32 else 2e-2),
        atol=(1e-12 if dtype == torch.float32 else 1e-7),
    )
    assert g_celu.float().cpu().numpy()[3] == 0.0
    assert g_celu.float().cpu().numpy()[5] == 1.0

    # SELU: s * a * exp(x) for x <= 0, s for x > 0 or NaN
    sa = _SELU_SCALE * _SELU_ALPHA
    selu_ref = quant([sa * math.exp(float(v)) if v <= 0.0 else _SELU_SCALE for v in xq])
    (g_selu,) = torch.autograd.grad(F.selu(x).sum(), x)
    np.testing.assert_allclose(
        g_selu.float().cpu().numpy(), selu_ref,
        rtol=(1e-5 if dtype == torch.float32 else 2e-2),
        atol=(1e-12 if dtype == torch.float32 else 1e-7),
    )
    assert g_selu.float().cpu().numpy()[3] == 0.0
    np.testing.assert_allclose(g_selu.float().cpu().numpy()[5], quant([_SELU_SCALE])[0], atol=0)

    # In-place ELU/CELU/SELU must also send NaN to the positive branch (P1.3)
    for fn, exp_nan in (
        (lambda z: F.elu_(z, 1.1), 1.0),
        (lambda z: F.celu(z, 1.1, inplace=True), 1.0),
        (lambda z: F.selu(z, inplace=True), quant([_SELU_SCALE])[0]),
    ):
        (g_ip,) = torch.autograd.grad(fn(x * 1.0).sum(), x)
        np.testing.assert_allclose(g_ip.float().cpu().numpy()[5], exp_nan, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_elu_oop_nan_grad(dtype):
    """P2.1: CPU out-of-place F.elu sends NaN to the positive branch (grad=1.0), matching CUDA & in-place."""
    x = torch.tensor([-1.0, 0.0, 1.0, float("nan")], device="cpu", dtype=dtype, requires_grad=True)
    (g_oop,) = torch.autograd.grad(F.elu(x, 1.1).sum(), x)
    (g_ip,) = torch.autograd.grad(F.elu_(x * 1.0, 1.1).sum(), x)
    np.testing.assert_allclose(g_oop.float().numpy()[3], 1.0, atol=0)
    np.testing.assert_allclose(g_ip.float().numpy()[3], 1.0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_hardsigmoid_nextafter_three_exact_grad(device):
    """P0.2: x = nextafter(3.0, -inf) rounds y to 1.0 in fp32 yet must keep grad 1/6."""
    v = float(np.nextafter(np.float32(3.0), np.float32(-np.inf)))
    for fn in (lambda z: F.hardsigmoid(z), lambda z: z.hardsigmoid_()):
        x = torch.tensor([v, 3.0], device=device, dtype=torch.float32, requires_grad=True)
        y = fn(x * 1.0)
        (g,) = torch.autograd.grad(y.sum(), x)
        # Interior predecessor of 3.0 must always retain slope 1/6 on both CPU and CUDA.
        np.testing.assert_allclose(g.cpu().numpy()[0], 1.0 / 6.0, rtol=1e-6, atol=1e-7)
    # Explicit strict check on both endpoints for CUDA OOP, CUDA IP, and CPU IP
    for label, fn in (("ip", lambda z: z.hardsigmoid_()),) + (
        (("oop", lambda z: F.hardsigmoid(z)),) if device == "cuda" else ()
    ):
        x = torch.tensor([v, 3.0, -3.0, float("nan")], device=device, dtype=torch.float32, requires_grad=True)
        (g,) = torch.autograd.grad(fn(x * 1.0).sum(), x)
        np.testing.assert_allclose(
            g.cpu().numpy(), [1.0 / 6.0, 0.0, 0.0, 0.0], rtol=1e-6, atol=1e-7,
            err_msg=f"hardsigmoid {label} on {device}",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_hardtanh_inplace_nonexact_half_and_nan_bounds(device):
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

    # P1.4: NaN bounds produce all-NaN forward output and exact PyTorch gradients
    for lo, hi, exp_g in (
        (float("nan"), 1.0, [1.0, 1.0, 0.0, 1.0]),
        (-1.0, float("nan"), [0.0, 1.0, 1.0, 1.0]),
        (float("nan"), float("nan"), [1.0, 1.0, 1.0, 1.0]),
    ):
        for inplace in (False, True):
            x = torch.tensor([-1.0, 0.0, 1.0, float("nan")], device=device, requires_grad=True)
            y_nan = F.hardtanh(x * 1.0, lo, hi, inplace=inplace)
            assert np.all(np.isnan(y_nan.detach().cpu().numpy()))
            (g_nan,) = torch.autograd.grad(y_nan.sum(), x)
            np.testing.assert_allclose(g_nan.cpu().numpy(), exp_g, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_inplace_negative_and_nan_slope_rejected_on_backward(device):
    """P1.4 + P1.5: Match PyTorch: negative or NaN slope/alpha fails on backward, succeeds in no_grad."""
    cases = [
        ("leaky_relu_(-0.1)", lambda z: F.leaky_relu_(z, -0.1)),
        ("leaky_relu_(nan)", lambda z: F.leaky_relu_(z, float("nan"))),
        ("elu_(-1.0)", lambda z: F.elu_(z, -1.0)),
        ("elu_(nan)", lambda z: F.elu_(z, float("nan"))),
        ("celu_(-1.0)", lambda z: F.celu_(z, -1.0)),
        ("celu_(nan)", lambda z: F.celu_(z, float("nan"))),
        ("celu(inplace=True,-1)", lambda z: F.celu(z, -1.0, inplace=True)),
    ]
    for name, fn in cases:
        # Forward under no_grad must succeed
        with torch.no_grad():
            z0 = torch.tensor([-1.0, 0.0, 1.0], device=device)
            assert fn(z0) is z0
        # Backward must raise RuntimeError
        x = torch.tensor([-1.0, 0.0, 1.0], device=device, requires_grad=True)
        y = fn(x * 1.0)
        with pytest.raises(RuntimeError):
            torch.autograd.grad(y.sum(), x)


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

    # Hardsigmoid in-place: (-3, 3) -> go / 6, saturated and NaN -> 0 on both devices
    x = torch.tensor(arr, device=device, requires_grad=True)
    z = x * 1.0
    z.hardsigmoid_()
    (g,) = torch.autograd.grad(z, x, grad_outputs=go)
    np.testing.assert_allclose(
        g.cpu().numpy(),
        [0.0, 0.0, 4.0 / 6.0, 5.0 / 6.0, 6.0 / 6.0, 0.0, 0.0, 0.0],
        rtol=1e-6, atol=1e-6,
    )

    # ELU / CELU / SELU at -inf give grad 0 and at NaN give positive branch
    for fn, exp_nan in (
        (lambda z: F.elu_(z, 1.0), 1.0),
        (lambda z: F.celu_(z, 2.0), 1.0),
        (lambda z: F.selu_(z), _SELU_SCALE),
    ):
        x = torch.tensor([-float("inf"), -0.5, 0.0, 0.5, float("inf"), float("nan")], device=device, requires_grad=True)
        z = x * 1.0
        y = fn(z)
        (g,) = torch.autograd.grad(y.sum(), x)
        g_np = g.cpu().numpy()
        assert g_np[0] == 0.0
        np.testing.assert_allclose(g_np[5], exp_nan, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "view_kind,mutate_base",
    [
        ("contiguous", False),
        ("view_flat", False),
        ("view_flat", True),
        ("transpose", False),
        ("transpose", True),
        ("strided_slice", False),
        ("strided_slice", True),
    ],
)
def test_cuda_pytorch_version_counter_mutation_matrix(view_kind, mutate_base):
    """P1.1 + P1.6 + view P1.2: Exact PyTorch input/output mutation contract across contiguous & strided views."""

    def make_input():
        x = torch.tensor(
            [[0.25, 0.5, 0.75, 1.0], [1.25, 0.4, 0.8, 1.5]],
            device="cuda",
            requires_grad=True,
        )
        base = x * 1.0
        if view_kind == "contiguous":
            return x, base, base
        if view_kind == "view_flat":
            return x, base, base.view(-1)
        if view_kind == "transpose":
            return x, base, base.t()
        return x, base, base[:, ::2]

    # Output mutation (y.add_(1.0) or base.add_(1.0) for in-place ops) after op:
    output_mut_cases = [
        ("hardtanh_oop", False, lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), False),
        ("hardtanh_ip", True, lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True), False),
        ("hardsigmoid_oop", False, lambda z: F.hardsigmoid(z), False),
        ("hardsigmoid_ip", True, lambda z: z.hardsigmoid_(), False),
        ("leaky_relu_oop", False, lambda z: F.leaky_relu(z, 0.1), False),
        ("leaky_relu_ip", True, lambda z: F.leaky_relu_(z, 0.1), True),
        ("elu_oop", False, lambda z: F.elu(z, 1.1), False),
        ("elu_ip", True, lambda z: F.elu_(z, 1.1), True),
        ("celu_oop", False, lambda z: F.celu(z, 1.1, inplace=False), False),
        ("celu_ip", True, lambda z: F.celu(z, 1.1, inplace=True), True),
        ("selu_oop", False, lambda z: F.selu(z, inplace=False), False),
        ("selu_ip", True, lambda z: F.selu(z, inplace=True), True),
        ("clamp_oop", False, lambda z: z.clamp(-0.5, 0.5), False),
        ("clamp_ip", True, lambda z: z.clamp_(-0.5, 0.5), False),
        ("reciprocal_oop", False, lambda z: torch.reciprocal(z), True),
        ("reciprocal_ip", True, lambda z: z.reciprocal_(), True),
        ("rsqrt_oop", False, lambda z: torch.rsqrt(z), True),
        ("rsqrt_ip", True, lambda z: z.rsqrt_(), True),
        ("exp2_oop", False, lambda z: torch.exp2(z), True),
        ("expm1_oop", False, lambda z: torch.expm1(z), True),
    ]
    for name, is_ip, fn, expect_err in output_mut_cases:
        if mutate_base and not is_ip:
            continue  # mutating base after an OOP op is an input mutation (tested below)
        x, base, z = make_input()
        y = fn(z)
        target = base if mutate_base else y
        target.add_(1.0)
        if expect_err:
            with pytest.raises(RuntimeError, match="inplace"):
                torch.autograd.grad(y.sum(), x)
        else:
            (g,) = torch.autograd.grad(y.sum(), x)
            assert g.shape == x.shape

    # Input mutation (z.add_(1.0) or base.add_(1.0)) after out-of-place op:
    input_mut_cases = [
        ("hardtanh_oop", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False), True),
        ("hardsigmoid_oop", lambda z: F.hardsigmoid(z), True),
        ("leaky_relu_oop", lambda z: F.leaky_relu(z, 0.1), True),
        ("elu_oop", lambda z: F.elu(z, 1.1), True),
        ("celu_oop", lambda z: F.celu(z, 1.1, inplace=False), True),
        ("selu_oop", lambda z: F.selu(z, inplace=False), True),
        ("clamp_oop", lambda z: z.clamp(-0.5, 0.5), True),
        ("reciprocal_oop", lambda z: torch.reciprocal(z), False),
        ("rsqrt_oop", lambda z: torch.rsqrt(z), False),
        ("exp2_oop", lambda z: torch.exp2(z), False),
        ("expm1_oop", lambda z: torch.expm1(z), False),
    ]
    for name, fn, expect_err in input_mut_cases:
        x, base, z = make_input()
        y = fn(z)
        target = base if mutate_base else z
        target.add_(1.0)
        if expect_err:
            with pytest.raises(RuntimeError, match="inplace"):
                torch.autograd.grad(y.sum(), x)
        else:
            (g,) = torch.autograd.grad(y.sum(), x)
            assert g.shape == x.shape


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
def test_retain_graph_and_default_double_backward(device):
    """P1.2: Default create_graph=True (NO materialize_grads) matches analytic 2nd derivatives."""
    cases = [
        ("hardtanh_oop", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=False),
         [-1.0, -0.2, 0.2, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ("hardtanh_ip", lambda z: F.hardtanh(z, -0.5, 0.5, inplace=True),
         [-1.0, -0.2, 0.2, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ("leaky_relu_ip", lambda z: F.leaky_relu_(z, 0.1),
         [-1.0, -0.2, 0.2, 1.0], [0.0, 0.0, 0.0, 0.0]),
        ("elu_ip", lambda z: F.elu_(z, 1.0),
         [-1.0, -0.2, 0.2, 1.0], [math.exp(-1.0), math.exp(-0.2), 0.0, 0.0]),
        ("celu_oop", lambda z: F.celu(z, 1.5, inplace=False),
         [-1.0, -0.2, 0.2, 1.0], [math.exp(-1.0 / 1.5) / 1.5, math.exp(-0.2 / 1.5) / 1.5, 0.0, 0.0]),
        ("celu_ip", lambda z: F.celu(z, 1.5, inplace=True),
         [-1.0, -0.2, 0.2, 1.0], [math.exp(-1.0 / 1.5) / 1.5, math.exp(-0.2 / 1.5) / 1.5, 0.0, 0.0]),
        ("selu_oop", lambda z: F.selu(z, inplace=False),
         [-1.0, -0.2, 0.2, 1.0],
         [_SELU_SCALE * _SELU_ALPHA * math.exp(-1.0), _SELU_SCALE * _SELU_ALPHA * math.exp(-0.2), 0.0, 0.0]),
        ("selu_ip", lambda z: F.selu(z, inplace=True),
         [-1.0, -0.2, 0.2, 1.0],
         [_SELU_SCALE * _SELU_ALPHA * math.exp(-1.0), _SELU_SCALE * _SELU_ALPHA * math.exp(-0.2), 0.0, 0.0]),
        ("rsqrt_ip", lambda z: z.rsqrt_(),
         [0.25, 0.5, 1.0, 2.0], [0.75 * (v ** -2.5) for v in (0.25, 0.5, 1.0, 2.0)]),
        ("reciprocal_ip", lambda z: z.reciprocal_(),
         [0.25, 0.5, 1.0, 2.0], [2.0 / (v ** 3) for v in (0.25, 0.5, 1.0, 2.0)]),
    ]
    if device == "cuda":
        cases.extend([
            ("leaky_relu_oop", lambda z: F.leaky_relu(z, 0.1),
             [-1.0, -0.2, 0.2, 1.0], [0.0, 0.0, 0.0, 0.0]),
            ("elu_oop", lambda z: F.elu(z, 1.0),
             [-1.0, -0.2, 0.2, 1.0], [math.exp(-1.0), math.exp(-0.2), 0.0, 0.0]),
            ("exp2_oop", lambda z: torch.exp2(z),
             [-1.0, 0.0, 1.0, 2.0], [(math.log(2.0) ** 2) * (2.0 ** v) for v in (-1.0, 0.0, 1.0, 2.0)]),
            ("expm1_oop", lambda z: torch.expm1(z),
             [-1.0, 0.0, 1.0, 2.0], [math.exp(v) for v in (-1.0, 0.0, 1.0, 2.0)]),
        ])

    for name, fn, vals, exp_g2 in cases:
        # retain_graph=True
        x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        y = fn(x * 1.0)
        (g1a,) = torch.autograd.grad(y.sum(), x, retain_graph=True)
        (g1b,) = torch.autograd.grad(y.sum(), x)
        np.testing.assert_allclose(g1a.cpu().numpy(), g1b.cpu().numpy(), rtol=1e-6, atol=1e-6)

        # Default double backward (NO materialize_grads!)
        x2 = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        (g1,) = torch.autograd.grad(fn(x2 * 1.0).sum(), x2, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), x2)
        np.testing.assert_allclose(
            g2.cpu().numpy(), exp_g2, rtol=1e-5, atol=1e-5,
            err_msg=f"2nd-order grad mismatch for {name} on {device}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_elu_family_extreme_and_zero_boundary_double_backward():
    """P1.1: ELU/CELU/SELU 2nd derivatives at +-0.0, large positives, +-inf, NaN, and small CELU alpha."""
    vals = [-0.0, 0.0, 1.0, 100.0, float("inf"), float("-inf"), float("nan")]
    zero_expected = [0.0] * len(vals)
    cases = [
        ("elu_oop_a1", lambda z: F.elu(z, 1.0)),
        ("elu_ip_a1", lambda z: F.elu_(z, 1.0)),
        ("elu_oop_a1.5", lambda z: F.elu(z, 1.5)),
        ("elu_ip_a1.5", lambda z: F.elu_(z, 1.5)),
        ("celu_oop_a0.01", lambda z: F.celu(z, 0.01, inplace=False)),
        ("celu_ip_a0.01", lambda z: F.celu(z, 0.01, inplace=True)),
        ("selu_oop", lambda z: F.selu(z, inplace=False)),
        ("selu_ip", lambda z: F.selu(z, inplace=True)),
    ]
    for name, fn in cases:
        x = torch.tensor(vals, device="cuda", dtype=torch.float32, requires_grad=True)
        y = fn(x * 1.0)
        (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), x)
        np.testing.assert_allclose(
            g2.cpu().numpy(), zero_expected, rtol=0, atol=0,
            err_msg=f"extreme/zero 2nd deriv mismatch for {name}: got {g2.cpu().numpy()}",
        )

    # Also verify strictly negative inputs + nonlinear loss (y*y).sum() at +-0.0
    for name, fn, alpha, scale in (
        ("elu_oop", lambda z: F.elu(z, 1.1), 1.1, 1.0),
        ("elu_ip", lambda z: F.elu_(z, 1.1), 1.1, 1.0),
        ("celu_oop", lambda z: F.celu(z, 0.01, inplace=False), 0.01, 1.0),
        ("celu_ip", lambda z: F.celu(z, 0.01, inplace=True), 0.01, 1.0),
        ("selu_oop", lambda z: F.selu(z, inplace=False), _SELU_ALPHA, _SELU_SCALE),
        ("selu_ip", lambda z: F.selu(z, inplace=True), _SELU_ALPHA, _SELU_SCALE),
    ):
        x = torch.tensor([-0.0, 0.0], device="cuda", dtype=torch.float32, requires_grad=True)
        y = fn(x * 1.0)
        (g1,) = torch.autograd.grad((y * y).sum(), x, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), x)
        d1 = 1.0 if name.startswith("celu") else (scale * alpha)
        exp_nl = [2.0 * d1 * d1, 2.0 * d1 * d1]
        np.testing.assert_allclose(
            g2.cpu().numpy(), exp_nl, rtol=1e-5, atol=1e-5,
            err_msg=f"nonlinear 2nd deriv at +-0 mismatch for {name}",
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
        ("reciprocal_", lambda z: torch.reciprocal(z), lambda z: z.reciprocal_()),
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
