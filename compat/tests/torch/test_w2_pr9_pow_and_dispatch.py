from __future__ import annotations

import os
import subprocess
import sys
import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import check_accelerator, require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _acl_supports_bf16() -> bool:
    if not check_accelerator("acl", backend=jt).enabled:
        return True
    from jittor.backends.acl.kernels._soc import supports_bfloat16
    return bool(supports_bfloat16())


def _flag_ctx(dev: str):
    if dev in ("cuda", "npu"):
        return jt.flag_scope(use_cuda=1)
    return jt.flag_scope(use_cuda=0)


def _assert_pow_grad_fn_provenance(y, dt):
    assert y.grad_fn is not None
    name = y.grad_fn.name()
    if dt in (torch.float16, torch.bfloat16) and name == "ToCopyBackward0":
        # Half scalar pow promotes natively to float32 and casts back to half.
        assert len(y.grad_fn.next_functions) == 1
        inner = y.grad_fn.next_functions[0][0]
        assert inner is not None and inner.name() == "PowBackward0"
        assert len(inner.next_functions) == 1
    else:
        assert name == "PowBackward0"
        assert len(y.grad_fn.next_functions) == 1


@pytest.mark.parametrize("dev", ["cpu", "cuda", "npu"])
def test_pow_scalar_exponents_fwd_bwd_and_autograd_provenance(dev):
    if dev == "cuda":
        require_accelerator("cuda")
        if check_accelerator("acl", backend=jt).enabled:
            pytest.skip("CUDA-only case skipped on ACL backend")
    elif dev == "npu":
        require_accelerator("acl")

    dtypes = [torch.float32, torch.float16]
    if dev != "npu" or _acl_supports_bf16():
        dtypes.append(torch.bfloat16)
    if dev != "npu":
        dtypes.append(torch.float64)

    with _flag_ctx(dev), forbid_backend_fallbacks():
        for dt in dtypes:
            tol = 1e-2 if dt in (torch.float16, torch.bfloat16) else 1e-5
            base_vals = np.array([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5], dtype=np.float32)
            for exp in (0, 1, 2, 3, 1.0, 2.0, 3.0, -1, 4):
                vals = base_vals.copy()
                if exp < 0:
                    vals[vals == 0.0] = 0.75
                x = torch.tensor(vals, device=dev, dtype=dt, requires_grad=True)
                y = x.pow(exp)
                _assert_pow_grad_fn_provenance(y, dt)
                loss = y.float().sum()
                loss.backward()

                x_np = x.detach().float().cpu().numpy().astype(np.float64)
                y_np = y.detach().float().cpu().numpy().astype(np.float64)
                g_np = x.grad.detach().float().cpu().numpy().astype(np.float64)

                ref_y = np.power(x_np, exp)
                if exp == 0:
                    ref_g = np.zeros_like(x_np)
                elif exp == 1:
                    ref_g = np.ones_like(x_np)
                else:
                    ref_g = exp * np.power(x_np, exp - 1)

                np.testing.assert_allclose(y_np, ref_y, rtol=tol, atol=tol)
                np.testing.assert_allclose(g_np, ref_g, rtol=tol, atol=tol)


@pytest.mark.parametrize("dev", ["cpu", "cuda", "npu"])
def test_pow_higher_order_grad_hooks_inplace_broadcast_and_complex(dev):
    if dev == "cuda":
        require_accelerator("cuda")
        if check_accelerator("acl", backend=jt).enabled:
            pytest.skip("CUDA-only case skipped on ACL backend")
    elif dev == "npu":
        require_accelerator("acl")

    with _flag_ctx(dev), forbid_backend_fallbacks():
        # Higher-order derivatives for exp in (1, 1.0, 2, 3) including x == 0
        x = torch.tensor([-2.0, 0.0, 1.5, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        for exp, ref_g1, ref_g2 in (
            (1, np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0])),
            (1.0, np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0])),
            (2, np.array([-4.0, 0.0, 3.0, 6.0]), np.array([2.0, 2.0, 2.0, 2.0])),
            (3, np.array([12.0, 0.0, 6.75, 27.0]), np.array([-12.0, 0.0, 9.0, 18.0])),
        ):
            y = (x ** exp).sum()
            (g1,) = torch.autograd.grad(y, x, create_graph=True)
            assert g1.requires_grad, f"pow({exp}) first grad must retain graph for create_graph=True"
            np.testing.assert_allclose(g1.detach().cpu().numpy(), ref_g1, rtol=1e-5, atol=1e-5)
            (g2,) = torch.autograd.grad(g1.sum(), x)
            np.testing.assert_allclose(g2.detach().cpu().numpy(), ref_g2, rtol=1e-5, atol=1e-5)

        # pow(0) matches PyTorch 2.11: finite zero gradient (even at x == 0)
        x0 = torch.tensor([0.0, -2.0, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        (g0,) = torch.autograd.grad((x0 ** 0).sum(), x0, create_graph=True)
        np.testing.assert_allclose(g0.detach().cpu().numpy(), np.zeros(3), rtol=1e-6, atol=1e-6)

        # saved_tensors_hooks must still pack/unpack x for x ** 2
        events = []
        def pack(t):
            events.append("pack")
            return t
        def unpack(t):
            events.append("unpack")
            return t

        x2 = torch.tensor([1.0, -2.0, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            out = (x2 ** 2).sum()
        out.backward()
        assert "pack" in events and "unpack" in events
        np.testing.assert_allclose(x2.grad.cpu().numpy(), np.array([2.0, -4.0, 6.0]), rtol=1e-5, atol=1e-5)

        # In-place mutation of x after x ** 2 must raise version-counter RuntimeError
        x_ip = torch.tensor([1.0, 2.0, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        z_ip = (x_ip.clone() ** 2)
        base_ip = x_ip.clone()
        y_ip = base_ip ** 2
        base_ip.add_(1.0)
        with pytest.raises(RuntimeError, match="inplace"):
            y_ip.sum().backward()
        _ = z_ip

        # Broadcasted upstream gradient: x shape [1, 4], upstream grad [3, 4]
        xb = torch.tensor([[1.0, -2.0, 0.5, 3.0]], device=dev, dtype=torch.float32, requires_grad=True)
        w = torch.tensor([[1.0], [2.0], [3.0]], device=dev, dtype=torch.float32)
        ((xb ** 2) * w).sum().backward()
        # sum(w) = 6 -> grad = 6 * 2 * xb
        np.testing.assert_allclose(xb.grad.cpu().numpy(), 12.0 * xb.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

        # Tensor exponent keeps PowBackward1 and handles dynamic exponent == 0 without NaN
        xt = torch.tensor([0.0, -2.0, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        et = torch.tensor([0.0, 2.0, 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        zt = xt ** et
        assert zt.grad_fn.name() == "PowBackward1"
        zt.sum().backward()
        assert np.all(np.isfinite(xt.grad.cpu().numpy()))
        np.testing.assert_allclose(xt.grad.cpu().numpy(), np.array([0.0, -4.0, 27.0]), rtol=1e-5, atol=1e-5)

        # Complex pow regression (CPU & CUDA; ACL has no complex Pow)
        if dev != "npu":
            xc = torch.tensor([1.0 + 2.0j, -1.5 + 0.5j], device=dev, dtype=torch.complex64, requires_grad=True)
            yc = xc ** 2
            yc.real.sum().backward()
            # d/dz Re(z^2) -> Wirtinger grad = conj(2z) = 2 * conj(z)
            ref_gc = 2.0 * np.conj(xc.detach().cpu().numpy())
            np.testing.assert_allclose(xc.grad.cpu().numpy(), ref_gc, rtol=1e-5, atol=1e-5)


def _run_cuda_native_pow_probe(mode: str):
    """Run native CUDA pow checks in an isolated subprocess to guarantee no cross-mode cache reuse."""
    probe_code = r"""
import os, sys, numpy as np, jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

mode = sys.argv[1]
use_nvrtc = 1 if mode == "nvrtc" else 0
jit_tier = "0" if mode == "tier0" else "1"

def _gpu_var(np_arr, jt_dt):
    v = jt.array(np_arr, dtype=jt_dt)
    v.sync()
    return v

with jt.flag_scope(use_cuda=1, use_nvrtc=use_nvrtc, jit_tier=jit_tier), forbid_backend_fallbacks():
    # P1-2: float64 output from float64 base + int64/uint64 tensor exponent, plus
    # native (non-amp) float32 base + int64/uint64 tensor exponent -> float64.
    bf64_exp = _gpu_var(np.array([2.0, -2.0], dtype=np.float64), "float64")
    ei64 = _gpu_var(np.array([128, 129], dtype=np.int64), "int64")
    eu64 = _gpu_var(np.array([128, 129], dtype=np.uint64), "uint64")
    exp_list = (ei64,) if mode == "tier0" else (ei64, eu64)

    # Bracket the core pow executions directly to verify NVRTC / Tier-0 dispatch
    nvrtc_before = jt.core._nvrtc_stats()[3] if mode == "nvrtc" else 0
    tier0_before = jt.core._jit_tier_stats()[2] if mode == "tier0" else 0

    for exp_arr in exp_list:
        out64 = jt.core.ops.pow(bf64_exp, exp_arr)
        assert str(out64.dtype) == "float64"
        out64_np = out64.numpy()
        assert np.all(np.isfinite(out64_np))
        np.testing.assert_allclose(out64_np, np.array([2.0 ** 128, -(2.0 ** 129)], dtype=np.float64), rtol=1e-12)

    with jt.flag_scope(amp_reg=0):
        bf = _gpu_var(np.array([2.0, -2.0], dtype=np.float32), "float32")
        for exp_arr in exp_list:
            out_mix = jt.core.ops.pow(bf, exp_arr)
            assert str(out_mix.dtype) == "float64"
            out_mix_np = out_mix.numpy()
            assert np.all(np.isfinite(out_mix_np))
            np.testing.assert_allclose(out_mix_np, np.array([2.0 ** 128, -(2.0 ** 129)], dtype=np.float64), rtol=1e-12)

    # Exact odd parity for float64 base + int64 exponent > 2^53 (NVCC, NVRTC, and Tier-0)
    big_i64_odd = (1 << 54) + 1
    bf64 = _gpu_var(np.array([-1.0, -0.0, 1.0], dtype=np.float64), "float64")
    e_big64 = _gpu_var(np.array([big_i64_odd, big_i64_odd, big_i64_odd], dtype=np.int64), "int64")
    y_big64 = jt.core.ops.pow(bf64, e_big64).numpy()
    assert y_big64[0] == -1.0 and y_big64[1] == 0.0 and np.signbit(y_big64[1]) and y_big64[2] == 1.0

    # Round-3/4 P1-2: int32/int8 bases raised to int64 scalars (1<<32, (1<<53)+1, (1<<54)+1)
    # must neither truncate to int32 nor lose odd parity above 2^53.
    for np_idt, jt_idt in ((np.int32, "int32"), (np.int8, "int8")):
        xi = _gpu_var(np.array([-1, 0, 1], dtype=np_idt), jt_idt)
        np.testing.assert_array_equal(jt.core.ops.pow(xi, 1 << 32).numpy(), np.array([1, 0, 1], dtype=np_idt))
        np.testing.assert_array_equal(jt.core.ops.pow(xi, (1 << 53) + 1).numpy(), np.array([-1, 0, 1], dtype=np_idt))
        np.testing.assert_array_equal(jt.core.ops.pow(xi, (1 << 54) + 1).numpy(), np.array([-1, 0, 1], dtype=np_idt))
    # Round-5 P1-1: exact int64 arithmetic matches across Tier-0, NVCC, and NVRTC
    xi64_3 = _gpu_var(np.array([3], dtype=np.int64), "int64")
    ei64_34 = _gpu_var(np.array([34], dtype=np.int64), "int64")
    assert int(jt.core.ops.pow(xi64_3, ei64_34).numpy()[0]) == 3 ** 34
    big_id = (1 << 53) + 1
    xi64_id = _gpu_var(np.array([big_id], dtype=np.int64), "int64")
    ei64_1 = _gpu_var(np.array([1], dtype=np.int64), "int64")
    assert int(jt.core.ops.pow(xi64_id, ei64_1).numpy()[0]) == big_id

    # Float32 / float16 / bfloat16 bases with large odd int32 exponents (+-2000000001)
    big_odd = 2000000001
    for jt_dt in ("float32", "float16", "bfloat16"):
        x = jt.array(np.array([-0.0, 0.0, -1.0, 1.0, -2.0, float("-inf"), float("inf"), float("nan")], dtype=np.float32), dtype="float32").cast(jt_dt)
        x.sync()
        y0 = jt.core.ops.pow(x, 0).float32().numpy()
        np.testing.assert_array_equal(y0, np.ones(8, dtype=np.float32))
        y2 = jt.core.ops.pow(x, 2).float32().numpy()
        assert y2[0] == 0.0 and not np.signbit(y2[0])
        assert y2[4] == 4.0 and np.isposinf(y2[5]) and np.isnan(y2[7])
        y3 = jt.core.ops.pow(x, 3).float32().numpy()
        assert y3[0] == 0.0 and np.signbit(y3[0])
        assert y3[4] == -8.0 and np.isneginf(y3[5]) and np.isnan(y3[7])

        e_pos = _gpu_var(np.array([big_odd] * 4, dtype=np.int32), "int32")
        e_neg = _gpu_var(np.array([-big_odd] * 4, dtype=np.int32), "int32")
        sub = jt.array(np.array([-0.0, 0.0, -1.0, float("-inf")], dtype=np.float32), dtype="float32").cast(jt_dt)
        sub.sync()
        yp = jt.core.ops.pow(sub, e_pos).float32().numpy()
        assert yp[0] == 0.0 and np.signbit(yp[0]), f"{mode} {jt_dt} (-0.0)**+big_odd sign failed"
        assert yp[1] == 0.0 and not np.signbit(yp[1])
        assert yp[2] == -1.0, f"{mode} {jt_dt} (-1.0)**+big_odd failed: {yp[2]}"
        assert np.isneginf(yp[3]), f"{mode} {jt_dt} (-inf)**+big_odd failed: {yp[3]}"

        yn = jt.core.ops.pow(sub, e_neg).float32().numpy()
        assert np.isneginf(yn[0]), f"{mode} {jt_dt} (-0.0)**-big_odd failed: {yn[0]}"
        assert np.isposinf(yn[1])
        assert yn[2] == -1.0, f"{mode} {jt_dt} (-1.0)**-big_odd failed: {yn[2]}"
        assert yn[3] == 0.0 and np.signbit(yn[3]), f"{mode} {jt_dt} (-inf)**-big_odd failed: {yn[3]}"

    if mode == "nvrtc":
        nvrtc_after = jt.core._nvrtc_stats()[3]
        assert nvrtc_after > nvrtc_before, f"Expected NVRTC pow launches to increase: {nvrtc_before} -> {nvrtc_after}"
        print(f"NVRTC_POW_LAUNCHES_OK {nvrtc_before}->{nvrtc_after}")
    elif mode == "tier0":
        tier0_after = jt.core._jit_tier_stats()[2]
        assert tier0_after > tier0_before, f"Expected Tier-0 pow executions to increase: {tier0_before} -> {tier0_after}"
        print(f"TIER0_POW_EXECS_OK {tier0_before}->{tier0_after}")

    # Direct native uint8 tensor exponent on float32
    xu = _gpu_var(np.array([-2.0, -0.0, 3.0], dtype=np.float32), "float32")
    eu = _gpu_var(np.array([3, 3, 2], dtype=np.uint8), "uint8")
    yu = jt.core.ops.pow(xu, eu).numpy()
    assert yu[0] == -8.0 and yu[1] == 0.0 and np.signbit(yu[1]) and yu[2] == 9.0

    # Round-3 P1-1: Second derivative for ordinary int64 tensor exponent [2, 2, 2]
    # on bases in [0, 1) must be [2, 2, 2] (no NaN from inactive INT64_MIN branch).
    for base_dt in ("float32", "float64"):
        xh2 = _gpu_var(np.array([0.0, 0.5, 1.5], dtype=np.float64 if base_dt == "float64" else np.float32), base_dt)
        eh2 = _gpu_var(np.array([2, 2, 2], dtype=np.int64), "int64")
        g1 = jt.grad(jt.core.ops.pow(xh2, eh2).sum(), xh2)
        g2 = jt.grad(g1.sum(), xh2).numpy()
        np.testing.assert_allclose(g2, np.array([2.0, 2.0, 2.0]), rtol=1e-5, atol=1e-5)

    # P1-1 / P1-4 / P2-3: INT32_MIN and INT64_MIN backward must NOT signed-overflow to +inf.
    int32_min = -2147483648
    int64_min = -9223372036854775808
    for exp_val in (int32_min, int64_min):
        xm = _gpu_var(np.array([2.0, -2.0, 3.0], dtype=np.float32), "float32")
        ym = jt.core.ops.pow(xm, exp_val)
        gm = jt.grad(ym.sum(), xm).numpy()
        assert np.all(np.isfinite(gm)) and np.all(gm == 0.0), f"{mode} scalar exp={exp_val}: {gm}"

    # Verify tensor INT32_MIN / INT64_MIN backward AND explicitly verify int32->int64 widening using stable cur.id
    for np_dt, jt_dt, mv in ((np.int32, "int32", int32_min), (np.int64, "int64", int64_min)):
        xm = _gpu_var(np.array([2.0, -2.0, 3.0], dtype=np.float32), "float32")
        em = _gpu_var(np.array([mv, mv, mv], dtype=np_dt), jt_dt)
        assert str(em.dtype) == jt_dt
        ym = jt.core.ops.pow(xm, em)
        g_var = jt.grad(ym.sum(), xm)
        if jt_dt == "int32":
            seen, stack, sub_dtypes = set(), [g_var], []
            while stack:
                cur = stack.pop()
                if cur.id in seen:
                    continue
                seen.add(cur.id)
                op_name = str(cur._producer_op())
                if "subtract" in op_name:
                    sub_dtypes.append(str(cur.dtype))
                for inp in cur._inputs():
                    stack.append(inp)
            assert "int64" in sub_dtypes and "int32" not in sub_dtypes, f"{mode} expected int64 subtract, got {sub_dtypes}"
        gm = g_var.numpy()
        assert np.all(np.isfinite(gm)) and np.all(gm == 0.0), f"{mode} tensor exp={mv}: {gm}"

    # P2-3 exact signed contract check at x = -1.0 for INT64_MIN (-2**63, matching PyTorch 2.11)
    xm_neg1 = _gpu_var(np.array([-1.0], dtype=np.float64), "float64")
    em_min64 = _gpu_var(np.array([int64_min], dtype=np.int64), "int64")
    gm_neg1 = jt.grad(jt.core.ops.pow(xm_neg1, em_min64).sum(), xm_neg1).numpy()
    np.testing.assert_allclose(gm_neg1, np.array([-float(1 << 63)], dtype=np.float64), rtol=1e-12)

    # P1-3: Native FP16 cube backward must NOT prematurely square in FP16 (300^2 = 90000 > 65504)
    with jt.flag_scope(amp_reg=0):
        xh = _gpu_var(np.array([300.0], dtype=np.float16), "float16")
        yh = jt.core.ops.pow(xh, 3)
        assert str(yh.dtype) == "float32"
        dout = _gpu_var(np.array([1e-4], dtype=np.float32), "float32")
        gh = jt.grad((yh * dout).sum(), xh).float32().numpy()
        assert np.isfinite(gh[0]) and abs(gh[0] - 27.0) < 0.5, f"{mode} FP16 cube grad overflow: {gh}"

    print(f"CUDA_NATIVE_POW_OK {mode}")
"""
    env = os.environ.copy()
    env["JITTOR_TORCH_SHIM"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, mode],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.returncode == 0, f"Subprocess failed for mode={mode}:\n{proc.stdout[-3000:]}"
    assert f"CUDA_NATIVE_POW_OK {mode}" in proc.stdout, proc.stdout[-2000:]
    if mode == "nvrtc":
        assert "NVRTC_POW_LAUNCHES_OK" in proc.stdout, proc.stdout[-2000:]
    elif mode == "tier0":
        assert "TIER0_POW_EXECS_OK" in proc.stdout, proc.stdout[-2000:]


@pytest.mark.parametrize("mode", ["nvcc", "nvrtc", "tier0"])
def test_cuda_native_pow_precision_overflow_and_ieee_edges(mode):
    """Independently exercises native jt.ops.pow across NVCC, NVRTC, and CUDA Tier-0 in fresh subprocesses."""
    require_accelerator("cuda")
    if check_accelerator("acl", backend=jt).enabled:
        pytest.skip("CUDA-only native pow test skipped on ACL backend")
    _run_cuda_native_pow_probe(mode)


def test_cpu_native_pow_regressions():
    """CPU regressions for P1-3 (FP16 cube backward), R3 P1-1 (int64 2nd grad), and R3 P1-2 (Tier-0 int64 scalar)."""
    with jt.flag_scope(use_cuda=0, amp_reg=0):
        # P1-3: native FP16 cube backward preserves wider compute dtype
        xh = jt.array(np.array([300.0], dtype=np.float16), dtype="float16")
        yh = jt.core.ops.pow(xh, 3)
        assert str(yh.dtype) == "float32"
        dout = jt.array(np.array([1e-4], dtype=np.float32), dtype="float32")
        gh = jt.grad((yh * dout).sum(), xh).float32().numpy()
        assert np.isfinite(gh[0]) and abs(gh[0] - 27.0) < 0.5, f"CPU FP16 cube grad overflow: {gh}"

        # R3 P1-1: int64 tensor exponent second derivative at bases in [0, 1) must not NaN
        for base_dt in ("float32", "float64"):
            x2 = jt.array(np.array([0.0, 0.5, 1.5], dtype=np.float64 if base_dt == "float64" else np.float32), dtype=base_dt)
            e2 = jt.array(np.array([2, 2, 2], dtype=np.int64), dtype="int64")
            g1 = jt.grad(jt.core.ops.pow(x2, e2).sum(), x2)
            g2 = jt.grad(g1.sum(), x2).numpy()
            np.testing.assert_allclose(g2, np.array([2.0, 2.0, 2.0]), rtol=1e-5, atol=1e-5)

        # R3/R4 P1-1/P1-2: CPU Tier-0 int32/int8 bases with 1<<32 and odd >2^53 int64 scalars
        with jt.flag_scope(jit_tier="0"):
            t0_before = jt.core._jit_tier_stats()[2]
            for np_idt, jt_idt in ((np.int32, "int32"), (np.int8, "int8")):
                xi = jt.array(np.array([-1, 0, 1], dtype=np_idt), dtype=jt_idt)
                xi.sync()
                np.testing.assert_array_equal(jt.core.ops.pow(xi, 1 << 32).numpy(), np.array([1, 0, 1], dtype=np_idt))
                np.testing.assert_array_equal(jt.core.ops.pow(xi, (1 << 53) + 1).numpy(), np.array([-1, 0, 1], dtype=np_idt))
                np.testing.assert_array_equal(jt.core.ops.pow(xi, (1 << 54) + 1).numpy(), np.array([-1, 0, 1], dtype=np_idt))
            t0_after = jt.core._jit_tier_stats()[2]
            assert t0_after > t0_before, f"Expected CPU Tier-0 execution: {t0_before} -> {t0_after}"

        # R5 P1-1: Cold Tier-0 vs Tier-1 vs auto-promoted parity for exact int64 & float64+int64 parity
        big_id = (1 << 53) + 1
        big_odd64 = (1 << 54) + 1
        for tier in ("0", "1", "auto"):
            with jt.flag_scope(jit_tier=tier):
                for _ in range(4 if tier == "auto" else 1):
                    x3 = jt.array(np.array([3], dtype=np.int64), dtype="int64"); x3.sync()
                    e34 = jt.array(np.array([34], dtype=np.int64), dtype="int64"); e34.sync()
                    assert int(jt.core.ops.pow(x3, e34).numpy()[0]) == 3 ** 34

                    xid = jt.array(np.array([big_id], dtype=np.int64), dtype="int64"); xid.sync()
                    e1 = jt.array(np.array([1], dtype=np.int64), dtype="int64"); e1.sync()
                    assert int(jt.core.ops.pow(xid, e1).numpy()[0]) == big_id

                    # Note: IS_ACL builds normalize mixed-dtype BinaryOp operands to a common dtype
                    # at op construction time (src/ops/binary_op.cc:851), casting int64 -> float64
                    # before pow executes; skip mixed (float64, int64) parity only on ACL builds.
                    if not check_accelerator("acl", backend=jt).enabled:
                        xf = jt.array(np.array([-1.0, -0.0, 1.0], dtype=np.float64), dtype="float64"); xf.sync()
                        ef = jt.array(np.array([big_odd64, big_odd64, big_odd64], dtype=np.int64), dtype="int64"); ef.sync()
                        yf = jt.core.ops.pow(xf, ef).numpy()
                        assert yf[0] == -1.0 and yf[1] == 0.0 and np.signbit(yf[1]) and yf[2] == 1.0


@pytest.mark.parametrize("dev", ["cuda", "npu"])
def test_pow_near_two_exponent_not_misrounded_to_square(dev):
    if dev == "cuda":
        require_accelerator("cuda")
        if check_accelerator("acl", backend=jt).enabled:
            pytest.skip("CUDA-only case skipped on ACL backend")
    else:
        require_accelerator("acl")
        if not _acl_supports_bf16():
            pytest.skip("ACL device lacks bfloat16")

    with _flag_ctx(dev), forbid_backend_fallbacks():
        # Both training (requires_grad=True) and native jt.ops.pow must NOT collapse 2.005 to x*x
        x = torch.tensor([64.0], device=dev, dtype=torch.bfloat16, requires_grad=True)
        y_near = x.pow(2.005).detach().float().cpu().numpy()[0]
        y_sq = x.pow(2).detach().float().cpu().numpy()[0]
        assert y_sq == 4096.0
        assert y_near > 4140.0, f"Near-2 exponent misrounded to square: {y_near}"


def test_acl_pow_square_fold_dispatch_and_dynamic_tensor_exponent():
    """Verify ACL ScalarBinaryFold independently dispatches Mul for pow(x, 2) on every eligible dtype
    (fp32/fp16/bf16), collapses backward without ternary, and does NOT freeze dynamic exponents under GraphReplay."""
    require_accelerator("acl")
    from jittor._runtime.graph_replay import GraphReplay
    has_bf16 = _acl_supports_bf16()

    # 1. Verify per-dtype Mul dispatch & ternary-free backward via JT_LOG_V=10 in a clean subprocess
    probe_code = """
import sys, torch, jittor as jt
has_bf16 = sys.argv[1] == "1"
dtypes = [("fp32", torch.float32), ("fp16", torch.float16)]
if has_bf16:
    dtypes.append(("bf16", torch.bfloat16))
with jt.flag_scope(use_cuda=1):
    for idx, (dt_name, dt) in enumerate(dtypes):
        print(f"=== BEGIN_ACL_DT {dt_name} ===", flush=True)
        # Distinct shapes ensure each dtype compiles/plans cleanly in this run
        x = torch.randn((32 + idx, 64), device="npu", dtype=dt, requires_grad=True)
        y = (x.pow(2)).float().mean()
        y.backward()
        jt.sync_all(True)
        print(f"PROBED {dt_name} {float(y.detach().cpu())}", flush=True)
        print(f"=== END_ACL_DT {dt_name} ===", flush=True)
"""
    env = os.environ.copy()
    env["JT_LOG_V"] = "10"
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, "1" if has_bf16 else "0"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    expected_dts = ["fp32", "fp16"] + (["bf16"] if has_bf16 else [])
    for dt_name in expected_dts:
        begin = f"=== BEGIN_ACL_DT {dt_name} ==="
        end = f"=== END_ACL_DT {dt_name} ==="
        assert begin in proc.stdout and end in proc.stdout, f"Missing markers for {dt_name}"
        sec = proc.stdout.split(begin, 1)[1].split(end, 1)[0]
        assert "ACL ScalarBinaryFold pow(x,2)->Mul" in sec, (
            f"Expected ACL ScalarBinaryFold pow(x,2)->Mul trace for {dt_name}:\n{sec[-1500:]}"
        )
        bwd_lines = [ln for ln in sec.splitlines() if "compile Op(" in ln and "ternary->" in ln]
        assert not bwd_lines, f"Unexpected ternary in ACL pow(2) backward for {dt_name}:\n" + "\n".join(bwd_lines)

    # 2. Captured GraphReplay with dynamic tensor exponent changing 2 -> 2 -> 3 -> 2 -> 3
    class _DynPowNet(jt.nn.Module):
        def execute(self, x_in, e_in):
            return jt.core.ops.pow(x_in, e_in)

    with jt.no_grad(), jt.flag_scope(use_cuda=1, auto_graph_replay=0), forbid_backend_fallbacks():
        x = jt.array(np.array([2.0, 3.0, 4.0], dtype=np.float32), dtype="float32")
        x.sync(True, False)
        seq = [
            (2.0, np.array([4.0, 9.0, 16.0], dtype=np.float32)),
            (2.0, np.array([4.0, 9.0, 16.0], dtype=np.float32)),
            (3.0, np.array([8.0, 27.0, 64.0], dtype=np.float32)),
            (2.0, np.array([4.0, 9.0, 16.0], dtype=np.float32)),
            (3.0, np.array([8.0, 27.0, 64.0], dtype=np.float32)),
        ]
        # Test both 3-element dynamic tensor AND 1-element broadcasted scalar-fold-eligible exponent
        for shape_len in (3, 1):
            replay_case = GraphReplay(_DynPowNet())
            try:
                for exp_val, expected in seq:
                    e_var = jt.array(np.array([exp_val] * shape_len, dtype=np.float32), dtype="float32")
                    e_var.sync(True, False)
                    out = replay_case(x, e_var)
                    out.sync(True, False)
                    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5)
                assert replay_case.stats["graph"] > 0, (
                    f"Expected ACL GraphReplay hit (len={shape_len}), refused={replay_case._graph_refused}"
                )
            finally:
                replay_case.invalidate()
