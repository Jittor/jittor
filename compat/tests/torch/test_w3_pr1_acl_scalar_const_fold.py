from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import jittor as jt
import torch

from _helpers.capability import check_accelerator, require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _is_acl_enabled() -> bool:
    return bool(check_accelerator("acl", backend=jt).enabled)


def _acl_supports_bf16() -> bool:
    if not _is_acl_enabled():
        return True
    from jittor.backends.acl.kernels._soc import supports_bfloat16
    return bool(supports_bfloat16())


def _device() -> str:
    if _is_acl_enabled():
        return "npu"
    if check_accelerator("cuda", backend=jt).enabled:
        return "cuda"
    return "cpu"


def _run_acl_subproc(code: str, extra_env: dict[str, str]) -> str:
    env = os.environ.copy()
    env.update(extra_env)
    with tempfile.TemporaryDirectory() as cwd:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
    assert res.returncode == 0, (
        f"Subprocess failed (rc={res.returncode}):\nOUTPUT:\n{res.stdout}"
    )
    return res.stdout


def _section(text: str, tag: str) -> str:
    start = f"=== CASE_BEGIN:{tag} ==="
    end = f"=== CASE_END:{tag} ==="
    i = text.find(start)
    j = text.find(end)
    assert i >= 0 and j > i, f"Missing delimited section {tag} in output:\n{text[-2000:]}"
    return text[i:j]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pow2_mean_backward_exact_parity(dtype):
    dev = _device()
    if dev == "npu" and dtype == torch.bfloat16 and not _acl_supports_bf16():
        pytest.skip("SoC does not support bfloat16")
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((8, 64, 64)).astype(np.float32)
    x = torch.tensor(x_np, device=dev, dtype=dtype, requires_grad=True)
    y = x.float() if dtype != torch.float32 else x
    ctx = forbid_backend_fallbacks() if dev == "npu" else jt.flag_scope()
    with ctx:
        loss = y.pow(2).mean()
        loss.backward()
        jt.sync_all(True)

    x_cast_np = x.detach().float().cpu().numpy()
    ref_loss = float(np.mean(x_cast_np ** 2))
    got_loss = float(loss.detach().float().cpu().item())
    np.testing.assert_allclose(got_loss, ref_loss, rtol=1e-4, atol=1e-5)

    # Scale both gradients by numel / 2 so expected values are O(1) and zero gradients cannot pass.
    got_grad = x.grad.detach().float().cpu().numpy()
    assert np.max(np.abs(got_grad)) > 0.0, "Backward gradient unexpectedly all zeros"
    scale = x_np.size / 2.0
    tol = 2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-4)
    np.testing.assert_allclose(got_grad * scale, x_cast_np, rtol=tol, atol=tol)


def test_repeated_operand_pow2_and_signed_zero_parity():
    dev = _device()
    # P0-1 regression: repeated operand b = a * a followed by two simultaneously live branches
    x_np = np.array([2.0, -3.0, 0.5, -1.5, 0.0, 1.25, -0.75, 4.0], dtype=np.float32)
    x = torch.tensor(x_np, device=dev, dtype=torch.float32)
    def _ctx():
        return forbid_backend_fallbacks() if dev == "npu" else jt.flag_scope()

    with _ctx():
        a = x.pow(2)
        b = a * a
        y = torch.abs(b) - (-b)
        jt.sync_all(True)
    ref = 2.0 * (x_np ** 4)
    np.testing.assert_allclose(y.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)

    # P1-2 regression: maximum(x, +0.0) vs maximum(x, -0.0) signed-zero preservation
    z_np = np.array([-2.0, -0.5, -0.0, 0.0, 0.5, 2.0], dtype=np.float32)
    zt = jt.array(z_np, dtype="float32")
    zt.sync(True, False)
    with _ctx():
        pos0 = jt.array(0.0, dtype="float32").broadcast(zt.shape)
        neg0 = -pos0
        m_pos = jt.maximum(zt, pos0)
        m_neg = jt.maximum(zt, neg0)
        jt.sync([m_pos, m_neg])
    got_pos = m_pos.numpy()
    got_neg = m_neg.numpy()
    np.testing.assert_allclose(got_pos, np.maximum(z_np, 0.0), rtol=0, atol=0)
    np.testing.assert_allclose(got_neg, np.maximum(z_np, -0.0), rtol=0, atol=0)
    # Strictly negative elements clamped by +0.0 must be +0.0 (signbit False);
    # clamped by -0.0 must preserve -0.0 (signbit True).
    assert not np.any(np.signbit(got_pos[:2])), f"maximum(neg, +0.0) had negative zero: {got_pos}"
    assert np.all(np.signbit(got_neg[:2])), f"maximum(neg, -0.0) lost negative zero sign: {got_neg}"


def test_integer_and_float_scalar_chains_and_edge_cases():
    dev = _device()
    x_np = np.linspace(-2.0, 2.0, 256, dtype=np.float32).reshape(16, 16)
    x = torch.tensor(x_np, device=dev, dtype=torch.float32)

    # Distinct integer scalars in A -> B -> A alternation must never collide
    for mul_k, add_k in [(2, 1), (3, 5), (2, 1), (-4, 7), (1, 0)]:
        y = (x * mul_k + add_k).pow(2)
        np.testing.assert_allclose(y.cpu().numpy(), (x_np * mul_k + add_k) ** 2, rtol=1e-5, atol=1e-5)

    # Near-two float exponent must NOT collapse to x*x
    xp_np = np.linspace(0.5, 3.0, 64, dtype=np.float32)
    xp = torch.tensor(xp_np, device=dev, dtype=torch.float32)
    for exp_v in (2, 2.005, 2, 3, 2):
        got = xp.pow(exp_v).cpu().numpy()
        ref = xp_np ** exp_v
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
        if exp_v == 2.005:
            assert not np.allclose(got, xp_np ** 2, rtol=1e-3, atol=1e-3)

    # Changing numel (1 -> 16 -> 256 -> 1) with scaled gradient assertions
    for n in (1, 16, 256, 1):
        t_np = np.linspace(0.25, 2.0, n, dtype=np.float32)
        t = torch.tensor(t_np, device=dev, dtype=torch.float32, requires_grad=True)
        loss = (t * 2 + 1).pow(2).mean()
        loss.backward()
        jt.sync_all(True)
        got_g = t.grad.cpu().numpy()
        assert np.max(np.abs(got_g)) > 0.0
        np.testing.assert_allclose(got_g * (n / 2.0), (t_np * 2.0 + 1.0) * 2.0, rtol=1e-4, atol=1e-4)

    # Division by zero in constant subexpression produces exact signed inf
    vals_np = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)
    zero = jt.array(0.0, dtype="float32")
    one = jt.array(1.0, dtype="float32")
    c_inf = one.broadcast(vals_np.shape) / zero.broadcast(vals_np.shape)
    out_inf = jt.array(vals_np, dtype="float32") * c_inf
    got_inf = out_inf.numpy()
    assert np.all(np.isinf(got_inf)) and np.all(np.sign(got_inf) == np.sign(vals_np))

    # P1-1 double-rounding guards:
    # (a) Exact FP64 values representable in FP32 fold cleanly into FP16/BF16 (incl. subnormal & -0.0)
    for val64, exp16 in [(1.0009765625, 1.0009765625), (2.0 ** -20, 2.0 ** -20), (-0.0, -0.0)]:
        c_f16 = jt.array(val64, dtype="float64").broadcast([4]).cast("float16")
        y_f16_ex = jt.array([0.0, 0.0, 0.0, 0.0], dtype="float16") + c_f16
        np.testing.assert_allclose(
            y_f16_ex.numpy().astype(np.float32),
            np.full(4, exp16, dtype=np.float32),
            rtol=0, atol=0,
        )
    # (b) Midpoint FP64 values that would double-round through FP32 must match unfused CPU execution
    # (on ACL, our guard declines to fold them rather than introducing planner-side double rounding).
    with jt.flag_scope(use_cuda=0):
        ref_f16_dr = (jt.array([0.0, 0.0, 0.0, 0.0], dtype="float16")
                      + jt.array(1.0004882821813226, dtype="float64").broadcast([4]).cast("float16")).numpy()
    c_f16_src = jt.array(1.0004882821813226, dtype="float64").broadcast([4]).cast("float16")
    y_f16_dr = jt.array([0.0, 0.0, 0.0, 0.0], dtype="float16") + c_f16_src
    np.testing.assert_array_equal(y_f16_dr.numpy(), ref_f16_dr)
    if dev != "npu" or _acl_supports_bf16():
        with jt.flag_scope(use_cuda=0):
            ref_bf16_dr = (jt.array([0.0, 0.0, 0.0, 0.0], dtype="bfloat16")
                           + jt.array(1.0039062509313226, dtype="float64").broadcast([4]).cast("bfloat16")).cast("float32").numpy()
        c_bf16_src = jt.array(1.0039062509313226, dtype="float64").broadcast([4]).cast("bfloat16")
        y_bf16_dr = jt.array([0.0, 0.0, 0.0, 0.0], dtype="bfloat16") + c_bf16_src
        np.testing.assert_array_equal(y_bf16_dr.cast("float32").numpy(), ref_bf16_dr)

    # Large int64 -> float16 overflow -> +inf
    big_i64 = jt.array(70000, dtype="int64").broadcast([4]).cast("float16")
    y_f16 = jt.array([1.0, -1.0, 2.0, -2.0], dtype="float16") + big_i64
    assert np.all(np.isposinf(y_f16.numpy()))

    # P2-3 integer overflow / INT_MIN value assertions (no UB)
    z4_i32 = jt.array([0, 0, 0, 0], dtype="int32")
    min_i32 = jt.array(-2147483648, dtype="int32")
    neg_i32 = (-min_i32.broadcast([4])) + z4_i32
    np.testing.assert_array_equal(neg_i32.numpy(), np.full(4, -2147483648, dtype=np.int32))

    max_i32 = jt.array(2147483647, dtype="int32")
    ovf_i32 = (max_i32.broadcast([4]) + jt.array(1, dtype="int32").broadcast([4])) + z4_i32
    np.testing.assert_array_equal(ovf_i32.numpy(), np.full(4, -2147483648, dtype=np.int32))

    z4_i64 = jt.array([0, 0, 0, 0], dtype="int64")
    min_i64 = jt.array(np.int64(-9223372036854775808), dtype="int64")
    neg_i64 = (-min_i64.broadcast([4])) + z4_i64
    np.testing.assert_array_equal(neg_i64.numpy(), np.full(4, np.int64(-9223372036854775808), dtype=np.int64))

    max_i64 = jt.array(np.int64(9223372036854775807), dtype="int64")
    ovf_i64 = (max_i64.broadcast([4]) + jt.array(np.int64(1), dtype="int64").broadcast([4])) + z4_i64
    np.testing.assert_array_equal(ovf_i64.numpy(), np.full(4, np.int64(-9223372036854775808), dtype=np.int64))


def test_acl_ascendc_delimited_acceptance_and_cache_isolation():
    require_accelerator("acl")
    has_bf16 = _acl_supports_bf16()
    code = f"""
import numpy as np
import torch
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

has_bf16 = {has_bf16!r}

with forbid_backend_fallbacks():
    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:conv2d_pow2 ===", flush=True)
    conv = torch.nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False).to(device="npu", dtype=torch.float16).train()
    x = torch.randn(4, 32, 16, 16, device="npu", dtype=torch.float16)
    for _ in range(3):
        y = conv(x)
        loss = y.float().pow(2).mean()
        loss.backward()
        conv.zero_grad(set_to_none=True)
        jt.sync_all(True)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:conv2d_pow2 ===", flush=True)

    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:int_scalar_pow2_reduce ===", flush=True)
    dt = torch.bfloat16 if has_bf16 else torch.float16
    t = torch.randn(64, 256, device="npu", dtype=dt, requires_grad=True)
    for _ in range(3):
        out = (t.float() * 2 + 1).pow(2).sum(dim=-1)
        jt.sync_all(True)
    ref = ((t.detach().float().cpu().numpy() * 2.0 + 1.0) ** 2).sum(axis=-1)
    np.testing.assert_allclose(out.detach().float().cpu().numpy(), ref, rtol=1e-3, atol=1e-3)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:int_scalar_pow2_reduce ===", flush=True)

    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:repeated_operand_alias ===", flush=True)
    rx_np = np.array([2.0, -3.0, 0.5, -1.5, 0.0, 1.25, -0.75, 4.0] * 16, dtype=np.float32)
    rx = torch.tensor(rx_np, device="npu", dtype=torch.float32)
    a = rx.pow(2)
    b = a * a
    ry = torch.abs(b) - (-b)
    jt.sync_all(True)
    np.testing.assert_allclose(ry.cpu().numpy(), 2.0 * (rx_np ** 4), rtol=1e-5, atol=1e-5)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:repeated_operand_alias ===", flush=True)

    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:signed_zero_max ===", flush=True)
    z_np = np.array([-2.0, -0.5, -0.0, 0.0, 0.5, 2.0, -1.0, 3.0] * 16, dtype=np.float32)
    zt = jt.array(z_np, dtype="float32")
    zt.sync(True, False)
    # Build two-node groups so AscendC takes them with acl_ascendc_min_nodes=2
    pos0 = jt.array(0.0, dtype="float32").broadcast(zt.shape)
    neg0 = -pos0
    m_pos = jt.maximum(zt, pos0)
    m_neg = jt.maximum(zt, neg0)
    jt.sync([m_pos, m_neg])
    gp = m_pos.numpy()
    gn = m_neg.numpy()
    np.testing.assert_allclose(gp, np.maximum(z_np, 0.0), rtol=0, atol=0)
    np.testing.assert_allclose(gn, np.maximum(z_np, -0.0), rtol=0, atol=0)
    assert not np.any(np.signbit(gp[:2])), f"AscendC maximum(neg, +0.0) had -0.0: {{gp[:4]}}"
    assert np.all(np.signbit(gn[:2])), f"AscendC maximum(neg, -0.0) lost -0.0: {{gn[:4]}}"
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:signed_zero_max ===", flush=True)

    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:aba_cache_isolation ===", flush=True)
    cx_np = np.linspace(0.5, 2.5, 128, dtype=np.float32)
    cx = torch.tensor(cx_np, device="npu", dtype=torch.float32)
    for mul_k, add_k in [(2, 1), (3, 5), (2, 1)]:
        cy = (cx * mul_k + add_k).pow(2)
        jt.sync_all(True)
        np.testing.assert_allclose(cy.cpu().numpy(), (cx_np * mul_k + add_k) ** 2, rtol=1e-5, atol=1e-5)
    for exp_v in (2, 2.005, 2):
        cy = (cx * 1.0).pow(exp_v)
        jt.sync_all(True)
        np.testing.assert_allclose(cy.cpu().numpy(), cx_np ** exp_v, rtol=1e-4, atol=1e-4)
        if exp_v == 2.005:
            assert not np.allclose(cy.cpu().numpy(), cx_np ** 2, rtol=1e-3, atol=1e-3)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:aba_cache_isolation ===", flush=True)

    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:eliminated_f64_u64_ascendc ===", flush=True)
    fx = jt.array(cx_np, dtype="float32")
    fx.sync(True, False)
    c_f64 = jt.array(2.5, dtype="float64").broadcast(fx.shape).cast("float32")
    c_u64 = jt.array(np.uint64(3), dtype="uint64").broadcast(fx.shape).cast("float32")
    fy = fx * c_f64 + c_u64
    fy.sync(True, False)
    np.testing.assert_allclose(fy.numpy(), cx_np * 2.5 + 3.0, rtol=1e-5, atol=1e-5)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:eliminated_f64_u64_ascendc ===", flush=True)

print("ASCENDC_ALL_OK")
"""
    with tempfile.TemporaryDirectory() as iso_cache:
        out = _run_acl_subproc(code, {
            "use_acl": "1",
            "use_acl_ascendc_fusion": "1",
            "acl_ascendc_min_hits": "0",
            "acl_ascendc_report": "1",
            "JITTOR_HOME": os.environ.get("JITTOR_HOME", iso_cache),
        })
    assert "ASCENDC_ALL_OK" in out, out
    assert "ACL_ASCENDC_REJECT constant dtype int32" not in out, out
    for tag in (
        "conv2d_pow2",
        "int_scalar_pow2_reduce",
        "repeated_operand_alias",
        "signed_zero_max",
        "aba_cache_isolation",
        "eliminated_f64_u64_ascendc",
    ):
        sec = _section(out, tag)
        assert "ACL_ASCENDC_TAKE" in sec, f"Expected ACL_ASCENDC_TAKE in section {tag}:\n{sec}"


def test_acl_sequence_planner_preflight_elision_mixed_consumers_and_graph_replay():
    require_accelerator("acl")
    has_bf16 = _acl_supports_bf16()
    code = f"""
import numpy as np
import torch
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor._runtime.graph_replay import GraphReplay

has_bf16 = {has_bf16!r}
dt = torch.bfloat16 if has_bf16 else torch.float16

with forbid_backend_fallbacks():
    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:elide_mean_pow2_bwd ===", flush=True)
    x_np = np.linspace(-1.5, 1.5, 4096, dtype=np.float32).reshape(64, 64)
    x = torch.tensor(x_np, device="npu", dtype=dt, requires_grad=True)
    jt.flags.log_v = 100
    loss = x.float().pow(2).mean()
    loss.backward()
    jt.sync_all(True)
    jt.flags.log_v = 0
    got_g = x.grad.detach().float().cpu().numpy()
    assert np.max(np.abs(got_g)) > 0.0
    x_cast = x.detach().float().cpu().numpy()
    tol = 2e-2 if dt == torch.bfloat16 else 2e-3
    np.testing.assert_allclose(got_g * (x_np.size / 2.0), x_cast, rtol=tol, atol=tol)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:elide_mean_pow2_bwd ===", flush=True)

    # P1-3: eliminated float64 & uint64 constant chains must pass sequence preflight with 0 fallback
    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:preflight_f64_u64 ===", flush=True)
    base_np = np.array([1.0, -2.0, 3.5, 4.0], dtype=np.float32)
    bx = jt.array(base_np, dtype="float32")
    bx.sync(True, False)
    jt.flags.log_v = 100
    c_f64 = jt.array(2.5, dtype="float64").broadcast(bx.shape).cast("float32")
    c_u64 = jt.array(np.uint64(3), dtype="uint64").broadcast(bx.shape).cast("float32")
    out_fu = bx * c_f64 + c_u64
    out_fu.sync(True, False)
    jt.flags.log_v = 0
    np.testing.assert_allclose(out_fu.numpy(), base_np * 2.5 + 3.0, rtol=1e-5, atol=1e-5)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:preflight_f64_u64 ===", flush=True)

    # P2-3: shared constant consumed by both folded mul and non-folded ternary,
    # plus multi-consumer Fold-2 non-constant 1-elem broadcast under repeated reuse
    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:mixed_consumers_fold2 ===", flush=True)
    for step in range(4):
        arr = (base_np + float(step)).astype(np.float32)
        tx = jt.array(arr, dtype="float32")
        dyn_s = jt.array(np.array([1.5 + step], dtype=np.float32), dtype="float32")
        tx.sync(True, False)
        dyn_s.sync(True, False)
        one = jt.array(1.0, dtype="float32")
        nc = jt.array(float(arr.size), dtype="float32")
        two = jt.array(2, dtype="int32").broadcast(tx.shape).cast("float32")
        scale = (one.broadcast(tx.shape) / nc.broadcast(tx.shape)) * two
        cond = tx > 0
        y1 = tx * scale
        y2 = jt.ternary(cond, scale, tx)
        bc_dyn = dyn_s.broadcast(tx.shape)
        y3 = tx + bc_dyn
        y4 = tx * bc_dyn
        jt.sync([y1, y2, y3, y4])
        exp_scale = np.full_like(arr, 2.0 / arr.size)
        np.testing.assert_allclose(y1.numpy(), arr * exp_scale, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y2.numpy(), np.where(arr > 0, exp_scale, arr), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y3.numpy(), arr + (1.5 + step), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y4.numpy(), arr * (1.5 + step), rtol=1e-5, atol=1e-5)
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:mixed_consumers_fold2 ===", flush=True)

    # P1-4: GraphReplay with 6 calls, dynamic 1-elem external scalar broadcast + cast + const math,
    # verifying recorded graph launch count increases across changed post-recording scalars
    import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:graph_replay_dyn_scalar ===", flush=True)
    class _DynScalarConstFoldNet(jt.nn.Module):
        def execute(self, v, dyn_s):
            one = jt.array(1.0, dtype="float32").broadcast(v.shape)
            n = jt.array(float(v.numel()), dtype="float32").broadcast(v.shape)
            two = jt.array(2, dtype="int32").broadcast(v.shape).cast("float32")
            const_scale = (one / n) * two
            dyn_b = dyn_s.broadcast(v.shape).cast("float32")
            return v * const_scale + dyn_b

    with jt.no_grad(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        g = GraphReplay(_DynScalarConstFoldNet())
        try:
            seq = [
                (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), 1.0),
                (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), 1.0),
                (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), 1.0),
                (np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float32), 2.5),
                (np.array([-2.0, 0.5, 1.5, 3.0], dtype=np.float32), -4.0),
                (np.array([0.25, 1.25, -3.5, 6.0], dtype=np.float32), 7.25),
            ]
            graph_hits_history = []
            for arr, sval in seq:
                v = jt.array(arr, dtype="float32")
                s = jt.array(np.array([sval], dtype=np.float16), dtype="float16")
                v.sync(True, False)
                s.sync(True, False)
                out = g(v, s)
                out.sync(True, False)
                ref = arr * (2.0 / 4.0) + float(np.float16(sval))
                np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-5)
                graph_hits_history.append(int(g.stats["graph"]))
            assert g.stats["graph"] >= 2, (
                f"Expected >=2 ACL GraphReplay hits, got {{g.stats}}, refused={{g._graph_refused}}"
            )
            assert graph_hits_history[-1] > graph_hits_history[-2], (
                f"Expected graph hit count to increase on changed dynamic scalar: {{graph_hits_history}}"
            )
        finally:
            g.invalidate()
    sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:graph_replay_dyn_scalar ===", flush=True)

import sys; sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_BEGIN:fp64_midpoint_not_folded ===", flush=True)
# Outside forbid_backend_fallbacks: non-FP32-exact FP64 -> FP16/BF16 midpoints must NOT be folded
jt.flags.log_v = 100
c_mid16 = jt.array(1.0004882821813226, dtype="float64").broadcast([4]).cast("float16")
_ = (jt.array([0.0, 0.0, 0.0, 0.0], dtype="float16") + c_mid16).numpy()
if has_bf16:
    c_midbf = jt.array(1.0039062509313226, dtype="float64").broadcast([4]).cast("bfloat16")
    _ = (jt.array([0.0, 0.0, 0.0, 0.0], dtype="bfloat16") + c_midbf).cast("float32").numpy()
jt.flags.log_v = 0
sys.stdout.flush(); sys.stderr.flush(); print("=== CASE_END:fp64_midpoint_not_folded ===", flush=True)

print("SEQ_ALL_OK")
"""
    out = _run_acl_subproc(code, {
        "use_acl": "1",
        "use_acl_ascendc_fusion": "0",
    })
    assert "SEQ_ALL_OK" in out, out
    sec_bwd = _section(out, "elide_mean_pow2_bwd")
    matches = [int(m) for m in re.findall(r"ACL ScalarConstProp elided_const_ops=\s*(\d+)", sec_bwd)]
    assert matches and max(matches) >= 9, f"Expected >=9 elided const ops, got {matches}\n{sec_bwd}"
    sec_fu = _section(out, "preflight_f64_u64")
    matches_fu = [int(m) for m in re.findall(r"ACL ScalarConstProp elided_const_ops=\s*(\d+)", sec_fu)]
    assert matches_fu and max(matches_fu) >= 6, f"Expected >=6 elided f64/u64 ops, got {matches_fu}\n{sec_fu}"
    sec_mid = _section(out, "fp64_midpoint_not_folded")
    assert "ACL ScalarConstProp elided_const_ops=" not in sec_mid, (
        f"FP64 midpoint should not be double-rounded by ScalarConstProp:\n{sec_mid}"
    )
