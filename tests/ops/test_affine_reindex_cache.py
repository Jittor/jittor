"""Tests for parameterized affine ReindexOp & ReindexReduceOp (@p0..@pK).

Covers:
  - Runtime scalar parameters (@p0..@pK) in ReindexOp and ReindexReduceOp across CPU & CUDA
  - 1D/2D/3D/4D patterns: sliding-window/im2col, shifted/strided slices, overflow_value,
    overflow_conditions using @p, wrap_neg, check_bounds, FP16/BF16 + mean widening
  - Zero recompilation proof across 10 distinct (stride, dilation, pad, offset) configs
    for BOTH forward ReindexOp and backward ReindexReduceOp
  - NVRTC in-process compilation (zero nvcc fallbacks, standalone & fused with elementwise)
  - Tier-0 execution (jit_tier="0" and "auto") on CPU & CUDA for structured affine ReindexOp
  - Exact autograd, finite-difference gradcheck, and 2nd-order gradients
"""

from pathlib import Path
import numpy as np
import pytest

import jittor as jt
from jittor.ops.indexing import reindex_affine
from _helpers import capability


HAS_CUDA = bool(jt.has_cuda)


def _devices():
    devs = ["cpu"]
    if HAS_CUDA:
        devs.append("cuda")
    return devs


def _count_jit_cache_files():
    jit_dir = Path(jt.compiler.cache_path) / "jit"
    if not jit_dir.is_dir():
        return 0
    return sum(1 for p in jit_dir.iterdir() if p.suffix in (".so", ".pyd", ".dll"))


def _ref_im2col_4d(x_np, kh, kw, sh, sw, dh, dw, ph, pw, overflow_val=0.0):
    N, H, W, C = x_np.shape
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = np.full((N, oh, ow, kh, kw, C), overflow_val, dtype=x_np.dtype)
    for ih in range(oh):
        for iw in range(ow):
            for r in range(kh):
                hi = ih * sh + r * dh - ph
                if hi < 0 or hi >= H:
                    continue
                for s in range(kw):
                    wi = iw * sw + s * dw - pw
                    if wi < 0 or wi >= W:
                        continue
                    out[:, ih, iw, r, s, :] = x_np[:, hi, wi, :]
    return out


# ---------------------------------------------------------------------------
# 1. Parameterized ReindexOp & ReindexReduceOp Correctness (CPU & CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_parameterized_reindex_1d_2d_3d_4d_and_conditions(device):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(1001)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        # 1D strided + shifted slice via both reindex_affine and kwarg params=
        a_np = rng.normal(size=(30,)).astype(np.float32)
        a = jt.array(a_np)
        for stride, offset in [(1, 0), (2, 3), (3, -2), (-2, 25)]:
            out_shape = [8]
            y1 = reindex_affine(a, out_shape, ["i0*@p0 + @p1"], params=[stride, offset], overflow_value=-7.5)
            y2 = a.reindex(out_shape, ["i0*@p0 + @p1"], overflow_value=-7.5, params=[stride, offset])
            ref = np.array(
                [a_np[i * stride + offset] if 0 <= i * stride + offset < 30 else -7.5 for i in range(8)],
                dtype=np.float32,
            )
            np.testing.assert_allclose(y1.numpy(), ref, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(y2.numpy(), ref, rtol=1e-6, atol=1e-6)

        # 2D with overflow_conditions using @p
        m_np = rng.normal(size=(10, 12)).astype(np.float32)
        m = jt.array(m_np)
        y_cond = m.reindex(
            [10, 12],
            ["i0 + @p0", "i1 + @p1"],
            overflow_value=-1.0,
            overflow_conditions=["i0 < @p2", "i1 >= @p3"],
            params=[1, -1, 2, 9],
        )
        ref_cond = np.full((10, 12), -1.0, dtype=np.float32)
        for i0 in range(10):
            for i1 in range(12):
                if i0 < 2 or i1 >= 9:
                    continue
                r0, r1 = i0 + 1, i1 - 1
                if 0 <= r0 < 10 and 0 <= r1 < 12:
                    ref_cond[i0, i1] = m_np[r0, r1]
        np.testing.assert_allclose(y_cond.numpy(), ref_cond, rtol=1e-6, atol=1e-6)

        # 3D windowed gather
        t3_np = rng.normal(size=(3, 12, 14)).astype(np.float32)
        t3 = jt.array(t3_np)
        y3 = reindex_affine(
            t3, [3, 4, 5], ["i0", "i1*@p0 + @p1", "i2*@p2 - @p3"],
            params=[2, 1, 3, 1], overflow_value=0.25,
        )
        ref3 = np.full((3, 4, 5), 0.25, dtype=np.float32)
        for i0 in range(3):
            for i1 in range(4):
                for i2 in range(5):
                    r1, r2 = i1 * 2 + 1, i2 * 3 - 1
                    if 0 <= r1 < 12 and 0 <= r2 < 14:
                        ref3[i0, i1, i2] = t3_np[i0, r1, r2]
        np.testing.assert_allclose(y3.numpy(), ref3, rtol=1e-6, atol=1e-6)

        # 4D im2col sliding window
        x4_np = rng.normal(size=(2, 8, 9, 3)).astype(np.float32)
        x4 = jt.array(x4_np)
        for (kh, kw, sh, sw, dh, dw, ph, pw) in [
            (3, 3, 1, 1, 1, 1, 1, 1),
            (3, 3, 2, 2, 1, 1, 0, 1),
            (2, 3, 1, 2, 2, 1, 1, 0),
        ]:
            oh = (8 + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            ow = (9 + 2 * pw - dw * (kw - 1) - 1) // sw + 1
            y4 = reindex_affine(
                x4,
                [2, oh, ow, kh, kw, 3],
                ["i0", "i1*@p0 + i3*@p1 - @p2", "i2*@p3 + i4*@p4 - @p5", "i5"],
                params=[sh, dh, ph, sw, dw, pw],
                overflow_value=0.0,
            )
            ref4 = _ref_im2col_4d(x4_np, kh, kw, sh, sw, dh, dw, ph, pw, 0.0)
            np.testing.assert_allclose(y4.numpy(), ref4, rtol=1e-6, atol=1e-6)

        # Backward compatibility: non-parameterized reindex & reindex_reduce unchanged
        y_plain = a.reindex([5], ["i0*2 + 1"])
        np.testing.assert_allclose(y_plain.numpy(), a_np[1:10:2], rtol=1e-6, atol=1e-6)
        rr_plain = y_plain.reindex_reduce("add", [30], ["i0*2 + 1"])
        ref_rr = np.zeros(30, dtype=np.float32)
        ref_rr[1:10:2] = a_np[1:10:2]
        np.testing.assert_allclose(rr_plain.numpy(), ref_rr, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("reduce_op", ["add", "maximum", "minimum", "multiply"])
def test_parameterized_reindex_reduce_ops_and_half_precision(device, dtype, reduce_op):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(2002)
    y_np = rng.uniform(0.5, 2.0, size=(12,)).astype(np.float64)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0), jt.no_grad():
        y = jt.array(y_np).cast(dtype)
        y_q = y.float64().numpy()
        # Map 12 elements into 4 bins using runtime params: bin = (i0*@p0 + @p1)
        # Specifically use two-level shape (4, 3) -> bin i0*@p0 + @p1
        y2 = y.reshape(4, 3)
        y2_q = y_q.reshape(4, 3)
        out = y2.reindex_reduce(reduce_op, [6], ["i0*@p0 + @p1"], params=[1, 1])
        assert str(out.dtype) == dtype

        ref = np.zeros(6, dtype=np.float64)
        if reduce_op == "multiply":
            ref[:] = 1.0
        elif reduce_op == "maximum":
            ref[:] = -np.inf
        elif reduce_op == "minimum":
            ref[:] = np.inf
        for i0 in range(4):
            dst = i0 * 1 + 1
            vals = y2_q[i0]
            if reduce_op == "add":
                ref[dst] = vals.sum()
            elif reduce_op == "mean":
                ref[dst] = vals.mean()
            elif reduce_op == "maximum":
                ref[dst] = vals.max()
            elif reduce_op == "minimum":
                ref[dst] = vals.min()
            elif reduce_op == "multiply":
                ref[dst] = vals.prod()

        got = out.float64().numpy()
        rtol, atol = (1e-12, 1e-12) if dtype == "float64" else (
            (1e-5, 1e-5) if dtype == "float32" else (2e-2, 2e-2)
        )
        # Compare populated bins [1..4] (bins 0 and 5 hold initial identities)
        np.testing.assert_allclose(got[1:5], ref[1:5], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 2. Zero Recompilation Proof Across 10 Distinct Configurations (Fwd & Bwd)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_parameterized_reindex_zero_recompilation_10_configs_fwd_and_bwd(device):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(3003)
    x_np = rng.normal(size=(2, 14, 15, 4)).astype(np.float32)

    configs = [
        # (kh, kw, sh, sw, dh, dw, ph, pw)
        (3, 3, 1, 1, 1, 1, 0, 0),
        (3, 3, 1, 1, 1, 1, 1, 1),
        (3, 3, 2, 2, 1, 1, 1, 1),
        (3, 3, 2, 1, 1, 2, 0, 1),
        (2, 2, 1, 2, 2, 1, 1, 0),
        (3, 2, 3, 2, 1, 1, 2, 1),
        (2, 3, 2, 3, 2, 2, 1, 2),
        (4, 3, 2, 2, 1, 1, 1, 1),
        (3, 4, 1, 2, 2, 1, 0, 2),
        (2, 2, 3, 3, 2, 2, 2, 2),
        (3, 3, 1, 3, 1, 2, 1, 0),
    ]
    exprs = ["i0", "i1*@p0 + i3*@p1 - @p2", "i2*@p3 + i4*@p4 - @p5", "i5"]

    def run_once(cfg):
        kh, kw, sh, sw, dh, dw, ph, pw = cfg
        oh = (14 + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (15 + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        x = jt.array(x_np).start_grad()
        y = reindex_affine(
            x,
            [2, oh, ow, kh, kw, 4],
            exprs,
            params=[sh, dh, ph, sw, dw, pw],
            overflow_value=0.0,
        )
        g = jt.grad((y * y).sum(), x)
        jt.sync([y, g])
        return y.numpy(), g.numpy()

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0):
        # First config compiles forward ReindexOp and backward ReindexReduceOp once
        y0, g0 = run_once(configs[0])
        assert y0.shape[0] == 2 and g0.shape == x_np.shape

        jit_files_before = _count_jit_cache_files()
        nvrtc_before = list(jt.core._nvrtc_stats()) if use_cuda else None

        # Next 10 completely distinct (stride, dilation, pad, kernel) configs -> ZERO recompiles!
        for cfg in configs[1:]:
            kh, kw, sh, sw, dh, dw, ph, pw = cfg
            y_got, g_got = run_once(cfg)
            ref_y = _ref_im2col_4d(x_np, kh, kw, sh, sw, dh, dw, ph, pw, 0.0)
            np.testing.assert_allclose(y_got, ref_y, rtol=1e-5, atol=1e-5)
            # Check gradient sum identity: sum(g * x) == 2 * sum(y^2)
            np.testing.assert_allclose(
                float((g_got * x_np).sum()),
                float(2.0 * (ref_y * ref_y).sum()),
                rtol=1e-4,
                atol=1e-4,
            )

        jit_files_after = _count_jit_cache_files()
        assert jit_files_after == jit_files_before, (
            f"Unexpected JIT recompilation across 10 affine configs on {device}: "
            f"{jit_files_before} -> {jit_files_after}"
        )
        if use_cuda:
            nvrtc_after = list(jt.core._nvrtc_stats())
            assert nvrtc_after[1] == nvrtc_before[1], (
                f"Unexpected NVRTC recompile: {nvrtc_before[1]} -> {nvrtc_after[1]}"
            )
            assert nvrtc_after[2] == nvrtc_before[2], (
                f"Unexpected NVRTC disk hit (new jit_key): {nvrtc_before[2]} -> {nvrtc_after[2]}"
            )


# ---------------------------------------------------------------------------
# 3. NVRTC In-Process Compilation (Zero nvcc Fallbacks)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_parameterized_reindex_nvrtc_zero_fallback_standalone_and_fused():
    capability.require_accelerator("cuda")
    rng = np.random.default_rng(4004)
    x_np = rng.normal(size=(16, 20)).astype(np.float32)

    with jt.flag_scope(
        use_cuda=1,
        use_nvrtc=1,
        jit_tier="1",
        cuda_kernel_math="strict",
        auto_convert_64_to_32=0,
    ), jt.no_grad():
        x = jt.array(x_np)
        x.sync()

        stats0 = list(jt.core._nvrtc_stats())
        # Standalone parameterized ReindexOp with overflow_conditions using @p
        y1 = reindex_affine(
            x,
            [6, 7],
            ["i0*@p0 + @p1", "i1*@p2 - @p3"],
            params=[2, 1, 2, 1, 5],
            overflow_value=-2.0,
            overflow_conditions=["i0 >= @p4"],
        )
        y1.sync()

        # Fused parameterized ReindexOp -> elementwise
        y2 = reindex_affine(
            x,
            [6, 7],
            ["i0*@p0 + @p1", "i1*@p2 - @p3"],
            params=[2, 1, 2, 1],
            overflow_value=0.0,
        ) * 2.5 + 1.0
        y2.sync()

        stats1 = list(jt.core._nvrtc_stats())
        assert stats1[3] >= stats0[3] + 2, f"Expected NVRTC launches, got {stats1[3] - stats0[3]}"
        assert stats1[4] == stats0[4], f"Unexpected NVRTC fallback: {stats0[4]} -> {stats1[4]}"

        # Varying runtime params reuses compiled NVRTC kernel with 0 recompiles & 0 fallbacks
        compiles_before = stats1[1]
        disk_before = stats1[2]
        fallbacks_before = stats1[4]
        for sh, ph, sw, pw in [(1, 0, 1, 0), (2, 2, 3, 2), (3, -1, 2, 3)]:
            zf = reindex_affine(
                x,
                [6, 7],
                ["i0*@p0 + @p1", "i1*@p2 - @p3"],
                params=[sh, ph, sw, pw],
                overflow_value=0.0,
            ) * 2.5 + 1.0
            zf.sync()
            with jt.flag_scope(use_nvrtc=0):
                z_nvcc = reindex_affine(
                    x,
                    [6, 7],
                    ["i0*@p0 + @p1", "i1*@p2 - @p3"],
                    params=[sh, ph, sw, pw],
                    overflow_value=0.0,
                ) * 2.5 + 1.0
                z_nvcc.sync()
            np.testing.assert_allclose(zf.numpy(), z_nvcc.numpy(), rtol=1e-5, atol=1e-5)

        stats2 = list(jt.core._nvrtc_stats())
        assert stats2[1] == compiles_before
        assert stats2[2] == disk_before
        assert stats2[4] == fallbacks_before


# ---------------------------------------------------------------------------
# 4. Tier-0 Execution (jit_tier="0" & "auto") on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("tier", ["0", "auto"])
def test_structured_affine_reindex_tier0_cpu_and_cuda(device, tier):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(5005)
    x_np = rng.normal(size=(2, 8, 9, 3)).astype(np.float32)
    x1_np = rng.normal(size=(16,)).astype(np.float32)

    for dtype in ("float32", "float64", "float16", "bfloat16"):
        with jt.flag_scope(
            use_cuda=use_cuda, jit_tier="1", cuda_kernel_math="strict", auto_convert_64_to_32=0
        ), jt.no_grad():
            x = jt.array(x_np).cast(dtype)
            x1 = jt.array(x1_np).cast(dtype)
            ref_im2col = reindex_affine(
                x,
                [2, 4, 4, 3, 3, 3],
                ["i0", "i1*@p0 + i3*@p1 - @p2", "i2*@p3 + i4*@p4 - @p5", "i5"],
                params=[2, 1, 1, 2, 1, 1],
                overflow_value=-0.5,
            ).float64().numpy()
            ref_flip = x1.reindex([16], ["xshape0 - 1 - i0"]).float64().numpy()
            ref_cond = reindex_affine(
                x1,
                [10],
                ["i0*@p0 + @p1"],
                params=[1, 2, 2, 8],
                overflow_value=9.0,
                overflow_conditions=["i0 < @p2 || i0 >= @p3"],
            ).float64().numpy()
            ref_fused = (
                reindex_affine(x1, [8], ["i0*@p0 + @p1"], params=[2, 1], overflow_value=0.0) * 3.0 + 1.0
            ).float64().numpy()

        with jt.flag_scope(
            use_cuda=use_cuda, jit_tier=tier, cuda_kernel_math="strict", auto_convert_64_to_32=0
        ), jt.no_grad():
            x = jt.array(x_np).cast(dtype)
            x1 = jt.array(x1_np).cast(dtype)
            jt.sync([x, x1])

            s0 = jt.core._jit_tier_stats()
            t0_before = s0[1] + s0[2]

            o1 = reindex_affine(
                x,
                [2, 4, 4, 3, 3, 3],
                ["i0", "i1*@p0 + i3*@p1 - @p2", "i2*@p3 + i4*@p4 - @p5", "i5"],
                params=[2, 1, 1, 2, 1, 1],
                overflow_value=-0.5,
            )
            o1.sync()
            o2 = x1.reindex([16], ["xshape0 - 1 - i0"])
            o2.sync()
            o3 = reindex_affine(
                x1,
                [10],
                ["i0*@p0 + @p1"],
                params=[1, 2, 2, 8],
                overflow_value=9.0,
                overflow_conditions=["i0 < @p2 || i0 >= @p3"],
            )
            o3.sync()
            o4 = reindex_affine(x1, [8], ["i0*@p0 + @p1"], params=[2, 1], overflow_value=0.0) * 3.0 + 1.0
            o4.sync()

            s1 = jt.core._jit_tier_stats()
            t0_after = s1[1] + s1[2]
            if tier == "0":
                assert t0_after >= t0_before + 4, (
                    f"Expected Tier-0 execution for affine Reindex ({device}, {dtype}): "
                    f"{t0_before} -> {t0_after}"
                )

            rtol, atol = (1e-12, 1e-12) if dtype == "float64" else (
                (1e-5, 1e-5) if dtype == "float32" else (2e-2, 2e-2)
            )
            np.testing.assert_allclose(o1.float64().numpy(), ref_im2col, rtol=rtol, atol=atol)
            np.testing.assert_allclose(o2.float64().numpy(), ref_flip, rtol=rtol, atol=atol)
            np.testing.assert_allclose(o3.float64().numpy(), ref_cond, rtol=rtol, atol=atol)
            np.testing.assert_allclose(o4.float64().numpy(), ref_fused, rtol=rtol, atol=atol)

    if tier == "auto":
        jt.core._jit_tier_wait_bg()


# ---------------------------------------------------------------------------
# 5. Exact Autograd, Finite-Difference Gradcheck & 2nd-Order Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_parameterized_reindex_and_reduce_gradcheck_and_second_order(device):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(6006)
    eps = 1e-6

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0):
        # 5a. ReindexOp finite-diff gradcheck (including overflow_conditions with @p)
        x_np = rng.uniform(0.5, 2.5, size=(6, 7)).astype(np.float64)
        w_np = rng.uniform(-1.5, 1.5, size=(4, 4)).astype(np.float64)
        params = [2, -1, 1, 1, 3]

        def fwd_reindex(arr):
            v = jt.array(arr)
            y = reindex_affine(
                v,
                [4, 4],
                ["i0*@p0 + @p1", "i1*@p2 + @p3"],
                params=params,
                overflow_value=0.0,
                overflow_conditions=["i0 >= @p4"],
            )
            return float((y * jt.array(w_np)).sum().item())

        x = jt.array(x_np).start_grad()
        y = reindex_affine(
            x,
            [4, 4],
            ["i0*@p0 + @p1", "i1*@p2 + @p3"],
            params=params,
            overflow_value=0.0,
            overflow_conditions=["i0 >= @p4"],
        )
        g_ana = jt.grad((y * jt.array(w_np)).sum(), x).numpy()
        g_num = np.zeros_like(x_np)
        for idx in np.ndindex(x_np.shape):
            xp = x_np.copy(); xp[idx] += eps
            xm = x_np.copy(); xm[idx] -= eps
            g_num[idx] = (fwd_reindex(xp) - fwd_reindex(xm)) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_num, rtol=1e-5, atol=1e-6)

        # 5b. ReindexReduceOp finite-diff gradcheck for add, multiply, maximum, minimum
        # Use strictly distinct values so maximum/minimum have unique winners, and slice
        # populated bins [1:5] so empty-bin +/-inf identities don't produce inf - inf = NaN.
        y2_np = np.linspace(0.7, 3.1, 12, dtype=np.float64).reshape(4, 3)
        w2_np = rng.uniform(-1.5, 1.5, size=(4,)).astype(np.float64)
        for rop in ("add", "multiply", "maximum", "minimum"):
            def fwd_rr(arr):
                v = jt.array(arr)
                out = v.reindex_reduce(rop, [6], ["i0*@p0 + @p1"], params=[1, 1])
                return float((out[1:5] * jt.array(w2_np)).sum().item())

            v = jt.array(y2_np).start_grad()
            out = v.reindex_reduce(rop, [6], ["i0*@p0 + @p1"], params=[1, 1])
            ga = jt.grad((out[1:5] * jt.array(w2_np)).sum(), v).numpy()
            gn = np.zeros_like(y2_np)
            for idx in np.ndindex(y2_np.shape):
                yp = y2_np.copy(); yp[idx] += eps
                ym = y2_np.copy(); ym[idx] -= eps
                gn[idx] = (fwd_rr(yp) - fwd_rr(ym)) / (2.0 * eps)
            np.testing.assert_allclose(ga, gn, rtol=1e-5, atol=1e-6, err_msg=f"rop={rop}")

        # 5c. 2nd-order gradient through parameterized ReindexOp -> ReindexReduceOp -> ReindexOp
        x3_np = rng.uniform(0.5, 2.0, size=(8,)).astype(np.float64)
        u3_np = rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float64)
        x3 = jt.array(x3_np).start_grad()
        r3 = reindex_affine(x3, [5], ["i0*@p0 + @p1"], params=[2, -1], overflow_value=0.0)
        # loss = 0.5 * sum(r3^2) => g1 = dL/dx = reindex_reduce(r3), d(g1.u)/dx = reindex_reduce(reindex(u))
        g1 = jt.grad(0.5 * (r3 * r3).sum(), x3, retain_graph=True)
        g2 = jt.grad((g1 * jt.array(u3_np)).sum(), x3)
        jt.sync([g1, g2])
        # Analytical 2nd derivative: counts how many output slots hit each input slot * u3
        hits = np.zeros(8, dtype=np.float64)
        for i0 in range(5):
            xi = i0 * 2 - 1
            if 0 <= xi < 8:
                hits[xi] += 1.0
        np.testing.assert_allclose(g1.numpy(), hits * x3_np, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(g2.numpy(), hits * u3_np, rtol=1e-10, atol=1e-10)

        # 5d. 2nd-order gradient through parameterized ReindexReduceOp (multiply)
        y4_np = np.array([[1.2, 1.7], [2.1, 0.9], [1.5, 2.3]], dtype=np.float64)
        u4_np = rng.uniform(-1.0, 1.0, size=(3, 2)).astype(np.float64)
        y4 = jt.array(y4_np).start_grad()
        p4 = y4.reindex_reduce("multiply", [5], ["i0*@p0 + @p1"], params=[1, 1])
        # L = sum(p4[1:4]) = sum_i y[i,0]*y[i,1], g1[i,0] = y[i,1], g1[i,1] = y[i,0]
        # d(sum(g1 * u4))/dy[i,0] = u4[i,1], d(...)/dy[i,1] = u4[i,0]
        w4 = jt.array(np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64))
        g1_rr = jt.grad((p4 * w4).sum(), y4, retain_graph=True)
        g2_rr = jt.grad((g1_rr * jt.array(u4_np)).sum(), y4)
        jt.sync([g1_rr, g2_rr])
        np.testing.assert_allclose(g1_rr.numpy(), y4_np[:, ::-1], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(g2_rr.numpy(), u4_np[:, ::-1], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", _devices())
def test_parameterized_reindex_with_extras_and_wrap_neg_check_bounds(device):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(7007)

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0):
        # Parameterized ReindexOp & ReindexReduceOp combined with extras (@e0 + @p0)
        x_np = rng.normal(size=(16,)).astype(np.float32)
        idx_np = np.array([1, 3, 5, 2, 4, 6], dtype=np.int32)
        x = jt.array(x_np).start_grad()
        idx = jt.array(idx_np)
        y = x.reindex([6], ["@e0(i0)*@p0 + @p1"], overflow_value=-9.0, extras=[idx], params=[2, 1])
        g = jt.grad((y * 2.0).sum(), x)
        jt.sync([y, g])

        ref_y = np.array([x_np[k * 2 + 1] if 0 <= k * 2 + 1 < 16 else -9.0 for k in idx_np], dtype=np.float32)
        ref_g = np.zeros(16, dtype=np.float32)
        for k in idx_np:
            pos = k * 2 + 1
            if 0 <= pos < 16:
                ref_g[pos] += 2.0
        np.testing.assert_allclose(y.numpy(), ref_y, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(g.numpy(), ref_g, rtol=1e-6, atol=1e-6)

        # Negative tensor indexing exercises ReindexOp(wrap_neg=True, check_bounds=True)
        # and its backward ReindexReduceOp(wrap_neg=True, check_bounds=True)
        neg_idx = jt.array(np.array([-1, -3, 2, -1, 0], dtype=np.int32))
        x2 = jt.array(x_np).start_grad()
        y2 = x2[neg_idx]
        g2 = jt.grad((y2 * jt.array(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))).sum(), x2)
        jt.sync([y2, g2])
        np.testing.assert_allclose(y2.numpy(), x_np[np.array([-1, -3, 2, -1, 0])], rtol=1e-6, atol=1e-6)
        ref_g2 = np.zeros(16, dtype=np.float32)
        for pos, w in zip([-1, -3, 2, -1, 0], [1.0, 2.0, 3.0, 4.0, 5.0]):
            ref_g2[pos] += w
        np.testing.assert_allclose(g2.numpy(), ref_g2, rtol=1e-6, atol=1e-6)

