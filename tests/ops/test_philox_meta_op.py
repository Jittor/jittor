"""Tests for stateless counter-based Philox4x32-10 PRNG meta-operator (PhiloxOp).

Covers:
  - CPU & CUDA cross-device determinism and seed/offset sensitivity
  - Statistical distribution bounds & moments (uniform [0, 1), normal N(0, 1), bernoulli(p))
  - Multi-dtype support (float32, float64, float16, bfloat16; plus bool/int32/int64/uint8/int8)
  - Zero recompilation across changing seed, offset, and Bernoulli probability p
  - Single-kernel elementwise fusion for philox_dropout (zero mask materialization + exact grad)
  - NVRTC in-process compilation (zero nvcc fallback) and Tier-0 (jit_tier="0"/"auto") parity
"""

import math
from pathlib import Path
import numpy as np
import pytest

import jittor as jt
from jittor.ops.random import (
    philox_bernoulli,
    philox_dropout,
    philox_rand,
    philox_randn,
)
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


# ---------------------------------------------------------------------------
# 1. Determinism, Cross-Device Parity & Seed/Offset Sensitivity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_philox_determinism_and_seed_offset_sensitivity(device):
    use_cuda = int(device == "cuda")
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        # Identical (seed, offset) -> bit-identical output
        u1 = philox_rand((1024,), seed=12345, offset=7, dtype="float32").numpy()
        u2 = philox_rand((1024,), seed=12345, offset=7, dtype="float32").numpy()
        np.testing.assert_array_equal(u1, u2)

        n1 = philox_randn((1024,), seed=12345, offset=7, dtype="float32").numpy()
        n2 = philox_randn((1024,), seed=12345, offset=7, dtype="float32").numpy()
        np.testing.assert_array_equal(n1, n2)

        b1 = philox_bernoulli((1024,), p=0.37, seed=12345, offset=7, dtype="bool").numpy()
        b2 = philox_bernoulli((1024,), p=0.37, seed=12345, offset=7, dtype="bool").numpy()
        np.testing.assert_array_equal(b1, b2)

        # Changing seed or offset (including high 64-bit bits and offset+1) alters stream
        u_diff_seed = philox_rand((1024,), seed=12346, offset=7, dtype="float32").numpy()
        u_diff_off = philox_rand((1024,), seed=12345, offset=8, dtype="float32").numpy()
        u_hi_seed = philox_rand((1024,), seed=(1 << 40) + 12345, offset=7, dtype="float32").numpy()
        u_hi_off = philox_rand((1024,), seed=12345, offset=(1 << 40) + 7, dtype="float32").numpy()
        for other in (u_diff_seed, u_diff_off, u_hi_seed, u_hi_off):
            assert not np.array_equal(u1, other)
            # Correlation between independent streams should be near zero
            corr = abs(float(np.corrcoef(u1, other)[0, 1]))
            assert corr < 0.15, f"Unexpected correlation {corr} between distinct streams"


@pytest.mark.cuda
def test_philox_cpu_cuda_cross_device_parity():
    capability.require_accelerator("cuda")
    shape = (257,)
    seed = (1 << 35) + 987654321
    offset = (1 << 33) + 42

    for dtype in ("float32", "float64", "float16", "bfloat16"):
        with jt.flag_scope(use_cuda=0, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
            u_cpu = philox_rand(shape, seed=seed, offset=offset, dtype=dtype).float64().numpy()
            n_cpu = philox_randn(shape, seed=seed, offset=offset, dtype=dtype).float64().numpy()
            b_cpu = philox_bernoulli(shape, p=0.42, seed=seed, offset=offset, dtype=dtype).float64().numpy()
        with jt.flag_scope(use_cuda=1, jit_tier="1", cuda_kernel_math="strict", auto_convert_64_to_32=0), jt.no_grad():
            u_gpu = philox_rand(shape, seed=seed, offset=offset, dtype=dtype).float64().numpy()
            n_gpu = philox_randn(shape, seed=seed, offset=offset, dtype=dtype).float64().numpy()
            b_gpu = philox_bernoulli(shape, p=0.42, seed=seed, offset=offset, dtype=dtype).float64().numpy()

        # Uniform & Bernoulli are bit-exact across CPU and CUDA
        np.testing.assert_array_equal(u_cpu, u_gpu)
        np.testing.assert_array_equal(b_cpu, b_gpu)
        # Normal Box-Muller uses strict libm vs CUDA device log/cos (<= ~1-2 ULP)
        atol = 1e-13 if dtype == "float64" else (1e-5 if dtype == "float32" else 2e-2)
        np.testing.assert_allclose(n_cpu, n_gpu, rtol=atol, atol=atol)


# ---------------------------------------------------------------------------
# 2. Distributions, Dtypes & Edge Shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_philox_uniform_and_normal_statistics(device, dtype):
    use_cuda = int(device == "cuda")
    n = 40000
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        u = philox_rand((n,), seed=2027, offset=1, dtype=dtype)
        assert str(u.dtype) == dtype
        u_np = u.float64().numpy()
        assert np.all(np.isfinite(u_np))
        assert np.all(u_np >= 0.0) and np.all(u_np < 1.0), (
            f"Uniform out of [0, 1) for {dtype}: min={u_np.min()}, max={u_np.max()}"
        )
        assert abs(u_np.mean() - 0.5) < 0.02
        assert abs(u_np.std() - (1.0 / math.sqrt(12.0))) < 0.02

        z = philox_randn((n,), seed=2027, offset=2, dtype=dtype)
        assert str(z.dtype) == dtype
        z_np = z.float64().numpy()
        assert np.all(np.isfinite(z_np))
        assert abs(z_np.mean()) < 0.03
        assert abs(z_np.std() - 1.0) < 0.03


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype",
    ["float32", "float64", "float16", "bfloat16", "bool", "int32", "int64", "uint8", "int8"],
)
def test_philox_bernoulli_dtypes_and_edge_probabilities(device, dtype):
    use_cuda = int(device == "cuda")
    n = 20000
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        for p, expected_mean, tol in [
            (-0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.3, 0.3, 0.02),
            (0.7, 0.7, 0.02),
            (1.0, 1.0, 0.0),
            (1.5, 1.0, 0.0),
        ]:
            b = philox_bernoulli((n,), p=p, seed=77, offset=3, dtype=dtype)
            assert str(b.dtype) == dtype
            arr = b.float64().numpy()
            assert np.all((arr == 0.0) | (arr == 1.0))
            if tol == 0.0:
                assert np.all(arr == expected_mean)
            else:
                assert abs(arr.mean() - expected_mean) < tol


@pytest.mark.parametrize("device", _devices())
def test_philox_edge_shapes_and_multi_output_fusion(device):
    use_cuda = int(device == "cuda")
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        for shape in [(), (0,), (2, 0), (1,), (17,), (16, 33), (4, 5, 7)]:
            u = philox_rand(shape, seed=11, offset=22, dtype="float32")
            assert tuple(u.shape) == shape
            arr = u.numpy()
            assert arr.shape == shape
            if arr.size:
                assert np.all((arr >= 0.0) & (arr < 1.0))

        # Multi-output fusion: syncing both PhiloxOp output and downstream op together
        u = philox_rand((64,), seed=99, offset=5, dtype="float32")
        z = u * 3.0 + 1.0
        jt.sync([u, z])
        np.testing.assert_allclose(z.numpy(), u.numpy() * 3.0 + 1.0, rtol=1e-6, atol=1e-6)

        # Fused Philox + elementwise + partial reduction
        x = jt.ones((16, 32), dtype="float32")
        r = (philox_rand((16, 32), seed=7, offset=0, dtype="float32") * x).sum(1)
        ref = philox_rand((16, 32), seed=7, offset=0, dtype="float32").numpy().sum(axis=1)
        np.testing.assert_allclose(r.numpy(), ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Zero Recompilation Across Varying Seed, Offset & Probability p
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_philox_zero_recompilation_across_20_configs(device):
    use_cuda = int(device == "cuda")
    shape = (256,)
    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", auto_convert_64_to_32=0), jt.no_grad():
        x = jt.ones(shape, dtype="float32")
        x.sync()

        # Warm up 1st call for uniform, normal, bernoulli, and fused dropout
        philox_rand(shape, seed=0, offset=0, dtype="float32").sync()
        philox_randn(shape, seed=0, offset=0, dtype="float32").sync()
        philox_bernoulli(shape, p=0.5, seed=0, offset=0, dtype="float32").sync()
        philox_dropout(x, p=0.25, seed=0, offset=0, training=True).sync()

        jit_files_before = _count_jit_cache_files()
        nvrtc_before = list(jt.core._nvrtc_stats()) if use_cuda else None
        bin_before = list(jt.core._nvrtc_binary_cache_stats()) if use_cuda else None

        seen_sums = set()
        for step in range(1, 21):
            seed = 1000 + step * 17
            offset = step * 3
            p = 0.05 + 0.04 * step  # strictly in (0, 1)
            u = philox_rand(shape, seed=seed, offset=offset, dtype="float32")
            n = philox_randn(shape, seed=seed, offset=offset, dtype="float32")
            b = philox_bernoulli(shape, p=p, seed=seed, offset=offset, dtype="float32")
            d = philox_dropout(x, p=p, seed=seed, offset=offset, training=True)
            jt.sync([u, n, b, d])
            seen_sums.add(round(float(u.numpy().sum()), 4))

        assert len(seen_sums) == 20, "Expected 20 distinct random streams across steps"
        jit_files_after = _count_jit_cache_files()
        assert jit_files_after == jit_files_before, (
            f"Unexpected Tier-1 JIT recompilation on {device}: "
            f"{jit_files_before} -> {jit_files_after}"
        )
        if use_cuda:
            nvrtc_after = list(jt.core._nvrtc_stats())
            bin_after = list(jt.core._nvrtc_binary_cache_stats())
            assert nvrtc_after[1] == nvrtc_before[1], (
                f"Unexpected NVRTC compile: {nvrtc_before[1]} -> {nvrtc_after[1]}"
            )
            assert nvrtc_after[2] == nvrtc_before[2], (
                f"Unexpected NVRTC disk cache hit (new jit_key): {nvrtc_before[2]} -> {nvrtc_after[2]}"
            )
            assert nvrtc_after[4] == nvrtc_before[4], (
                f"Unexpected NVRTC fallback: {nvrtc_before[4]} -> {nvrtc_after[4]}"
            )
            assert bin_after[0] == bin_before[0], (
                f"Unexpected new NVRTC binary: {bin_before[0]} -> {bin_after[0]}"
            )
            assert nvrtc_after[3] >= nvrtc_before[3] + 20


# ---------------------------------------------------------------------------
# 4. Single-Kernel Fusion, Exact Autograd & NVRTC Zero-Fallback Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_philox_dropout_forward_backward_exact_mask(device, dtype):
    use_cuda = int(device == "cuda")
    rng = np.random.default_rng(314)
    x_np = rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float64)
    w_np = rng.uniform(-1.5, 1.5, size=(32, 64)).astype(np.float64)
    p = 0.3
    seed = 42
    offset = 1

    with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", amp_reg=jt.amp_flags.disabled, auto_convert_64_to_32=0):
        x = jt.array(x_np).cast(dtype).start_grad()
        w = jt.array(w_np).cast(dtype).stop_grad()
        y = philox_dropout(x, p=p, seed=seed, offset=offset, training=True)
        assert str(y.dtype) == dtype

        mask = philox_bernoulli(x.shape, p=1.0 - p, seed=seed, offset=offset, dtype="bool")
        scale = 1.0 / (1.0 - p)
        g = jt.grad((y * w).sum(), x)
        jt.sync([y, mask, g])

        m_np = mask.numpy().astype(bool)
        x_q = x.float64().numpy()
        w_q = w.float64().numpy()
        ref_y = np.where(m_np, x_q * scale, 0.0)
        ref_g = np.where(m_np, w_q * scale, 0.0)

        rtol, atol = (1e-12, 1e-12) if dtype == "float64" else (
            (1e-5, 1e-5) if dtype == "float32" else (2e-2, 2e-2)
        )
        np.testing.assert_allclose(y.float64().numpy(), ref_y, rtol=rtol, atol=atol)
        np.testing.assert_allclose(g.float64().numpy(), ref_g, rtol=rtol, atol=atol)

        # Edge modes: training=False, p=0.0, p=1.0, invalid p
        assert philox_dropout(x, p=0.5, seed=seed, offset=offset, training=False) is x
        assert philox_dropout(x, p=0.0, seed=seed, offset=offset, training=True) is x
        y_all_drop = philox_dropout(x, p=1.0, seed=seed, offset=offset, training=True)
        g_all_drop = jt.grad((y_all_drop * w).sum(), x)
        np.testing.assert_array_equal(y_all_drop.float64().numpy(), np.zeros_like(x_q))
        np.testing.assert_array_equal(g_all_drop.float64().numpy(), np.zeros_like(x_q))
        with pytest.raises(ValueError):
            philox_dropout(x, p=-0.1)
        with pytest.raises(ValueError):
            philox_dropout(x, p=1.1)


@pytest.mark.cuda
def test_philox_dropout_single_kernel_nvrtc_zero_fallback_and_zero_mask_alloc():
    capability.require_accelerator("cuda")
    shape = (1024, 1024)  # 4 MiB float32
    with jt.flag_scope(
        use_cuda=1,
        use_nvrtc=1,
        jit_tier="1",
        cuda_kernel_math="strict",
        auto_convert_64_to_32=0,
    ), jt.no_grad():
        x = jt.ones(shape, dtype="float32")
        x.sync()

        # Warm up kernel once
        y0 = philox_dropout(x, p=0.3, seed=42, offset=0, training=True)
        y0.sync()
        del y0
        jt.sync_all(True)
        jt.gc()

        mem_before = jt.core.device_memory_used(0)
        stats_before = list(jt.core._nvrtc_stats())

        y = philox_dropout(x, p=0.3, seed=42, offset=1, training=True)
        y.sync()

        stats_after = list(jt.core._nvrtc_stats())
        mem_after = jt.core.device_memory_used(0)

        # Single fused CUDA kernel launch via NVRTC with 0 nvcc fallbacks and 0 recompiles
        assert stats_after[3] == stats_before[3] + 1, (
            f"Expected exactly 1 fused NVRTC kernel launch for philox_dropout, "
            f"got {stats_after[3] - stats_before[3]}"
        )
        assert stats_after[4] == stats_before[4], (
            f"Unexpected NVRTC fallback: {stats_before[4]} -> {stats_after[4]}"
        )
        assert stats_after[1] == stats_before[1], (
            f"Unexpected NVRTC recompile on offset change: {stats_before[1]} -> {stats_after[1]}"
        )
        # Only the 4 MiB output tensor is retained; no intermediate mask tensor materialized
        assert mem_after - mem_before <= 4 * 1024 * 1024 + 4096

        # Verify nvcc path (use_nvrtc=0) produces bit-identical dropout output
        with jt.flag_scope(use_nvrtc=0):
            y_nvcc = philox_dropout(x, p=0.3, seed=42, offset=1, training=True)
            y_nvcc.sync()
        np.testing.assert_array_equal(y.numpy(), y_nvcc.numpy())


# ---------------------------------------------------------------------------
# 5. Tier-0 Execution (jit_tier="0" and "auto") on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("tier", ["0", "auto"])
def test_philox_tier0_execution_and_parity(device, tier):
    use_cuda = int(device == "cuda")
    shape = (128,)
    x_np = np.linspace(-1.0, 1.0, 128, dtype=np.float32)

    for dtype in ("float32", "float64", "float16", "bfloat16"):
        with jt.flag_scope(
            use_cuda=use_cuda, jit_tier="1", cuda_kernel_math="strict", auto_convert_64_to_32=0
        ), jt.no_grad():
            x_ref = jt.array(x_np).cast(dtype)
            ref_u = philox_rand(shape, seed=55, offset=9, dtype=dtype).float64().numpy()
            ref_n = philox_randn(shape, seed=55, offset=10, dtype=dtype).float64().numpy()
            ref_b = philox_bernoulli(shape, p=0.4, seed=55, offset=11, dtype=dtype).float64().numpy()
            ref_d = philox_dropout(x_ref, p=0.3, seed=55, offset=12, training=True).float64().numpy()

        with jt.flag_scope(
            use_cuda=use_cuda, jit_tier=tier, cuda_kernel_math="strict", auto_convert_64_to_32=0
        ), jt.no_grad():
            x = jt.array(x_np).cast(dtype)
            x.sync()
            s0 = jt.core._jit_tier_stats()
            t0_before = s0[1] + s0[2]

            u = philox_rand(shape, seed=55, offset=9, dtype=dtype)
            u.sync()
            n = philox_randn(shape, seed=55, offset=10, dtype=dtype)
            n.sync()
            b = philox_bernoulli(shape, p=0.4, seed=55, offset=11, dtype=dtype)
            b.sync()
            d = philox_dropout(x, p=0.3, seed=55, offset=12, training=True)
            d.sync()

            s1 = jt.core._jit_tier_stats()
            t0_after = s1[1] + s1[2]
            if tier == "0":
                assert t0_after >= t0_before + 4, (
                    f"Expected Tier-0 execution for Philox ({device}, {dtype}): "
                    f"{t0_before} -> {t0_after}"
                )

            np.testing.assert_array_equal(u.float64().numpy(), ref_u)
            np.testing.assert_array_equal(b.float64().numpy(), ref_b)
            rtol, atol = (1e-12, 1e-12) if dtype == "float64" else (
                (1e-5, 1e-5) if dtype == "float32" else (2e-2, 2e-2)
            )
            np.testing.assert_allclose(n.float64().numpy(), ref_n, rtol=rtol, atol=atol)
            np.testing.assert_allclose(d.float64().numpy(), ref_d, rtol=rtol, atol=atol)

    if tier == "auto":
        jt.core._jit_tier_wait_bg()
