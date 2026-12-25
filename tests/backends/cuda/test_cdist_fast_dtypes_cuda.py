"""CUDA regression tests for multi-dtype fused cdist (float32/float16/bfloat16/float64)."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator


def _ref_cdist_l2(a_np, b_np):
    a64 = a_np.astype(np.float64)
    b64 = b_np.astype(np.float64)
    diff = a64[..., :, None, :] - b64[..., None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


class TestCdistFastDtypesCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        require_accelerator("cuda")
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            yield

    def test_cdist_l2_supports_guards(self):
        from jittor.backends.cuda.kernels.misc.cdist_cuda import supports_cdist_l2

        for dt in ("float32", "float16", "bfloat16", "float64"):
            a = jt.zeros((2, 16, 8), dtype=dt).stop_grad()
            b = jt.zeros((2, 12, 8), dtype=dt).stop_grad()
            assert supports_cdist_l2(a, b, p=2.0)
            assert not supports_cdist_l2(a, b, p=1.0)
            assert not supports_cdist_l2(a.start_grad(), b, p=2.0)
            a.stop_grad()
            assert not supports_cdist_l2(a, b.start_grad(), p=2.0)
            b.stop_grad()
            assert not supports_cdist_l2(a, jt.zeros((2, 12, 7), dtype=dt).stop_grad(), p=2.0)
            assert not supports_cdist_l2(a, jt.zeros((3, 12, 8), dtype=dt).stop_grad(), p=2.0)

        # Mismatched dtypes and unsupported integer dtype
        assert not supports_cdist_l2(
            jt.zeros((2, 8, 8), dtype="float16").stop_grad(),
            jt.zeros((2, 8, 8), dtype="bfloat16").stop_grad(),
            p=2.0,
        )
        assert not supports_cdist_l2(
            jt.zeros((2, 8, 8), dtype="int32").stop_grad(),
            jt.zeros((2, 8, 8), dtype="int32").stop_grad(),
            p=2.0,
        )
        # Tiny-output ultra-wide-feature guard defers to multi-SM reduction
        assert not supports_cdist_l2(
            jt.zeros((1, 1, 70000), dtype="bfloat16").stop_grad(),
            jt.zeros((1, 1, 70000), dtype="bfloat16").stop_grad(),
            p=2.0,
        )
        assert not supports_cdist_l2(
            jt.zeros((1, 26, 70000), dtype="bfloat16").stop_grad(),
            jt.zeros((1, 1, 70000), dtype="bfloat16").stop_grad(),
            p=2.0,
        )
        assert supports_cdist_l2(
            jt.zeros((1, 128, 70000), dtype="bfloat16").stop_grad(),
            jt.zeros((1, 1, 70000), dtype="bfloat16").stop_grad(),
            p=2.0,
        )
        # FP64 uses a lower 16384 feature cutoff for tiny output pair counts
        assert not supports_cdist_l2(
            jt.zeros((1, 1, 32768), dtype="float64").stop_grad(),
            jt.zeros((1, 1, 32768), dtype="float64").stop_grad(),
            p=2.0,
        )
        assert supports_cdist_l2(
            jt.zeros((1, 1, 16384), dtype="float64").stop_grad(),
            jt.zeros((1, 1, 16384), dtype="float64").stop_grad(),
            p=2.0,
        )

    def test_cdist_l2_all_dtypes_tiled_vectorized_and_wide_reduce(self):
        from jittor.backends.cuda.kernels.misc.cdist_cuda import (
            _cdist_l2_kernel,
            cdist_l2_cuda,
        )

        rng = np.random.default_rng(2026)
        # Cover:
        # - 32x32 short/odd/4D paths
        # - 64x64 vectorized float4/uint4 paths with non-multiple-of-64 tail rows/cols
        # - wide-reduce path (tiles32 < 32 && D >= 256, and D > 4096)
        shapes = [
            ((19, 13), (23, 13)),
            ((2, 37, 35), (2, 41, 35)),
            ((2, 3, 17, 16), (2, 3, 19, 16)),
            ((4, 197, 72), (4, 203, 72)),
            ((1, 1, 4096), (1, 1, 4096)),
            ((2, 4, 8192), (2, 3, 8192)),
            ((1, 4096), (1024, 4096)),
            ((1024, 4096), (1, 4096)),
            ((8, 512), (256, 512)),
            ((256, 512), (8, 512)),
            ((16, 512), (256, 512)),
            ((256, 512), (16, 512)),
            ((32, 512), (256, 512)),
            ((256, 512), (32, 512)),
            ((65, 257), (65, 257)),
            ((257, 257), (257, 257)),
            ((128, 255), (128, 255)),
        ]
        tolerances = {
            "float32": (1e-4, 1e-4),
            "float16": (1.5e-2, 1.5e-2),
            "bfloat16": (4e-2, 4e-2),
            "float64": (1e-12, 1e-12),
        }

        for dt, (rtol, atol) in tolerances.items():
            k0 = _cdist_l2_kernel(dt)
            for sa, sb in shapes:
                a_raw = rng.standard_normal(sa).astype(np.float32) * 0.5
                b_raw = rng.standard_normal(sb).astype(np.float32) * 0.5
                a = jt.array(a_raw, dtype="float32").cast(dt).stop_grad()
                b = jt.array(b_raw, dtype="float32").cast(dt).stop_grad()
                out = cdist_l2_cuda(a, b, p=2.0)
                assert str(out.dtype) == dt
                assert out.is_stop_grad()
                assert tuple(out.shape) == sa[:-2] + (sa[-2], sb[-2])
                ref = _ref_cdist_l2(a.cast("float64").numpy(), b.cast("float64").numpy())
                np.testing.assert_allclose(out.cast("float64").numpy(), ref, rtol=rtol, atol=atol)

            # Coincident points must produce exact 0.0 (no NaN / negative sqrt)
            same = jt.array(rng.standard_normal((2, 68, 64)).astype(np.float32)).cast(dt).stop_grad()
            diag = cdist_l2_cuda(same, same, p=2.0).cast("float64").numpy()
            for bi in range(2):
                np.testing.assert_array_equal(np.diag(diag[bi]), np.zeros(68, dtype=np.float64))

            # Verify compiled kernel handle reuse across shapes
            assert _cdist_l2_kernel(dt) is k0

    def test_cdist_l2_wide_feature_component_ordering_and_misaligned_views(self):
        """Verify wide-feature component permutation invariance and misaligned 16B view safety."""
        from jittor.backends.cuda.kernels.misc.cdist_cuda import cdist_l2_cuda

        # 1. Wide-feature component ordering (26 x 1 x (2^21 + 1)) invoked directly via cdist_l2_cuda
        # to exercise jt_cdist_l2_wide_reduce_t directly (public torch.cdist uses multi-SM fallback for <128 pairs):
        # large component at index 0 vs index -1 must both match exact ~135.7645 (136 BF16 / 135.75 FP16).
        d_wide = (1 << 21) + 1
        x_np = np.full((26, d_wide), 1.0 / 32.0, dtype=np.float32)
        x_np[::2, 0] = 128.0
        x_np[1::2, -1] = 128.0
        z_np = np.zeros((1, d_wide), dtype=np.float32)
        for dt, expected in [("bfloat16", 136.0), ("float16", 135.75)]:
            a = jt.array(x_np, dtype="float32").cast(dt).stop_grad()
            b = jt.array(z_np, dtype="float32").cast(dt).stop_grad()
            got = cdist_l2_cuda(a, b, p=2.0).cast("float32").numpy()[:, 0]
            np.testing.assert_allclose(got, np.full((26,), expected, dtype=np.float32), rtol=0, atol=0)

        # 2. Contiguous storage-offset view on a 64x64-eligible shape (64+ blocks, D=72) so
        # pointer alignment modulo 16 is actually non-zero (exercising the 16B alignment guard).
        rng = np.random.default_rng(77)
        for dt, (rtol, atol) in [
            ("float32", (1e-4, 1e-4)),
            ("float16", (1.5e-2, 1.5e-2)),
            ("bfloat16", (4e-2, 4e-2)),
            ("float64", (1e-12, 1e-12)),
        ]:
            n_a = 4 * 197 * 72
            raw_a = jt.array(rng.standard_normal(n_a + 1).astype(np.float32) * 0.5).cast(dt).stop_grad()
            raw_a.sync()
            a_off = raw_a[1:].reshape(4, 197, 72)
            assert a_off._storage_is_contiguous() and int(a_off._storage_offset()) == 1
            b = jt.array(rng.standard_normal((4, 203, 72)).astype(np.float32) * 0.5).cast(dt).stop_grad()
            out = cdist_l2_cuda(a_off, b, p=2.0)
            ref = _ref_cdist_l2(a_off.cast("float64").numpy(), b.cast("float64").numpy())
            np.testing.assert_allclose(out.cast("float64").numpy(), ref, rtol=rtol, atol=atol)

        # 3. Non-contiguous transposed inputs across all 4 dtypes
        for dt, (rtol, atol) in [
            ("float32", (1e-4, 1e-4)),
            ("float16", (1.5e-2, 1.5e-2)),
            ("bfloat16", (4e-2, 4e-2)),
            ("float64", (1e-12, 1e-12)),
        ]:
            a_t = jt.array(rng.standard_normal((4, 64, 70)).astype(np.float32) * 0.5).cast(dt).stop_grad()
            b_t = jt.array(rng.standard_normal((4, 64, 75)).astype(np.float32) * 0.5).cast(dt).stop_grad()
            a_t.sync()
            b_t.sync()
            a_nc = a_t.transpose(0, 2, 1)
            b_nc = b_t.transpose(0, 2, 1)
            assert not a_nc._storage_is_contiguous()
            out = cdist_l2_cuda(a_nc, b_nc, p=2.0)
            ref = _ref_cdist_l2(a_nc.cast("float64").numpy(), b_nc.cast("float64").numpy())
            np.testing.assert_allclose(out.cast("float64").numpy(), ref, rtol=rtol, atol=atol)

    def test_cdist_l2_edge_values_and_large_batch(self):
        """Verify NaN, Inf-Inf, finite-vs-Inf, large/tiny finite diffs, and B > 65535."""
        from jittor.backends.cuda.kernels.misc.cdist_cuda import cdist_l2_cuda

        for dt in ("float32", "float16", "bfloat16", "float64"):
            # Special values across both 32x32 (D=4) and wide_reduce (D=512)
            for d_feat in (4, 512):
                a_np = np.zeros((6, d_feat), dtype=np.float64)
                b_np = np.zeros((1, d_feat), dtype=np.float64)
                a_np[0, 0] = np.nan
                a_np[1, 0] = np.inf
                b_np[0, 1] = 0.0
                a_np[2, 0] = np.inf
                a_np[2, 1] = -np.inf
                a_np[3, 0] = 1e-2
                a_np[4, 0] = 256.0      # > sqrt(FP16_MAX) -> avoids FP16 intermediate square overflow
                a_np[5, 0] = 2.0 ** -20 # tiny subnormal/small diff -> avoids FP16 square underflow
                a = jt.array(a_np, dtype="float64").cast(dt).stop_grad()
                b = jt.array(b_np, dtype="float64").cast(dt).stop_grad()
                got = cdist_l2_cuda(a, b, p=2.0).cast("float64").numpy()[:, 0]
                assert np.isnan(got[0])
                assert np.isinf(got[1]) and got[1] > 0
                assert np.isinf(got[2]) and got[2] > 0
                assert np.isfinite(got[3]) and got[3] > 0
                assert np.isfinite(got[4]) and abs(got[4] - 256.0) < 1e-3
                assert got[5] == 2.0 ** -20

                # Inf - Inf -> NaN
                ai = np.zeros((1, d_feat), dtype=np.float64)
                bi = np.zeros((1, d_feat), dtype=np.float64)
                ai[0, 0] = np.inf
                bi[0, 0] = np.inf
                got_ii = cdist_l2_cuda(
                    jt.array(ai, dtype="float64").cast(dt).stop_grad(),
                    jt.array(bi, dtype="float64").cast(dt).stop_grad(),
                    p=2.0,
                ).cast("float64").numpy()
                assert np.isnan(got_ii[0, 0])

            # B > 65535 grid-z loop coverage
            b_big = 65536
            a_big = jt.ones((b_big, 1, 4), dtype=dt).stop_grad()
            b_big_t = jt.zeros((b_big, 1, 4), dtype=dt).stop_grad()
            got_big = cdist_l2_cuda(a_big, b_big_t, p=2.0).cast("float64").numpy()
            assert got_big.shape == (b_big, 1, 1)
            assert float(got_big[0, 0, 0]) == 2.0 and float(got_big[-1, 0, 0]) == 2.0
