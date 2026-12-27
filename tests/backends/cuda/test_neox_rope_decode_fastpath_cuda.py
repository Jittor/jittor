"""CUDA tests for zero-stride broadcast NeoX RoPE fast path and dispatch overhead guards."""

import gc
import unittest
from unittest import mock

import numpy as np

from _helpers import capability as _test_capability
import jittor as jt
from jittor._runtime.dispatch import try_dispatch


def _has_cuda():
    return bool(_test_capability.check_accelerator("cuda", backend=jt).enabled)


def _neox_rope_ref_np(x_np, cos_np, sin_np, dtype_name):
    """Exact half-split NeoX RoPE reference matching eager half/bf16 rounding."""
    if dtype_name == "float32":
        half = x_np.shape[-1] // 2
        rot = np.concatenate((-x_np[..., half:], x_np[..., :half]), axis=-1)
        return (x_np * cos_np + rot * sin_np).astype(np.float32)
    # Use eager Jittor arithmetic on contiguous copies for exact bf16/fp16 rounding parity
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        x = jt.array(x_np, dtype="float32").cast(dtype_name)
        c = jt.array(cos_np, dtype="float32").cast(dtype_name)
        s = jt.array(sin_np, dtype="float32").cast(dtype_name)
        half = x.shape[-1] // 2
        rot = jt.concat((-x[..., half:], x[..., :half]), dim=-1)
        ref = (x * c) + (rot * s)
        jt.sync([ref], True)
        return ref.float32().numpy()


def _make_finished_bcast_view(base, target_shape):
    """Create a finished zero-stride broadcast view matching dynamic-decode cos layout."""
    bcast = base.broadcast(target_shape)
    jt.sync([base, bcast], True)
    return bcast


@unittest.skipUnless(_has_cuda(), "CUDA is required")
class TestNeoxRopeDecodeFastpathCuda(unittest.TestCase):
    def _offset_tensor(self, values, dtype, dlpack=True):
        padded = np.concatenate((np.zeros(1, np.float32), values.ravel()))
        root = jt.array(padded).cast(dtype).to("cuda").sync()
        view = root[1:].reshape(values.shape).sync()
        self.assertEqual(view._storage_offset(), 1)
        ptr = view.device_raw_ptr
        self.assertEqual(ptr % 16, 4 if dtype == "float32" else 2)
        if not dlpack:
            return view
        alias = jt.from_dlpack(jt.to_dlpack(view), copy=False)
        self.assertEqual(alias._storage_offset(), 0)
        self.assertEqual(alias.device_raw_ptr, ptr)
        self.assertEqual(alias.location(), "device")
        return alias

    def test_mixed_weight_dtype_sliced_and_dlpack(self):
        from jittor.nn.serving_ops import rms_norm

        rng = np.random.default_rng(51)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            values = rng.normal(size=(1, 4, 1, 512)).astype(np.float32)
            weights = rng.normal(size=512).astype(np.float32)
            x = jt.array(values).cast("bfloat16").sync()
            gamma = jt.array(weights).to("cuda").sync()
            for rbw in (True, False):
                expected = rms_norm(x, gamma, round_before_weight=rbw)
                self.assertEqual(expected.dtype, x.dtype)
                ref = expected.float32().numpy()
                for dlpack in (False, True):
                    x_off = self._offset_tensor(values, "bfloat16", dlpack)
                    g_off = self._offset_tensor(weights, "float32", dlpack)
                    for a, g in ((x_off, gamma), (x, g_off), (x_off, g_off)):
                        out = rms_norm(a, g, round_before_weight=rbw)
                        self.assertEqual(out.dtype, x.dtype)
                        self.assertEqual(out.sync().location(), "device")
                        np.testing.assert_array_equal(out.float32().numpy(), ref)

    def test_interleaved_independent_frequency_offsets(self):
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        rng = np.random.default_rng(52)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x = self._offset_tensor(rng.normal(size=(1, 4, 2, 128)).astype(np.float32), "bfloat16")
            gamma = self._offset_tensor(rng.normal(size=128).astype(np.float32), "bfloat16")
            c, s = rng.normal(size=(2, 1, 1, 2, 128)).astype(np.float32)
            cos, sin = (jt.array(f).to("cuda").sync() for f in (c, s))
            outputs = []
            for dlpack in (False, True):
                co = self._offset_tensor(c, "float32", dlpack)
                so = self._offset_tensor(s, "float32", dlpack)
                with jt.flag_scope(keep_graph=1):
                    norm = rnc._rms_norm_cuda(x, gamma)
                for a, b in ((co, sin), (cos, so), (co, so)):
                    self.assertIsNotNone(rnc._lookup_rms_norm_src(norm), (dlpack, norm.is_finished))
                    out = rnc._rms_norm_interleaved_rope_cuda(norm, a, b)
                    self.assertIsNotNone(out)
                    outputs.append(out)
            jt.sync(outputs + [norm], True)
            y = norm.float32().numpy()
            rot = np.empty_like(y)
            rot[..., ::2], rot[..., 1::2] = -y[..., 1::2], y[..., ::2]
            ref = jt.array(y * c + rot * s).cast("bfloat16").float32().numpy()
            for out in outputs:
                np.testing.assert_array_equal(out.float32().numpy(), ref)

    def test_dlpack_packed_views_and_fused_rounding(self):
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        from jittor.nn.functional._parallel_linear import PackedLinears, parallel_linear_scope

        rng = np.random.default_rng(53)
        shape = (1, 4, 3, 128)
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
            for dtype in ("bfloat16", "float16"):
                packed = self._offset_tensor(rng.normal(size=(1, 3, 1024)).astype(np.float32), dtype)
                gamma = self._offset_tensor(rng.normal(size=128).astype(np.float32), dtype)
                c, s = [self._offset_tensor(f, dtype)
                        for f in rng.normal(size=(2, 1, 1, 3, 128)).astype(np.float32)]
                planner = PackedLinears.__new__(PackedLinears)
                planner.slices = {}
                with parallel_linear_scope(planner):
                    def packed_view(start):
                        part = packed[:, :, start:start + 512].contiguous()
                        planner.slices[part.id] = (packed, start, start + 512)
                        return part.reshape(1, 3, 4, 128).transpose(0, 2, 1, 3)

                    q, k = packed_view(0), packed_view(512)
                    single = rnc._rms_norm_cuda(q, gamma)
                    weightless = rnc._rms_norm_weightless_cuda(k)
                    self.assertEqual(single._inputs()[0].var_ptr, packed.var_ptr)
                    self.assertEqual(weightless._inputs()[0].var_ptr, packed.var_ptr)
                    jt.sync([single, weightless], True)
                    for finished in (False, True):
                        # A pending product would allocate fresh, aligned storage.
                        # Use the actual offset inputs for the finished broadcast.
                        if finished:
                            cos, sin = [_make_finished_bcast_view(f, shape) for f in (c, s)]
                        else:
                            cos, sin = [(f + f).broadcast(shape) for f in (c, s)]
                            self.assertFalse(cos.is_finished or sin.is_finished)
                        q, k = packed_view(0), packed_view(512)
                        self.assertTrue(rnc._resolve_dense_view_layout(q)[3])
                        self.assertIsNotNone(rnc._resolve_neox_freq_layout(cos, shape))
                        raw = rnc._try_packed_neox_rope_cuda(q, cos, sin)
                        self.assertIsNotNone(raw)
                        self.assertEqual(raw._inputs()[0].var_ptr, packed.var_ptr)
                        qn = rnc._rms_norm_cuda(q, gamma)
                        kn = rnc._rms_norm_cuda(k, gamma)
                        self.assertEqual(len(kn._inputs()), 3)  # dual view
                        # Keep a single-output fusion live independently of the merged pair.
                        solo = rnc._try_rms_norm_neox_rope_cuda(qn, cos, sin)
                        self.assertIsNotNone(solo)
                        qrot = rnc._try_rms_norm_neox_rope_cuda(qn, cos, sin)
                        krot = rnc._try_rms_norm_neox_rope_cuda(kn, cos, sin)
                        self.assertIsNotNone(qrot)
                        self.assertIsNotNone(krot)
                        self.assertEqual(len(krot._inputs()), 5)  # merged Q/K
                        jt.sync([raw, solo, qrot, krot, qn, kn, cos, sin], True)
                        np.testing.assert_array_equal(solo.float32().numpy(), qrot.float32().numpy())
                        np.testing.assert_array_equal(qn.float32().numpy(), single.float32().numpy())
                        for y, out in ((q, raw), (qn, qrot), (kn, krot)):
                            ref = _neox_rope_ref_np(
                                y.float32().numpy(), cos.float32().numpy(), sin.float32().numpy(), dtype)
                            np.testing.assert_array_equal(out.float32().numpy(), ref)
                            standalone = rnc._get_neox_rope_cuda_impl()(
                                y, *rnc._collapse_neox_broadcast_pair(y, cos, sin))
                            self.assertIsNotNone(standalone)
                            np.testing.assert_array_equal(standalone.float32().numpy(), ref)
                    k_np = k.float32().numpy()
                    wl = jt.array(k_np / np.sqrt((k_np * k_np).mean(-1, keepdims=True) + 1e-6))
                    np.testing.assert_array_equal(weightless.float32().numpy(), wl.cast(dtype).float32().numpy())

    def test_rms_norm_real_capacity_eviction_and_live_cleanup(self):
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        gc.collect()
        tags = rnc._RMS_NORM_LIVE_TAGS
        ptrs = set(rnc._RMS_NORM_LIVE_BY_PTR)
        rng = np.random.default_rng(54)
        with jt.flag_scope(use_cuda=1, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
            x = self._offset_tensor(rng.normal(size=(1, 2, 4, 128)).astype(np.float32), "bfloat16")
            gamma = self._offset_tensor(rng.normal(size=128).astype(np.float32), "bfloat16")
            c, s = [self._offset_tensor(f, "bfloat16")
                    for f in rng.normal(size=(2, 1, 1, 2, 128)).astype(np.float32)]
            with jt.flag_scope(keep_graph=1):
                pending = [rnc._rms_norm_cuda(x, gamma) for _ in range(257)]
            self.assertTrue(all(not y.is_finished for y in pending))
            first = int(pending[0].var_ptr)
            self.assertEqual(len(rnc._RMS_NORM_SRC), 256)
            self.assertNotIn(first, rnc._RMS_NORM_SRC)
            self.assertIn(int(pending[-1].var_ptr), rnc._RMS_NORM_SRC)
            self.assertIn(first, rnc._RMS_NORM_LIVE_BY_PTR)
            self.assertEqual(rnc._RMS_NORM_LIVE_TAGS, tags + len(pending))
            # Producer traversal can return a new wrapper with no Python attributes.
            del pending[0]._jt_rms_norm_src
            y = pending[0].transpose(0, 2, 1, 3)
            fused = rnc._try_rms_norm_neox_rope_cuda(y, c, s)
            self.assertIsNotNone(fused)
            jt.sync([fused, y], True)
            ref = _neox_rope_ref_np(y.float32().numpy(), c.float32().numpy(), s.float32().numpy(), "bfloat16")
            np.testing.assert_array_equal(fused.float32().numpy(), ref)
            del y, fused, pending
        gc.collect()
        self.assertEqual(rnc._RMS_NORM_LIVE_TAGS, tags)
        self.assertEqual(set(rnc._RMS_NORM_LIVE_BY_PTR), ptrs)

    def test_finished_zero_stride_broadcast_cos_sin_fastpath_and_parity(self):
        """Finished zero-stride broadcast cos/sin views hit fused NeoX RoPE across BF16/FP16/FP32."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        rng = np.random.default_rng(20261226)
        cases = [
            # (x_shape, factor_shape, dtype_name)
            ((1, 16, 1, 128), (1, 1, 1, 128), "bfloat16"),
            ((1, 8, 1, 128), (1, 1, 1, 128), "bfloat16"),
            ((2, 16, 5, 128), (2, 1, 5, 128), "bfloat16"),
            ((1, 16, 1, 64), (1, 1, 1, 64), "bfloat16"),
            ((1, 16, 1, 128), (1, 1, 1, 128), "float16"),
            ((2, 8, 4, 64), (1, 1, 4, 64), "float16"),
            ((1, 16, 1, 128), (1, 1, 1, 128), "float32"),
            ((2, 8, 3, 64), (2, 1, 3, 64), "float32"),
        ]
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for x_shape, f_shape, dt_name in cases:
                x_raw = rng.standard_normal(x_shape).astype(np.float32) * 0.5
                ang = rng.uniform(-1.5, 1.5, size=f_shape).astype(np.float32)
                c_raw = np.cos(ang).astype(np.float32)
                s_raw = np.sin(ang).astype(np.float32)

                x = jt.array(x_raw, dtype="float32").cast(dt_name)
                cos_base = jt.array(c_raw, dtype="float32").cast(dt_name)
                sin_base = jt.array(s_raw, dtype="float32").cast(dt_name)
                cos_b = _make_finished_bcast_view(cos_base, x_shape)
                sin_b = _make_finished_bcast_view(sin_base, x_shape)
                jt.sync([x, cos_base, sin_base], True)

                self.assertTrue(cos_b.is_finished)
                self.assertFalse(cos_b._storage_is_contiguous())
                # Raw _neox_rope misses because finished broadcast view shape != sin_base shape.
                self.assertIsNone(jt.core._neox_rope(x, cos_b, sin_base))

                ref = _neox_rope_ref_np(
                    x.float32().numpy(),
                    cos_base.float32().numpy(),
                    sin_base.float32().numpy(),
                    dt_name,
                )

                # 1) cos broadcast-expanded, sin contiguous (exact Qwen3 dynamic-decode pattern)
                self.assertTrue(
                    rnc._neox_rope_rms_or_tag_supports(x, cos_b, sin_base),
                    f"supports declined cos_b for {x_shape} {dt_name}",
                )
                out1 = try_dispatch("nn.neox_rope.inference", x, cos_b, sin_base)
                self.assertIsNotNone(out1, f"dispatch missed cos_b for {x_shape} {dt_name}")
                if dt_name == "bfloat16" and x_shape[-1] == 64:
                    self.assertIsNone(rnc._lookup_neox_rope_bf16_src(out1))
                jt.sync([out1], True)
                np.testing.assert_array_equal(
                    out1.float32().numpy(), ref,
                    err_msg=f"cos_b mismatch {x_shape} {dt_name}",
                )

                # 2) sin broadcast-expanded, cos contiguous
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x, cos_base, sin_b))
                out2 = try_dispatch("nn.neox_rope.inference", x, cos_base, sin_b)
                self.assertIsNotNone(out2, f"dispatch missed sin_b for {x_shape} {dt_name}")
                jt.sync([out2], True)
                np.testing.assert_array_equal(
                    out2.float32().numpy(), ref,
                    err_msg=f"sin_b mismatch {x_shape} {dt_name}",
                )

                # 3) both cos and sin broadcast-expanded
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x, cos_b, sin_b))
                out3 = try_dispatch("nn.neox_rope.inference", x, cos_b, sin_b)
                self.assertIsNotNone(out3, f"dispatch missed both bcast for {x_shape} {dt_name}")
                jt.sync([out3], True)
                np.testing.assert_array_equal(
                    out3.float32().numpy(), ref,
                    err_msg=f"both bcast mismatch {x_shape} {dt_name}",
                )

    def test_nonzero_storage_offset_rank_mismatch_and_transposed_x(self):
        """Non-zero storage_offset (aligned & unaligned), rank-mismatched factors, and seq-major x."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        rng = np.random.default_rng(77)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1) Aligned non-zero offset (offset = 10 * 128 = 1280)
            big_c = jt.array(rng.standard_normal((32, 128)).astype(np.float32)).cast("bfloat16")
            big_s = jt.array(rng.standard_normal((32, 128)).astype(np.float32)).cast("bfloat16")
            x = jt.array(rng.standard_normal((1, 16, 5, 128)).astype(np.float32)).cast("bfloat16")
            jt.sync([big_c, big_s, x], True)
            cos_sub = big_c[10:15].reshape(1, 1, 5, 128)
            sin_sub = big_s[10:15].reshape(1, 1, 5, 128)
            cos_b = _make_finished_bcast_view(cos_sub, (1, 16, 5, 128))
            jt.sync([sin_sub], True)
            self.assertEqual(int(cos_b._storage_offset()), 1280)
            out = try_dispatch("nn.neox_rope.inference", x, cos_b, sin_sub)
            self.assertIsNotNone(out)
            jt.sync([out], True)
            ref = _neox_rope_ref_np(
                x.float32().numpy(), cos_sub.float32().numpy(), sin_sub.float32().numpy(), "bfloat16"
            )
            np.testing.assert_array_equal(out.float32().numpy(), ref)

            # 2) Unaligned non-zero offset (offset = 3 elements, not multiple of 8 -> scalar fallback)
            flat_c = jt.array(rng.standard_normal((256,)).astype(np.float32)).cast("bfloat16")
            flat_s = jt.array(rng.standard_normal((256,)).astype(np.float32)).cast("bfloat16")
            x1 = jt.array(rng.standard_normal((1, 8, 1, 128)).astype(np.float32)).cast("bfloat16")
            jt.sync([flat_c, flat_s, x1], True)
            c_un = flat_c._strided_view(jt.NanoVector((1, 8, 1, 128)), jt.NanoVector((128, 0, 128, 1)), 3)
            s_un = flat_s._strided_view(jt.NanoVector((1, 1, 1, 128)), jt.NanoVector((128, 128, 128, 1)), 3)
            jt.sync([c_un, s_un], True)
            self.assertEqual(int(c_un._storage_offset()), 3)
            out_un = try_dispatch("nn.neox_rope.inference", x1, c_un, s_un)
            self.assertIsNotNone(out_un)
            jt.sync([out_un], True)
            ref_un = _neox_rope_ref_np(
                x1.float32().numpy(),
                flat_c[3:131].reshape(1, 1, 1, 128).float32().numpy(),
                flat_s[3:131].reshape(1, 1, 1, 128).float32().numpy(),
                "bfloat16",
            )
            np.testing.assert_array_equal(out_un.float32().numpy(), ref_un)

            # 3) Rank-mismatched factors: 4D broadcast cos + 3D / 2D / 1D contiguous sin
            for sin_shape in ((1, 1, 128), (1, 128), (128,)):
                c0 = jt.array(rng.standard_normal(sin_shape).astype(np.float32)).cast("bfloat16")
                s0 = jt.array(rng.standard_normal(sin_shape).astype(np.float32)).cast("bfloat16")
                cb4 = _make_finished_bcast_view(c0, (1, 8, 1, 128))
                jt.sync([s0], True)
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x1, cb4, s0))
                out_rk = try_dispatch("nn.neox_rope.inference", x1, cb4, s0)
                self.assertIsNotNone(out_rk, f"rank mismatch failed for sin_shape={sin_shape}")
                jt.sync([out_rk], True)
                ref_rk = _neox_rope_ref_np(
                    x1.float32().numpy(),
                    c0.float32().numpy().reshape((1,) * (4 - len(sin_shape)) + sin_shape),
                    s0.float32().numpy().reshape((1,) * (4 - len(sin_shape)) + sin_shape),
                    "bfloat16",
                )
                np.testing.assert_array_equal(out_rk.float32().numpy(), ref_rk)

            # 4) Seq-major transposed x (B, S, H, D) -> transpose(0, 2, 1, 3) + broadcast cos
            x_seq = jt.array(rng.standard_normal((2, 4, 8, 128)).astype(np.float32)).cast("bfloat16")
            jt.sync([x_seq], True)
            x_t = x_seq.transpose(0, 2, 1, 3)  # (2, 8, 4, 128), non-contiguous view
            c_t = jt.array(rng.standard_normal((1, 1, 4, 128)).astype(np.float32)).cast("bfloat16")
            s_t = jt.array(rng.standard_normal((1, 1, 4, 128)).astype(np.float32)).cast("bfloat16")
            cb_t = _make_finished_bcast_view(c_t, (2, 8, 4, 128))
            jt.sync([s_t], True)
            out_t = try_dispatch("nn.neox_rope.inference", x_t, cb_t, s_t)
            self.assertIsNotNone(out_t)
            jt.sync([out_t], True)
            ref_t = _neox_rope_ref_np(
                x_t.float32().numpy(), c_t.float32().numpy(), s_t.float32().numpy(), "bfloat16"
            )
            np.testing.assert_array_equal(out_t.float32().numpy(), ref_t)

    def test_non_collapsible_strided_and_invalid_inputs_decline_cleanly(self):
        """Gapped, transposed, zero-last-stride, dtype-mismatched, odd-dim, and CPU inputs must decline."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x = jt.randn((2, 8, 4, 128), dtype="float32").cast("bfloat16")
            sin_ok = jt.randn((2, 1, 4, 128), dtype="float32").cast("bfloat16")
            jt.sync([x, sin_ok], True)

            # 1) Gapped (stride != dense) along seq axis: stride(2) = 256 instead of 128
            big = jt.randn((2, 1, 8, 128), dtype="float32").cast("bfloat16")
            jt.sync([big], True)
            cos_gapped = big._strided_view(
                jt.NanoVector((2, 8, 4, 128)), jt.NanoVector((1024, 0, 256, 1)), 0
            )
            jt.sync([cos_gapped], True)
            self.assertIsNone(rnc._plan_neox_broadcast_pair(x, cos_gapped, sin_ok))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x, cos_gapped, sin_ok))

            # 2) Transposed B/L strides on cos (stride(0)=128, stride(2)=256)
            cos_trans = big._strided_view(
                jt.NanoVector((2, 8, 4, 128)), jt.NanoVector((128, 0, 256, 1)), 0
            )
            jt.sync([cos_trans], True)
            self.assertIsNone(rnc._plan_neox_broadcast_pair(x, cos_trans, sin_ok))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x, cos_trans, sin_ok))

            # 3) Last-dim zero stride (broadcast along head_dim) -> must reject
            scalar_c = jt.randn((2, 1, 4, 1), dtype="float32").cast("bfloat16")
            cos_zero_last = _make_finished_bcast_view(scalar_c, (2, 8, 4, 128))
            self.assertIsNone(rnc._plan_neox_broadcast_pair(x, cos_zero_last, sin_ok))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x, cos_zero_last, sin_ok))

            # 4) Mismatched dtype (fp32 cos with bf16 x)
            c_f32 = jt.randn((2, 1, 4, 128), dtype="float32")
            cb_f32 = _make_finished_bcast_view(c_f32, (2, 8, 4, 128))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x, cb_f32, sin_ok))

            # 5) Odd head_dim
            x_odd = jt.randn((1, 4, 1, 127), dtype="float32").cast("bfloat16")
            c_odd = _make_finished_bcast_view(
                jt.randn((1, 1, 1, 127), dtype="float32").cast("bfloat16"), (1, 4, 1, 127)
            )
            s_odd = jt.randn((1, 1, 1, 127), dtype="float32").cast("bfloat16")
            jt.sync([x_odd, s_odd], True)
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_odd, c_odd, s_odd))

            # 6) Non-4D x (3D)
            x3 = jt.randn((1, 8, 128), dtype="float32").cast("bfloat16")
            c3 = _make_finished_bcast_view(
                jt.randn((1, 1, 128), dtype="float32").cast("bfloat16"), (1, 8, 128)
            )
            s3 = jt.randn((1, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([x3, s3], True)
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x3, c3, s3))

            # 7) Explicit CPU tensors must be rejected even if called directly
            with jt.flag_scope(use_cuda=0):
                xc = jt.randn((1, 8, 1, 128), dtype="float32").cast("bfloat16")
                cc_base = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
                cc = cc_base.broadcast((1, 8, 1, 128))
                sc = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
                jt.sync([xc, cc_base, cc, sc], True)
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(xc, cc, sc))

    def test_aliasing_inplace_mutation_and_autograd_safety(self):
        """In-place mutation of broadcast base before sync cannot corrupt output; autograd declines."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        rng = np.random.default_rng(314)
        with jt.flag_scope(use_cuda=1):
            # 1) Aliasing / in-place mutation before syncing RoPE output
            with jt.no_grad():
                x = jt.array(rng.standard_normal((1, 16, 1, 128)).astype(np.float32)).cast("bfloat16")
                cos_base = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
                sin_base = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
                cos_b = _make_finished_bcast_view(cos_base, (1, 16, 1, 128))
                jt.sync([x, sin_base], True)

                ref_before = _neox_rope_ref_np(
                    x.float32().numpy(), cos_base.float32().numpy(), sin_base.float32().numpy(), "bfloat16"
                )
                out = try_dispatch("nn.neox_rope.inference", x, cos_b, sin_base)
                self.assertIsNotNone(out)
                # Mutate cos_base storage in-place BEFORE syncing out!
                cos_base.assign(cos_base + 10.0)
                jt.sync([out, cos_base], True)
                np.testing.assert_array_equal(
                    out.float32().numpy(), ref_before,
                    err_msg="In-place mutation of broadcast base corrupted pending fused NeoX RoPE output",
                )

            # 2) Autograd safety: requires_grad=True under grad-enabled mode MUST decline
            with jt.enable_grad():
                xg = jt.randn((1, 16, 1, 128), dtype="float32").cast("bfloat16")
                xg.start_grad()
                cg_base = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16").stop_grad()
                sg_base = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16").stop_grad()
                cg_b = _make_finished_bcast_view(cg_base, (1, 16, 1, 128))
                jt.sync([xg, sg_base], True)
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(xg, cg_b, sg_base))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", xg, cg_b, sg_base))

    def test_cuda_graph_capture_and_replay_with_broadcast_cos(self):
        """CUDA Graph capture and replay works with zero-stride broadcast cos collapse."""
        if not jt.graph_capture_supported():
            self.skipTest("CUDA graph capture unavailable")
        rng = np.random.default_rng(555)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            def fn(x, cos_base, sin_base):
                # Construct the finished zero-stride broadcast view inside fn
                # (graph_replay copies top-level args into dense private buffers).
                cos_b = cos_base._strided_view(
                    jt.NanoVector((1, 16, 1, 128)),
                    jt.NanoVector((128, 0, 128, 1)),
                    0,
                )
                out = try_dispatch("nn.neox_rope.inference", x, cos_b, sin_base)
                assert out is not None
                return out

            replay = jt.graph_replay(fn)
            for step in range(6):
                x = jt.array(rng.standard_normal((1, 16, 1, 128)).astype(np.float32)).cast("bfloat16")
                c0 = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
                s0 = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
                jt.sync([x, c0, s0], True)
                out = replay(x, c0, s0)
                ref = _neox_rope_ref_np(
                    x.float32().numpy(), c0.float32().numpy(), s0.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(
                    out.float32().numpy(), ref,
                    err_msg=f"graph_replay mismatch at step {step}",
                )
            refused = getattr(replay, "_graph_refused", None)
            self.assertGreater(
                replay.stats["graph"], 0,
                f"Expected CUDA graph replay hits, refused={refused}",
            )

    def test_pending_broadcast_to_unwrap_paired_with_contiguous_sin(self):
        """Pending broadcast_to cos paired with contiguous sin unwraps cleanly without fallback."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        rng = np.random.default_rng(777)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x = jt.array(rng.standard_normal((1, 16, 1, 128)).astype(np.float32)).cast("bfloat16")
            c0 = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
            s0 = jt.array(rng.standard_normal((1, 1, 1, 128)).astype(np.float32)).cast("bfloat16")
            jt.sync([x, c0, s0], True)
            c_pending = jt.core.ops.binary(c0, c0, "add")
            cb_pending = c_pending.broadcast((1, 16, 1, 128))
            self.assertFalse(cb_pending.is_finished)
            self.assertEqual(cb_pending._producer_name(), "broadcast_to")
            self.assertFalse(cb_pending._storage_is_contiguous())
            self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x, cb_pending, s0))
            out = try_dispatch("nn.neox_rope.inference", x, cb_pending, s0)
            self.assertIsNotNone(out)
            jt.sync([out, c_pending], True)
            ref = _neox_rope_ref_np(
                x.float32().numpy(), c_pending.float32().numpy(), s0.float32().numpy(), "bfloat16"
            )
            np.testing.assert_array_equal(out.float32().numpy(), ref)

    def test_supports_skips_dense_view_walk_when_idle_and_preserves_rmsnorm_fusion(self):
        """When _RMS_NORM_SRC and PackedLinears are idle, supports never calls _resolve_dense_view_layout."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            jt.gc()
            jt.sync_all(True)
            x = jt.randn((1, 16, 1, 128), dtype="float32").cast("bfloat16")
            c0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            s0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            cb = _make_finished_bcast_view(c0, (1, 16, 1, 128))
            jt.sync([x, s0], True)

            with mock.patch.object(
                rnc, "_resolve_dense_view_layout",
                side_effect=AssertionError("_resolve_dense_view_layout must not run when PackedLinears is idle"),
            ):
                # Contiguous factors: supports declines in O(1) without walking views
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x, c0, s0))
                # Broadcast-expanded cos: supports accepts in O(1) without walking x views
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x, cb, s0))
                out = try_dispatch("nn.neox_rope.inference", x, cb, s0)
                self.assertIsNotNone(out)
                jt.sync([out], True)

            # RMSNorm + NeoX RoPE fusion still works for contiguous cos/sin,
            # and for finished zero-stride cos.
            x_in = jt.randn((1, 1, 16, 128), dtype="float32").cast("bfloat16")
            gamma = jt.randn((128,), dtype="float32").cast("bfloat16")
            jt.sync([x_in, gamma], True)
            # An immediately executed RMSNorm has no pending producer to fuse.
            finished = rnc._rms_norm_cuda(x_in, gamma, 1e-6)
            self.assertTrue(finished.is_finished)
            self.assertIsNone(rnc._lookup_rms_norm_src(finished))
            self.assertIsNone(rnc._try_rms_norm_neox_rope_cuda(finished, c0, s0))
            with jt.flag_scope(keep_graph=1):
                normed = rnc._rms_norm_cuda(x_in, gamma, 1e-6)
            self.assertIsNotNone(normed)
            normed_t = normed.transpose(0, 2, 1, 3)  # (1, 16, 1, 128)
            self.assertIsNotNone(rnc._lookup_rms_norm_src(normed_t))
            fused_contig = try_dispatch("nn.neox_rope.inference", normed_t, c0, s0)
            self.assertIsNotNone(fused_contig)
            fused_bcast = try_dispatch("nn.neox_rope.inference", normed_t, cb, s0)
            self.assertIsNotNone(fused_bcast)
            jt.sync([fused_contig, fused_bcast, normed_t], True)
            ref = _neox_rope_ref_np(
                normed_t.float32().numpy(), c0.float32().numpy(), s0.float32().numpy(), "bfloat16"
            )
            np.testing.assert_array_equal(fused_contig.float32().numpy(), ref)
            np.testing.assert_array_equal(fused_bcast.float32().numpy(), ref)

    def test_declines_broadcast_expanding_incompatible_and_5d_factors(self):
        """Original cos/sin logical shapes must match x before collapsing."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            c0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            s0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            x_expand = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            x_incompat = jt.randn((1, 8, 1, 128), dtype="float32").cast("bfloat16")
            x_4d = jt.randn((1, 16, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([c0, s0, x_expand, x_incompat, x_4d], True)

            # Finished zero-stride views
            cos_fin_16 = c0._strided_view(jt.NanoVector((1, 16, 1, 128)), jt.NanoVector((128, 0, 128, 1)), 0)
            cos_fin_5d = c0._strided_view(jt.NanoVector((2, 1, 16, 1, 128)), jt.NanoVector((0, 128, 0, 128, 1)), 0)
            cos_fin_5d_u = c0._strided_view(jt.NanoVector((1, 1, 16, 1, 128)), jt.NanoVector((0, 128, 0, 128, 1)), 0)
            jt.sync([cos_fin_16, cos_fin_5d, cos_fin_5d_u], True)

            # Pending broadcast_to views
            c_pend = jt.core.ops.binary(c0, c0, "add")
            cos_pend_16 = c_pend.broadcast((1, 16, 1, 128))
            cos_pend_5d = c_pend.broadcast((2, 1, 16, 1, 128))
            cos_pend_5d_u = c_pend.broadcast((1, 1, 16, 1, 128))

            # Positive control: matching 4D broadcast factor IS accepted
            self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x_4d, cos_fin_16, s0))
            self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x_4d, cos_pend_16, s0))

            # 1) Broadcast-expanding cos (x=(1,1,1,128), cos=(1,16,1,128)): BOTH finished & pending must decline unconditionally
            for cos_bad in (cos_fin_16, cos_pend_16):
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_expand, cos_bad, s0))
                self.assertIsNone(rnc._plan_neox_broadcast_pair(x_expand, cos_bad, s0))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_expand, cos_bad, s0))
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_expand, s0, cos_bad))
                self.assertIsNone(rnc._plan_neox_broadcast_pair(x_expand, s0, cos_bad))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_expand, s0, cos_bad))

            # 2) Incompatible broadcast shape (x=(1,8,1,128), cos=(1,16,1,128)): BOTH finished & pending must decline unconditionally
            for cos_bad in (cos_fin_16, cos_pend_16):
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_incompat, cos_bad, s0))
                self.assertIsNone(rnc._plan_neox_broadcast_pair(x_incompat, cos_bad, s0))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_incompat, cos_bad, s0))
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_incompat, s0, cos_bad))
                self.assertIsNone(rnc._plan_neox_broadcast_pair(x_incompat, s0, cos_bad))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_incompat, s0, cos_bad))

            # 3) 5D broadcast factor (both leading dim 2 and 1, finished and pending): must decline unconditionally
            for cos_bad in (cos_fin_5d, cos_fin_5d_u, cos_pend_5d, cos_pend_5d_u):
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_4d, cos_bad, s0))
                self.assertIsNone(rnc._plan_neox_broadcast_pair(x_4d, cos_bad, s0))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_4d, cos_bad, s0))

            # 3b) RMSNorm-tagged input with invalid/expanding/5D pending broadcast must also decline in _resolve_neox_freq_layout & dispatch
            gamma = jt.randn((128,), dtype="float32").cast("bfloat16")
            jt.sync([gamma], True)
            with jt.flag_scope(keep_graph=1):
                norm_incompat = rnc._rms_norm_cuda(x_incompat, gamma, 1e-6)
                norm_4d = rnc._rms_norm_cuda(x_4d, gamma, 1e-6)
            try:
                self.assertIsNone(rnc._resolve_neox_freq_layout(cos_pend_16, (1, 8, 1, 128)))
                self.assertIsNone(rnc._resolve_neox_freq_layout(cos_pend_5d, (1, 16, 1, 128)))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", norm_incompat, cos_pend_16, s0))
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", norm_4d, cos_pend_5d, s0))
            finally:
                jt.sync([norm_incompat, norm_4d], True)

            # 4) Also verify BF16 hidden=64 (where supports() accepts for tagging) still declines in dispatch
            c64 = jt.randn((1, 1, 1, 64), dtype="float32").cast("bfloat16")
            s64 = jt.randn((1, 1, 1, 64), dtype="float32").cast("bfloat16")
            x64_incompat = jt.randn((1, 8, 1, 64), dtype="float32").cast("bfloat16")
            jt.sync([c64, s64, x64_incompat], True)
            c64_b = c64._strided_view(jt.NanoVector((1, 16, 1, 64)), jt.NanoVector((64, 0, 64, 1)), 0)
            jt.sync([c64_b], True)
            self.assertIsNone(rnc._plan_neox_broadcast_pair(x64_incompat, c64_b, s64))
            self.assertIsNone(try_dispatch("nn.neox_rope.inference", x64_incompat, c64_b, s64))

    def test_pending_broadcast_unresolved_parent_strides_no_index_error(self):
        """Unresolved/short parent strides in broadcast_to unwrap must not raise IndexError."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            c0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([c0], True)
            c_pend = jt.core.ops.binary(c0, c0, "add")
            cb = c_pend.broadcast((1, 16, 1, 128))

            class _ShortStridesParent:
                ndim = 4
                shape = (1, 1, 1, 128)
                def _storage_strides(self):
                    return ()

            with mock.patch.object(rnc.jt, "Var", (jt.Var, _ShortStridesParent)), \
                 mock.patch.object(rnc, "_first_input_if_pending", return_value=_ShortStridesParent()):
                plan = rnc._plan_neox_broadcast_factor(cb)
                self.assertTrue(plan is None or isinstance(plan, tuple))

    def test_mixed_explicit_cpu_cuda_supports_returns_false_and_honors_dispatch_override(self):
        """Mixed explicit CPU+CUDA returns False (no RuntimeError), and dispatch_context override is honored."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x_cu = jt.randn((1, 16, 1, 128), dtype="float32").cast("bfloat16").to("cuda:0")
            c_cu = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16").to("cuda:0")
            s_cu = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16").to("cuda:0")
            jt.sync([x_cu, c_cu, s_cu], True)
            cb_cu = c_cu._strided_view(jt.NanoVector((1, 16, 1, 128)), jt.NanoVector((128, 0, 128, 1)), 0)
            jt.sync([cb_cu], True)
            self.assertGreaterEqual(x_cu.placement_backend, 0)
            self.assertGreaterEqual(x_cu.device_id, 0)
            # Positive control + warm _CUDA_EXPLICIT_PB cache
            self.assertTrue(rnc._is_cuda_triplet_fast(x_cu, cb_cu, s_cu))
            self.assertTrue(rnc._neox_rope_rms_or_tag_supports(x_cu, cb_cu, s_cu))

            c_cpu = jt.array(np.ones((1, 1, 1, 128), dtype=np.float32)).cast("bfloat16").to("cpu")
            s_cpu = jt.array(np.ones((1, 1, 1, 128), dtype=np.float32)).cast("bfloat16").to("cpu")
            jt.sync([c_cpu, s_cpu], True)
            cb_cpu = c_cpu._strided_view(jt.NanoVector((1, 16, 1, 128)), jt.NanoVector((128, 0, 128, 1)), 0)
            jt.sync([cb_cpu], True)
            self.assertGreaterEqual(c_cpu.placement_backend, 0)
            self.assertNotEqual(c_cpu.placement_backend, x_cu.placement_backend)

            # Must cleanly return False without raising JittorError/RuntimeError
            self.assertFalse(rnc._is_cuda_triplet_fast(x_cu, cb_cpu, s_cu))
            self.assertFalse(rnc._is_cuda_triplet_fast(x_cu, cb_cu, s_cpu))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_cu, cb_cpu, s_cu))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_cu, cb_cu, s_cpu))

            # Monkeypatching BOTH module-local and live jittor._runtime.dispatch.dispatch_context
            # must be honored even after _CUDA_EXPLICIT_PB is cached.
            from jittor._runtime import dispatch as dispatch_mod
            class _FakeCtx:
                backend = "cpu"
            with mock.patch.object(rnc, "dispatch_context", return_value=_FakeCtx()):
                self.assertFalse(rnc._is_cuda_triplet_fast(x_cu, cb_cu, s_cu))
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_cu, cb_cu, s_cu))
            with mock.patch.object(dispatch_mod, "dispatch_context", return_value=_FakeCtx()):
                self.assertFalse(rnc._is_cuda_triplet_fast(x_cu, cb_cu, s_cu))
                self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_cu, cb_cu, s_cu))

    def test_rms_norm_transpose_still_fuses_after_tag_dict_eviction_and_finalizer_cleans_up(self):
        """evicted _RMS_NORM_SRC still fuses normed.transpose(...) and finalizer restores _RMS_NORM_LIVE_TAGS."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        gc.collect()
        baseline_tags = rnc._RMS_NORM_LIVE_TAGS
        baseline_ptrs = set(rnc._RMS_NORM_LIVE_BY_PTR)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x_in = jt.randn((1, 1, 16, 128), dtype="float32").cast("bfloat16")
            gamma = jt.randn((128,), dtype="float32").cast("bfloat16")
            c0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            s0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([x_in, gamma, c0, s0], True)
            with jt.flag_scope(keep_graph=1):
                normed = rnc._rms_norm_cuda(x_in, gamma, 1e-6)
            normed_t = normed.transpose(0, 2, 1, 3)
            try:
                self.assertIsNotNone(normed)
                rnc._RMS_NORM_SRC.pop(int(normed.var_ptr))
                self.assertGreater(rnc._RMS_NORM_LIVE_TAGS, baseline_tags)
                self.assertIn(int(normed.var_ptr), rnc._RMS_NORM_LIVE_BY_PTR)
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(normed_t, c0, s0))
                fused = rnc._try_rms_norm_neox_rope_cuda(normed_t, c0, s0)
                self.assertIsNotNone(fused)
                jt.sync([fused, normed_t], True)
                ref = _neox_rope_ref_np(
                    normed_t.float32().numpy(), c0.float32().numpy(), s0.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(fused.float32().numpy(), ref)
            finally:
                if normed is not None and not normed.is_finished:
                    jt.sync([normed], True)
            del fused, normed_t, normed
        gc.collect()
        self.assertEqual(rnc._RMS_NORM_LIVE_TAGS, baseline_tags)
        self.assertEqual(set(rnc._RMS_NORM_LIVE_BY_PTR), baseline_ptrs)

    def test_collapsed_bf16_d64_does_not_tag_for_fa2_peeling(self):
        """collapsed finished broadcast BF16 D=64 must not be tagged for FA2 FP32-FMA peeling."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # Products chosen to distinguish separate BF16 rounding from FP32 FMA
            x_np = np.zeros((1, 4, 128, 64), dtype=np.float32)
            x_np[:, :, :, :32] = 2.09375
            x_np[:, :, :, 32:] = 1.3359375
            c_np = np.full((1, 1, 128, 64), 0.5390625, dtype=np.float32)
            s_np = np.full((1, 1, 128, 64), 0.83984375, dtype=np.float32)
            x = jt.array(x_np, dtype="float32").cast("bfloat16")
            c0 = jt.array(c_np, dtype="float32").cast("bfloat16")
            s0 = jt.array(s_np, dtype="float32").cast("bfloat16")
            cb = _make_finished_bcast_view(c0, (1, 4, 128, 64))
            sb = _make_finished_bcast_view(s0, (1, 4, 128, 64))
            jt.sync([x, c0, s0], True)

            # Contiguous D=64 BF16 still gets tagged as before
            out_contig = try_dispatch("nn.neox_rope.inference", x, c0, s0)
            self.assertIsNotNone(out_contig)
            self.assertIsNotNone(rnc._lookup_neox_rope_bf16_src(out_contig))

            # Collapsed broadcast D=64 BF16 is NOT tagged for FA2 FP32-FMA peeling, and matches exact BF16 ref
            out_bcast = try_dispatch("nn.neox_rope.inference", x, cb, sb)
            self.assertIsNotNone(out_bcast)
            self.assertIsNone(rnc._lookup_neox_rope_bf16_src(out_bcast))
            jt.sync([out_contig, out_bcast], True)
            np.testing.assert_array_equal(out_bcast.float32().numpy(), out_contig.float32().numpy())

    def test_packed_linears_fp32_keep_graph_concat_and_grad_bearing_factors(self):
        """positive paths for PackedLinears & FP32 keep_graph==2 concat, plus grad-bearing cos/sin decline."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        from jittor.nn.functional._parallel_linear import PackedLinears, parallel_linear_scope

        # 1) Active PackedLinears positive path (D=128, independent of BF16 D=64 tagging) +
        #    direct packed-root consumption + invalid pending broadcast & unaligned cosine
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            B, S, H, D = 1, 16, 4, 128
            packed = jt.randn((B, S, 2 * H * D), dtype="float32").cast("bfloat16")
            c0 = jt.randn((1, 1, S, D), dtype="float32").cast("bfloat16")
            s0 = jt.randn((1, 1, S, D), dtype="float32").cast("bfloat16")
            big_c = jt.randn((S * D + 3,), dtype="float32").cast("bfloat16")
            jt.sync([packed, c0, s0, big_c], True)
            c_unaligned = big_c[3:].reshape(1, 1, S, D)
            jt.sync([c_unaligned], True)
            self.assertEqual(int(c_unaligned._storage_offset()), 3)
            c_pend_bad = jt.core.ops.binary(c0, c0, "add").broadcast((1, H + 4, S, D))

            planner = PackedLinears.__new__(PackedLinears)
            planner.slices = {}
            with parallel_linear_scope(planner):
                q_sl = packed[:, :, :H * D].contiguous()
                planner.slices[q_sl.id] = (packed, 0, H * D)
                q4 = q_sl.reshape(B, S, H, D).transpose(0, 2, 1, 3)
                self.assertTrue(rnc._neox_rope_rms_or_tag_supports(q4, c0, s0))
                direct_packed = rnc._try_packed_neox_rope_cuda(q4, c0, s0)
                self.assertIsNotNone(direct_packed)
                self.assertEqual(int(direct_packed._inputs()[0].var_ptr), int(packed.var_ptr))
                out_packed = try_dispatch("nn.neox_rope.inference", q4, c0, s0)
                self.assertIsNotNone(out_packed)
                self.assertEqual(int(out_packed._inputs()[0].var_ptr), int(packed.var_ptr))
                unaligned = rnc._try_packed_neox_rope_cuda(q4, c_unaligned, s0)
                self.assertIsNotNone(unaligned)
                # Invalid pending broadcast on PackedLinears input must still decline cleanly
                self.assertIsNone(try_dispatch("nn.neox_rope.inference", q4, c_pend_bad, s0))
                jt.sync([direct_packed, out_packed, unaligned, q4], True)
                ref = _neox_rope_ref_np(
                    q4.float32().numpy(), c0.float32().numpy(), s0.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(direct_packed.float32().numpy(), ref)
                np.testing.assert_array_equal(out_packed.float32().numpy(), ref)
                ref_unaligned = _neox_rope_ref_np(
                    q4.float32().numpy(), c_unaligned.float32().numpy(), s0.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(unaligned.float32().numpy(), ref_unaligned)

        # 2) FP32 keep_graph == 2 _neox_rope_concat positive path with collapsed broadcast cos/sin
        rng = np.random.default_rng(20261227)
        prefix_np = rng.standard_normal((1, 4, 3, 64)).astype(np.float32)
        x_f32_np = rng.standard_normal((1, 4, 2, 64)).astype(np.float32)
        c_f32_np = rng.standard_normal((1, 1, 2, 64)).astype(np.float32)
        s_f32_np = rng.standard_normal((1, 1, 2, 64)).astype(np.float32)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            prefix = jt.array(prefix_np)
            x_f32 = jt.array(x_f32_np)
            c_f32 = jt.array(c_f32_np)
            s_f32 = jt.array(s_f32_np)
            cb_f32 = _make_finished_bcast_view(c_f32, (1, 4, 2, 64))
            sb_f32 = _make_finished_bcast_view(s_f32, (1, 4, 2, 64))
            jt.sync([prefix, x_f32, c_f32, s_f32], True)
        with jt.flag_scope(use_cuda=1, keep_graph=2), jt.no_grad():
            rot = try_dispatch("nn.neox_rope.inference", x_f32, cb_f32, sb_f32)
            self.assertIsNotNone(rot)
            cat = try_dispatch("nn.neox_rope_concat.inference", prefix, rot)
            self.assertIsNotNone(cat)
            jt.sync([cat], True)
            rot_ref = _neox_rope_ref_np(
                x_f32_np, np.broadcast_to(c_f32_np, (1, 4, 2, 64)),
                np.broadcast_to(s_f32_np, (1, 4, 2, 64)), "float32"
            )
            cat_ref = np.concatenate([prefix_np, rot_ref], axis=2)
            np.testing.assert_allclose(cat.numpy(), cat_ref, atol=1e-5, rtol=1e-5)

        # 3) Grad-bearing cos or sin (without jt.no_grad()) must decline cleanly
        with jt.flag_scope(use_cuda=1):
            x_ng = jt.randn((1, 8, 1, 128), dtype="float32").stop_grad()
            c_g = jt.randn((1, 1, 1, 128), dtype="float32").start_grad()
            s_ng = jt.randn((1, 1, 1, 128), dtype="float32").stop_grad()
            jt.sync([x_ng, c_g, s_ng], True)
            cb_g = c_g.broadcast((1, 8, 1, 128))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_ng, cb_g, s_ng))
            self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_ng, cb_g, s_ng))
            self.assertFalse(rnc._neox_rope_rms_or_tag_supports(x_ng, s_ng, cb_g))
            self.assertIsNone(try_dispatch("nn.neox_rope.inference", x_ng, s_ng, cb_g))

    def test_rms_norm_transpose_after_eviction_handles_unaligned_cos_sin_and_matches_ref(self):
        """unaligned BF16 cos/sin (storage_offset=3) must use scalar loads and match standalone RoPE."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x_in = jt.randn((1, 1, 16, 128), dtype="float32").cast("bfloat16")
            gamma = jt.randn((128,), dtype="float32").cast("bfloat16")
            big_c = jt.randn((128 + 3,), dtype="float32").cast("bfloat16")
            big_s = jt.randn((128 + 3,), dtype="float32").cast("bfloat16")
            c_ok = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            s_ok = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([x_in, gamma, big_c, big_s, c_ok, s_ok], True)
            c_unaligned = big_c[3:].reshape(1, 1, 1, 128)
            s_unaligned = big_s[3:].reshape(1, 1, 1, 128)
            jt.sync([c_unaligned, s_unaligned], True)
            self.assertTrue(bool(c_unaligned._storage_is_contiguous()))
            self.assertEqual(int(c_unaligned._storage_offset()), 3)
            self.assertEqual(int(s_unaligned._storage_offset()), 3)

            with jt.flag_scope(keep_graph=1):
                normed = rnc._rms_norm_cuda(x_in, gamma, 1e-6)
            normed_t = normed.transpose(0, 2, 1, 3)  # (1, 16, 1, 128)
            try:
                rnc._RMS_NORM_SRC.pop(int(normed.var_ptr))
                out_c = rnc._try_rms_norm_neox_rope_cuda(normed_t, c_unaligned, s_ok)
                out_s = rnc._try_rms_norm_neox_rope_cuda(normed_t, c_ok, s_unaligned)
                self.assertIsNotNone(out_c)
                self.assertIsNotNone(out_s)
                jt.sync([out_c, out_s, normed_t], True)
                ref_c = _neox_rope_ref_np(
                    normed_t.float32().numpy(), c_unaligned.float32().numpy(), s_ok.float32().numpy(), "bfloat16"
                )
                ref_s = _neox_rope_ref_np(
                    normed_t.float32().numpy(), c_ok.float32().numpy(), s_unaligned.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(out_c.float32().numpy(), ref_c)
                np.testing.assert_array_equal(out_s.float32().numpy(), ref_s)
            finally:
                if normed is not None and not normed.is_finished:
                    jt.sync([normed], True)

    def test_rms_norm_transpose_after_eviction_handles_unaligned_x_and_gamma_offset3(self):
        """physical root offset (storage_offset=3 -> 6B) on x_in & gamma must not issue unchecked uint4 loads."""
        from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rnc
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            big_x = jt.randn((16 * 128 + 3,), dtype="float32").cast("bfloat16")
            big_g = jt.randn((128 + 3,), dtype="float32").cast("bfloat16")
            c0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            s0 = jt.randn((1, 1, 1, 128), dtype="float32").cast("bfloat16")
            jt.sync([big_x, big_g, c0, s0], True)
            x_unaligned = big_x[3:].reshape(1, 1, 16, 128)
            g_unaligned = big_g[3:].reshape(128)
            jt.sync([x_unaligned, g_unaligned], True)
            self.assertTrue(bool(x_unaligned._storage_is_contiguous()))
            self.assertEqual(int(x_unaligned._storage_offset()), 3)
            self.assertEqual(int(g_unaligned._storage_offset()), 3)

            with jt.flag_scope(keep_graph=1):
                normed = rnc._rms_norm_cuda(x_unaligned, g_unaligned, 1e-6)
            normed_t = normed.transpose(0, 2, 1, 3)  # (1, 16, 1, 128)
            try:
                self.assertIsNotNone(normed)
                rnc._RMS_NORM_SRC.pop(int(normed.var_ptr))
                fused = rnc._try_rms_norm_neox_rope_cuda(normed_t, c0, s0)
                self.assertIsNotNone(fused)
                jt.sync([fused, normed_t], True)
                ref = _neox_rope_ref_np(
                    normed_t.float32().numpy(), c0.float32().numpy(), s0.float32().numpy(), "bfloat16"
                )
                np.testing.assert_array_equal(fused.float32().numpy(), ref)
            finally:
                if normed is not None and not normed.is_finished:
                    jt.sync([normed], True)


if __name__ == "__main__":
    unittest.main()
