# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file LICENSE.txt, which is part of this source code package.
# ***************************************************************
"""Regression tests for auto-flush TOCTOU safety in ``rms_norm_cuda`` graph probes."""

import gc
import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability
from jittor.backends.cuda.kernels.nn import rms_norm_cuda


class _WeakVar(jt.Var):
    """Weakref-capable ``jt.Var`` subtype matching Torch frontend tensors."""

    _frontend_result_type = jt.Var


def _make_flushing_var(builder, trigger_method, hook_log):
    """Build a real unexecuted ``jt.Var`` subclass that flushes when probed."""

    class _FlushingVar(jt.Var):
        __slots__ = ()
        _frontend_result_type = jt.Var

    def _probe(self, *args, **kwargs):
        res = getattr(jt.Var, trigger_method)(self, *args, **kwargs)
        hook_log["called"] = True
        hook_log["result"] = res
        # Simulate C++ auto_flush firing on exit from the @pyjt graph entry.
        self.sync()
        return res

    setattr(_FlushingVar, trigger_method, _probe)

    token = jt.core._set_tensor_frontend_type(_FlushingVar)
    try:
        out = builder()
    finally:
        jt.core._reset_tensor_frontend_type(token)
    assert isinstance(out, _FlushingVar)
    return out


class TestRmsNormCudaInputToctou(unittest.TestCase):
    def setUp(self):
        if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
            self.skipTest("CUDA runtime required")
        self._flag_ctx = jt.flag_scope(
            use_cuda=1,
            amp_reg=0,
            auto_convert_64_to_32=0,
            auto_graph_replay=0,
            auto_flush_ops=0,
        )
        self._flag_ctx.__enter__()

    def tearDown(self):
        if hasattr(self, "_flag_ctx"):
            self._flag_ctx.__exit__(None, None, None)
        jt.sync_all(True)
        gc.collect()
        jt.gc()

    def test_lookup_clone_unwrap_flushed_after_producer_name(self):
        with jt.no_grad():
            x = jt.randn((2, 4, 8, 64), dtype="bfloat16").sync()
            pending = jt.core.ops.binary(x, x, "add")
            self.assertFalse(pending.is_finished)
            hook = {}
            y = _make_flushing_var(
                lambda: jt.core.ops.clone(pending),
                "_producer_name",
                hook,
            )
            self.assertFalse(y.is_finished)
            res = rms_norm_cuda._lookup_rms_norm_src(y)
            self.assertTrue(hook.get("called"))
            self.assertIn(hook.get("result"), ("contiguous", "clone"))
            self.assertIsNone(res)
            self.assertTrue(y.is_finished)

    def test_lookup_transpose_unwrap_flushed_after_producer_transpose_axes(self):
        with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
            x = jt.randn((2, 4, 8, 64), dtype="bfloat16").sync()
            pending = jt.core.ops.binary(x, x, "add")
            self.assertFalse(pending.is_finished)
            hook = {}
            y = _make_flushing_var(
                lambda: pending.transpose(1, 2),
                "_producer_transpose_axes",
                hook,
            )
            self.assertFalse(y.is_finished)
            res = rms_norm_cuda._lookup_rms_norm_src(y)
            self.assertTrue(hook.get("called"))
            self.assertEqual(tuple(int(a) for a in hook["result"]), (0, 2, 1, 3))
            self.assertIsNone(res)
            self.assertTrue(y.is_finished)

    def test_lookup_view_unwrap_flushed_after_producer_is_view(self):
        with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
            x = jt.randn((2, 4, 8, 64), dtype="bfloat16").sync()
            pending = jt.core.ops.binary(x, x, "add")
            self.assertFalse(pending.is_finished)
            hook = {}

            class _DetachedViewVar(jt.Var):
                __slots__ = ()
                _frontend_result_type = jt.Var

                def _producer_transpose_axes(self):
                    return ()

                def _view_base_object(self):
                    return None

                def _producer_is_view(self):
                    res = jt.Var._producer_is_view(self)
                    hook["called"] = True
                    hook["result"] = bool(res)
                    self.sync()
                    return res

            token = jt.core._set_tensor_frontend_type(_DetachedViewVar)
            try:
                y = pending.transpose(1, 2)
            finally:
                jt.core._reset_tensor_frontend_type(token)
            self.assertFalse(y.is_finished)
            res = rms_norm_cuda._lookup_rms_norm_src(y)
            self.assertTrue(hook.get("called"))
            self.assertTrue(hook.get("result"))
            self.assertIsNone(res)
            self.assertTrue(y.is_finished)

    def test_resolve_neox_freq_layout_flushed_after_producer_name(self):
        with jt.no_grad():
            cos = jt.ones((1, 1, 4, 64), dtype="bfloat16").sync()
            pending_cos = jt.core.ops.binary(cos, cos, "add")
            self.assertFalse(pending_cos.is_finished)
            hook = {}
            bcast = _make_flushing_var(
                lambda: pending_cos.broadcast((1, 8, 4, 64)),
                "_producer_name",
                hook,
            )
            self.assertFalse(bcast.is_finished)
            resolved = rms_norm_cuda._resolve_neox_freq_layout(bcast, (1, 8, 4, 64))
            self.assertTrue(hook.get("called"))
            self.assertEqual(hook.get("result"), "broadcast_to")
            self.assertTrue(bcast.is_finished)
            # Flushed zero-stride broadcast view is noncontiguous and must be rejected.
            self.assertIsNone(resolved)

    def test_resolve_neox_freq_layout_pending_broadcast_recovers_base(self):
        with jt.no_grad():
            cos = jt.ones((1, 1, 4, 64), dtype="bfloat16").sync()
            pending_base = jt.core.ops.binary(cos, cos, "add")
            bcast = pending_base.broadcast((1, 8, 4, 64))
            self.assertFalse(bcast.is_finished)
            self.assertEqual(bcast._producer_name(), "broadcast_to")
            resolved = rms_norm_cuda._resolve_neox_freq_layout(bcast, (1, 8, 4, 64))
            self.assertIsNotNone(resolved)
            base, strides = resolved
            self.assertEqual(tuple(int(d) for d in base.shape), (1, 1, 4, 64))
            self.assertEqual(strides, (0, 0, 64, 1))

    def test_rms_norm_neox_rope_fusion_preserved_and_matches_reference(self):
        with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
            jt.set_global_seed(7)
            token = jt.core._set_tensor_frontend_type(_WeakVar)
            try:
                x = jt.randn((2, 4, 8, 64), dtype="bfloat16").stop_grad().sync()
                w = jt.ones((64,), dtype="bfloat16").stop_grad().sync()
                cos = jt.randn((1, 1, 4, 64), dtype="bfloat16").stop_grad().sync()
                sin = jt.randn((1, 1, 4, 64), dtype="bfloat16").stop_grad().sync()

                # Reference without fusion (materialized rms_norm output)
                q_ref = jt.nn.rms_norm(x, w, 1e-6).transpose(1, 2).sync()
                half = 32
                rot_ref = jt.concat([-q_ref[..., half:], q_ref[..., :half]], dim=-1)
                expected = (q_ref * cos + rot_ref * sin).float32().numpy()

                # Produce pending weakref-able rms_norm output (matching Torch frontend)
                zx = jt.zeros_like(x).stop_grad().sync()
                zc = jt.zeros_like(cos).stop_grad().sync()
                pending_x = jt.core.ops.binary(x, zx, "add").stop_grad()
                rms_out = jt.nn.rms_norm(pending_x, w, 1e-6)
                self.assertFalse(rms_out.is_finished)
                q_trans = rms_out.transpose(1, 2)
                q_clone = jt.core.ops.clone(q_trans)
                self.assertIsNotNone(rms_norm_cuda._lookup_rms_norm_src(q_trans))
                self.assertIsNotNone(rms_norm_cuda._lookup_rms_norm_src(q_clone))

                cos_b = jt.core.ops.binary(cos, zc, "add").stop_grad().broadcast(
                    (2, 8, 4, 64)
                )
                sin_b = jt.core.ops.binary(sin, zc, "add").stop_grad().broadcast(
                    (2, 8, 4, 64)
                )
                out_fused = rms_norm_cuda._try_rms_norm_neox_rope_cuda(
                    q_clone, cos_b, sin_b
                )
                self.assertIsNotNone(out_fused)
                np.testing.assert_allclose(
                    out_fused.float32().numpy(), expected, rtol=2e-2, atol=2e-2
                )
            finally:
                jt.core._reset_tensor_frontend_type(token)

    def test_real_auto_flush_during_graph_probes(self):
        with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
            x = jt.randn((8, 512), dtype="bfloat16").stop_grad().sync()
            w = jt.randn((512, 512), dtype="bfloat16").stop_grad().sync()
            cos = jt.ones((1, 1, 4, 64), dtype="bfloat16").stop_grad().sync()
            # Build pending matmul -> reshape -> transpose -> clone graph while
            # auto_flush_ops=0, then arm real C++ auto_flush_ops=1 right before
            # probing so Executor::auto_flush executes the pending graph mid-probe.
            proj = jt.matmul(jt.core.ops.binary(x, x, "add"), w)
            q_pending = jt.core.ops.clone(proj.reshape(2, 4, 8, 64).transpose(1, 2))
            cos_b = jt.core.ops.binary(cos, cos, "add").broadcast((2, 8, 4, 64))
            self.assertFalse(q_pending.is_finished)
            self.assertFalse(cos_b.is_finished)

            exec_before = int(jt.introspection.counters.exec_calls)
            with jt.flag_scope(
                auto_flush_ops=1,
                auto_flush_bytes=0,
                async_execution=0,
            ):
                res = rms_norm_cuda._lookup_rms_norm_src(q_pending)
                self.assertIsNone(res)
                rms_norm_cuda._resolve_neox_freq_layout(cos_b, (2, 8, 4, 64))
            exec_after = int(jt.introspection.counters.exec_calls)
            self.assertGreater(exec_after, exec_before)
            self.assertTrue(q_pending.is_finished)


if __name__ == "__main__":
    unittest.main()
