"""CUDA regression tests for Triton C FastPlan and fused Autotuner/Heuristics dispatch.

Pure native-Jittor suite (no Torch shim import at module or test scope) covering:
- C FastPlan execution for Autotuner (static tuple/list & callable grids) and
  Heuristics -> JITFunction direct launches, JSON-clean ``triton.Config.__dict__``,
  config mutation invalidation, runtime guards, ``i64``/``u64`` scalar bounds,
  ``dispatch_plans`` shrink safety, ``tp_version_tag`` invalidation, and cyclic GC.
- Callable ``grid(meta)`` exact-once invocation and runtime argument rebinding +
  revalidation (tensor, scalar, dtype/type/alignment/placement/destination swaps,
  tuple & list & numpy-int grids) on both C FastPlan and generated Python launchers.
- Signed-zero (``+0.0`` vs ``-0.0``) and IEEE FP32 overflow (``1e50`` -> ``+inf``,
  no cache poison) across direct, Autotuner, and Heuristics launchers on both C
  FastPlan and generated Python fallback.
- CP-6 active CUDA user stream handoff preservation when FastPlan is warmed.
"""
import contextlib
import gc
import importlib.util
import json
import os
import sys
import unittest
from unittest import mock
import weakref

import numpy as np
import jittor as jt

from _helpers import capability as _test_capability
from jittor._runtime.fallback import forbid_backend_fallbacks


class _VarSub(jt.Var):
    pass


def _make_cuda_var(arr):
    v = jt.array(arr)
    v.sync()
    return v


@unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
class TestTritonCFastPlanCuda(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("triton") is None:
            self.skipTest("triton is not installed")
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.scope.enter_context(mock.patch.dict(os.environ, {"JITTOR_TRITON_FAST_SYNC": "1"}))
        self.addCleanup(self.scope.close)
        import jittor.compat.triton as jt_triton
        if not jt_triton.activate_bridge():
            self.skipTest("triton bridge is unavailable")

    def test_autotuner_c_fastplan_static_and_callable_grid_and_config_guards(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64, "SCALE": 2.0}, num_warps=2, num_stages=2),
                triton.Config({"BLOCK": 128, "SCALE": 2.0}, num_warps=4, num_stages=2),
            ],
            key=["n"],
        )
        @triton.jit
        def _scale_kernel(x_ptr, y_ptr, n, bias, BLOCK: tl.constexpr, SCALE: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            val = tl.load(x_ptr + offs, mask=mask, other=0.0)
            tl.store(y_ptr + offs, val * SCALE + bias, mask=mask)

        x = _make_cuda_var(np.arange(128, dtype=np.float32))
        y = jt.empty((128,), dtype=jt.float32)

        def _grid(meta):
            return (triton.cdiv(128, meta["BLOCK"]),)

        with forbid_backend_fallbacks():
            # Warm up + populate C FastPlan (callable grid)
            for _ in range(3):
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.5)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 2.0 + 1.5)

            cplans = getattr(_scale_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY)
            self.assertIsNotNone(cplans)
            self.assertGreaterEqual(len(cplans), 1)
            self.assertEqual(type(cplans[0]).__name__, "FastPlan")

            # triton.Config.__dict__ must remain 100% JSON-serializable.
            cfg = _scale_kernel.best_config
            self.assertIsNotNone(cfg)
            self.assertIsInstance(json.dumps(cfg.__dict__), str)
            self.assertFalse(any(k.startswith("_jt") for k in cfg.__dict__))

            # Refcount stability across 500 C FastPlan invocations.
            rc_x = sys.getrefcount(x)
            rc_y = sys.getrefcount(y)
            rc_cfg = sys.getrefcount(cfg)
            for _ in range(500):
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.5)
            jt.sync_all(True)
            self.assertEqual(sys.getrefcount(x), rc_x)
            self.assertEqual(sys.getrefcount(y), rc_y)
            self.assertEqual(sys.getrefcount(cfg), rc_cfg)

            # Static tuple grid and static list grid both work cleanly.
            y.assign(jt.zeros((128,), dtype=jt.float32))
            for _ in range(3):
                _scale_kernel[(2,)](x_ptr=x, y_ptr=y, n=128, bias=-0.5)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 2.0 - 0.5)
            self.assertGreaterEqual(len(_scale_kernel._jt_fused_plans[jt_triton._C_PLANS_KEY]), 2)

            _scale_kernel[[2]](x_ptr=x, y_ptr=y, n=128, bias=0.75)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 2.0 + 0.75)

            # Zero grid (tuple & list) is a clean no-op.
            y_keep = _make_cuda_var(np.full((128,), 7.0, dtype=np.float32))
            _scale_kernel[(0,)](x_ptr=x, y_ptr=y_keep, n=128, bias=99.0)
            _scale_kernel[[0]](x_ptr=x, y_ptr=y_keep, n=128, bias=99.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y_keep.numpy(), np.full(128, 7.0, dtype=np.float32))

            # Unfinished lazy CUDA input syncs cleanly inside C FastPlan.
            x_lazy = x + 1.0
            self.assertFalse(x_lazy.is_finished)
            y_lazy = jt.empty((128,), dtype=jt.float32)
            _scale_kernel[_grid](x_ptr=x_lazy, y_ptr=y_lazy, n=128, bias=0.25)
            jt.sync_all(True)
            np.testing.assert_allclose(
                y_lazy.numpy(), (np.arange(128, dtype=np.float32) + 1.0) * 2.0 + 0.25
            )

            # warmup=True must bypass C FastPlan and NOT launch/overwrite y.
            y_warm = _make_cuda_var(np.full((128,), -9.0, dtype=np.float32))
            compiled_k = _scale_kernel.run(grid=_grid, warmup=True, x_ptr=x, y_ptr=y_warm, n=128, bias=1.5)
            jt.sync_all(True)
            self.assertIsNotNone(compiled_k)
            np.testing.assert_allclose(y_warm.numpy(), np.full(128, -9.0, dtype=np.float32))

            # Config mutation: mutating cfg.kwargs must invalidate C FastPlan immediately.
            cfg.kwargs["SCALE"] = 3.0
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 3.0 + 1.0)

            # Config mutation: num_warps change invalidates cleanly.
            cfg.num_warps = 2 if cfg.num_warps == 4 else 4
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=2.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 3.0 + 2.0)

            # Config mutation: pre_hook must run (not bypassed by C FastPlan).
            hook_calls = []
            cfg.pre_hook = lambda nargs: hook_calls.append(True)
            try:
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
                jt.sync_all(True)
                self.assertEqual(hook_calls, [True])
            finally:
                cfg.pre_hook = None

            # Config mutation: instance all_kwargs override must invalidate C FastPlan.
            ak_calls = []
            orig_bound_ak = cfg.all_kwargs

            def _inst_ak():
                ak_calls.append(True)
                out = orig_bound_ak()
                out["SCALE"] = 4.0
                return out

            cfg.all_kwargs = _inst_ak
            try:
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
                jt.sync_all(True)
                self.assertGreaterEqual(len(ak_calls), 1)
                np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 4.0)
            finally:
                del cfg.all_kwargs

            # Config mutation: ir_override attribute must invalidate C FastPlan.
            cfg.ir_override = "dummy_ir_override"
            try:
                with self.assertRaises(Exception):
                    _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
            finally:
                cfg.ir_override = None

            # Config mutation: swapping a key in cfg.kwargs (same len) invalidates C FastPlan.
            saved_scale = cfg.kwargs.pop("SCALE")
            cfg.kwargs["EXTRA_UNUSED"] = 1.0
            try:
                with self.assertRaises(Exception):
                    _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
            finally:
                cfg.kwargs.pop("EXTRA_UNUSED", None)
                cfg.kwargs["SCALE"] = saved_scale

            # JITTOR_TRITON_FASTLAUNCH=0 opt-out must bypass C FastPlan accurately.
            with mock.patch.dict(os.environ, {"JITTOR_TRITON_FASTLAUNCH": "0"}):
                y2 = jt.empty((128,), dtype=jt.float32)
                _scale_kernel[_grid](x_ptr=x, y_ptr=y2, n=128, bias=4.0)
                jt.sync_all(True)
                np.testing.assert_allclose(y2.numpy(), np.arange(128, dtype=np.float32) * 3.0 + 4.0)

            # Cache invalidation: clearing autotuner cache + swapping configs.
            for c in _scale_kernel.configs:
                c.kwargs["SCALE"] = 5.0
            _scale_kernel.cache.clear()
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=5.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(128, dtype=np.float32) * 5.0 + 5.0)

            # Var subclass must miss exact-type C FastPlan and still execute via fallback.
            xs = _VarSub(x.clone())
            xs.sync()
            ys = jt.empty((128,), dtype=jt.float32)
            _scale_kernel[_grid](x_ptr=xs, y_ptr=ys, n=128, bias=0.0)
            jt.sync_all(True)
            np.testing.assert_allclose(ys.numpy(), np.arange(128, dtype=np.float32) * 5.0)

            # CPU Var passed to warmed CUDA C FastPlan must miss cleanly and migrate via fallback.
            with jt.flag_scope(use_cuda=0):
                x_cpu = jt.array(np.arange(128, dtype=np.float32))
                y_cpu = jt.empty((128,), dtype=jt.float32)
                x_cpu.sync()
                y_cpu.sync()
            _scale_kernel[_grid](x_ptr=x_cpu, y_ptr=y_cpu, n=128, bias=0.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y_cpu.numpy(), np.arange(128, dtype=np.float32) * 5.0)

            # Signed-zero (+0.0 vs -0.0) constexpr distinction in C FastPlan.
            @triton.autotune(
                configs=[
                    triton.Config({"BLOCK": 64}, num_warps=2),
                    triton.Config({"BLOCK": 64}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _signed_zero_kernel(out_ptr, n, C: tl.constexpr, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < n
                tl.store(out_ptr + offs, tl.full([BLOCK], C, tl.float32), mask=mask)

            out_p = jt.empty((64,), dtype=jt.float32)
            out_m = jt.empty((64,), dtype=jt.float32)
            cache_before = len(tb._COMPILE_CACHE)
            for _ in range(3):
                _signed_zero_kernel[(1,)](out_ptr=out_p, n=64, C=0.0)
            cache_after_pos = len(tb._COMPILE_CACHE)
            for _ in range(3):
                _signed_zero_kernel[(1,)](out_ptr=out_m, n=64, C=-0.0)
            cache_after_neg = len(tb._COMPILE_CACHE)
            jt.sync_all(True)
            self.assertGreater(cache_after_pos, cache_before)
            self.assertGreater(cache_after_neg, cache_after_pos)
            self.assertGreaterEqual(
                len(getattr(_signed_zero_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY, [])), 2
            )
            self.assertFalse(bool(np.signbit(out_p.numpy()[0])))
            self.assertEqual(float(out_m.numpy()[0]), 0.0)

            # int vs bool vs float constexpr distinction (1 vs True vs 1.0).
            @triton.autotune(
                configs=[
                    triton.Config({"BLOCK": 64}, num_warps=2),
                    triton.Config({"BLOCK": 64}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _type_tag_kernel(out_ptr, n, FLAG: tl.constexpr, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < n
                if FLAG is True:
                    val = 10.0
                elif isinstance(FLAG, float):
                    val = 20.0
                else:
                    val = 30.0
                tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=mask)

            out_t = jt.empty((64,), dtype=jt.float32)
            for flag_v, exp_v in ((True, 10.0), (1.0, 20.0), (1, 30.0)):
                for _ in range(3):
                    _type_tag_kernel[(1,)](out_ptr=out_t, n=64, FLAG=flag_v)
                jt.sync_all(True)
                np.testing.assert_allclose(out_t.numpy(), np.full(64, exp_v, dtype=np.float32))
            self.assertGreaterEqual(
                len(getattr(_type_tag_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY, [])), 3
            )

            # Cyclic GC verification: dropping an Autotuner WITHOUT clearing _jt_fused_plans
            # must collect both Autotuner and Config.
            def _make_ephemeral():
                @triton.autotune(
                    configs=[
                        triton.Config({"BLOCK": 64}, num_warps=2),
                        triton.Config({"BLOCK": 128}, num_warps=4),
                    ],
                    key=["n"],
                )
                @triton.jit
                def _ephem_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
                    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                    m = offs < n
                    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)

                for _ in range(3):
                    _ephem_k[(2,)](x_ptr=x, y_ptr=y, n=128)
                jt.sync_all(True)
                self.assertIn(jt_triton._C_PLANS_KEY, _ephem_k._jt_fused_plans)
                return weakref.ref(_ephem_k.best_config), weakref.ref(_ephem_k)

            cfg_wr, at_wr = _make_ephemeral()
            gc.collect()
            self.assertIsNone(at_wr())
            self.assertIsNone(cfg_wr())
            self.assertIsNotNone(tb._fast_launcher())

    def test_heuristics_direct_c_fastplan_variants_alignment_and_scalar_bounds(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton

        @triton.heuristics({
            "USE_BIAS": lambda args: args["b_ptr"] is not None,
        })
        @triton.jit(do_not_specialize=["n"])
        def _heur_kernel(x_ptr, b_ptr, y_ptr, n, scale, BLOCK: tl.constexpr, USE_BIAS: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            v = tl.load(x_ptr + offs, mask=mask, other=0.0) * scale
            if USE_BIAS:
                v = v + tl.load(b_ptr + offs, mask=mask, other=0.0)
            tl.store(y_ptr + offs, v, mask=mask)

        x = _make_cuda_var(np.arange(64, dtype=np.float32))
        b = _make_cuda_var(np.full((64,), 10.0, dtype=np.float32))
        y = jt.empty((64,), dtype=jt.float32)

        with forbid_backend_fallbacks():
            for _ in range(3):
                _heur_kernel[(1,)](x_ptr=x, b_ptr=b, y_ptr=y, n=64, scale=2.0, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(64, dtype=np.float32) * 2.0 + 10.0)

            for _ in range(3):
                _heur_kernel[(1,)](x_ptr=x, b_ptr=None, y_ptr=y, n=64, scale=3.0, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(64, dtype=np.float32) * 3.0)

            cplans = getattr(_heur_kernel, "_jt_heur_fused", {}).get(jt_triton._C_PLANS_KEY)
            self.assertIsNotNone(cplans)
            self.assertEqual(len(cplans), 2)

            _heur_kernel[(1,)](x_ptr=x, b_ptr=b, y_ptr=y, n=64, scale=1.0, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(64, dtype=np.float32) + 10.0)

            x_unaligned = x[1:61]
            y_unaligned = jt.empty((60,), dtype=jt.float32)
            _heur_kernel[(1,)](x_ptr=x_unaligned, b_ptr=None, y_ptr=y_unaligned, n=60, scale=2.0, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y_unaligned.numpy(), np.arange(1, 61, dtype=np.float32) * 2.0)

            y63 = jt.empty((63,), dtype=jt.float32)
            _heur_kernel[(1,)](x_ptr=x[:63], b_ptr=None, y_ptr=y63, n=63, scale=4.0, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y63.numpy(), np.arange(63, dtype=np.float32) * 4.0)

    def test_c_fastplan_i64_and_u64_scalar_bounds_and_excl_fallback(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 32}, num_warps=2),
                triton.Config({"BLOCK": 64}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit(do_not_specialize=["val"])
        def _ann_i64_kernel(out_ptr, n, val: tl.int64, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.int64), mask=mask)

        out = jt.empty((64,), dtype=jt.int64)
        with forbid_backend_fallbacks():
            for v in ((1 << 35) + 7, -(1 << 63), (1 << 63) - 1, 0, -1234567890123):
                for _ in range(3):
                    _ann_i64_kernel[(2,)](out_ptr=out, n=64, val=v)
                jt.sync_all(True)
                np.testing.assert_array_equal(out.numpy(), np.full(64, v, dtype=np.int64))
            cplans = getattr(_ann_i64_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY)
            self.assertIsNotNone(cplans)
            self.assertGreaterEqual(len(cplans), 1)

            @triton.heuristics({"IS_BIG": lambda args: True})
            @triton.jit(do_not_specialize=["val"])
            def _unann_int_kernel(out_ptr, n, val, BLOCK: tl.constexpr, IS_BIG: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < n
                v64 = val.to(tl.int64)
                tl.store(out_ptr + offs, tl.full([BLOCK], v64, tl.int64), mask=mask)

            for v in ((1 << 35) + 7, -(1 << 63), (1 << 63) - 1):
                for _ in range(3):
                    _unann_int_kernel[(1,)](out_ptr=out, n=64, val=v, BLOCK=64)
                jt.sync_all(True)
                np.testing.assert_array_equal(out.numpy(), np.full(64, v, dtype=np.int64))

            for _ in range(3):
                _unann_int_kernel[(1,)](out_ptr=out, n=64, val=42, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_array_equal(out.numpy(), np.full(64, 42, dtype=np.int64))

            for uv in ((1 << 63) + 17, (1 << 64) - 1):
                for _ in range(3):
                    _unann_int_kernel[(1,)](out_ptr=out, n=64, val=uv, BLOCK=64)
                jt.sync_all(True)
                exp_i64 = np.int64(np.uint64(uv).view(np.int64))
                np.testing.assert_array_equal(out.numpy(), np.full(64, exp_i64, dtype=np.int64))

            hcplans = getattr(_unann_int_kernel, "_jt_heur_fused", {}).get(jt_triton._C_PLANS_KEY)
            self.assertIsNotNone(hcplans)
            self.assertGreaterEqual(len(hcplans), 3)

    def test_dispatch_plans_shrinking_cplans_in_grid_callback_and_make_plan_guards(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        @triton.heuristics({"ADD_ONE": lambda args: args["tag"] == 2})
        @triton.jit
        def _shrink_kernel(out_ptr, n, tag: tl.constexpr, BLOCK: tl.constexpr, ADD_ONE: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            val = float(tag) + (1.0 if ADD_ONE else 0.0)
            tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=mask)

        out = jt.empty((64,), dtype=jt.float32)

        def _ok_grid(meta):
            return (1,)

        with forbid_backend_fallbacks():
            for tag in (1, 2):
                for _ in range(3):
                    _shrink_kernel[_ok_grid](out_ptr=out, n=64, tag=tag, BLOCK=64)
            jt.sync_all(True)
            cplans = _shrink_kernel._jt_heur_fused[jt_triton._C_PLANS_KEY]
            self.assertEqual(len(cplans), 2)

            # 1a. Callback clears cplans AND returns [1] (list grid HIT).
            calls = [0]

            def _clearing_list_grid(meta):
                calls[0] += 1
                cplans.clear()
                return [1]

            out.assign(jt.zeros((64,), dtype=jt.float32))
            _shrink_kernel[_clearing_list_grid](out_ptr=out, n=64, tag=2, BLOCK=64)
            jt.sync_all(True)
            self.assertEqual(calls[0], 1)
            np.testing.assert_allclose(out.numpy(), np.full(64, 3.0, dtype=np.float32))

            # 1b. Re-populate, then clear cplans AND return (np.int64(1),) (post-grid fallback).
            for tag in (1, 2):
                for _ in range(3):
                    _shrink_kernel[_ok_grid](out_ptr=out, n=64, tag=tag, BLOCK=64)
            cplans = _shrink_kernel._jt_heur_fused[jt_triton._C_PLANS_KEY]
            self.assertGreaterEqual(len(cplans), 2)

            calls[0] = 0

            def _clearing_fallback_grid(meta):
                calls[0] += 1
                cplans.clear()
                return (np.int64(1),)

            out.assign(jt.zeros((64,), dtype=jt.float32))
            _shrink_kernel[_clearing_fallback_grid](out_ptr=out, n=64, tag=2, BLOCK=64)
            jt.sync_all(True)
            self.assertEqual(calls[0], 1)
            np.testing.assert_allclose(out.numpy(), np.full(64, 3.0, dtype=np.float32))

            # 1c. Re-populate, then clear cplans on tuple HIT.
            for tag in (1, 2):
                for _ in range(3):
                    _shrink_kernel[_ok_grid](out_ptr=out, n=64, tag=tag, BLOCK=64)
            cplans = _shrink_kernel._jt_heur_fused[jt_triton._C_PLANS_KEY]
            self.assertGreaterEqual(len(cplans), 2)

            calls[0] = 0

            def _clearing_hit_grid(meta):
                calls[0] += 1
                cplans.clear()
                return (1,)

            out.assign(jt.zeros((64,), dtype=jt.float32))
            _shrink_kernel[_clearing_hit_grid](out_ptr=out, n=64, tag=2, BLOCK=64)
            jt.sync_all(True)
            self.assertEqual(calls[0], 1)
            np.testing.assert_allclose(out.numpy(), np.full(64, 3.0, dtype=np.float32))

            # 2. make_plan rejects non-list/tuple AT fields cleanly.
            fm = tb._fast_launcher()
            self.assertIsNotNone(fm)
            base_spec = {
                "mode": 0,
                "n_pos": 0,
                "n_kw": 1,
                "has_warmup_kw": False,
                "is_callable_grid": False,
                "bmod_dict": {},
                "env_data": None,
                "bscope": object(),
                "cs": object(),
                "gcap": lambda: False,
                "scap": lambda: False,
                "jt_cur_dev": lambda: 0,
                "sync_fn": lambda *a: None,
                "preserve_fn": lambda *a: None,
                "jt_flags": jt.flags,
                "def_compile": None,
                "def_drv": None,
                "def_guard": None,
                "def_stats": None,
                "jitfn": _shrink_kernel.fn,
                "owner_cls": type(_shrink_kernel),
                "compile_cache": {},
                "compile_key": ("k",),
                "info": None,
                "driver_insts": {},
                "drv": None,
                "params_ref": None,
                "sig_ref": None,
                "launch_dev": 0,
                "err_cls": RuntimeError,
                "func_val": 1,
                "bx": 64,
                "shared": 0,
                "stream": 0,
                "total_slots": 0,
                "n_null_scratch": 0,
                "const_checks": [],
                "var_specs": [],
                "scalar_specs": [],
                "extra_kw_keys": [],
                "dyn_meta": [],
                "exp_cfg": triton.Config({}),
                "exp_cfg_cls": triton.Config,
                "orig_all_kw": triton.Config.all_kwargs,
                "exp_ckw": {},
                "all_kw_snap": {},
                "cfg_attrs": [],
                "cfg_kw_checks": [],
                "extra_at": [],
                "static_at_key": None,
                "at_key_elems": [],
            }
            for bad_field in ("cfg_attrs", "cfg_kw_checks", "extra_at", "at_key_elems"):
                bad = dict(base_spec)
                bad[bad_field] = 12345
                with self.assertRaises((ValueError, TypeError)):
                    fm.make_plan(bad)

            # 3. Dynamic class mutation invalidates tp_version_tag.
            class _DynCfg(triton.Config):
                pass

            @triton.autotune(
                configs=[
                    _DynCfg({"BLOCK": 64, "MUL": 2.0}, num_warps=2),
                    _DynCfg({"BLOCK": 128, "MUL": 2.0}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _dyn_cfg_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, MUL: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < n
                tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask, other=0.0) * MUL, mask=mask)

            x = _make_cuda_var(np.arange(64, dtype=np.float32))
            y = jt.empty((64,), dtype=jt.float32)
            for _ in range(3):
                _dyn_cfg_kernel[(1,)](x_ptr=x, y_ptr=y, n=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(64, dtype=np.float32) * 2.0)
            self.assertGreaterEqual(len(_dyn_cfg_kernel._jt_fused_plans[jt_triton._C_PLANS_KEY]), 1)

            _DynCfg.kwargs = property(lambda self: {"BLOCK": 64, "MUL": 7.0})
            _dyn_cfg_kernel[(1,)](x_ptr=x, y_ptr=y, n=64)
            jt.sync_all(True)
            np.testing.assert_allclose(y.numpy(), np.arange(64, dtype=np.float32) * 7.0)

    def test_callable_grid_runtime_arg_mutations_and_single_call_fastplan_and_python_fallback(self):
        """P0#3 / Astra P0-1: callable grid(meta) runs once and rebinds/revalidates runtime args."""
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        def _make_kernels():
            @triton.jit
            def _direct_k(x, y, n, bias, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + bias, mask=m)

            @triton.autotune(
                configs=[
                    triton.Config({"BLOCK": 128}, num_warps=2),
                    triton.Config({"BLOCK": 256}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _at_k(x, y, n, bias, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + bias, mask=m)

            @triton.heuristics({"BLOCK": lambda args: 128})
            @triton.jit
            def _heur_k(x, y, n, bias, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + bias, mask=m)

            return _direct_k, _at_k, _heur_k

        n = 1024
        x = _make_cuda_var(np.ones((n,), dtype=np.float32))
        alt = _make_cuda_var(np.full((n,), 4.0, dtype=np.float32))
        alt_big = _make_cuda_var(np.full((n + 4,), 6.0, dtype=np.float32))
        alt_unaligned = alt_big[1:n + 1]
        alt_fp16 = _make_cuda_var(np.full((n,), 5.0, dtype=np.float16))
        with jt.flag_scope(use_cuda=0):
            alt_cpu = jt.array(np.full((n,), 7.0, dtype=np.float32))
            alt_cpu.sync()

        with forbid_backend_fallbacks():
            for disable_c_plan in (False, True):
                patch_ctx = (
                    mock.patch.object(tb, "_build_c_plan_common", return_value=None)
                    if disable_c_plan else contextlib.nullcontext()
                )
                with patch_ctx:
                    direct_k, at_k, heur_k = _make_kernels()
                    y = jt.empty((n,), dtype=jt.float32)

                    def _warm_grid(meta):
                        return (triton.cdiv(n, meta["BLOCK"]),)

                    # Warm all three dispatchers so C FastPlan / generated Python launchers are populated.
                    for _ in range(3):
                        direct_k[_warm_grid](x=x, y=y, n=n, bias=2.0, BLOCK=128)
                        at_k[_warm_grid](x=x, y=y, n=n, bias=2.0)
                        heur_k[_warm_grid](x=x, y=y, n=n, bias=2.0)
                    jt.sync_all(True)

                    if not disable_c_plan:
                        self.assertIn(jt_triton._C_PLANS_KEY, getattr(at_k, "_jt_fused_plans", {}))
                        self.assertIn(jt_triton._C_PLANS_KEY, getattr(heur_k, "_jt_heur_fused", {}))
                    else:
                        self.assertNotIn(jt_triton._C_PLANS_KEY, getattr(at_k, "_jt_fused_plans", {}))
                        self.assertTrue(len(getattr(at_k, "_jt_fused_plans", {})) >= 1)
                        self.assertNotIn(jt_triton._C_PLANS_KEY, getattr(heur_k, "_jt_heur_fused", {}))
                        self.assertTrue(len(getattr(heur_k, "_jt_heur_fused", {})) >= 1)

                    dispatchers = [
                        ("direct", lambda g, xv, yv, b: direct_k[g](x=xv, y=yv, n=n, bias=b, BLOCK=128)),
                        ("autotuner", lambda g, xv, yv, b: at_k[g](x=xv, y=yv, n=n, bias=b)),
                        ("heuristics", lambda g, xv, yv, b: heur_k[g](x=xv, y=yv, n=n, bias=b)),
                    ]

                    for disp_name, invoke in dispatchers:
                        for grid_kind in ("tuple", "list", "np_int"):
                            cases = [
                                ("none", None, 3.0),
                                ("bias_float", lambda m: m.__setitem__("bias", 8.0), 9.0),
                                ("bias_int", lambda m: m.__setitem__("bias", 8), 9.0),
                                ("x_alt", lambda m: m.__setitem__("x", alt), 6.0),
                                ("both_float", lambda m: (m.__setitem__("x", alt), m.__setitem__("bias", 8.0)), 12.0),
                                ("both_int", lambda m: (m.__setitem__("x", alt), m.__setitem__("bias", 8)), 12.0),
                                ("x_unaligned", lambda m: m.__setitem__("x", alt_unaligned), 8.0),
                                ("x_fp16", lambda m: m.__setitem__("x", alt_fp16), 7.0),
                                ("x_cpu", lambda m: m.__setitem__("x", alt_cpu), 9.0),
                                ("x_lazy", lambda m: m.__setitem__("x", alt + 2.0), 8.0),
                                ("constexpr_ignored", lambda m: (m.__setitem__("BLOCK", 999), m.__setitem__("bias", 5.0)), 6.0),
                                ("del_keeps_orig", lambda m: m.pop("bias", None), 3.0),
                            ]
                            for case_name, mut_fn, expected_val in cases:
                                with self.subTest(
                                    disable_c_plan=disable_c_plan,
                                    disp=disp_name,
                                    grid_kind=grid_kind,
                                    case=case_name,
                                ):
                                    out_v = _make_cuda_var(np.full((n,), -1.0, dtype=np.float32))
                                    calls = [0]

                                    def _g(meta, _mut=mut_fn, _gk=grid_kind, _calls=calls):
                                        _calls[0] += 1
                                        if _mut is not None:
                                            _mut(meta)
                                        blocks = triton.cdiv(n, meta["BLOCK"]) if meta["BLOCK"] != 999 else triton.cdiv(n, 128)
                                        if _gk == "tuple":
                                            return (blocks,)
                                        if _gk == "list":
                                            return [blocks]
                                        return (np.int64(blocks),)

                                    invoke(_g, x, out_v, 2.0)
                                    jt.sync_all(True)
                                    self.assertEqual(calls[0], 1, f"grid called {calls[0]}x")
                                    np.testing.assert_allclose(
                                        out_v.numpy(),
                                        np.full((n,), expected_val, dtype=np.float32),
                                        atol=1e-5,
                                    )

                            # Destination swap: mutating meta["y"] = alt_out must write alt_out
                            # and leave original y untouched, invoking grid exactly once.
                            orig_out = _make_cuda_var(np.full((n,), -7.0, dtype=np.float32))
                            alt_out = _make_cuda_var(np.full((n,), -3.0, dtype=np.float32))
                            calls = [0]

                            def _g_swap_dst(meta, _gk=grid_kind, _calls=calls):
                                _calls[0] += 1
                                meta["y"] = alt_out
                                meta["x"] = alt
                                meta["bias"] = 8.0
                                blocks = triton.cdiv(n, meta["BLOCK"])
                                if _gk == "tuple":
                                    return (blocks,)
                                if _gk == "list":
                                    return [blocks]
                                return (np.int64(blocks),)

                            invoke(_g_swap_dst, x, orig_out, 2.0)
                            jt.sync_all(True)
                            self.assertEqual(calls[0], 1)
                            np.testing.assert_allclose(orig_out.numpy(), np.full((n,), -7.0, dtype=np.float32))
                            np.testing.assert_allclose(alt_out.numpy(), np.full((n,), 12.0, dtype=np.float32))

    def test_fp_scalar_cache_signed_zero_and_overflow_fastplan_and_python_fallback(self):
        """P0#4 / Astra P1-1: -0.0 after +0.0 and repeated 1e50 -> +inf (no OverflowError/poison)."""
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        def _make_fp_kernels():
            @triton.jit
            def _fp32_direct(out_ptr, n, val, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=m)

            @triton.autotune(
                configs=[
                    triton.Config({"BLOCK": 128}, num_warps=2),
                    triton.Config({"BLOCK": 128}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _fp32_at(out_ptr, n, val, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=m)

            @triton.heuristics({"BLOCK": lambda args: 128})
            @triton.jit
            def _fp32_heur(out_ptr, n, val, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=m)

            @triton.heuristics({"BLOCK": lambda args: 128})
            @triton.jit
            def _fp64_heur(out_ptr, n, val: tl.float64, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float64), mask=m)

            return _fp32_direct, _fp32_at, _fp32_heur, _fp64_heur

        n = 128
        out32 = jt.empty((n,), dtype=jt.float32)
        out64 = jt.empty((n,), dtype=jt.float64)
        seq_f32 = [
            3.0, 3.0, 3.0,
            0.0, -0.0, -0.0, 0.0,
            5.0, 1e50, 1e50, -1e50, -1e50,
            2.0, float("inf"), float("-inf"), float("nan"),
        ]

        with forbid_backend_fallbacks():
            for mode in ("c_fastplan", "py_generated", "no_fastlaunch"):
                with contextlib.ExitStack() as stack:
                    if mode == "py_generated":
                        stack.enter_context(mock.patch.object(tb, "_build_c_plan_common", return_value=None))
                    elif mode == "no_fastlaunch":
                        stack.enter_context(mock.patch.dict(os.environ, {"JITTOR_TRITON_FASTLAUNCH": "0"}))

                    fp32_d, fp32_at, fp32_h, fp64_h = _make_fp_kernels()

                    for disp_name, call_fn in (
                        ("direct", lambda v: fp32_d[(1,)](out_ptr=out32, n=n, val=v, BLOCK=128)),
                        ("autotuner", lambda v: fp32_at[(1,)](out_ptr=out32, n=n, val=v)),
                        ("heuristics", lambda v: fp32_h[(1,)](out_ptr=out32, n=n, val=v)),
                    ):
                        for step_i, val in enumerate(seq_f32):
                            with self.subTest(mode=mode, disp=disp_name, step=step_i, val=val):
                                out32.assign(jt.full((n,), -123.0, dtype=jt.float32))
                                call_fn(val)
                                jt.sync_all(True)
                                arr = out32.numpy()
                                if np.isnan(val):
                                    self.assertTrue(bool(np.all(np.isnan(arr))))
                                elif val == 0.0:
                                    self.assertTrue(bool(np.all(arr == 0.0)))
                                    want_neg = bool(np.signbit(val))
                                    self.assertEqual(int(np.sum(np.signbit(arr))), n if want_neg else 0)
                                elif val > 3.4028235e38:
                                    self.assertTrue(bool(np.all(np.isposinf(arr))))
                                elif val < -3.4028235e38:
                                    self.assertTrue(bool(np.all(np.isneginf(arr))))
                                else:
                                    np.testing.assert_allclose(arr, np.full((n,), np.float32(val), dtype=np.float32))

                    if mode == "c_fastplan":
                        self.assertIn(jt_triton._C_PLANS_KEY, getattr(fp32_at, "_jt_fused_plans", {}))
                        self.assertIn(jt_triton._C_PLANS_KEY, getattr(fp32_h, "_jt_heur_fused", {}))
                    elif mode == "py_generated":
                        self.assertNotIn(jt_triton._C_PLANS_KEY, getattr(fp32_at, "_jt_fused_plans", {}))
                        self.assertTrue(len(getattr(fp32_at, "_jt_fused_plans", {})) >= 1)
                        self.assertNotIn(jt_triton._C_PLANS_KEY, getattr(fp32_h, "_jt_heur_fused", {}))
                        self.assertTrue(len(getattr(fp32_h, "_jt_heur_fused", {})) >= 1)

                    # FP64 signed zero & large values.
                    for v64 in (1.0, 1.0, 0.0, -0.0, 0.0, 1e200, -1e200, float("nan")):
                        fp64_h[(1,)](out_ptr=out64, n=n, val=v64)
                        jt.sync_all(True)
                        arr64 = out64.numpy()
                        if np.isnan(v64):
                            self.assertTrue(bool(np.all(np.isnan(arr64))))
                        elif v64 == 0.0:
                            self.assertTrue(bool(np.all(arr64 == 0.0)))
                            self.assertEqual(int(np.sum(np.signbit(arr64))), n if np.signbit(v64) else 0)
                        else:
                            np.testing.assert_array_equal(arr64, np.full((n,), v64, dtype=np.float64))

    def test_active_cuda_user_stream_bypasses_fastplan_and_preserves_grid_count(self):
        """#18880 CP-6: active user stream must bypass C FastPlan & generated launchers without re-calling grid."""
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        @triton.heuristics({"BLOCK": lambda args: 128})
        @triton.jit
        def _stream_k(x, y, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + 3.0, mask=m)

        n = 128
        x = _make_cuda_var(np.ones((n,), dtype=np.float32))
        y = jt.empty((n,), dtype=jt.float32)

        def _grid(meta):
            return (1,)

        with forbid_backend_fallbacks():
            for _ in range(3):
                _stream_k[_grid](x=x, y=y, n=n)
            jt.sync_all(True)
            self.assertIn(jt_triton._C_PLANS_KEY, getattr(_stream_k, "_jt_heur_fused", {}))

            # Spy on backend._run to confirm active user stream bypasses C FastPlan cleanly
            # and invokes callable grid exactly once when user stream activates inside grid(meta).
            run_calls = []
            orig_inner_run = tb._run

            def _spy_run(*a, **kw):
                run_calls.append(kw.get("_grid_resolved", False))
                return orig_inner_run(*a, **kw)

            # Create a real CUDA user stream handle via Jittor core if available.
            create_stream = getattr(jt.core, "_cuda_user_stream_create", None)
            destroy_stream = getattr(jt.core, "_cuda_user_stream_destroy", None)
            set_stream = getattr(jt.core, "_cuda_user_stream_set_current", None)
            sync_stream = getattr(jt.core, "_cuda_user_stream_synchronize", None)
            if not (create_stream and destroy_stream and set_stream and sync_stream):
                self.skipTest("CUDA user stream core helpers unavailable")

            h = int(create_stream(0))
            try:
                with mock.patch.object(tb, "_run", side_effect=_spy_run):
                    # Case 1: User stream active BEFORE launch -> pre-grid bypass to _run.
                    grid_calls = [0]

                    def _g1(meta):
                        grid_calls[0] += 1
                        return (1,)

                    set_stream(0, h)
                    try:
                        y.assign(jt.zeros((n,), dtype=jt.float32))
                        _stream_k[_g1](x=x, y=y, n=n)
                        sync_stream(0, h)
                    finally:
                        set_stream(0, 0)
                    jt.sync_all(True)
                    self.assertEqual(grid_calls[0], 1)
                    self.assertEqual(len(run_calls), 1)
                    np.testing.assert_allclose(y.numpy(), np.full((n,), 4.0, dtype=np.float32))

                    # Case 2: User stream activated INSIDE grid(meta) -> post-grid fallback, still grid_calls == 1.
                    run_calls.clear()
                    grid_calls[0] = 0

                    def _g2(meta):
                        grid_calls[0] += 1
                        set_stream(0, h)
                        return [1]

                    try:
                        y.assign(jt.zeros((n,), dtype=jt.float32))
                        _stream_k[_g2](x=x, y=y, n=n)
                        sync_stream(0, h)
                    finally:
                        set_stream(0, 0)
                    jt.sync_all(True)
                    self.assertEqual(grid_calls[0], 1)
                    self.assertEqual(len(run_calls), 1)
                    self.assertTrue(run_calls[0])
                    np.testing.assert_allclose(y.numpy(), np.full((n,), 4.0, dtype=np.float32))
            finally:
                destroy_stream(0, h)



    def test_p1_1_pygen_autotuner_config_runtime_scalar_callable_grid(self):
        """Astra P1-1: config-supplied runtime scalar must not raise UnboundLocalError."""
        import jittor as jt
        import triton
        import triton.language as tl
        import jittor.compat.triton.backend as tb

        cfg_a = triton.Config({"BLOCK": 128, "bias": 2.5}, num_warps=4)
        cfg_b = triton.Config({"BLOCK": 64, "bias": 2.5}, num_warps=2)

        @triton.autotune(configs=[cfg_a, cfg_b], key=["n"])
        @triton.jit
        def _k_cfg_scalar(x_ptr, y_ptr, bias, n, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            mask = off < n
            tl.store(y_ptr + off, tl.load(x_ptr + off, mask=mask) + bias, mask=mask)

        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.arange(16, dtype=np.float32))
            y = jt.zeros((16,), dtype=jt.float32)
            jt.sync_all(True)

            _k_cfg_scalar.cache[(16, str(x.dtype), str(y.dtype))] = cfg_a

            calls = [0]
            mutate = [False]

            def grid_fn(meta):
                calls[0] += 1
                if mutate[0]:
                    meta["bias"] = 7.5
                return (triton.cdiv(meta["n"], meta["BLOCK"]),)

            orig = tb._build_c_plan_common
            tb._build_c_plan_common = lambda *a, **kw: None
            try:
                for _ in range(4):
                    calls[0] = 0
                    _k_cfg_scalar[grid_fn](x, y, n=16)
                    jt.sync_all(True)
                    self.assertEqual(calls[0], 1)
                    np.testing.assert_allclose(
                        y.numpy(), np.arange(16, dtype=np.float32) + 2.5, atol=1e-5
                    )

                fused = getattr(_k_cfg_scalar, "_jt_fused_plans", None)
                self.assertTrue(
                    fused and any(isinstance(k, tuple) and len(v) >= 1 for k, v in fused.items()),
                    "expected PyGen Autotuner launcher in _jt_fused_plans",
                )
                mutate[0] = True
                calls[0] = 0
                _k_cfg_scalar[grid_fn](x, y, n=16)
                jt.sync_all(True)
                self.assertEqual(calls[0], 1)
                np.testing.assert_allclose(
                    y.numpy(), np.arange(16, dtype=np.float32) + 7.5, atol=1e-5
                )
            finally:
                tb._build_c_plan_common = orig

    def test_p1_2_c_fastplan_autotuner_mixed_dtype_kwarg_reordering(self):
        """Astra P1-2: C FastPlan must honor caller kwarg order for mixed-dtype AT cache keys."""
        import jittor as jt
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton

        cfg_2w = triton.Config({"BLOCK": 128, "TAG": 2}, num_warps=2)
        cfg_4w = triton.Config({"BLOCK": 128, "TAG": 4}, num_warps=4)

        @triton.autotune(configs=[cfg_2w, cfg_4w], key=["n"])
        @triton.jit
        def _k_kw_order(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr, TAG: tl.constexpr):
            off = tl.arange(0, BLOCK)
            mask = off < n
            xv = tl.load(x_ptr + off, mask=mask).to(tl.float32)
            yv = tl.load(y_ptr + off, mask=mask).to(tl.float32)
            tl.store(out_ptr + off, xv + yv + TAG, mask=mask)

        with jt.flag_scope(use_cuda=1):
            x16 = jt.ones((128,), dtype=jt.float16)
            y32 = jt.full((128,), 2.0, dtype=jt.float32)
            out = jt.zeros((128,), dtype=jt.float32)
            jt.sync_all(True)

            _k_kw_order.cache[(128, str(x16.dtype), str(y32.dtype), str(out.dtype))] = cfg_2w
            _k_kw_order.cache[(128, str(y32.dtype), str(x16.dtype), str(out.dtype))] = cfg_4w

            grid = lambda meta: (triton.cdiv(meta["n"], meta["BLOCK"]),)
            for _ in range(3):
                _k_kw_order[grid](x_ptr=x16, y_ptr=y32, out_ptr=out, n=128)
                jt.sync_all(True)
                self.assertEqual(_k_kw_order.best_config.num_warps, 2)
                np.testing.assert_allclose(out.numpy(), np.full(128, 5.0, dtype=np.float32), atol=1e-4)

            fused = getattr(_k_kw_order, "_jt_fused_plans", None)
            cplans = fused.get(jt_triton._C_PLANS_KEY) if fused else None
            self.assertTrue(cplans and len(cplans) >= 1, "expected active C FastPlan")

            for _ in range(3):
                _k_kw_order[grid](y_ptr=y32, x_ptr=x16, out_ptr=out, n=128)
                jt.sync_all(True)
                self.assertEqual(_k_kw_order.best_config.num_warps, 4)
                np.testing.assert_allclose(out.numpy(), np.full(128, 7.0, dtype=np.float32), atol=1e-4)

            self.assertGreaterEqual(len(cplans), 2)

            _k_kw_order[grid](x_ptr=x16, y_ptr=y32, out_ptr=out, n=128)
            jt.sync_all(True)
            self.assertEqual(_k_kw_order.best_config.num_warps, 2)
            np.testing.assert_allclose(out.numpy(), np.full(128, 5.0, dtype=np.float32), atol=1e-4)

    def test_p1_3_pygen_reentrant_cache_shrink_no_index_error(self):
        """Astra P1-3: clearing dispatch list inside grid(meta) must not raise IndexError."""
        import jittor as jt
        import triton
        import triton.language as tl
        import jittor.compat.triton.backend as tb

        @triton.jit
        def _k_dir(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            mask = off < n
            tl.store(y_ptr + off, tl.load(x_ptr + off, mask=mask) + 1, mask=mask)

        @triton.heuristics({"BLOCK": lambda args: 128})
        @triton.jit
        def _k_heur(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            mask = off < n
            tl.store(y_ptr + off, tl.load(x_ptr + off, mask=mask) + 2, mask=mask)

        cfg_a = triton.Config({"BLOCK": 128}, num_warps=4)
        cfg_b = triton.Config({"BLOCK": 64}, num_warps=2)

        @triton.autotune(configs=[cfg_a, cfg_b], key=["n"])
        @triton.jit
        def _k_at(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            off = tl.arange(0, BLOCK)
            mask = off < n
            tl.store(y_ptr + off, tl.load(x_ptr + off, mask=mask) + 3, mask=mask)

        with jt.flag_scope(use_cuda=1):
            pairs = [
                (jt.ones((32,), dtype=dt), jt.zeros((32,), dtype=dt))
                for dt in (jt.float32, jt.float16, jt.int32)
            ]
            jt.sync_all(True)
            for x_i, y_i in pairs:
                _k_at.cache[(32, str(x_i.dtype), str(y_i.dtype))] = cfg_a

            orig = tb._build_c_plan_common
            tb._build_c_plan_common = lambda *a, **kw: None
            try:
                # 1. Direct generated launcher (_try_hot_direct_launch, bucket.append order -> pairs[2] at idx 2)
                shrink_dir = [False]
                def g_dir(meta):
                    if shrink_dir[0]:
                        cache = getattr(_k_dir, "_jt_hot_direct_cache", None)
                        if cache:
                            for b in cache.values():
                                b.clear()
                    return (1,)
                for x_i, y_i in pairs:
                    _k_dir[g_dir](x_i, y_i, 32, BLOCK=128)
                cache_dir = getattr(_k_dir, "_jt_hot_direct_cache", None)
                dir_buckets = [b for b in (cache_dir or {}).values() if len(b) >= 3]
                self.assertEqual(len(dir_buckets), 1)
                dir_visited = []
                b_dir = dir_buckets[0]
                for i, item in enumerate(b_dir):
                    orig_fn = item[5]
                    def _wrap_dir(*a, _i=i, _fn=orig_fn, **kw):
                        dir_visited.append(_i)
                        return _fn(*a, **kw)
                    b_dir[i] = item[:5] + (_wrap_dir,) + item[6:]
                shrink_dir[0] = True
                _k_dir[g_dir](pairs[2][0], pairs[2][1], 32, BLOCK=128)
                jt.sync_all(True)
                self.assertEqual(dir_visited, [0, 1, 2])
                self.assertTrue(all(len(b) == 0 for b in cache_dir.values()))
                np.testing.assert_array_equal(pairs[2][1].numpy(), np.full(32, 2, dtype=np.int32))

                # 2. Heuristics generated launcher (_fast_heur_run, flist.insert(0) order -> pairs[0] at idx 2)
                shrink_h = [False]
                def g_heur(meta):
                    if shrink_h[0]:
                        fused = getattr(_k_heur, "_jt_heur_fused", None)
                        if fused:
                            for k, fl in fused.items():
                                if isinstance(fl, list):
                                    fl.clear()
                    return (1,)
                for x_i, y_i in pairs:
                    _k_heur[g_heur](x_ptr=x_i, y_ptr=y_i, n=32)
                    _k_heur[g_heur](x_ptr=x_i, y_ptr=y_i, n=32)
                fused_h = getattr(_k_heur, "_jt_heur_fused", None)
                h_lists = [fl for fl in (fused_h or {}).values() if isinstance(fl, list) and len(fl) >= 3]
                self.assertEqual(len(h_lists), 1)
                h_visited = []
                fl_h = h_lists[0]
                for i, fn_i in enumerate(fl_h):
                    def _wrap_h(*a, _i=i, _fn=fn_i, **kw):
                        h_visited.append(_i)
                        return _fn(*a, **kw)
                    fl_h[i] = _wrap_h
                pairs[0][1].assign(jt.zeros((32,), dtype=jt.float32))
                jt.sync_all(True)
                shrink_h[0] = True
                _k_heur[g_heur](x_ptr=pairs[0][0], y_ptr=pairs[0][1], n=32)
                jt.sync_all(True)
                self.assertEqual(h_visited, [0, 1, 2])
                self.assertTrue(all(len(fl) == 0 for fl in fused_h.values() if isinstance(fl, list)))
                np.testing.assert_allclose(pairs[0][1].numpy(), np.full(32, 3.0, dtype=np.float32))

                # 3. Autotuner generated launcher (_fast_at_run, flist.insert(0) order -> pairs[0] at idx 2)
                shrink_at = [False]
                def g_at(meta):
                    if shrink_at[0]:
                        fused = getattr(_k_at, "_jt_fused_plans", None)
                        if fused:
                            for k, fl in fused.items():
                                if isinstance(fl, list):
                                    fl.clear()
                    return (1,)
                for x_i, y_i in pairs:
                    _k_at[g_at](x_i, y_i, n=32)
                    _k_at[g_at](x_i, y_i, n=32)
                fused_at = getattr(_k_at, "_jt_fused_plans", None)
                at_lists = [fl for fl in (fused_at or {}).values() if isinstance(fl, list) and len(fl) >= 3]
                self.assertEqual(len(at_lists), 1)
                at_visited = []
                fl_at = at_lists[0]
                for i, fn_i in enumerate(fl_at):
                    def _wrap_at(*a, _i=i, _fn=fn_i, **kw):
                        at_visited.append(_i)
                        return _fn(*a, **kw)
                    fl_at[i] = _wrap_at
                pairs[0][1].assign(jt.zeros((32,), dtype=jt.float32))
                jt.sync_all(True)
                shrink_at[0] = True
                _k_at[g_at](pairs[0][0], pairs[0][1], n=32)
                jt.sync_all(True)
                self.assertEqual(at_visited, [0, 1, 2])
                self.assertTrue(all(len(fl) == 0 for fl in fused_at.values() if isinstance(fl, list)))
                np.testing.assert_allclose(pairs[0][1].numpy(), np.full(32, 4.0, dtype=np.float32))
            finally:
                tb._build_c_plan_common = orig

    def test_autotuner_config_mutated_inside_grid_during_plan_build(self):
        """Astra #152 P1-1: config mutated inside grid(meta) during plan build must not bake stale all_kw."""
        import jittor as jt
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        import jittor.compat.triton.backend as tb

        for disable_c_plan in (False, True):
            with self.subTest(disable_c_plan=disable_c_plan):
                cfg_a = triton.Config({"BLOCK": 128, "bias": 2.0}, num_warps=4)
                cfg_b = triton.Config({"BLOCK": 64, "bias": 2.0}, num_warps=2)

                @triton.autotune(configs=[cfg_a, cfg_b], key=["n"])
                @triton.jit
                def _k_cfg_mut(x_ptr, y_ptr, bias, n, BLOCK: tl.constexpr):
                    off = tl.arange(0, BLOCK)
                    mask = off < n
                    tl.store(y_ptr + off, tl.load(x_ptr + off, mask=mask) + bias, mask=mask)

                with jt.flag_scope(use_cuda=1):
                    x = jt.zeros((16,), dtype=jt.float32)
                    y = jt.zeros((16,), dtype=jt.float32)
                    jt.sync_all(True)
                    _k_cfg_mut.cache[(16, str(x.dtype), str(y.dtype))] = cfg_a

                    total_calls = [0]
                    per_launch = [0]

                    def grid_fn(meta):
                        total_calls[0] += 1
                        per_launch[0] += 1
                        if total_calls[0] == 2:
                            cfg_a.kwargs["bias"] = 7.5
                        return (triton.cdiv(meta["n"], meta["BLOCK"]),)

                    orig = tb._build_c_plan_common
                    if disable_c_plan:
                        tb._build_c_plan_common = lambda *a, **kw: None
                    try:
                        observed = []
                        for _ in range(5):
                            per_launch[0] = 0
                            _k_cfg_mut[grid_fn](x, y, n=16)
                            jt.sync_all(True)
                            self.assertEqual(per_launch[0], 1)
                            observed.append(float(y.numpy()[0]))
                        self.assertEqual(observed, [2.0, 2.0, 7.5, 7.5, 7.5])
                        fused = getattr(_k_cfg_mut, "_jt_fused_plans", None)
                        self.assertTrue(fused, "expected valid plan compiled once config stabilized")
                        if disable_c_plan:
                            self.assertTrue(
                                any(isinstance(k, tuple) and len(v) >= 1 for k, v in fused.items())
                            )
                        else:
                            cplans = fused.get(jt_triton._C_PLANS_KEY)
                            self.assertTrue(cplans and len(cplans) >= 1)
                    finally:
                        tb._build_c_plan_common = orig

    def test_fastlaunch_quoted_cc_and_import_error_fallback(self):
        """Astra #152 P1-2 & P2-3: shlex-quoted CC builds cleanly and ImportError warns + falls back."""
        import importlib.util
        import shutil
        import tempfile
        import warnings
        from pathlib import Path

        src_path = Path(__file__).resolve().parents[2] / "triton" / "fastlaunch.py"

        def _fresh_loader():
            spec = importlib.util.spec_from_file_location("fastlaunch_astra_probe", src_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        cc_bin = shutil.which("cc") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin)
        sentinel = object()
        orig_fl = sys.modules.get("_fastlaunch", sentinel)
        try:
          with tempfile.TemporaryDirectory() as td:
              # 1. Quoted CC path must be parsed with shlex.split
              mod1 = _fresh_loader()
              with mock.patch.dict(
                  os.environ,
                  {
                      "JITTOR_HOME": td,
                      "JITTOR_TRITON_FASTLAUNCH": "1",
                      "CC": '"%s" -DJITTOR_QUOTED_CC_PROBE=1' % cc_bin,
                  },
              ):
                  built = mod1._build()
                  self.assertTrue(os.path.exists(built))
                  loaded = mod1.load()
                  self.assertIsNotNone(loaded)
                  self.assertTrue(callable(loaded.launch))

              # 2. ImportError from loading a missing/unreadable .so must warn and fall back to None
              mod2 = _fresh_loader()
              missing_so = os.path.join(td, "nonexistent_fastlaunch.so")
              with mock.patch.dict(
                  os.environ, {"JITTOR_HOME": td, "JITTOR_TRITON_FASTLAUNCH": "1"}
              ), mock.patch.object(mod2, "_build", return_value=missing_so):
                  with warnings.catch_warnings(record=True) as caught:
                      warnings.simplefilter("always")
                      res = mod2.load()
                  self.assertIsNone(res)
                  self.assertTrue(mod2._tried)
                  self.assertTrue(
                      any(
                          issubclass(w.category, RuntimeWarning) and "using ctypes" in str(w.message)
                          for w in caught
                      ),
                      "expected RuntimeWarning mentioning ctypes fallback",
                  )
        finally:
            if orig_fl is sentinel:
                sys.modules.pop("_fastlaunch", None)
            else:
                sys.modules["_fastlaunch"] = orig_fl

    def test_heuristics_callbacks_receive_isolated_argument_copies(self):
        import triton
        import triton.language as tl

        def pop_n(args):
            return args.pop("N")

        def mutate_n(args):
            args["N"] = 0
            return 256

        @triton.heuristics({"BLOCK": pop_n, "BIAS": mutate_n})
        @triton.jit
        def _kernel(y, N, BLOCK: tl.constexpr, BIAS: tl.constexpr):
            i = tl.arange(0, BLOCK)
            tl.store(y + i, i + BIAS, mask=i < N)

        for positional in (False, True):
            y = _make_cuda_var(np.zeros(128, dtype=np.int32))
            if positional:
                _kernel[(1,)](y, 128)
            else:
                _kernel[(1,)](y=y, N=128)
            np.testing.assert_array_equal(y.numpy(), np.arange(128, dtype=np.int32) + 256)

    def test_callable_grid_metadata_preserves_signature_order_after_warmup(self):
        import triton
        import triton.language as tl

        @triton.heuristics({"BLOCK": lambda args: 128})
        @triton.jit
        def _kernel(x, y, n, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = i < n
            tl.store(y + i, tl.load(x + i, mask=mask), mask=mask)

        x = _make_cuda_var(np.arange(1024, dtype=np.float32))
        seen = []

        def grid(meta):
            seen.append(tuple(meta))
            return (triton.cdiv(meta["n"], next(reversed(meta.values()))),)

        for _ in range(4):
            y = _make_cuda_var(np.zeros(1024, dtype=np.float32))
            _kernel[grid](x=x, y=y, n=1024)
            np.testing.assert_array_equal(y.numpy(), np.arange(1024, dtype=np.float32))
        assert all(keys == seen[0] for keys in seen)
        assert seen[0][-4:] == ("x", "y", "n", "BLOCK")


    def test_cross_thread_direct_launch_handoff_without_device_sync(self):
        from concurrent.futures import ThreadPoolExecutor
        import triton
        import triton.language as tl

        @triton.heuristics({"BLOCK": lambda args: 128})
        @triton.jit
        def _kernel(x, y, BLOCK: tl.constexpr):
            i = tl.arange(0, BLOCK)
            tl.store(y + i, tl.load(x + i) + 1.0)

        def produce(clocks, value):
            return jt.code(
                (128,), "float32", [],
                cuda_header="""
                __global__ static void delayed_write(float* out, unsigned long long clocks, float value) {
                    unsigned long long start = clock64();
                    while (clock64() - start < clocks) {}
                    out[threadIdx.x] = value;
                }
                """,
                cuda_src='delayed_write<<<1, 128, 0, cudaStreamPerThread>>>(out0_p, data["clocks"], data["value"]);',
                data={"clocks": float(clocks), "value": float(value)},
            ).sync(device_sync=False)

        x = produce(150000000, 39.0)
        y = _make_cuda_var(np.zeros(128, dtype=np.float32))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda: _kernel[(1,)](x=x, y=y)).result()
        result = (y + 2.0).sync(device_sync=True)
        np.testing.assert_array_equal(result.numpy(), np.full(128, 42.0, dtype=np.float32))

if __name__ == "__main__":
    unittest.main(verbosity=2)
