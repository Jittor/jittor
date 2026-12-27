# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Adversarial regression tests for Structured Execution Plan & Kernel Caching.

Verifies every invariant of `ExecPlanCache` (Tier 1) and `FusedKernelCache` /
inline `CachedSegmentKernel` (Tier 2A/2B):
  - Cache hits across repeated eager steps with varying values and polymorphic
    shapes, covering scalar float32 add/sub & comparison `FLAGS: -O3 ` options,
    reductions, broadcasts, ternary ops, contiguous/fuse_transpose/index/clip.
  - Collision & invalidation traps: distinct binary/unary/reduce opcodes,
    dtypes, broadcast/reduce masks, shared vs distinct external inputs,
    strided vs contiguous views, empty-tensor reductions, `stop_fuse`,
    `compile_shapes` / custom `loop_options`, `fuse_op_limit` /
    `fuse_into_reduce`, `reuse_dying_inputs`, `keep_graph`, `use_nvrtc`,
    `cuda_kernel_math`, `float32_precision`, external consumers, control
    dependencies, swapped branch order, and custom `CodeOp` kernels.
  - Strictly bounded host memory under >3000 distinct dynamic graph topologies.
  - Zero `Var` / `Op` / `VarHolder` / active CUDA memory retention after
    `sync()` + `gc()`, and zero peak VRAM regression (`<= baseline`).
  - Exception-safety and multi-threaded concurrent execution safety.
"""

import gc
import threading
import unittest

import numpy as np

import jittor as jt
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


def _randn(seed, *shape, dtype="float32"):
    return np.random.RandomState(seed).randn(*shape).astype(dtype)


def _stats():
    s = jt.core._exec_plan_cache_stats()
    return {
        "plan_hits": s[0],
        "plan_misses": s[1],
        "plan_bypasses": s[2],
        "plan_entries": s[3],
        "plan_bytes": s[4],
        "seg_wire_hits": s[5],
        "seg_kernel_inline_hits": s[6],
        "seg_kernel_table_hits": s[7],
        "seg_kernel_misses": s[8],
        "seg_kernel_entries": s[9],
        "code_fast_skips": s[10],
    }


def _run_parity(fn, rtol=1e-5, atol=1e-5):
    """Run `fn()` with cache OFF and ON (4x: quick prefilter -> exact seen -> admit -> plan hit)."""
    jt.core._exec_plan_cache_set_config(0, 512, 2048)
    jt.core._exec_plan_cache_clear()
    ref = fn()
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    outs = [fn(), fn(), fn(), fn()]
    for out in outs:
        if isinstance(ref, (list, tuple)):
            for r, o in zip(ref, out):
                np.testing.assert_allclose(o, r, rtol=rtol, atol=atol)
        else:
            np.testing.assert_allclose(out, ref, rtol=rtol, atol=atol)
    return ref


class TestStructuredExecPlanCache(JittorTestCase):
    def setUp(self):
        super().setUp()
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()

    def tearDown(self):
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
        super().tearDown()

    def test_fusion_scratch_across_synchronized_batches(self, device):
        # Alternate a graph with repeated edges and a single reduction. Old
        # inputs may die between batches, but every saved result must survive.
        results = []
        with jt.flag_scope(lazy_execution=1, auto_graph_replay=0):
            for rows in (3, 7, 2, 5):
                data = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
                x = jt.array(data).sync(True)
                y = ((x + x) * x).sum(1).sync(True)
                z = x.sum().sync(True)
                results.append((y, z, data))
                del x
        for y, z, data in results:
            np.testing.assert_array_equal(y.numpy(), ((data + data) * data).sum(1))
            self.assertEqual(z.item(), data.sum())

    def test_cache_hits_and_shape_polymorphism(self, device):
        """Repeated structurally identical graphs (varying values AND shapes) hit Tier 1 & Tier 2A."""
        def run_step(arr_np, w_np):
            x = jt.array(arr_np)
            w = jt.array(w_np)
            jt.sync([x, w])
            z = x
            for _ in range(4):
                m = z.mean(-1, keepdims=True)
                # Scalar float32 add exercises `loop_options["FLAGS: -O3 "] = 1`
                z = jt.nn.relu((z - m) * 0.9 + 0.01) + w
            mask = z > 0.2
            out = jt.where(mask, z * 1.1, z * 0.5)
            jt.sync([out])
            return out.numpy()

        # Different shapes sharing the exact same rank & shape-equality classes
        shapes = [(64, 64), (72, 80), (80, 96), (96, 72), (68, 84), (76, 88), (60, 76)]
        refs = []
        jt.core._exec_plan_cache_set_config(0, 512, 2048)
        for i, sh in enumerate(shapes):
            refs.append(run_step(_randn(100 + i, *sh), _randn(200 + i, 1, sh[1])))

        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
        outs = []
        for i, sh in enumerate(shapes):
            outs.append(run_step(_randn(100 + i, *sh), _randn(200 + i, 1, sh[1])))

        st = _stats()
        # Quick prefilter + exact full-hash admission: 1st quick miss, 2nd exact seen, 3rd admit, 4th..Nth hit
        self.assertGreaterEqual(st["plan_hits"], len(shapes) - 3)
        self.assertGreater(st["seg_wire_hits"], 0)
        self.assertGreater(st["seg_kernel_inline_hits"], 0)
        for r, o in zip(refs, outs):
            np.testing.assert_allclose(o, r, rtol=1e-5, atol=1e-5)

    def test_expanded_fusible_ops_cache_hits(self, device):
        """Contiguous, FuseTranspose, Index, and SafeClip inside fused graphs cache cleanly."""
        def step(seed, shape):
            x = jt.array(_randn(seed, *shape))
            jt.sync([x])
            # Strided permute -> contiguous + index + safe_clip
            xt = x.transpose(1, 0).contiguous()
            idx = jt.index(xt.shape, 0, dtype="float32")
            y = jt.safe_clip(xt + idx * 0.1, -2.0, 2.0) * 0.5 + 0.25
            jt.sync([y])
            return y.numpy()

        refs = []
        jt.core._exec_plan_cache_set_config(0, 512, 2048)
        for i, sh in enumerate([(6, 10), (8, 12), (7, 9), (9, 11)]):
            refs.append(step(300 + i, sh))

        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
        outs = []
        for i, sh in enumerate([(6, 10), (8, 12), (7, 9), (9, 11)]):
            outs.append(step(300 + i, sh))

        st = _stats()
        self.assertGreaterEqual(st["plan_hits"], 1)
        self.assertGreater(st["seg_kernel_inline_hits"], 0)
        for r, o in zip(refs, outs):
            np.testing.assert_allclose(o, r, rtol=1e-5, atol=1e-5)

    def test_op_and_attribute_collision_traps(self, device):
        """Identical topologies differing only in opcode, dtype, mask, aliasing, or strides must never collide."""
        a_np = np.abs(_randn(1, 8, 12)) + 0.5
        b_np = np.abs(_randn(2, 8, 12)) + 0.5

        # 1. BinaryOp opcodes (add vs sub vs mul vs div vs maximum) on identical topology
        def binary_ops():
            a = jt.array(a_np)
            b = jt.array(b_np)
            jt.sync([a, b])
            r1 = (a + b) * 1.0 + 0.0
            r2 = (a * b) * 1.0 + 0.0
            r3 = (a - b) * 1.0 + 0.0
            r4 = (a / b) * 1.0 + 0.0
            r5 = jt.maximum(a, b) * 1.0 + 0.0
            out = []
            for r in (r1, r2, r3, r4, r5):
                jt.sync([r])
                out.append(r.numpy())
            return out

        _run_parity(binary_ops)

        # 2. UnaryOp opcodes (exp vs sin vs sqrt vs negative vs abs) on identical topology
        def unary_ops():
            a = jt.array(a_np)
            jt.sync([a])
            outs = []
            for fn in (jt.exp, jt.sin, jt.sqrt, jt.negative, jt.abs):
                r = fn(a) + 0.1
                jt.sync([r])
                outs.append(r.numpy())
            return outs

        _run_parity(unary_ops)

        # 3. ReduceOp ops (sum/mean/max) and reduce_masks (dim=0 vs dim=1, keepdims True vs False)
        def reduce_ops():
            a = jt.array(a_np)
            jt.sync([a])
            outs = []
            for fn in (
                lambda t: t.sum(0, keepdims=True),
                lambda t: t.sum(1, keepdims=True),
                lambda t: t.mean(0, keepdims=True),
                lambda t: t.mean(1, keepdims=True),
                lambda t: t.max(0, keepdims=True),
                lambda t: t.max(1, keepdims=True),
                lambda t: t.sum(0, keepdims=False),
                lambda t: t.sum(1, keepdims=False),
            ):
                r = fn(a + 0.2)
                jt.sync([r])
                outs.append(r.numpy())
            return outs

        _run_parity(reduce_ops)

        # 4. Broadcast masks: (1, 12) vs (8, 1) broadcast to (8, 12)
        r_row = _randn(3, 1, 12)
        r_col = _randn(4, 8, 1)

        def bcast_ops():
            a = jt.array(a_np)
            br = jt.array(r_row)
            bc = jt.array(r_col)
            jt.sync([a, br, bc])
            y1 = (a + br) * 2.0
            jt.sync([y1])
            y2 = (a + bc) * 2.0
            jt.sync([y2])
            return [y1.numpy(), y2.numpy()]

        _run_parity(bcast_ops)

        # 5. Dtypes: float32 vs float16 vs float64 vs int32 on identical topology
        def dtype_ops():
            outs = []
            for dt in ("float32", "float16", "float64", "int32"):
                x = jt.array(np.arange(1, 33).reshape(4, 8).astype(dt))
                y = jt.array((np.arange(1, 33) * 2).reshape(4, 8).astype(dt))
                jt.sync([x, y])
                z = (x + y) * x
                jt.sync([z])
                outs.append(z.numpy().astype("float64"))
            return outs

        _run_parity(dtype_ops, rtol=1e-3, atol=1e-2)

        # 6. Shared vs distinct external input aliasing: (x + x) * x vs (x + y) * x
        def alias_ops():
            x = jt.array(a_np)
            y = jt.array(b_np)
            jt.sync([x, y])
            z1 = (x + x) * x + 0.5
            jt.sync([z1])
            z2 = (x + y) * x + 0.5
            jt.sync([z2])
            z3 = (x + y) * y + 0.5
            jt.sync([z3])
            return [z1.numpy(), z2.numpy(), z3.numpy()]

        _run_parity(alias_ops)

        # 7. Strided (transposed & sliced) vs contiguous with identical logical shape (8, 8)
        sq_np = _randn(7, 8, 8)
        wide_np = _randn(8, 8, 16)

        def strided_ops():
            sq = jt.array(sq_np)
            wide = jt.array(wide_np)
            jt.sync([sq, wide])
            s_contig = sq
            s_trans = sq.transpose(1, 0)
            s_slice = wide[:, ::2]
            outs = []
            for s in (s_contig, s_trans, s_slice):
                r = (s * 1.5 + 0.25) * s
                jt.sync([r])
                outs.append(r.numpy())
            return outs

        _run_parity(strided_ops)

        # 8. Empty tensor mean (EMPTY_MEAN=1) vs non-empty mean (EMPTY_MEAN=0)
        def empty_mean_ops():
            e = jt.zeros((0, 4), dtype="float32")
            ne = jt.array(_randn(9, 3, 4))
            jt.sync([e, ne])
            m1 = ne.mean(0)
            jt.sync([m1])
            m2 = e.mean(0)
            jt.sync([m2])
            m3 = ne.mean(0)
            jt.sync([m3])
            return [m1.numpy(), np.isnan(m2.numpy()).astype("float32"), m3.numpy()]

        _run_parity(empty_mean_ops)

    def test_flags_and_options_invalidation_traps(self, device):
        """stop_fuse, compile_shapes, fuse_op_limit, fuse_into_reduce, reuse_dying_inputs, keep_graph, CUDA flags."""
        x_np = _randn(21, 8, 16)

        # 1. stop_fuse on intermediate vs non-stopped
        def stop_fuse_trap():
            x = jt.array(x_np)
            jt.sync([x])
            y1 = ((x * 0.9 + 0.1) * 1.1 - 0.2)
            jt.sync([y1])
            mid = (x * 0.9 + 0.1).stop_fuse()
            y2 = (mid * 1.1 - 0.2)
            jt.sync([y2])
            return [y1.numpy(), y2.numpy()]

        _run_parity(stop_fuse_trap)

        # 2. compile_shapes=1 across DIFFERENT shapes must NEVER reuse shape-baked kernel
        def compile_shapes_trap():
            outs = []
            for sh, seed in [((4, 8), 31), ((7, 5), 32), ((3, 11), 33)]:
                x = jt.array(_randn(seed, *sh))
                jt.sync([x])
                y = (x * 1.5 + 0.25)
                y.compile_options = {"compile_shapes": 1}
                jt.sync([y])
                outs.append(y.numpy())
            # Interleave default (non-compile_shapes) on same shape
            x4 = jt.array(_randn(34, 4, 8))
            jt.sync([x4])
            y4 = x4 * 1.5 + 0.25
            jt.sync([y4])
            outs.append(y4.numpy())
            return outs

        _run_parity(compile_shapes_trap)

        # 3. fuse_op_limit & fuse_into_reduce toggles
        def fuse_limit_trap():
            x = jt.array(x_np)
            jt.sync([x])
            outs = []
            for lim, fir in [(4, 0), (32, 0), (32, 1), (4, 1)]:
                with jt.flag_scope(fuse_op_limit=lim, fuse_into_reduce=fir):
                    z = x
                    for _ in range(10):
                        z = z * 0.95 + 0.05
                    r = z.mean(-1, keepdims=True) + z
                    jt.sync([r])
                    outs.append(r.numpy())
            return outs

        _run_parity(fuse_limit_trap)

        # 4. reuse_dying_inputs=0/1/2 on >= 256 KiB diamond + chain (lazy ensure_indices check!)
        big_np = _randn(41, 256, 256)

        def reuse_dying_trap():
            outs = []
            for mode in (0, 1, 2):
                with jt.flag_scope(reuse_dying_inputs=mode):
                    x = jt.array(big_np)
                    jt.sync([x])
                    a = (x * 0.9 + 0.1).stop_fuse()
                    b = (a + 0.2).stop_fuse()
                    c = (a * 1.1 - 0.3).stop_fuse()
                    z = (b + c) * 0.5 + 0.01
                    jt.sync([z])
                    outs.append(z.numpy())
            return outs

        _run_parity(reuse_dying_trap)

        # 5. keep_graph=0/1/2
        def keep_graph_trap():
            outs = []
            for kg in (0, 1, 2):
                with jt.flag_scope(keep_graph=kg):
                    x = jt.array(x_np)
                    jt.sync([x])
                    z = (x * 0.8 + 0.2).sum(-1)
                    jt.sync([z])
                    outs.append(z.numpy())
            return outs

        _run_parity(keep_graph_trap)

        # 6. CUDA-specific flags: use_nvrtc=0/1, cuda_kernel_math, float32_precision
        if jt.flags.use_cuda:
            def cuda_flags_trap():
                outs = []
                for nvrtc in (1, 0, 1):
                    for math_mode in ("strict", "fast", "default"):
                        with jt.flag_scope(use_nvrtc=nvrtc, cuda_kernel_math=math_mode):
                            x = jt.array(x_np)
                            jt.sync([x])
                            z = jt.exp(x * 0.1) + jt.sin(x) + 0.01
                            jt.sync([z])
                            outs.append(z.numpy())
                return outs

            _run_parity(cuda_flags_trap, rtol=1e-4, atol=1e-4)

    def test_control_edges_holders_branch_order_and_code_op(self, device):
        """External holders, in-place/control deps, swapped branch order, size-tie flip, and CodeOp."""
        x_np = _randn(51, 8, 12)

        # 1. External VarHolder alive on intermediate vs dropped intermediate
        def holder_trap():
            x = jt.array(x_np)
            jt.sync([x])
            # Case A: mid stays alive in Python while syncing out
            mid = x * 2.0 + 0.5
            out_a = mid * 3.0 - 0.25
            jt.sync([out_a])
            res_mid = mid.numpy()
            res_a = out_a.numpy()
            # Case B: mid not held
            out_b = (x * 2.0 + 0.5) * 3.0 - 0.25
            jt.sync([out_b])
            return [res_mid, res_a, out_b.numpy()]

        _run_parity(holder_trap)

        # 2. In-place / update control dependency
        def inplace_trap():
            x = jt.array(x_np)
            jt.sync([x])
            y = x + 1.0
            x.update(x * 2.0)
            jt.sync([x, y])
            return [x.numpy(), y.numpy()]

        _run_parity(inplace_trap)

        # 3. Swapped branch creation order & branch size-order flip
        def order_and_size_trap():
            a1 = jt.array(_randn(61, 4, 8))
            b1 = jt.array(_randn(62, 16, 8))
            jt.sync([a1, b1])
            p1 = (a1 * 0.5 + 0.1).sum(0)
            q1 = (b1 * 0.7 + 0.2).sum(0)
            o1 = p1 + q1
            jt.sync([o1])
            # Flip sizes AND genuinely reverse branch creation order (q2 before p2)
            a2 = jt.array(_randn(63, 16, 8))
            b2 = jt.array(_randn(64, 4, 8))
            jt.sync([a2, b2])
            q2 = (b2 * 0.7 + 0.2).sum(0)
            p2 = (a2 * 0.5 + 0.1).sum(0)
            o2 = p2 + q2
            jt.sync([o2])
            return [o1.numpy(), o2.numpy()]

        _run_parity(order_and_size_trap)

        # 4. Two distinct custom CodeOps inside structurally identical surrounding graphs
        def code_op_portable():
            x = jt.array(x_np)
            jt.sync([x])
            c1 = jt.code(
                x.shape, x.dtype, [x],
                cpu_src="for (int i=0; i<in0->num; i++) out0_p[i] = in0_p[i] + 1.0f;",
                cuda_src="""
__global__ void _epc_add1(@ARGS_DEF) {
    @PRECALC
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = in0_shape0 * in0_shape1; if (i < n) out0_p[i] = in0_p[i] + 1.0f;
}
int _nb = (in0->num + 63) / 64;
_epc_add1<<<_nb, 64>>>(@ARGS);
""",
            )
            r1 = c1 * 2.0 + 0.5
            jt.sync([r1])
            c2 = jt.code(
                x.shape, x.dtype, [x],
                cpu_src="for (int i=0; i<in0->num; i++) out0_p[i] = in0_p[i] * 3.0f;",
                cuda_src="""
__global__ void _epc_mul3(@ARGS_DEF) {
    @PRECALC
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = in0_shape0 * in0_shape1; if (i < n) out0_p[i] = in0_p[i] * 3.0f;
}
int _nb = (in0->num + 63) / 64;
_epc_mul3<<<_nb, 64>>>(@ARGS);
""",
            )
            r2 = c2 * 2.0 + 0.5
            jt.sync([r2])
            return [r1.numpy(), r2.numpy()]

        _run_parity(code_op_portable)

    def test_bounded_eviction_stress_over_3000_graphs(self, device):
        """Over 3000 distinct dynamic graph topologies must keep cache entries and bytes strictly bounded."""
        plan_cap = 64
        kernel_cap = 128
        jt.core._exec_plan_cache_set_config(1, plan_cap, kernel_cap)
        jt.core._exec_plan_cache_clear()

        x_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        x = jt.array(x_np)
        jt.sync([x])

        # First prime one hot repeated graph (4 runs: quick prefilter -> exact seen -> admit -> hit)
        def run_hot():
            z = x
            for _ in range(5):
                z = (z * 0.5 + 0.25)
            jt.sync([z])
            return z

        for _ in range(4):
            run_hot()
        hits_before_scan = _stats()["plan_hits"]
        self.assertGreaterEqual(hits_before_scan, 1)

        # 3100 distinct one-shot stop_fuse topologies (12-bit patterns).
        # Admission filter must keep one-shot scans from thrashing the hot plan!
        expected = x_np + 12.0 * 0.25
        for pat in range(3100):
            z = x
            for bit in range(12):
                z = z + 0.25
                if (pat >> bit) & 1:
                    z = z.stop_fuse()
            jt.sync([z])
            if pat % 500 == 0 or pat == 3099:
                np.testing.assert_allclose(z.numpy(), expected, rtol=1e-5, atol=1e-5)

        # Verify scan resistance after 3100 stop_fuse one-shot misses!
        hits_after_scan = _stats()["plan_hits"]
        run_hot()
        self.assertEqual(_stats()["plan_hits"], hits_after_scan + 1)

        # P1-2: External-input alias-pattern one-shot scan (1024 distinct bit patterns)
        # sharing identical op counts/types/ranks/flags must NOT admit or evict hot plan!
        y = jt.array(x_np * 0.5)
        jt.sync([y])
        entries_before_alias = _stats()["plan_entries"]
        for pat in range(1024):
            z = (x + y).stop_fuse()
            for bit in range(10):
                z = (z + (x if ((pat >> bit) & 1) else y)).stop_fuse()
            jt.sync([z])
        self.assertEqual(_stats()["plan_entries"], entries_before_alias)
        hits_after_alias = _stats()["plan_hits"]
        run_hot()
        self.assertEqual(_stats()["plan_hits"], hits_after_alias + 1)

        # Now repeat 120 distinct topologies (> plan_cap=64) 4x each to exercise
        # genuine bounded LRU eviction under admission.
        for _rep in range(4):
            for pat in range(120):
                z = x
                for bit in range(12):
                    z = z + 0.25
                    if (pat >> bit) & 1:
                        z = z.stop_fuse()
                jt.sync([z])

        st = _stats()
        self.assertLessEqual(st["plan_entries"], plan_cap)
        self.assertLessEqual(st["seg_kernel_entries"], kernel_cap)
        self.assertLessEqual(st["plan_bytes"], 32 * 1024 * 1024)
        self.assertGreaterEqual(st["plan_misses"], 3000)

    def test_zero_var_op_and_vram_retention(self, device):
        """Cached plans/kernels retain ZERO Var*/Op*/VarHolder* and ZERO extra GPU VRAM."""
        def run_workload(enable_cache, steps=30):
            jt.core._exec_plan_cache_set_config(enable_cache, 512, 2048)
            jt.core._exec_plan_cache_clear()
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            if jt.flags.use_cuda:
                jt.core.reset_device_memory_peak(0)
            x = jt.array(_randn(71, 64, 64))
            jt.sync([x])
            for _ in range(steps):
                z = x
                for _ in range(6):
                    m = z.mean(-1, keepdims=True)
                    z = jt.nn.relu((z - m) * 0.9 + 0.01)
                jt.sync([z])
                del m, z
            del x
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            peak_alloc = jt.core.device_memory_peak(0) if jt.flags.use_cuda else 0
            peak_res = jt.core.device_memory_reserved_peak(0) if jt.flags.use_cuda else 0
            after_used = jt.core.device_memory_used(0) if jt.flags.use_cuda else 0
            after_vars = jt.number_of_lived_vars()
            after_ops = jt.number_of_lived_ops()
            return after_vars, after_ops, after_used, peak_alloc, peak_res

        # Prime any one-time module-level constants (e.g. nn.relu scalar 0)
        run_workload(0, steps=1)
        base_vars = jt.number_of_lived_vars()
        base_ops = jt.number_of_lived_ops()
        base_dev_used = jt.core.device_memory_used(0) if jt.flags.use_cuda else 0

        # Baseline (cache OFF)
        v_off, o_off, u_off, pa_off, pr_off = run_workload(0)
        # Candidate (cache ON — keep cache populated, do NOT clear before checking retention!)
        v_on, o_on, u_on, pa_on, pr_on = run_workload(1)
        st = _stats()
        self.assertGreater(st["plan_entries"], 0)
        self.assertGreater(st["plan_hits"], 20)
        self.assertGreater(st["seg_kernel_inline_hits"], 0)

        # ZERO Var/Op retention even while cache remains full!
        self.assertEqual(v_on, base_vars)
        self.assertEqual(o_on, base_ops)
        self.assertEqual(v_on, v_off)
        self.assertEqual(o_on, o_off)

        if jt.flags.use_cuda:
            self.assertEqual(u_on, base_dev_used)
            self.assertEqual(u_on, u_off)
            self.assertLessEqual(pa_on, pa_off)
            self.assertLessEqual(pr_on, pr_off)

    def test_exception_safety_and_multithread_concurrency(self, device):
        """Exceptions leave cache consistent; concurrent threads hit & evict safely."""
        # 1. Exception safety on both CPU (int div by zero) and CUDA (invalid reshape / bad custom op)
        if not jt.flags.use_cuda:
            a = jt.array([10, 20, 30], dtype="int32")
            z = jt.array([2, 0, 5], dtype="int32")
            jt.sync([a, z])
            with self.assertRaises(RuntimeError):
                bad = a // z
                jt.sync([bad])
            nz = jt.array([2, 4, 5], dtype="int32")
            jt.sync([nz])
            good = a // nz
            jt.sync([good])
            np.testing.assert_array_equal(good.numpy(), np.array([5, 5, 6], dtype="int32"))
        else:
            a = jt.array(_randn(77, 4, 6))
            jt.sync([a])
            # Prime a valid cached CUDA plan first
            for _ in range(4):
                ok = jt.nn.relu(a * 0.5 + 0.25)
                jt.sync([ok])
            # Trigger an execution-time runtime error inside a CUDA graph
            with self.assertRaises(RuntimeError):
                bad = jt.code(
                    a.shape, a.dtype, [a],
                    cuda_src="USER_ERROR << \"intentional_cuda_cache_exception\";",
                )
                jt.sync([bad])
            # Cache must remain consistent and immediately serve subsequent valid runs
            hits_before = _stats()["plan_hits"]
            ok2 = jt.nn.relu(a * 0.5 + 0.25)
            jt.sync([ok2])
            self.assertGreater(_stats()["plan_hits"], hits_before)
            np.testing.assert_allclose(ok2.numpy(), np.maximum(a.numpy() * 0.5 + 0.25, 0.0), rtol=1e-5, atol=1e-5)

        # 2. Multi-threaded concurrency on shared cache (identical + dynamic graphs)
        # Pre-warm kernels on main thread before spawning worker threads
        w_np = _randn(81, 8, 16)
        w = jt.array(w_np)
        jt.sync([w])
        warm = jt.nn.relu((w - w.mean(-1, keepdims=True)) * 0.9 + 0.01)
        jt.sync([warm])
        expected = warm.numpy()

        jt.core._exec_plan_cache_set_config(1, 32, 64)
        jt.core._exec_plan_cache_clear()
        errors = []

        def worker(tid):
            try:
                use_cuda_flag = jt.flags.use_cuda
                with jt.flag_scope(use_cuda=use_cuda_flag):
                    x_loc = jt.array(w_np)
                    jt.sync([x_loc])
                    for it in range(25):
                        # Mix shared repeated graph and thread-varying dynamic graph
                        out = jt.nn.relu((x_loc - x_loc.mean(-1, keepdims=True)) * 0.9 + 0.01)
                        jt.sync([out])
                        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)

                        z = x_loc
                        pat = (tid * 31 + it) & 15
                        for b in range(4):
                            z = z + 0.25
                            if (pat >> b) & 1:
                                z = z.stop_fuse()
                        jt.sync([z])
                        np.testing.assert_allclose(z.numpy(), w_np + 1.0, rtol=1e-5, atol=1e-5)
            except BaseException as exc:
                errors.append((tid, exc))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Concurrent thread failures: {errors}")
        st = _stats()
        self.assertLessEqual(st["plan_entries"], 32)
        self.assertLessEqual(st["seg_kernel_entries"], 64)



    def test_auto_jit_tier_no_stale_context_poisoning(self, device):
        """P0-1: Under jit_tier='auto', Tier-0 execution must never publish prior segment's FusedOpContext."""
        x_np = np.linspace(0.1, 1.9, 32, dtype="float32").reshape(4, 8)
        expected = np.cos(np.cos(np.sin(np.sin(x_np))))

        with jt.flag_scope(jit_tier="1"):
            x = jt.array(x_np)
            jt.sync([x])
            # Warm only the sin(sin(x)) segment in Tier-1
            a = jt.sin(jt.sin(x)).stop_fuse()
            jt.sync([a])

        with jt.flag_scope(jit_tier="auto"):
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            jt.core._exec_plan_cache_clear()
            for step in range(5):
                y = jt.cos(jt.cos(jt.sin(jt.sin(x)).stop_fuse()))
                jt.sync([y])
                np.testing.assert_allclose(
                    y.numpy(), expected, rtol=1e-5, atol=1e-5,
                    err_msg=f"stale context poisoning at jit_tier=auto step {step}",
                )

    def test_capacity_shrink_code_off_guard_and_inline_byte_accounting(self, device):
        """P1-1, P1-2, P2-2: Lowering caps trims immediately, cache-off disables CodeOp skip, inline bytes accounted."""
        x_np = _randn(91, 8, 8)
        x = jt.array(x_np)
        jt.sync([x])

        # P2-2: CodeOp fast skip MUST stay 0 when exec_plan_cache_enable == 0
        jt.core._exec_plan_cache_set_config(0, 512, 2048)
        jt.core._exec_plan_cache_clear()
        handle = jt.compile_code(
            cpu_src="for (int i=0; i<in0->num; i++) out0_p[i] = in0_p[i] + 3.0f;",
            cuda_src="""
__global__ void _epc_p22(@ARGS_DEF) {
    @PRECALC
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = in0_shape0 * in0_shape1; if (i < n) out0_p[i] = in0_p[i] + 3.0f;
}
int _nb = (in0->num + 63) / 64;
_epc_p22<<<_nb, 64>>>(@ARGS);
""",
        )
        for _ in range(4):
            c = handle(x.shape, x.dtype, [x])
            jt.sync([c])
            np.testing.assert_allclose(c.numpy(), x_np + 3.0, rtol=1e-5, atol=1e-5)
        self.assertEqual(_stats()["code_fast_skips"], 0)

        # P1-2: Populate multiple distinct plans & kernels, then shrink cap to 1 -> must trim immediately!
        jt.core._exec_plan_cache_set_config(1, 64, 128)
        jt.core._exec_plan_cache_clear()
        for pat in range(12):
            for _rep in range(4):
                z = x
                for bit in range(5):
                    z = z + 0.1
                    if (pat >> bit) & 1:
                        z = z.stop_fuse()
                jt.sync([z])
        st_before = _stats()
        self.assertGreater(st_before["plan_entries"], 1)
        self.assertGreater(st_before["seg_kernel_entries"], 0)
        jt.core._exec_plan_cache_set_config(1, 1, 1)
        st_after = _stats()
        self.assertLessEqual(st_after["plan_entries"], 1)
        self.assertLessEqual(st_after["seg_kernel_entries"], 1)

        # P2-1: Verify inline CachedSegmentKernel population visibly increases plan_bytes
        jt.core._exec_plan_cache_set_config(1, 512, 16)
        jt.core._exec_plan_cache_clear()
        with jt.flag_scope(jit_tier="0"):
            for _rep in range(3):
                z = x
                for _s in range(24):
                    z = (z * 0.99 + 0.01).stop_fuse()
                jt.sync([z])
        bytes_tier0 = _stats()["plan_bytes"]
        self.assertGreater(bytes_tier0, 0)
        with jt.flag_scope(jit_tier="1"):
            z = x
            for _s in range(24):
                z = (z * 0.99 + 0.01).stop_fuse()
            jt.sync([z])
        bytes_tier1 = _stats()["plan_bytes"]
        self.assertGreater(bytes_tier1, bytes_tier0)

        # P1-3: Exact boundary-crossing 32 MiB byte-cap stress (256x296 + 355 stopped unary
        # jt.sin plans varying fuse_op_limit) exercises the 256->512 vector-capacity growth
        # right at the 32 MiB boundary and must never exceed 33,554,432 bytes!
        if not jt.flags.use_cuda:
            jt.core._exec_plan_cache_set_config(1, 512, 16)
            jt.core._exec_plan_cache_clear()
            with jt.flag_scope(jit_tier="0"):
                for p_idx in range(260):
                    n_segs = 296 if p_idx < 256 else 355
                    with jt.flag_scope(fuse_op_limit=4 + p_idx):
                        for _rep in range(3):
                            z = x
                            for _s in range(n_segs):
                                z = jt.sin(z).stop_fuse()
                            jt.sync([z])
                    st_b = _stats()
                    if p_idx == 255:
                        self.assertEqual(st_b["plan_entries"], 256)
                    self.assertLessEqual(
                        st_b["plan_bytes"], 32 * 1024 * 1024,
                        f"plan_bytes {st_b['plan_bytes']} exceeded 32 MiB at p_idx={p_idx}",
                    )


instantiate_device_type_tests(TestStructuredExecPlanCache, globals())


if __name__ == "__main__":
    unittest.main()
