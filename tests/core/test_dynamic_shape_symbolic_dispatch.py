# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for Track 2A: dynamic shape symbolics, JIT dedup,
shape-invariant ExecPlanCache reuse, and deferred dynamic-shape submission.
"""

import gc
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor import nn
from _helpers import capability as _dsym_capability
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


def _dsym_rng_array(seed, *shape, dtype="float32"):
    return np.random.default_rng(seed).standard_normal(shape).astype(dtype)


def _dsym_list_jit_so():
    d = os.path.join(jt.flags.cache_path, "jit")
    if not os.path.isdir(d):
        return set()
    return {f for f in os.listdir(d) if f.endswith(".so")}


def _dsym_plan_stats():
    s = jt.core._exec_plan_cache_stats()
    return {
        "hits": s[0],
        "misses": s[1],
        "bypasses": s[2],
        "entries": s[3],
        "seg_wire_hits": s[5],
        "seg_k_inline_hits": s[6],
    }


def _dsym_require_cuda():
    if not _dsym_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")


def _dsym_rope_step(x, cos, sin):
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return jt.concat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class TestDynamicShapeSymbolicDispatch(JittorTestCase):
    def setUp(self):
        super().setUp()
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()

    def tearDown(self):
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
        gc.collect()
        super().tearDown()

    def test_unit_vs_nonunit_broadcast_stride_pattern_soundness(self, device):
        """Sweeping B=1 -> B=2 -> B=4 must never mis-broadcast (B,1,S,D) vs (1,1,S,D)."""
        rng = np.random.default_rng(20261222)
        for B, S in [(1, 16), (2, 16), (1, 31), (4, 24), (2, 32), (1, 1), (0, 16)]:
            q_np = rng.standard_normal((B, 4, S, 16)).astype("float32")
            # Shared-across-batch broadcast: (1, 1, S, 16) -> (B, 4, S, 16)
            cos_shared_np = rng.standard_normal((1, 1, S, 16)).astype("float32")
            # Batch-varying broadcast: (B, 1, S, 16) -> (B, 4, S, 16)
            cos_batched_np = rng.standard_normal((B, 1, S, 16)).astype("float32")
            q = jt.array(q_np)
            cs = jt.array(cos_shared_np)
            cb = jt.array(cos_batched_np)
            jt.sync([q, cs, cb])

            out_shared = q * cs + cs
            out_batched = q * cb + cb
            jt.sync([out_shared, out_batched])
            np.testing.assert_allclose(out_shared.numpy(), q_np * cos_shared_np + cos_shared_np, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out_batched.numpy(), q_np * cos_batched_np + cos_batched_np, rtol=1e-5, atol=1e-5)

            # Non-contiguous strided slice view
            if S >= 4 and B >= 1:
                sv = q[:, :, ::2, :]
                out_sv = sv * 1.5 + 0.25
                jt.sync([out_sv])
                np.testing.assert_allclose(out_sv.numpy(), q_np[:, :, ::2, :] * 1.5 + 0.25, rtol=1e-5, atol=1e-5)

    def test_fuse_transpose_index_and_autograd_parity(self, device):
        """TransposeOp (default storage_view=1) & FuseTransposeOp (tsv=0) + IndexOp + autograd parity."""
        rng = np.random.default_rng(101)
        for tsv in (1, 0):
            with jt.flag_scope(transpose_storage_view=tsv):
                # 4D attention QKV transpose (B, S, H, D) -> (B, H, S, D), including B=1, B=2, prime S, empty S=0
                for B, S in [(1, 16), (1, 31), (2, 16), (2, 32), (3, 7), (1, 1), (1, 0)]:
                    x_np = rng.standard_normal((B, S, 4, 16)).astype("float32")
                    w_np = rng.standard_normal((B, 4, S, 16)).astype("float32")
                    x = jt.array(x_np)
                    w = jt.array(w_np)
                    y = x.transpose(0, 2, 1, 3) * 1.25 + 0.5
                    loss = (y * w).sum()
                    dx = jt.grad(loss, x)
                    jt.sync([y, dx])
                    ref_y = x_np.transpose(0, 2, 1, 3) * 1.25 + 0.5
                    ref_dx = (w_np * 1.25).transpose(0, 2, 1, 3)
                    np.testing.assert_allclose(y.numpy(), ref_y, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(dx.numpy(), ref_dx, rtol=1e-4, atol=1e-4)

                # 5D-8D high-rank transposes (exercises max_parallel_depth=5..8)
                for sh, perm in [
                    ((1, 2, 3, 4, 8), (0, 3, 1, 4, 2)),
                    ((1, 2, 2, 3, 2, 4), (0, 4, 2, 5, 1, 3)),
                    ((1, 2, 2, 1, 2, 3, 2), (0, 5, 2, 6, 1, 3, 4)),
                    ((1, 2, 1, 2, 1, 2, 2, 3), (0, 7, 1, 5, 3, 6, 2, 4)),
                ]:
                    xh_np = rng.standard_normal(sh).astype("float32")
                    xh = jt.array(xh_np)
                    yh = (xh.transpose(*perm) + 1.0).contiguous()
                    jt.sync([yh])
                    np.testing.assert_allclose(yh.numpy(), xh_np.transpose(*perm) + 1.0, rtol=1e-5, atol=1e-5)

                # Permutation changes on the same shape, zero-stride broadcast input, and mixed direct+transposed consumers
                xm_np = rng.standard_normal((2, 4, 4, 5)).astype("float32")
                xm = jt.array(xm_np)
                jt.sync([xm])
                for perm in ((0, 2, 1, 3), (0, 1, 2, 3), (0, 2, 1, 3)):
                    ym = xm.transpose(*perm) * 2.0 - 0.5
                    jt.sync([ym])
                    np.testing.assert_allclose(ym.numpy(), xm_np.transpose(*perm) * 2.0 - 0.5, rtol=1e-5, atol=1e-5)
                ym_other = xm.transpose(3, 2, 1, 0) * 2.0 - 0.5
                jt.sync([ym_other])
                np.testing.assert_allclose(ym_other.numpy(), xm_np.transpose(3, 2, 1, 0) * 2.0 - 0.5, rtol=1e-5, atol=1e-5)

                # P1-5: Two distinct non-identity permutations on equal-sized dimensions in BOTH orders
                for order_3d in ([(1, 0, 2), (2, 1, 0)], [(2, 1, 0), (1, 0, 2)]):
                    eq3_np = rng.standard_normal((4, 4, 4)).astype("float32")
                    eq3 = jt.array(eq3_np)
                    jt.sync([eq3])
                    for perm in order_3d:
                        out_p = eq3.transpose(*perm) * 1.75 - 0.25
                        jt.sync([out_p])
                        np.testing.assert_allclose(out_p.numpy(), eq3_np.transpose(*perm) * 1.75 - 0.25, rtol=1e-5, atol=1e-5)

                for order_4d in ([(0, 2, 1, 3), (0, 3, 2, 1)], [(0, 3, 2, 1), (0, 2, 1, 3)]):
                    eq4_np = rng.standard_normal((3, 3, 3, 3)).astype("float32")
                    eq4 = jt.array(eq4_np)
                    jt.sync([eq4])
                    for perm in order_4d:
                        out_p = eq4.transpose(*perm) * 1.25 + 0.5
                        jt.sync([out_p])
                        np.testing.assert_allclose(out_p.numpy(), eq4_np.transpose(*perm) * 1.25 + 0.5, rtol=1e-5, atol=1e-5)

                # Zero-stride broadcast input into transpose
                zb_np = rng.standard_normal((1, 4, 1, 5)).astype("float32")
                zb = jt.array(zb_np).broadcast((2, 4, 3, 5))
                yzb = zb.transpose(0, 2, 1, 3) * 1.5 + 0.25
                jt.sync([yzb])
                ref_zb = np.broadcast_to(zb_np, (2, 4, 3, 5)).transpose(0, 2, 1, 3) * 1.5 + 0.25
                np.testing.assert_allclose(yzb.numpy(), ref_zb, rtol=1e-5, atol=1e-5)

                # Mixed direct AND transposed consumers of the same tensor
                ymix = xm + xm.transpose(0, 2, 1, 3) * 0.5
                jt.sync([ymix])
                np.testing.assert_allclose(ymix.numpy(), xm_np + xm_np.transpose(0, 2, 1, 3) * 0.5, rtol=1e-5, atol=1e-5)

        # IndexOp (arange & multi-axis index) across edge sizes
        for S in (0, 1, 7, 16, 31, 64, 129):
            ar = jt.arange(S)
            jt.sync([ar])
            np.testing.assert_array_equal(ar.numpy(), np.arange(S))
        idx2 = jt.index((3, 5), 1, dtype="int32") + jt.index((3, 5), 0, dtype="int32") * 10
        jt.sync([idx2])
        expected_idx2 = np.arange(5, dtype=np.int32)[None, :] + np.arange(3, dtype=np.int32)[:, None] * 10
        np.testing.assert_array_equal(idx2.numpy(), expected_idx2)

    def test_full_reduce_and_spatial_mean_parity_and_autograd(self, device):
        """Full sum/mean and 4D spatial mean across varying shapes, dtypes, and backward."""
        rng = np.random.default_rng(202)
        for B, S in [(1, 16), (1, 31), (2, 24), (2, 64), (3, 17)]:
            x_np = rng.standard_normal((B, S, 64)).astype("float32")
            x = jt.array(x_np)
            m = (x * x).mean()
            s = (x + 0.5).sum()
            dm = jt.grad(m, x)
            jt.sync([m, s, dm])
            np.testing.assert_allclose(m.numpy(), np.mean(x_np * x_np), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(s.numpy(), np.sum(x_np + 0.5), rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(dm.numpy(), 2.0 * x_np / x_np.size, rtol=1e-4, atol=1e-4)

        # Second derivative through mean()
        x2_np = rng.standard_normal((2, 16, 32)).astype("float32")
        x2 = jt.array(x2_np)
        loss = (x2 * x2 * x2).mean()
        g1 = jt.grad(loss, x2)
        g2 = jt.grad((g1 * x2).sum(), x2)
        jt.sync([g2])
        ref_g2 = 9.0 * (x2_np ** 2) / x2_np.size
        np.testing.assert_allclose(g2.numpy(), ref_g2, rtol=1e-4, atol=1e-4)

        # 4D spatial mean (N, C, H, W) -> (N, C) across varying spatial dimensions
        # Run under no_grad so gradient-free spatial_mean_cuda fast path is eligible on CUDA.
        with jt.no_grad():
            for shape in [(2, 16, 8, 8), (2, 16, 7, 9), (4, 32, 16, 16), (1, 8, 1, 1)]:
                a_np = rng.standard_normal(shape).astype("float32")
                a = jt.array(a_np).stop_grad()
                sm = a.mean(dims=(2, 3))
                jt.sync([sm])
                np.testing.assert_allclose(sm.numpy(), a_np.mean(axis=(2, 3)), rtol=1e-4, atol=1e-4)

    def test_exec_plan_cache_polymorphic_shape_invariance(self, device):
        """ExecPlanCache hits across varying (B, S) including S == head_dim collisions."""
        rng = np.random.default_rng(303)
        w1 = jt.array(rng.standard_normal((64, 64)).astype("float32")).stop_grad()
        w2 = jt.array(rng.standard_normal((64, 64)).astype("float32")).stop_grad()
        cos_tbl = jt.array(rng.standard_normal((1, 1, 256, 8)).astype("float32")).stop_grad()
        sin_tbl = jt.array(rng.standard_normal((1, 1, 256, 8)).astype("float32")).stop_grad()
        jt.sync([w1, w2, cos_tbl, sin_tbl])

        def run_block(x):
            B, S, C = x.shape
            rms = jt.sqrt((x * x).mean(dim=-1, keepdims=True) + 1e-6)
            h = x / rms
            q = jt.matmul(h, w1).reshape(B, S, 4, 16).transpose(0, 2, 1, 3)
            k = jt.matmul(h, w2).reshape(B, S, 4, 16).transpose(0, 2, 1, 3)
            q = _dsym_rope_step(q, cos_tbl[:, :, :S, :], sin_tbl[:, :, :S, :])
            k = _dsym_rope_step(k, cos_tbl[:, :, :S, :], sin_tbl[:, :, :S, :])
            scores = jt.matmul(q, k.transpose(0, 1, 3, 2)) * 0.25
            idx = jt.arange(S)
            causal = idx.reshape(1, 1, S, 1) >= idx.reshape(1, 1, 1, S)
            scores = jt.where(causal, scores, jt.array(-1e9, dtype="float32"))
            attn = nn.softmax(scores, dim=-1)
            out = jt.matmul(attn, k).transpose(0, 2, 1, 3).reshape(B, S, C)
            return x + out

        # Deliberately include S=8,12,16 (<= kTinyVarNumel=16), S=31 (prime),
        # S=16 (head_dim), S=64 (C), S=128 (2*C), and B=2
        shapes = [
            (1, 8), (1, 12), (1, 16), (1, 24), (1, 31), (1, 32), (1, 48), (1, 64),
            (1, 96), (1, 128), (1, 160), (2, 16), (2, 32), (2, 64), (2, 96),
        ]
        xs = [jt.array(rng.standard_normal((B, S, 64)).astype("float32")).stop_grad() for B, S in shapes]
        jt.sync(xs)

        # Reference with cache OFF
        jt.core._exec_plan_cache_set_config(0, 512, 2048)
        refs = []
        with jt.no_grad():
            for x in xs:
                y = run_block(x)
                y.sync()
                refs.append(y.numpy())

        # Run 4 sweeps with cache ON (ExecPlanCache uses 3-stage scan-resistant admission:
        # quick prefilter -> exact seen -> admit -> warm hit).
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
        with jt.no_grad():
            for _pass in range(3):
                for x, ref in zip(xs, refs):
                    y = run_block(x)
                    y.sync()
                    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)
            st0 = _dsym_plan_stats()
            for x, ref in zip(xs, refs):
                y = run_block(x)
                y.sync()
                np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)
            st1 = _dsym_plan_stats()

        warm_hits = st1["hits"] - st0["hits"]
        warm_misses = st1["misses"] - st0["misses"]
        self.assertEqual(warm_hits, len(shapes))
        self.assertEqual(warm_misses, 0)
        # S=8,12,16,24,31 collapse into 1 entry (no kTinyVarNumel split!); remaining splits are
        # strictly the 16KB L2-terminal-scheduling boundaries + B=1 vs B=2 broadcast rank.
        self.assertLessEqual(st1["entries"], 7)

        # Tiny-sibling-edge soundness: two elementwise consumers sharing a 4-elem vs 20-elem var
        jt.core._exec_plan_cache_clear()
        for n in (1, 4, 16, 20):
            v_np = rng.standard_normal((n,)).astype("float32")
            jt.core._exec_plan_cache_set_config(0, 512, 2048)
            v = jt.array(v_np).stop_grad()
            v.sync()
            a0 = (v * 2.0 + 1.0).stop_fuse()
            b0 = (v * 3.0 - 0.5).stop_fuse()
            r0 = a0 + b0
            r0.sync()
            ref_ts = r0.numpy()
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            for _ in range(4):
                v2 = jt.array(v_np).stop_grad()
                v2.sync()
                a1 = (v2 * 2.0 + 1.0).stop_fuse()
                b1 = (v2 * 3.0 - 0.5).stop_fuse()
                r1 = a1 + b1
                r1.sync()
                np.testing.assert_allclose(r1.numpy(), ref_ts, rtol=1e-5, atol=1e-5)

        # Alternating _force_fuse consumer shape agreement vs disagreement in BOTH orders:
        # same graph topology, differing ONLY in whether two consumers of a constant agree on shape.
        # Pre-materialize inputs BEFORE clearing cache so ArrayOp syncs never pollute plan stats.
        ff_inputs = {}
        for same_shape in (True, False):
            sh_a = (8, 8)
            sh_b = (8, 8) if same_shape else (4, 16)
            a_np = rng.standard_normal(sh_a).astype("float32")
            b_np = rng.standard_normal(sh_b).astype("float32")
            a = jt.array(a_np).stop_grad()
            b = jt.array(b_np).stop_grad()
            jt.sync([a, b])
            ff_inputs[same_shape] = (a, b, a_np + 1.25, b_np * 1.25)

        def run_force_fuse_case(same_shape):
            a, b, ra, rb = ff_inputs[same_shape]
            c = jt.array(1.25, dtype="float32")  # scalar constant with _force_fuse
            oa = (a + c).stop_fuse()
            ob = (b * c).stop_fuse()
            jt.sync([oa, ob])
            return oa.numpy(), ob.numpy(), ra, rb

        for order in ([True, False], [False, True]):
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            jt.core._exec_plan_cache_clear()
            for idx, flag in enumerate(order):
                # idx==0: quick-filter miss (0) -> exact seen (1) -> admit (2) -> hit (3).
                # idx==1 shares quick_hash with idx==0's bloom filter, so exact seen (0) -> admit (1) -> hit (2,3).
                admit_misses = 3 if idx == 0 else 2
                for it in range(4):
                    s0 = _dsym_plan_stats()
                    oa, ob, ra, rb = run_force_fuse_case(flag)
                    s1 = _dsym_plan_stats()
                    np.testing.assert_allclose(oa, ra, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(ob, rb, rtol=1e-5, atol=1e-5)
                    if it < admit_misses:
                        self.assertEqual(s1["hits"] - s0["hits"], 0)
                        self.assertEqual(s1["misses"] - s0["misses"], 1)
                    else:
                        self.assertEqual(s1["hits"] - s0["hits"], 1)
                        self.assertEqual(s1["misses"] - s0["misses"], 0)
                self.assertEqual(_dsym_plan_stats()["entries"], idx + 1)
            # Switching back to order[0] must hit its own cached entry with 0 misses
            s0 = _dsym_plan_stats()
            oa, ob, ra, rb = run_force_fuse_case(order[0])
            s1 = _dsym_plan_stats()
            np.testing.assert_allclose(oa, ra, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(ob, rb, rtol=1e-5, atol=1e-5)
            self.assertEqual(s1["hits"] - s0["hits"], 1)
            self.assertEqual(s1["misses"] - s0["misses"], 0)
            self.assertEqual(s1["entries"], 2)

        # Alternating equal vs unequal reduction-loop shapes inside a reduce-feeding component
        # with IDENTICAL graph topology, op count, and quick_hash (tests Stage 3c localized
        # shape_class in BOTH orders, comparing against cache OFF).
        # Use a 1-element source `rl_s` so BroadcastToOp stays OpType::broadcast (not a
        # storage-view OpType::other) and unites `b1`/`h` with `b2`/`aux` in one component.
        rl_s = jt.array(rng.standard_normal((1,)).astype("float32")).stop_grad()
        rl_a = jt.array(rng.standard_normal((8, 16)).astype("float32")).stop_grad()
        rl_w = jt.array(rng.standard_normal((16, 8)).astype("float32")).stop_grad()
        jt.sync([rl_s, rl_a, rl_w])

        def run_reduce_loop_case(equal_shape, cache_on):
            jt.core._exec_plan_cache_set_config(1 if cache_on else 0, 512, 2048)
            u = rl_s + 0.1
            b1 = u.broadcast((8, 16))
            b2 = u.broadcast((8, 16) if equal_shape else (4, 16))
            h = (b1 * 0.5 + rl_a) * 1.2
            aux = b2 * 0.3
            mm = jt.matmul(h, rl_w)
            red = h.sum(dim=0)
            jt.sync([mm, red, aux])
            return mm.numpy(), red.numpy(), aux.numpy()

        rl_refs = {eq: run_reduce_loop_case(eq, cache_on=False) for eq in (True, False)}
        for order in ([True, False], [False, True]):
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            jt.core._exec_plan_cache_clear()
            for idx, eq in enumerate(order):
                ref_mm, ref_red, ref_aux = rl_refs[eq]
                # idx==0: quick-filter miss (0) -> exact seen (1) -> admit (2) -> hit (3).
                # idx==1 shares quick_hash with idx==0's bloom filter, so exact seen (0) -> admit (1) -> hit (2,3).
                admit_misses = 3 if idx == 0 else 2
                for it in range(4):
                    s0 = _dsym_plan_stats()
                    got_mm, got_red, got_aux = run_reduce_loop_case(eq, cache_on=True)
                    s1 = _dsym_plan_stats()
                    np.testing.assert_allclose(got_mm, ref_mm, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(got_red, ref_red, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(got_aux, ref_aux, rtol=1e-4, atol=1e-4)
                    if it < admit_misses:
                        self.assertEqual(s1["hits"] - s0["hits"], 0)
                        self.assertEqual(s1["misses"] - s0["misses"], 1)
                    else:
                        self.assertEqual(s1["hits"] - s0["hits"], 1)
                        self.assertEqual(s1["misses"] - s0["misses"], 0)
                self.assertEqual(_dsym_plan_stats()["entries"], idx + 1)
            # Switching back to order[0] hits with 0 misses
            s0 = _dsym_plan_stats()
            got_mm, got_red, got_aux = run_reduce_loop_case(order[0], cache_on=True)
            s1 = _dsym_plan_stats()
            np.testing.assert_allclose(got_mm, rl_refs[order[0]][0], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(got_red, rl_refs[order[0]][1], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(got_aux, rl_refs[order[0]][2], rtol=1e-4, atol=1e-4)
            self.assertEqual(s1["hits"] - s0["hits"], 1)
            self.assertEqual(s1["misses"] - s0["misses"], 0)
            self.assertEqual(s1["entries"], 2)

    def test_deferred_dynamic_shape_zero_premature_sync_and_wavefront(self, device):
        """where/bool-mask/nonzero/two-stage/wavefront stay lazy until observation."""
        with jt.flag_scope(lazy_execution=1):
            rng = np.random.default_rng(404)
            x_np = rng.standard_normal(256).astype("float32")
            m2d_np = (rng.standard_normal((16, 16)) > 0.3).astype("bool")
            m3d_np = (rng.standard_normal((4, 5, 6)) > 0.4).astype("bool")
            x = jt.array(x_np)
            m2d = jt.array(m2d_np)
            m3d = jt.array(m3d_np)
            jt.sync([x, m2d, m3d])

            # 1. Single-stage boolean mask chain: 0 execs before .item()
            e0 = int(jt.flags.exec_called)
            mask = x > 0.2
            sel = x[mask]
            assert sel.ndim == 1
            assert any(s < 0 for s in sel.uncertain_shape)
            out = (sel * 2.0 + 1.0).sum()
            e_before_obs = int(jt.flags.exec_called)
            self.assertEqual(e_before_obs - e0, 0, "Boolean mask chain synced prematurely")
            val = float(out.item())
            ref = float((x_np[x_np > 0.2] * 2.0 + 1.0).sum())
            np.testing.assert_allclose(val, ref, rtol=1e-4, atol=1e-4)

            # 2. 2D & 3D nonzero: 0 execs before observation, exact coordinates
            e0 = int(jt.flags.exec_called)
            nz2 = jt.nonzero(m2d)
            nz3 = jt.nonzero(m3d)
            self.assertEqual(int(jt.flags.exec_called) - e0, 0, "nonzero synced prematurely")
            self.assertEqual(nz2.ndim, 2)
            self.assertEqual(nz3.ndim, 2)
            np.testing.assert_array_equal(nz2.numpy(), np.argwhere(m2d_np))
            np.testing.assert_array_equal(nz3.numpy(), np.argwhere(m3d_np))

            # 3. Two-stage dependent dynamic filter: 0 execs until .item()
            e0 = int(jt.flags.exec_called)
            s1 = x[x > -0.2]
            s2 = s1[s1 > 0.5]
            s2_res = (s2.unsqueeze(1).reshape((-1,)) * 3.0).sum()
            self.assertEqual(int(jt.flags.exec_called) - e0, 0, "Two-stage dynamic filter synced prematurely")
            ref2 = float((x_np[(x_np > -0.2) & (x_np > 0.5)] * 3.0).sum())
            np.testing.assert_allclose(float(s2_res.item()), ref2, rtol=1e-4, atol=1e-4)

            # 4. Wavefront batching across 4 independent dynamic branches:
            #    all 4 WhereOps resolve in 1 frontier wave + 1 final reduction sync = 2 execs total!
            xs_np = [rng.standard_normal(128).astype("float32") for _ in range(4)]
            xs_jt = [jt.array(a) for a in xs_np]
            jt.sync(xs_jt)
            e0 = int(jt.flags.exec_called)
            parts = [t[t > 0.1].sum() for t in xs_jt]
            total = parts[0] + parts[1] + parts[2] + parts[3]
            self.assertEqual(int(jt.flags.exec_called) - e0, 0, "Wavefront graph construction synced prematurely")
            got_total = float(total.item())
            e_after = int(jt.flags.exec_called)
            ref_total = float(sum(a[a > 0.1].sum() for a in xs_np))
            np.testing.assert_allclose(got_total, ref_total, rtol=1e-4, atol=1e-4)
            self.assertLessEqual(e_after - e0, 2, f"Expected <=2 wavefront execs for 4 branches, got {e_after - e0}")

            # 5. Edge cases: empty mask (0 matches), single-element .item(), int indexing x[mask][0],
            #    and lazy dynamic+dynamic binary add.
            empty_sel = x[x > 100.0]
            self.assertEqual(tuple(empty_sel.shape), (0,))
            self.assertEqual(empty_sel.numel(), 0)
            self.assertEqual(empty_sel.nbytes, 0)
            self.assertEqual(empty_sel.numpy().shape, (0,))

            one_np = np.array([1.0, 5.0, 2.0, 3.0], dtype="float32")
            one_jt = jt.array(one_np)
            jt.sync([one_jt])
            single_sel = one_jt[one_jt > 4.0]
            np.testing.assert_allclose(float(single_sel.item()), 5.0, rtol=1e-5, atol=1e-5)

            first_elem = one_jt[one_jt > 1.5][0]
            np.testing.assert_allclose(float(first_elem.item()), 5.0, rtol=1e-5, atol=1e-5)

            # Dynamic + dynamic with different upper bounds resolving to same concrete size
            a_np = np.array([1.0, -2.0, 3.0, -4.0], dtype="float32")
            b_np = np.array([10.0, 20.0, -1.0, -2.0, -3.0, -4.0], dtype="float32")
            a_jt = jt.array(a_np)
            b_jt = jt.array(b_np)
            jt.sync([a_jt, b_jt])
            e0 = int(jt.flags.exec_called)
            dyn_sum = a_jt[a_jt > 0] + b_jt[b_jt > 0]
            self.assertEqual(int(jt.flags.exec_called) - e0, 0)
            np.testing.assert_allclose(dyn_sum.numpy(), np.array([11.0, 23.0], dtype="float32"))

            # 6. Early upstream dynamic resolution must still re-infer downstream consumers
            #    (e.g. up.shape resolves `up` before `down = up * 3 - 0.5` or `nz.to("cpu")`).
            up = x[x > 0.1]
            down = up * 3.0 - 0.5
            up_sh = tuple(up.shape)
            down.sync()
            exp_up = x_np[x_np > 0.1]
            self.assertEqual(up_sh, exp_up.shape)
            self.assertEqual(tuple(down.shape), exp_up.shape)
            np.testing.assert_allclose(down.numpy(), exp_up * 3.0 - 0.5, rtol=1e-5, atol=1e-5)

            if jt.flags.use_cuda:
                # Cross-device host copy of deferred nonzero + CPU-placed nonzero under use_cuda=1
                nz_gpu = jt.nonzero(m2d)
                nz_host = nz_gpu.to("cpu")
                self.assertEqual(tuple(nz_gpu.shape), np.argwhere(m2d_np).shape)
                np.testing.assert_array_equal(nz_host.numpy(), np.argwhere(m2d_np))
                m2d_cpu = jt.array(m2d_np).to("cpu")
                m2d_cpu.sync()
                nz_cpu = jt.nonzero(m2d_cpu)
                np.testing.assert_array_equal(nz_cpu.numpy(), np.argwhere(m2d_np))

            # 7. Autograd backward through deferred boolean mask selection
            xg = jt.array(x_np)
            jt.sync([xg])
            e0 = int(jt.flags.exec_called)
            loss_g = (xg[xg > 0.0] ** 2).sum()
            dxg = jt.grad(loss_g, xg)
            self.assertEqual(int(jt.flags.exec_called) - e0, 0)
            jt.sync([dxg])
            ref_dxg = np.where(x_np > 0.0, 2.0 * x_np, 0.0).astype("float32")
            np.testing.assert_allclose(dxg.numpy(), ref_dxg, rtol=1e-4, atol=1e-4)

            # 8. Backward BEFORE forward observation on deferred dynamic graph
            xg2 = jt.array(x_np)
            jt.sync([xg2])
            yg2 = xg2[xg2 > 0.0]
            loss_g2 = (yg2 * 2.0).sum()
            dxg2 = jt.grad(loss_g2, xg2)
            dxg2.sync()
            loss_g2.sync()
            np.testing.assert_allclose(dxg2.numpy(), np.where(x_np > 0.0, 2.0, 0.0).astype("float32"), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(float(loss_g2.item()), float((x_np[x_np > 0.0] * 2.0).sum()), rtol=1e-4, atol=1e-4)

    def test_deferred_dynamic_mean_grad(self, device):
        """Deferred mean() backward (FP32, FP64, partial-axis, 2nd derivative) with 0 premature syncs."""
        with jt.flag_scope(lazy_execution=1):
            for dt in ("float32", "float64"):
                xm_np = np.array([1.0, -2.0, 3.0, -4.0], dtype=dt)
                xm = jt.array(xm_np)
                jt.sync([xm])
                e0 = int(jt.flags.exec_called)
                ym = xm[xm > 0]
                lm = ym.mean()
                dxm = jt.grad(lm, xm)
                self.assertEqual(int(jt.flags.exec_called) - e0, 0, f"Deferred mean() ({dt}) synced during grad")
                np.testing.assert_allclose(dxm.numpy(), np.array([0.5, 0.0, 0.5, 0.0], dtype=dt), rtol=1e-5, atol=1e-5)

            # Partial-axis dynamic mean() backward (reduce over dynamic axis 0 and static axis 1)
            x2d_np = np.arange(1, 13, dtype="float32").reshape(4, 3)
            row_mask = jt.array([True, False, True, False])
            x2d = jt.array(x2d_np)
            jt.sync([x2d, row_mask])
            e0 = int(jt.flags.exec_called)
            y2d = x2d[row_mask]
            l_ax0 = y2d.mean(dim=0).sum()
            dx_ax0 = jt.grad(l_ax0, x2d)
            l_ax1 = y2d.mean(dim=1).sum()
            dx_ax1 = jt.grad(l_ax1, x2d)
            self.assertEqual(int(jt.flags.exec_called) - e0, 0, "Partial dynamic mean() synced during grad")
            exp_ax0 = np.array([[0.5] * 3, [0.0] * 3, [0.5] * 3, [0.0] * 3], dtype="float32")
            exp_ax1 = np.array([[1.0 / 3.0] * 3, [0.0] * 3, [1.0 / 3.0] * 3, [0.0] * 3], dtype="float32")
            np.testing.assert_allclose(dx_ax0.numpy(), exp_ax0, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(dx_ax1.numpy(), exp_ax1, rtol=1e-5, atol=1e-5)

            # Second-order derivative through dynamic mean():
            # f(x) = (x0^2 + x2^2)/2 => g1 = [x0, 0, x2, 0] => d(sum(g1*x))/dx = [2*x0, 0, 2*x2, 0]
            xm2 = jt.array(np.array([1.0, -2.0, 3.0, -4.0], dtype="float32"))
            jt.sync([xm2])
            ym2 = xm2[xm2 > 0]
            g1m = jt.grad((ym2 * ym2).mean(), xm2)
            g2m = jt.grad((g1m * xm2).sum(), xm2)
            np.testing.assert_allclose(g1m.numpy(), np.array([1.0, 0.0, 3.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g2m.numpy(), np.array([2.0, 0.0, 6.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)

    def test_deferred_dynamic_singleton_broadcast_and_setitem_grad(self, device):
        """Dynamic singleton broadcast & setitem value gradients (including early upstream resolution)."""
        with jt.flag_scope(lazy_execution=1):
            xb = jt.array(np.array([2.0, -1.0, -3.0, -4.0], dtype="float32"))
            wb = jt.array(np.array([10.0, 20.0, 30.0], dtype="float32"))
            jt.sync([xb, wb])
            yb = xb[xb > 0]
            loss_b = (yb * wb).sum()
            dxb, dwb = jt.grad(loss_b, [xb, wb])
            np.testing.assert_allclose(dxb.numpy(), np.array([60.0, 0.0, 0.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(dwb.numpy(), np.array([2.0, 2.0, 2.0], dtype="float32"), rtol=1e-5, atol=1e-5)

            # Early upstream shape resolution BEFORE grad() on dynamic singleton broadcast
            xb_early = jt.array(np.array([2.0, -1.0, -3.0, -4.0], dtype="float32"))
            jt.sync([xb_early])
            yb_early = xb_early[xb_early > 0]
            loss_b_early = (yb_early * wb).sum()
            self.assertEqual(tuple(yb_early.shape), (1,))
            dxb_early = jt.grad(loss_b_early, xb_early)
            np.testing.assert_allclose(dxb_early.numpy(), np.array([60.0, 0.0, 0.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)

            # Dynamic + dynamic singleton broadcast backward (resolving to [1] * [3])
            xd1 = jt.array(np.array([2.0, -1.0, -3.0, -4.0], dtype="float32"))
            xd2 = jt.array(np.array([10.0, 20.0, 30.0, -5.0], dtype="float32"))
            jt.sync([xd1, xd2])
            loss_dd = (xd1[xd1 > 0] * xd2[xd2 > 0]).sum()
            dxd1, dxd2 = jt.grad(loss_dd, [xd1, xd2])
            np.testing.assert_allclose(dxd1.numpy(), np.array([60.0, 0.0, 0.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(dxd2.numpy(), np.array([2.0, 2.0, 2.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)

            # Dynamic setitem singleton value gradient (`a[:] = y` and `a[:] += y`)
            for inplace_add in (False, True):
                xs_i = jt.array(np.array([2.0, -1.0, -3.0, -4.0], dtype="float32"))
                jt.sync([xs_i])
                ys_i = xs_i[xs_i > 0]
                dst = jt.zeros((3,), dtype="float32")
                if inplace_add:
                    dst[:] += ys_i
                else:
                    dst[:] = ys_i
                loss_si = (dst * wb).sum()
                dxs_i = jt.grad(loss_si, xs_i)
                np.testing.assert_allclose(dxs_i.numpy(), np.array([60.0, 0.0, 0.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)

    def test_deferred_dynamic_validation_and_exception_recovery(self, device):
        """Early upstream resolution, single-op/host-scalar fast paths, and grad-time validation + recovery."""
        with jt.flag_scope(lazy_execution=1):
            # 1. Early upstream resolution must NOT bypass empty max/min validation (+ recovery)
            for fn_name in ("max", "min"):
                xe = jt.array(np.array([-1.0, -2.0, -3.0], dtype="float32"))
                jt.sync([xe])
                ye = xe[xe > 0]
                ze = getattr(ye, fn_name)()
                self.assertEqual(tuple(ye.shape), (0,))
                with self.assertRaises(RuntimeError):
                    ze.item()
                # Re-evaluating the failed var explicitly still raises (error stays armed),
                # while unrelated weak_sync / sync_all calls recover cleanly.
                with self.assertRaises(RuntimeError):
                    ze.item()
                jt.sync_all()
                # Partial-axis empty reduction with early upstream resolution
                xe2 = jt.array(np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype="float32"))
                me2 = jt.array([False, False])
                jt.sync([xe2, me2])
                ye2 = xe2[me2]
                ze2 = getattr(ye2, fn_name)(dim=0)
                self.assertEqual(tuple(ye2.shape), (0, 2))
                with self.assertRaises(RuntimeError):
                    ze2.sync()
                jt.sync_all()

            # 2. P0-1: Early upstream resolution must NOT let single-op CUDA fast path or
            #    pending host-scalar readback skip ReshapeOp validation or shape re-inference.
            for use_view in (False, True):
                xr = jt.array(np.array([1.0, 2.0, -1.0, -2.0], dtype="float32"))
                jt.sync([xr])
                yr = xr[xr > 0]
                zr_bad = yr.view((1,)) if use_view else yr.reshape((1,))
                self.assertEqual(tuple(yr.shape), (2,))
                with self.assertRaises(RuntimeError):
                    zr_bad.item()
                jt.sync_all()

                # Valid inferred reshape/view after early upstream resolution
                yr_ok = xr[xr > 0]
                zr_ok = yr_ok.view((-1, 1)) if use_view else yr_ok.reshape((-1, 1))
                self.assertEqual(tuple(yr_ok.shape), (2,))
                zr_ok.sync()
                self.assertEqual(tuple(zr_ok.shape), (2, 1))
                np.testing.assert_allclose(zr_ok.numpy(), np.array([[1.0], [2.0]], dtype="float32"), rtol=1e-5, atol=1e-5)

            # 3. Incompatible resolved dynamic broadcast lengths raise cleanly + recover cleanly
            x_bad = jt.array(np.array([1.0, 2.0, -1.0, -2.0], dtype="float32"))
            w_bad = jt.array(np.array([10.0, 20.0, 30.0], dtype="float32"))
            jt.sync([x_bad, w_bad])
            bad_out = x_bad[x_bad > 0] + w_bad
            with self.assertRaises(RuntimeError):
                bad_out.sync()
            jt.sync_all()

            # 4. P1-1: Gradient-time infer_shape() error (with invalid loss retained in local var)
            #    marks outputs _execution_failed so sync_all() and subsequent work recover cleanly.
            xg_bad = jt.array(np.array([-1.0, -2.0, -3.0], dtype="float32"))
            jt.sync([xg_bad])
            yg_bad = xg_bad[xg_bad > 0]
            zg_bad = yg_bad.view((-1, 1))
            loss_bad = zg_bad.max()
            with self.assertRaises(RuntimeError):
                jt.grad(loss_bad, xg_bad)
            # Retain `loss_bad` live while calling sync_all() and running unrelated computation!
            jt.sync_all()
            self.assertIsNotNone(loss_bad)

            # 5. R4 P1-1: Prerequisite-resolution failure inside grad() (invalid reshape
            #    upstream of `loss = invalid.sum()`) must propagate `_execution_failed`
            #    to `loss` so `jt.sync_all()` succeeds while both stay live!
            xp_bad = jt.array(np.array([1.0, 2.0, -1.0, -2.0], dtype="float32"))
            jt.sync([xp_bad])
            yp_bad = xp_bad[xp_bad > 0]
            invalid_view = yp_bad.view((3,))
            loss_prereq = invalid_view.sum()
            with self.assertRaises(RuntimeError):
                jt.grad(loss_prereq, xp_bad)
            jt.sync_all()
            self.assertIsNotNone(invalid_view)
            self.assertIsNotNone(loss_prereq)

            ok_after = (x_bad * 2.0 + 1.0).sum()
            np.testing.assert_allclose(
                float(ok_after.item()),
                float((np.array([1.0, 2.0, -1.0, -2.0]) * 2.0 + 1.0).sum()),
                rtol=1e-5, atol=1e-5,
            )

    def test_deferred_dynamic_empty_axis_contiguous_slicing_and_view_chains(self, device):
        """P1-1 (-N,0) unsqueeze, P0-3 deferred slicing contiguous/reshape, and P0-2 view chains."""
        with jt.flag_scope(lazy_execution=1):
            # 1. P1-1: Zero-sized secondary axis (-N, 0) + unsqueeze preserves concrete resolved dim
            xz = jt.zeros((4, 0), dtype="float32")
            mz = jt.array([True, False, True, True])
            jt.sync([xz, mz])
            e0 = int(jt.flags.exec_called)
            yz = xz[mz]
            uz1 = yz.unsqueeze(1)
            uz0 = yz.unsqueeze(0)
            uzm1 = yz.unsqueeze(-1)
            self.assertEqual(int(jt.flags.exec_called) - e0, 0, "Dynamic (-N, 0) unsqueeze synced prematurely")
            self.assertEqual(tuple(uz1.shape), (3, 1, 0))
            self.assertEqual(tuple(uz0.shape), (1, 3, 0))
            self.assertEqual(tuple(uzm1.shape), (3, 0, 1))
            self.assertEqual(uz1.numpy().shape, (3, 1, 0))

            # 2. P0-3: Deferred basic slicing must NOT elide contiguous() / reshape()
            arr24 = np.arange(24, dtype="float32").reshape(6, 4)
            x24 = jt.array(arr24)
            mask6 = jt.array([True, False, True, True, False, True])
            jt.sync([x24, mask6])
            exp_flat = arr24[[0, 2, 3, 5], 1:3].reshape(-1)
            y_slice = x24[mask6][:, 1:3]
            c_slice = y_slice.contiguous()
            flat_from_c = c_slice.reshape((-1,))
            np.testing.assert_array_equal(flat_from_c.numpy(), exp_flat)
            # Direct reshape() on deferred non-contiguous slice without manual contiguous()
            y_slice2 = x24[mask6][:, 1:3]
            flat_direct = y_slice2.reshape((-1,))
            np.testing.assert_array_equal(flat_direct.numpy(), exp_flat)

            # 3. P0-2 (native): deferred slice + direct view + deep (>10-edge) view chain backward
            xv = jt.array(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype="float32"))
            jt.sync([xv])
            sel = xv[xv > 0]
            sliced = sel[::2]
            v = sliced.view((-1, 1))
            for k in range(12):
                v = v.view((1, -1)) if (k % 2 == 0) else v.view((-1, 1))
            dxv = jt.grad((v * v).sum(), xv)
            np.testing.assert_allclose(dxv.numpy(), np.array([2.0, 0.0, 6.0, 0.0, 10.0, 0.0], dtype="float32"), rtol=1e-5, atol=1e-5)

            # 4. R4 P0-1: Concrete-shape deferred slice with unresolved strides must NOT lock in
            #    vectorized CUDA packed ContiguousOp on provisional strides (FP32 & FP16).
            for dt, w_dim in (("float32", 8), ("float16", 16)):
                a3 = np.arange(4 * 3 * w_dim, dtype=dt).reshape(4, 3, w_dim)
                x3 = jt.array(a3)
                m4 = jt.array([True, False, True, False])
                jt.sync([x3, m4])
                y3 = x3[m4][0, :, ::2]
                c3 = y3.contiguous()
                np.testing.assert_array_equal(c3.numpy(), a3[0, :, ::2])

            # 5. R4 P0-2: Unresolved storage layout propagates through concrete-shape consumers
            #    (both parent-first `y.sync()` and direct `z.numpy()`, plus metadata accessors).
            a96 = np.arange(96, dtype="float32").reshape(4, 3, 8)
            x96 = jt.array(a96)
            m96 = jt.array([True, False, True, False])
            jt.sync([x96, m96])

            # 5a. Parent-first observation (`y.sync()` before `z.numpy()`)
            y_pf = x96[m96][0, :, ::2]
            z_pf = y_pf[:, 1:3]
            y_pf.sync()
            np.testing.assert_array_equal(z_pf.numpy(), a96[0, :, 2:6:2])

            # 5b. Direct child observation (`z.numpy()` without syncing `y` first)
            y_dir = x96[m96][0, :, ::2]
            z_dir = y_dir[:, 1:3]
            np.testing.assert_array_equal(z_dir.numpy(), a96[0, :, 2:6:2])

            # 5c. Storage metadata accessors (`_storage_strides` / `_storage_offset`) resolve layout
            y_meta = x96[m96][0, :, ::2]
            z_meta = y_meta[:, 1:3]
            self.assertEqual(tuple(y_meta._storage_strides()), (8, 2))
            self.assertEqual(int(y_meta._storage_offset()), 0)
            self.assertEqual(tuple(z_meta._storage_strides()), (8, 2))
            self.assertEqual(int(z_meta._storage_offset()), 2)

            # 5d. Layout propagation through clone(), transpose() (default storage view),
            #     broadcast(), reshape(), strided view(), and incompatible view()
            y_prop = x96[m96][0, :, ::2]
            cl_prop = y_prop.clone()
            tr_prop = y_prop.transpose(1, 0)
            tr_sub = tr_prop[1:3, :]
            tr_c = tr_prop.contiguous()
            bc_prop = y_prop.broadcast((2, 3, 4))
            flat_prop = y_prop.reshape((-1,))
            # (3, 4) with resolved strides (8, 2) IS 1D-view-compatible (4*2 == 8 -> stride 2);
            # (3, 2) slice y_prop[:, 1:3] with strides (8, 2) is NOT (2*2 != 8) and must raise!
            strided_1d_view = y_prop.view((-1,))
            bad_v = y_prop[:, 1:3].view((-1,))
            y_prop.sync()
            np.testing.assert_array_equal(cl_prop.numpy(), a96[0, :, ::2])
            np.testing.assert_array_equal(tr_prop.numpy(), a96[0, :, ::2].T)
            np.testing.assert_array_equal(tr_sub.numpy(), a96[0, :, ::2].T[1:3, :])
            np.testing.assert_array_equal(tr_c.numpy(), a96[0, :, ::2].T)
            np.testing.assert_array_equal(bc_prop.numpy(), np.broadcast_to(a96[0, :, ::2], (2, 3, 4)))
            np.testing.assert_array_equal(flat_prop.numpy(), a96[0, :, ::2].reshape(-1))
            np.testing.assert_array_equal(strided_1d_view.numpy(), a96[0, :, ::2].reshape(-1))
            self.assertEqual(tuple(strided_1d_view._storage_strides()), (2,))
            with self.assertRaises(RuntimeError):
                bad_v.sync()
            jt.sync_all()

    def test_deferred_dynamic_tape_and_custom_function_layout(self, device):
        """R5 P0-1: TapeOp & custom jt.Function preserve unresolved storage layout."""
        with jt.flag_scope(lazy_execution=1):
            for dt, w_dim in (("float32", 8), ("float16", 16)):
                at = np.arange(4 * 3 * w_dim, dtype=dt).reshape(4, 3, w_dim)
                xt = jt.array(at)
                mt = jt.array([True, False, True, False])
                jt.sync([xt, mt])

                # Direct y.tape() parent-first & child-first + contiguous()
                yt_pf = xt[mt][0, :, ::2]
                tt_pf = yt_pf.tape()
                zt_pf = tt_pf[:, 1:3]
                ct_pf = tt_pf.contiguous()
                tt_pf.sync()
                np.testing.assert_array_equal(zt_pf.numpy(), at[0, :, 2:6:2])
                np.testing.assert_array_equal(ct_pf.numpy(), at[0, :, ::2])

                yt_cf = xt[mt][0, :, ::2]
                tt_cf = yt_cf.tape()
                zt_cf = tt_cf[:, 1:3]
                np.testing.assert_array_equal(zt_cf.numpy(), at[0, :, 2:6:2])

            # Custom jt.Function boundary passing deferred view through TapeOp
            class _DsymDeferredViewFn(jt.Function):
                def execute(self, inp):
                    return inp[0, :, ::2]

                def grad(self, grad_output):
                    g = jt.zeros_like(self.saved_in)
                    g[0, :, ::2] = grad_output
                    return g

                def __call__(self, inp):
                    self.saved_in = inp
                    return super().__call__(inp)

            a96 = np.arange(96, dtype="float32").reshape(4, 3, 8)
            xfn = jt.array(a96)
            m96 = jt.array([True, False, True, False])
            jt.sync([xfn, m96])
            # Parent-first
            fn_pf = _DsymDeferredViewFn()
            out_pf = fn_pf(xfn[m96])
            sub_pf = out_pf[:, 1:3]
            c_fn_pf = out_pf.contiguous()
            out_pf.sync()
            np.testing.assert_array_equal(sub_pf.numpy(), a96[0, :, 2:6:2])
            np.testing.assert_array_equal(c_fn_pf.numpy(), a96[0, :, ::2])
            # Child-first + backward
            fn_cf = _DsymDeferredViewFn()
            out_cf = fn_cf(xfn[m96])
            sub_cf = out_cf[:, 1:3]
            np.testing.assert_array_equal(sub_cf.numpy(), a96[0, :, 2:6:2])
            dxfn = jt.grad((sub_cf * 2.0).sum(), xfn)
            exp_g = np.zeros_like(a96)
            exp_g[0, :, 2:6:2] = 2.0
            np.testing.assert_allclose(dxfn.numpy(), exp_g, rtol=1e-5, atol=1e-5)

    def test_deferred_dynamic_reinterpret_and_strided_views(self, device):
        """R5 P1-1: ReinterpretViewOp & StridedViewOp on dynamic-shape inputs (valid + error recovery)."""
        with jt.flag_scope(lazy_execution=1):
            xd_rv = jt.array(np.array([1.0, -2.0, 3.0, 4.0, -5.0], dtype="float32"))
            jt.sync([xd_rv])
            yd_rv = xd_rv[xd_rv > 0]
            rv_ok = jt.reinterpret_view(yd_rv, (-1,), "int32")
            np.testing.assert_array_equal(
                rv_ok.numpy(),
                np.array([1.0, 3.0, 4.0], dtype="float32").view(np.int32),
            )
            # Invalid fixed byte size & indivisible inferred byte size (3*4=12 bytes vs float64=8)
            yd_rv_bad1 = xd_rv[xd_rv > 0]
            rv_bad1 = jt.reinterpret_view(yd_rv_bad1, (4,), "int32")
            with self.assertRaises(RuntimeError):
                rv_bad1.sync()
            jt.sync_all()
            yd_rv_bad2 = xd_rv[xd_rv > 0]
            rv_bad2 = jt.reinterpret_view(yd_rv_bad2, (-1,), "float64")
            with self.assertRaises(RuntimeError):
                rv_bad2.sync()
            jt.sync_all()

            # Valid & out-of-bounds StridedViewOp on dynamic input
            yd_sv = xd_rv[xd_rv > 0]
            sv_ok = yd_sv._strided_view((2,), (1,), 1)
            np.testing.assert_allclose(sv_ok.numpy(), np.array([3.0, 4.0], dtype="float32"), rtol=1e-5, atol=1e-5)
            yd_sv_bad = xd_rv[xd_rv > 0]
            sv_bad = yd_sv_bad._strided_view((4,), (1,), 0)
            with self.assertRaises(RuntimeError):
                sv_bad.sync()
            jt.sync_all()

    def test_deferred_dynamic_two_output_getitem_alias_layout(self, device):
        """R6 P0-1: 2-output GetitemOp second output aliases input and preserves unresolved layout."""
        with jt.flag_scope(lazy_execution=1):
            for dt, w_dim in (("float32", 8), ("float16", 16)):
                a = np.arange(4 * 3 * w_dim, dtype=dt).reshape(4, 3, w_dim)
                x = jt.array(a)
                mask = jt.array([True, False, True, False])
                idx = jt.array([0, 2], dtype="int32")
                jt.sync([x, mask, idx])

                # Parent-first: sync [gathered, alias] before reading child & packed
                y = x[mask][0, :, ::2]
                gathered, alias = y.getitem(idx, 0)
                child = alias[:, 1:3]
                packed = alias.contiguous()
                jt.sync([gathered, alias])
                np.testing.assert_array_equal(gathered.numpy(), a[0, :, ::2][[0, 2]])
                np.testing.assert_array_equal(child.numpy(), a[0, :, 2:6:2])
                np.testing.assert_array_equal(packed.numpy(), a[0, :, ::2])
                self.assertTrue(packed._storage_is_contiguous())

                # Child-first: observe child & packed directly without prior sync
                y2 = x[mask][0, :, ::2]
                _, alias2 = y2.getitem(idx, 0)
                child2 = alias2[:, 1:3]
                packed2 = alias2.contiguous()
                np.testing.assert_array_equal(child2.numpy(), a[0, :, 2:6:2])
                np.testing.assert_array_equal(packed2.numpy(), a[0, :, ::2])
                self.assertTrue(packed2._storage_is_contiguous())


instantiate_device_type_tests(TestDynamicShapeSymbolicDispatch, globals())


@pytest.mark.cuda
def test_cuda_symbolic_compile_count_dedup_contract():
    """Verify O(1) .so & NVRTC compilation across varying (B, S) and kv_len sweeps on CUDA."""
    _dsym_require_cuda()
    rng = np.random.default_rng(505)
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, lazy_execution=1):
        if not jt.core._nvrtc_stats()[0]:
            pytest.skip("NVRTC unavailable")

        # 1. P1-2: full_reduce_cuda (>= 16,384 elements) FP32 & complex64, grad + 2nd deriv,
        #    multi-divisor single-batch isolation, proving the CUB kernel executed with 0 per-shape .so churn.
        from jittor.backends.cuda.kernels.nn import full_reduce_cuda as _fr_mod
        from jittor.backends.cuda.kernels.nn import spatial_mean_cuda as _sm_mod

        orig_full_cls = _fr_mod._full_sum_cuda_cls
        fr_hits = [0]

        def _tracked_full_cls(dtype, is_mean):
            fr_hits[0] += 1
            return orig_full_cls(dtype, is_mean)

        with patch.object(_fr_mod, "_full_sum_cuda_cls", side_effect=_tracked_full_cls):
            # FP32 eligible shapes (>= 16,384): warm 1D, 2D, and 3D (fwd + grad + 2nd deriv)
            # once per rank so shape sweeps assert ZERO per-shape .so recompilation.
            for warm_sh in ((16384,), (256, 64), (2, 128, 64)):
                wx = jt.array(rng.standard_normal(warm_sh).astype("float32"))
                jt.sync([wx])
                (wx * 1.1).mean().sync()
                (wx * 1.1).sum().sync()
                wm = (wx * 1.1).mean()
                ws = (wx * 1.1).sum()
                wdm = jt.grad(wm, wx)
                wg1 = jt.grad((wx * wx * wx).mean(), wx)
                wg2 = jt.grad((wg1 * wx).sum(), wx)
                jt.sync([wm, ws, wdm, wg2])
            assert fr_hits[0] >= 6, f"Expected full_reduce_cuda to run on >=16384 FP32, hits={fr_hits[0]}"
            so_before = _dsym_list_jit_so()
            for sh in [(17003,), (257, 73), (128, 256), (3, 19, 320), (4, 16, 300)]:
                x_np = rng.standard_normal(sh).astype("float32")
                t = jt.array(x_np)
                m = (t * 1.1).mean()
                s = (t * 1.1).sum()
                dm = jt.grad(m, t)
                jt.sync([m, s, dm])
                np.testing.assert_allclose(m.numpy(), np.mean(x_np * 1.1), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(s.numpy(), np.sum(x_np * 1.1), rtol=1e-3, atol=1e-3)
                # P1-4: Scale gradient by numel before comparing so a zero gradient cannot pass!
                np.testing.assert_allclose(dm.numpy() * x_np.size, np.full_like(x_np, 1.1), rtol=1e-4, atol=1e-4)

            # Second derivative on eligible >= 16,384 FP32 tensor (different shape from warmup)
            x2_np = rng.standard_normal((128, 128)).astype("float32")  # 16,384
            x2 = jt.array(x2_np)
            g1 = jt.grad((x2 * x2 * x2).mean(), x2)
            g2 = jt.grad((g1 * x2).sum(), x2)
            jt.sync([g2])
            np.testing.assert_allclose(g2.numpy() * x2_np.size, 9.0 * (x2_np ** 2), rtol=1e-4, atol=1e-4)

            # Multiple DIFFERENT divisors pending in ONE batch (proves per-instance CodeOp::data isolation)
            xs_multi = [rng.standard_normal(sh).astype("float32") for sh in ((128, 128), (160, 125), (192, 128))]
            jts_multi = [jt.array(a) for a in xs_multi]
            jt.sync(jts_multi)
            means_multi = [(t * 1.1).mean() for t in jts_multi]
            jt.sync(means_multi)
            for got, arr in zip(means_multi, xs_multi):
                np.testing.assert_allclose(got.numpy(), np.mean(arr * 1.1), rtol=1e-4, atol=1e-4)

            so_after = _dsym_list_jit_so()
            assert len(so_after - so_before) == 0, f"Per-shape full_reduce FP32 .so churn: {so_after - so_before}"

            # complex64 eligible shapes (>= 16,384): sum, mean, and grad (via .real scalar loss)
            # with 0 per-shape .so churn.
            fr_c_before = fr_hits[0]
            zc_warm = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))).astype("complex64")
            zc_w = jt.array(zc_warm)
            wmc = zc_w.mean()
            wsc = zc_w.sum()
            wdmc = jt.grad(wmc.real, zc_w)
            wdsc = jt.grad(wsc.real, zc_w)
            jt.sync([wmc, wsc, wdmc, wdsc])
            assert fr_hits[0] > fr_c_before, "Expected full_reduce_cuda to run on >=16384 complex64"
            so_cb = _dsym_list_jit_so()
            for sh in [(129, 131), (200, 100)]:
                arr_c = (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)).astype("complex64")
                tc = jt.array(arr_c)
                mc = tc.mean()
                sc = tc.sum()
                dmc = jt.grad(mc.real, tc)
                dsc = jt.grad(sc.real, tc)
                jt.sync([mc, sc, dmc, dsc])
                np.testing.assert_allclose(mc.numpy(), np.mean(arr_c), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(sc.numpy(), np.sum(arr_c), rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(dmc.numpy() * arr_c.size, np.ones_like(arr_c), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(dsc.numpy(), np.ones_like(arr_c), rtol=1e-4, atol=1e-4)
            so_ca = _dsym_list_jit_so()
            assert len(so_ca - so_cb) == 0, f"Per-shape full_reduce complex64 .so churn: {so_ca - so_cb}"

        # 2. P1-2: spatial_mean_cuda gradient-free path actually executes and compiles 0 new .so across shapes
        orig_sm_tpl = _sm_mod._spatial_source_template
        sm_hits = [0]

        def _tracked_sm_tpl(*args, **kwargs):
            sm_hits[0] += 1
            return orig_sm_tpl(*args, **kwargs)

        with patch.object(_sm_mod, "_spatial_source_template", side_effect=_tracked_sm_tpl):
            with jt.no_grad():
                # Warm both non-vector (spatial < 128) and vector (spatial >= 128) buckets
                # so this contract test is completely standalone and order-independent.
                for warm_sh in [(2, 16, 8, 8), (2, 16, 12, 12)]:
                    jt.array(rng.standard_normal(warm_sh).astype("float32")).stop_grad().mean(dims=(2, 3)).sync()
                assert sm_hits[0] > 0, "Expected spatial_mean_cuda fast path to execute under no_grad"
                so_before = _dsym_list_jit_so()
                for sh in [(2, 32, 16, 16), (4, 16, 8, 12), (1, 16, 16, 8), (3, 24, 14, 14)]:
                    arr = rng.standard_normal(sh).astype("float32")
                    res = jt.array(arr).stop_grad().mean(dims=(2, 3))
                    res.sync()
                    np.testing.assert_allclose(res.numpy(), arr.mean(axis=(2, 3)), rtol=1e-4, atol=1e-4)
                so_after = _dsym_list_jit_so()
                assert len(so_after - so_before) == 0, f"Per-shape spatial_mean .so churn: {so_after - so_before}"

        # 3. NVRTC handles IndexOp (arange) and FuseTransposeOp across B=1/2/4 & varying S with O(1) compiles
        jt.arange(16).sync()
        nv0 = jt.core._nvrtc_stats()
        so0 = _dsym_list_jit_so()
        for S in (24, 31, 32, 64, 127, 256):
            ar = jt.arange(S)
            ar.sync()
            np.testing.assert_array_equal(ar.numpy(), np.arange(S))
        nv1 = jt.core._nvrtc_stats()
        so1 = _dsym_list_jit_so()
        assert len(so1 - so0) == 0, f"arange compiled nvcc .so: {so1 - so0}"
        assert nv1[1] - nv0[1] == 0, f"arange recompiled NVRTC across lengths: {nv1[1] - nv0[1]}"
        assert nv1[3] > nv0[3], "arange should launch via NVRTC"

        # 4. P1-5 / R4 P2-1: Isolated transpose NVRTC launch delta + two distinct
        #    non-identity permutations on equal-sized dims in BOTH cache-warming orders,
        #    verified under BOTH default transpose_storage_view=1 (zero-copy strided view)
        #    and transpose_storage_view=0 (explicit FuseTransposeOp graph-node verification).
        t_iso_np = rng.standard_normal((4, 4, 4)).astype("float32")
        t_iso = jt.array(t_iso_np).stop_grad()
        t4_np = rng.standard_normal((3, 3, 3, 4)).astype("float32")
        t4 = jt.array(t4_np).stop_grad()
        jt.sync([t_iso, t4])
        for tsv in (1, 0):
            with jt.flag_scope(transpose_storage_view=tsv):
                (t_iso.transpose(1, 0, 2) * 2.0 + 1.0).sync()
                so_iso0 = _dsym_list_jit_so()
                nv_iso0 = jt.core._nvrtc_stats()
                for order in ([(1, 0, 2), (2, 1, 0)], [(2, 1, 0), (1, 0, 2)]):
                    for perm in order:
                        y_iso = t_iso.transpose(*perm) * 2.0 + 1.0
                        y_iso.sync()
                        np.testing.assert_allclose(y_iso.numpy(), t_iso_np.transpose(*perm) * 2.0 + 1.0, rtol=1e-5, atol=1e-5)
                nv_iso1 = jt.core._nvrtc_stats()
                so_iso1 = _dsym_list_jit_so()
                assert len(so_iso1 - so_iso0) == 0, f"Isolated transpose (tsv={tsv}) compiled nvcc .so: {so_iso1 - so_iso0}"
                assert nv_iso1[3] - nv_iso0[3] >= 4, (
                    f"Expected >=4 direct NVRTC launches for 3D transpose (tsv={tsv}), got {nv_iso1[3] - nv_iso0[3]}"
                )

                (t4.transpose(1, 0, 2, 3) * 2.0 + 1.0).sync()
                so_ft0 = _dsym_list_jit_so()
                nv_ft0 = jt.core._nvrtc_stats()
                for order in ([(1, 0, 2, 3), (2, 1, 0, 3)], [(2, 1, 0, 3), (1, 0, 2, 3)]):
                    for perm in order:
                        y4 = t4.transpose(*perm) * 2.0 + 1.0
                        if tsv == 0:
                            nodes_info = jt.dump_all_graphs().nodes_info
                            assert any("fuse_transpose" in info for info in nodes_info), (
                                f"Expected FuseTransposeOp in pending graph for perm={perm}, got {nodes_info}"
                            )
                        y4.sync()
                        np.testing.assert_allclose(y4.numpy(), t4_np.transpose(*perm) * 2.0 + 1.0, rtol=1e-5, atol=1e-5)
                nv_ft1 = jt.core._nvrtc_stats()
                so_ft1 = _dsym_list_jit_so()
                assert len(so_ft1 - so_ft0) == 0, f"Rank-4 transpose (tsv={tsv}) compiled nvcc .so: {so_ft1 - so_ft0}"
                assert nv_ft1[1] - nv_ft0[1] == 0, (
                    f"Rank-4 transpose (tsv={tsv}) recompiled NVRTC across perms: {nv_ft1[1] - nv_ft0[1]}"
                )
                assert nv_ft1[3] - nv_ft0[3] >= 4, (
                    f"Expected >=4 direct NVRTC launches for rank-4 transpose (tsv={tsv}), got {nv_ft1[3] - nv_ft0[3]}"
                )

        # 5. 4D QKV permute + B=1 vs B=2 broadcast dedup under both tsv=1 (default) and tsv=0 (FuseTransposeOp)
        for tsv in (1, 0):
            with jt.flag_scope(transpose_storage_view=tsv):
                for B, S in [(1, 16), (2, 16)]:
                    x = jt.array(rng.standard_normal((B, S, 8, 64)).astype("float32"))
                    cos = jt.array(rng.standard_normal((1, 1, S, 32)).astype("float32"))
                    sin = jt.array(rng.standard_normal((1, 1, S, 32)).astype("float32"))
                    jt.sync([x, cos, sin])
                    q = x.transpose(0, 2, 1, 3)
                    _dsym_rope_step(q, cos, sin).sync()
                nv_b0 = jt.core._nvrtc_stats()
                so_b0 = _dsym_list_jit_so()
                for B, S in [(1, 24), (1, 31), (1, 64), (2, 32), (2, 64), (4, 32)]:
                    x = jt.array(rng.standard_normal((B, S, 8, 64)).astype("float32"))
                    cos = jt.array(rng.standard_normal((1, 1, S, 32)).astype("float32"))
                    sin = jt.array(rng.standard_normal((1, 1, S, 32)).astype("float32"))
                    jt.sync([x, cos, sin])
                    q = x.transpose(0, 2, 1, 3)
                    _dsym_rope_step(q, cos, sin).sync()
                nv_b1 = jt.core._nvrtc_stats()
                so_b1 = _dsym_list_jit_so()
                assert len(so_b1 - so_b0) == 0, f"Unexpected .so compiles on RoPE/transpose sweep (tsv={tsv}): {so_b1 - so_b0}"
                assert nv_b1[1] - nv_b0[1] == 0, f"Unexpected NVRTC compiles on sweep (tsv={tsv}): {nv_b1[1] - nv_b0[1]}"
                assert nv_b1[3] > nv_b0[3], (
                    f"Expected positive NVRTC launches on transpose sweep (tsv={tsv}): {nv_b0[3]} -> {nv_b1[3]}"
                )

        # Verify P2-3 lightweight NVRTC binary cache observability counters (5-tuple)
        uniq_bins, src_bytes, img_bytes, sf_owners, sf_waiters = jt.core._nvrtc_binary_cache_stats()
        assert uniq_bins > 0 and src_bytes > 0 and img_bytes > 0 and sf_owners > 0 and sf_waiters >= 0, (
            uniq_bins, src_bytes, img_bytes, sf_owners, sf_waiters
        )

        # 5. Standalone CUDA packed ContiguousOp across kv_len=1..32 compiles 0 new .so after kv_len=1
        #    and matches exact non-zero distinct values across every length.
        cache_np = rng.standard_normal((1, 8, 32, 64)).astype("float32")
        cache = jt.array(cache_np)
        jt.sync([cache])
        c1 = cache[:, :, :1, :].contiguous()
        c1.sync()
        np.testing.assert_allclose(c1.numpy(), cache_np[:, :, :1, :], rtol=1e-5, atol=1e-5)
        so_c0 = _dsym_list_jit_so()
        for kv in (2, 3, 7, 16, 32):
            c = cache[:, :, :kv, :].contiguous()
            c.sync()
            assert tuple(c.shape) == (1, 8, kv, 64)
            np.testing.assert_allclose(c.numpy(), cache_np[:, :, :kv, :], rtol=1e-5, atol=1e-5)
        so_c1 = _dsym_list_jit_so()
        assert len(so_c1 - so_c0) == 0, f"ContiguousOp recompiled for kv_len>1: {so_c1 - so_c0}"
    gc.collect()


@pytest.mark.cuda
def test_cuda_nvrtc_singleflight_concurrent_cold_cache():
    """P1-2/P1-3/P1-4/P2-3: Deterministic NVRTC singleflight contention (waiters >= 1),
    concurrent failure wake-up + retry, and end-to-end parallel_compile dedup."""
    _dsym_require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC unavailable")
    child_code = r"""
import json, os, threading
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
jt.flags.use_nvrtc = 1
jt.flags.use_parallel_op_compiler = 4
assert jt.core._nvrtc_stats()[0] == 1

# Warm device context before racing on target compiles.
(jt.array([1.0], dtype="float32") + 2.0).sync()

# 1. Deterministic isolated snapshot-level singleflight contention test:
#    empty jit_key bypasses persistent disk cache so in-memory cache starts 100% cold
#    with zero disk pollution and zero probabilistic seeds.
heavy_body = "\n".join(f"    v = sinf(v * 1.0{k % 9}f + 0.0{k % 7}f) + cosf(v);" for k in range(48))
valid_src = (
    f"// singleflight_valid_pid_{os.getpid()}\n"
    'extern "C" __global__ void jittor_nvrtc_kernel(float* x, int n) {\n'
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i >= n) return;\n"
    "    float v = x[i];\n"
    + heavy_body + "\n"
    "    x[i] = v;\n"
    "}\n"
)

nv0 = jt.core._nvrtc_stats()
bc0 = jt.core._nvrtc_binary_cache_stats()
bar1 = threading.Barrier(4)
res1 = [None] * 4
err1 = []

def _sf_valid_worker(i):
    try:
        bar1.wait()
        res1[i] = jt.core._nvrtc_compile_snapshot_for_test(valid_src, "strict", "", 50)
    except BaseException as exc:
        err1.append(repr(exc))

ts = [threading.Thread(target=_sf_valid_worker, args=(i,)) for i in range(4)]
for t in ts: t.start()
for t in ts: t.join()
assert not err1, err1
assert all(res1), res1
nv1 = jt.core._nvrtc_stats()
bc1 = jt.core._nvrtc_binary_cache_stats()

# 2. R4 P1-3: Deterministic concurrent failure + waiter wake-up + retry test:
#    test_hold_ms=60 holds the inflight slot across barrier release so peer threads
#    provably contend (fail_waiters_delta >= 1), wake cleanly on NVRTC failure, and
#    allow a fresh retry immediately afterward.
invalid_src = (
    f"// singleflight_invalid_pid_{os.getpid()}\n"
    'extern "C" __global__ void jittor_nvrtc_kernel(float* x, int n) {\n'
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i >= n) return;\n"
    "    float v = x[i];\n"
    + heavy_body + "\n"
    "    x[i] = UNDEFINED_SYMBOL_CAUSES_NVRTC_ERROR;\n"
    "}\n"
)
bar2 = threading.Barrier(4)
res2 = [None] * 4
err2 = []

def _sf_fail_worker(i):
    try:
        bar2.wait()
        res2[i] = jt.core._nvrtc_compile_snapshot_for_test(invalid_src, "strict", "", 60)
    except BaseException as exc:
        err2.append(repr(exc))

ts2 = [threading.Thread(target=_sf_fail_worker, args=(i,)) for i in range(4)]
for t in ts2: t.start()
for t in ts2: t.join()
assert not err2, err2
assert not any(res2), res2
bc2 = jt.core._nvrtc_binary_cache_stats()

# Retry after failure must re-enter as a new owner (inflight entry was erased) and
# compiling a fixed version immediately afterward must succeed.
retry_fail = jt.core._nvrtc_compile_snapshot_for_test(invalid_src, "strict", "", 0)
assert retry_fail is False
bc2_retry = jt.core._nvrtc_binary_cache_stats()
fixed_src = invalid_src.replace("UNDEFINED_SYMBOL_CAUSES_NVRTC_ERROR", "v")
retry_ok = jt.core._nvrtc_compile_snapshot_for_test(fixed_src, "strict", "", 0)
assert retry_ok is True
bc2_fixed = jt.core._nvrtc_binary_cache_stats()

# 3. Real end-to-end parallel_compile singleflight across 4 distinct XSMASK shapes
#    that emit identical 4D NVRTC CUDA source (non-destructive on shared cache dir).
rng = np.random.default_rng(909)
shapes = [(2, 2, 4, 8), (1, 2, 4, 8), (2, 1, 4, 8), (1, 1, 4, 8)]
xs_np = [rng.standard_normal(sh).astype("float32") for sh in shapes]
xs = [jt.array(a).stop_grad() for a in xs_np]
jt.sync(xs)

def apply_e2e_jt(v):
    for k in range(20):
        v = jt.sin(v) if (k % 3 == 0) else (jt.cos(v) if (k % 3 == 1) else jt.tanh(v))
    return v

def apply_e2e_np(a):
    out = a.astype("float32", copy=True)
    for k in range(20):
        out = np.sin(out) if (k % 3 == 0) else (np.cos(out) if (k % 3 == 1) else np.tanh(out))
    return out

nv3 = jt.core._nvrtc_stats()
bc3 = jt.core._nvrtc_binary_cache_stats()
ys = [apply_e2e_jt(x).stop_fuse() for x in xs]
jt.sync(ys)
for y, a in zip(ys, xs_np):
    np.testing.assert_allclose(y.numpy(), apply_e2e_np(a), rtol=1e-4, atol=1e-4)
nv4 = jt.core._nvrtc_stats()
bc4 = jt.core._nvrtc_binary_cache_stats()

print("SF_RESULT:" + json.dumps({
    "snap_compile_delta": nv1[1] - nv0[1],
    "snap_uniq_delta": bc1[0] - bc0[0],
    "snap_owners_delta": bc1[3] - bc0[3],
    "snap_waiters_delta": bc1[4] - bc0[4],
    "fail_uniq_delta": bc2[0] - bc1[0],
    "fail_owners_delta": bc2[3] - bc1[3],
    "fail_waiters_delta": bc2[4] - bc1[4],
    "retry_owners_delta": bc2_retry[3] - bc2[3],
    "fixed_uniq_delta": bc2_fixed[0] - bc2_retry[0],
    "e2e_compile_or_disk": (nv4[1] - nv3[1]) + (nv4[2] - nv3[2]),
    "e2e_launch_delta": nv4[3] - nv3[3],
    "e2e_uniq_delta": bc4[0] - bc3[0],
    "e2e_owners_delta": bc4[3] - bc3[3],
    "e2e_waiters_delta": bc4[4] - bc3[4],
    "src_bytes": bc4[1],
    "img_bytes": bc4[2],
}))
"""
    env = dict(os.environ)
    env["JT_USE_PARALLEL_OP_COMPILER"] = "4"
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Child failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("SF_RESULT:")]
    assert line, f"Missing SF_RESULT in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    import json
    res = json.loads(line[-1].split("SF_RESULT:", 1)[1])
    assert res["snap_compile_delta"] == 1, f"Expected 1 NVRTC compile on 4-thread contention, got {res}"
    assert res["snap_uniq_delta"] == 1, f"Expected 1 unique binary on 4-thread contention, got {res}"
    assert res["snap_owners_delta"] == 1, f"Expected 1 singleflight owner, got {res}"
    assert res["snap_waiters_delta"] >= 1, f"Expected actual singleflight waiter contention (>=1), got {res}"
    assert res["fail_uniq_delta"] == 0, f"Failed compile must not populate binary cache: {res}"
    assert res["fail_owners_delta"] == 1, f"Failed compile must record 1 owner attempt: {res}"
    assert res["fail_waiters_delta"] >= 1, f"Failed compile must prove waiter contention & wake-up (>=1), got {res}"
    assert res["retry_owners_delta"] == 1, f"Retry after failure must enter as fresh owner: {res}"
    assert res["fixed_uniq_delta"] == 1, f"Fixed retry must compile & cache cleanly: {res}"
    assert res["e2e_compile_or_disk"] == 1, f"Expected single compile/load across 4 XSMASK shapes, got {res}"
    assert res["e2e_uniq_delta"] == 1, f"Expected 1 unique binary across 4 XSMASK shapes, got {res}"
    assert res["e2e_owners_delta"] == 1, f"Expected 1 singleflight owner across 4 XSMASK shapes, got {res}"
    assert res["e2e_launch_delta"] >= 4, f"Expected >=4 NVRTC launches, got {res}"
    assert res["src_bytes"] > 0 and res["img_bytes"] > 0, res


if __name__ == "__main__":
    unittest.main()
