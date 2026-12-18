"""Native ACL tests for Batch D2 direct eager ops, FA_V1, cast collapse, and hygiene."""

from concurrent.futures import ThreadPoolExecutor
import math
import os
import tempfile
import unittest

import numpy as np
import pytest

import jittor as jt
from jittor.backends.acl.kernels._soc import supports_bfloat16

pytestmark = pytest.mark.npu


def _acl_available():
    return bool(getattr(jt.compiler, "has_acl", False))


def _np_sdpa(q, k, v, is_causal=False):
    _, hq, sq, d = q.shape
    hkv = k.shape[1]
    if hkv != hq:
        k = np.repeat(k, hq // hkv, axis=1)
        v = np.repeat(v, hq // hkv, axis=1)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(d)
    if is_causal:
        mask = np.triu(np.ones((sq, k.shape[2]), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    return np.matmul(probs, v)


def _to_acl(arr, dtype_str=None):
    v = jt.array(arr)
    if dtype_str is not None and str(v.dtype) != dtype_str:
        v = v.cast(dtype_str)
    else:
        v = v + 0
    jt.sync_all(True)
    return v


@unittest.skipUnless(_acl_available(), "requires ACL backend")
class TestAclBatchD2EagerOps(unittest.TestCase):
    def setUp(self):
        self._prev_use_cuda = jt.flags.use_cuda
        self._prev_hf32 = getattr(jt.flags, "acl_allow_hf32", 0)
        jt.flags.use_cuda = 1
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = 0

    def tearDown(self):
        from jittor.backends.acl.kernels import neural as _acl_neural
        from jittor.backends.acl.kernels.ops import flashattention_op as _acl_fa
        _acl_neural._ROPE_TABLE_CACHE.clear()
        _acl_fa._causal_mask_cache.clear()
        jt.flags.use_cuda = self._prev_use_cuda
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = self._prev_hf32
        jt.gc()

    def test_acl_eager_group_norm_dtypes_and_cliff_guard(self):
        rng = np.random.default_rng(101)
        gn_dtypes = [("float32", 1e-4), ("float16", 2e-2)]
        if supports_bfloat16():
            gn_dtypes.append(("bfloat16", 5e-2))
        for dt_str, tol in gn_dtypes:
            x_np = rng.standard_normal((4, 32, 8, 8)).astype(np.float32)
            w_np = rng.standard_normal((32,)).astype(np.float32)
            b_np = rng.standard_normal((32,)).astype(np.float32)
            x = _to_acl(x_np, dt_str)
            w = _to_acl(w_np, dt_str)
            b = _to_acl(b_np, dt_str)
            with jt.no_grad():
                y = jt.nn.group_norm(x, 8, w, b, 1e-5)
                y_no_aff = jt.nn.group_norm(x, 8, None, None, 1e-5)
            self.assertTrue(y.is_finished, f"GroupNorm {dt_str} should run eagerly")
            self.assertTrue(y_no_aff.is_finished, f"GroupNorm affine=False {dt_str} should run eagerly")
            xg = x.float32().numpy().reshape(4, 8, 4, 64)
            mean = xg.mean(axis=(2, 3), keepdims=True)
            var = xg.var(axis=(2, 3), keepdims=True)
            normed = ((xg - mean) / np.sqrt(var + 1e-5)).reshape(4, 32, 8, 8)
            np.testing.assert_allclose(y_no_aff.float32().numpy(), normed, atol=tol, rtol=tol)
            ref = normed * w.float32().numpy()[None, :, None, None] + b.float32().numpy()[None, :, None, None]
            np.testing.assert_allclose(y.float32().numpy(), ref, atol=tol, rtol=tol)

        # Preserve 910B3 2 <= HxW <= 7 performance-cliff fallback guard
        x_cliff = _to_acl(rng.standard_normal((2, 16, 2, 2)).astype(np.float32), "float32")
        w16 = _to_acl(np.ones((16,), dtype=np.float32), "float32")
        b16 = _to_acl(np.zeros((16,), dtype=np.float32), "float32")
        with jt.no_grad():
            self.assertIsNone(jt.core._acl_eager_group_norm(x_cliff, w16, b16, 4, 1e-5))
            y_fb = jt.nn.group_norm(x_cliff, 4, w16, b16, 1e-5)
        self.assertTrue(np.isfinite(y_fb.numpy()).all())

    def test_acl_eager_sdpa_fa_v1_and_fia_v2(self):
        from jittor.backends.acl.kernels.ops.flashattention_op import scaled_dot_product_attention_acl

        rng = np.random.default_rng(102)
        cases = [
            ("float16", 2, 8, 8, 128, 64, True, False, 1e-2),
            ("float16", 1, 8, 2, 64, 128, True, False, 1e-2),
        ]
        if supports_bfloat16():
            cases.extend([
                ("bfloat16", 2, 8, 8, 128, 64, True, False, 3e-2),
                ("bfloat16", 2, 8, 8, 128, 64, False, False, 3e-2),
                ("bfloat16", 1, 8, 2, 64, 128, True, False, 3e-2),
                ("bfloat16", 2, 8, 8, 128, 64, True, True, 3e-2),
            ])
        for dt_str, B, Hq, Hkv, S, D, causal, bsnd, tol in cases:
            q_np = (rng.standard_normal((B, Hq, S, D)) * 0.4).astype(np.float32)
            k_np = (rng.standard_normal((B, Hkv, S, D)) * 0.4).astype(np.float32)
            v_np = (rng.standard_normal((B, Hkv, S, D)) * 0.4).astype(np.float32)
            if bsnd:
                qb = _to_acl(q_np.transpose(0, 2, 1, 3), dt_str)
                kb = _to_acl(k_np.transpose(0, 2, 1, 3), dt_str)
                vb = _to_acl(v_np.transpose(0, 2, 1, 3), dt_str)
                q, k, v = qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2)
            else:
                q = _to_acl(q_np, dt_str)
                k = _to_acl(k_np, dt_str)
                v = _to_acl(v_np, dt_str)
            with jt.no_grad():
                out = scaled_dot_product_attention_acl(
                    q, k, v, is_causal=causal, enable_gqa=(Hq != Hkv)
                )
            self.assertEqual(scaled_dot_product_attention_acl.backend_name, "acl_flash_attention_score_v1")
            ref = _np_sdpa(q.float32().numpy(), k.float32().numpy(), v.float32().numpy(), is_causal=causal)
            np.testing.assert_allclose(out.float32().numpy(), ref, atol=tol, rtol=tol)

        # Long sequence S > 2048 routes to FIA_V2 eagerly with non-pooled tensorlist safety
        long_dt, long_tol = ("bfloat16", 4e-2) if supports_bfloat16() else ("float16", 2e-2)
        q_long = _to_acl((rng.standard_normal((1, 2, 2176, 64)) * 0.25).astype(np.float32), long_dt)
        k_long = _to_acl((rng.standard_normal((1, 2, 2176, 64)) * 0.25).astype(np.float32), long_dt)
        v_long = _to_acl((rng.standard_normal((1, 2, 2176, 64)) * 0.25).astype(np.float32), long_dt)
        with jt.no_grad():
            out_long = scaled_dot_product_attention_acl(q_long, k_long, v_long, is_causal=True)
        self.assertTrue(out_long.is_finished)
        self.assertEqual(scaled_dot_product_attention_acl.backend_name, "acl_fused_infer_attention_v2")
        ref_long = _np_sdpa(
            q_long.float32().numpy(), k_long.float32().numpy(), v_long.float32().numpy(), is_causal=True
        )
        np.testing.assert_allclose(out_long.float32().numpy(), ref_long, atol=long_tol, rtol=long_tol)

    def test_acl_eager_matmul_ranks_transposes_and_fp32_exactness(self):
        rng = np.random.default_rng(103)
        mm_dtypes = [("float32", 1e-4), ("float16", 3e-2)]
        if supports_bfloat16():
            mm_dtypes.append(("bfloat16", 8e-2))
        for dt_str, tol in mm_dtypes:
            for sa, sb, ta, tb in (
                ((32, 64), (64, 48), False, False),
                ((64, 32), (64, 48), True, False),
                ((32, 64), (48, 64), False, True),
                ((4, 16, 32), (4, 32, 24), False, False),
                ((2, 3, 16, 32), (2, 3, 24, 32), False, True),
            ):
                a_np = (rng.standard_normal(sa) * 0.3).astype(np.float32)
                b_np = (rng.standard_normal(sb) * 0.3).astype(np.float32)
                a = _to_acl(a_np, dt_str)
                b = _to_acl(b_np, dt_str)
                with jt.no_grad():
                    out = jt.core._acl_eager_matmul(a, b, ta, tb, False)
                self.assertIsNotNone(out)
                self.assertTrue(out.is_finished)
                lhs = a.float32().numpy()
                rhs = b.float32().numpy()
                if ta:
                    lhs = np.swapaxes(lhs, -1, -2)
                if tb:
                    rhs = np.swapaxes(rhs, -1, -2)
                ref = np.matmul(lhs, rhs)
                np.testing.assert_allclose(out.float32().numpy(), ref, atol=tol, rtol=tol)

    def test_acl_eager_index_select_int32_and_int64(self):
        rng = np.random.default_rng(104)
        x_np = rng.standard_normal((64, 32)).astype(np.float32)
        isel_dtypes = ["float32", "float16"] + (["bfloat16"] if supports_bfloat16() else [])
        for dt_str in isel_dtypes:
            x = _to_acl(x_np, dt_str)
            for idx_dt in (np.int32, np.int64):
                for dim, limit in ((0, 64), (1, 32)):
                    idx_np = rng.integers(0, limit, size=(20,), dtype=idx_dt)
                    idx = _to_acl(idx_np)
                    with jt.no_grad():
                        out = jt.index_select(x, dim, idx)
                    self.assertTrue(out.is_finished)
                    ref = np.take(x.float32().numpy(), idx_np, axis=dim)
                    np.testing.assert_allclose(out.float32().numpy(), ref, atol=0)

    def test_lossless_i32_i64_float_cast_collapse_and_cast_hop_cap(self):
        # 1. Exact int32 -> int64 -> float32 collapse (including INT32_MIN / INT32_MAX)
        arr = np.array([-2147483648, -123456, -1, 0, 1, 123456, 2147483647], dtype=np.int32)
        v = _to_acl(arr)
        y = v.cast("int64").cast("float32") + 1.0
        ref = arr.astype(np.int64).astype(np.float32) + 1.0
        np.testing.assert_array_equal(y.numpy(), ref)

        # 2. D1 hygiene: double-cast scalar (float32 -> int32 -> float32) MUST NOT skip
        # truncation (total ns_cast hops capped at <= 1).
        base = _to_acl(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        s = jt.array(2.75, dtype="float32").cast("int32").cast("float32")
        out = base + s
        np.testing.assert_allclose(out.numpy(), np.array([3.0, 4.0, 5.0], dtype=np.float32), atol=1e-6)

    def test_training_mode_preserves_gradients(self):
        rng = np.random.default_rng(105)
        x = jt.array(rng.standard_normal((2, 8, 4, 4)).astype(np.float32))
        w = jt.array(rng.standard_normal((8,)).astype(np.float32))
        b = jt.array(rng.standard_normal((8,)).astype(np.float32))
        y = jt.nn.group_norm(x, 4, w, b, 1e-5)
        loss = (y * y).sum()
        gx, gw, gb = jt.grad(loss, [x, w, b])
        for g in (gx, gw, gb):
            g_np = g.numpy()
            self.assertTrue(np.isfinite(g_np).all())
            self.assertGreater(float(np.abs(g_np).sum()), 0.0)

    def test_rope_table_cache_materialized_hashable_dtype_and_gc_eviction(self):
        """Materialized stop_grad RoPE tables must hash cleanly, separate dtypes, and evict on GC."""
        import gc
        from jittor.backends.acl.kernels import neural as _acl_neural

        class _DictVar(jt.Var):
            pass

        _acl_neural._ROPE_TABLE_CACHE.clear()
        rng = np.random.default_rng(106)
        base_np = rng.standard_normal((2, 1, 16, 32)).astype(np.float32)

        def _make_materialized_dict_var(arr, dt_str):
            v = _to_acl(arr, dt_str).stop_grad()
            dv = _DictVar(v)
            dv.assign(v)
            jt.sync_all(True)
            dv.stop_grad()
            return dv

        dtypes = ["float16"]
        if supports_bfloat16():
            dtypes.append("bfloat16")

        # Exercise both _prepare_rope_table_bsnd and _expand_rope_batch (batch_size != shape[0])
        tables = []
        for dt_str in dtypes:
            t_bsnd = _make_materialized_dict_var(base_np, dt_str)
            # Ensure _saved_storage_version() is non-None (list on materialized Var)
            self.assertIsNotNone(t_bsnd._saved_storage_version())
            out_bsnd = _acl_neural._prepare_rope_table_bsnd(t_bsnd, 2)
            out_bsnd_hit = _acl_neural._prepare_rope_table_bsnd(t_bsnd, 2)
            self.assertIs(out_bsnd, out_bsnd_hit)
            self.assertEqual(str(out_bsnd.dtype), dt_str)
            self.assertEqual(tuple(out_bsnd.shape), (2, 16, 1, 32))

            t_bnsd = _make_materialized_dict_var(base_np[:1], dt_str)
            # Use training mode (no_grad=0) so _expand_rope_batch enters the cache path
            out_bnsd = _acl_neural._expand_rope_batch(t_bnsd, 2)
            out_bnsd_hit = _acl_neural._expand_rope_batch(t_bnsd, 2)
            self.assertIs(out_bnsd, out_bnsd_hit)
            self.assertEqual(str(out_bnsd.dtype), dt_str)
            self.assertEqual(tuple(out_bnsd.shape), (2, 1, 16, 32))
            tables.extend([t_bsnd, t_bnsd])

        self.assertGreaterEqual(len(_acl_neural._ROPE_TABLE_CACHE), 2 * len(dtypes))
        # Drop all references to anchors & outputs and confirm weakref.finalize evicts every entry
        del tables, t_bsnd, t_bnsd, out_bsnd, out_bsnd_hit, out_bnsd, out_bnsd_hit
        gc.collect()
        self.assertEqual(len(_acl_neural._ROPE_TABLE_CACHE), 0)

    def test_hccl_ddp_all_reduce_buckets_multistep_and_sync_env(self):
        """Verify JT_HCCL_COLLECTIVE_SYNC default/full/invalid and 2-NPU multi-bucket event reset."""
        dev_cnt = int(jt.core.get_device_count()) if hasattr(jt.core, "get_device_count") else 0
        if dev_cnt < 2:
            self.skipTest(f"requires >= 2 NPUs (found {dev_cnt})")

        # Subprocess worker exercising hccl_ddp_all_reduce_buckets across multiple buckets & steps.
        worker = (
            "import os, sys, numpy as np, jittor as jt\n"
            "jt.flags.use_cuda = 1\n"
            "hccl_lib = jt.compile_extern.get_library('hccl')\n"
            "assert hccl_lib is not None\n"
            "rank = int(os.environ['RANK'])\n"
            "world = int(os.environ['WORLD_SIZE'])\n"
            "fast_ddp = hccl_lib.hccl_ddp_all_reduce_buckets\n"
            "for step in range(4):\n"
            "    # 5 buckets (> kNumSlots=2) of mixed dtypes across 4 steps to stress aclrtResetEvent\n"
            "    grads = []\n"
            "    bucket_sizes = []\n"
            "    expected = []\n"
            "    for b in range(5):\n"
            "        dt = 'float32' if b % 2 == 0 else 'float16'\n"
            "        for t in range(2):\n"
            "            val = float(step * 100 + b * 10 + t + (rank + 1))\n"
            "            g = jt.full((64, 32), val, dtype=dt)\n"
            "            grads.append(g)\n"
            "            # Mean of rank=0 (val0) and rank=1 (val0+1) is val0 + 0.5\n"
            "            base_val = float(step * 100 + b * 10 + t + 1)\n"
            "            expected.append(base_val + 0.5)\n"
            "        bucket_sizes.append(2)\n"
            "    jt.sync_all(True)\n"
            "    ok = fast_ddp(grads, bucket_sizes, 1.0 / world, 0)\n"
            "    assert ok, f'fast_ddp returned False on step {step}'\n"
            "    jt.sync_all(True)\n"
            "    for idx, (g, exp) in enumerate(zip(grads, expected)):\n"
            "        arr = g.float32().numpy()\n"
            "        tol = 1e-4 if str(g.dtype) == 'float32' else 5e-2\n"
            "        np.testing.assert_allclose(arr, exp, atol=tol, rtol=tol)\n"
            "print('HCCL_DDP_MULTI_OK')\n"
        )

        from _helpers.child_process import run_python_child

        def _run_2npu(sync_mode):
            with tempfile.TemporaryDirectory() as td:
                rootinfo = os.path.join(td, "hccl_rootinfo")

                def _launch(rank):
                    extra = {
                        "RANK": str(rank),
                        "LOCAL_RANK": str(rank),
                        "WORLD_SIZE": "2",
                        "LOCAL_WORLD_SIZE": "2",
                        "JT_HCCL_RANK": str(rank),
                        "JT_HCCL_LOCAL_RANK": str(rank),
                        "JT_HCCL_WORLD_SIZE": "2",
                        "JT_HCCL_ROOTINFO_FILE": rootinfo,
                        "JT_HCCL_COLLECTIVE_SYNC": "" if sync_mode is None else sync_mode,
                    }
                    return run_python_child(
                        ["-c", worker],
                        env=extra,
                        timeout=180,
                        merge_stderr=True,
                    )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(_launch, (0, 1)))
                return [r.returncode for r in results], [r.stdout for r in results]

        # 1. Default (unset -> stream-order) and explicit full both pass multi-bucket/multi-step
        for mode in (None, "full"):
            rcs, outs = _run_2npu(mode)
            for r, (rc, out) in enumerate(zip(rcs, outs)):
                self.assertEqual(rc, 0, f"mode={mode} rank={r} failed (rc={rc}):\n{out}")
                self.assertIn("HCCL_DDP_MULTI_OK", out)

        # 2. Invalid JT_HCCL_COLLECTIVE_SYNC fails fast
        rcs_bad, outs_bad = _run_2npu("bogus_mode")
        self.assertTrue(
            all(rc != 0 for rc in rcs_bad),
            f"invalid JT_HCCL_COLLECTIVE_SYNC must fail fast, got rcs={rcs_bad}:\n{outs_bad}",
        )
        self.assertTrue(
            any("JT_HCCL_COLLECTIVE_SYNC" in out for out in outs_bad),
            f"expected diagnostic mentioning JT_HCCL_COLLECTIVE_SYNC:\n{outs_bad}",
        )


if __name__ == "__main__":
    unittest.main()
