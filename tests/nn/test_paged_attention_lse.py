"""Unit tests for separate-KV reshape_and_cache and paged_attention_lse."""
import math
import unittest
import numpy as np

import jittor as jt
from _helpers import capability
from jittor._runtime.dispatch import override_kernel, select_kernel


def _ref_paged_attention_lse(
    q_np, kc_np, vc_np, cu_np, sl_np, bt_np, *,
    scale, causal=True, window_size=(-1, -1), softcap=0.0,
    layout="nhd", dynamic_causal=None,
):
    total_tokens, num_heads, head_dim = q_np.shape
    if layout == "nhd":
        num_blocks, block_size, kv_heads, _ = kc_np.shape
    else:
        num_blocks, kv_heads, block_size, _ = kc_np.shape
    repeats = num_heads // kv_heads
    win_left, win_right = window_size
    out = np.zeros((total_tokens, num_heads, head_dim), dtype=np.float64)
    lse = np.full((num_heads, total_tokens), np.inf, dtype=np.float32)

    num_reqs = len(sl_np)
    for r in range(num_reqs):
        qs, qe = int(cu_np[r]), int(cu_np[r + 1])
        q_len = qe - qs
        k_len = int(sl_np[r])
        if q_len <= 0 or k_len <= 0:
            continue
        req_causal = bool(dynamic_causal[r]) if dynamic_causal is not None else causal
        ks = np.empty((k_len, kv_heads, head_dim), dtype=np.float64)
        vs = np.empty((k_len, kv_heads, head_dim), dtype=np.float64)
        for kp in range(k_len):
            blk = int(bt_np[r, kp // block_size])
            off = kp % block_size
            if layout == "nhd":
                ks[kp] = kc_np[blk, off]
                vs[kp] = vc_np[blk, off]
            else:
                ks[kp] = kc_np[blk, :, off, :]
                vs[kp] = vc_np[blk, :, off, :]
        for qi in range(q_len):
            tok = qs + qi
            q_abs = (k_len - q_len) + qi
            vis = np.ones((k_len,), dtype=np.bool_)
            idx = np.arange(k_len, dtype=np.int64)
            if req_causal:
                vis &= (idx <= q_abs)
            if win_left >= 0:
                vis &= (idx >= q_abs - win_left)
            if win_right >= 0:
                vis &= (idx <= q_abs + win_right)
            if not np.any(vis):
                out[tok] = 0.0
                lse[:, tok] = np.inf
                continue
            for h in range(num_heads):
                kh = h // repeats
                s = (ks[:, kh] @ q_np[tok, h].astype(np.float64)) * scale
                if softcap > 0.0:
                    s = softcap * np.tanh(s / softcap)
                s_vis = s[vis]
                m = np.max(s_vis)
                ex = np.exp(s_vis - m)
                denom = np.sum(ex)
                lse[h, tok] = np.float32(m + np.log(denom))
                out[tok, h] = (ex / denom) @ vs[vis, kh]
    return out, lse


class TestPagedAttentionLSE(unittest.TestCase):
    def test_cpu_reshape_and_cache_separate(self):
        rng = np.random.RandomState(11)
        with jt.flag_scope(use_cuda=0):
            for layout in ("nhd", "hnd"):
                k_np = rng.randn(5, 2, 16).astype(np.float32)
                v_np = rng.randn(5, 2, 16).astype(np.float32)
                slots_np = np.array([2, -1, 7, 100, 0], dtype=np.int64)
                cache_shape = (3, 4, 2, 16) if layout == "nhd" else (3, 2, 4, 16)

                kc = jt.zeros(cache_shape, dtype="float32")
                vc = jt.zeros(cache_shape, dtype="float32")
                kc_out, vc_out = jt.nn.reshape_and_cache_separate(
                    jt.array(k_np), jt.array(v_np), kc, vc, jt.array(slots_np, dtype="int64"),
                    layout="auto", inplace=False,
                )
                np.testing.assert_array_equal(kc.numpy(), np.zeros(cache_shape, dtype=np.float32))
                np.testing.assert_array_equal(vc.numpy(), np.zeros(cache_shape, dtype=np.float32))

                with jt.no_grad():
                    rk, rv = jt.nn.reshape_and_cache_separate(
                        jt.array(k_np), jt.array(v_np), kc, vc, jt.array(slots_np, dtype="int64"),
                        layout=layout, inplace=True,
                    )
                self.assertIs(rk, kc)
                self.assertIs(rv, vc)
                np.testing.assert_array_equal(kc.numpy(), kc_out.numpy())
                np.testing.assert_array_equal(vc.numpy(), vc_out.numpy())
                for tok, s in enumerate(slots_np):
                    if 0 <= s < 12:
                        b, o = divmod(int(s), 4)
                        if layout == "nhd":
                            np.testing.assert_array_equal(kc.numpy()[b, o], k_np[tok])
                            np.testing.assert_array_equal(vc.numpy()[b, o], v_np[tok])
                        else:
                            np.testing.assert_array_equal(kc.numpy()[b, :, o, :], k_np[tok])
                            np.testing.assert_array_equal(vc.numpy()[b, :, o, :], v_np[tok])

            with jt.no_grad():
                # Ambiguous auto layout (block_size == kv_heads == 4) must raise ValueError
                with self.assertRaises(ValueError):
                    jt.nn.reshape_and_cache_separate(
                        jt.zeros((2, 4, 8)), jt.zeros((2, 4, 8)),
                        jt.zeros((2, 4, 4, 8)), jt.zeros((2, 4, 4, 8)),
                        jt.array([0, 1], dtype="int32"), layout="auto",
                    )

                # Same tensor or overlapping non-contiguous views must raise ValueError;
                # disjoint split views of a 5D pool (both single-block and multi-block) must succeed.
                dup = jt.zeros((2, 4, 2, 8))
                with self.assertRaises(ValueError):
                    jt.nn.reshape_and_cache_separate(
                        jt.zeros((1, 2, 8)), jt.zeros((1, 2, 8)),
                        dup, dup, jt.array([0], dtype="int32"), layout="nhd",
                    )
                for do_sync in (False, True):
                    pool_ov = jt.zeros((3, 2, 2, 1, 1), dtype="float32")
                    if do_sync:
                        pool_ov.sync()
                    kc_ov, vc_ov = pool_ov[:, 0], pool_ov[:, 0]
                    with self.assertRaises(ValueError):
                        jt.nn.reshape_and_cache_separate(
                            jt.array([[[2.0]], [[3.0]]], dtype="float32"),
                            jt.array([[[5.0]], [[6.0]]], dtype="float32"),
                            kc_ov, vc_ov, jt.array([0, 1], dtype="int32"), layout="nhd",
                        )

                    for num_b in (1, 3):
                        pool_ok = jt.zeros((num_b, 2, 2, 1, 1), dtype="float32")
                        if do_sync:
                            pool_ok.sync()
                        kc_ok, vc_ok = pool_ok[:, 0], pool_ok[:, 1]
                        jt.nn.reshape_and_cache_separate(
                            jt.array([[[2.0]], [[3.0]]], dtype="float32"),
                            jt.array([[[5.0]], [[6.0]]], dtype="float32"),
                            kc_ok, vc_ok, jt.array([0, 1], dtype="int32"), layout="nhd",
                        )
                        np.testing.assert_array_equal(
                            kc_ok.numpy()[0, :, 0, 0], np.array([2.0, 3.0], dtype=np.float32)
                        )
                        np.testing.assert_array_equal(
                            vc_ok.numpy()[0, :, 0, 0], np.array([5.0, 6.0], dtype=np.float32)
                        )

                # In-place cache scatter on CPU preserves DLPack physical storage & lazy readers
                k_ext = np.full((1, 2, 1, 2), 7.0, dtype=np.float32)
                v_ext = np.full((1, 2, 1, 2), 9.0, dtype=np.float32)
                kc_dl = jt.from_dlpack(k_ext, copy=False)
                vc_dl = jt.from_dlpack(v_ext, copy=False)
                kc_dl.sync()
                vc_dl.sync()
                ptr_k0 = int(kc_dl._mem_ptr_now)
                ptr_v0 = int(vc_dl._mem_ptr_now)
                old_k_reader = kc_dl.sum()
                jt.nn.reshape_and_cache_separate(
                    jt.array([[[2.0, 3.0]]], dtype="float32"),
                    jt.array([[[4.0, 5.0]]], dtype="float32"),
                    kc_dl, vc_dl, jt.array([0], dtype="int32"), layout="nhd",
                )
                self.assertEqual(int(kc_dl._mem_ptr_now), ptr_k0)
                self.assertEqual(int(vc_dl._mem_ptr_now), ptr_v0)
                np.testing.assert_array_equal(k_ext[0, 0, 0], np.array([2.0, 3.0], dtype=np.float32))
                np.testing.assert_array_equal(v_ext[0, 0, 0], np.array([4.0, 5.0], dtype=np.float32))
                self.assertAlmostEqual(float(old_k_reader.numpy()), 28.0, places=5)

    def test_cpu_paged_attention_lse_contracts_and_autograd(self):
        rng = np.random.RandomState(23)
        with jt.flag_scope(use_cuda=0):
            # Test NHD & HND, causal + non-causal, Q>K empty prefix, sliding window,
            # softcap=50, dynamic_causal, strided block_table, preallocated out
            for layout in ("nhd", "hnd"):
                num_blocks, block_size, kv_heads, num_heads, head_dim = 6, 4, 2, 4, 16
                c_shape = (num_blocks, block_size, kv_heads, head_dim) if layout == "nhd" else (
                    num_blocks, kv_heads, block_size, head_dim
                )
                kc_np = rng.randn(*c_shape).astype(np.float32) * 0.5
                vc_np = rng.randn(*c_shape).astype(np.float32) * 0.5
                # Req 0: Lq=5 > Lk=3 (first 2 rows have NO visible keys under causal -> out=0, lse=+inf!)
                # Req 1: Lq=1, Lk=7 (decode)
                # Req 2: Lq=3, Lk=0 (all rows empty -> out=0, lse=+inf!)
                cu_np = np.array([0, 5, 6, 9], dtype=np.int32)
                sl_np = np.array([3, 7, 0], dtype=np.int32)
                bt_wide = np.array([[4, 1, 99, 99], [2, 5, 99, 99], [0, 0, 99, 99]], dtype=np.int32)
                bt_np = bt_wide[:, :2]
                q_np = rng.randn(9, num_heads, head_dim).astype(np.float32) * 0.5
                scale = head_dim ** -0.5

                q_jt = jt.array(q_np)
                kc_jt = jt.array(kc_np)
                vc_jt = jt.array(vc_np)
                cu_jt = jt.array(cu_np, dtype="int32")
                sl_jt = jt.array(sl_np, dtype="int32")
                bt_strided = jt.array(bt_wide, dtype="int32")[:, :2]

                for causal, win, softcap, dyn in (
                    (True, (-1, -1), 0.0, None),
                    (True, (2, 0), 0.0, None),
                    (True, (-1, -1), 50.0, None),
                    (False, (1, 1), 0.0, None),
                    (True, (-1, -1), 0.0, np.array([True, False, True], dtype=np.bool_)),
                ):
                    dc_jt = jt.array(dyn, dtype="bool") if dyn is not None else None
                    with jt.no_grad():
                        out_jt, lse_jt = jt.nn.paged_attention_lse(
                            q_jt, kc_jt, vc_jt, cu_jt, sl_jt, bt_strided,
                            scale=scale, causal=causal, window_size=win,
                            softcap=softcap, return_lse=True, layout=layout,
                            dynamic_causal=dc_jt, check_bounds=True,
                        )
                    ref_out, ref_lse = _ref_paged_attention_lse(
                        q_np, kc_np, vc_np, cu_np, sl_np, bt_np,
                        scale=scale, causal=causal, window_size=win,
                        softcap=softcap, layout=layout, dynamic_causal=dyn,
                    )
                    np.testing.assert_allclose(out_jt.numpy(), ref_out.astype(np.float32), rtol=1e-4, atol=1e-5)
                    self.assertEqual(str(lse_jt.dtype), "float32")
                    self.assertEqual(tuple(lse_jt.shape), (num_heads, 9))
                    inf_mask = np.isposinf(ref_lse)
                    self.assertTrue(np.all(np.isposinf(lse_jt.numpy()[inf_mask])))
                    np.testing.assert_allclose(lse_jt.numpy()[~inf_mask], ref_lse[~inf_mask], rtol=1e-4, atol=1e-5)

            # Autograd finite-difference check (including Q>K masked rows & softcap)
            q_base = rng.randn(3, 2, 4).astype(np.float64) * 0.4
            k_base = rng.randn(2, 4, 2, 4).astype(np.float64) * 0.4
            v_base = rng.randn(2, 4, 2, 4).astype(np.float64) * 0.4
            qg = jt.array(q_base.copy(), dtype="float64")
            kg = jt.array(k_base.copy(), dtype="float64")
            vg = jt.array(v_base.copy(), dtype="float64")
            qg.requires_grad = True
            kg.requires_grad = True
            vg.requires_grad = True
            cu_g = jt.array([0, 3], dtype="int32")
            sl_g = jt.array([2], dtype="int32")  # Q=3 > K=2 => row 0 fully masked, rows 1-2 active
            bt_g = jt.array([[1]], dtype="int32")
            og = jt.nn.paged_attention_lse(
                qg, kg, vg, cu_g, sl_g, bt_g,
                causal=True, softcap=50.0, layout="nhd",
            )
            np.testing.assert_array_equal(og.numpy()[0], np.zeros((2, 4), dtype=np.float64))
            gq, gk, gv = jt.grad((og * og).sum(), [qg, kg, vg])
            gq_np, gk_np, gv_np = gq.numpy(), gk.numpy(), gv.numpy()
            np.testing.assert_array_equal(gq_np[0], np.zeros((2, 4), dtype=np.float64))

            def _loss_fn(qa, ka, va):
                with jt.no_grad():
                    oo = jt.nn.paged_attention_lse(
                        jt.array(qa, dtype="float64"),
                        jt.array(ka, dtype="float64"),
                        jt.array(va, dtype="float64"),
                        cu_g, sl_g, bt_g,
                        causal=True, softcap=50.0, layout="nhd",
                    ).numpy()
                return float(np.sum(oo * oo))

            eps_fd = 1e-6
            for idx_q in ((1, 0, 2), (2, 1, 3)):
                qp, qm = q_base.copy(), q_base.copy()
                qp[idx_q] += eps_fd
                qm[idx_q] -= eps_fd
                fd = (_loss_fn(qp, k_base, v_base) - _loss_fn(qm, k_base, v_base)) / (2.0 * eps_fd)
                self.assertAlmostEqual(float(gq_np[idx_q]), fd, places=5)
            for idx_kv in ((1, 0, 0, 1), (1, 1, 1, 2)):
                kp, km = k_base.copy(), k_base.copy()
                kp[idx_kv] += eps_fd
                km[idx_kv] -= eps_fd
                fd_k = (_loss_fn(q_base, kp, v_base) - _loss_fn(q_base, km, v_base)) / (2.0 * eps_fd)
                self.assertAlmostEqual(float(gk_np[idx_kv]), fd_k, places=5)
                vp, vm = v_base.copy(), v_base.copy()
                vp[idx_kv] += eps_fd
                vm[idx_kv] -= eps_fd
                fd_v = (_loss_fn(q_base, k_base, vp) - _loss_fn(q_base, k_base, vm)) / (2.0 * eps_fd)
                self.assertAlmostEqual(float(gv_np[idx_kv]), fd_v, places=5)

            # CPU preallocated out preserves DLPack physical buffer & lazy readers
            out_ext = np.full((1, 1, 2), 7.0, dtype=np.float32)
            out_dl = jt.from_dlpack(out_ext, copy=False)
            out_dl.sync()
            out_ptr0 = int(out_dl._mem_ptr_now)
            old_out_reader = out_dl.sum()
            with jt.no_grad():
                ret_dl = jt.nn.paged_attention_lse(
                    jt.array([[[1.0, 0.0]]], dtype="float32"),
                    jt.array([[[[1.0, 0.0]]]], dtype="float32"),
                    jt.array([[[[2.0, 3.0]]]], dtype="float32"),
                    jt.array([0, 1], dtype="int32"),
                    jt.array([1], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    causal=True, layout="nhd", out=out_dl,
                )
            self.assertIs(ret_dl, out_dl)
            self.assertEqual(int(out_dl._mem_ptr_now), out_ptr0)
            np.testing.assert_allclose(out_ext[0, 0], np.array([2.0, 3.0], dtype=np.float32), atol=1e-5)
            self.assertAlmostEqual(float(old_out_reader.numpy()), 14.0, places=5)

            # Extreme window_right=INT64_MAX must not overflow on CPU
            int64_max = (1 << 63) - 1
            with jt.no_grad():
                o_win, l_win = jt.nn.paged_attention_lse(
                    jt.zeros((1, 1, 1), dtype="float32"),
                    jt.zeros((1, 2, 1, 1), dtype="float32"),
                    jt.array([[[[2.0]], [[4.0]]]], dtype="float32"),
                    jt.array([0, 1], dtype="int32"),
                    jt.array([2], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    causal=False, window_size=(-1, int64_max), return_lse=True, layout="nhd",
                )
            np.testing.assert_allclose(o_win.numpy(), np.array([[[3.0]]], dtype=np.float32), atol=1e-5)
            np.testing.assert_allclose(l_win.numpy(), np.array([[math.log(2.0)]], dtype=np.float32), atol=1e-5)

            # Masked NaN in V or K (window/causal mask) must not contaminate forward OR backward dQ/dK
            for corrupt_k, corrupt_v in ((False, True), (True, False), (True, True)):
                qm = jt.array([[[1.0]]], dtype="float64")
                km_np = np.array([[[[0.0]], [[1.0]], [[2.0]]]], dtype=np.float64)
                vm_np = np.array([[[[3.0]], [[4.0]], [[5.0]]]], dtype=np.float64)
                if corrupt_k:
                    km_np[0, 0, 0, 0] = np.nan
                if corrupt_v:
                    vm_np[0, 0, 0, 0] = np.nan
                km = jt.array(km_np, dtype="float64")
                vm = jt.array(vm_np, dtype="float64")
                qm.requires_grad = True
                km.requires_grad = True
                vm.requires_grad = True
                om = jt.nn.paged_attention_lse(
                    qm, km, vm,
                    jt.array([0, 1], dtype="int32"),
                    jt.array([3], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    scale=1.0, causal=True, window_size=(1, 0), layout="nhd",
                )
                np.testing.assert_allclose(om.numpy()[0, 0, 0], 4.0 + 1.0 / (1.0 + math.exp(-1.0)), rtol=1e-6, atol=1e-6)
                dqm, dkm, dvm = jt.grad(om.sum(), [qm, km, vm])
                p_ref = 1.0 / (1.0 + math.exp(-1.0))
                dq_ref = p_ref * (1.0 - p_ref)
                np.testing.assert_allclose(dqm.numpy()[0, 0, 0], dq_ref, rtol=1e-6, atol=1e-6)
                self.assertEqual(float(dkm.numpy()[0, 0, 0, 0]), 0.0)
                self.assertEqual(float(dvm.numpy()[0, 0, 0, 0]), 0.0)
                np.testing.assert_allclose(dkm.numpy()[0, 1, 0, 0], -dq_ref, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(dkm.numpy()[0, 2, 0, 0], dq_ref, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(dvm.numpy()[0, 1, 0, 0], 1.0 - p_ref, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(dvm.numpy()[0, 2, 0, 0], p_ref, rtol=1e-6, atol=1e-6)

            # Masked NaN in V (causal mask & invalid page) must not contaminate valid row 0
            with jt.no_grad():
                o_nanv = jt.nn.paged_attention_lse(
                    jt.zeros((2, 1, 1), dtype="float32"),
                    jt.zeros((1, 2, 1, 1), dtype="float32"),
                    jt.array([[[[2.0]], [[float("nan")]]]], dtype="float32"),
                    jt.array([0, 2], dtype="int32"),
                    jt.array([2], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    causal=True, layout="nhd",
                )
            np.testing.assert_allclose(o_nanv.numpy()[0, 0, 0], 2.0, atol=1e-5)
            self.assertTrue(np.isnan(o_nanv.numpy()[1, 0, 0]))

            # Unified non-finite logit semantics on CPU (all -inf, +inf, NaN)
            for k_val, expect_lse in ((float("-inf"), float("-inf")), (float("inf"), float("inf")), (float("nan"), float("nan"))):
                with jt.no_grad():
                    o_nf, l_nf = jt.nn.paged_attention_lse(
                        jt.ones((1, 1, 1), dtype="float32"),
                        jt.full((1, 1, 1, 1), k_val, dtype="float32"),
                        jt.full((1, 1, 1, 1), 2.0, dtype="float32"),
                        jt.array([0, 1], dtype="int32"),
                        jt.array([1], dtype="int32"),
                        jt.array([[0]], dtype="int32"),
                        causal=False, return_lse=True, layout="nhd",
                    )
                self.assertTrue(np.isnan(o_nf.numpy()[0, 0, 0]))
                if math.isnan(expect_lse):
                    self.assertTrue(np.isnan(l_nf.numpy()[0, 0]))
                else:
                    self.assertEqual(float(l_nf.numpy()[0, 0]), expect_lse)

            # check_bounds catches int64 wrap-around non-monotonic cu_seqlens_q
            with self.assertRaises(ValueError):
                jt.nn.paged_attention_lse(
                    jt.zeros((1, 1, 2), dtype="float32"),
                    jt.zeros((1, 2, 1, 2), dtype="float32"),
                    jt.zeros((1, 2, 1, 2), dtype="float32"),
                    jt.array([0, int64_max, -2, 1], dtype="int64"),
                    jt.array([1, 1, 1], dtype="int32"),
                    jt.array([[0], [0], [0]], dtype="int32"),
                    check_bounds=True,
                )

            # Pending jt.code output aliasing input via independent DLPack must be rejected
            buf_pend = np.zeros((1, 1, 2), dtype=np.float32)
            q_dl = jt.from_dlpack(buf_pend, copy=False)
            o_dl = jt.from_dlpack(buf_pend, copy=False)
            q_dl.sync()
            o_dl.sync()
            pending_out = jt.code(
                [o_dl], [o_dl],
                cpu_src="for (int i = 0; i < out0->num; ++i) out0_p[i] = in0_p[i];",
                data={"_order_prepared_storage_writes": 1},
            )[0]
            with self.assertRaises(ValueError):
                jt.nn.paged_attention_lse(
                    q_dl,
                    jt.zeros((1, 2, 1, 2), dtype="float32"),
                    jt.zeros((1, 2, 1, 2), dtype="float32"),
                    jt.array([0, 1], dtype="int32"),
                    jt.array([1], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    out=pending_out,
                )

            # Empty query preserves autograd connectivity and AMP 5/6 dtype
            qe = jt.empty((0, 2, 8), dtype="float32")
            qe.requires_grad = True
            ke = jt.zeros((1, 4, 2, 8), dtype="float32")
            ve = jt.zeros((1, 4, 2, 8), dtype="float32")
            for amp_level in (0, 5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    oe, le = jt.nn.paged_attention_lse(
                        qe, ke, ve,
                        jt.array([0], dtype="int32"),
                        jt.empty((0,), dtype="int32"),
                        jt.empty((0, 1), dtype="int32"),
                        return_lse=True,
                    )
                    self.assertEqual(str(oe.dtype), "float32")
                    self.assertEqual(tuple(le.shape), (2, 0))
                    self.assertIsNotNone(jt.core.grad_optional(oe.sum(), [qe])[0])

            # Validation errors: out overlapping query and out-of-range page when check_bounds=True
            q_v = jt.zeros((2, 2, 8), dtype="float32")
            with self.assertRaises(ValueError):
                jt.nn.paged_attention_lse(
                    q_v, ke, ve, jt.array([0, 2], dtype="int32"),
                    jt.array([2], dtype="int32"), jt.array([[0]], dtype="int32"),
                    out=q_v,
                )
            with self.assertRaises(ValueError):
                jt.nn.paged_attention_lse(
                    q_v, ke, ve, jt.array([0, 2], dtype="int32"),
                    jt.array([2], dtype="int32"), jt.array([[5]], dtype="int32"),
                    check_bounds=True,
                )

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_cuda_dispatch_and_parity(self):
        import jittor.backends.cuda.kernels.nn.paged_attention_lse_cuda as cuda_mod

        rng = np.random.RandomState(37)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_sc = cuda_mod._reshape_and_cache_separate_cuda.__wrapped__
            raw_at = cuda_mod._paged_attention_lse_cuda.__wrapped__

            # 1. Verify real kernel selection and spy hits on synced root buffers
            k_s = jt.array(rng.randn(4, 2, 64).astype(np.float32)).bfloat16()
            v_s = jt.array(rng.randn(4, 2, 64).astype(np.float32)).bfloat16()
            kc = jt.zeros((4, 8, 2, 64), dtype="bfloat16")
            vc = jt.zeros((4, 8, 2, 64), dtype="bfloat16")
            slots = jt.array([0, 5, -1, 17], dtype="int64")
            kc.sync()
            vc.sync()
            self.assertIs(
                select_kernel("nn.reshape_and_cache_separate_cuda", k_s, v_s, kc, vc, slots),
                raw_sc,
            )

            hits = []

            def _spy(name, fn):
                def _wrapped(*args, **kwargs):
                    res = fn(*args, **kwargs)
                    if res is not None:
                        hits.append(name)
                    return res
                return _wrapped

            with override_kernel("nn.reshape_and_cache_separate_cuda", "cuda", _spy("sc", raw_sc)):
                jt.nn.reshape_and_cache_separate(k_s, v_s, kc, vc, slots, layout="nhd")
            self.assertEqual(hits, ["sc"])

            # 2. CPU vs CUDA parity across NHD/HND, FP16/BF16/FP32, head_dim=128 & 320 (>256),
            #    Q>K masked rows, sliding window, softcap=50, dynamic_causal, and bound out
            for dtype, tol in (("float32", 1e-4), ("float16", 2e-2), ("bfloat16", 3e-2)):
                for layout in ("nhd", "hnd"):
                    for head_dim in (64, 128, 320):
                        num_blocks, block_size, kv_heads, num_heads = 5, 4, 2, 4
                        c_shape = (num_blocks, block_size, kv_heads, head_dim) if layout == "nhd" else (
                            num_blocks, kv_heads, block_size, head_dim
                        )
                        q_np = (rng.randn(7, num_heads, head_dim) * 0.4).astype(np.float32)
                        kc_np = (rng.randn(*c_shape) * 0.4).astype(np.float32)
                        vc_np = (rng.randn(*c_shape) * 0.4).astype(np.float32)
                        cu_np = np.array([0, 4, 5, 7], dtype=np.int32)
                        sl_np = np.array([2, 9, 0], dtype=np.int32)  # req 0: Q=4 > K=2; req 1: decode; req 2: empty
                        bt_np = np.array([[3, 1, 0], [4, 2, 0], [0, 0, 0]], dtype=np.int32)
                        dc_np = np.array([True, False, True], dtype=np.bool_)
                        scale = head_dim ** -0.5

                        with jt.flag_scope(use_cuda=0):
                            o_cpu, l_cpu = jt.nn.paged_attention_lse(
                                jt.array(q_np).cast(dtype),
                                jt.array(kc_np).cast(dtype),
                                jt.array(vc_np).cast(dtype),
                                jt.array(cu_np, dtype="int32"),
                                jt.array(sl_np, dtype="int32"),
                                jt.array(bt_np, dtype="int32"),
                                scale=scale, causal=True, window_size=(3, 0),
                                softcap=50.0, return_lse=True, layout=layout,
                                dynamic_causal=jt.array(dc_np, dtype="bool"),
                            )
                            o_cpu_np = o_cpu.float32().numpy()
                            l_cpu_np = l_cpu.numpy()

                        out_gpu = jt.full((7, num_heads, head_dim), 7.0, dtype=dtype)
                        out_gpu.sync()
                        # Lazy reader of out_gpu before overwrite must observe old value 7.0
                        old_reader = out_gpu.float32().sum()
                        hits.clear()
                        with override_kernel("nn.paged_attention_lse_cuda", "cuda", _spy("attn", raw_at)):
                            o_gpu, l_gpu = jt.nn.paged_attention_lse(
                                jt.array(q_np).cast(dtype),
                                jt.array(kc_np).cast(dtype),
                                jt.array(vc_np).cast(dtype),
                                jt.array(cu_np, dtype="int32"),
                                jt.array(sl_np, dtype="int32"),
                                jt.array(bt_np, dtype="int32"),
                                scale=scale, causal=True, window_size=(3, 0),
                                softcap=50.0, return_lse=True, layout=layout,
                                dynamic_causal=jt.array(dc_np, dtype="bool"),
                                out=out_gpu,
                            )
                        self.assertEqual(hits, ["attn"])
                        self.assertIs(o_gpu, out_gpu)
                        self.assertAlmostEqual(float(old_reader.numpy()), 7.0 * 7 * num_heads * head_dim, delta=1e-1)
                        np.testing.assert_allclose(o_gpu.float32().numpy(), o_cpu_np, rtol=tol, atol=tol)
                        inf_m = np.isposinf(l_cpu_np)
                        self.assertTrue(np.all(np.isposinf(l_gpu.numpy()[inf_m])))
                        np.testing.assert_allclose(l_gpu.numpy()[~inf_m], l_cpu_np[~inf_m], rtol=tol, atol=tol)

            # 3. CUDA extreme window_right=INT64_MAX & non-finite logits parity for both head_dim <= 256 and > 256
            int64_max = (1 << 63) - 1
            for hdim in (64, 320):
                o_gw, l_gw = jt.nn.paged_attention_lse(
                    jt.zeros((1, 1, hdim), dtype="float32"),
                    jt.zeros((1, 2, 1, hdim), dtype="float32"),
                    jt.array(
                        np.concatenate([np.full((1, 1, 1, hdim), 2.0, dtype=np.float32),
                                        np.full((1, 1, 1, hdim), 4.0, dtype=np.float32)], axis=1)
                    ),
                    jt.array([0, 1], dtype="int32"),
                    jt.array([2], dtype="int32"),
                    jt.array([[0]], dtype="int32"),
                    causal=False, window_size=(-1, int64_max), return_lse=True, layout="nhd",
                )
                np.testing.assert_allclose(o_gw.numpy(), np.full((1, 1, hdim), 3.0, dtype=np.float32), atol=1e-4)
                np.testing.assert_allclose(l_gw.numpy(), np.array([[math.log(2.0)]], dtype=np.float32), atol=1e-4)

                for k_val, expect_lse in ((float("-inf"), float("-inf")), (float("inf"), float("inf")), (float("nan"), float("nan"))):
                    o_gnf, l_gnf = jt.nn.paged_attention_lse(
                        jt.ones((1, 1, hdim), dtype="float32"),
                        jt.full((1, 1, 1, hdim), k_val, dtype="float32"),
                        jt.full((1, 1, 1, hdim), 2.0, dtype="float32"),
                        jt.array([0, 1], dtype="int32"),
                        jt.array([1], dtype="int32"),
                        jt.array([[0]], dtype="int32"),
                        causal=False, return_lse=True, layout="nhd",
                    )
                    self.assertTrue(np.all(np.isnan(o_gnf.numpy())))
                    if math.isnan(expect_lse):
                        self.assertTrue(np.isnan(l_gnf.numpy()[0, 0]))
                    else:
                        self.assertEqual(float(l_gnf.numpy()[0, 0]), expect_lse)

    def test_review_regressions_cpu_and_cuda(self):
        devices = [0, 1] if jt.has_cuda else [0]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                # P1-1: invalid/expanded v_cache rejected BEFORE k_cache is mutated
                with jt.no_grad():
                    k_orig = jt.full((2, 2, 1, 4), 7.0, dtype="float32")
                    k_orig.sync()
                    v_exp = jt.zeros((1, 2, 1, 4), dtype="float32").expand(2, 2, 1, 4)
                    with self.assertRaises(ValueError):
                        jt.nn.reshape_and_cache_separate(
                            jt.ones((1, 1, 4), dtype="float32"),
                            jt.ones((1, 1, 4), dtype="float32"),
                            k_orig,
                            v_exp,
                            jt.array([0], dtype="int64"),
                            layout="nhd",
                            inplace=True,
                        )
                    np.testing.assert_array_equal(
                        k_orig.numpy(), np.full((2, 2, 1, 4), 7.0, dtype=np.float32)
                    )

                # P1-2: trainable caches / preallocated out rejected outside no_grad; preserved inside no_grad
                kc_tr = jt.zeros((1, 2, 1, 4), dtype="float32")
                vc_tr = jt.zeros((1, 2, 1, 4), dtype="float32")
                kc_tr.requires_grad = True
                vc_tr.requires_grad = True
                with self.assertRaises(RuntimeError):
                    jt.nn.reshape_and_cache_separate(
                        jt.ones((1, 1, 4), dtype="float32"),
                        jt.ones((1, 1, 4), dtype="float32"),
                        kc_tr, vc_tr, jt.array([0], dtype="int64"), layout="nhd", inplace=True,
                    )
                with jt.no_grad():
                    jt.nn.reshape_and_cache_separate(
                        jt.ones((1, 1, 4), dtype="float32"),
                        jt.ones((1, 1, 4), dtype="float32"),
                        kc_tr, vc_tr, jt.array([0], dtype="int64"), layout="nhd", inplace=True,
                    )
                    self.assertTrue(bool(kc_tr.requires_grad))
                    self.assertTrue(bool(vc_tr.requires_grad))

                out_tr = jt.zeros((1, 1, 4), dtype="float32")
                out_tr.requires_grad = True
                q1 = jt.ones((1, 1, 4), dtype="float32").stop_grad()
                with self.assertRaises(ValueError):
                    jt.nn.paged_attention_lse(
                        q1, kc_tr.detach(), vc_tr.detach(),
                        jt.array([0, 1], dtype="int32"), jt.array([1], dtype="int32"),
                        jt.array([[0]], dtype="int32"), out=out_tr, layout="nhd",
                    )
                with jt.no_grad():
                    jt.nn.paged_attention_lse(
                        q1, kc_tr.detach(), vc_tr.detach(),
                        jt.array([0, 1], dtype="int32"), jt.array([1], dtype="int32"),
                        jt.array([[0]], dtype="int32"), out=out_tr, layout="nhd",
                    )
                    self.assertTrue(bool(out_tr.requires_grad))

                # P1-3: duplicate active slots deterministically follow last-token-wins across K & V
                with jt.no_grad():
                    dup_slots = jt.array([1, 1, 0, 1], dtype="int64")
                    k_d = jt.array(
                        np.stack([np.full((2, 8), float(i + 1), dtype=np.float32) for i in range(4)]),
                        dtype="float32",
                    )
                    v_d = jt.array(
                        np.stack([np.full((2, 8), float(i + 10), dtype=np.float32) for i in range(4)]),
                        dtype="float32",
                    )
                    for _ in range(5):
                        kc_d = jt.zeros((1, 2, 2, 8), dtype="float32")
                        vc_d = jt.zeros((1, 2, 2, 8), dtype="float32")
                        jt.nn.reshape_and_cache_separate(k_d, v_d, kc_d, vc_d, dup_slots, layout="nhd")
                        np.testing.assert_array_equal(kc_d.numpy()[0, 0], np.full((2, 8), 3.0, dtype=np.float32))
                        np.testing.assert_array_equal(vc_d.numpy()[0, 0], np.full((2, 8), 12.0, dtype=np.float32))
                        np.testing.assert_array_equal(kc_d.numpy()[0, 1], np.full((2, 8), 4.0, dtype=np.float32))
                        np.testing.assert_array_equal(vc_d.numpy()[0, 1], np.full((2, 8), 13.0, dtype=np.float32))

                # P1-6: normalized value accumulation does not overflow on extreme finite V=2e38 (<=256 and >256)
                with jt.no_grad():
                    for hdim in (16, 320):
                        o_ext = jt.nn.paged_attention_lse(
                            jt.zeros((1, 1, hdim), dtype="float32"),
                            jt.zeros((1, 2, 1, hdim), dtype="float32"),
                            jt.full((1, 2, 1, hdim), 2e38, dtype="float32"),
                            jt.array([0, 1], dtype="int32"),
                            jt.array([2], dtype="int32"),
                            jt.array([[0]], dtype="int32"),
                            causal=False, layout="nhd",
                        )
                        np.testing.assert_allclose(
                            o_ext.numpy(), np.full((1, 1, hdim), 2e38, dtype=np.float32), rtol=1e-5, atol=0.0
                        )

        # P1-5: mixed finite and -inf visible logits yield finite dQ in autograd
        with jt.flag_scope(use_cuda=0):
            q_mix = jt.array(np.array([[[1.0]]], dtype=np.float32))
            q_mix.requires_grad = True
            k_mix = jt.array(np.array([[[[0.0]], [[float("-inf")]]]], dtype=np.float32))
            v_mix = jt.array(np.array([[[[3.0]], [[7.0]]]], dtype=np.float32))
            o_mix = jt.nn.paged_attention_lse(
                q_mix, k_mix, v_mix,
                jt.array([0, 1], dtype="int32"), jt.array([2], dtype="int32"),
                jt.array([[0]], dtype="int32"),
                scale=1.0, causal=False, layout="nhd",
            )
            np.testing.assert_allclose(o_mix.numpy(), np.array([[[3.0]]], dtype=np.float32), atol=1e-6)
            dq_mix = jt.grad(o_mix.sum(), q_mix).numpy()
            self.assertTrue(np.all(np.isfinite(dq_mix)))
            np.testing.assert_allclose(dq_mix, np.zeros_like(dq_mix), atol=1e-6)


if __name__ == "__main__":
    unittest.main()


def test_paged_attention_lse_softcap_inf_key_backward_and_fltmax_cuda(monkeypatch):
    import importlib
    pal_mod = importlib.import_module("jittor.nn.paged_attention_lse")

    # P2-1: exact strided overlap validator accepts valid interleaved non-overlapping layout
    # and rejects overlapping layouts (plus fail-closed on uninspectable strides).
    assert pal_mod._strides_are_non_overlapping((1, 3, 1, 2), (8, 2, 2, 3)) is True
    assert pal_mod._strides_are_non_overlapping((1, 4, 1, 3), (12, 2, 2, 3)) is False
    assert pal_mod._strides_are_non_overlapping((2, 3), (0, 1)) is False

    # P1-2 / P2-2: softcap with infinite visible keys must match exact analytical forward, LSE, and dQ.
    for inf_val, s1_sat in ((float("-inf"), -1.0), (float("inf"), 1.0)):
        q = jt.array(np.array([[[1.0]]], dtype=np.float32)).start_grad()
        kc = jt.array(np.array([[[[0.5]], [[inf_val]]]], dtype=np.float32)).stop_grad()
        vc = jt.array(np.array([[[[3.0]], [[7.0]]]], dtype=np.float32)).stop_grad()
        bt = jt.array(np.array([[0]], dtype=np.int32)).stop_grad()
        sl = jt.array(np.array([2], dtype=np.int32)).stop_grad()
        cu = jt.array(np.array([0, 1], dtype=np.int32)).stop_grad()
        out, lse = jt.nn.paged_attention_lse(
            q, kc, vc, cu, sl, bt, scale=1.0,
            causal=False, softcap=1.0, return_lse=True,
        )
        s0 = float(np.tanh(0.5))
        lse_ref = float(np.log(np.exp(s0) + np.exp(s1_sat)))
        p0 = float(np.exp(s0 - lse_ref))
        p1 = 1.0 - p0
        out_ref = p0 * 3.0 + p1 * 7.0
        dq_ref = p0 * p1 * (3.0 - 7.0) * (1.0 - s0 * s0) * 0.5
        np.testing.assert_allclose(out.numpy(), np.array([[[out_ref]]], dtype=np.float32), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lse.numpy(), np.array([[lse_ref]], dtype=np.float32), rtol=1e-5, atol=1e-5)
        dq = jt.grad(out.sum(), q).numpy()
        assert np.all(np.isfinite(dq)), f"Non-finite dQ with softcap and {inf_val} key: {dq}"
        np.testing.assert_allclose(dq, np.array([[[dq_ref]]], dtype=np.float32), rtol=1e-5, atol=1e-5)

    if jt.has_cuda:
        import importlib
        pal_mod = importlib.import_module("jittor.nn.paged_attention_lse")
        hits = {"attn": 0, "scatter": 0}
        orig_sel = pal_mod.select_kernel
        def spy_sel(name, *tensors):
            k = orig_sel(name, *tensors)
            if k is not None and "paged_attention_lse" in name:
                def w(*a, **kw):
                    r = k(*a, **kw)
                    assert r is not None
                    hits["attn"] += 1
                    return r
                return w
            if k is not None and "reshape_and_cache_separate" in name:
                def w(*a, **kw):
                    r = k(*a, **kw)
                    assert r is not None
                    hits["scatter"] += 1
                    return r
                return w
            return k
        monkeypatch.setattr(pal_mod, "select_kernel", spy_sel)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # P1-3: 6 equal-logit keys with FLT_MAX values must stay finite (not +inf)
            # across both head_dim <= 256 (fast path) and head_dim > 256 (general path).
            fmax = np.float32(np.finfo(np.float32).max)
            for hd in (8, 320):
                q = jt.zeros((1, 1, hd), dtype="float32")
                kc = jt.zeros((1, 6, 1, hd), dtype="float32")
                vc = jt.full((1, 6, 1, hd), float(fmax), dtype="float32")
                bt = jt.array(np.array([[0]], dtype=np.int32))
                sl = jt.array(np.array([6], dtype=np.int32))
                cu = jt.array(np.array([0, 1], dtype=np.int32))
                out, _ = jt.nn.paged_attention_lse(
                    q, kc, vc, cu, sl, bt, scale=1.0,
                    causal=False, return_lse=True,
                )
                o_np = out.numpy()
                assert np.all(np.isfinite(o_np)), f"FLT_MAX overflowed to inf for head_dim={hd}"
                np.testing.assert_allclose(o_np, np.full_like(o_np, fmax), rtol=1e-5)
            # Duplicate slots in HND scalar path must hit CUDA scatter and match last-token-wins
            key_in = jt.array(np.arange(4 * 1 * 5, dtype=np.float32).reshape(4, 1, 5))
            val_in = jt.array((np.arange(4 * 1 * 5, dtype=np.float32) + 100.0).reshape(4, 1, 5))
            kc_hnd = jt.zeros((2, 1, 4, 5), dtype="float32")
            vc_hnd = jt.zeros((2, 1, 4, 5), dtype="float32")
            slots = jt.array(np.array([1, 1, 0, 1], dtype=np.int32))
            jt.nn.reshape_and_cache_separate(key_in, val_in, kc_hnd, vc_hnd, slots, layout="hnd")
            np.testing.assert_allclose(kc_hnd.numpy()[0, 0, 1], key_in.numpy()[3, 0])
            np.testing.assert_allclose(vc_hnd.numpy()[0, 0, 1], val_in.numpy()[3, 0])
            # R3 P1-1: unequal-logit [0, -17] / [-17, 0] with FLT_MAX values on head_dim <= 256 and > 256
            for hd in (8, 320):
                for scores_pair in ((0.0, -17.0), (-17.0, 0.0)):
                    q_u = np.zeros((1, 1, hd), dtype=np.float32)
                    q_u[0, 0, 0] = 1.0
                    k_u = np.zeros((1, 2, 1, hd), dtype=np.float32)
                    k_u[0, 0, 0, 0] = scores_pair[0]
                    k_u[0, 1, 0, 0] = scores_pair[1]
                    v_u = np.full((1, 2, 1, hd), fmax, dtype=np.float32)
                    out_u, _ = jt.nn.paged_attention_lse(
                        jt.array(q_u), jt.array(k_u), jt.array(v_u),
                        jt.array(np.array([0, 1], dtype=np.int32)),
                        jt.array(np.array([2], dtype=np.int32)),
                        jt.array(np.array([[0]], dtype=np.int32)),
                        scale=1.0, causal=False, return_lse=True,
                    )
                    ou_np = out_u.numpy()
                    assert np.all(np.isfinite(ou_np)), f"Unequal FLT_MAX overflowed hd={hd} scores={scores_pair}"
                    np.testing.assert_allclose(ou_np, np.full_like(ou_np, fmax), rtol=1e-5)

            # R3 P1-2: strongly unequal logits [0, 40] & [40, 0] with high-dynamic-range V=[1e20, 0] / [0, 1e20]
            ref_40 = float(np.exp(-40.0) / (1.0 + np.exp(-40.0)) * 1e20)
            for hd in (8, 320):
                for s_pair, v_pair in (((0.0, 40.0), (1e20, 0.0)), ((40.0, 0.0), (0.0, 1e20))):
                    q_h = np.zeros((1, 1, hd), dtype=np.float32)
                    q_h[0, 0, 0] = 1.0
                    k_h = np.zeros((1, 2, 1, hd), dtype=np.float32)
                    k_h[0, 0, 0, 0] = s_pair[0]
                    k_h[0, 1, 0, 0] = s_pair[1]
                    v_h = np.zeros((1, 2, 1, hd), dtype=np.float32)
                    v_h[0, 0, 0, :] = v_pair[0]
                    v_h[0, 1, 0, :] = v_pair[1]
                    out_h, _ = jt.nn.paged_attention_lse(
                        jt.array(q_h), jt.array(k_h), jt.array(v_h),
                        jt.array(np.array([0, 1], dtype=np.int32)),
                        jt.array(np.array([2], dtype=np.int32)),
                        jt.array(np.array([[0]], dtype=np.int32)),
                        scale=1.0, causal=False, return_lse=True,
                    )
                    np.testing.assert_allclose(
                        out_h.numpy(), np.full((1, 1, hd), ref_40, dtype=np.float32), rtol=1e-4, atol=1e-2,
                    )

            # R3 P2-2: explicit CUDA cross-cache input-aliasing (key aliases value_cache, value aliases key_cache)
            kc_x = jt.array(np.arange(1 * 4 * 1 * 4, dtype=np.float32).reshape(1, 4, 1, 4) + 1.0)
            vc_x = jt.array(np.arange(1 * 4 * 1 * 4, dtype=np.float32).reshape(1, 4, 1, 4) + 101.0)
            kc_before = kc_x.numpy().copy()
            vc_before = vc_x.numpy().copy()
            jt.nn.reshape_and_cache_separate(
                vc_x[0, :2], kc_x[0, :2], kc_x, vc_x, jt.array([1, 0], dtype="int32"), layout="nhd",
            )
            np.testing.assert_allclose(kc_x.numpy()[0, 1], vc_before[0, 0])
            np.testing.assert_allclose(kc_x.numpy()[0, 0], vc_before[0, 1])
            np.testing.assert_allclose(vc_x.numpy()[0, 1], kc_before[0, 0])
            np.testing.assert_allclose(vc_x.numpy()[0, 0], kc_before[0, 1])
            assert hits["attn"] >= 10 and hits["scatter"] >= 2
