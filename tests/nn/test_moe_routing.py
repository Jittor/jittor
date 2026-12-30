"""Unit tests for public MoE routing, grouped alignment, and permutation ops."""
import gc
import unittest
import numpy as np

import jittor as jt
from _helpers import capability


class TestMoERoutingOps(unittest.TestCase):
    def _run_moe_topk(self, use_cuda):
        rng = np.random.RandomState(17)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                raw = rng.randn(5, 8).astype(np.float32)
                x = jt.array(raw).cast(dtype)
                bias_np = rng.randn(8).astype(np.float32) * 0.25
                bias = jt.array(bias_np).float32()
                pad_np = np.array([False, True, False, False, True], dtype=np.bool_)
                pad = jt.array(pad_np).bool()

                for scoring in ("softmax", "sigmoid", "sqrt_softplus"):
                    for renorm in (False, True):
                        for idx_dt in ("int32", "int64"):
                            with jt.no_grad():
                                w, idx, src = jt.nn.moe_topk(
                                    x,
                                    3,
                                    scoring=scoring,
                                    renormalize=renorm,
                                    correction_bias=bias,
                                    scaling_factor=1.5,
                                    padding_mask=pad,
                                    return_source_indices=True,
                                    index_dtype=idx_dt,
                                )
                            self.assertEqual(tuple(w.shape), (5, 3))
                            self.assertEqual(tuple(idx.shape), (5, 3))
                            self.assertEqual(tuple(src.shape), (5, 3))
                            self.assertEqual(str(idx.dtype), idx_dt)

                            x_ref = x.detach().float32().numpy()
                            if scoring == "softmax":
                                m = np.max(x_ref, axis=1, keepdims=True)
                                ex = np.exp(x_ref - m)
                                sc = ex / np.sum(ex, axis=1, keepdims=True)
                            elif scoring == "sigmoid":
                                sc = 1.0 / (1.0 + np.exp(-x_ref))
                            else:
                                sp = np.where(x_ref > 20.0, x_ref, np.log1p(np.exp(np.minimum(x_ref, 20.0))))
                                sc = np.where(x_ref < -30.0, np.exp(0.5 * np.minimum(x_ref, -30.0)), np.sqrt(sp))
                                sc = np.where(pad_np[:, None], 0.0, sc)
                            ch = sc + bias_np[None, :]
                            if scoring == "sqrt_softplus":
                                ch = np.where(pad_np[:, None], 0.0, ch)
                            ref_idx = np.argsort(-ch, axis=1, kind="stable")[:, :3]
                            ref_w = np.take_along_axis(sc, ref_idx, axis=1).astype(np.float64)
                            if renorm:
                                tot = np.sum(ref_w, axis=1, keepdims=True)
                                ref_w = np.where(tot > 0.0, (ref_w / tot) * 1.5, ref_w * 1.5)
                            else:
                                ref_w = ref_w * 1.5
                            ref_idx_out = np.where(pad_np[:, None], -1, ref_idx)
                            np.testing.assert_array_equal(idx.numpy(), ref_idx_out)
                            np.testing.assert_allclose(w.numpy(), ref_w.astype(np.float32), rtol=1e-4, atol=1e-5)
                            exp_src = np.arange(3, dtype=np.int32)[None, :] * 5 + np.arange(5, dtype=np.int32)[:, None]
                            np.testing.assert_array_equal(src.numpy(), exp_src)

            # Tie-breaking, extreme negative bias, non-zero storage offset, and non-contiguous transpose view
            tied = jt.array(np.full((4, 6), 1.0, dtype=np.float32))[1:3]
            neg_bias = jt.array(np.full((6,), -50000.0, dtype=np.float32))
            with jt.no_grad():
                wt, it = jt.nn.moe_topk(tied, 4, scoring="sigmoid", correction_bias=neg_bias, renormalize=True)
            np.testing.assert_array_equal(it.numpy(), np.tile(np.arange(4, dtype=np.int32), (2, 1)))
            np.testing.assert_allclose(wt.numpy(), np.full((2, 4), 0.25, dtype=np.float32), atol=1e-6)

            # Non-finite bias/logits regression (previously could select invalid cand_i == -1)
            for b_vals in ([-np.inf], [np.nan]):
                x1 = jt.array(np.array([[0.5]], dtype=np.float32))
                b1 = jt.array(np.array(b_vals, dtype=np.float32))
                with jt.no_grad():
                    w1, i1 = jt.nn.moe_topk(x1, 1, scoring="sigmoid", correction_bias=b1)
                np.testing.assert_array_equal(i1.numpy(), np.array([[0]], dtype=np.int32))
                self.assertTrue(np.isfinite(w1.numpy()[0, 0]))

            # Mixed finite + -inf + NaN bias selecting through all k experts
            x_nf = jt.array(np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32))
            b_nf = jt.array(np.array([-np.inf, np.nan, 0.0, -np.inf], dtype=np.float32))
            with jt.no_grad():
                _, i_nf = jt.nn.moe_topk(x_nf, 4, scoring="sigmoid", correction_bias=b_nf)
            # Expert 2 finite (wins 1st), then 0 and 3 (-inf, lower index first), then 1 (NaN last)
            np.testing.assert_array_equal(i_nf.numpy(), np.array([[2, 0, 3, 1]], dtype=np.int32))

            # Stable sqrt_softplus for large negative logits [-20, -18, -40]
            x_neg = jt.array(np.array([[-20.0, -18.0, -40.0]], dtype=np.float32))
            with jt.no_grad():
                w_neg, i_neg = jt.nn.moe_topk(x_neg, 2, scoring="sqrt_softplus")
            np.testing.assert_array_equal(i_neg.numpy(), np.array([[1, 0]], dtype=np.int32))
            np.testing.assert_allclose(
                w_neg.numpy(),
                np.array([[np.sqrt(np.log1p(np.exp(-18.0))), np.sqrt(np.log1p(np.exp(-20.0)))]], dtype=np.float32),
                rtol=1e-4, atol=1e-7,
            )

            # Non-contiguous transposed view
            x_tr = jt.array(rng.randn(6, 4).astype(np.float32)).transpose(0, 1)
            with jt.no_grad():
                w_tr, i_tr = jt.nn.moe_topk(x_tr, 2, scoring="softmax")
                w_ct, i_ct = jt.nn.moe_topk(x_tr.contiguous(), 2, scoring="softmax")
            np.testing.assert_array_equal(i_tr.numpy(), i_ct.numpy())
            np.testing.assert_allclose(w_tr.numpy(), w_ct.numpy(), rtol=1e-5, atol=1e-6)

            # Empty rows
            with jt.no_grad():
                we, ie, se = jt.nn.moe_topk(jt.empty((0, 4), "float32"), 2, return_source_indices=True)
            self.assertEqual(tuple(we.shape), (0, 2))
            self.assertEqual(tuple(ie.shape), (0, 2))
            self.assertEqual(tuple(se.shape), (0, 2))

            # Numerical finite-difference autograd verification across all 3 scoring modes (including large negative sqrt_softplus)
            coeff = np.array([[1.0, 2.0], [3.0, -0.5]], dtype=np.float32)
            for scoring, base_np in (
                ("softmax", np.array([[0.3, -0.2, 1.1, 0.5], [-0.4, 0.9, 0.1, -0.8]], dtype=np.float32)),
                ("sigmoid", np.array([[0.3, -0.2, 1.1, 0.5], [-0.4, 0.9, 0.1, -0.8]], dtype=np.float32)),
                ("sqrt_softplus", np.array([[-20.0, -18.0, -35.0, -2.0], [0.5, -1.0, 2.0, -40.0]], dtype=np.float32)),
            ):
                x_g = jt.array(base_np.copy())
                x_g.requires_grad = True
                wg, _ = jt.nn.moe_topk(x_g, 2, scoring=scoring, renormalize=True, scaling_factor=2.0)
                loss = (wg * jt.array(coeff)).sum()
                grad = jt.grad(loss, x_g).numpy()
                self.assertTrue(np.all(np.isfinite(grad)))
                # Central finite difference check
                eps = 1e-3
                fd = np.zeros_like(base_np)
                for r in range(base_np.shape[0]):
                    for c in range(base_np.shape[1]):
                        xp = base_np.copy(); xp[r, c] += eps
                        xm = base_np.copy(); xm[r, c] -= eps
                        with jt.no_grad():
                            lp = float((jt.nn.moe_topk(jt.array(xp), 2, scoring=scoring, renormalize=True, scaling_factor=2.0)[0].numpy() * coeff).sum())
                            lm = float((jt.nn.moe_topk(jt.array(xm), 2, scoring=scoring, renormalize=True, scaling_factor=2.0)[0].numpy() * coeff).sum())
                        fd[r, c] = (lp - lm) / (2.0 * eps)
                np.testing.assert_allclose(grad, fd, rtol=1e-2, atol=1e-3)

    def _run_moe_grouped_topk(self, use_cuda):
        rng = np.random.RandomState(29)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            probs_np = rng.uniform(0.01, 0.9, size=(4, 16)).astype(np.float32)
            probs = jt.array(probs_np).float32()
            bias_np = rng.randn(16).astype(np.float32) * 0.1
            bias = jt.array(bias_np).float32()
            with jt.no_grad():
                w, idx = jt.nn.moe_grouped_topk(
                    probs, 4, num_groups=4, topk_groups=2,
                    scoring="probability", correction_bias=bias,
                    renormalize=True, scaling_factor=2.5,
                )
            choice = probs_np + bias_np[None, :]
            for r in range(4):
                g_sc = []
                for g in range(4):
                    vals = np.sort(choice[r, g * 4:(g + 1) * 4])[::-1]
                    g_sc.append(vals[0] + vals[1])
                top_g = set(np.argsort(-np.array(g_sc), kind="stable")[:2].tolist())
                masked = np.where(
                    np.array([e // 4 in top_g for e in range(16)]),
                    choice[r],
                    -np.inf,
                )
                ref_e = np.argsort(-masked, kind="stable")[:4]
                ref_w = (probs_np[r, ref_e].astype(np.float64) / (np.sum(probs_np[r, ref_e].astype(np.float64)) + 1e-20)) * 2.5
                np.testing.assert_array_equal(idx.numpy()[r], ref_e.astype(np.int32))
                np.testing.assert_allclose(w.numpy()[r], ref_w.astype(np.float32), rtol=1e-5, atol=1e-6)

            # Single-group sigmoid with FP16/BF16, signed zero tie, and all -inf bias
            for dtype in ("float32", "float16", "bfloat16"):
                raw = rng.randn(3, 10).astype(np.float32)
                x = jt.array(raw).cast(dtype)
                with jt.no_grad():
                    ws, is_ = jt.nn.moe_grouped_topk(
                        x, 2, num_groups=1, topk_groups=1,
                        scoring="sigmoid", renormalize=False, scaling_factor=1.25,
                    )
                xr = x.detach().float32().numpy()
                sr = 0.5 * np.tanh(0.5 * xr) + 0.5
                ref_i = np.argsort(-sr, axis=1, kind="stable")[:, :2]
                ref_w = np.take_along_axis(sr, ref_i, axis=1) * 1.25
                np.testing.assert_array_equal(is_.numpy(), ref_i.astype(np.int32))
                np.testing.assert_allclose(ws.numpy(), ref_w, rtol=1e-5, atol=1e-6)

            z = jt.array(np.array([[-0.0, 0.0, -1.0, -2.0]], dtype=np.float32))
            with jt.no_grad():
                _, zi = jt.nn.moe_grouped_topk(z, 2, scoring="probability")
            np.testing.assert_array_equal(zi.numpy(), np.array([[0, 1]], dtype=np.int32))

            # Non-finite bias regression for grouped topk
            with jt.no_grad():
                wg_nf, ig_nf = jt.nn.moe_grouped_topk(
                    jt.array(np.array([[0.25]], dtype=np.float32)),
                    1,
                    correction_bias=jt.array(np.array([-np.inf], dtype=np.float32)),
                )
            np.testing.assert_array_equal(ig_nf.numpy(), np.array([[0]], dtype=np.int32))
            np.testing.assert_allclose(wg_nf.numpy(), np.array([[0.25]], dtype=np.float32), atol=1e-6)

            # Numerical gradient verification for moe_grouped_topk
            sc_np = np.array([[0.2, 0.8, 0.4, 0.6], [0.9, 0.1, 0.3, 0.7]], dtype=np.float32)
            coeff = np.array([[1.0, -2.0], [0.5, 1.5]], dtype=np.float32)
            x_g = jt.array(sc_np.copy(), dtype="float32")
            x_g.requires_grad = True
            wg, _ = jt.nn.moe_grouped_topk(x_g, 2, num_groups=2, topk_groups=1, scoring="sigmoid", renormalize=True, scaling_factor=1.5)
            grad = jt.grad((wg * jt.array(coeff, dtype="float32")).sum(), x_g).numpy()
            eps = 1e-3
            fd = np.zeros_like(sc_np)
            for r in range(2):
                for c in range(4):
                    xp = sc_np.copy(); xp[r, c] += eps
                    xm = sc_np.copy(); xm[r, c] -= eps
                    with jt.no_grad():
                        lp = float((jt.nn.moe_grouped_topk(jt.array(xp, dtype="float32"), 2, num_groups=2, topk_groups=1, scoring="sigmoid", renormalize=True, scaling_factor=1.5)[0].numpy() * coeff).sum())
                        lm = float((jt.nn.moe_grouped_topk(jt.array(xm, dtype="float32"), 2, num_groups=2, topk_groups=1, scoring="sigmoid", renormalize=True, scaling_factor=1.5)[0].numpy() * coeff).sum())
                    fd[r, c] = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(grad, fd, rtol=1e-2, atol=1e-3)

            # Large FP32 grouped renorm training parity ([3e38, 3e38] must not overflow in FP32 sum)
            big_g = jt.array(np.array([[3e38, 3e38]], dtype=np.float32), dtype="float32")
            big_g.requires_grad = True
            wb_g, _ = jt.nn.moe_grouped_topk(big_g, 2, scoring="probability", renormalize=True)
            np.testing.assert_allclose(wb_g.numpy(), np.array([[0.5, 0.5]], dtype=np.float32), rtol=1e-5)

            # Exact -1e-20 total sum in grouped renorm must match IEEE-754 (-inf), not raise ZeroDivisionError
            zden = jt.array(np.array([[-9.99999968e-21, -3.17344770e-28, -4.51389831e-36]], dtype=np.float32), dtype="float32")
            with jt.no_grad():
                wz_den, _ = jt.nn.moe_grouped_topk(zden, 3, scoring="probability", renormalize=True)
            self.assertTrue(np.all(np.isneginf(wz_den.numpy())))

            # Single- and two-expert sqrt_softplus renorm backward at extreme negative x must remain exact & finite
            x_tiny = jt.array(np.array([[-180.0]], dtype=np.float32), dtype="float32")
            x_tiny.requires_grad = True
            w_tiny, _ = jt.nn.moe_topk(x_tiny, 1, scoring="sqrt_softplus", renormalize=True)
            g_tiny = jt.grad(w_tiny.sum(), x_tiny).numpy()
            self.assertTrue(np.all(np.isfinite(g_tiny)))

            x_pair = jt.array(np.array([[-180.0, -181.0]], dtype=np.float32), dtype="float32")
            x_pair.requires_grad = True
            w_pair, _ = jt.nn.moe_topk(x_pair, 2, scoring="sqrt_softplus", renormalize=True)
            g_pair = jt.grad(w_pair[0, 0], x_pair).numpy()
            # d/dx [e^(0.5*x0)/(e^(0.5*x0)+e^(0.5*x1))] = +/- 0.5 * p * (1 - p), p = sigmoid(0.5)
            p_ref = 1.0 / (1.0 + np.exp(-0.5))
            g_ref = 0.5 * p_ref * (1.0 - p_ref)
            np.testing.assert_allclose(g_pair, np.array([[g_ref, -g_ref]], dtype=np.float32), rtol=1e-4, atol=1e-5)

            # Deep underflow sqrt_softplus ([-220, -219]) must match inference [0, 0] in training too
            x_under = jt.array(np.array([[-220.0, -219.0]], dtype=np.float32), dtype="float32")
            x_under.requires_grad = True
            w_under, _ = jt.nn.moe_topk(x_under, 2, scoring="sqrt_softplus", renormalize=True)
            np.testing.assert_array_equal(w_under.numpy(), np.array([[0.0, 0.0]], dtype=np.float32))
            g_under = jt.grad(w_under.sum(), x_under).numpy()
            np.testing.assert_array_equal(g_under, np.array([[0.0, 0.0]], dtype=np.float32))

            # +Inf sigmoid parity between inference and autograd (forward=1.0, grad=0.0)
            x_pinf = jt.array(np.array([[np.inf, 0.0]], dtype=np.float32), dtype="float32")
            x_pinf.requires_grad = True
            w_pinf, i_pinf = jt.nn.moe_topk(x_pinf, 1, scoring="sigmoid", renormalize=False)
            np.testing.assert_array_equal(i_pinf.numpy(), np.array([[0]], dtype=np.int32))
            np.testing.assert_allclose(w_pinf.numpy(), np.array([[1.0]], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(
                jt.grad(w_pinf.sum(), x_pinf).numpy(),
                np.array([[0.0, 0.0]], dtype=np.float32),
                atol=1e-6,
            )

            # AMP 5/6 backward stability on renormalized routing (sigmoid & sqrt_softplus)
            for amp_level in (0, 5, 6):
                xs_a = jt.array(np.array([[-14.0, -15.0]], dtype=np.float32), dtype="float32")
                xs_a.requires_grad = True
                xq_a = jt.array(np.array([[-180.0, -181.0]], dtype=np.float32), dtype="float32")
                xq_a.requires_grad = True
                xm_a = jt.array(np.array([[-180.0, -220.0]], dtype=np.float32), dtype="float32")
                xm_a.requires_grad = True
                xh_a = jt.array(np.array([[-180.0, -181.0]], dtype=np.float32), dtype="float32")
                xh_a.requires_grad = True
                tids_h = jt.array([0], dtype="int32")
                tbl_h = jt.array([[0, 1]], dtype="int32")
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    ws_a, _ = jt.nn.moe_topk(xs_a, 2, scoring="sigmoid", renormalize=True)
                    gs_a = jt.grad(ws_a[0, 0], xs_a).numpy()
                    np.testing.assert_allclose(gs_a, np.array([[0.1966119, -0.1966119]], dtype=np.float32), rtol=1e-3, atol=1e-4)

                    wq_a, _ = jt.nn.moe_topk(xq_a, 2, scoring="sqrt_softplus", renormalize=True)
                    gq_a = jt.grad(wq_a[0, 0], xq_a).numpy()
                    np.testing.assert_allclose(gq_a, np.array([[g_ref, -g_ref]], dtype=np.float32), rtol=1e-4, atol=1e-5)

                    wm_a, _ = jt.nn.moe_topk(xm_a, 2, scoring="sqrt_softplus", renormalize=True)
                    gm_a = jt.grad(wm_a[0, 0], xm_a).numpy()
                    np.testing.assert_array_equal(gm_a, np.array([[0.0, 0.0]], dtype=np.float32))

                    # Hash route AMP 5/6 backward stability too
                    wh_a, _ = jt.nn.moe_hash_route(
                        xh_a, tids_h, tbl_h,
                        scoring="sqrt_softplus", renormalize=True,
                    )
                    gh_a = jt.grad(wh_a[0, 0], xh_a).numpy()
                    np.testing.assert_allclose(gh_a, np.array([[g_ref, -g_ref]], dtype=np.float32), rtol=1e-4, atol=1e-5)

            # Extreme finite sigmoid [-88, -88.25] & softmax [0, -90, -91] renorm backward (no FP32 overflow)
            xs_ext = jt.array(np.array([[-88.0, -88.25]], dtype=np.float32), dtype="float32")
            xs_ext.requires_grad = True
            ws_ext, _ = jt.nn.moe_topk(xs_ext, 2, scoring="sigmoid", renormalize=True, scaling_factor=16.0)
            gs_ext = jt.grad(ws_ext[0, 0], xs_ext).numpy()
            p_ext = 1.0 / (1.0 + np.exp(-0.25))
            g_ext_ref = 16.0 * p_ext * (1.0 - p_ext)
            np.testing.assert_allclose(gs_ext, np.array([[g_ext_ref, -g_ext_ref]], dtype=np.float32), rtol=1e-4, atol=1e-4)

            xsm_ext = jt.array(np.array([[0.0, -90.0, -91.0]], dtype=np.float32), dtype="float32")
            xsm_ext.requires_grad = True
            bsm_ext = jt.array(np.array([0.0, 2.0, 2.0], dtype=np.float32), dtype="float32")
            wsm_ext, ism_ext = jt.nn.moe_topk(
                xsm_ext, 2, scoring="softmax", renormalize=True, correction_bias=bsm_ext,
            )
            np.testing.assert_array_equal(ism_ext.numpy(), np.array([[1, 2]], dtype=np.int32))
            gsm_ext = jt.grad(wsm_ext[0, 0], xsm_ext).numpy()
            p_sm = 1.0 / (1.0 + np.exp(-1.0))
            g_sm_ref = p_sm * (1.0 - p_sm)
            np.testing.assert_allclose(gsm_ext, np.array([[0.0, g_sm_ref, -g_sm_ref]], dtype=np.float32), rtol=1e-4, atol=1e-5)

            # Softmax non-finite inputs [+Inf, 0] and [NaN, 0] must yield zero grad (not NaN)
            for bad_val in (np.inf, np.nan):
                xb = jt.array(np.array([[bad_val, 0.0]], dtype=np.float32), dtype="float32")
                xb.requires_grad = True
                wb, _ = jt.nn.moe_topk(xb, 2, scoring="softmax", renormalize=False)
                np.testing.assert_array_equal(wb.numpy(), np.array([[0.0, 0.0]], dtype=np.float32))
                gb = jt.grad(wb.sum(), xb).numpy()
                np.testing.assert_array_equal(gb, np.array([[0.0, 0.0]], dtype=np.float32))

            # Second-order gradient through sqrt_softplus & renormalized sigmoid at x=0
            x2 = jt.array(np.array([[0.0]], dtype=np.float32), dtype="float32")
            x2.requires_grad = True
            w2, _ = jt.nn.moe_topk(x2, 1, scoring="sqrt_softplus", renormalize=False)
            g1 = jt.grad(w2.sum(), x2)
            g2 = jt.core.grad_optional(g1.sum(), [x2])[0]
            self.assertIsNotNone(g2)
            np.testing.assert_allclose(g1.numpy(), np.array([[0.3002806]], dtype=np.float32), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(g2.numpy(), np.array([[0.04183697]], dtype=np.float32), rtol=1e-3, atol=1e-4)

            xs2 = jt.array(np.array([[0.0, -1.0]], dtype=np.float32), dtype="float32")
            xs2.requires_grad = True
            ws2, _ = jt.nn.moe_topk(xs2, 2, scoring="sigmoid", renormalize=True)
            gs1 = jt.grad(ws2[0, 0], xs2)
            gs2 = jt.core.grad_optional(gs1[0, 0], [xs2])[0]
            self.assertIsNotNone(gs2)
            np.testing.assert_allclose(gs2.numpy()[0, 0], -0.07394145, rtol=1e-3, atol=1e-4)

            # Sigmoid train vs inference forward parity on underflow/rounding boundaries
            for arr in ([-14.0, -15.0], [-17.0, -18.0], [-19.0, -20.0], [-21.0, -20.0]):
                xg_tr = jt.array(np.array([arr], dtype=np.float32), dtype="float32")
                xg_tr.requires_grad = True
                wg_tr, _ = jt.nn.moe_grouped_topk(xg_tr, 2, scoring="sigmoid", renormalize=True)
                with jt.no_grad():
                    wg_inf, _ = jt.nn.moe_grouped_topk(xg_tr.detach(), 2, scoring="sigmoid", renormalize=True)
                np.testing.assert_array_equal(wg_tr.numpy(), wg_inf.numpy())
            for arr, bias_arr, kk in (
                ([0.0, 0.0, -103.0], [0.0, 0.0, 2.0], 1),
                ([0.0, 0.0, -102.0, -103.0], [0.0, 0.0, 2.0, 2.0], 2),
            ):
                xsm_u = jt.array(np.array([arr], dtype=np.float32), dtype="float32")
                xsm_u.requires_grad = True
                bsm_u = jt.array(np.array(bias_arr, dtype=np.float32), dtype="float32")
                wsm_tr, ism_tr = jt.nn.moe_topk(
                    xsm_u, kk, scoring="softmax", renormalize=True, correction_bias=bsm_u,
                )
                with jt.no_grad():
                    wsm_inf, ism_inf = jt.nn.moe_topk(
                        xsm_u.detach(), kk, scoring="softmax", renormalize=True, correction_bias=bsm_u,
                    )
                np.testing.assert_array_equal(ism_tr.numpy(), ism_inf.numpy())
                np.testing.assert_array_equal(wsm_tr.numpy(), wsm_inf.numpy())
            for arr in ([-90.0, -89.0], [-88.0, -89.0]):
                xt_tr = jt.array(np.array([arr], dtype=np.float32), dtype="float32")
                xt_tr.requires_grad = True
                wt_tr, _ = jt.nn.moe_topk(xt_tr, 2, scoring="sigmoid", renormalize=True)
                with jt.no_grad():
                    wt_inf, _ = jt.nn.moe_topk(xt_tr.detach(), 2, scoring="sigmoid", renormalize=True)
                np.testing.assert_array_equal(wt_tr.numpy(), wt_inf.numpy())
                wh_tr, _ = jt.nn.moe_hash_route(
                    xt_tr, jt.array([0], dtype="int32"), jt.array([[0, 1]], dtype="int32"),
                    scoring="sigmoid", renormalize=True,
                )
                with jt.no_grad():
                    wh_inf, _ = jt.nn.moe_hash_route(
                        xt_tr.detach(), jt.array([0], dtype="int32"), jt.array([[0, 1]], dtype="int32"),
                        scoring="sigmoid", renormalize=True,
                    )
                np.testing.assert_array_equal(wh_tr.numpy(), wh_inf.numpy())

            # Renormalized softmax unselected expert must have exact zero gradient
            xsm_r = jt.array(np.array([[0.0, -1.0, -2.0]], dtype=np.float32), dtype="float32")
            xsm_r.requires_grad = True
            wsm_r, _ = jt.nn.moe_topk(xsm_r, 2, scoring="softmax", renormalize=True, scaling_factor=10.0)
            gsm_r = jt.grad(wsm_r[0, 0], xsm_r).numpy()
            self.assertEqual(float(gsm_r[0, 2]), 0.0)

            # 1st/2nd-order gradients remain exact & finite under AMP 5/6
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    x_nl = jt.array(np.array([[0.75, 0.25]], dtype=np.float32), dtype="float32")
                    x_nl.requires_grad = True
                    w_nl, _ = jt.nn.moe_hash_route(
                        x_nl, jt.array([0], dtype="int32"), jt.array([[0, 1]], dtype="int32"),
                        scoring="identity",
                    )
                    g_nl = jt.grad((w_nl * w_nl).sum(), x_nl)
                    h_nl = jt.grad(g_nl.sum(), x_nl).numpy()
                    np.testing.assert_allclose(
                        h_nl, np.array([[2.0, 2.0]], dtype=np.float32), rtol=1e-4, atol=1e-4,
                    )

                    x_snl = jt.array(np.array([[0.75, 0.25]], dtype=np.float32), dtype="float32")
                    x_snl.requires_grad = True
                    w_snl, _ = jt.nn.moe_topk(x_snl, 2, scoring="softmax", renormalize=False)
                    g_snl = jt.grad((w_snl * w_snl).sum(), x_snl)
                    h_snl = jt.grad(g_snl[0, 0], x_snl).numpy()
                    p0 = 1.0 / (1.0 + np.exp(-0.5))
                    h_ref = 2.0 * p0 * (1.0 - p0) * (2.0 * p0 * (1.0 - p0) - (2.0 * p0 - 1.0) ** 2)
                    np.testing.assert_allclose(
                        h_snl, np.array([[h_ref, -h_ref]], dtype=np.float32), rtol=1e-3, atol=1e-4,
                    )

                    xm = jt.array(np.array([[-2.0, -3.0]], dtype=np.float32), dtype="float32")
                    xm.requires_grad = True
                    wm, _ = jt.nn.moe_topk(xm, 2, scoring="sqrt_softplus", renormalize=True)
                    gm2 = jt.grad(jt.grad(wm[0, 0], xm)[0, 0], xm).numpy()
                    self.assertTrue(np.all(np.isfinite(gm2)))

                    xc = jt.array(np.array([[0.0, -2.0, -3.0]], dtype=np.float32), dtype="float32")
                    xc.requires_grad = True
                    bc = jt.array(np.array([0.0, 2.0, 2.0], dtype=np.float32), dtype="float32")
                    wc, _ = jt.nn.moe_topk(xc, 2, scoring="softmax", renormalize=True, correction_bias=bc)
                    gc2 = jt.grad(jt.grad(wc[0, 0], xc)[0, 1], xc).numpy()
                    self.assertTrue(np.all(np.isfinite(gc2)))
                    self.assertEqual(float(gc2[0, 0]), 0.0)

            # stop_grad preserved on CPU fallback when requires_grad=False
            x_sg = jt.array(np.array([[1.0, 2.0]], dtype=np.float32), dtype="float32").stop_grad()
            w_sg, i_sg = jt.nn.moe_topk(x_sg, 1, scoring="softmax")
            self.assertFalse(bool(w_sg.requires_grad))
            self.assertFalse(bool(i_sg.requires_grad))
            wg_sg, ig_sg = jt.nn.moe_grouped_topk(x_sg, 1, scoring="sigmoid")
            self.assertFalse(bool(wg_sg.requires_grad))
            self.assertFalse(bool(ig_sg.requires_grad))
            wh_sg, ih_sg = jt.nn.moe_hash_route(
                x_sg, jt.array([0], dtype="int32"), jt.array([[0]], dtype="int32"),
            )
            self.assertFalse(bool(wh_sg.requires_grad))
            self.assertFalse(bool(ih_sg.requires_grad))

            # Empty (0-row) inputs preserve autograd connectivity via grad_optional
            xe0 = jt.empty((0, 4), dtype="float32")
            xe0.requires_grad = True
            we0, _ = jt.nn.moe_topk(xe0, 2)
            self.assertIsNotNone(jt.core.grad_optional(we0.sum(), [xe0])[0])
            wge0, _ = jt.nn.moe_grouped_topk(xe0, 2)
            self.assertIsNotNone(jt.core.grad_optional(wge0.sum(), [xe0])[0])
            whe0, _ = jt.nn.moe_hash_route(
                xe0, jt.empty((0,), dtype="int32"), jt.array([[0, 1]], dtype="int32"),
            )
            self.assertIsNotNone(jt.core.grad_optional(whe0.sum(), [xe0])[0])
            pe0, _, _, _ = jt.nn.moe_permute(xe0, jt.empty((0, 2), dtype="int32"), num_experts=2)
            self.assertIsNotNone(jt.core.grad_optional(pe0.sum(), [xe0])[0])

            # Real AMP levels 5 and 6 must not downcast FP32 routing outputs ([1e-30, 1e10] -> sorted [1e10, 1e-30])
            x_amp = jt.array(np.array([[1e-30, 1e10]], dtype=np.float32), dtype="float32")
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level), jt.no_grad():
                    w_amp, i_amp = jt.nn.moe_grouped_topk(
                        x_amp, 2, scoring="probability", renormalize=False,
                    )
                np.testing.assert_array_equal(i_amp.numpy(), np.array([[1, 0]], dtype=np.int32))
                np.testing.assert_allclose(w_amp.numpy(), np.array([[1e10, 1e-30]], dtype=np.float32), rtol=1e-5)

    def _run_moe_hash_route(self, use_cuda):
        rng = np.random.RandomState(41)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            logits_np = rng.randn(4, 16).astype(np.float32)
            logits = jt.array(logits_np).float32()
            tids = jt.array(np.array([2, 0, 5, 1], dtype=np.int32)).int32()
            table_np = rng.randint(0, 16, size=(6, 4)).astype(np.int32)
            table = jt.array(table_np).int32()
            pad = jt.array(np.array([False, True, False, False], dtype=np.bool_)).bool()
            with jt.no_grad():
                w, idx = jt.nn.moe_hash_route(
                    logits, tids, table, scoring="sqrt_softplus",
                    renormalize=True, scaling_factor=2.0, padding_mask=pad,
                )
            for r in range(4):
                if r == 1:
                    np.testing.assert_array_equal(idx.numpy()[r], np.full(4, -1, dtype=np.int32))
                    np.testing.assert_array_equal(w.numpy()[r], np.zeros(4, dtype=np.float32))
                else:
                    es = table_np[int(tids.numpy()[r])]
                    xs = logits_np[r, es]
                    sp = np.where(xs > 20.0, xs, np.log1p(np.exp(np.minimum(xs, 20.0))))
                    vs = np.where(xs < -30.0, np.exp(0.5 * np.minimum(xs, -30.0)), np.sqrt(sp)).astype(np.float64)
                    ref_w = ((vs / np.sum(vs)) * 2.0).astype(np.float32)
                    np.testing.assert_array_equal(idx.numpy()[r], es)
                    np.testing.assert_allclose(w.numpy()[r], ref_w, rtol=1e-5, atol=1e-6)

            # Renormalize overflow regression: tiny score [1e-30] with large scale 1e10 and invalid expert entry -1
            tiny_l = jt.array(np.array([[1e-30]], dtype=np.float32))
            bad_tbl = jt.array(np.array([[0, -1, 99]], dtype=np.int32)).int32()
            with jt.no_grad():
                wt, it = jt.nn.moe_hash_route(
                    tiny_l, jt.array([0], dtype="int32").int32(), bad_tbl,
                    scoring="identity", renormalize=True, scaling_factor=1e10,
                )
            np.testing.assert_array_equal(it.numpy(), np.array([[0, -1, -1]], dtype=np.int32))
            np.testing.assert_allclose(wt.numpy(), np.array([[1e10, 0.0, 0.0]], dtype=np.float32), rtol=1e-5)

            # Cancellation stability (FP64 accumulation): [1e8, 1, 1, 1, -1e8, 1, 1, 1] -> total = 6.0
            cancel_l = jt.array(np.array([[1e8, 1.0, 1.0, 1.0, -1e8, 1.0, 1.0, 1.0]], dtype=np.float32))
            cancel_tbl = jt.array(np.arange(8, dtype=np.int32).reshape(1, 8)).int32()
            with jt.no_grad():
                wc, _ = jt.nn.moe_hash_route(
                    cancel_l, jt.array([0], dtype="int32").int32(), cancel_tbl,
                    scoring="identity", renormalize=True, scaling_factor=6.0,
                )
            np.testing.assert_allclose(wc.numpy(), cancel_l.numpy(), rtol=1e-5, atol=1e-5)

            # Scaling factor double-precision parity: 3e38 * 1e-46 == 3e-8 across inference & autograd
            big_h = jt.array(np.array([[3e38]], dtype=np.float32), dtype="float32")
            one_tbl = jt.array(np.array([[0]], dtype=np.int32), dtype="int32")
            with jt.no_grad():
                wh_sc, _ = jt.nn.moe_hash_route(
                    big_h, jt.array([0], dtype="int32"), one_tbl,
                    scoring="identity", renormalize=False, scaling_factor=1e-46,
                )
            np.testing.assert_allclose(wh_sc.numpy(), np.array([[3e-8]], dtype=np.float32), rtol=1e-5)

            big_hg = jt.array(np.array([[3e38]], dtype=np.float32), dtype="float32")
            big_hg.requires_grad = True
            wh_scg, _ = jt.nn.moe_hash_route(
                big_hg, jt.array([0], dtype="int32"), one_tbl,
                scoring="identity", renormalize=False, scaling_factor=1e-46,
            )
            np.testing.assert_allclose(wh_scg.numpy(), np.array([[3e-8]], dtype=np.float32), rtol=1e-5)

            # Differentiable moe_hash_route autograd check (identity + non-finite sigmoid isolation)
            lh_g = jt.array(np.array([[1.2, -0.5, 0.7]], dtype=np.float32), dtype="float32")
            lh_g.requires_grad = True
            tbl_g = jt.array(np.array([[0, 2, -1]], dtype=np.int32), dtype="int32")
            wh_id, ih_id = jt.nn.moe_hash_route(
                lh_g, jt.array([0], dtype="int32"), tbl_g,
                scoring="identity", renormalize=False, scaling_factor=2.0,
            )
            np.testing.assert_array_equal(ih_id.numpy(), np.array([[0, 2, -1]], dtype=np.int32))
            gh_id = jt.grad(wh_id.sum(), lh_g).numpy()
            np.testing.assert_allclose(gh_id, np.array([[2.0, 0.0, 2.0]], dtype=np.float32), atol=1e-5)

            lh_nan = jt.array(np.array([[0.0, np.nan]], dtype=np.float32), dtype="float32")
            lh_nan.requires_grad = True
            tbl_nan = jt.array(np.array([[0, -1]], dtype=np.int32), dtype="int32")
            wh_nan, _ = jt.nn.moe_hash_route(
                lh_nan, jt.array([0], dtype="int32"), tbl_nan,
                scoring="sigmoid", renormalize=False,
            )
            np.testing.assert_allclose(wh_nan.numpy(), np.array([[0.5, 0.0]], dtype=np.float32), atol=1e-6)
            gh_nan = jt.grad(wh_nan.sum(), lh_nan).numpy()
            np.testing.assert_allclose(gh_nan, np.array([[0.25, 0.0]], dtype=np.float32), atol=1e-6)

            lh_pinf = jt.array(np.array([[np.inf, 0.0]], dtype=np.float32), dtype="float32")
            lh_pinf.requires_grad = True
            wh_pinf, _ = jt.nn.moe_hash_route(
                lh_pinf, jt.array([0], dtype="int32"), jt.array([[0]], dtype="int32"),
                scoring="sigmoid", renormalize=False,
            )
            np.testing.assert_allclose(wh_pinf.numpy(), np.array([[1.0]], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(
                jt.grad(wh_pinf.sum(), lh_pinf).numpy(),
                np.array([[0.0, 0.0]], dtype=np.float32),
                atol=1e-6,
            )

            # Out-of-bounds token IDs and out-of-bounds table entries
            bad_tids = jt.array(np.array([-1, 99], dtype=np.int64)).int64()
            with jt.no_grad():
                wb, ib = jt.nn.moe_hash_route(logits[:2], bad_tids, table.int64())
            self.assertEqual(str(ib.dtype), "int64")
            np.testing.assert_array_equal(wb.numpy(), np.zeros((2, 4), dtype=np.float32))
            np.testing.assert_array_equal(ib.numpy(), np.full((2, 4), -1, dtype=np.int64))

    def _run_batched_align(self, use_cuda):
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            counts = jt.array(np.array([5, 0, 3, 8], dtype=np.int32)).int32()
            with jt.no_grad():
                s, e, t = jt.nn.moe_batched_align_block_size(counts, max_tokens_per_batch=8, block_size=4)
            self.assertEqual(tuple(s.shape), (32,))
            self.assertEqual(tuple(e.shape), (8,))
            self.assertEqual(int(t.numpy()[0]), 20)
            exp_s = np.full((32,), 32, dtype=np.int32)
            exp_s[0:5] = np.arange(5, dtype=np.int32)
            exp_s[8:11] = 16 + np.arange(3, dtype=np.int32)
            exp_s[12:20] = 24 + np.arange(8, dtype=np.int32)
            exp_e = np.array([0, 0, 2, 3, 3, -1, -1, -1], dtype=np.int32)
            np.testing.assert_array_equal(s.numpy(), exp_s)
            np.testing.assert_array_equal(e.numpy(), exp_e)

            # Negative and oversized counts clamp safely to [0, max_tokens]
            oob_c = jt.array(np.array([-3, 99], dtype=np.int64)).int64()
            with jt.no_grad():
                so, eo, to = jt.nn.moe_batched_align_block_size(oob_c, max_tokens_per_batch=4, block_size=4)
            self.assertEqual(int(to.numpy()[0]), 4)
            np.testing.assert_array_equal(so.numpy()[:4], np.array([4, 5, 6, 7], dtype=np.int32))
            np.testing.assert_array_equal(eo.numpy(), np.array([1, -1], dtype=np.int32))

            with jt.no_grad():
                s0, e0, t0 = jt.nn.moe_batched_align_block_size(counts, 0, 4)
            self.assertEqual(tuple(s0.shape), (0,))
            self.assertEqual(tuple(e0.shape), (0,))
            self.assertEqual(int(t0.numpy()[0]), 0)

    def _run_grouped_align(self, use_cuda):
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            routes = jt.array(np.array([[2, 0], [1, 2], [0, 3], [2, 1]], dtype=np.int32)).int32()
            gids = jt.array(np.array([0, 1, 0, 2], dtype=np.int32)).int32()
            enabled = jt.array(np.array([1, 0, 1], dtype=np.int32)).int32()
            active = jt.array(np.array([0, 1, 2, -1], dtype=np.int32)).int32()
            emap = jt.array(np.array([1, -1, 0, 2], dtype=np.int32)).int32()
            with jt.no_grad():
                s, e, t = jt.nn.moe_grouped_align_block_size(
                    routes, gids, num_experts=4, block_size=2, num_groups=3,
                    enabled_groups=enabled, active_groups=active, expert_map=emap,
                )
            np.testing.assert_array_equal(t.numpy(), np.array([6, 0, 2], dtype=np.int32))
            self.assertEqual(s.numpy()[0, 0], 0)
            self.assertEqual(s.numpy()[0, 1], 8)
            np.testing.assert_array_equal(s.numpy()[0, 2:4], np.array([1, 4], dtype=np.int32))
            self.assertEqual(s.numpy()[0, 4], 5)
            np.testing.assert_array_equal(e.numpy()[0, :3], np.array([0, 1, 2], dtype=np.int32))
            np.testing.assert_array_equal(s.numpy()[1], np.full(s.shape[1], 8, dtype=np.int32))
            self.assertEqual(s.numpy()[2, 0], 6)
            self.assertEqual(e.numpy()[2, 0], 0)

            # Int64 route 2**32 must be treated as out-of-range, not narrowed to expert 0
            r64 = jt.array(np.array([[1 << 32, 1]], dtype=np.int64), dtype="int64")
            self.assertEqual(int(r64.numpy()[0, 0]), 1 << 32)
            with jt.no_grad():
                s64, e64, t64 = jt.nn.moe_grouped_align_block_size(
                    r64, jt.array([0], dtype="int32"), num_experts=4, block_size=2, num_groups=1,
                )
            np.testing.assert_array_equal(t64.numpy(), np.array([2], dtype=np.int32))
            self.assertEqual(s64.numpy()[0, 0], 1)
            self.assertEqual(e64.numpy()[0, 0], 1)

    def _run_moe_permute(self, use_cuda):
        rng = np.random.RandomState(53)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                x_np = rng.randn(5, 8).astype(np.float32)
                x = jt.array(x_np).cast(dtype)
                routes_np = np.array([[2, 0], [1, 2], [0, 3], [2, 1], [3, 0]], dtype=np.int32)
                routes = jt.array(routes_np).int32()
                with jt.no_grad():
                    px, off, inv, perm = jt.nn.moe_permute(x, routes, num_experts=4)
                self.assertEqual(tuple(px.shape), (10, 8))
                self.assertEqual(str(px.dtype), dtype)
                self.assertEqual(tuple(off.shape), (5,))
                self.assertEqual(str(off.dtype), "int64")
                self.assertEqual(tuple(inv.shape), (5, 2))
                self.assertEqual(tuple(perm.shape), (10,))

                flat = routes_np.reshape(-1)
                ref_perm = np.argsort(flat, kind="stable").astype(np.int32)
                ref_inv = np.empty_like(ref_perm)
                ref_inv[ref_perm] = np.arange(10, dtype=np.int32)
                ref_off = np.searchsorted(flat[ref_perm], np.arange(5, dtype=np.int32)).astype(np.int64)
                np.testing.assert_array_equal(perm.numpy(), ref_perm)
                np.testing.assert_array_equal(inv.numpy(), ref_inv.reshape(5, 2))
                np.testing.assert_array_equal(off.numpy(), ref_off)
                ref_px = x.detach().float32().numpy()[ref_perm // 2]
                np.testing.assert_array_equal(px.detach().float32().numpy(), ref_px)

            # Non-zero storage offset slice
            x_big = jt.array(rng.randn(7, 8).astype(np.float32))[2:5]
            r_sub = jt.array(np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)).int64()
            with jt.no_grad():
                px2, off2, inv2, perm2 = jt.nn.moe_permute(x_big, r_sub, num_experts=2)
            np.testing.assert_array_equal(off2.numpy(), np.array([0, 2, 6], dtype=np.int64))
            np.testing.assert_array_equal(perm2.numpy(), np.array([1, 2, 0, 3, 4, 5], dtype=np.int32))
            np.testing.assert_array_equal(px2.numpy(), x_big.numpy()[perm2.numpy() // 2])

            # hidden == 0 must still produce exact permutation metadata and preserve autograd graph
            x0 = jt.empty((2, 0), dtype="float32")
            x0.requires_grad = True
            r0 = jt.array(np.array([[1], [0]], dtype=np.int32), dtype="int32")
            px0, off0, inv0, perm0 = jt.nn.moe_permute(x0, r0, num_experts=2)
            self.assertEqual(tuple(px0.shape), (2, 0))
            np.testing.assert_array_equal(off0.numpy(), np.array([0, 1, 2], dtype=np.int64))
            np.testing.assert_array_equal(perm0.numpy(), np.array([1, 0], dtype=np.int32))
            np.testing.assert_array_equal(inv0.numpy(), np.array([[1], [0]], dtype=np.int32))
            gx0 = jt.core.grad_optional(px0.sum(), [x0])[0]
            self.assertIsNotNone(gx0)
            self.assertEqual(tuple(gx0.shape), (2, 0))

            # Autograd through moe_permute back to x
            xg_np = rng.randn(3, 4).astype(np.float32)
            xg = jt.array(xg_np)
            xg.requires_grad = True
            rg = jt.array(np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)).int32()
            pxg, _, _, permg = jt.nn.moe_permute(xg, rg, num_experts=2)
            w_loss = rng.randn(6, 4).astype(np.float32)
            grad_x = jt.grad((pxg * jt.array(w_loss)).sum(), xg).numpy()
            ref_gx = np.zeros_like(xg_np)
            for pos, flat_i in enumerate(permg.numpy().tolist()):
                ref_gx[flat_i // 2] += w_loss[pos]
            np.testing.assert_allclose(grad_x, ref_gx, rtol=1e-5, atol=1e-6)

    def test_cpu_moe_routing_ops(self):
        self._run_moe_topk(use_cuda=False)
        self._run_moe_grouped_topk(use_cuda=False)
        self._run_moe_hash_route(use_cuda=False)
        self._run_batched_align(use_cuda=False)
        self._run_grouped_align(use_cuda=False)
        self._run_moe_permute(use_cuda=False)

    def test_cpu_routing_long_lived_param_no_graph_retention(self):
        """Repeated training steps on a persistent parameter must not leak graphs."""
        def _liveness():
            jt.sync_all()
            gc.collect()
            jt.clean()
            return jt.liveness_info()

        def _step(api_name, param, tids, tbl, eager, retain, recompute):
            x = param * 1.25 if recompute else param
            if api_name == "moe_grouped_topk":
                w, _ = jt.nn.moe_grouped_topk(x, 2, renormalize=True)
            elif api_name == "moe_topk":
                w, _ = jt.nn.moe_topk(x, 2, renormalize=True)
            else:
                w, _ = jt.nn.moe_hash_route(
                    x, tids, tbl, scoring="identity", renormalize=True
                )
            if eager:
                w.sync()
            jt.grad((w * w).sum(), param, retain_graph=retain).sync()

        with jt.flag_scope(use_cuda=0):
            for api_name in ("moe_grouped_topk", "moe_topk", "moe_hash_route"):
                for eager in (False, True):
                    for retain in (False, True):
                        for recompute in (False, True):
                            p = jt.array(np.ones((32, 8), dtype=np.float32))
                            p.requires_grad = True
                            tids = jt.array(np.arange(32, dtype=np.int32))
                            tbl = jt.array(
                                np.tile(np.array([[0, 1]], dtype=np.int32), (32, 1))
                            )
                            base = _liveness()
                            for _ in range(12):
                                _step(api_name, p, tids, tbl, eager, retain, recompute)
                            after = _liveness()
                            self.assertEqual(
                                after["hold_vars"],
                                base["hold_vars"],
                                (api_name, eager, retain, recompute, base, after),
                            )
                            self.assertEqual(
                                after["lived_vars"],
                                base["lived_vars"],
                                (api_name, eager, retain, recompute, base, after),
                            )
                            self.assertEqual(after["lived_ops"], 0)
                            del p, tids, tbl

            # Repeated jt.grad(loss, x, retain_graph=True) overwriting the same
            # local variable must not accumulate historical backward graphs.
            for eager in (False, True):
                x_rep = jt.array(
                    np.linspace(0.25, 1.25, 512, dtype=np.float32).reshape(256, 2),
                    dtype="float32",
                )
                x_rep.requires_grad = True
                w_rep, _ = jt.nn.moe_grouped_topk(x_rep, 2, renormalize=True)
                if eager:
                    w_rep.sync()
                loss_rep = (w_rep * w_rep).sum()
                jt.sync_all()
                g_rep = jt.grad(loss_rep, x_rep, retain_graph=True)
                g_rep.sync()
                first_info = _liveness()
                for _step in range(16):
                    g_rep = jt.grad(loss_rep, x_rep, retain_graph=True)
                    g_rep.sync()
                later_info = _liveness()
                self.assertEqual(later_info["hold_vars"], first_info["hold_vars"])
                self.assertEqual(later_info["lived_vars"], first_info["lived_vars"])
                self.assertEqual(later_info["lived_ops"], first_info["lived_ops"])
                del g_rep, loss_rep, w_rep, x_rep

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled,
                         "CUDA required")
    def test_cuda_moe_routing_ops(self):
        from jittor._runtime.dispatch import override_kernel, select_kernel
        from jittor.backends.cuda.kernels.nn import moe_routing_cuda as _rc

        self._run_moe_topk(use_cuda=True)
        self._run_moe_grouped_topk(use_cuda=True)
        self._run_moe_hash_route(use_cuda=True)
        self._run_batched_align(use_cuda=True)
        self._run_grouped_align(use_cuda=True)
        self._run_moe_permute(use_cuda=True)

        # Verify real registered CUDA kernels pass dtype selection across mixed dtypes
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_topk = getattr(_rc._moe_topk_cuda, "__wrapped__", _rc._moe_topk_cuda)
            raw_grp = getattr(_rc._moe_grouped_topk_cuda, "__wrapped__", _rc._moe_grouped_topk_cuda)
            raw_hash = getattr(_rc._moe_hash_route_cuda, "__wrapped__", _rc._moe_hash_route_cuda)
            raw_bat = getattr(_rc._moe_batched_align_block_size_cuda, "__wrapped__", _rc._moe_batched_align_block_size_cuda)
            raw_galn = getattr(_rc._moe_grouped_align_block_size_cuda, "__wrapped__", _rc._moe_grouped_align_block_size_cuda)
            raw_perm = getattr(_rc._moe_permute_cuda, "__wrapped__", _rc._moe_permute_cuda)

            for fdt in ("float32", "float16", "bfloat16"):
                x = jt.ones((3, 8), fdt)
                b = jt.zeros((8,), fdt)
                pm = jt.zeros((3,), "bool")
                self.assertIs(select_kernel("nn.moe_topk.inference", x, b, pm), raw_topk)
                self.assertIs(select_kernel("nn.moe_grouped_topk.inference", x, b), raw_grp)
                for idt in ("int32", "int64"):
                    tids = jt.zeros((3,), idt)
                    tbl = jt.zeros((4, 2), idt)
                    r2 = jt.zeros((3, 2), idt)
                    self.assertIs(select_kernel("nn.moe_hash_route.inference", x, tids, tbl, pm), raw_hash)
                    self.assertIs(select_kernel("nn.moe_permute.inference", x, r2), raw_perm)
            for idt in ("int32", "int64"):
                c = jt.ones((4,), idt)
                r2 = jt.zeros((3, 2), idt)
                g = jt.zeros((3,), idt)
                self.assertIs(select_kernel("nn.moe_batched_align_block_size.inference", c), raw_bat)
                self.assertIs(
                    select_kernel("nn.moe_grouped_align_block_size.inference", r2, g, jt.ones((2,), "bool"), g, c),
                    raw_galn,
                )

        # Verify all 6 CUDA kernels execute and return non-None
        hits = {"topk": 0, "grouped": 0, "hash": 0, "batched": 0, "galn": 0, "perm": 0}

        def _spy(key, fn):
            raw = getattr(fn, "__wrapped__", fn)

            def _wrapped(*args, **kwargs):
                res = raw(*args, **kwargs)
                self.assertIsNotNone(res, "%s CUDA kernel unexpectedly returned None" % key)
                hits[key] += 1
                return res

            return _wrapped

        with jt.flag_scope(use_cuda=1), \
             override_kernel("nn.moe_topk.inference", "cuda", _spy("topk", _rc._moe_topk_cuda)), \
             override_kernel("nn.moe_grouped_topk.inference", "cuda", _spy("grouped", _rc._moe_grouped_topk_cuda)), \
             override_kernel("nn.moe_hash_route.inference", "cuda", _spy("hash", _rc._moe_hash_route_cuda)), \
             override_kernel("nn.moe_batched_align_block_size.inference", "cuda", _spy("batched", _rc._moe_batched_align_block_size_cuda)), \
             override_kernel("nn.moe_grouped_align_block_size.inference", "cuda", _spy("galn", _rc._moe_grouped_align_block_size_cuda)), \
             override_kernel("nn.moe_permute.inference", "cuda", _spy("perm", _rc._moe_permute_cuda)):
            with jt.no_grad():
                x = jt.ones((4, 8), "bfloat16")
                jt.nn.moe_topk(x, 2)[0].sync()
                jt.nn.moe_grouped_topk(x, 2, num_groups=2, topk_groups=1)[0].sync()
                jt.nn.moe_hash_route(x, jt.zeros((4,), "int32"), jt.zeros((2, 2), "int32"))[0].sync()
                jt.nn.moe_batched_align_block_size(jt.ones((4,), "int32"), 4, 2)[0].sync()
                jt.nn.moe_grouped_align_block_size(jt.zeros((4, 2), "int32"), jt.zeros((4,), "int32"), 4, 2, 2)[0].sync()
                jt.nn.moe_permute(x, jt.zeros((4, 2), "int32"), 4)[0].sync()
        self.assertEqual(hits, {"topk": 1, "grouped": 1, "hash": 1, "batched": 1, "galn": 1, "perm": 1})

        # Review regressions: allocation-overflow rejection, sign-stable sigmoid,
        # FP64 softmax denominator parity, and explicit CPU placement preservation.
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            with self.assertRaises(ValueError):
                jt.nn.moe_permute(jt.ones((1, 4), "float32"), jt.zeros((1, 1), "int32"), 1 << 61)
            with self.assertRaises(ValueError):
                jt.nn.moe_grouped_align_block_size(
                    jt.zeros((1, 1), "int32"), jt.zeros((1,), "int32"),
                    2147483647, 1, 1073741825,
                )

            # Sign-stable sigmoid at [-90, -89] matches FP64 reference on CUDA & CPU
            neg_sig = jt.array(np.array([[-90.0, -89.0]], dtype=np.float32), dtype="float32")
            w_raw_g, i_raw_g = jt.nn.moe_topk(neg_sig, 2, scoring="sigmoid", renormalize=False)
            w_rn_g, i_rn_g = jt.nn.moe_topk(neg_sig, 2, scoring="sigmoid", renormalize=True)
            np.testing.assert_array_equal(i_raw_g.numpy(), np.array([[1, 0]], dtype=np.int32))
            np.testing.assert_allclose(
                w_rn_g.numpy(),
                np.array([[1.0 / (1.0 + np.exp(-1.0)), np.exp(-1.0) / (1.0 + np.exp(-1.0))]], dtype=np.float32),
                rtol=1e-4, atol=1e-5,
            )

            # Softmax FP64 denominator parity between CPU and CUDA on tie-sensitive bias
            sm_logits = np.array([[0.0, -17.0, -17.0, -17.0]], dtype=np.float32)
            sm_bias = np.array([-1.0 + 2.0**-24, 0.0, 0.0, 0.0], dtype=np.float32)
            with jt.flag_scope(use_cuda=0):
                w_sm_c, i_sm_c = jt.nn.moe_topk(
                    jt.array(sm_logits), 1, scoring="softmax", correction_bias=jt.array(sm_bias),
                )
            w_sm_g, i_sm_g = jt.nn.moe_topk(
                jt.array(sm_logits), 1, scoring="softmax", correction_bias=jt.array(sm_bias),
            )
            np.testing.assert_array_equal(i_sm_g.numpy(), i_sm_c.numpy())
            np.testing.assert_allclose(w_sm_g.numpy(), w_sm_c.numpy(), rtol=1e-6, atol=1e-7)

            # Explicitly CPU-placed inputs under use_cuda=1 keep CPU placement on portable/empty paths
            with jt.flag_scope(use_cuda=0):
                cx = jt.ones((2, 4), "float32").cpu().stop_grad()
                cx_e = jt.empty((0, 4), "float32").cpu().stop_grad()
                cr = jt.zeros((2, 2), "int32").cpu()
                cr_e = jt.empty((0, 2), "int32").cpu()
                cg = jt.zeros((2,), "int32").cpu()
                cg_e = jt.empty((0,), "int32").cpu()
                cc = jt.ones((2,), "int32").cpu()
            for out_tuple in (
                jt.nn.moe_topk(cx_e, 1),
                jt.nn.moe_grouped_topk(cx_e, 1),
                jt.nn.moe_batched_align_block_size(cc, 2, 2),
                jt.nn.moe_grouped_align_block_size(cr, cg, 2, 2, 1),
                jt.nn.moe_grouped_align_block_size(cr_e, cg_e, 2, 2, 1),
                jt.nn.moe_permute(cx, cr, 2),
                jt.nn.moe_permute(cx_e, cr_e, 2),
            ):
                for t in out_tuple:
                    self.assertEqual(int(t.placement_backend), 0)

    def test_cpu_review_regressions(self):
        with jt.flag_scope(use_cuda=0):
            with self.assertRaises(ValueError):
                jt.nn.moe_permute(jt.ones((1, 4), "float32"), jt.zeros((1, 1), "int32"), 1 << 61)
            with self.assertRaises(ValueError):
                jt.nn.moe_grouped_align_block_size(
                    jt.zeros((1, 1), "int32"), jt.zeros((1,), "int32"),
                    2147483647, 1, 1073741825,
                )
            neg_sig = jt.array(np.array([[-90.0, -89.0]], dtype=np.float32), dtype="float32")
            neg_sig.requires_grad = True
            w_rn, i_rn = jt.nn.moe_topk(neg_sig, 2, scoring="sigmoid", renormalize=True)
            np.testing.assert_array_equal(i_rn.numpy(), np.array([[1, 0]], dtype=np.int32))
            ref_rn = np.array([[1.0 / (1.0 + np.exp(-1.0)), np.exp(-1.0) / (1.0 + np.exp(-1.0))]], dtype=np.float32)
            np.testing.assert_allclose(w_rn.numpy(), ref_rn, rtol=1e-4, atol=1e-5)
            g_sig = jt.grad(w_rn[0, 0], neg_sig).numpy()
            self.assertTrue(np.all(np.isfinite(g_sig)))
            self.assertGreater(float(g_sig[0, 1]), 0.1)
            self.assertLess(float(g_sig[0, 0]), -0.1)

            w_hr, _ = jt.nn.moe_hash_route(
                neg_sig.detach(), jt.array([0], dtype="int32"),
                jt.array([[0, 1]], dtype="int32"), scoring="sigmoid", renormalize=True,
            )
            np.testing.assert_allclose(w_hr.numpy(), ref_rn[:, ::-1], rtol=1e-4, atol=1e-5)

            sm_logits = np.array([[0.0, -17.0, -17.0, -17.0]], dtype=np.float32)
            sm_bias = np.array([-1.0 + 2.0**-24, 0.0, 0.0, 0.0], dtype=np.float32)
            _, i_sm = jt.nn.moe_topk(
                jt.array(sm_logits), 1, scoring="softmax", correction_bias=jt.array(sm_bias),
            )
            self.assertEqual(int(i_sm.numpy()[0, 0]), 1)


    def test_nonpositive_renorm_masked_softmax_and_saturated_sigmoid_grads(self):
        """P1-1, P1-2, P1-3: finite-difference verified autograd regressions."""
        with jt.flag_scope(use_cuda=0):
            # P1-1a: moe_hash_route identity renormalized with nonpositive sum [-2, -1]
            x_h = jt.array(np.array([[-2.0, -1.0]], dtype=np.float32), dtype="float32")
            x_h.requires_grad = True
            w_h, _ = jt.nn.moe_hash_route(
                x_h,
                jt.array([0], dtype="int32"),
                jt.array([[0, 1]], dtype="int32"),
                scoring="identity",
                renormalize=True,
            )
            np.testing.assert_allclose(w_h.numpy(), np.array([[-2.0, -1.0]], dtype=np.float32), rtol=1e-6, atol=1e-6)
            g_h = jt.grad(w_h[0, 0], x_h).numpy()
            np.testing.assert_allclose(g_h, np.array([[1.0, 0.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)

            # P1-1b: moe_grouped_topk probability renormalized with negative sum [-1, -2]
            x_g = jt.array(np.array([[-1.0, -2.0]], dtype=np.float32), dtype="float32")
            x_g.requires_grad = True
            w_g, idx_g = jt.nn.moe_grouped_topk(
                x_g, 2, scoring="probability", renormalize=True,
            )
            np.testing.assert_array_equal(idx_g.numpy(), np.array([[0, 1]], dtype=np.int32))
            np.testing.assert_allclose(w_g.numpy(), np.array([[1.0 / 3.0, 2.0 / 3.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)
            g_g = jt.grad(w_g[0, 0], x_g).numpy()
            np.testing.assert_allclose(g_g, np.array([[-2.0 / 9.0, 1.0 / 9.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)

            # P1-2: softmax with -Inf mask preserves finite expert gradients; +Inf/NaN/all -Inf stay zero
            x_sm = jt.array(np.array([[1.0, 0.0, -np.inf]], dtype=np.float32), dtype="float32")
            x_sm.requires_grad = True
            w_sm, idx_sm = jt.nn.moe_topk(x_sm, 1, scoring="softmax", renormalize=False)
            np.testing.assert_array_equal(idx_sm.numpy(), np.array([[0]], dtype=np.int32))
            p0 = 1.0 / (1.0 + np.exp(-1.0))
            expected_g = p0 * (1.0 - p0)
            g_sm = jt.grad(w_sm[0, 0], x_sm).numpy()
            np.testing.assert_allclose(g_sm, np.array([[expected_g, -expected_g, 0.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)

            # All-negative finite logits + -Inf mask (row_max must ignore -Inf, not clamp to 0)
            x_sm_neg = jt.array(np.array([[-5.0, -6.0, -np.inf]], dtype=np.float32), dtype="float32")
            x_sm_neg.requires_grad = True
            w_sm_neg, _ = jt.nn.moe_topk(x_sm_neg, 1, scoring="softmax", renormalize=False)
            g_sm_neg = jt.grad(w_sm_neg[0, 0], x_sm_neg).numpy()
            np.testing.assert_allclose(g_sm_neg, np.array([[expected_g, -expected_g, 0.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)

            for bad_row in (
                [1.0, 0.0, np.inf],
                [1.0, 0.0, np.nan],
                [-np.inf, -np.inf, -np.inf],
            ):
                x_bad = jt.array(np.array([bad_row], dtype=np.float32), dtype="float32")
                x_bad.requires_grad = True
                w_bad, _ = jt.nn.moe_topk(x_bad, 1, scoring="softmax", renormalize=False)
                g_bad = jt.grad(w_bad.sum(), x_bad).numpy()
                np.testing.assert_array_equal(g_bad, np.zeros((1, 3), dtype=np.float32))

            # P1-3: renormalized sigmoid with [+Inf, 0.0] keeps saturated 1.0 in denominator -> dw0/dx1 = -1/9, dw1/dx1 = +1/9
            for fn_name in ("moe_topk", "moe_grouped_topk", "moe_hash_route"):
                x_inf = jt.array(np.array([[np.inf, 0.0]], dtype=np.float32), dtype="float32")
                x_inf.requires_grad = True
                if fn_name == "moe_topk":
                    w_inf, idx_inf = jt.nn.moe_topk(x_inf, 2, scoring="sigmoid", renormalize=True)
                elif fn_name == "moe_grouped_topk":
                    w_inf, idx_inf = jt.nn.moe_grouped_topk(x_inf, 2, scoring="sigmoid", renormalize=True)
                else:
                    w_inf, idx_inf = jt.nn.moe_hash_route(
                        x_inf,
                        jt.array([0], dtype="int32"),
                        jt.array([[0, 1]], dtype="int32"),
                        scoring="sigmoid",
                        renormalize=True,
                    )
                np.testing.assert_allclose(w_inf.numpy(), np.array([[2.0 / 3.0, 1.0 / 3.0]], dtype=np.float32), rtol=1e-5, atol=1e-6)
                g0 = jt.grad(w_inf[0, 0], x_inf).numpy()
                g1 = jt.grad(w_inf[0, 1], x_inf).numpy()
                np.testing.assert_allclose(g0, np.array([[0.0, -1.0 / 9.0]], dtype=np.float32), rtol=1e-5, atol=1e-6, err_msg=fn_name)
                np.testing.assert_allclose(g1, np.array([[0.0, 1.0 / 9.0]], dtype=np.float32), rtol=1e-5, atol=1e-6, err_msg=fn_name)

    @unittest.skipUnless(jt.has_cuda, "requires CUDA")
    def test_cuda_limit_boundaries_and_fallback_parity(self):
        """P2-4: Verify CUDA dispatch at k=32 / num_groups=256 and clean portable fallback at k=33 / num_groups=257."""
        import importlib
        moe_mod = importlib.import_module("jittor.nn.moe_routing")
        cuda_mod = importlib.import_module("jittor.backends.cuda.kernels.nn.moe_routing_cuda")
        orig_topk = cuda_mod._moe_topk_cuda
        orig_grp = cuda_mod._moe_grouped_topk_cuda
        calls = []

        def spy_topk(*args, **kwargs):
            res = orig_topk(*args, **kwargs)
            calls.append(("topk", kwargs.get("k", args[1] if len(args) > 1 else None), res is not None))
            return res

        def spy_grp(*args, **kwargs):
            res = orig_grp(*args, **kwargs)
            calls.append(("grouped", kwargs.get("num_groups", 1), args[1] if len(args) > 1 else kwargs.get("k"), res is not None))
            return res

        orig_select = moe_mod.select_kernel

        def spy_select(name, *args, **kwargs):
            kfn = orig_select(name, *args, **kwargs)
            if name == "nn.moe_topk.inference" and kfn is not None:
                return spy_topk
            if name == "nn.moe_grouped_topk.inference" and kfn is not None:
                return spy_grp
            return kfn

        rng = np.random.RandomState(42)
        logits_np = rng.randn(3, 64).astype(np.float32)
        grp256_np = rng.randn(2, 256).astype(np.float32)
        grp257_np = rng.randn(2, 257).astype(np.float32)

        moe_mod.select_kernel = spy_select
        try:
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                w32_g, i32_g = jt.nn.moe_topk(jt.array(logits_np), 32, scoring="softmax", renormalize=True)
                w33_g, i33_g = jt.nn.moe_topk(jt.array(logits_np), 33, scoring="softmax", renormalize=True)
                wg256_g, ig256_g = jt.nn.moe_grouped_topk(jt.array(grp256_np), 32, num_groups=256, topk_groups=32, scoring="sigmoid", renormalize=True)
                wg257_g, ig257_g = jt.nn.moe_grouped_topk(jt.array(grp257_np), 4, num_groups=257, topk_groups=4, scoring="sigmoid", renormalize=True)
                wg33_g, ig33_g = jt.nn.moe_grouped_topk(jt.array(grp256_np), 33, num_groups=64, topk_groups=16, scoring="sigmoid", renormalize=True)
                for t in (w32_g, i32_g, w33_g, i33_g, wg256_g, ig256_g, wg257_g, ig257_g, wg33_g, ig33_g):
                    t.sync()
        finally:
            moe_mod.select_kernel = orig_select

        self.assertIn(("topk", 32, True), calls)
        self.assertIn(("topk", 33, False), calls)
        self.assertIn(("grouped", 256, 32, True), calls)
        self.assertIn(("grouped", 257, 4, False), calls)
        self.assertIn(("grouped", 64, 33, False), calls)

        with jt.flag_scope(use_cuda=0), jt.no_grad():
            w32_c, i32_c = jt.nn.moe_topk(jt.array(logits_np), 32, scoring="softmax", renormalize=True)
            w33_c, i33_c = jt.nn.moe_topk(jt.array(logits_np), 33, scoring="softmax", renormalize=True)
            wg256_c, ig256_c = jt.nn.moe_grouped_topk(jt.array(grp256_np), 32, num_groups=256, topk_groups=32, scoring="sigmoid", renormalize=True)
            wg257_c, ig257_c = jt.nn.moe_grouped_topk(jt.array(grp257_np), 4, num_groups=257, topk_groups=4, scoring="sigmoid", renormalize=True)
            wg33_c, ig33_c = jt.nn.moe_grouped_topk(jt.array(grp256_np), 33, num_groups=64, topk_groups=16, scoring="sigmoid", renormalize=True)

        for (wg, ig), (wc, ic) in (
            ((w32_g, i32_g), (w32_c, i32_c)),
            ((w33_g, i33_g), (w33_c, i33_c)),
            ((wg256_g, ig256_g), (wg256_c, ig256_c)),
            ((wg257_g, ig257_g), (wg257_c, ig257_c)),
            ((wg33_g, ig33_g), (wg33_c, ig33_c)),
        ):
            np.testing.assert_array_equal(ig.numpy(), ic.numpy())
            np.testing.assert_allclose(wg.numpy(), wc.numpy(), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
