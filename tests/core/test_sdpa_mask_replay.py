# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Default-SDPA replay: the causal-mask verdict must not block a capture.

``causal_mask_rewrite`` reads a boolean attention mask back to the host to
decide whether the mask can be replaced by ``is_causal=True``.  That read is
a value-dependent branch, so a capture refuses the trace and the default-SDPA
path rebuilds its Python graph on every call.  While tracing, the rewrite now
leaves the mask on the device.  These tests pin three things: the rewrite
still runs outside a capture, inference and whole training steps now replay
with default SDPA, and a replay answers correctly for *different mask values*
of the same shape (the captured graph treats the mask as an input).
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import unittest
import pytest

import numpy as np

import jittor as jt
from jittor import nn
from jittor._runtime import step_capture
from jittor._runtime.graph_replay import graph_replay
from jittor.nn.functional.attention import causal_mask_rewrite


def _has_cuda():
    return _test_capability.check_accelerator("cuda", backend=jt).enabled


class _Attention(nn.Module):
    def execute(self, query, key, value, mask):
        return nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=False)


def _inputs(seed=0, batch=2, heads=2, length=16, dim=8):
    rs = np.random.RandomState(seed)
    shape = (batch, heads, length, dim)
    query = jt.array(rs.randn(*shape).astype("float32")).cuda()
    key = jt.array(rs.randn(*shape).astype("float32")).cuda()
    value = jt.array(rs.randn(*shape).astype("float32")).cuda()
    mask = jt.array(np.tril(np.ones((1, 1, length, length))).astype("bool")).cuda()
    jt.sync([query, key, value, mask])
    return query, key, value, mask


def _random_mask(seed, length=16):
    rs = np.random.RandomState(seed)
    mask = jt.array((rs.rand(length, length) > 0.3).astype("bool")).reshape((1, 1, length, length)).cuda()
    jt.sync([mask])
    return mask


def _make_step(weight, lr=0.01):
    def step(query, key, value, mask):
        out = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=False)
        loss = (out.reshape((-1, out.shape[-1])) @ weight).sum()
        grad, = jt.grad(loss, [weight])
        # Not in place: the replay writes the new Var back into the holder.
        weight.update(weight - lr * grad)
        return loss
    return step


@unittest.skipUnless(_has_cuda(), "the rewrite only runs on the cuda/cpu SDPA paths")
@_test_preserve_policy(jt, "use_cuda", "keep_graph", "auto_graph_replay")
@pytest.mark.cuda
class TestSdpaMaskReplay(unittest.TestCase):

    def test_rewrite_still_applies_outside_capture(self):
        query, key, _, mask = _inputs()
        self.assertTrue(causal_mask_rewrite(query, key, mask, False))

    def test_rewrite_is_skipped_while_tracing(self):
        query, key, _, mask = _inputs()
        from jittor._runtime import graph_replay as _graph_replay
        _graph_replay._TRACING[0] += 1
        try:
            self.assertFalse(causal_mask_rewrite(query, key, mask, False))
        finally:
            _graph_replay._TRACING[0] -= 1
        self.assertTrue(causal_mask_rewrite(query, key, mask, False))

    def test_inference_replay_engages_with_default_sdpa(self):
        capture_inputs = _inputs(seed=0)
        model = _Attention()
        with jt.no_grad():
            eager_capture = model(*capture_inputs).numpy()
        replay = graph_replay(model, *capture_inputs)
        with jt.no_grad():
            replay(*capture_inputs)  # capture
            replayed = replay(*capture_inputs)  # replay
        self.assertIsNone(replay.refused)
        self.assertGreaterEqual(replay.stats["replayed"], 1)
        np.testing.assert_allclose(replayed.numpy(), eager_capture,
                                   atol=1e-4, rtol=1e-4)

    def test_replay_reads_new_mask_values_not_the_traced_verdict(self):
        capture_inputs = _inputs(seed=0)
        model = _Attention()
        replay = graph_replay(model, *capture_inputs)
        with jt.no_grad():
            replay(*capture_inputs)  # capture on a causal mask
            other = _inputs(seed=1)
            other_mask = _random_mask(seed=7)
            other_inputs = (other[0], other[1], other[2], other_mask)
            eager = model(*other_inputs).numpy()
            replayed = replay(*other_inputs).numpy()
        self.assertIsNone(replay.refused)
        np.testing.assert_allclose(replayed, eager, atol=1e-4, rtol=1e-4)

    def test_step_capture_replays_a_default_sdpa_training_step(self):
        query, key, value, mask = _inputs()
        rs = np.random.RandomState(3)
        captured_weight = jt.array((0.1 * rs.randn(8, 8)).astype("float32")).cuda()
        eager_weight = captured_weight.clone()
        jt.sync([captured_weight, eager_weight])

        captured = step_capture.StepCapture(_make_step(captured_weight))
        eager = _make_step(eager_weight)
        captured_losses, eager_losses = [], []
        for _ in range(4):
            captured_losses.append(float(captured(query, key, value, mask).numpy()))
            eager_losses.append(float(eager(query, key, value, mask).numpy()))
        self.assertIsNone(captured.refused)
        self.assertGreaterEqual(captured.stats["replayed"], 1)
        np.testing.assert_allclose(captured_weight.numpy(), eager_weight.numpy(),
                                   atol=1e-4, rtol=1e-3)
        np.testing.assert_allclose(captured_losses, eager_losses, atol=1e-4, rtol=1e-4)


    def test_sdpa_bool_causal_mask_under_use_cuda_zero(self):
        # Regression for #19169: explicit .cuda() inputs under ambient
        # jt.flags.use_cuda == 0 must keep helper tensors created in
        # _make_on_device pinned to CUDA and execute SDPA on device.
        q, k, v, mask = _inputs(seed=7)
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            self.assertTrue(causal_mask_rewrite(q, k, mask, False))
            y_mask = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False
            )
            y_causal = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=True
            )
            jt.sync([y_mask, y_causal])
            self.assertEqual(y_mask.location(), "device")
            self.assertEqual(int(y_mask.device_id), int(q.device_id))
            self.assertEqual(y_causal.location(), "device")
            np.testing.assert_allclose(y_mask.numpy(), y_causal.numpy(), rtol=1e-5, atol=1e-5)

        # FollowRuntime inputs (placement_backend == -1) follow the ambient
        # use_cuda=0 policy and must still compute matching results on CPU.
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            q2 = jt.array(q.numpy())
            k2 = jt.array(k.numpy())
            v2 = jt.array(v.numpy())
            mask2 = jt.array(mask.numpy())
            jt.sync([q2, k2, v2, mask2])
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            self.assertTrue(causal_mask_rewrite(q2, k2, mask2, False))
            y_mask2 = nn.functional.scaled_dot_product_attention(
                q2, k2, v2, attn_mask=mask2, is_causal=False
            )
            jt.sync([y_mask2])
            self.assertEqual(y_mask2.location(), "cpu")
            np.testing.assert_allclose(y_mask2.numpy(), y_causal.numpy(), rtol=1e-5, atol=1e-5)


    def test_graph_replay_rewrites_pure_const_causal_and_padded_masks(self):
        from jittor.nn.functional import attention as attn_mod
        from jittor._runtime import graph_replay as _gr

        class _StaticCausal(nn.Module):
            def execute(self, q, k, v):
                s = int(q.shape[-2])
                mask = jt.tril(jt.ones((1, 1, s, s), dtype="bool"))
                return nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False
                )

        pseen = []

        class _StaticPaddedCausal(nn.Module):
            def execute(self, q, k_pad, v_pad):
                s = int(q.shape[-2])
                kl = int(k_pad.shape[-2])
                mask = jt.zeros((1, 1, s, kl), dtype="bool")
                mask[:, :, :, :s] = jt.tril(jt.ones((1, 1, s, s), dtype="bool"))
                if attn_mod.padded_causal_mask_rewrite(q, k_pad, mask, False, value=v_pad):
                    pseen.append((bool(_gr._TRACING[0]), True))
                    return nn.functional.scaled_dot_product_attention(
                        q, k_pad[:, :, :s, :], v_pad[:, :, :s, :], attn_mask=None, is_causal=True
                    )
                pseen.append((bool(_gr._TRACING[0]), False))
                return nn.functional.scaled_dot_product_attention(
                    q, k_pad, v_pad, attn_mask=mask, is_causal=False
                )

        class _StaticSlidingWindow(nn.Module):
            def execute(self, q, k, v):
                s = int(q.shape[-2])
                idx = jt.arange(s)
                diff = idx.reshape((s, 1)) - idx.reshape((1, s))
                mask = ((diff >= 0) & (diff < 4)).reshape((1, 1, s, s))
                return nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False
                )

        q1, k1, v1, _ = _inputs(seed=11, batch=1, heads=2, length=16, dim=8)
        q2, k2, v2, _ = _inputs(seed=12, batch=1, heads=2, length=16, dim=8)

        # (a) Pure-const causal mask is rewritten to is_causal=True during graph_replay
        m_causal = _StaticCausal()
        with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
            ref1 = m_causal(q1, k1, v1).numpy()
            ref2 = m_causal(q2, k2, v2).numpy()
        seen = []
        orig_ect = attn_mod._exactly_causal_traced
        def spy_ect(*a, **kw):
            val = orig_ect(*a, **kw)
            seen.append((bool(_gr._TRACING[0]), val))
            return val
        attn_mod._exactly_causal_traced = spy_ect
        try:
            rep = graph_replay(m_causal)
            with jt.no_grad():
                for _ in range(3):
                    out1 = rep(q1, k1, v1)
                out1_np = out1.numpy()
                out2_np = rep(q2, k2, v2).numpy()
        finally:
            attn_mod._exactly_causal_traced = orig_ect
        self.assertIsNone(rep.refused)
        self.assertGreaterEqual(rep.stats["replayed"], 1)
        self.assertTrue(any(tr and val for tr, val in seen), f"expected rewrite during trace, got {seen}")
        np.testing.assert_allclose(out1_np, ref1, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out2_np, ref2, rtol=1e-4, atol=1e-4)

        # (b) Pure-const padded-causal mask built via pure setitem is rewritten during graph_replay
        qp1, kp1, vp1, _ = _inputs(seed=21, batch=1, heads=2, length=32, dim=64)
        qp2, kp2, vp2, _ = _inputs(seed=22, batch=1, heads=2, length=32, dim=64)
        qp1, kp1, vp1 = qp1.bfloat16(), kp1.bfloat16(), vp1.bfloat16()
        qp2, kp2, vp2 = qp2.bfloat16(), kp2.bfloat16(), vp2.bfloat16()
        pad = jt.zeros((1, 2, 16, 64), dtype="bfloat16").cuda()
        k1_pad = jt.concat([kp1, pad], dim=2)
        v1_pad = jt.concat([vp1, pad], dim=2)
        k2_pad = jt.concat([kp2, pad], dim=2)
        v2_pad = jt.concat([vp2, pad], dim=2)
        jt.sync([qp1, qp2, k1_pad, v1_pad, k2_pad, v2_pad])
        m_pad = _StaticPaddedCausal()
        with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
            pref1 = m_pad(qp1, k1_pad, v1_pad).float32().numpy()
            pref2 = m_pad(qp2, k2_pad, v2_pad).float32().numpy()
        pseen.clear()
        rep_pad = graph_replay(m_pad)
        with jt.no_grad():
            for _ in range(3):
                pout1 = rep_pad(qp1, k1_pad, v1_pad)
            pout1_np = pout1.float32().numpy()
            pout2_np = rep_pad(qp2, k2_pad, v2_pad).float32().numpy()
        self.assertIsNone(rep_pad.refused)
        self.assertGreaterEqual(rep_pad.stats["replayed"], 1)
        self.assertTrue(any(tr and val for tr, val in pseen), f"expected padded rewrite during trace, got {pseen}")
        np.testing.assert_allclose(pout1_np, pref1, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(pout2_np, pref2, rtol=2e-2, atol=2e-2)

        # (c) Pure-const non-causal sliding-window mask stays False and replays accurately
        m_sw = _StaticSlidingWindow()
        with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
            sw_ref1 = m_sw(q1, k1, v1).numpy()
            sw_ref2 = m_sw(q2, k2, v2).numpy()
        rep_sw = graph_replay(m_sw)
        with jt.no_grad():
            for _ in range(3):
                sw_out1 = rep_sw(q1, k1, v1)
            sw_out1_np = sw_out1.numpy()
            sw_out2_np = rep_sw(q2, k2, v2).numpy()
        self.assertIsNone(rep_sw.refused)
        self.assertGreaterEqual(rep_sw.stats["replayed"], 1)
        np.testing.assert_allclose(sw_out1_np, sw_ref1, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(sw_out2_np, sw_ref2, rtol=1e-4, atol=1e-4)

        # (d) Dynamic padded mask argument MUST NOT rewrite during graph_replay
        dyn_pseen = []

        class _DynamicPadded(nn.Module):
            def execute(self, q, k_pad, v_pad, mask):
                v = attn_mod.padded_causal_mask_rewrite(q, k_pad, mask, False, value=v_pad)
                dyn_pseen.append((bool(_gr._TRACING[0]), v))
                return nn.functional.scaled_dot_product_attention(
                    q, k_pad, v_pad, attn_mask=mask, is_causal=False
                )

        padded_m1 = jt.zeros((1, 1, 32, 48), dtype="bool").cuda()
        padded_m1[:, :, :, :32] = jt.tril(jt.ones((1, 1, 32, 32), dtype="bool")).cuda()
        padded_m2 = padded_m1.clone()
        padded_m2[:, :, 16:, :16] = False
        jt.sync([padded_m1, padded_m2])
        m_dp = _DynamicPadded()
        with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
            dp_ref2 = m_dp(qp1, k1_pad, v1_pad, padded_m2).float32().numpy()
        dyn_pseen.clear()
        rep_dp = graph_replay(m_dp)
        with jt.no_grad():
            for _ in range(3):
                rep_dp(qp1, k1_pad, v1_pad, padded_m1)
            dp_out2 = rep_dp(qp1, k1_pad, v1_pad, padded_m2).float32().numpy()
        self.assertIsNone(rep_dp.refused)
        self.assertFalse(any(tr and val for tr, val in dyn_pseen), f"dynamic padded mask must not rewrite: {dyn_pseen}")
        np.testing.assert_allclose(dp_out2, dp_ref2, rtol=2e-2, atol=2e-2)

        # (e) Same-ID storage-preserving mutation invalidates per-trace mask cache,
        # advanced-index setitem is rejected, and nested trace + exception cleanup restores stack.
        dyn_tail = jt.array(np.zeros((1, 1, 16, 8), dtype=np.bool_))
        jt.sync([dyn_tail])
        self.assertTrue(dyn_tail.is_finished)
        with jt.flag_scope(keep_graph=2), jt.no_grad():
            _gr._push_trace_mask_terms()
            _gr._TRACING[0] += 1
            try:
                m_mut = jt.tril(jt.ones((1, 1, 16, 16), dtype="bool"))
                self.assertTrue(causal_mask_rewrite(q1, k1, m_mut, False))
                jt.sync([m_mut])
                m_mut._write_inplace(np.zeros((1, 1, 16, 16), dtype=np.bool_))
                self.assertFalse(causal_mask_rewrite(q1, k1, m_mut, False))

                # Construct an exact lower-triangular causal mask via advanced
                # Var indexing; both rewrite and pure-const predicate must reject it.
                r_idx, c_idx = np.tril_indices(16)
                m_adv = jt.zeros((1, 1, 16, 16), dtype="bool")
                m_adv[:, :, jt.array(r_idx), jt.array(c_idx)] = True
                self.assertFalse(causal_mask_rewrite(q1, k1, m_adv, False))
                self.assertIsNone(
                    (m_adv.reshape((16, 16))
                     == jt.tril(jt.ones((16, 16), dtype="bool")))
                    .all()
                    ._step_guarded_predicate(-1)
                )

                # Full-coverage jt.concat (empty + contiguous setitems) is accepted,
                # whereas a partial write into jt.empty or concat with external data is rejected.
                k_pad_t = jt.randn((1, 2, 24, 16), dtype="float32")
                m_cat = jt.concat([
                    jt.tril(jt.ones((1, 1, 16, 16), dtype="bool")),
                    jt.zeros((1, 1, 16, 8), dtype="bool"),
                ], dim=-1)
                self.assertTrue(attn_mod.padded_causal_mask_rewrite(q1, k_pad_t, m_cat, False))

                m_empty_partial = jt.empty((1, 1, 16, 16), dtype="bool")
                m_empty_partial[:, :, :, :8] = True
                self.assertIsNone(m_empty_partial.any()._step_guarded_predicate(-1))

                m_cat_dyn = jt.concat([
                    jt.tril(jt.ones((1, 1, 16, 16), dtype="bool")),
                    dyn_tail,
                ], dim=-1)
                self.assertFalse(attn_mod.padded_causal_mask_rewrite(q1, k_pad_t, m_cat_dyn, False))

                _gr._push_trace_mask_terms()
                try:
                    self.assertIsNotNone(_gr._current_trace_mask_terms())
                    raise RuntimeError("boom")
                except RuntimeError:
                    pass
                finally:
                    _gr._pop_trace_mask_terms()
                self.assertIsNotNone(_gr._current_trace_mask_terms())
            finally:
                _gr._TRACING[0] -= 1
                _gr._pop_trace_mask_terms()
        self.assertIsNone(_gr._current_trace_mask_terms())


if __name__ == "__main__":
    unittest.main()
