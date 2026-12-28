# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Attention over a paged KV cache, against a written-out reference.

The interesting property is that one function serves three shapes -- prefill,
decode and chunked prefill -- and takes a different route for each: a fused CUDA
decode kernel, a batched path when every request has the same lengths, and a
per-request loop when they differ. All three have to agree with the same
reference, so each case here is written to land on a specific one.
"""
import unittest

import numpy as np

import jittor as jt


def _reference(query, keys, values, scale):
    """Bottom-right causal attention for one request, in float64."""
    span_q, span_k = query.shape[0], keys.shape[0]
    repeats = query.shape[1] // keys.shape[1]
    keys = np.repeat(keys, repeats, axis=1).astype("float64")
    values = np.repeat(values, repeats, axis=1).astype("float64")
    scores = np.einsum("qhd,khd->hqk", query.astype("float64"), keys) * scale
    offset = span_k - span_q
    rows = np.arange(span_q)[:, None]
    cols = np.arange(span_k)[None, :]
    scores = np.where((cols > rows + offset)[None], -np.inf, scores)
    scores = scores - scores.max(-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", weights, values)


def _build(request_lengths, num_heads=28, num_kv_heads=4, head_dim=128,
           block_size=16, seed=3):
    """Pack one request per entry of ``request_lengths`` into a paged cache."""
    rng = np.random.RandomState(seed)
    blocks_per = [-(-n // block_size) for n in request_lengths]
    cache = np.zeros(
        (sum(blocks_per) + 1, 2, block_size, num_kv_heads, head_dim), "float32")
    table = np.zeros((len(request_lengths), max(blocks_per)), "int32")
    queries, expected, next_block = [], [], 0
    for i, length in enumerate(request_lengths):
        for j in range(blocks_per[i]):
            table[i, j] = next_block
            next_block += 1
        query = rng.randn(length, num_heads, head_dim).astype("float32") * 0.1
        keys = rng.randn(length, num_kv_heads, head_dim).astype("float32") * 0.1
        values = rng.randn(length, num_kv_heads, head_dim).astype("float32") * 0.1
        padded = blocks_per[i] * block_size
        flat_k = np.zeros((padded, num_kv_heads, head_dim), "float32")
        flat_v = np.zeros((padded, num_kv_heads, head_dim), "float32")
        flat_k[:length], flat_v[:length] = keys, values
        for j in range(blocks_per[i]):
            cache[table[i, j], 0] = flat_k[j * block_size:(j + 1) * block_size]
            cache[table[i, j], 1] = flat_v[j * block_size:(j + 1) * block_size]
        queries.append(query)
        expected.append(_reference(query, keys, values, head_dim ** -0.5))
    starts = np.cumsum([0] + list(request_lengths)).astype("int32")
    return (np.concatenate(queries, 0), cache, starts,
            np.asarray(request_lengths, "int32"), table,
            np.concatenate(expected, 0), head_dim ** -0.5)


class TestPagedAttention(unittest.TestCase):
    def _check(self, request_lengths, tolerance=1e-4):
        query, cache, starts, lengths, table, expected, scale = _build(
            request_lengths)
        with jt.no_grad():
            got = jt.nn.paged_attention(
                jt.array(query), jt.array(cache), jt.array(starts),
                jt.array(lengths), jt.array(table), scale=scale, causal=True)
        got = np.asarray(got.float32().numpy())
        self.assertFalse(np.isnan(got).any(), "paged attention produced NaN")
        np.testing.assert_allclose(got, expected, atol=tolerance, rtol=0)

    def test_single_request_prefill(self):
        self._check([5])

    def test_uniform_batch_takes_the_batched_path(self):
        # Same lengths throughout: one gather and two batched matmuls.
        self._check([7, 7, 7, 7])

    def test_ragged_batch_falls_back_to_the_loop(self):
        # Differing lengths cannot share a mask, so this must take the loop and
        # still agree with the reference.
        self._check([3, 11, 1, 20])

    def test_spans_several_blocks(self):
        self._check([40, 40])

    def test_reshape_and_cache_round_trips(self):
        block_size, heads, dim = 16, 4, 8
        cache = jt.zeros((4, 2, block_size, heads, dim), "float32")
        rng = np.random.RandomState(11)
        key = rng.randn(3, heads, dim).astype("float32")
        value = rng.randn(3, heads, dim).astype("float32")
        # slots 0, 1 and 17 -- the last one lands in the second block.
        slots = np.asarray([0, 1, 17], "int32")
        with jt.no_grad():
            jt.nn.reshape_and_cache(
                jt.array(key), jt.array(value), cache, jt.array(slots))
        stored = np.asarray(cache.numpy())
        np.testing.assert_allclose(stored[0, 0, 0], key[0], atol=0, rtol=0)
        np.testing.assert_allclose(stored[0, 1, 1], value[1], atol=0, rtol=0)
        np.testing.assert_allclose(stored[1, 0, 1], key[2], atol=0, rtol=0)

    def test_reshape_and_cache_skips_negative_slots(self):
        cache = jt.zeros((2, 2, 4, 1, 2), "float32")
        key = jt.array([[[1.0, 2.0]], [[9.0, 9.0]], [[3.0, 4.0]]])
        value = key + 10.0
        slots = jt.array([0, -1, 5]).int32()
        with jt.no_grad():
            jt.nn.reshape_and_cache(key, value, cache, slots, slots=[0, -1, 5])
        stored = np.asarray(cache.numpy())
        np.testing.assert_array_equal(stored[0, 0, 0], key.numpy()[0])
        np.testing.assert_array_equal(stored[1, 1, 1], value.numpy()[2])
        self.assertEqual(np.count_nonzero(stored), 8)


def _merge_attn_states_reference(
    p_out, p_lse, s_out, s_lse, prefill_tokens_with_context=None
):
    """NumPy float64 reference matching FlashAttention / split-KV merge semantics."""
    tokens, heads, head_size = p_out.shape
    cutoff = tokens if prefill_tokens_with_context is None else max(
        0, min(tokens, int(prefill_tokens_with_context))
    )
    out = np.empty((tokens, heads, head_size), dtype=np.float64)
    out_lse = np.empty((heads, tokens), dtype=np.float64)
    for t in range(tokens):
        for h in range(heads):
            if t >= cutoff:
                out[t, h] = s_out[t, h]
                out_lse[h, t] = s_lse[h, t]
                continue
            pl = float(p_lse[h, t])
            sl = float(s_lse[h, t])
            if pl == float("inf"):
                pl = float("-inf")
            if sl == float("inf"):
                sl = float("-inf")
            if np.isnan(pl) or np.isnan(sl):
                out[t, h] = np.nan
                out_lse[h, t] = np.nan
                continue
            max_lse = max(pl, sl)
            if max_lse == float("-inf"):
                out[t, h] = p_out[t, h]
                out_lse[h, t] = float("-inf")
                continue
            if pl == float("-inf"):
                out[t, h] = s_out[t, h]
                out_lse[h, t] = sl
                continue
            if sl == float("-inf"):
                out[t, h] = p_out[t, h]
                out_lse[h, t] = pl
                continue
            p_se = np.exp(pl - max_lse)
            s_se = np.exp(sl - max_lse)
            out_se = p_se + s_se
            out[t, h] = p_out[t, h] * (p_se / out_se) + s_out[t, h] * (s_se / out_se)
            out_lse[h, t] = np.log(out_se) + max_lse
    return out, out_lse


class TestMergeAttnStates(unittest.TestCase):
    def _run_case(self, dtype, use_cuda, tokens=9, heads=6, head_size=72,
                  cutoff=None, pad_head=0, transpose_lse=False, seed=17):
        rng = np.random.RandomState(seed)
        p_out_np = rng.randn(tokens, heads, head_size).astype(np.float32)
        s_out_np = rng.randn(tokens, heads, head_size).astype(np.float32)
        p_lse_np = rng.randn(heads, tokens).astype(np.float32) * 2.0
        s_lse_np = rng.randn(heads, tokens).astype(np.float32) * 2.0
        if tokens >= 5 and heads >= 3:
            p_lse_np[0, 0] = np.inf
            s_lse_np[0, 0] = -np.inf
            p_lse_np[1, 1] = -np.inf
            s_lse_np[1, 1] = np.inf
            p_lse_np[2, 2] = -np.inf
            s_lse_np[2, 2] = 1.5
            p_lse_np[0, 3] = 2.0
            s_lse_np[0, 3] = np.inf
            p_lse_np[1, 4] = np.nan
            s_lse_np[1, 4] = 0.5
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            if pad_head > 0:
                p_pad = np.zeros((tokens, heads, head_size + pad_head), dtype=np.float32)
                s_pad = np.zeros((tokens, heads, head_size + pad_head), dtype=np.float32)
                p_pad[:, :, :head_size] = p_out_np
                s_pad[:, :, :head_size] = s_out_np
                p_out = jt.array(p_pad).cast(dtype)[:, :, :head_size]
                s_out = jt.array(s_pad).cast(dtype)[:, :, :head_size]
            else:
                p_out = jt.array(p_out_np).cast(dtype)
                s_out = jt.array(s_out_np).cast(dtype)
            if transpose_lse:
                p_lse = jt.array(p_lse_np.T.copy()).float32().transpose(0, 1)
                s_lse = jt.array(s_lse_np.T.copy()).float32().transpose(0, 1)
            else:
                p_lse = jt.array(p_lse_np).float32()
                s_lse = jt.array(s_lse_np).float32()

            p_ref = p_out.float32().numpy().astype(np.float64)
            s_ref = s_out.float32().numpy().astype(np.float64)
            exp_out, exp_lse = _merge_attn_states_reference(
                p_ref, p_lse_np, s_ref, s_lse_np, cutoff
            )
            with jt.no_grad():
                out, out_lse = jt.nn.merge_attn_states(
                    p_out, p_lse, s_out, s_lse,
                    return_lse=True,
                    prefill_tokens_with_context=cutoff,
                )
                out_only = jt.nn.merge_attn_states(
                    p_out, p_lse, s_out, s_lse,
                    return_lse=False,
                    prefill_tokens_with_context=cutoff,
                )
            got_out = out.float32().numpy()
            got_only = out_only.float32().numpy()
            got_lse = out_lse.float32().numpy()

        atol = 1e-5 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 5e-3)
        np.testing.assert_allclose(got_out, exp_out, atol=atol, rtol=atol, equal_nan=True)
        np.testing.assert_allclose(got_only, got_out, atol=0.0, rtol=0.0, equal_nan=True)
        np.testing.assert_allclose(got_lse, exp_lse, atol=1e-5, rtol=1e-5, equal_nan=True)

    def test_cpu_dtypes_cutoffs_and_strided_views(self):
        for dtype in ("float32", "float16", "bfloat16"):
            self._run_case(dtype, use_cuda=False, cutoff=None)
            self._run_case(dtype, use_cuda=False, cutoff=4, pad_head=16, transpose_lse=True)
        for cutoff in (-3, 0, 1, 9, 20):
            self._run_case("float32", use_cuda=False, cutoff=cutoff)

    def test_cuda_fused_kernel_and_strided_views(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        from jittor._runtime.dispatch import override_kernel
        from jittor.backends.cuda.kernels.nn import merge_attn_states_cuda as _mc

        for dtype in ("float32", "float16", "bfloat16"):
            for head_size in (16, 72, 128, 300):
                self._run_case(
                    dtype, use_cuda=True, head_size=head_size, cutoff=5,
                    pad_head=8, transpose_lse=True,
                )
        for cutoff in (-2, 0, 9, 15):
            self._run_case("float16", use_cuda=True, cutoff=cutoff)

        # Verify CUDA dispatch actually hits nn.merge_attn_states.inference,
        # including non-zero storage_offset and non-unit last-dim strides.
        hits = []
        raw_impl = getattr(_mc._merge_attn_states_cuda, "__wrapped__", _mc._merge_attn_states_cuda)

        def spy(*args, **kwargs):
            res = raw_impl(*args, **kwargs)
            self.assertIsNotNone(res, "nn.merge_attn_states.inference CUDA kernel returned None")
            hits.append(1)
            return res

        rng = np.random.RandomState(31)
        p_big = rng.randn(10, 4, 24).astype(np.float32)
        s_big = rng.randn(10, 4, 24).astype(np.float32)
        pl_big = rng.randn(6, 10).astype(np.float32)
        sl_big = rng.randn(6, 10).astype(np.float32)
        with jt.flag_scope(use_cuda=1), override_kernel("nn.merge_attn_states.inference", "cuda", spy):
            p_view = jt.array(p_big)[2:8, :, 2::2]
            s_view = jt.array(s_big)[3:9, :, 1::2][:, :, :11]
            pl_view = jt.array(pl_big)[1:5, 2:8]
            sl_view = jt.array(sl_big)[2:6, 3:9]
            self.assertGreater(int(p_view._storage_offset()), 0)
            self.assertGreater(int(s_view._storage_offset()), 0)
            self.assertEqual(int(p_view._storage_strides()[-1]), 2)
            self.assertEqual(int(s_view._storage_strides()[-1]), 2)
            with jt.no_grad():
                out, out_lse = jt.nn.merge_attn_states(
                    p_view, pl_view, s_view, sl_view,
                    return_lse=True, prefill_tokens_with_context=4,
                )
            exp_out, exp_lse = _merge_attn_states_reference(
                p_big[2:8, :, 2::2].astype(np.float64),
                pl_big[1:5, 2:8],
                s_big[3:9, :, 1::2][:, :, :11].astype(np.float64),
                sl_big[2:6, 3:9],
                4,
            )
            np.testing.assert_allclose(out.float32().numpy(), exp_out, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(out_lse.float32().numpy(), exp_lse, atol=1e-5, rtol=1e-5)
        self.assertEqual(len(hits), 1)

        # Cross-backend refusal (CPU + CUDA mixed)
        with jt.flag_scope(use_cuda=0):
            p_cpu = jt.zeros((2, 3, 4), "float32")
            p_cpu.sync()
        with jt.flag_scope(use_cuda=1):
            s_gpu = jt.zeros((2, 3, 4), "float32")
            pl_gpu = jt.zeros((3, 2), "float32")
            sl_gpu = jt.zeros((3, 2), "float32")
            s_gpu.sync()
            pl_gpu.sync()
            sl_gpu.sync()
            if int(p_cpu.placement_backend) >= 0 and int(s_gpu.placement_backend) >= 0:
                with self.assertRaises(ValueError):
                    jt.nn.merge_attn_states(p_cpu, pl_gpu, s_gpu, sl_gpu)

    def test_zero_sized_inputs(self):
        for shape in ((0, 4, 16), (3, 0, 16), (3, 4, 0)):
            t, h, d = shape
            p_out = jt.zeros((t, h, d), "float32")
            s_out = jt.zeros((t, h, d), "float32")
            p_lse = jt.full((h, t), 1.0, "float32")
            s_lse = jt.full((h, t), 2.0, "float32")
            out, lse = jt.nn.merge_attn_states(p_out, p_lse, s_out, s_lse, return_lse=True)
            self.assertEqual(tuple(out.shape), shape)
            self.assertEqual(tuple(lse.shape), (h, t))
            if t > 0 and h > 0:
                np.testing.assert_allclose(
                    lse.numpy(), np.full((h, t), np.log(np.exp(1.0) + np.exp(2.0))), atol=1e-5
                )

    def test_autograd_finite_and_both_empty_no_nan(self):
        rng = np.random.RandomState(23)
        p_out = jt.array(rng.randn(4, 3, 8).astype(np.float32))
        s_out = jt.array(rng.randn(4, 3, 8).astype(np.float32))
        p_lse_np = np.array(
            [[-np.inf, 0.5, -np.inf, 1.0],
             [np.inf, 1.2, 0.3, -0.4],
             [-0.2, 0.7, np.inf, 0.0]],
            dtype=np.float32,
        )
        s_lse_np = np.array(
            [[-np.inf, 1.0, 0.2, 0.4],
             [-np.inf, -0.5, np.inf, 0.8],
             [0.1, -0.3, -np.inf, 0.2]],
            dtype=np.float32,
        )
        p_lse = jt.array(p_lse_np)
        s_lse = jt.array(s_lse_np)
        for v in (p_out, s_out, p_lse, s_lse):
            v.start_grad()
        out, out_lse = jt.nn.merge_attn_states(
            p_out, p_lse, s_out, s_lse,
            return_lse=True,
            prefill_tokens_with_context=3,
        )
        finite_lse = jt.ternary(out_lse == float("-inf"), jt.zeros_like(out_lse), out_lse)
        loss = (out * out).sum() + finite_lse.sum()
        gp, gs, gpl, gsl = jt.grad(loss, [p_out, s_out, p_lse, s_lse])
        for name, grad in (("gp", gp), ("gs", gs), ("gpl", gpl), ("gsl", gsl)):
            arr = grad.numpy()
            self.assertTrue(np.isfinite(arr).all(), "%s contained non-finite values: %r" % (name, arr))
        np.testing.assert_allclose(gp.numpy()[0, 0], 2.0 * p_out.numpy()[0, 0], atol=1e-5)
        np.testing.assert_allclose(gs.numpy()[0, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(gp.numpy()[3], 0.0, atol=1e-6)
        np.testing.assert_allclose(gs.numpy()[3], 2.0 * s_out.numpy()[3], atol=1e-5)

        # NaN in prefix beyond cutoff must NOT leak into backward gradients.
        p0 = jt.array(np.array([[[0.0]]], dtype=np.float32))
        pl0 = jt.array(np.array([[np.nan]], dtype=np.float32))
        s0 = jt.array(np.array([[[3.0]]], dtype=np.float32))
        sl0 = jt.array(np.array([[1.0]], dtype=np.float32))
        for v in (p0, pl0, s0, sl0):
            v.start_grad()
        o0, l0 = jt.nn.merge_attn_states(
            p0, pl0, s0, sl0, return_lse=True, prefill_tokens_with_context=0
        )
        np.testing.assert_allclose(o0.numpy(), [[[3.0]]], atol=0.0)
        np.testing.assert_allclose(l0.numpy(), [[1.0]], atol=0.0)
        g_p0, g_pl0, g_s0, g_sl0 = jt.grad(o0.sum() + l0.sum(), [p0, pl0, s0, sl0])
        np.testing.assert_allclose(g_p0.numpy(), [[[0.0]]], atol=0.0)
        np.testing.assert_allclose(g_pl0.numpy(), [[0.0]], atol=0.0)
        np.testing.assert_allclose(g_s0.numpy(), [[[1.0]]], atol=0.0)
        np.testing.assert_allclose(g_sl0.numpy(), [[1.0]], atol=0.0)

    def test_single_empty_branch_ignores_nan_inf_payloads_and_grad(self):
        # P1-4: Empty branch (-inf or +inf sentinel LSE) with NaN/±Inf output payloads
        # must not contaminate the valid state in either forward or backward.
        devices = [False, True] if jt.has_cuda else [False]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=1 if use_cuda else 0):
                for bad_val in (np.nan, np.inf, -np.inf):
                    for empty_lse in (-np.inf, np.inf):
                        # Prefix empty, suffix valid
                        p_out = jt.array(np.array([[[bad_val, bad_val]]], dtype=np.float32))
                        s_out = jt.array(np.array([[[3.0, -5.0]]], dtype=np.float32))
                        p_lse = jt.array(np.array([[empty_lse]], dtype=np.float32))
                        s_lse = jt.array(np.array([[0.25]], dtype=np.float32))
                        with jt.no_grad():
                            o, l = jt.nn.merge_attn_states(p_out, p_lse, s_out, s_lse, return_lse=True)
                        np.testing.assert_allclose(o.numpy(), [[[3.0, -5.0]]], atol=0.0)
                        np.testing.assert_allclose(l.numpy(), [[0.25]], atol=0.0)

                        # Suffix empty, prefix valid
                        with jt.no_grad():
                            o2, l2 = jt.nn.merge_attn_states(s_out, s_lse, p_out, p_lse, return_lse=True)
                        np.testing.assert_allclose(o2.numpy(), [[[3.0, -5.0]]], atol=0.0)
                        np.testing.assert_allclose(l2.numpy(), [[0.25]], atol=0.0)

                        # Differentiable backward must also remain NaN-free in both orders
                        for swap in (False, True):
                            a_o = jt.array(np.array([[[bad_val, bad_val]]], dtype=np.float32))
                            b_o = jt.array(np.array([[[3.0, -5.0]]], dtype=np.float32))
                            a_l = jt.array(np.array([[empty_lse]], dtype=np.float32))
                            b_l = jt.array(np.array([[0.25]], dtype=np.float32))
                            for v in (a_o, b_o, a_l, b_l):
                                v.start_grad()
                            if not swap:
                                og, lg = jt.nn.merge_attn_states(a_o, a_l, b_o, b_l, return_lse=True)
                            else:
                                og, lg = jt.nn.merge_attn_states(b_o, b_l, a_o, a_l, return_lse=True)
                            np.testing.assert_allclose(og.numpy(), [[[3.0, -5.0]]], atol=0.0)
                            np.testing.assert_allclose(lg.numpy(), [[0.25]], atol=0.0)
                            ga_o, gb_o, ga_l, gb_l = jt.grad(og.sum() + lg.sum(), [a_o, b_o, a_l, b_l])
                            np.testing.assert_allclose(ga_o.numpy(), [[[0.0, 0.0]]], atol=0.0)
                            np.testing.assert_allclose(gb_o.numpy(), [[[1.0, 1.0]]], atol=0.0)
                            np.testing.assert_allclose(ga_l.numpy(), [[0.0]], atol=0.0)
                            np.testing.assert_allclose(gb_l.numpy(), [[1.0]], atol=0.0)

    def test_portable_amp_disabled_fp32_parity(self):
        # P1-5: Portable merge_attn_states must keep FP32 math even when AMP is active.
        rng = np.random.RandomState(41)
        p_np = rng.randn(4, 3, 16).astype(np.float32)
        s_np = rng.randn(4, 3, 16).astype(np.float32)
        pl_np = np.full((3, 4), 70000.0, dtype=np.float32)
        sl_np = np.full((3, 4), 70000.5, dtype=np.float32)
        amp_flags = getattr(jt, "amp_flags", None)
        if amp_flags is None:
            return
        for dtype in ("float16", "bfloat16"):
            for amp_mode in (amp_flags.prefer16, amp_flags.prefer_bfloat16):
                with jt.flag_scope(use_cuda=0, amp_reg=amp_flags.disabled), jt.no_grad():
                    ref_o, ref_l = jt.nn.merge_attn_states(
                        jt.array(p_np).cast(dtype),
                        jt.array(pl_np),
                        jt.array(s_np).cast(dtype),
                        jt.array(sl_np),
                        return_lse=True,
                    )
                with jt.flag_scope(use_cuda=0, amp_reg=amp_mode), jt.no_grad():
                    got_o, got_l = jt.nn.merge_attn_states(
                        jt.array(p_np).cast(dtype),
                        jt.array(pl_np),
                        jt.array(s_np).cast(dtype),
                        jt.array(sl_np),
                        return_lse=True,
                    )
                np.testing.assert_allclose(got_o.float32().numpy(), ref_o.float32().numpy(), atol=0.0, rtol=0.0)
                np.testing.assert_allclose(got_l.float32().numpy(), ref_l.float32().numpy(), atol=0.0, rtol=0.0)

    def test_validation_errors(self):
        p = jt.zeros((2, 3, 4), "float32")
        s = jt.zeros((2, 3, 4), "float32")
        pl = jt.zeros((3, 2), "float32")
        sl = jt.zeros((3, 2), "float32")
        with self.assertRaises(TypeError):
            jt.nn.merge_attn_states(p, pl, s, sl, prefill_tokens_with_context=True)
        with self.assertRaises(TypeError):
            jt.nn.merge_attn_states("bad", pl, s, sl)
        with self.assertRaises(ValueError):
            jt.nn.merge_attn_states(jt.zeros((2, 3), "float32"), pl, s, sl)
        with self.assertRaises(ValueError):
            jt.nn.merge_attn_states(p, jt.zeros((2, 3), "float32"), s, sl)
        with self.assertRaises(ValueError):
            jt.nn.merge_attn_states(p, pl, s.float16(), sl)
        with self.assertRaises(ValueError):
            jt.nn.merge_attn_states(p, pl.float16(), s, sl)
        with self.assertRaises(ValueError):
            jt.nn.merge_attn_states(p.int32(), pl, s.int32(), sl)


if __name__ == "__main__":
    unittest.main()
