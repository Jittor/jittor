# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Attention over a paged KV cache (5D, 4D BHSD, 4D BSHD) against a written-out reference."""
import unittest

import numpy as np

import jittor as jt


def _reference(query, keys, values, scale, causal=True):
    """Bottom-right causal (or non-causal) attention for one request, in float64."""
    span_q, span_k = query.shape[0], keys.shape[0]
    if span_q == 0:
        return np.zeros((0, query.shape[1], query.shape[2]), dtype=np.float64)
    if span_k <= 0:
        return np.zeros_like(query, dtype=np.float64)
    repeats = query.shape[1] // keys.shape[1]
    keys = np.repeat(keys, repeats, axis=1).astype("float64")
    values = np.repeat(values, repeats, axis=1).astype("float64")
    scores = np.einsum("qhd,khd->hqk", query.astype("float64"), keys) * scale
    if causal:
        offset = span_k - span_q
        rows = np.arange(span_q)[:, None]
        cols = np.arange(span_k)[None, :]
        allow = (cols <= rows + offset)[None]
    else:
        allow = np.ones_like(scores, dtype=bool)
    has_any = allow.any(axis=-1, keepdims=True)
    masked = np.where(allow, scores, -np.inf)
    safe_max = np.where(has_any, masked.max(axis=-1, keepdims=True), 0.0)
    weights = np.where(allow, np.exp(np.where(allow, masked - safe_max, 0.0)), 0.0)
    denom = weights.sum(axis=-1, keepdims=True)
    weights = np.where(has_any & (denom > 0.0), weights / np.where(denom > 0.0, denom, 1.0), 0.0)
    return np.einsum("hqk,khd->qhd", weights, values)


def _convert_5d_cache(cache_5d, layout):
    """Convert a 5D ``[B, 2, S, KH, D]`` numpy cache to ``5d``, ``bhsd``, or ``bshd``."""
    if layout == "5d":
        return cache_5d
    k, v = cache_5d[:, 0], cache_5d[:, 1]  # [B, S, KH, D]
    interleaved_bshd = np.concatenate([k, v], axis=-1)  # [B, S, KH, 2*D]
    if layout == "bshd":
        return np.ascontiguousarray(interleaved_bshd)
    if layout == "bhsd":
        return np.ascontiguousarray(np.transpose(interleaved_bshd, (0, 2, 1, 3)))
    raise ValueError(layout)


def _build(request_lengths, num_heads=28, num_kv_heads=4, head_dim=128,
           block_size=16, seed=3, layout="5d", query_lengths=None, causal=True):
    """Pack one request per entry of ``request_lengths`` into a paged cache."""
    rng = np.random.RandomState(seed)
    q_lens = list(request_lengths) if query_lengths is None else list(query_lengths)
    blocks_per = [max(1, -(-max(n, 0) // block_size)) for n in request_lengths]
    cache = np.zeros(
        (sum(blocks_per) + 1, 2, block_size, num_kv_heads, head_dim), "float32")
    table = np.full((len(request_lengths), max(blocks_per)), -1, "int32")
    queries, expected, next_block = [], [], 0
    for i, (length, qlen) in enumerate(zip(request_lengths, q_lens)):
        nblk = -(-max(length, 0) // block_size)
        for j in range(nblk):
            table[i, j] = next_block
            next_block += 1
        query = rng.randn(qlen, num_heads, head_dim).astype("float32") * 0.1
        keys = rng.randn(max(length, 0), num_kv_heads, head_dim).astype("float32") * 0.1
        values = rng.randn(max(length, 0), num_kv_heads, head_dim).astype("float32") * 0.1
        if length > 0:
            padded = nblk * block_size
            flat_k = np.zeros((padded, num_kv_heads, head_dim), "float32")
            flat_v = np.zeros((padded, num_kv_heads, head_dim), "float32")
            flat_k[:length], flat_v[:length] = keys, values
            for j in range(nblk):
                cache[table[i, j], 0] = flat_k[j * block_size:(j + 1) * block_size]
                cache[table[i, j], 1] = flat_v[j * block_size:(j + 1) * block_size]
        queries.append(query)
        expected.append(_reference(query, keys, values, head_dim ** -0.5, causal=causal))
    starts = np.cumsum([0] + q_lens).astype("int32")
    return (np.concatenate(queries, 0) if queries else np.zeros((0, num_heads, head_dim), "float32"),
            _convert_5d_cache(cache, layout),
            starts,
            np.asarray(request_lengths, "int32"),
            table,
            np.concatenate(expected, 0) if expected else np.zeros((0, num_heads, head_dim), "float32"),
            head_dim ** -0.5)


class TestPagedAttention(unittest.TestCase):
    def _check(self, request_lengths, tolerance=1e-4, layout="5d",
               query_lengths=None, causal=True, use_cuda=False,
               dtype="float32", head_dim=128, num_heads=28, num_kv_heads=4,
               block_size=16, index_dtype="int32"):
        query, cache, starts, lengths, table, expected, scale = _build(
            request_lengths, num_heads=num_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, block_size=block_size, layout=layout,
            query_lengths=query_lengths, causal=causal,
        )
        with jt.flag_scope(use_cuda=1 if use_cuda else 0), jt.no_grad():
            q_jt = jt.array(query).cast(dtype)
            c_jt = jt.array(cache).cast(dtype)
            starts_jt = jt.array(starts.astype(index_dtype), dtype=index_dtype)
            lengths_jt = jt.array(lengths.astype(index_dtype), dtype=index_dtype)
            table_jt = jt.array(table.astype(index_dtype), dtype=index_dtype)
            self.assertEqual(str(starts_jt.dtype), index_dtype)
            got = jt.nn.paged_attention(
                q_jt, c_jt, starts_jt, lengths_jt, table_jt,
                scale=scale, causal=causal, layout=layout,
            )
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

    def test_4d_interleaved_layouts_cpu(self):
        rng = np.random.RandomState(41)
        block_size, kv_heads, head_dim = 4, 2, 16
        key = rng.randn(4, kv_heads, head_dim).astype("float32")
        val = rng.randn(4, kv_heads, head_dim).astype("float32")
        # Include negative, in-range, out-of-range, and > 2^32 int64 slots (explicit dtype="int64")
        slots_np = np.array([0, -1, 5, (1 << 32)], dtype="int64")
        for layout in ("bhsd", "bshd"):
            cshape = (3, kv_heads, block_size, 2 * head_dim) if layout == "bhsd" else (3, block_size, kv_heads, 2 * head_dim)
            with jt.flag_scope(use_cuda=0), jt.no_grad():
                cache = jt.zeros(cshape, "float32")
                slots_jt = jt.array(slots_np, dtype="int64")
                self.assertEqual(str(slots_jt.dtype), "int64")
                jt.nn.reshape_and_cache(
                    jt.array(key), jt.array(val), cache, slots_jt, layout=layout
                )
                stored = cache.numpy()
            expected = np.zeros(cshape, dtype="float32")
            for tok, slot in ((0, 0), (2, 5)):
                blk, off = slot // block_size, slot % block_size
                if layout == "bhsd":
                    expected[blk, :, off, :head_dim] = key[tok]
                    expected[blk, :, off, head_dim:] = val[tok]
                else:
                    expected[blk, off, :, :head_dim] = key[tok]
                    expected[blk, off, :, head_dim:] = val[tok]
            np.testing.assert_allclose(stored, expected, atol=0, rtol=0)

            # Prefill, chunked prefill, ragged + empty request, non-causal, Q > K
            self._check([5, 5], layout=layout, head_dim=16, num_heads=8, num_kv_heads=2, block_size=4)
            self._check([7, 13, 0, 5], query_lengths=[2, 4, 0, 1], layout=layout,
                        head_dim=16, num_heads=8, num_kv_heads=2, block_size=4)
            self._check([4, 6], query_lengths=[4, 6], layout=layout, causal=False,
                        head_dim=16, num_heads=8, num_kv_heads=2, block_size=4)
            self._check([2], query_lengths=[4], layout=layout,
                        head_dim=16, num_heads=8, num_kv_heads=2, block_size=4)

        # Invalid block with NaN in block 0 must not contaminate valid block 1
        # across BOTH portable branches (uniform multi-request AND ragged multi-request)
        # and all three KV cache layouts.
        for layout in ("5d", "bhsd", "bshd"):
            cache_5d = np.zeros((2, 2, 2, 1, 2), dtype="float32")
            cache_5d[0, 1] = np.nan
            cache_5d[1, 1] = 7.0
            cache_np = _convert_5d_cache(cache_5d, layout)
            with jt.flag_scope(use_cuda=0), jt.no_grad():
                # Uniform multi-request decode (2 requests, cu_seqlens_q=None)
                out_uniform = jt.nn.paged_attention(
                    jt.zeros((2, 2, 2), "float32"),
                    jt.array(cache_np),
                    None,
                    jt.array([4, 4], dtype="int32"),
                    jt.array([[-1, 1], [1, -1]], dtype="int32"),
                    scale=1.0,
                    layout=layout,
                ).numpy()
                np.testing.assert_allclose(
                    out_uniform, np.full((2, 2, 2), 7.0, dtype="float32"), atol=1e-6
                )
                # Ragged multi-request prefill (2 requests, query lengths [1, 2])
                out_ragged = jt.nn.paged_attention(
                    jt.zeros((3, 2, 2), "float32"),
                    jt.array(cache_np),
                    jt.array([0, 1, 3], dtype="int32"),
                    jt.array([4, 4], dtype="int32"),
                    jt.array([[-1, 1], [1, -1]], dtype="int32"),
                    scale=1.0,
                    layout=layout,
                ).numpy()
                np.testing.assert_allclose(
                    out_ragged, np.full((3, 2, 2), 7.0, dtype="float32"), atol=1e-6
                )

    def test_paged_attention_with_kv_update_cpu(self):
        rng = np.random.RandomState(52)
        block_size, num_heads, kv_heads, head_dim = 4, 8, 2, 16
        seq_lens = [5, 1, 0, 7]
        for layout in ("5d", "bhsd", "bshd"):
            blocks_total = 10
            cache_5d = rng.randn(blocks_total, 2, block_size, kv_heads, head_dim).astype("float32") * 0.2
            table = np.array([[0, 1], [2, -1], [-1, -1], [3, 4]], dtype="int32")
            slots = np.array([1 * block_size + 0, 2 * block_size + 0, -1, 4 * block_size + 2], dtype="int32")
            q_np = rng.randn(4, num_heads, head_dim).astype("float32") * 0.2
            k_np = rng.randn(4, kv_heads, head_dim).astype("float32") * 0.2
            v_np = rng.randn(4, kv_heads, head_dim).astype("float32") * 0.2
            scale = head_dim ** -0.5

            with jt.flag_scope(use_cuda=0), jt.no_grad():
                c_ref = jt.array(_convert_5d_cache(cache_5d.copy(), layout))
                c_fused = jt.array(_convert_5d_cache(cache_5d.copy(), layout))
                jt.nn.reshape_and_cache(jt.array(k_np), jt.array(v_np), c_ref, jt.array(slots, dtype="int32"), layout=layout)
                ref = jt.nn.paged_attention(
                    jt.array(q_np), c_ref, None, jt.array(seq_lens, dtype="int32"),
                    jt.array(table, dtype="int32"), scale=scale, causal=True, layout=layout,
                ).numpy()
                got = jt.nn.paged_attention_with_kv_update(
                    jt.array(q_np), jt.array(k_np), jt.array(v_np), c_fused,
                    jt.array(table, dtype="int32"), jt.array(seq_lens, dtype="int32"),
                    jt.array(slots, dtype="int32"), scale=scale, layout=layout,
                ).numpy()
                np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(c_fused.numpy(), c_ref.numpy(), atol=0, rtol=0)

    def test_validation_ambiguity_and_empty_inputs(self):
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            cache_4d = jt.zeros((2, 2, 4, 16), "float32")
            # 0-token reshape_and_cache and paged_attention
            k0 = jt.zeros((0, 2, 8), "float32")
            self.assertIs(jt.nn.reshape_and_cache(k0, k0, cache_4d, jt.zeros((0,), "int32"), layout="bhsd"), cache_4d)
            out0 = jt.nn.paged_attention(
                jt.zeros((0, 4, 8), "float32"), cache_4d,
                jt.zeros((1,), "int32"), jt.zeros((0,), "int32"),
                jt.zeros((0, 1), "int32"), layout="bhsd",
            )
            self.assertEqual(tuple(out0.shape), (0, 4, 8))
            u0 = jt.nn.paged_attention_with_kv_update(
                jt.zeros((0, 4, 8), "float32"), k0, k0, cache_4d,
                jt.zeros((0, 1), "int32"), jt.zeros((0,), "int32"),
                jt.zeros((0,), "int32"), layout="bhsd",
            )
            self.assertEqual(tuple(u0.shape), (0, 4, 8))

            # Ambiguous 4D auto layout must raise ValueError instead of silently picking wrong layout
            amb_cache = jt.zeros((1, 4, 2, 2), "float32")
            with self.assertRaises(ValueError):
                jt.nn.paged_attention(
                    jt.zeros((1, 8, 1), "float32"), amb_cache, None,
                    jt.array([1], dtype="int32"), jt.array([[0]], dtype="int32"),
                    layout="auto",
                )
            sq_cache = jt.zeros((1, 4, 4, 16), "float32")
            with self.assertRaises(ValueError):
                jt.nn.reshape_and_cache(
                    jt.zeros((1, 4, 8), "float32"), jt.zeros((1, 4, 8), "float32"),
                    sq_cache, jt.array([0], dtype="int32"), layout="auto",
                )

            with self.assertRaises(ValueError):
                jt.nn.reshape_and_cache(jt.zeros((1, 2, 8)), jt.zeros((1, 2, 8)), cache_4d, jt.zeros((1,), "int32"), layout="5d")
            with self.assertRaises(ValueError):
                jt.nn.reshape_and_cache(jt.zeros((1, 2, 8)), jt.zeros((1, 2, 8)), cache_4d, jt.zeros((1,), "int32"), layout="invalid")
            with self.assertRaises(ValueError):
                jt.nn.paged_attention(
                    jt.zeros((1, 5, 8)), cache_4d, None, jt.array([1], dtype="int32"),
                    jt.zeros((1, 1), "int32"), layout="bhsd",
                )

    def test_cuda_interleaved_kv_prefill_decode_and_fused_update(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        from jittor._runtime.dispatch import override_kernel, select_kernel
        from jittor.backends.cuda.kernels.nn import kv_cache_cuda as _kc

        # 1. Verify real select_kernel dtype filtering BEFORE any override_kernel
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_rc = getattr(_kc._reshape_and_cache_cuda, "__wrapped__", _kc._reshape_and_cache_cuda)
            raw_dec = getattr(_kc._paged_attention_decode_cuda, "__wrapped__", _kc._paged_attention_decode_cuda)
            raw_pre = getattr(_kc._paged_attention_prefill_cuda, "__wrapped__", _kc._paged_attention_prefill_cuda)
            raw_upd = getattr(_kc._paged_attention_with_kv_update_cuda, "__wrapped__", _kc._paged_attention_with_kv_update_cuda)
            for fdt in ("float32", "float16", "bfloat16"):
                q_s = jt.ones((2, 8, 16), fdt)
                k_s = jt.ones((2, 2, 16), fdt)
                c_s = jt.zeros((4, 2, 8, 32), fdt)
                for idt in ("int32", "int64"):
                    sl_s = jt.array([3, 5], dtype=idt)
                    cu_s = jt.array([0, 1, 2], dtype=idt)
                    bt_s = jt.zeros((2, 2), idt)
                    sm_s = jt.array([0, 1], dtype=idt)
                    self.assertEqual(str(sl_s.dtype), idt)
                    self.assertIs(select_kernel("nn.reshape_and_cache_cuda", k_s, k_s, c_s, sm_s, "bhsd"), raw_rc)
                    self.assertIs(select_kernel("nn.paged_attention_decode_cuda", q_s, c_s, sl_s, bt_s, 0.25, "bhsd"), raw_dec)
                    self.assertIs(select_kernel("nn.paged_attention_prefill_cuda", q_s, c_s, cu_s, sl_s, bt_s, 0.25, "bhsd"), raw_pre)
                    self.assertIs(select_kernel("nn.paged_attention_with_kv_update_cuda", q_s, k_s, k_s, c_s, bt_s, sl_s, sm_s, 0.25, "bhsd", 8), raw_upd)

        # 2. 4D BHSD / BSHD scatter on CUDA: vectorized (BF16 D=128, FP16 D=128) + true scalar (FP32 D=70, BF16 D=68)
        #    with explicit int64 slots > 2^32 and full-cache comparison.
        rng = np.random.RandomState(63)
        for layout in ("bhsd", "bshd"):
            for dtype, dim in (("bfloat16", 128), ("float16", 128), ("float32", 70), ("bfloat16", 68)):
                block_size, kv_heads = 16, 4
                k_np = rng.randn(5, kv_heads, dim).astype("float32")
                v_np = rng.randn(5, kv_heads, dim).astype("float32")
                slots_np = np.array([0, -1, 17, 31, (1 << 32) + 1], dtype="int64")
                cshape = (3, kv_heads, block_size, 2 * dim) if layout == "bhsd" else (3, block_size, kv_heads, 2 * dim)
                with jt.flag_scope(use_cuda=1), jt.no_grad():
                    k_j = jt.array(k_np).cast(dtype)
                    v_j = jt.array(v_np).cast(dtype)
                    slots_j = jt.array(slots_np, dtype="int64")
                    self.assertEqual(str(slots_j.dtype), "int64")
                    cache = jt.zeros(cshape, dtype)
                    jt.nn.reshape_and_cache(k_j, v_j, cache, slots_j, layout=layout)
                    got, kf, vf = jt.fetch_sync([cache.float32(), k_j.float32(), v_j.float32()])
                expected = np.zeros(cshape, dtype="float32")
                for tok, slot in ((0, 0), (2, 17), (3, 31)):
                    blk, off = slot // block_size, slot % block_size
                    if layout == "bhsd":
                        expected[blk, :, off, :dim] = kf[tok]
                        expected[blk, :, off, dim:] = vf[tok]
                    else:
                        expected[blk, off, :, :dim] = kf[tok]
                        expected[blk, off, :, dim:] = vf[tok]
                np.testing.assert_allclose(got, expected, atol=0, rtol=0)

        # 3. 5D / BHSD / BSHD CUDA prefill + chunked prefill + ragged + empty + Q>K + 5D empty-request ragged [0, 0, 2]
        for layout in ("5d", "bhsd", "bshd"):
            for dtype, atol in (("float32", 1e-4), ("float16", 2e-3), ("bfloat16", 1.5e-2)):
                self._check(
                    [5, 19, 0, 9], query_lengths=[5, 4, 0, 1],
                    layout=layout, use_cuda=True, dtype=dtype, tolerance=atol,
                    head_dim=70 if dtype == "float32" else 128,
                    num_heads=16, num_kv_heads=4, block_size=16, index_dtype="int64",
                )
            # Q > K causal rows on CUDA (first 2 rows attend to no keys -> exact zeros, no NaN)
            self._check(
                [2], query_lengths=[4], layout=layout, use_cuda=True, dtype="float32",
                tolerance=1e-4, head_dim=64, num_heads=8, num_kv_heads=2, block_size=4,
            )
        # 5D empty request with total_tokens == requests_hint (cu_seqlens_q = [0, 0, 2])
        self._check(
            [1, 2], query_lengths=[0, 2], layout="5d", use_cuda=True, dtype="float32",
            tolerance=1e-4, head_dim=32, num_heads=8, num_kv_heads=2, block_size=4,
        )
        # 5D prefill with more requests than query tokens (cu_seqlens_q = [0, 0, 0, 2], 3 rows)
        self._check(
            [1, 1, 2], query_lengths=[0, 0, 2], layout="5d", use_cuda=True, dtype="float32",
            tolerance=1e-4, head_dim=32, num_heads=8, num_kv_heads=2, block_size=4,
        )
        # Guard against OOB metadata reads when cu_seqlens_q has more entries than requests + 1
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            self.assertIsNone(
                _kc._paged_attention_decode_cuda(
                    jt.zeros((2, 8, 32), "float32"),
                    jt.zeros((2, 2, 4, 2, 32), "float32"),
                    jt.array([1, 2], dtype="int32"),
                    jt.array([[0], [1]], dtype="int32"),
                    32 ** -0.5,
                    "5d",
                    jt.array([0, 0, 0, 2], dtype="int32"),
                )
            )

        # 4. Stream-ordered paged_attention_with_kv_update on CUDA:
        #    a) Shared-block cross-request write-then-read hazard regression:
        #       req 0 writes slot 0 (V=10), req 1 writes slot 1 (V=20) & reads [slot 0, slot 1] -> 15.0!
        for layout, dtype, dim in (("bhsd", "bfloat16", 128), ("bshd", "float16", 128), ("5d", "float32", 16)):
            cshape = (1, 2, 2, 1, dim) if layout == "5d" else ((1, 1, 2, 2 * dim) if layout == "bhsd" else (1, 2, 1, 2 * dim))
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                cache_sb = jt.zeros(cshape, dtype)
                q_sb = jt.zeros((2, 4, dim), dtype)
                k_sb = jt.zeros((2, 1, dim), dtype)
                v_sb = jt.array(
                    np.concatenate([np.full((1, 1, dim), 10.0, "float32"),
                                    np.full((1, 1, dim), 20.0, "float32")], axis=0)
                ).cast(dtype)
                out_sb = jt.nn.paged_attention_with_kv_update(
                    q_sb, k_sb, v_sb, cache_sb,
                    jt.array([[0], [0]], dtype="int32"),
                    jt.array([1, 2], dtype="int32"),
                    jt.array([0, 1], dtype="int32"),
                    scale=dim ** -0.5, layout=layout,
                ).float32().numpy()
            np.testing.assert_allclose(out_sb[0], 10.0, atol=1e-2)
            np.testing.assert_allclose(out_sb[1], 15.0, atol=1e-2)

        #    a2) Lazy consecutive overwrites of the same cache slot evaluated in
        #        reverse order (out2 before out1) must still preserve read-before-write
        #        ordering via _order_prepared_storage_writes.
        for layout, dtype, dim in (("5d", "float32", 16), ("bhsd", "bfloat16", 128), ("bshd", "float16", 128)):
            cshape = (1, 2, 4, 1, dim) if layout == "5d" else ((1, 1, 4, 2 * dim) if layout == "bhsd" else (1, 4, 1, 2 * dim))
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                cache_ord = jt.zeros(cshape, dtype)
                q_ord = jt.zeros((1, 4, dim), dtype)
                k_ord = jt.zeros((1, 1, dim), dtype)
                bt_ord = jt.array([[0]], dtype="int32")
                sl_ord = jt.array([1], dtype="int32")
                sm_ord = jt.array([0], dtype="int32")
                out1 = jt.nn.paged_attention_with_kv_update(
                    q_ord, k_ord, jt.full((1, 1, dim), 10.0, dtype), cache_ord,
                    bt_ord, sl_ord, sm_ord, scale=dim ** -0.5, layout=layout,
                )
                out2 = jt.nn.paged_attention_with_kv_update(
                    q_ord, k_ord, jt.full((1, 1, dim), 99.0, dtype), cache_ord,
                    bt_ord, sl_ord, sm_ord, scale=dim ** -0.5, layout=layout,
                )
                # Evaluate out2 BEFORE out1 without syncing in between
                got2 = out2.float32().numpy()
                got1 = out1.float32().numpy()
            np.testing.assert_allclose(got1, 10.0, atol=1e-2)
            np.testing.assert_allclose(got2, 99.0, atol=1e-2)

        #    b) Split-K GQA D=128 BF16/FP16 across 1, 4, and 8 active segments (19, 180, 560),
        #       valid slot paired with seq_len=0, and general path (FP32 D=70, 5D),
        #       validated against an independent float64 NumPy reference.
        for layout, dtype, dim, lengths, atol in (
            ("bhsd", "bfloat16", 128, [0, 1, 19, 180, 560], 1.5e-2),
            ("bshd", "float16", 128, [0, 1, 19, 180, 560], 3e-3),
            ("bhsd", "float32", 70, [0, 1, 7, 35], 1e-4),
            ("5d", "float16", 128, [0, 1, 17, 65], 3e-3),
        ):
            block_size, num_heads, kv_heads = 16, 16, 4
            n_req = len(lengths)
            counts = [max(1, (n + block_size - 1) // block_size) for n in lengths]
            total_blks = sum(counts) + 2
            table = np.full((n_req, max(counts)), -1, dtype="int32")
            slots = np.full((n_req,), -1, dtype="int64")
            nxt = 0
            for r, (ln, cnt) in enumerate(zip(lengths, counts)):
                if ln <= 0:
                    # Pair seq_len == 0 with a valid append slot to ensure write still happens
                    slots[r] = (total_blks - 1) * block_size
                    continue
                for j in range(cnt):
                    table[r, j] = nxt
                    nxt += 1
                last_pos = ln - 1
                slots[r] = int(table[r, last_pos // block_size]) * block_size + (last_pos % block_size)
            c5d = rng.randn(total_blks, 2, block_size, kv_heads, dim).astype("float32") * 0.15
            q_np = rng.randn(n_req, num_heads, dim).astype("float32") * 0.15
            k_np = rng.randn(n_req, kv_heads, dim).astype("float32") * 0.15
            v_np = rng.randn(n_req, kv_heads, dim).astype("float32") * 0.15
            scale = dim ** -0.5

            with jt.flag_scope(use_cuda=1), jt.no_grad():
                q_j = jt.array(q_np).cast(dtype)
                k_j = jt.array(k_np).cast(dtype)
                v_j = jt.array(v_np).cast(dtype)
                c_init = jt.array(_convert_5d_cache(c5d.copy(), layout)).cast(dtype)
                c_ref = c_init.copy()
                c_fused = c_init.copy()
                bt_j = jt.array(table, dtype="int32")
                sl_j = jt.array(lengths, dtype="int32")
                sm_j = jt.array(slots, dtype="int64")
                self.assertEqual(str(sm_j.dtype), "int64")

                jt.nn.reshape_and_cache(k_j, v_j, c_ref, sm_j, layout=layout)
                ref = jt.nn.paged_attention(
                    q_j, c_ref, None, sl_j, bt_j, scale=scale, causal=True, layout=layout
                )
                got = jt.nn.paged_attention_with_kv_update(
                    q_j, k_j, v_j, c_fused, bt_j, sl_j, sm_j,
                    scale=scale, layout=layout, num_segments=8,
                )
                got_np, ref_np, cf_np, cr_np, qf, kf, vf, c0_np = jt.fetch_sync(
                    [got.float32(), ref.float32(), c_fused.float32(), c_ref.float32(),
                     q_j.float32(), k_j.float32(), v_j.float32(), c_init.float32()]
                )

            # Build independent float64 NumPy reference from exact quantized inputs
            expected_cache = c0_np.copy()
            for r in range(n_req):
                s = int(slots[r])
                if 0 <= s < total_blks * block_size:
                    blk, off = s // block_size, s % block_size
                    if layout == "5d":
                        expected_cache[blk, 0, off] = kf[r]
                        expected_cache[blk, 1, off] = vf[r]
                    elif layout == "bhsd":
                        expected_cache[blk, :, off, :dim] = kf[r]
                        expected_cache[blk, :, off, dim:] = vf[r]
                    else:
                        expected_cache[blk, off, :, :dim] = kf[r]
                        expected_cache[blk, off, :, dim:] = vf[r]
            np.testing.assert_allclose(cf_np, expected_cache, atol=0, rtol=0)
            np.testing.assert_allclose(cf_np, cr_np, atol=0, rtol=0)
            # Explicitly verify seq_len == 0 valid append slot was written
            z_blk = total_blks - 1
            if layout == "5d":
                np.testing.assert_array_equal(cf_np[z_blk, 0, 0], kf[0])
                np.testing.assert_array_equal(cf_np[z_blk, 1, 0], vf[0])
            elif layout == "bhsd":
                np.testing.assert_array_equal(cf_np[z_blk, :, 0, :dim], kf[0])
                np.testing.assert_array_equal(cf_np[z_blk, :, 0, dim:], vf[0])
            else:
                np.testing.assert_array_equal(cf_np[z_blk, 0, :, :dim], kf[0])
                np.testing.assert_array_equal(cf_np[z_blk, 0, :, dim:], vf[0])

            np_ref = np.zeros((n_req, num_heads, dim), dtype="float64")
            for r, ln in enumerate(lengths):
                if ln <= 0:
                    continue
                nblk = (ln + block_size - 1) // block_size
                blks = table[r, :nblk]
                if layout == "5d":
                    rk = expected_cache[blks, 0].reshape(-1, kv_heads, dim)[:ln]
                    rv = expected_cache[blks, 1].reshape(-1, kv_heads, dim)[:ln]
                elif layout == "bhsd":
                    rkv = np.transpose(expected_cache[blks], (0, 2, 1, 3)).reshape(-1, kv_heads, 2 * dim)[:ln]
                    rk, rv = rkv[:, :, :dim], rkv[:, :, dim:]
                else:
                    rkv = expected_cache[blks].reshape(-1, kv_heads, 2 * dim)[:ln]
                    rk, rv = rkv[:, :, :dim], rkv[:, :, dim:]
                np_ref[r] = _reference(qf[r:r + 1], rk, rv, scale, causal=True)[0]

            self.assertFalse(np.isnan(got_np).any())
            np.testing.assert_array_equal(got_np[0], np.zeros((num_heads, dim), dtype="float32"))
            np.testing.assert_allclose(got_np, np_ref, atol=atol, rtol=0)
            np.testing.assert_allclose(got_np, ref_np, atol=atol, rtol=0)

        # 5. CUDA boundary guards: partial invalid block with NaN in block 0 (both
        #    specialized CUDA kernel AND forced portable CUDA uniform + ragged paths),
        #    over-capacity seq_len, zero-width block_table, and zero-block cache pool.
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            cache_nan = np.zeros((2, 1, 4, 256), dtype="float32")
            cache_nan[0, :, :, 128:] = np.nan
            cache_nan[1, :, :, 128:] = 3.5
            out_nan = jt.nn.paged_attention(
                jt.zeros((1, 4, 128), "bfloat16"),
                jt.array(cache_nan).cast("bfloat16"),
                None,
                jt.array([99], dtype="int32"),  # exceeds max_blocks * block_size = 8
                jt.array([[-1, 1]], dtype="int32"),
                scale=128 ** -0.5,
                layout="bhsd",
            ).float32().numpy()
            np.testing.assert_allclose(out_nan, np.full((1, 4, 128), 3.5, dtype="float32"), atol=1e-2)

            # Force portable CUDA fallback for BOTH uniform multi-request AND ragged multi-request
            with override_kernel("nn.paged_attention_decode_cuda", "cuda", lambda *a, **kw: None), \
                 override_kernel("nn.paged_attention_prefill_cuda", "cuda", lambda *a, **kw: None):
                out_port_u = jt.nn.paged_attention(
                    jt.zeros((2, 4, 128), "float32"),
                    jt.array(cache_nan),
                    None,
                    jt.array([8, 8], dtype="int32"),
                    jt.array([[-1, 1], [1, -1]], dtype="int32"),
                    scale=128 ** -0.5,
                    layout="bhsd",
                ).float32().numpy()
                np.testing.assert_allclose(
                    out_port_u, np.full((2, 4, 128), 3.5, dtype="float32"), atol=1e-5
                )
                out_port_r = jt.nn.paged_attention(
                    jt.zeros((3, 4, 128), "float32"),
                    jt.array(cache_nan),
                    jt.array([0, 1, 3], dtype="int32"),
                    jt.array([8, 8], dtype="int32"),
                    jt.array([[-1, 1], [1, -1]], dtype="int32"),
                    scale=128 ** -0.5,
                    layout="bhsd",
                ).float32().numpy()
                np.testing.assert_allclose(
                    out_port_r, np.full((3, 4, 128), 3.5, dtype="float32"), atol=1e-5
                )

            # Zero-width block table & zero-block cache pool
            out_zw = jt.nn.paged_attention(
                jt.ones((2, 4, 128), "bfloat16"),
                jt.zeros((2, 1, 4, 256), "bfloat16"),
                None,
                jt.array([5, 10], dtype="int32"),
                jt.zeros((2, 0), "int32"),
                layout="bhsd",
            ).float32().numpy()
            np.testing.assert_array_equal(out_zw, np.zeros((2, 4, 128), dtype="float32"))

            out_zb = jt.nn.paged_attention(
                jt.ones((1, 4, 128), "bfloat16"),
                jt.zeros((0, 1, 4, 256), "bfloat16"),
                None,
                jt.array([4], dtype="int32"),
                jt.array([[0]], dtype="int32"),
                layout="bhsd",
            ).float32().numpy()
            np.testing.assert_array_equal(out_zb, np.zeros((1, 4, 128), dtype="float32"))

        # 6. Spy execution + numerical check on unaligned 1-element-offset BF16 views across all 4 kernels
        hits = {"rc": 0, "dec": 0, "pre": 0, "upd": 0}

        def _spy(key, fn):
            raw = getattr(fn, "__wrapped__", fn)
            def _wrapped(*args, **kwargs):
                res = raw(*args, **kwargs)
                self.assertIsNotNone(res, "%s CUDA kernel unexpectedly returned None" % key)
                hits[key] += 1
                return res
            return _wrapped

        with jt.flag_scope(use_cuda=1), jt.no_grad(), \
             override_kernel("nn.reshape_and_cache_cuda", "cuda", _spy("rc", _kc._reshape_and_cache_cuda)), \
             override_kernel("nn.paged_attention_decode_cuda", "cuda", _spy("dec", _kc._paged_attention_decode_cuda)), \
             override_kernel("nn.paged_attention_prefill_cuda", "cuda", _spy("pre", _kc._paged_attention_prefill_cuda)), \
             override_kernel("nn.paged_attention_with_kv_update_cuda", "cuda", _spy("upd", _kc._paged_attention_with_kv_update_cuda)):
            q_u = (jt.ones((2 * 8 * 128 + 1,), "bfloat16") * 0.25)[1:].reshape((2, 8, 128))
            k_u = (jt.ones((2 * 2 * 128 + 1,), "bfloat16") * 0.5)[1:].reshape((2, 2, 128))
            v_u = (jt.ones((2 * 2 * 128 + 1,), "bfloat16") * 2.5)[1:].reshape((2, 2, 128))
            c_u = jt.zeros((4 * 2 * 16 * 256 + 1,), "bfloat16")[1:].reshape((4, 2, 16, 256))
            self.assertGreater(int(q_u._storage_offset()), 0)
            self.assertGreater(int(c_u._storage_offset()), 0)
            bt = jt.array([[0], [1]], dtype="int32")
            sl = jt.array([1, 1], dtype="int32")
            cu = jt.array([0, 1, 2], dtype="int32")
            sm = jt.array([0, 16], dtype="int32")
            jt.nn.reshape_and_cache(k_u, v_u, c_u, sm, layout="bhsd").sync()
            o_dec = jt.nn.paged_attention(q_u, c_u, None, sl, bt, layout="bhsd").float32().numpy()
            o_pre = jt.nn.paged_attention(q_u, c_u, cu, sl, bt, layout="bhsd").float32().numpy()
            v_u2 = (jt.ones((2 * 2 * 128 + 1,), "bfloat16") * 4.0)[1:].reshape((2, 2, 128))
            o_upd = jt.nn.paged_attention_with_kv_update(q_u, k_u, v_u2, c_u, bt, sl, sm, layout="bhsd").float32().numpy()
            np.testing.assert_allclose(o_dec, 2.5, atol=1e-2)
            np.testing.assert_allclose(o_pre, 2.5, atol=1e-2)
            np.testing.assert_allclose(o_upd, 4.0, atol=1e-2)
        # Note: paged_attention_with_kv_update delegates internally to reshape_and_cache + decode_cuda
        self.assertEqual(hits, {"rc": 2, "dec": 2, "pre": 1, "upd": 1})

    def test_review_regressions_cpu_and_cuda(self):
        devices = [0, 1] if jt.has_cuda else [0]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                # P0-1: Duplicate slot_mapping entries follow deterministic last-token-wins
                # across all 3 layouts and both scalar (D=70) & vectorized (D=128) kernels
                with jt.no_grad():
                    for layout in ("5d", "bhsd", "bshd"):
                        for dim in (70, 128):
                            cshape = (1, 2, 2, 2, dim) if layout == "5d" else (
                                (1, 2, 2, 2 * dim) if layout == "bhsd" else (1, 2, 2, 2 * dim)
                            )
                            dup_slots = jt.array([0, 0, 1, 0], dtype="int64")
                            k_d = jt.array(
                                np.stack([np.full((2, dim), float(i + 1), dtype="float32") for i in range(4)])
                            )
                            v_d = jt.array(
                                np.stack([np.full((2, dim), float(i + 10), dtype="float32") for i in range(4)])
                            )
                            for _ in range(5):
                                c_dup = jt.zeros(cshape, "float32")
                                jt.nn.reshape_and_cache(k_d, v_d, c_dup, dup_slots, layout=layout)
                                c_np = c_dup.numpy()
                                if layout == "5d":
                                    np.testing.assert_array_equal(c_np[0, 0, 0], np.full((2, dim), 4.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, 1, 0], np.full((2, dim), 13.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, 0, 1], np.full((2, dim), 3.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, 1, 1], np.full((2, dim), 12.0, dtype="float32"))
                                elif layout == "bhsd":
                                    np.testing.assert_array_equal(c_np[0, :, 0, :dim], np.full((2, dim), 4.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, :, 0, dim:], np.full((2, dim), 13.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, :, 1, :dim], np.full((2, dim), 3.0, dtype="float32"))
                                else:
                                    np.testing.assert_array_equal(c_np[0, 0, :, :dim], np.full((2, dim), 4.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, 0, :, dim:], np.full((2, dim), 13.0, dtype="float32"))
                                    np.testing.assert_array_equal(c_np[0, 1, :, :dim], np.full((2, dim), 3.0, dtype="float32"))

                # P1-2: Invalid metadata raises upfront without partially mutating kv_cache
                with jt.no_grad():
                    c_guard = jt.full((1, 2, 2, 1, 4), 7.0, "float32")
                    with self.assertRaises(ValueError):
                        jt.nn.reshape_and_cache(
                            jt.ones((2, 1, 4), "float32"),
                            jt.ones((2, 1, 4), "float32"),
                            c_guard,
                            jt.array([0], dtype="int32"),
                            layout="5d",
                        )
                    np.testing.assert_array_equal(c_guard.numpy(), np.full((1, 2, 2, 1, 4), 7.0, dtype="float32"))

                    with self.assertRaises(ValueError):
                        jt.nn.paged_attention_with_kv_update(
                            jt.ones((2, 2, 4), "float32"),
                            jt.ones((2, 1, 4), "float32"),
                            jt.ones((2, 1, 4), "float32"),
                            c_guard,
                            jt.array([[0], [0]], dtype="int32"),
                            jt.array([1], dtype="int32"),  # 2 requests, 1 seq_len
                            jt.array([0, 1], dtype="int32"),
                            layout="5d",
                        )
                    np.testing.assert_array_equal(c_guard.numpy(), np.full((1, 2, 2, 1, 4), 7.0, dtype="float32"))

                # P1-3: Malformed cu_seqlens_q raises ValueError on both CPU and CUDA
                with jt.no_grad():
                    c_m = jt.zeros((1, 2, 4, 1, 8), "float32")
                    for bad_cu in ([0, 1], [1, 2], [0, 3, 2]):
                        with self.assertRaises(ValueError):
                            jt.nn.paged_attention(
                                jt.ones((2, 2, 8), "float32"),
                                c_m,
                                jt.array(bad_cu, dtype="int32"),
                                jt.array([2] * (len(bad_cu) - 1), dtype="int32"),
                                jt.zeros((len(bad_cu) - 1, 1), dtype="int32"),
                                layout="5d",
                            )

                # P1-4: Overlapping input/destination storage (in-place slot swap) is race-free
                with jt.no_grad():
                    c_sw = jt.zeros((1, 2, 2, 1, 4), "float32")
                    c_sw[0, 0, 0] = 1.0
                    c_sw[0, 0, 1] = 2.0
                    c_sw[0, 1, 0] = 10.0
                    c_sw[0, 1, 1] = 20.0
                    c_sw.sync()
                    k_view = c_sw[0, 0]  # contiguous slice [2, 1, 4] inside c_sw
                    v_view = c_sw[0, 1]
                    jt.nn.reshape_and_cache(k_view, v_view, c_sw, jt.array([1, 0], dtype="int32"), layout="5d")
                    np.testing.assert_array_equal(c_sw.numpy()[0, 0, 0], np.full((1, 4), 2.0, dtype="float32"))
                    np.testing.assert_array_equal(c_sw.numpy()[0, 0, 1], np.full((1, 4), 1.0, dtype="float32"))
                    np.testing.assert_array_equal(c_sw.numpy()[0, 1, 0], np.full((1, 4), 20.0, dtype="float32"))
                    np.testing.assert_array_equal(c_sw.numpy()[0, 1, 1], np.full((1, 4), 10.0, dtype="float32"))

                # P1-5: Trainable kv_cache rejected outside no_grad; requires_grad preserved inside no_grad
                c_tr = jt.zeros((1, 2, 2, 1, 4), "float32")
                c_tr.requires_grad = True
                with self.assertRaises(RuntimeError):
                    jt.nn.reshape_and_cache(
                        jt.ones((1, 1, 4), "float32"),
                        jt.ones((1, 1, 4), "float32"),
                        c_tr,
                        jt.array([0], dtype="int32"),
                        layout="5d",
                    )
                with jt.no_grad():
                    jt.nn.reshape_and_cache(
                        jt.ones((1, 1, 4), "float32"),
                        jt.ones((1, 1, 4), "float32"),
                        c_tr,
                        jt.array([0], dtype="int32"),
                        layout="5d",
                    )
                    self.assertTrue(bool(c_tr.requires_grad))

        # P1-6: Portable causal attention masks future NaN V values cleanly and guards AMP 5/6
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            for layout in ("5d", "bhsd", "bshd"):
                c5 = np.zeros((1, 2, 4, 1, 4), dtype="float32")
                c5[0, 0, :2] = 0.0
                c5[0, 1, 0] = 5.0
                c5[0, 1, 1] = np.nan  # future V for query 0
                c_np = _convert_5d_cache(c5, layout)
                for amp_level in (0, 5, 6):
                    with jt.flag_scope(auto_mixed_precision_level=amp_level):
                        out_f = jt.nn.paged_attention(
                            jt.zeros((2, 2, 4), "float32"),
                            jt.array(c_np),
                            jt.array([0, 2], dtype="int32"),
                            jt.array([2], dtype="int32"),
                            jt.array([[0]], dtype="int32"),
                            scale=1.0,
                            causal=True,
                            layout=layout,
                        ).numpy()
                    np.testing.assert_allclose(out_f[0], np.full((2, 4), 5.0, dtype="float32"), atol=1e-6)
                    self.assertTrue(np.all(np.isnan(out_f[1])))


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

    def test_merge_attn_states_analytic_and_finite_diff_gradients_cpu_and_cuda(self):
        """P2-2: Verify all 4 gradients analytically on ordinary, equal-LSE, strongly-unequal, and FP16/BF16 rows."""
        rng = np.random.RandomState(2026)
        devices = [0, 1] if jt.has_cuda else [0]

        def _analytic_grads(p_np, pl_np, s_np, sl_np, go_np, gl_np):
            # All computed in float64
            p64 = p_np.astype(np.float64)
            s64 = s_np.astype(np.float64)
            pl64 = pl_np.astype(np.float64)
            sl64 = sl_np.astype(np.float64)
            go64 = go_np.astype(np.float64)
            gl64 = gl_np.astype(np.float64)
            m = np.maximum(pl64, sl64)
            ep = np.exp(pl64 - m)
            es = np.exp(sl64 - m)
            denom = ep + es
            wp = ep / denom  # (H, T)
            ws = es / denom  # (H, T)
            wp3 = wp.T[:, :, None]  # (T, H, 1)
            ws3 = ws.T[:, :, None]
            gp = go64 * wp3
            gs = go64 * ws3
            # d/d(pl) of (wp * p + ws * s) = wp * ws * (p - s), d/d(pl) lse = wp
            diff_dot = np.sum(go64 * (p64 - s64), axis=-1).T  # (H, T)
            gpl = wp * ws * diff_dot + gl64 * wp
            gsl = -wp * ws * diff_dot + gl64 * ws
            return gp, gpl, gs, gsl

        cases = [
            ("ordinary", np.array([[0.3, -1.2, 2.0], [1.1, 0.4, -0.5]], dtype=np.float32),
                         np.array([[-0.2, 0.8, 1.4], [-0.9, 1.7, 0.1]], dtype=np.float32)),
            ("equal_lse", np.array([[1.5, -2.0, 0.0], [3.2, 3.2, -1.1]], dtype=np.float32),
                          np.array([[1.5, -2.0, 0.0], [3.2, 3.2, -1.1]], dtype=np.float32)),
            ("strongly_unequal", np.array([[12.0, -15.0, 80.0], [-40.0, 5.0, 0.0]], dtype=np.float32),
                                 np.array([[-12.0, 15.0, 0.0], [40.0, -5.0, 25.0]], dtype=np.float32)),
        ]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                for dtype in ("float32", "float16", "bfloat16"):
                    for name, pl_np, sl_np in cases:
                        p_raw = rng.randn(3, 2, 8).astype(np.float32)
                        s_raw = rng.randn(3, 2, 8).astype(np.float32)
                        go_raw = rng.randn(3, 2, 8).astype(np.float32)
                        gl_raw = rng.randn(2, 3).astype(np.float32)
                        p = jt.array(p_raw).cast(dtype).start_grad()
                        s = jt.array(s_raw).cast(dtype).start_grad()
                        pl = jt.array(pl_np).start_grad()
                        sl = jt.array(sl_np).start_grad()
                        go = jt.array(go_raw).cast(dtype)
                        gl = jt.array(gl_raw)

                        out, out_lse = jt.nn.merge_attn_states(p, pl, s, sl, return_lse=True)
                        loss = (out.float32() * go.float32()).sum() + (out_lse * gl).sum()
                        gp, gpl, gs, gsl = jt.grad(loss, [p, pl, s, sl])
                        exp_gp, exp_gpl, exp_gs, exp_gsl = _analytic_grads(
                            p.float32().numpy(), pl_np, s.float32().numpy(), sl_np,
                            go.float32().numpy(), gl_raw,
                        )
                        tol = 1e-4 if dtype == "float32" else (3e-2 if dtype == "bfloat16" else 1e-2)
                        np.testing.assert_allclose(gp.float32().numpy(), exp_gp, rtol=tol, atol=tol)
                        np.testing.assert_allclose(gs.float32().numpy(), exp_gs, rtol=tol, atol=tol)
                        np.testing.assert_allclose(gpl.float32().numpy(), exp_gpl, rtol=tol, atol=tol)
                        np.testing.assert_allclose(gsl.float32().numpy(), exp_gsl, rtol=tol, atol=tol)


if __name__ == "__main__":
    unittest.main()


def test_paged_attention_p1_regressions_metadata_masked_nan_and_cuda_overflow(monkeypatch):
    """Regressions for strict integer metadata, single-use iterables, empty-query
    cu_seqlens_q validation, causal masked NaN/Inf keys dQ finiteness, spy-verified
    CUDA bucket-collision duplicate scatter, and extreme-finite (2e38 / FLT_MAX)
    accumulation across all three layouts (5d, bhsd, bshd) including GQA split-K."""
    import importlib
    import pytest
    pa_mod = importlib.import_module("jittor.nn.paged_attention")

    # P1-2: reject non-integral floats (-0.5, 0.9) and booleans; leave cache untouched
    k = jt.ones((2, 1, 4), dtype="float32").stop_grad()
    v = jt.ones((2, 1, 4), dtype="float32").stop_grad()
    cache = jt.full((2, 2, 4, 1, 4), -7.0, dtype="float32").stop_grad()
    before = cache.numpy().copy()
    for bad_slots in ([-0.5, 0.9], [True, False]):
        with pytest.raises(TypeError):
            jt.nn.reshape_and_cache(k, v, cache, bad_slots, layout="5d")
        np.testing.assert_array_equal(cache.numpy(), before)

    # P1-2: single-use iterator seq_lens must work cleanly and never leave partial write on error
    q1 = jt.ones((1, 1, 4), dtype="float32").stop_grad()
    k1 = jt.full((1, 1, 4), 2.0, dtype="float32").stop_grad()
    v1 = jt.full((1, 1, 4), 3.0, dtype="float32").stop_grad()
    bt1 = jt.array(np.array([[0]], dtype=np.int32)).stop_grad()
    cache_it = jt.zeros((2, 2, 4, 1, 4), dtype="float32").stop_grad()
    out_it = jt.nn.paged_attention_with_kv_update(
        q1, k1, v1, cache_it, bt1, iter([1]), iter([0]), scale=1.0, layout="5d",
    )
    np.testing.assert_allclose(out_it.numpy(), np.full((1, 1, 4), 3.0, dtype=np.float32))

    # Bad single-use iterator leaves cache completely untouched
    cache_bad = jt.full((2, 2, 4, 1, 4), -5.0, dtype="float32").stop_grad()
    with pytest.raises(TypeError):
        jt.nn.paged_attention_with_kv_update(
            q1, k1, v1, cache_bad, bt1, iter([1.5]), iter([0]), scale=1.0, layout="5d",
        )
    np.testing.assert_array_equal(cache_bad.numpy(), np.full((2, 2, 4, 1, 4), -5.0, dtype=np.float32))

    # P1-3: empty-query malformed cu_seqlens_q=[0, 1] must raise ValueError
    q_empty = jt.zeros((0, 1, 4), dtype="float32").stop_grad()
    with pytest.raises(ValueError):
        jt.nn.paged_attention(
            q_empty, cache, jt.array(np.array([0, 1], dtype=np.int32)),
            jt.array(np.array([1], dtype=np.int32)), bt1, scale=1.0, layout="5d",
        )

    # P1-3: conflicting seq_lens tensor vs key_lengths must raise ValueError
    with pytest.raises(ValueError):
        jt.nn.paged_attention(
            q1, cache_it, None, jt.array(np.array([2], dtype=np.int32)), bt1,
            scale=1.0, layout="5d", key_lengths=[1],
        )

    # P1-6: causal masked future NaN/Inf keys must NOT poison dQ in portable backward
    for bad_k in (float("nan"), float("inf"), float("-inf")):
        q_g = jt.array(np.array([[[1.0, 0.5]], [[0.2, 0.3]]], dtype=np.float32)).start_grad()
        kv_g = np.zeros((1, 2, 4, 1, 2), dtype=np.float32)
        kv_g[0, 0, 0, 0] = [1.0, 1.0]
        kv_g[0, 0, 1, 0] = [bad_k, bad_k]
        kv_g[0, 1, 0, 0] = [2.0, 4.0]
        kv_g[0, 1, 1, 0] = [5.0, 6.0]
        cache_g = jt.array(kv_g).stop_grad()
        cu_g = jt.array(np.array([0, 2], dtype=np.int32)).stop_grad()
        sl_g = jt.array(np.array([2], dtype=np.int32)).stop_grad()
        out_g = jt.nn.paged_attention(q_g, cache_g, cu_g, sl_g, bt1, scale=1.0, causal=True, layout="5d")
        dq_g = jt.grad(out_g[0].sum(), q_g).numpy()
        assert np.all(np.isfinite(dq_g[0])), f"Causal masked {bad_k} key poisoned dQ[0]: {dq_g[0]}"

    # CUDA spy-verified P1-1 (duplicate + bucket collision) and P1-4 (2e38 / FLT_MAX across 5d, bhsd, bshd)
    if jt.has_cuda:
        kv_mod = importlib.import_module("jittor.backends.cuda.kernels.nn.kv_cache_cuda")
        hits = {"scatter": 0, "decode": 0, "prefill": 0}
        orig_sc = kv_mod._reshape_and_cache_cuda
        orig_dec = kv_mod._paged_attention_decode_cuda
        orig_pre = kv_mod._paged_attention_prefill_cuda

        def spy_sc(*a, **kw):
            r = orig_sc(*a, **kw)
            assert r is not None
            hits["scatter"] += 1
            return r

        def spy_dec(*a, **kw):
            r = orig_dec(*a, **kw)
            assert r is not None
            hits["decode"] += 1
            return r

        def spy_pre(*a, **kw):
            r = orig_pre(*a, **kw)
            assert r is not None
            hits["prefill"] += 1
            return r

        monkeypatch.setattr(kv_mod, "_reshape_and_cache_cuda", spy_sc)
        monkeypatch.setattr(kv_mod, "_paged_attention_decode_cuda", spy_dec)
        monkeypatch.setattr(kv_mod, "_paged_attention_prefill_cuda", spy_pre)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # P1-1 + P2-2: bucket collision (slot 0 and slot 65536 collide mod 65536) + duplicate slot 0
            c_col = jt.zeros((16385, 2, 4, 1, 4), dtype="float32")
            k_col = jt.array(np.arange(3 * 4, dtype=np.float32).reshape(3, 1, 4) + 1.0)
            v_col = jt.array(np.arange(3 * 4, dtype=np.float32).reshape(3, 1, 4) + 101.0)
            s_col = jt.array(np.array([0, 65536, 0], dtype=np.int32))
            jt.nn.reshape_and_cache(k_col, v_col, c_col, s_col, layout="5d")
            np.testing.assert_allclose(c_col[0, 0, 0, 0].numpy(), k_col[2, 0].numpy())
            np.testing.assert_allclose(c_col[0, 1, 0, 0].numpy(), v_col[2, 0].numpy())
            np.testing.assert_allclose(c_col[16384, 0, 0, 0].numpy(), k_col[1, 0].numpy())
            np.testing.assert_allclose(c_col[16384, 1, 0, 0].numpy(), v_col[1, 0].numpy())
            assert hits["scatter"] == 1

            # P1-4: 6 equal-logit keys with FLT_MAX across all 3 layouts (5d, bhsd, bshd)
            fmax = np.float32(np.finfo(np.float32).max)
            for layout in ("5d", "bhsd", "bshd"):
                hd = 8
                bs = 8
                q_f = jt.zeros((1, 1, hd), dtype="float32")
                if layout == "5d":
                    c_f = jt.zeros((1, 2, bs, 1, hd), dtype="float32")
                    c_f[:, 1, :, :, :] = float(fmax)
                elif layout == "bhsd":
                    c_f = jt.zeros((1, 1, bs, 2 * hd), dtype="float32")
                    c_f[:, :, :, hd:] = float(fmax)
                else:
                    c_f = jt.zeros((1, bs, 1, 2 * hd), dtype="float32")
                    c_f[:, :, :, hd:] = float(fmax)
                bt_f = jt.array(np.array([[0]], dtype=np.int32))
                sl_f = jt.array(np.array([6], dtype=np.int32))
                o_dec = jt.nn.paged_attention(q_f, c_f, None, sl_f, bt_f, scale=1.0, causal=True, layout=layout)
                o_pre = jt.nn.paged_attention(
                    jt.zeros((2, 1, hd), dtype="float32"), c_f,
                    jt.array(np.array([0, 2], dtype=np.int32)), sl_f, bt_f, scale=1.0, causal=True, layout=layout,
                )
                for arr in (o_dec.numpy(), o_pre.numpy()):
                    assert np.all(np.isfinite(arr)), f"Overflow in {layout}: {arr}"
                    np.testing.assert_allclose(arr, np.full_like(arr, fmax), rtol=1e-5)

            # P1-4 GQA split-K path (bhsd, head_dim=128, fp16, seq_len=160 -> active_segs=4)
            q_sk = jt.zeros((1, 4, 128), dtype="float16")
            c_sk = jt.zeros((20, 2, 8, 256), dtype="float16")
            c_sk[:, :, :, 128:] = 60000.0
            bt_sk = jt.array(np.arange(20, dtype=np.int32).reshape(1, 20))
            sl_sk = jt.array(np.array([160], dtype=np.int32))
            o_sk = jt.nn.paged_attention(q_sk, c_sk, None, sl_sk, bt_sk, scale=1.0, causal=True, layout="bhsd")
            o_sk_np = o_sk.float32().numpy()
            assert np.all(np.isfinite(o_sk_np)), f"Split-K overflow: {o_sk_np.min()}..{o_sk_np.max()}"
            np.testing.assert_allclose(o_sk_np, np.full_like(o_sk_np, 60000.0), rtol=1e-2)
            assert hits["decode"] >= 4 and hits["prefill"] >= 3


def test_paged_attention_r3_regressions_graph_hint_scale_order_and_slot_conflict(monkeypatch):
    """Round-3 regressions: P1-1 keep_graph=2 host-hint bypass, P1-3 large Q * 0 K with scale>1,
    P2-1 slot_mapping vs slots disagreement, and P2-2 4D duplicate/overlap CUDA dispatch spy."""
    import importlib
    import pytest

    # P2-1: conflicting slot_mapping and slots must raise ValueError on both tensor and sequence inputs
    k = jt.ones((1, 1, 4), dtype="float32").stop_grad()
    v = jt.ones((1, 1, 4), dtype="float32").stop_grad()
    cache = jt.zeros((2, 2, 4, 1, 4), dtype="float32").stop_grad()
    with pytest.raises(ValueError, match="disagree"):
        jt.nn.reshape_and_cache(k, v, cache, jt.array([0], dtype="int32"), slots=[1], layout="5d")
    with pytest.raises(ValueError, match="disagree"):
        jt.nn.reshape_and_cache(k, v, cache, [0], slots=[1], layout="5d")

    if jt.has_cuda:
        kv_mod = importlib.import_module("jittor.backends.cuda.kernels.nn.kv_cache_cuda")
        hits = {"scatter": 0, "decode": 0, "prefill": 0}
        orig_sc = kv_mod._reshape_and_cache_cuda
        orig_dec = kv_mod._paged_attention_decode_cuda
        orig_pre = kv_mod._paged_attention_prefill_cuda

        def spy_sc(*a, **kw):
            r = orig_sc(*a, **kw)
            assert r is not None
            hits["scatter"] += 1
            return r

        def spy_dec(*a, **kw):
            r = orig_dec(*a, **kw)
            assert r is not None
            hits["decode"] += 1
            return r

        def spy_pre(*a, **kw):
            r = orig_pre(*a, **kw)
            if r is not None:
                hits["prefill"] += 1
            return r

        monkeypatch.setattr(kv_mod, "_reshape_and_cache_cuda", spy_sc)
        monkeypatch.setattr(kv_mod, "_paged_attention_decode_cuda", spy_dec)
        monkeypatch.setattr(kv_mod, "_paged_attention_prefill_cuda", spy_pre)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # P1-3: Q=[2e38], K=[[0], [0]], V=[[2], [4]], scale=2.0 -> must produce 3.0 (not NaN)
            for layout in ("5d", "bhsd", "bshd"):
                q_big = jt.full((1, 1, 4), 2e38, dtype="float32")
                q_big_pre = jt.full((2, 1, 4), 2e38, dtype="float32")
                if layout == "5d":
                    c_big = jt.zeros((1, 2, 4, 1, 4), dtype="float32")
                    c_big[0, 1, 0, 0, :] = 2.0
                    c_big[0, 1, 1, 0, :] = 4.0
                elif layout == "bhsd":
                    c_big = jt.zeros((1, 1, 4, 8), dtype="float32")
                    c_big[0, 0, 0, 4:] = 2.0
                    c_big[0, 0, 1, 4:] = 4.0
                else:
                    c_big = jt.zeros((1, 4, 1, 8), dtype="float32")
                    c_big[0, 0, 0, 4:] = 2.0
                    c_big[0, 1, 0, 4:] = 4.0
                bt_big = jt.array(np.array([[0]], dtype=np.int32))
                sl_big = jt.array(np.array([2], dtype=np.int32))
                o_d = jt.nn.paged_attention(q_big, c_big, None, sl_big, bt_big, scale=2.0, causal=True, layout=layout)
                o_p = jt.nn.paged_attention(
                    q_big_pre, c_big, jt.array([0, 2], dtype="int32"), sl_big, bt_big,
                    scale=2.0, causal=True, layout=layout,
                )
                np.testing.assert_allclose(o_d.numpy(), np.full((1, 1, 4), 3.0, dtype=np.float32), rtol=1e-5)
                np.testing.assert_allclose(o_p.numpy()[0], np.full((1, 4), 2.0, dtype=np.float32), rtol=1e-5)
                np.testing.assert_allclose(o_p.numpy()[1], np.full((1, 4), 3.0, dtype=np.float32), rtol=1e-5)

            # P1-1: keep_graph=2 with decode-like host hint query_lengths=[0,1,2] but device cu_seqlens_q=[0,0,2]
            # must route through device-indexed prefill kernel (NOT offset-free decode) and honor dynamic offsets!
            q_rag = jt.zeros((2, 1, 4), dtype="float32")
            c_rag = jt.zeros((2, 1, 4, 8), dtype="float32")
            c_rag[0, 0, 0, 4:] = 10.0  # req 0 val
            c_rag[1, 0, 0, 4:] = 20.0  # req 1 pos 0 val
            c_rag[1, 0, 1, 4:] = 40.0  # req 1 pos 1 val
            bt_rag = jt.array(np.array([[0], [1]], dtype=np.int32))
            sl_rag = jt.array(np.array([1, 2], dtype=np.int32))
            cu_dev = jt.array(np.array([0, 0, 2], dtype=np.int32))
            pre_before = hits["prefill"]
            with jt.flag_scope(keep_graph=2):
                out_kg = jt.nn.paged_attention(
                    q_rag, c_rag, cu_dev, sl_rag, bt_rag, scale=1.0, causal=True,
                    layout="bhsd", query_lengths=[0, 1, 2],
                )
            out_kg_np = out_kg.numpy()
            assert hits["prefill"] == pre_before + 1
            # For cu_seqlens_q=[0, 0, 2], req 1 owns both tokens: tok 0 sees pos 0 (20.0), tok 1 sees pos 0..1 (mean 30.0)
            np.testing.assert_allclose(out_kg_np[0], np.full((1, 4), 20.0, dtype=np.float32), rtol=1e-5)
            np.testing.assert_allclose(out_kg_np[1], np.full((1, 4), 30.0, dtype=np.float32), rtol=1e-5)
            # P2-1: Single-capture jt.capture_step graph replay with in-place cu_seqlens_q mutation
            # Start with [0, 1, 2] matching query_lengths on eager warmup, capture the device-indexed
            # prefill CUDA graph ONCE, then mutate bound cu_cap in-place to [0, 0, 2] and replay.
            cu_cap = jt.array(np.array([0, 1, 2], dtype=np.int32))
            def cap_step(q_in, c_in, cu_in, sl_in, bt_in):
                return jt.nn.paged_attention(
                    q_in, c_in, cu_in, sl_in, bt_in, scale=1.0, causal=True,
                    layout="bhsd", query_lengths=[0, 1, 2],
                )
            captured = jt.capture_step(cap_step)
            try:
                for _ in range(5):
                    r_cap = captured(q_rag, c_rag, cu_cap, sl_rag, bt_rag)
                    r_cap.sync()
                g_before = captured.stats.get("graph", 0)
                assert g_before > 0, f"Expected CUDA graph replay, got {captured.stats} refused={captured.graph_refused!r}"
                r_cap_np = r_cap.numpy()
                np.testing.assert_allclose(r_cap_np[0], np.full((1, 4), 10.0, dtype=np.float32), rtol=1e-5)
                np.testing.assert_allclose(r_cap_np[1], np.full((1, 4), 30.0, dtype=np.float32), rtol=1e-5)
                # Mutate bound cu_cap in-place to [0, 0, 2] without reconstructing the graph
                cu_cap.assign(jt.array(np.array([0, 0, 2], dtype=np.int32)))
                r_cap2 = captured(q_rag, c_rag, cu_cap, sl_rag, bt_rag)
                r_cap2.sync()
                assert captured.stats.get("graph", 0) > g_before
                r_cap2_np = r_cap2.numpy()
                np.testing.assert_allclose(r_cap2_np[0], np.full((1, 4), 20.0, dtype=np.float32), rtol=1e-5)
                np.testing.assert_allclose(r_cap2_np[1], np.full((1, 4), 30.0, dtype=np.float32), rtol=1e-5)
            finally:
                captured.invalidate()

            # P1-1: Forced portable fallbacks (head_dim=320 > 256 AND causal=False) under keep_graph=2
            # must ignore stale host query_lengths/key_lengths hints and honor device cu_seqlens_q/seq_lens.
            cu_fb = jt.array(np.array([0, 0, 2], dtype=np.int32))
            for hd_fb, is_causal_fb in ((320, True), (4, False)):
                q_fb = jt.zeros((2, 1, hd_fb), dtype="float32")
                c_fb = jt.zeros((2, 1, 4, 2 * hd_fb), dtype="float32")
                c_fb[0, 0, 0, hd_fb:] = 10.0
                c_fb[1, 0, 0, hd_fb:] = 20.0
                c_fb[1, 0, 1, hd_fb:] = 40.0
                with jt.flag_scope(keep_graph=2):
                    out_fb = jt.nn.paged_attention(
                        q_fb, c_fb, cu_fb, sl_rag, bt_rag, scale=1.0, causal=is_causal_fb,
                        layout="bhsd", query_lengths=[0, 1, 2], key_lengths=[1, 1],
                    )
                out_fb_np = out_fb.numpy()
                exp0 = 20.0 if is_causal_fb else 30.0
                np.testing.assert_allclose(out_fb_np[0], np.full((1, hd_fb), exp0, dtype=np.float32), rtol=1e-5)
                np.testing.assert_allclose(out_fb_np[1], np.full((1, hd_fb), 30.0, dtype=np.float32), rtol=1e-5)

            # P2-2: 4D duplicate scatter + overlapping-storage swap both hit CUDA scatter spy
            for layout in ("bhsd", "bshd"):
                c4 = jt.zeros((2, 1, 4, 8) if layout == "bhsd" else (2, 4, 1, 8), dtype="float32")
                k4 = jt.array(np.arange(3 * 4, dtype=np.float32).reshape(3, 1, 4) + 1.0)
                v4 = jt.array(np.arange(3 * 4, dtype=np.float32).reshape(3, 1, 4) + 51.0)
                jt.nn.reshape_and_cache(k4, v4, c4, jt.array([1, 0, 1], dtype="int32"), layout=layout)
                got_k = c4[0, 0, 1, :4].numpy() if layout == "bhsd" else c4[0, 1, 0, :4].numpy()
                got_v = c4[0, 0, 1, 4:].numpy() if layout == "bhsd" else c4[0, 1, 0, 4:].numpy()
                np.testing.assert_allclose(got_k, k4[2, 0].numpy())
                np.testing.assert_allclose(got_v, v4[2, 0].numpy())
                # Overlapping storage swap: slice key/value directly out of c4 and swap slots 0 <-> 1
                if layout == "bhsd":
                    k_alias = c4[0, :, :2, :4].transpose(1, 0, 2)
                    v_alias = c4[0, :, :2, 4:].transpose(1, 0, 2)
                else:
                    k_alias = c4[0, :2, :, :4]
                    v_alias = c4[0, :2, :, 4:]
                k0_old = k_alias[0, 0].numpy().copy()
                k1_old = k_alias[1, 0].numpy().copy()
                jt.nn.reshape_and_cache(k_alias, v_alias, c4, jt.array([1, 0], dtype="int32"), layout=layout)
                new0 = c4[0, 0, 0, :4].numpy() if layout == "bhsd" else c4[0, 0, 0, :4].numpy()
                new1 = c4[0, 0, 1, :4].numpy() if layout == "bhsd" else c4[0, 1, 0, :4].numpy()
                np.testing.assert_allclose(new0, k1_old)
                np.testing.assert_allclose(new1, k0_old)
            assert hits["scatter"] >= 4
            assert hits["decode"] >= 3
