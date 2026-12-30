# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Mixture-of-experts routing and expert compute, against a written reference.

One token and many tokens take different code paths -- gather the chosen experts
versus visit each active expert once -- so both are checked, and the one-token
case is also checked against the many-token path applied to the same row.
"""
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

import jittor as jt
from _helpers import capability


def _reference(x, router_logits, w13, w2, top_k, renormalize, scoring):
    """The definition, in float64, one token at a time."""
    logits = router_logits.astype("float64")
    if scoring == "sigmoid":
        scores = 1.0 / (1.0 + np.exp(-logits))
    else:
        shifted = logits - logits.max(-1, keepdims=True)
        scores = np.exp(shifted)
        scores /= scores.sum(-1, keepdims=True)
    order = np.argsort(-scores, axis=-1, kind="stable")[:, :top_k]
    weights = np.take_along_axis(scores, order, axis=-1)
    if renormalize:
        weights = weights / (weights.sum(-1, keepdims=True) + 1e-20)
    intermediate = w13.shape[1] // 2
    out = np.zeros_like(x, dtype="float64")
    for token in range(x.shape[0]):
        for slot in range(top_k):
            expert = int(order[token, slot])
            hidden = x[token].astype("float64") @ w13[expert].astype("float64").T
            gate, up = hidden[:intermediate], hidden[intermediate:]
            activated = (gate / (1.0 + np.exp(-gate))) * up
            out[token] += weights[token, slot] * (
                activated @ w2[expert].astype("float64").T)
    return out


def _reference_vjp(x, logits, w13, w2, dy, top_k, renorm, scoring, duplicate):
    """Independent NumPy derivative of the weighted sum, including the router."""
    if scoring == "sigmoid":
        scores = 1 / (1 + np.exp(-logits))
    else:
        scores = np.exp(logits - logits.max(1, keepdims=True))
        scores /= scores.sum(1, keepdims=True)
    ids = np.argsort(-scores, axis=1)[:, :top_k]
    if duplicate:
        ids[:] = 0
    selected = np.take_along_axis(scores, ids, axis=1)
    denom = selected.sum(1, keepdims=True) + 1e-20
    weights = selected / denom if renorm else selected
    y, dx = np.zeros_like(x), np.zeros_like(x)
    dw13, dw2 = np.zeros_like(w13), np.zeros_like(w2)
    dweights = np.zeros_like(weights)
    for e in np.unique(ids):
        t, s = np.where(ids == e)
        gate, up = np.split(x[t] @ w13[e].T, 2, axis=1)
        sig = 1 / (1 + np.exp(-gate))
        act = gate * sig * up
        expert = act @ w2[e].T
        np.add.at(y, t, expert * weights[t, s, None])
        dweights[t, s] = (dy[t] * expert).sum(1)
        de = dy[t] * weights[t, s, None]
        dw2[e] = de.T @ act
        da = de @ w2[e]
        dg = da * up * sig * (1 + gate * (1 - sig))
        du = da * gate * sig
        dh = np.concatenate((dg, du), axis=1)
        dw13[e] = dh.T @ x[t]
        np.add.at(dx, t, dh @ w13[e])
    if renorm:
        dweights = (dweights - (dweights * weights).sum(1, keepdims=True)) / denom
    ds = np.zeros_like(scores)
    np.add.at(ds, (np.arange(len(x))[:, None], ids), dweights)
    if scoring == "sigmoid":
        dr = ds * scores * (1 - scores)
    else:
        dr = scores * (ds - (ds * scores).sum(1, keepdims=True))
    return y, dx, dr, dw13, dw2


def _repeat_first(scores, k, dim):
    """Mock top-k with repeated, differentiable selections."""
    return (jt.concat([scores[:, :1]] * k, dim=1),
            jt.zeros([scores.shape[0], k], dtype="int64"))


class TestFusedMoE(unittest.TestCase):
    def _check(self, tokens, experts=6, top_k=2, hidden=16, intermediate=12,
               renormalize=True, scoring="softmax", seed=5):
        rng = np.random.RandomState(seed)
        x = rng.randn(tokens, hidden).astype("float32") * 0.2
        logits = rng.randn(tokens, experts).astype("float32")
        w13 = rng.randn(experts, 2 * intermediate, hidden).astype("float32") * 0.1
        w2 = rng.randn(experts, hidden, intermediate).astype("float32") * 0.1
        expected = _reference(x, logits, w13, w2, top_k, renormalize, scoring)
        with jt.no_grad():
            got = jt.nn.fused_moe(
                jt.array(x), jt.array(logits), jt.array(w13), jt.array(w2),
                top_k, renormalize=renormalize, scoring=scoring)
        got = np.asarray(got.float32().numpy())
        self.assertFalse(np.isnan(got).any(), "fused_moe produced NaN")
        np.testing.assert_allclose(got, expected, atol=2e-4, rtol=0)
        return got

    def test_single_token_gathers_its_experts(self):
        self._check(1)

    def test_many_tokens_dispatch_per_expert(self):
        self._check(9)

    def test_sigmoid_scoring(self):
        self._check(5, scoring="sigmoid")

    def test_without_renormalisation(self):
        self._check(5, renormalize=False)

    def test_top_k_may_exceed_two(self):
        self._check(7, experts=8, top_k=4)

    def test_one_token_agrees_with_the_batched_path(self):
        # The two paths compute the same thing; a row taken alone must match the
        # same row inside a batch.
        rng = np.random.RandomState(17)
        x = rng.randn(4, 16).astype("float32") * 0.2
        logits = rng.randn(4, 6).astype("float32")
        w13 = rng.randn(6, 24, 16).astype("float32") * 0.1
        w2 = rng.randn(6, 16, 12).astype("float32") * 0.1
        with jt.no_grad():
            batched = jt.nn.fused_moe(
                jt.array(x), jt.array(logits), jt.array(w13), jt.array(w2), 2)
            alone = jt.nn.fused_moe(
                jt.array(x[2:3]), jt.array(logits[2:3]), jt.array(w13),
                jt.array(w2), 2)
        np.testing.assert_allclose(
            np.asarray(alone.float32().numpy())[0],
            np.asarray(batched.float32().numpy())[2], atol=2e-5, rtol=0)

    def _check_grad(self, n, dtype, k, renorm, scoring, active=32,
                    duplicate=False):
        # Odd inner/outer sizes and non-aligned token counts exercise tile tails.
        h, mid, e = 11, 13, 32
        rng = np.random.RandomState(201 + n + k)
        logits = np.full((n, e), -20, dtype="f")
        for row in logits:
            row[:active] = rng.permutation(active) * .125 - 1
        arrays = [rng.randn(n, h) * .25, logits,
                  rng.randn(e, 2 * mid, h) * .2, rng.randn(e, h, mid) * .2]
        args = [jt.array(a.astype("f")).cast(dtype).start_grad() for a in arrays]
        # The output cast also rounds its incoming gradient on backward.
        dy = jt.array(rng.randn(n, h).astype("f") * .25).cast(dtype)
        # Start the reference at the actual representable input values.
        host = [a.float32().numpy().astype("d") for a in args]
        expected = _reference_vjp(*host, dy.float32().numpy(), k, renorm,
                                  scoring, duplicate)
        selection = patch.object(jt, "topk", _repeat_first) if duplicate else nullcontext()
        with selection, patch.object(jt.Var, "numpy", side_effect=AssertionError(
                "host read during routing")), patch.object(
                jt.Var, "item", side_effect=AssertionError("scalar host read")):
            y = jt.nn.fused_moe(*args, k, renorm, scoring)
            grads = jt.grad((y.float32() * dy.float32()).sum(), args)
            with jt.no_grad():
                inference = jt.nn.fused_moe(*args, k, renorm, scoring)
        np.testing.assert_array_equal(inference.float32().numpy(), y.float32().numpy())
        # One final low-precision rounding is allowed for the output and VJP.
        rtol = {"float32": 3e-5, "float16": .0011, "bfloat16": .008}[dtype]
        for name, got, ref in zip(("y", "x", "logits", "w13", "w2"),
                                  (y, *grads), expected):
            self.assertEqual(got.dtype, args[0].dtype, name)
            np.testing.assert_allclose(got.float32().numpy(), ref,
                                       atol=2e-6, rtol=rtol, err_msg=f"{name} {n=} {k=} {scoring=} {renorm=} {dtype=}")

    def _grad_cases(self):
        for dtype in ("float32", "float16", "bfloat16"):
            for k in (1, 2, 4):
                for scoring in ("softmax", "sigmoid"):
                    for renorm in (False, True):
                        with self.subTest(dtype=dtype, k=k, scoring=scoring,
                                          renormalize=renorm):
                            self._check_grad(19, dtype, k, renorm, scoring)
            for n, k, active in ((0, 2, 32), (1, 2, 32), (256, 1, 1),
                                 (256, 2, 2),
                                 (1024, 4, 32), (131, 2, 1)):
                with self.subTest(dtype=dtype, tokens=n, k=k, active=active):
                    self._check_grad(n, dtype, k, False, "softmax", active,
                                     duplicate=k > active)

    def test_cpu_forward_backward(self):
        with jt.flag_scope(use_cuda=0):
            self._grad_cases()

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled,
                         "CUDA required")
    def test_cuda_forward_backward(self):
        with jt.flag_scope(use_cuda=1):
            self._grad_cases()


class TestMoEServingOps(unittest.TestCase):
    def _run_moe_sum(self, use_cuda):
        rng = np.random.RandomState(41)
        for dtype in ("float32", "float16", "bfloat16"):
            x_np = rng.randn(5, 4, 17).astype(np.float32)
            # Inject NaN/Inf into slots that will be skipped by routes/expert_map.
            x_np[1, 2, 0] = np.nan
            x_np[3, 0, 5] = np.inf
            routes_np = np.array(
                [[0, 1, 2, 3],
                 [2, 0, -1, 1],
                 [1, 3, 2, 0],
                 [3, 2, 1, 0],
                 [-1, -1, 0, 1]],
                dtype=np.int32,
            )
            emap_np = np.array([0, 1, 2, -1], dtype=np.int32)
            with jt.flag_scope(use_cuda=1 if use_cuda else 0):
                # Also exercise non-contiguous strided inputs.
                x_raw = jt.array(np.transpose(x_np, (1, 0, 2)).copy()).cast(dtype).transpose(0, 1)
                x_host = x_raw.float32().numpy().astype(np.float64)
                routes_raw = jt.array(routes_np.T.copy()).int32().transpose(0, 1)
                emap = jt.array(emap_np).int32()
                with jt.no_grad():
                    y_mapped = jt.nn.moe_sum(x_raw, topk_ids=routes_raw, expert_map=emap)
                expected = np.zeros((5, 17), dtype=np.float64)
                for t in range(5):
                    for k in range(4):
                        e = int(routes_np[t, k])
                        if e >= 0 and int(emap_np[e]) >= 0:
                            expected[t] += x_host[t, k]
                atol = 1e-5 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 5e-3)
                got = y_mapped.float32().numpy()
                self.assertTrue(np.isfinite(got).all())
                np.testing.assert_allclose(got, expected, atol=atol, rtol=atol)

                # Unrouted sum on finite tensor
                x_fin = jt.array(rng.randn(4, 3, 19).astype(np.float32)).cast(dtype)
                x_fin_h = x_fin.float32().numpy().astype(np.float64)
                with jt.no_grad():
                    y_plain = jt.nn.moe_sum(x_fin)
                np.testing.assert_allclose(
                    y_plain.float32().numpy(), x_fin_h.sum(axis=1), atol=atol, rtol=atol
                )

    def _run_shuffle_rows(self, use_cuda):
        rng = np.random.RandomState(42)
        for dtype in ("float32", "float16", "bfloat16"):
            src_np = rng.randn(6, 15).astype(np.float32)
            src_np[2, 0] = -0.0
            src_np[2, 1] = np.inf
            src_np[2, 2] = np.nan
            row_map_np = np.array([2, -1, 5, 6, 0, -99, 2], dtype=np.int32)
            with jt.flag_scope(use_cuda=1 if use_cuda else 0):
                src = jt.array(src_np).cast(dtype)
                src_h = src.float32().numpy()
                row_map = jt.array(row_map_np).int32()
                with jt.no_grad():
                    got = jt.nn.moe_shuffle_rows(src, row_map).float32().numpy()
            expected = np.zeros((len(row_map_np), 15), dtype=np.float32)
            for i, r in enumerate(row_map_np):
                if 0 <= r < 6:
                    expected[i] = src_h[r]
            np.testing.assert_allclose(got, expected, atol=0.0, rtol=0.0, equal_nan=True)
            # Signed zero preserved on valid row 0 (copied from src[2, 0])
            self.assertTrue(np.signbit(got[0, 0]))

        # Exact NaN payload preservation (0x7fc01234) and int64 map + non-zero storage offset
        nan_bits = np.array([[0x7FC01234, 0x80000000], [0x3F800000, 0x7F800000]], dtype=np.uint32)
        nan_f32 = nan_bits.view(np.float32)
        pad_src = np.vstack([np.zeros((2, 2), dtype=np.float32), nan_f32])
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            src_slice = jt.array(pad_src)[2:]
            idx64 = jt.array(np.array([0, -1, 1], dtype=np.int64)).int64()
            with jt.no_grad():
                out_f32 = jt.nn.moe_shuffle_rows(src_slice, idx64).numpy()
        out_bits = out_f32.view(np.uint32)
        np.testing.assert_array_equal(out_bits[0], nan_bits[0])
        np.testing.assert_array_equal(out_bits[1], np.array([0, 0], dtype=np.uint32))
        np.testing.assert_array_equal(out_bits[2], nan_bits[1])

    def _run_unpermute(self, use_cuda):
        rng = np.random.RandomState(43)
        tokens, topk, width = 7, 4, 23
        expanded = tokens * topk
        perm = rng.permutation(expanded).astype(np.int32)
        w_np = rng.randn(tokens, topk).astype(np.float32)
        for dtype in ("float32", "float16", "bfloat16"):
            src_np = rng.randn(expanded, width).astype(np.float32)
            with jt.flag_scope(use_cuda=1 if use_cuda else 0):
                src = jt.array(src_np).cast(dtype)
                src_h = src.float32().numpy().astype(np.float64)
                w = jt.array(w_np).float32()
                inv_1d = jt.array(perm).int32()
                inv_2d = jt.array(perm.reshape(tokens, topk)).int32()
                with jt.no_grad():
                    out_1d = jt.nn.moe_unpermute(src, w, inv_1d).float32().numpy()
                    out_2d = jt.nn.moe_unpermute(src, w, inv_2d).float32().numpy()
            expected = np.zeros((tokens, width), dtype=np.float64)
            for t in range(tokens):
                for k in range(topk):
                    expected[t] += float(w_np[t, k]) * src_h[perm[t * topk + k]]
            atol = 1e-5 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 5e-3)
            np.testing.assert_allclose(out_1d, expected, atol=atol, rtol=atol)
            np.testing.assert_allclose(out_2d, out_1d, atol=0.0, rtol=0.0)

        # Out-of-range unpermute slot must skip both NaN weight and NaN src cleanly (with int64 inv)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            src_nan = jt.array(np.array([[np.nan, np.nan], [3.0, 4.0]], dtype=np.float32))
            w_nan = jt.array(np.array([[2.0, np.nan]], dtype=np.float32))
            inv_oob = jt.array(np.array([1, -1], dtype=np.int64)).int64()
            with jt.no_grad():
                out_oob = jt.nn.moe_unpermute(src_nan, w_nan, inv_oob).numpy()
        np.testing.assert_allclose(out_oob, [[6.0, 8.0]], atol=1e-6)

    def _run_align_block_size(self, use_cuda):
        rng = np.random.RandomState(44)
        for num_experts, block_size, tokens, topk, use_map in (
            (8, 1, 13, 2, False),    # block_size == 1
            (8, 4, 13, 2, False),
            (64, 16, 5, 2, False),   # n < num_experts
            (16, 8, 37, 4, True),    # with expert_map & unmapped -1 entries
            (128, 32, 160, 4, False),  # n = 640 > 256 multi-chunk scan
        ):
            routes_np = rng.randint(-1, num_experts + 1, size=(tokens, topk)).astype(np.int32)
            emap_np = None
            if use_map:
                emap_np = np.array(
                    [i // 2 if (i % 3) != 0 else -1 for i in range(num_experts)],
                    dtype=np.int32,
                )
            with jt.flag_scope(use_cuda=1 if use_cuda else 0):
                routes = jt.array(routes_np).int32()
                emap = jt.array(emap_np).int32() if emap_np is not None else None
                with jt.no_grad():
                    s_ids, e_ids, total = jt.nn.moe_align_block_size(
                        routes, num_experts, block_size, expert_map=emap
                    )
                got_s = s_ids.numpy()
                got_e = e_ids.numpy()
                got_t = int(total.numpy()[0])
            # Exact deterministic reference
            flat = routes_np.reshape(-1)
            n = len(flat)
            cap = n + num_experts * (block_size - 1)
            if n < num_experts:
                cap = min(cap, n * block_size)
            nblk = (cap + block_size - 1) // block_size
            ref_s = np.full((cap,), n, dtype=np.int32)
            ref_e = np.full((nblk,), -1, dtype=np.int32)
            cursor = 0
            for e in range(num_experts):
                pos = []
                for idx_i, raw in enumerate(flat):
                    r = int(raw)
                    if r < 0 or r >= num_experts:
                        continue
                    if emap_np is not None:
                        r = int(emap_np[r])
                        if r < 0 or r >= num_experts:
                            continue
                    if r == e:
                        pos.append(idx_i)
                if not pos:
                    continue
                padded = ((len(pos) + block_size - 1) // block_size) * block_size
                ref_s[cursor:cursor + len(pos)] = np.asarray(pos, dtype=np.int32)
                for b in range(cursor // block_size, (cursor + padded) // block_size):
                    ref_e[b] = e
                cursor += padded
            self.assertEqual(got_t, cursor)
            np.testing.assert_array_equal(got_s, ref_s)
            np.testing.assert_array_equal(got_e, ref_e)

        # Empty expert_map (all routes filtered) + num_experts > 65535 grid-stride loop + int64 routes
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            r_small = jt.array(np.array([[0, 1], [1, 0]], dtype=np.int64)).int64()
            empty_map = jt.empty((0,), dtype="int32")
            with jt.no_grad():
                s_em, e_em, t_em = jt.nn.moe_align_block_size(r_small, 4, 4, expert_map=empty_map)
            self.assertEqual(int(t_em.numpy()[0]), 0)
            np.testing.assert_array_equal(s_em.numpy(), np.full(s_em.shape, 4, dtype=np.int32))
            np.testing.assert_array_equal(e_em.numpy(), np.full(e_em.shape, -1, dtype=np.int32))

            r_big_e = jt.array(np.array([[0, 65999], [65536, 10]], dtype=np.int64)).int64()
            with jt.no_grad():
                s_be, e_be, t_be = jt.nn.moe_align_block_size(r_big_e, 66000, 4)
            self.assertEqual(int(t_be.numpy()[0]), 16)
            np.testing.assert_array_equal(e_be.numpy()[:4], np.array([0, 10, 65536, 65999], dtype=np.int32))
            np.testing.assert_array_equal(s_be.numpy()[0:13:4], np.array([0, 3, 2, 1], dtype=np.int32))

    def test_cpu_moe_serving_ops(self):
        self._run_moe_sum(use_cuda=False)
        self._run_shuffle_rows(use_cuda=False)
        self._run_unpermute(use_cuda=False)
        self._run_align_block_size(use_cuda=False)

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled,
                         "CUDA required")
    def test_cuda_moe_serving_ops(self):
        from jittor._runtime.dispatch import override_kernel, select_kernel
        from jittor.backends.cuda.kernels.nn import moe_ops_cuda as _mc

        self._run_moe_sum(use_cuda=True)
        self._run_shuffle_rows(use_cuda=True)
        self._run_unpermute(use_cuda=True)
        self._run_align_block_size(use_cuda=True)

        # Verify real registered CUDA kernels pass dtype filtering (including mixed float + int32/int64 args)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_sum = getattr(_mc._moe_sum_cuda, "__wrapped__", _mc._moe_sum_cuda)
            raw_shuf = getattr(_mc._moe_shuffle_rows_cuda, "__wrapped__", _mc._moe_shuffle_rows_cuda)
            raw_unp = getattr(_mc._moe_unpermute_cuda, "__wrapped__", _mc._moe_unpermute_cuda)
            raw_aln = getattr(_mc._moe_align_block_size_cuda, "__wrapped__", _mc._moe_align_block_size_cuda)
            for fdt in ("float32", "float16", "bfloat16"):
                x_s = jt.ones((3, 2, 8), fdt)
                self.assertIs(select_kernel("nn.moe_sum.inference", x_s, None, None), raw_sum)
                for idt in ("int32", "int64"):
                    r_s = jt.zeros((3, 2), idt)
                    em_s = jt.arange(4, dtype=idt)
                    self.assertIs(select_kernel("nn.moe_sum.inference", x_s, r_s, em_s), raw_sum)
                    self.assertIs(
                        select_kernel("nn.moe_shuffle_rows.inference", jt.ones((4, 8), fdt), jt.zeros((2,), idt)),
                        raw_shuf,
                    )
                    self.assertIs(
                        select_kernel(
                            "nn.moe_unpermute.inference",
                            jt.ones((4, 8), fdt),
                            jt.ones((2, 2), "float32"),
                            jt.zeros((4,), idt),
                        ),
                        raw_unp,
                    )
            for idt in ("int32", "int64"):
                self.assertIs(
                    select_kernel("nn.moe_align_block_size.inference", jt.zeros((2, 2), idt), 4, 4, None),
                    raw_aln,
                )

        # Verify all 4 CUDA @optional_kernel paths execute and return non-None
        hits = {"sum": 0, "shuffle": 0, "unpermute": 0, "align": 0}

        def _spy(key, fn):
            raw = getattr(fn, "__wrapped__", fn)
            def _wrapped(*args, **kwargs):
                res = raw(*args, **kwargs)
                self.assertIsNotNone(res, "%s CUDA kernel unexpectedly returned None" % key)
                hits[key] += 1
                return res
            return _wrapped

        with jt.flag_scope(use_cuda=1), \
             override_kernel("nn.moe_sum.inference", "cuda", _spy("sum", _mc._moe_sum_cuda)), \
             override_kernel("nn.moe_shuffle_rows.inference", "cuda", _spy("shuffle", _mc._moe_shuffle_rows_cuda)), \
             override_kernel("nn.moe_unpermute.inference", "cuda", _spy("unpermute", _mc._moe_unpermute_cuda)), \
             override_kernel("nn.moe_align_block_size.inference", "cuda", _spy("align", _mc._moe_align_block_size_cuda)):
            with jt.no_grad():
                x_big = jt.ones((6, 2, 8), "float16")[1:4]
                r_big = jt.zeros((6, 2), "int32")[1:4]
                self.assertGreater(int(x_big._storage_offset()), 0)
                jt.nn.moe_sum(x_big, topk_ids=r_big).sync()
                jt.nn.moe_shuffle_rows(jt.ones((4, 8), "float16"), jt.array([0, 1]).int32()).sync()
                jt.nn.moe_unpermute(
                    jt.ones((4, 8), "bfloat16"),
                    jt.ones((2, 2), "float32"),
                    jt.array([0, 1, 2, 3]).int64(),
                ).sync()
                jt.nn.moe_align_block_size(jt.zeros((2, 2), "int64"), 4, 4)[0].sync()
        self.assertEqual(hits, {"sum": 1, "shuffle": 1, "unpermute": 1, "align": 1})

    def test_moe_serving_ops_zero_sizes_autograd_and_validation(self):
        # Zero-sized cases
        self.assertEqual(tuple(jt.nn.moe_sum(jt.zeros((0, 2, 8), "float32")).shape), (0, 8))
        self.assertEqual(tuple(jt.nn.moe_sum(jt.zeros((3, 0, 8), "float32")).shape), (3, 8))
        self.assertEqual(
            tuple(jt.nn.moe_shuffle_rows(jt.zeros((0, 8), "float32"), jt.zeros((3,), "int32")).shape),
            (3, 8),
        )
        self.assertEqual(
            tuple(jt.nn.moe_unpermute(
                jt.zeros((0, 8), "float32"), jt.zeros((0, 2), "float32"), jt.zeros((0,), "int32")
            ).shape),
            (0, 8),
        )
        s0, e0, t0 = jt.nn.moe_align_block_size(jt.zeros((0, 2), "int32"), 4, 8)
        self.assertEqual((tuple(s0.shape), tuple(e0.shape), int(t0.numpy()[0])), ((0,), (0,), 0))

        # Differentiable portable fallbacks (including NaN-free skipped slot in moe_sum)
        x = jt.array(np.array([[[1.0, 2.0], [np.nan, 4.0]]], dtype=np.float32))
        x.start_grad()
        routes = jt.array(np.array([[0, -1]], dtype=np.int32))
        gx = jt.grad(jt.nn.moe_sum(x, topk_ids=routes).sum(), [x])[0].numpy()
        np.testing.assert_allclose(gx, [[[1.0, 1.0], [0.0, 0.0]]])

        src = jt.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        src.start_grad()
        gs = jt.grad(jt.nn.moe_shuffle_rows(src, jt.array([1, -1, 1]).int32()).sum(), [src])[0].numpy()
        np.testing.assert_allclose(gs, [[0.0, 0.0], [2.0, 2.0]])

        p = jt.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        w = jt.array(np.array([[0.25, 0.75]], dtype=np.float32))
        p.start_grad()
        w.start_grad()
        gp, gw = jt.grad(jt.nn.moe_unpermute(p, w, jt.array([1, 0]).int32()).sum(), [p, w])
        np.testing.assert_allclose(gp.numpy(), [[0.75, 0.75], [0.25, 0.25]])
        np.testing.assert_allclose(gw.numpy(), [[7.0, 3.0]])

        # Out-of-range unpermute slot with NaN src/weight produces finite zero gradients
        p_nan = jt.array(np.array([[np.nan, np.nan], [3.0, 4.0]], dtype=np.float32))
        w_nan = jt.array(np.array([[2.0, np.nan]], dtype=np.float32))
        p_nan.start_grad()
        w_nan.start_grad()
        y_nan = jt.nn.moe_unpermute(p_nan, w_nan, jt.array([1, -1]).int32())
        np.testing.assert_allclose(y_nan.numpy(), [[6.0, 8.0]], atol=1e-6)
        gp_nan, gw_nan = jt.grad(y_nan.sum(), [p_nan, w_nan])
        np.testing.assert_allclose(gp_nan.numpy(), [[0.0, 0.0], [2.0, 2.0]], atol=1e-6)
        np.testing.assert_allclose(gw_nan.numpy(), [[7.0, 0.0]], atol=1e-6)

        # Empty-input autograd preserves explicit zero gradients even with missing_grad_error=1
        with jt.flag_scope(missing_grad_error=1):
            src_e = jt.zeros((0, 4), "float32").start_grad()
            g_se = jt.grad(jt.nn.moe_shuffle_rows(src_e, jt.zeros((2,), "int32")).sum(), [src_e])[0]
            self.assertEqual(tuple(g_se.shape), (0, 4))
            p_e = jt.zeros((0, 4), "float32").start_grad()
            w_e = jt.zeros((0, 2), "float32").start_grad()
            g_pe, g_we = jt.grad(
                jt.nn.moe_unpermute(p_e, w_e, jt.zeros((0,), "int32")).sum(), [p_e, w_e]
            )
            self.assertEqual((tuple(g_pe.shape), tuple(g_we.shape)), ((0, 4), (0, 2)))

        # Empty expert_map in moe_sum produces all zeros cleanly
        x_em = jt.ones((2, 2, 4), "float32")
        r_em = jt.zeros((2, 2), "int32")
        np.testing.assert_array_equal(
            jt.nn.moe_sum(x_em, topk_ids=r_em, expert_map=jt.empty((0,), "int32")).numpy(),
            np.zeros((2, 4), dtype=np.float32),
        )

        # Validation refusals
        with self.assertRaises(ValueError):
            jt.nn.moe_sum(jt.zeros((2, 4), "float32"))
        with self.assertRaises(ValueError):
            jt.nn.moe_shuffle_rows(jt.zeros((2, 4), "int32"), jt.zeros((2,), "int32"))
        with self.assertRaises(ValueError):
            jt.nn.moe_unpermute(jt.zeros((4, 8), "float32"), jt.zeros((2, 2), "float16"), jt.zeros((4,), "int32"))
        with self.assertRaises(ValueError):
            jt.nn.moe_align_block_size(jt.zeros((2, 2), "int32"), 0, 8)
        with self.assertRaises(ValueError):
            jt.nn.moe_align_block_size(jt.zeros((2, 2), "int32"), 4, 0)

    def test_portable_amp_fp32_accumulation_and_validation_edges(self):
        # Portable moe_sum & moe_unpermute must keep FP32 accumulation even under AMP
        # (e.g., [32768, 32768, -32768] overflows FP16 if intermediate adds downcast).
        amp_modes = [jt.amp_flags.prefer16]
        if hasattr(jt.amp_flags, "prefer_bfloat16"):
            amp_modes.append(jt.amp_flags.prefer_bfloat16)
        devices = [0, 1] if jt.has_cuda else [0]
        for use_cuda in devices:
            for amp_mode in amp_modes:
                with jt.flag_scope(use_cuda=use_cuda, amp_reg=amp_mode):
                    x_np = np.array([[[32768.0, 1.0], [32768.0, 2.0], [-32768.0, 3.0]]], dtype=np.float16)
                    x = jt.array(x_np).start_grad()
                    y = jt.nn.moe_sum(x)
                    np.testing.assert_allclose(y.float32().numpy(), [[32768.0, 6.0]], rtol=0, atol=0)
                    gx = jt.grad(y.float32().sum(), [x])[0].float32().numpy()
                    np.testing.assert_allclose(gx, np.ones_like(x_np, dtype=np.float32), rtol=0, atol=0)

                    p_np = np.array([[32768.0, 1.0], [32768.0, 2.0], [-32768.0, 3.0]], dtype=np.float16)
                    p = jt.array(p_np).start_grad()
                    w = jt.array(np.array([[1.0, 1.0, 1.0]], dtype=np.float32)).start_grad()
                    inv = jt.array(np.array([[0, 1, 2]], dtype=np.int32))
                    u = jt.nn.moe_unpermute(p, w, inv)
                    np.testing.assert_allclose(u.float32().numpy(), [[32768.0, 6.0]], rtol=0, atol=0)
                    gp, gw = jt.grad(u.float32().sum(), [p, w])
                    self.assertTrue(np.isfinite(gp.float32().numpy()).all())
                    self.assertTrue(np.isfinite(gw.float32().numpy()).all())

        # moe_sum rejects expert_map without topk_ids
        with self.assertRaises(ValueError):
            jt.nn.moe_sum(jt.ones((2, 2, 4), "float32"), expert_map=jt.array([0, 1]).int32())

        # moe_align_block_size rejects num_experts outside int32 range without allocating offsets
        r_overflow = jt.array(np.array([[2 ** 31]], dtype=np.int64)).int64()
        with self.assertRaises(ValueError):
            jt.nn.moe_align_block_size(r_overflow, 2 ** 31 + 1, 1)

        # Valid huge int32 num_experts with block_size=1 completes cleanly via sparse portable path
        r_edge = jt.array(np.array([[2 ** 31 - 2, 3]], dtype=np.int64)).int64()
        s_edge, e_edge, t_edge = jt.nn.moe_align_block_size(r_edge, 2 ** 31 - 1, 1)
        self.assertEqual(int(t_edge.numpy()[0]), 2)
        np.testing.assert_array_equal(s_edge.numpy(), np.array([1, 0], dtype=np.int32))
        np.testing.assert_array_equal(e_edge.numpy(), np.array([3, 2 ** 31 - 2], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
