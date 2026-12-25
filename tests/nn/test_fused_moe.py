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


if __name__ == "__main__":
    unittest.main()
