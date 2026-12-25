"""CUDA cached GQA regression against an independent dense FP32 reference."""
import unittest

import numpy as np

import jittor as jt


def _weights(rng):
    def dense(rows, cols):
        return (rng.standard_normal((rows, cols), dtype=np.float32)
                * (0.5 / np.sqrt(cols))).astype(np.float16)

    def vector(n):
        return (rng.standard_normal(n) * 0.02).astype(np.float16)

    return [vector(896) + 1, dense(896, 896), vector(896),
            dense(128, 896), vector(128), dense(128, 896), vector(128),
            dense(896, 896), vector(896) + 1,
            dense(4864, 896), dense(4864, 896), dense(896, 4864)]


def _reference(w, hidden, cosine, sine, pk, pv):
    half = np.float16
    f = np.float32
    x = hidden.ravel()

    def norm(v, scale):
        a = v.astype(f)
        return half(half(a / np.sqrt(np.mean(a * a) + 1e-6)) * scale)

    def rot(a):
        split = np.concatenate((-a[:, 32:], a[:, :32]), axis=1)
        return half(a * cosine.ravel() + split * sine.ravel())

    z = norm(x, w[0]).astype(f)
    q, k, v = [half(w[i].astype(f) @ z + w[i + 1]).reshape(-1, 64)
               for i in (1, 3, 5)]
    keys = np.concatenate((pk, rot(k)[None, :, None, :]), axis=2)
    vals = np.concatenate((pv, v[None, :, None, :]), axis=2)
    scores = np.einsum("hd,hld->hl", rot(q).astype(f),
                       keys[0].repeat(7, axis=0).astype(f))
    scores = half(half(scores) / 8).astype(f)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = half(exp / exp.sum(axis=1, keepdims=True))
    ctx = np.einsum("hl,hld->hd", probs.astype(f),
                    vals[0].repeat(7, axis=0).astype(f))
    residual = x + half(w[7].astype(f) @ half(ctx).ravel())
    t = norm(residual, w[8]).astype(f)
    gate = half(w[9].astype(f) @ t).astype(f)
    up = half(w[10].astype(f) @ t)
    mlp = half(gate / (1 + np.exp(-gate))) * up
    out = residual + half(w[11].astype(f) @ mlp)
    return out.reshape(hidden.shape), keys, vals


@unittest.skipUnless(jt.compiler.has_cuda, "requires CUDA")
class TestCachedGQA896(unittest.TestCase):
    def test_cached_positions_and_fp16_output(self):
        rng = np.random.default_rng(825)
        weights = _weights(rng)
        angles = np.linspace(0.0, 2.0, 32).astype(np.float32)
        angles = np.tile(angles, 2).reshape(1, 1, 64)
        cos = np.cos(angles).astype(np.float16)
        sin = np.sin(angles).astype(np.float16)
        x = rng.normal(size=(1, 1, 896)).astype(np.float16)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            plan = jt.nn.prepare_cached_gqa_896([jt.array(a) for a in weights])
            before = jt.core.backend_fallback_count()
            for length in (1, 258, 1279):
                with self.subTest(length=length):
                    past = [rng.normal(size=(1, 2, length, 64)).astype(np.float16)
                            for _ in range(2)]
                    inputs = [jt.array(a) for a in (x, cos, sin, *past)]
                    result = plan(*inputs)
                    expected = _reference(weights, x, cos, sin, *past)
                    for tensor, reference in zip(result, expected, strict=True):
                        self.assertEqual(tensor.device, "cuda:0")
                        tensor.sync()
                        self.assertEqual(tensor.location(), "device")
                        actual = tensor.numpy()
                        self.assertEqual(actual.dtype, np.float16)
                        self.assertTrue(np.isfinite(actual).all())
                        np.testing.assert_allclose(actual, reference, atol=0.003, rtol=0.003)
                    for old, current, original in zip(inputs[3:], result[1:], past, strict=True):
                        np.testing.assert_array_equal(old.numpy(), original)
                        np.testing.assert_array_equal(current.numpy()[:, :, :-1], original)
            self.assertEqual(jt.core.backend_fallback_count(), before)
            with self.assertRaisesRegex(ValueError, "cached length"):
                plan(*inputs[:3], result[1], result[2])
            with self.assertRaisesRegex(ValueError, "FP16"):
                plan(inputs[0].float32(), *inputs[1:])
