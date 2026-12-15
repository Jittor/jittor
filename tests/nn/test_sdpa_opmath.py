"""Low-precision attention rounds at its public output and gradient boundary."""
import importlib
import os
import unittest

import numpy as np

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

from _helpers.sdpa_reference import reference as _reference

attention = importlib.import_module("jittor.nn.functional.attention")


def _round_reference(value, dtype):
    if dtype == "float16":
        return value.astype(np.float16).astype(np.float64)
    bits = value.astype(np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


class TestAttentionOpmath(unittest.TestCase):
    def test_balanced_fp32_scale_avoids_intermediate_overflow(self):
        device = os.environ.get("JITTOR_TEST_DEVICE", "cpu")
        with jt.flag_scope(use_cuda=int(device == "cuda"), amp_reg=0), forbid_backend_fallbacks():
            for scale, expected in ((1e20, 2.), (-1e20, 1.)):
                with self.subTest(scale=scale):
                    tensors = [jt.array(value).float32() for value in (
                        [[[[1e20]]]], [[[[1e-20], [2e-20]]]], [[[[1.], [2.]]]])]
                    output = attention._MemoryEfficientAttention.apply(
                        *tensors, None, False, scale)
                    gradients = jt.grad(output.sum(), tensors)
                    wanted = (np.array([[[[expected]]]]), np.zeros((1, 1, 1, 1)),
                              np.zeros((1, 1, 2, 1)),
                              np.array([[[[0.], [1.]]]]) if scale > 0 else
                              np.array([[[[1.], [0.]]]]))
                    for actual, reference in zip([output, *gradients], wanted):
                        actual.sync()
                        self.assertEqual(actual.location(), "device" if device == "cuda" else "cpu")
                        np.testing.assert_array_equal(actual.numpy(), reference)
                    with jt.no_grad():
                        inference = attention._composite(
                            *tensors, None, 0., False, scale, "float32")
                        np.testing.assert_array_equal(inference.numpy(), wanted[0])

    def _check(self, dtype, training, amp_reg=0, head_dim=8, public=False):
        device = os.environ.get("JITTOR_TEST_DEVICE", "cpu")
        self.assertIn(device, ("cpu", "cuda"))
        rng = np.random.RandomState(7)
        arrays = [rng.randn(1, 4, 2, head_dim).astype("float32") for _ in range(3)]
        cotangent = rng.uniform(.2, 1.1, arrays[0].shape).astype("float32")
        masks = (None, np.array([[True, False], [False, False]]),
                 np.array([[0., -.3], [.2, -.1]], dtype="float32"))
        with jt.flag_scope(use_cuda=int(device == "cuda"), amp_reg=0), forbid_backend_fallbacks():
            for mask in masks:
                with self.subTest(dtype=dtype, training=training, mask=str(mask)):
                    tensors = [jt.array(value).cast(dtype) for value in arrays]
                    quantized = [value.float32().numpy().copy() for value in tensors]
                    expected = _reference(*quantized, mask, False, _round_reference(cotangent, dtype))
                    native_mask = None if mask is None else jt.array(mask).stop_grad()
                    scale = head_dim ** -.5
                    attention.LAST_FUSED_KERNEL[0] = None
                    if training:
                        with jt.flag_scope(amp_reg=amp_reg):
                            output = (attention.scaled_dot_product_attention(
                                *tensors, attn_mask=native_mask, scale=scale) if public else
                                attention._MemoryEfficientAttention.apply(
                                    *tensors, native_mask, False, scale))
                            self.assertEqual(jt.flags.amp_reg, amp_reg)
                        loss = (output.float32() * jt.array(cotangent)).sum()
                        with jt.flag_scope(amp_reg=amp_reg):
                            gradients = jt.grad(loss, tensors)
                            self.assertEqual(jt.flags.amp_reg, amp_reg)
                        actual = [output, *gradients]
                    else:
                        with jt.no_grad(), jt.flag_scope(amp_reg=amp_reg):
                            output = (attention.scaled_dot_product_attention(
                                *tensors, attn_mask=native_mask, scale=scale) if public else
                                attention._composite(
                                    *tensors, native_mask, 0., False, scale, dtype))
                            self.assertEqual(jt.flags.amp_reg, amp_reg)
                        actual = [output]
                    if public:
                        self.assertIsNone(attention.LAST_FUSED_KERNEL[0])
                    for index, (value, reference) in enumerate(zip(actual, expected)):
                        reference = _round_reference(reference, dtype)
                        self.assertEqual(str(value.dtype), dtype)
                        value.sync()
                        self.assertEqual(value.location(), "device" if device == "cuda" else "cpu")
                        observed = value.float32().numpy()
                        self.assertTrue(np.isfinite(observed).all())
                        scale = max(1e-8, float(np.max(np.abs(reference))))
                        error = float(np.max(np.abs(observed - reference))) / scale
                        # Same frozen forward/backward budgets as ecosystem
                        # attention, including the necessary final dtype cast.
                        self.assertLessEqual(error, .002 if index == 0 else .01)

    def test_gqa_math_rounds_after_shared_kv_gradient_reduction(self):
        device = os.environ.get("JITTOR_TEST_DEVICE", "cpu")
        rng = np.random.default_rng(198928)
        arrays = [rng.normal(0, 0.7, (1, heads, 5, 8)).astype("float32")
                  for heads in (14, 2, 2)]
        cotangent = rng.normal(0, 0.5, arrays[0].shape).astype("float32")

        def run(dtype, promote):
            inputs = [jt.array(array).cast(dtype) for array in arrays]
            operands = [value.float32() for value in inputs] if promote else inputs
            out = attention._scaled_dot_product_attention(
                *operands, enable_gqa=True, is_causal=True, use_fused=False).cast(dtype)
            gradients = jt.grad((out.float32() * jt.array(cotangent)).sum(), inputs)
            return (out, *gradients)

        with jt.flag_scope(use_cuda=int(device == "cuda"), amp_reg=0), forbid_backend_fallbacks():
            for dtype in ("bfloat16", "float16"):
                with self.subTest(dtype=dtype):
                    actual = run(dtype, False)
                    expected = run(dtype, True)
                    for value, target in zip(actual, expected):
                        self.assertEqual(str(value.dtype), dtype)
                        value.sync()
                        self.assertEqual(value.location(), "device" if device == "cuda" else "cpu")
                        np.testing.assert_array_equal(value.float32().numpy(), target.float32().numpy())

    def test_bfloat16_training(self):
        self._check("bfloat16", True)

    def test_float16_training(self):
        self._check("float16", True)

    def test_bfloat16_inference(self):
        self._check("bfloat16", False)

    def test_float16_inference(self):
        self._check("float16", False)

    def test_low_precision_opmath_is_preserved_inside_autocast(self):
        self._check("bfloat16", True, jt.amp_flags.prefer_bfloat16)
        self._check("float16", False, jt.amp_flags.prefer16)

    def test_small_bfloat16_heads_use_the_public_opmath_path(self):
        for head_dim in (8, 16, 24):
            for training in (False, True):
                self._check("bfloat16", training, head_dim=head_dim, public=True)

    def test_reduced_precision_opt_in_keeps_cpu_opmath(self):
        rng = np.random.RandomState(19)
        arrays = [rng.randn(1, 2, 3, 8).astype("float32") for _ in range(3)]
        cotangent = rng.uniform(.2, 1.1, arrays[0].shape).astype("float32")
        with jt.flag_scope(use_cuda=0, amp_reg=0), forbid_backend_fallbacks():
            tensors = [jt.array(value).bfloat16() for value in arrays]
            expected = _reference(*(value.float32().numpy() for value in tensors),
                                  None, False, _round_reference(cotangent, "bfloat16"))
            attention.LAST_FUSED_KERNEL[0] = None
            output = attention.scaled_dot_product_attention(
                *tensors, allow_reduced_precision=True)
            gradients = jt.grad((output.float32() * jt.array(cotangent)).sum(), tensors)
            self.assertIsNone(attention.LAST_FUSED_KERNEL[0])
            for index, (value, reference) in enumerate(zip([output, *gradients], expected)):
                value.sync()
                self.assertEqual(value.location(), "cpu")
                self.assertEqual(str(value.dtype), "bfloat16")
                reference = _round_reference(reference, "bfloat16")
                error = np.max(abs(value.float32().numpy() - reference))
                error /= max(1e-8, float(np.max(abs(reference))))
                self.assertLessEqual(error, .002 if index == 0 else .01)

    def test_reduced_precision_request_requires_a_bool(self):
        with jt.flag_scope(use_cuda=0):
            q = jt.ones((1, 1, 2, 8), dtype="bfloat16")
            for invalid in (None, 1, "backend"):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(TypeError, "must be bool"):
                    attention.scaled_dot_product_attention(q, q, q, allow_reduced_precision=invalid)

    def test_float64_first_and_second_derivatives(self):
        rng = np.random.RandomState(19)
        # Exactly representable scale isolates attention precision from the
        # separately tracked Python-scalar narrowing limitation.
        arrays = [rng.randn(1, 1, 2, 4) for _ in range(3)]
        cotangent, direction = rng.randn(2, 1, 1, 2, 4)
        with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0), forbid_backend_fallbacks():
            tensors = [jt.array(value, dtype="float64") for value in arrays]
            output = attention._MemoryEfficientAttention.apply(*tensors, None, False, .5)
            gradients = jt.grad((output * jt.array(cotangent, dtype="float64")).sum(), tensors)
            expected = _reference(*arrays, None, False, cotangent)
            for actual, reference in zip([output, *gradients], expected):
                self.assertEqual(str(actual.dtype), "float64")
                np.testing.assert_allclose(actual.numpy(), reference, atol=1e-12, rtol=1e-12)
            second = jt.grad((gradients[0] * jt.array(direction, dtype="float64")).sum(), tensors)
            epsilon = 1e-4
            plus = _reference(arrays[0] + epsilon * direction, *arrays[1:], None, False, cotangent)[1:]
            minus = _reference(arrays[0] - epsilon * direction, *arrays[1:], None, False, cotangent)[1:]
            for actual, high, low in zip(second, plus, minus):
                np.testing.assert_allclose(actual.numpy(), (high - low) / (2 * epsilon),
                                           atol=2e-8, rtol=2e-6)

    def test_rebinding_inputs_and_reusing_an_instance_retains_each_forward(self):
        rng = np.random.RandomState(23)
        arrays = [rng.randn(1, 1, 2, 4) for _ in range(3)]
        cotangent = rng.randn(1, 1, 2, 4)
        expected = _reference(*arrays, None, False, cotangent)
        with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0), forbid_backend_fallbacks():
            for index in range(3):
                with self.subTest(rebound_input=index):
                    leaves = [jt.array(value, dtype="float64") for value in arrays]
                    tensors = [leaf * 1. for leaf in leaves]
                    instance = attention._MemoryEfficientAttention()
                    output = instance(*tensors, None, False, .5)
                    output.sync()
                    tensors[index].assign(tensors[index] + .3)
                    tensors[index].sync()
                    instance(*(tensor + .7 for tensor in tensors), None, False, .5).sync()
                    gradients = jt.grad((output * jt.array(cotangent, dtype="float64")).sum(), leaves)
                    for actual, reference in zip([output, *gradients], expected):
                        np.testing.assert_allclose(actual.numpy(), reference, atol=1e-12, rtol=1e-12)


class TestCausalMaskRecognition(unittest.TestCase):
    """A mask that says exactly what ``is_causal`` says runs as ``is_causal``.

    Transformers hands every layer a boolean causal mask; a fused kernel reads
    ``is_causal`` as one engine call and a mask as a score-sized bias. The
    rewrite is only allowed when the content is literally ``tril(ones)``, so
    these two cases pin both sides of that condition.
    """

    def test_an_exact_causal_mask_and_is_causal_are_the_same_call(self):
        rng = np.random.RandomState(31)
        q, k, v = (rng.randn(1, 2, 16, 8).astype("float32") for _ in range(3))
        dout = rng.randn(1, 2, 16, 8).astype("float32")
        keep = np.tril(np.ones((16, 16), dtype=bool))
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            jq, jk, jv = (jt.array(t) for t in (q, k, v))
            masked = attention.scaled_dot_product_attention(
                jq, jk, jv, attn_mask=jt.array(keep)[None, None])
            causal = attention.scaled_dot_product_attention(jq, jk, jv, is_causal=True)
            np.testing.assert_array_equal(masked.numpy(), causal.numpy())
            left = jt.grad((masked * jt.array(dout)).sum(), [jq, jk, jv])
            right = jt.grad((causal * jt.array(dout)).sum(), [jq, jk, jv])
            for actual, reference in zip(left, right):
                np.testing.assert_array_equal(actual.numpy(), reference.numpy())

    def test_a_mask_that_differs_from_causal_keeps_its_own_meaning(self):
        rng = np.random.RandomState(32)
        q, k, v = (rng.randn(1, 2, 16, 8).astype("float32") for _ in range(3))
        dout = rng.randn(1, 2, 16, 8).astype("float32")
        keep = np.tril(np.ones((16, 16), dtype=bool))
        keep[9, 4] = False
        expected = _reference(q, k, v, keep, False, dout)[0]
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            jq, jk, jv = (jt.array(t) for t in (q, k, v))
            actual = attention.scaled_dot_product_attention(
                jq, jk, jv, attn_mask=jt.array(keep)[None, None]).numpy()
            causal = attention.scaled_dot_product_attention(
                jq, jk, jv, is_causal=True).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(float(np.abs(actual - causal).max()), 1e-5)

    def test_a_per_batch_causal_mask_is_recognised_when_every_block_matches(self):
        rng = np.random.RandomState(33)
        q, k, v = (rng.randn(2, 2, 16, 8).astype("float32") for _ in range(3))
        keep = np.broadcast_to(np.tril(np.ones((16, 16), dtype=bool)), (2, 1, 16, 16))
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            jq, jk, jv = (jt.array(t) for t in (q, k, v))
            masked = attention.scaled_dot_product_attention(
                jq, jk, jv, attn_mask=jt.array(keep))
            causal = attention.scaled_dot_product_attention(jq, jk, jv, is_causal=True)
            np.testing.assert_array_equal(masked.numpy(), causal.numpy())

    def test_a_per_batch_mask_with_one_different_block_keeps_its_meaning(self):
        rng = np.random.RandomState(34)
        q, k, v = (rng.randn(2, 2, 16, 8).astype("float32") for _ in range(3))
        dout = rng.randn(2, 2, 16, 8).astype("float32")
        keep = np.broadcast_to(
            np.tril(np.ones((16, 16), dtype=bool)), (2, 1, 16, 16)).copy()
        keep[1, 0, 9, 4] = False
        expected = _reference(q, k, v, keep, False, dout)[0]
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            jq, jk, jv = (jt.array(t) for t in (q, k, v))
            actual = attention.scaled_dot_product_attention(
                jq, jk, jv, attn_mask=jt.array(keep)).numpy()
            causal = attention.scaled_dot_product_attention(
                jq, jk, jv, is_causal=True).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(float(np.abs(actual - causal).max()), 1e-6)

    def test_ascend_keeps_the_mask_because_the_verdict_reads_back(self):
        # The 910B3 measurement behind `causal_mask_rewrite`: the verdict's
        # host read defeats auto_graph_replay there (35.5 -> 84 ms a prefill)
        # for a 4.5 ms device win, so the backend is excluded by name.
        from types import SimpleNamespace

        rng = np.random.RandomState(35)
        q, k, v = (rng.randn(1, 2, 16, 8).astype("float32") for _ in range(3))
        keep = np.tril(np.ones((16, 16), dtype=bool))
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            jq, jk = (jt.array(t) for t in (q, k))
            mask = jt.array(keep)[None, None]
            self.assertTrue(attention.causal_mask_rewrite(jq, jk, mask, False))
            original = attention.dispatch_context
            attention.dispatch_context = lambda: SimpleNamespace(backend="acl")
            try:
                self.assertFalse(attention.causal_mask_rewrite(jq, jk, mask, False))
            finally:
                attention.dispatch_context = original
