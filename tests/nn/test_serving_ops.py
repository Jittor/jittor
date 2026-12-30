"""Public serving primitives: fused CUDA path == portable fallback == reference."""

import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

import jittor as jt
import jittor.nn.serving_ops as serving_ops
from jittor._runtime.dispatch import dispatch_context, override_kernel


def _rope_cache(max_pos, rotary_dim, dtype="float32"):
    inv = 1.0 / (10000 ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    angles = np.arange(max_pos)[:, None] * inv[None, :]
    return np.concatenate([np.cos(angles), np.sin(angles)], -1).astype(dtype)


class TestSiluAndMul(unittest.TestCase):
    def test_acl_miss_keeps_cuda_backend_reachable(self):
        marker = object()
        with override_kernel(
            "nn.silu_and_mul", dispatch_context().backend, lambda value: None,
        ):
            with mock.patch.object(
                serving_ops, "_silu_and_mul_cuda", return_value=marker
            ) as cuda_backend:
                self.assertIs(serving_ops.silu_and_mul(object()), marker)
                cuda_backend.assert_called_once()

    def test_matches_the_gate_times_value_reference(self):
        raw = np.random.randn(9, 24).astype("float32")
        x = jt.array(raw)
        gate, value = raw[:, :12], raw[:, 12:]
        expected = gate / (1.0 + np.exp(-gate)) * value
        np.testing.assert_allclose(
            jt.nn.silu_and_mul(x).numpy(), expected, rtol=1e-5, atol=1e-5)

    def test_keeps_every_leading_axis(self):
        x = jt.array(np.random.randn(2, 5, 8).astype("float32"))
        self.assertEqual(tuple(jt.nn.silu_and_mul(x).shape), (2, 5, 4))


class TestRmsNorm(unittest.TestCase):
    def test_replaced_placement_query_is_observed(self):
        x, weight = jt.ones((2, 4)), jt.ones(4)
        backend = dispatch_context(x, weight).backend
        result = jt.ones((2, 4))
        context_query = mock.Mock(return_value=SimpleNamespace(backend=backend))
        with mock.patch.object(serving_ops, "dispatch_context", context_query), \
                override_kernel("nn.rms_norm.inference", backend,
                                lambda *args: result):
            self.assertIs(jt.nn.rms_norm(x, weight), result)
        context_query.assert_called_once_with(x, weight)

    @unittest.skipIf(not jt.compiler.has_cuda, "CUDA is required")
    def test_cuda_result_uses_device_storage(self):
        raw = np.array([[0.5, 1., -2., 3.]], dtype="float32")
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            result = jt.nn.rms_norm(jt.array(raw), jt.ones(4), 1e-6)
            result.sync()
            self.assertEqual(result.location(), "device")
            expected = raw / np.sqrt((raw*raw).mean(-1, keepdims=True) + 1e-6)
            np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_live_registered_provider_is_called_once(self):
        x = jt.array([[1., 2., 3., 4.]])
        weight = jt.ones(4)
        backend = dispatch_context(x, weight).backend
        calls = []
        for scale in (2., 3.):
            result = x * scale

            def provider(value, gamma, epsilon):
                self.assertIs(value, x)
                self.assertIs(gamma, weight)
                self.assertEqual(epsilon, 1e-6)
                calls.append(scale)
                return result

            with override_kernel("nn.rms_norm.inference", backend, provider):
                self.assertIs(jt.nn.rms_norm(x, weight, 1e-6), result)
                np.testing.assert_array_equal(result.numpy(), [[scale, 2*scale, 3*scale, 4*scale]])
        self.assertEqual(calls, [2., 3.])
        np.testing.assert_array_equal(x.numpy(), [[1., 2., 3., 4.]])

    def test_ineligible_registered_provider_keeps_portable_fallback(self):
        raw = np.array([[1., 2., 3., 4.]], dtype="float32")
        x, weight = jt.array(raw), jt.ones(4)
        backend = dispatch_context(x, weight).backend

        def unavailable(*args):
            raise AssertionError("an ineligible provider must not execute")

        with override_kernel("nn.rms_norm.inference", backend, unavailable,
                             supports=lambda *args: False):
            result = jt.nn.rms_norm(x, weight, 1e-6)
            expected = raw / np.sqrt((raw*raw).mean(-1, keepdims=True) + 1e-6)
            np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_registered_provider_errors_are_not_hidden(self):
        x, weight = jt.ones((2, 4)), jt.ones(4)
        backend = dispatch_context(x, weight).backend

        def failing(*args):
            raise RuntimeError("RMS provider failure")

        with override_kernel("nn.rms_norm.inference", backend, failing):
            with self.assertRaisesRegex(RuntimeError, "RMS provider failure"):
                jt.nn.rms_norm(x, weight, 1e-6)

    def test_dual_rms_norm_matches_independent_calls(self):
        rng = np.random.RandomState(20260902)
        first = jt.array(rng.randn(2, 3, 8).astype("float32"))
        second = jt.array(rng.randn(2, 2, 8).astype("float32"))
        first_weight = jt.array((rng.rand(8) + 0.5).astype("float32"))
        second_weight = jt.array((rng.rand(8) + 0.5).astype("float32"))
        actual_first, actual_second = jt.nn.dual_rms_norm(
            first, second, first_weight, second_weight, 1e-6)
        expected_first = jt.nn.rms_norm(first, first_weight, 1e-6)
        expected_second = jt.nn.rms_norm(second, second_weight, 1e-6)
        np.testing.assert_allclose(
            actual_first.numpy(), expected_first.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            actual_second.numpy(), expected_second.numpy(), rtol=1e-6, atol=1e-6)

    def test_normalises_over_the_last_axis_and_scales(self):
        raw = np.random.randn(6, 16).astype("float32")
        weight = (np.random.rand(16) + 0.5).astype("float32")
        expected = raw / np.sqrt((raw ** 2).mean(-1, keepdims=True) + 1e-6) * weight
        got = jt.nn.rms_norm(jt.array(raw), jt.array(weight), 1e-6).numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_fused_add_returns_the_sum_as_the_new_residual(self):
        hidden = np.random.randn(5, 12).astype("float32")
        residual = np.random.randn(5, 12).astype("float32")
        weight = (np.random.rand(12) + 0.5).astype("float32")
        total = hidden + residual
        expected = total / np.sqrt((total ** 2).mean(-1, keepdims=True) + 1e-6) * weight
        normed, carried = jt.nn.fused_add_rms_norm(
            jt.array(hidden), jt.array(residual), jt.array(weight), 1e-6)
        np.testing.assert_allclose(normed.numpy(), expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(carried.numpy(), total, rtol=1e-5, atol=1e-5)

    def test_rms_norm_can_round_after_weight_in_bfloat16(self):
        def bf16(values):
            rounded = np.asarray(values, dtype=np.float32).copy()
            bits = rounded.view(np.uint32)
            bits[:] = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
            return rounded

        rng = np.random.default_rng(804)
        raw = bf16(rng.normal(size=(4, 128)))
        residual = bf16(rng.normal(size=raw.shape))
        weight = bf16(rng.normal(size=(raw.shape[-1],)))
        total = bf16(raw + residual)

        def normalize(values):
            return values / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + 1e-6)

        expect = bf16(normalize(raw) * weight)
        expect_fused = bf16(normalize(total) * weight)
        self.assertTrue(np.any(expect != bf16(bf16(normalize(raw)) * weight)))
        for use_cuda in (0, 1) if jt.has_cuda else (0,):
            with self.subTest(cuda=use_cuda), jt.flag_scope(use_cuda=use_cuda), jt.no_grad():
                x, r, w = (jt.array(array).bfloat16() for array in (raw, residual, weight))
                actual = jt.nn.rms_norm(x, w, round_before_weight=False)
                fused, carried = jt.nn.fused_add_rms_norm(x, r, w, round_before_weight=False)
                jt.sync([actual, fused, carried], True, False)
                if use_cuda:
                    self.assertTrue(all(var.location() == "device"
                                        for var in (actual, fused, carried)))
                for value, reference in ((actual, expect), (fused, expect_fused), (carried, total)):
                    self.assertEqual(str(value.dtype).split(".")[-1], "bfloat16")
                    np.testing.assert_array_equal(value.float32().numpy(), reference)


    @unittest.skipUnless(jt.has_cuda, "requires real CUDA")
    def test_bfloat16_single_round_wide_rows_with_float32_weight(self):
        # Exercise a partially filled block and an unrounded float32 weight.
        hidden = np.tile(np.array([0.25, 0.5, -1.0, 2.0], dtype=np.float32), (9, 1024))
        weight = np.linspace(0.8, 1.2, hidden.shape[1], dtype=np.float32)
        normal = hidden / np.sqrt(np.mean(hidden * hidden, axis=-1, keepdims=True) + 1e-6)
        expected = (normal * weight).copy()
        bits = expected.view(np.uint32)
        bits[:] = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        with jt.flag_scope(use_cuda=1, backend_fallback="error"), jt.no_grad():
            value = jt.array(hidden).bfloat16()
            normalized = jt.nn.rms_norm(value, jt.array(weight), round_before_weight=False)
            normalized.sync(True, False)
            self.assertEqual(normalized.location(), "device")
            self.assertEqual(str(normalized.dtype).split(".")[-1], "bfloat16")
            np.testing.assert_array_equal(normalized.float32().numpy(), expected)

    @unittest.skipUnless(jt.has_cuda, "requires real CUDA")
    def test_bfloat16_wide_residual_norm_rounds_after_scaling(self):
        data = np.tile(np.array([0.25, -0.5, 1.0, 2.0], dtype=np.float32), (9, 1024))
        residual = np.float32(0.125)
        weight = np.float32(0.0625)
        total = data + residual
        expected = total / np.sqrt(np.mean(total * total, axis=-1, keepdims=True) + 1e-6)
        expected *= 1.0 + weight
        bits = expected.view(np.uint32)
        bits[:] = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        with jt.flag_scope(use_cuda=1, backend_fallback="error"), jt.no_grad():
            value = jt.array(data).bfloat16()
            carried = jt.full(value.shape, float(residual), dtype=jt.bfloat16)
            gamma = jt.full((data.shape[1],), float(weight), dtype=jt.bfloat16)
            result, residual_sum = jt.nn.fused_add_rms_norm(
                value, carried, gamma, fp32_residual=True, weight_offset=1.0)
            jt.sync([result, residual_sum], True, False)
            self.assertEqual(result.location(), "device")
            self.assertEqual(residual_sum.location(), "device")
            np.testing.assert_array_equal(result.float32().numpy(), expected)
            np.testing.assert_array_equal(residual_sum.float32().numpy(), total)

    def _check_fp32_residual(self, use_cuda):
        rng = np.random.default_rng(91)
        with jt.flag_scope(use_cuda=use_cuda, backend_fallback="error"), jt.no_grad():
            value = jt.array(rng.normal(size=(4, 256)).astype("float32")).bfloat16()
            residual = jt.array(rng.normal(size=(4, 256)).astype("float32")).bfloat16()
            weight = rng.uniform(0.5, 1.5, size=256).astype("float32")
            total = value.float32().numpy() + residual.float32().numpy()
            normalized = total / np.sqrt((total**2).mean(-1, keepdims=True) + 1e-6)
            for offset in (0.0, 1.0):
                actual, carried = jt.nn.fused_add_rms_norm(
                    value, residual, jt.array(weight), 1e-6,
                    fp32_residual=True, weight_offset=offset)
                jt.sync([actual, carried], True)
                self.assertEqual(actual.location(), "device" if use_cuda else "cpu")
                self.assertEqual(carried.location(), actual.location())
                np.testing.assert_allclose(actual.float32().numpy(),
                                           normalized * (weight + offset), rtol=0.004, atol=0.001)
                np.testing.assert_array_equal(
                    carried.float32().numpy(), jt.array(total).bfloat16().float32().numpy())

    def test_fp32_residual_on_cpu(self):
        self._check_fp32_residual(0)

    @unittest.skipIf(not jt.compiler.has_cuda, "CUDA is required")
    def test_fp32_residual_on_cuda(self):
        self._check_fp32_residual(1)


class TestRotaryEmbedding(unittest.TestCase):
    def _reference(self, packed, cache, head_size, rotary_dim, tokens, is_neox):
        heads = packed.shape[-1] // head_size
        view = packed.reshape(tokens, heads, head_size).copy()
        half = rotary_dim // 2
        cos = cache[:tokens, :half][:, None, :]
        sin = cache[:tokens, half:rotary_dim][:, None, :]
        span = view[..., :rotary_dim]
        if is_neox:
            first, second = span[..., :half], span[..., half:]
            rotated = np.concatenate(
                [first * cos - second * sin, second * cos + first * sin], -1)
        else:
            first, second = span[..., 0::2], span[..., 1::2]
            rotated = np.stack(
                [first * cos - second * sin, second * cos + first * sin], -1)
            rotated = rotated.reshape(tokens, heads, rotary_dim)
        view[..., :rotary_dim] = rotated
        return view.reshape(packed.shape)

    def test_unpacked_heads_use_one_position_per_token(self):
        rng = np.random.default_rng(137)
        tokens, heads, width = 4, 3, 8
        query = rng.normal(size=(tokens, heads, width)).astype("float32")
        key = rng.normal(size=(tokens, 1, width)).astype("float32")
        ids = np.array([6, 1, 0, 3], dtype=np.int32)
        for neox, rotary_dim in ((True, width), (False, 4)):
            cache = _rope_cache(9, rotary_dim)
            x = jt.array(query).start_grad()
            q, k = jt.nn.rotary_embedding(jt.array(ids), x, jt.array(key), jt.array(cache),
                                          width, neox, rotary_dim)

            def reference(value, table):
                packed = value.reshape(tokens, -1)
                return self._reference(packed, table[ids], width, rotary_dim, tokens, neox).reshape(value.shape)

            np.testing.assert_allclose(q.numpy(), reference(query, cache), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(k.numpy(), reference(key, cache), rtol=1e-5, atol=1e-5)
            inverse = cache.copy()
            inverse[:, rotary_dim // 2:] *= -1
            grad = jt.grad(q.sum(), x)
            np.testing.assert_allclose(grad.numpy(), reference(np.ones_like(query), inverse), rtol=1e-5, atol=1e-5)

    def test_explicit_heads_inference_with_full_rotary_width(self):
        tokens, heads, width = 3, 2, 64
        query = np.arange(tokens * heads * width, dtype=np.float32).reshape(tokens, heads, width) / 128
        key = query[:, :1].copy()
        cache = _rope_cache(8, width)
        positions = jt.array(np.arange(tokens, dtype=np.int32))
        with jt.no_grad():
            q, k = jt.nn.rotary_embedding(positions, jt.array(query), jt.array(key), jt.array(cache), width)
        for value, output in ((query, q), (key, k)):
            expected = self._reference(value.reshape(tokens, -1), cache, width, width, tokens, True)
            np.testing.assert_allclose(output.numpy(), expected.reshape(value.shape), rtol=1e-5, atol=1e-5)

    def test_packed_sequence_and_no_tokens(self):
        cache = _rope_cache(8, 4)
        query = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        result, key = jt.nn.rotary_embedding(jt.array(np.arange(6, dtype=np.int32).reshape(2, 3)),
                                              jt.array(query), None, jt.array(cache), 4)
        target = self._reference(query.reshape(6, 4), cache, 4, 4, 6, True)
        np.testing.assert_allclose(result.numpy(), target.reshape(query.shape), rtol=1e-5, atol=1e-5)
        self.assertIsNone(key)
        explicit = np.arange(48, dtype=np.float32).reshape(2, 2, 3, 4)
        result, _ = jt.nn.rotary_embedding(jt.array(np.arange(4, dtype=np.int32).reshape(2, 2)),
                                           jt.array(explicit), None, jt.array(cache), 4)
        target = self._reference(explicit.reshape(4, 12), cache, 4, 4, 4, True)
        np.testing.assert_allclose(result.numpy(), target.reshape(explicit.shape), rtol=1e-5, atol=1e-5)
        result, key = jt.nn.rotary_embedding(jt.zeros((0,), dtype="int32"), jt.zeros((0, 3, 4)),
                                              None, jt.array(cache), 4)
        self.assertEqual(tuple(result.shape), (0, 3, 4))
        self.assertIsNone(key)

    def test_neox_style_rotates_the_two_halves(self):
        tokens, heads, head_size = 7, 4, 16
        cache = _rope_cache(32, head_size)
        query = np.random.randn(tokens, heads * head_size).astype("float32")
        key = np.random.randn(tokens, 2 * head_size).astype("float32")
        positions = jt.array(np.arange(tokens).astype("int32"))
        got_q, got_k = jt.nn.rotary_embedding(
            positions, jt.array(query), jt.array(key), jt.array(cache),
            head_size=head_size, is_neox=True)
        np.testing.assert_allclose(
            got_q.numpy(),
            self._reference(query, cache, head_size, head_size, tokens, True),
            rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            got_k.numpy(),
            self._reference(key, cache, head_size, head_size, tokens, True),
            rtol=1e-4, atol=1e-4)

    def test_gptj_style_rotates_interleaved_pairs(self):
        tokens, heads, head_size = 5, 2, 8
        cache = _rope_cache(16, head_size)
        query = np.random.randn(tokens, heads * head_size).astype("float32")
        positions = jt.array(np.arange(tokens).astype("int32"))
        got, none = jt.nn.rotary_embedding(
            positions, jt.array(query), None, jt.array(cache),
            head_size=head_size, is_neox=False)
        self.assertIsNone(none)
        np.testing.assert_allclose(
            got.numpy(),
            self._reference(query, cache, head_size, head_size, tokens, False),
            rtol=1e-4, atol=1e-4)

    def test_partial_rotary_leaves_the_tail_untouched(self):
        tokens, heads, head_size, rotary_dim = 4, 3, 16, 8
        cache = _rope_cache(16, rotary_dim)
        query = np.random.randn(tokens, heads * head_size).astype("float32")
        positions = jt.array(np.arange(tokens).astype("int32"))
        got, _ = jt.nn.rotary_embedding(
            positions, jt.array(query), None, jt.array(cache),
            head_size=head_size, is_neox=True, rotary_dim=rotary_dim)
        np.testing.assert_allclose(
            got.numpy(),
            self._reference(query, cache, head_size, rotary_dim, tokens, True),
            rtol=1e-4, atol=1e-4)


class TestQkRmsNormRotary(unittest.TestCase):
    """The fused query/key norm-and-rotate pass a serving stack asks for.

    It has no portable fallback -- unpacking heads is the caller's layout -- so
    what the public entry point owes the caller is an honest answer about
    whether a backend has one, and delegation with the arguments unchanged.
    """

    def _with_hook(self, hook):
        scope = override_kernel(
            "nn.grouped_qk_rms_norm_rotary", dispatch_context().backend, hook)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_absent_backend_is_reported_and_returns_none(self):
        self._with_hook(None)
        self.assertFalse(jt.nn.has_qk_rms_norm_rotary())
        self.assertIsNone(jt.nn.qk_rms_norm_rotary(*([None] * 10)))

    def test_present_backend_receives_every_argument_in_order(self):
        seen = []
        self._with_hook(lambda *args: seen.append(args) or ("q", "k"))
        self.assertTrue(jt.nn.has_qk_rms_norm_rotary())
        arguments = tuple(range(10))
        self.assertEqual(jt.nn.qk_rms_norm_rotary(*arguments), ("q", "k"))
        self.assertEqual(seen, [arguments])

    def test_a_backend_that_declines_these_inputs_returns_none(self):
        self._with_hook(lambda *args: None)
        self.assertTrue(jt.nn.has_qk_rms_norm_rotary())
        self.assertIsNone(jt.nn.qk_rms_norm_rotary(*([None] * 10)))

    @unittest.skipUnless(jt.has_cuda, "requires real CUDA")
    def test_cuda_qk_rms_norm_rotary_matches_dual_norm_and_rope(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        rng = np.random.default_rng(202612)
        with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
            self.assertTrue(jt.nn.has_qk_rms_norm_rotary())
            for dtype, head_dim, rot_dim, tol, kw_dtype in (
                ("bfloat16", 128, 128, 1e-2, "bfloat16"),
                ("float16", 72, 72, 3e-3, "float16"),
                ("float16", 72, 72, 3e-3, "float32"),
                ("float32", 192, 64, 1e-5, "float32"),
            ):
                with self.subTest(dtype=dtype, head_dim=head_dim, rot_dim=rot_dim, kw_dtype=kw_dtype):
                    toks, hq, hk = 5, 4, 2
                    q_np = rng.normal(size=(toks, hq * head_dim)).astype("float32")
                    k_np = rng.normal(size=(toks, hk * head_dim)).astype("float32")
                    qw_np = rng.uniform(0.5, 1.5, size=(head_dim,)).astype("float32")
                    kw_np = rng.uniform(0.5, 1.5, size=(head_dim,)).astype("float32")
                    cache_np = _rope_cache(32, rot_dim)
                    pos_np = np.array([0, 3, 7, -1, 15], dtype=np.int64)
                    with jt.no_grad():
                        q = jt.array(q_np).cast(dtype)
                        k = jt.array(k_np).cast(dtype)
                        qw = jt.array(qw_np).cast(dtype)
                        kw = jt.array(kw_np).cast(kw_dtype)
                        cache = jt.array(cache_np).cast(dtype)
                        pos = jt.array(pos_np)
                        out = jt.nn.qk_rms_norm_rotary(
                            pos, q, k, qw, kw, cache, head_dim, rot_dim, True, 1e-6)
                        self.assertIsNotNone(out)
                        q_out, k_out = out
                        q_ref, k_ref = jt.nn.dual_rms_norm(
                            q.reshape((toks, hq, head_dim)),
                            k.reshape((toks, hk, head_dim)),
                            qw, kw, 1e-6)
                        q_ref, k_ref = jt.nn.rotary_embedding(
                            pos, q_ref.reshape(q.shape), k_ref.reshape(k.shape).cast(dtype),
                            cache, head_size=head_dim, is_neox=True, rotary_dim=rot_dim)
                        jt.sync([q_out, k_out, q_ref, k_ref], True, False)
                        self.assertEqual(q_out.location(), "device")
                        self.assertEqual(k_out.location(), "device")
                        self.assertTrue(q_out.is_stop_grad() and k_out.is_stop_grad())
                        np.testing.assert_allclose(
                            q_out.float32().numpy(), q_ref.float32().numpy(),
                            rtol=tol, atol=tol)
                        np.testing.assert_allclose(
                            k_out.float32().numpy(), k_ref.float32().numpy(),
                            rtol=tol, atol=tol)
                    # Autograd request must decline the inference kernel cleanly.
                    q_grad = jt.array(q_np).cast(dtype).start_grad()
                    k_grad = jt.array(k_np).cast(dtype).stop_grad()
                    self.assertIsNone(jt.nn.qk_rms_norm_rotary(
                        jt.array(pos_np), q_grad, k_grad,
                        jt.array(qw_np).cast(dtype).stop_grad(),
                        jt.array(kw_np).cast(dtype).stop_grad(),
                        jt.array(cache_np).cast(dtype).stop_grad(),
                        head_dim, rot_dim, True, 1e-6))


class TestRmsNormWeightOffsetCuda(unittest.TestCase):
    def test_rms_norm_and_add_rms_norm_weight_offset_parity(self):
        from jittor._runtime.dispatch import select_kernel
        from jittor._runtime.fallback import forbid_backend_fallbacks

        rng = np.random.default_rng(202613)
        with self.assertRaises(ValueError):
            jt.nn.rms_norm(jt.ones((2, 8)), jt.ones(8), round_before_weight=True, weight_offset=1.0)

        modes = (0, 1) if jt.has_cuda else (0,)
        for use_cuda in modes:
            for dtype, width, offset, offset_view in (
                ("bfloat16", 128, 1.0, False),
                ("bfloat16", 2560, 1.0, False),
                ("bfloat16", 4096, 1.0, False),
                ("bfloat16", 4096, 0.25, False),
                ("float16", 65, -0.25, False),
                ("float32", 128, 1.0, True),
            ):
                with self.subTest(cuda=use_cuda, dtype=dtype, width=width,
                                  offset=offset, offset_view=offset_view):
                    raw = rng.normal(size=(3, width)).astype("float32")
                    res = rng.normal(size=(3, width)).astype("float32")
                    w_raw = rng.normal(size=(width,)).astype("float32")
                    with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                        if offset_view:
                            base = jt.array(np.concatenate(([0.0], raw.ravel())).astype("float32")).cast(dtype)
                            x = base[1:].reshape((3, width))
                        else:
                            x = jt.array(raw).cast(dtype)
                        r = jt.array(res).cast(dtype)
                        w = jt.array(w_raw).cast(dtype)
                        if use_cuda:
                            self.assertIsNotNone(select_kernel(
                                "nn.rms_norm.single_round.inference", x, w, 1e-6, offset))
                            self.assertIsNotNone(select_kernel(
                                "nn.add_rms_norm.single_round.inference", x, r, w, 1e-6, offset))
                        with forbid_backend_fallbacks():
                            y = jt.nn.rms_norm(
                                x, w, 1e-6, round_before_weight=False, weight_offset=offset)
                            y_add, r_out = jt.nn.fused_add_rms_norm(
                                x, r, w, 1e-6, round_before_weight=False, weight_offset=offset)
                            jt.sync([y, y_add, r_out], True, False)
                        if use_cuda:
                            self.assertEqual(y.location(), "device")
                            self.assertEqual(y_add.location(), "device")
                        x_f = x.float32().numpy()
                        r_f = r.float32().numpy()
                        w_f = w.float32().numpy() + offset
                        expected = (x_f / np.sqrt((x_f * x_f).mean(-1, keepdims=True) + 1e-6)) * w_f
                        tot_f = jt.array(x_f + r_f).cast(dtype).float32().numpy()
                        expected_add = (tot_f / np.sqrt((tot_f * tot_f).mean(-1, keepdims=True) + 1e-6)) * w_f
                        tol = 1.5e-2 if dtype == "bfloat16" else (3e-3 if dtype == "float16" else 1e-5)
                        np.testing.assert_allclose(y.float32().numpy(), expected, rtol=tol, atol=tol)
                        np.testing.assert_allclose(y_add.float32().numpy(), expected_add, rtol=tol, atol=tol)
                        np.testing.assert_array_equal(r_out.float32().numpy(), tot_f)

        # Default round_before_weight=True with non-zero weight_offset must add
        # offset in FP32 accumulation dtype identically on CPU and CUDA.
        x_exact = np.array([[0.125, 1.0] * 4], dtype=np.float16)
        r_exact = np.zeros_like(x_exact)
        for w_val, off_val in ((0.52197265625, 1.0), (-0.87255859375, -0.25)):
            w_exact = np.full((8,), w_val, dtype=np.float16)
            tot32 = x_exact.astype(np.float32) + r_exact.astype(np.float32)
            inv = np.float32(1.0) / np.sqrt(np.mean(tot32 * tot32, axis=-1, keepdims=True) + np.float32(1e-6))
            norm16 = (tot32 * inv).astype(np.float16).astype(np.float32)
            expected_exact = (norm16 * (w_exact.astype(np.float32) + np.float32(off_val))).astype(np.float16)
            for use_cuda in modes:
                with self.subTest(exact_rbw=True, cuda=use_cuda, w_val=w_val, off_val=off_val):
                    with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                        y_e, r_e = jt.nn.fused_add_rms_norm(
                            jt.array(x_exact), jt.array(r_exact), jt.array(w_exact),
                            1e-6, round_before_weight=True, weight_offset=off_val)
                        jt.sync([y_e, r_e], True, False)
                        self.assertEqual(str(y_e.dtype).split(".")[-1], "float16")
                        np.testing.assert_array_equal(y_e.numpy(), expected_exact)

        # Wide BF16 4096 path with FP32 weight must pass runtime weight_offset (not baked literal)
        if jt.has_cuda:
            with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad():
                x4096 = jt.array(rng.normal(size=(2, 4096)).astype("float32")).bfloat16()
                r4096 = jt.array(rng.normal(size=(2, 4096)).astype("float32")).bfloat16()
                w4096 = jt.array(rng.uniform(0.5, 1.5, size=(4096,)).astype("float32"))
                for off_val in (0.25, -0.5):
                    with forbid_backend_fallbacks():
                        y4, _ = jt.nn.fused_add_rms_norm(
                            x4096, r4096, w4096, 1e-6, fp32_residual=True, weight_offset=off_val)
                        y_rn = jt.nn.rms_norm(
                            x4096, w4096, 1e-6, round_before_weight=False, weight_offset=off_val)
                        jt.sync([y4, y_rn], True, False)
                    xf = x4096.float32().numpy()
                    tf = xf + r4096.float32().numpy()
                    wf = w4096.numpy() + np.float32(off_val)
                    ref_rn = (xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + 1e-6)) * wf
                    ref_add = (tf / np.sqrt((tf * tf).mean(-1, keepdims=True) + 1e-6)) * wf
                    np.testing.assert_allclose(y_rn.float32().numpy(), ref_rn, rtol=1.5e-2, atol=1.5e-2)
                    np.testing.assert_allclose(y4.float32().numpy(), ref_add, rtol=1.5e-2, atol=1.5e-2)

        # Special non-finite/overflowing offsets decline CUDA cleanly and fall back without crashing
        for special_off in (float("nan"), float("inf"), 1e300):
            for use_cuda in modes:
                with self.subTest(special_off=special_off, cuda=use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                        xs = jt.ones((2, 16), dtype="float32")
                        rs = jt.ones((2, 16), dtype="float32")
                        ws = jt.ones((16,), dtype="float32")
                        if use_cuda:
                            self.assertIsNone(select_kernel(
                                "nn.rms_norm.single_round.inference", xs, ws, 1e-6, special_off))
                            self.assertIsNone(select_kernel(
                                "nn.add_rms_norm.inference", xs, rs, ws, 1e-6, special_off))
                        yr = jt.nn.rms_norm(xs, ws, 1e-6, round_before_weight=False, weight_offset=special_off)
                        ya, _ = jt.nn.fused_add_rms_norm(xs, rs, ws, 1e-6, round_before_weight=True, weight_offset=special_off)
                        jt.sync([yr, ya], True, False)
                        if np.isnan(special_off):
                            self.assertTrue(np.isnan(yr.numpy()).all() and np.isnan(ya.numpy()).all())
                        else:
                            self.assertTrue(np.isinf(yr.numpy()).all() and np.isinf(ya.numpy()).all())

        # Mixed x (FP16) + residual (FP32) shares promoted (x + residual).dtype across offset=0 and offset!=0
        x_mix = jt.array(x_exact)
        r_mix = jt.array(r_exact.astype(np.float32))
        w_mix = jt.ones((8,), dtype="float16")
        for rbw in (True, False):
            y0, t0 = jt.nn.fused_add_rms_norm(x_mix, r_mix, w_mix, 1e-6, round_before_weight=rbw, weight_offset=0.0)
            y1, t1 = jt.nn.fused_add_rms_norm(x_mix, r_mix, w_mix, 1e-6, round_before_weight=rbw, weight_offset=1.0)
            self.assertEqual(str(y0.dtype).split(".")[-1], "float32")
            self.assertEqual(str(y1.dtype).split(".")[-1], "float32")
            self.assertEqual(str(t0.dtype).split(".")[-1], "float32")
            self.assertEqual(str(t1.dtype).split(".")[-1], "float32")
            np.testing.assert_allclose(y1.numpy(), y0.numpy() * 2.0, rtol=1e-5, atol=1e-6)

        # FP16 x/residual with FP32 weight must return (float16, float16) for both offset=0 and offset!=0
        w_fp32 = jt.full((8,), 0.5, dtype="float32")
        for use_cuda in modes:
            for rbw in (True, False):
                with self.subTest(mixed_weight=True, cuda=use_cuda, rbw=rbw):
                    with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                        x16 = jt.array(x_exact)
                        r16 = jt.array(r_exact)
                        y0, t0 = jt.nn.fused_add_rms_norm(
                            x16, r16, w_fp32, 1e-6, round_before_weight=rbw, weight_offset=0.0)
                        y1, t1 = jt.nn.fused_add_rms_norm(
                            x16, r16, w_fp32, 1e-6, round_before_weight=rbw, weight_offset=1.0)
                        jt.sync([y0, t0, y1, t1], True, False)
                        for out_t in (y0, t0, y1, t1):
                            self.assertEqual(str(out_t.dtype).split(".")[-1], "float16")
                        np.testing.assert_allclose(
                            y1.float32().numpy(), y0.float32().numpy() * 3.0, rtol=2e-3, atol=2e-3)


class TestClampedSwigluPrimitives(unittest.TestCase):
    @staticmethod
    def _round_np(arr, dtype):
        if dtype == "float32":
            return np.asarray(arr, dtype=np.float32)
        if dtype == "float16":
            return np.asarray(arr, dtype=np.float16).astype(np.float32)
        f32 = np.asarray(arr, dtype=np.float32).copy()
        bits = f32.view(np.uint32)
        bits[:] = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        return f32

    def _ref_clamp(self, raw_q, limit, alpha, beta, dtype):
        d = raw_q.shape[-1] // 2
        g = raw_q[..., :d].astype(np.float32)
        u = raw_q[..., d:].astype(np.float32)
        g = np.where(np.isnan(g), np.float32(np.nan), np.minimum(g, np.float32(limit)))
        g = self._round_np(g, dtype)
        u = np.where(np.isnan(u), np.float32(np.nan), np.clip(u, np.float32(-limit), np.float32(limit)))
        act = self._round_np(g / (np.float32(1.0) + np.exp(-g * np.float32(alpha))), dtype)
        return self._round_np(act * (u + np.float32(beta)), dtype)

    def _ref_oai(self, raw_q, alpha, limit, dtype):
        g = raw_q[..., 0::2].astype(np.float32)
        u = raw_q[..., 1::2].astype(np.float32)
        g = np.where(np.isnan(g), np.float32(np.nan), np.minimum(g, np.float32(limit)))
        u = np.where(np.isnan(u), np.float32(np.nan), np.clip(u, np.float32(-limit), np.float32(limit)))
        return self._round_np(((u + np.float32(1.0)) * g) / (np.float32(1.0) + np.exp(-g * np.float32(alpha))), dtype)

    def test_silu_and_mul_with_clamp_and_swiglu_oai_parity_nan_and_grad(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        with self.assertRaises(ValueError):
            jt.nn.silu_and_mul_with_clamp(jt.ones((2, 3)), 7.0)
        with self.assertRaises(ValueError):
            jt.nn.silu_and_mul_with_clamp(jt.ones((2, 4)), -1.0)
        with self.assertRaises(TypeError):
            jt.nn.silu_and_mul_with_clamp(jt.ones((2, 4)), True)
        with self.assertRaises(ValueError):
            jt.nn.swiglu_oai(jt.ones((2, 3)))
        with self.assertRaises(ValueError):
            jt.nn.swiglu_oai(jt.ones((2, 4)), limit=-0.5)

        # Empty input shapes stay valid on CPU and CUDA.
        empty = jt.empty((0, 8), dtype="float32")
        self.assertEqual(tuple(jt.nn.silu_and_mul_with_clamp(empty, 7.0).shape), (0, 4))
        self.assertEqual(tuple(jt.nn.swiglu_oai(empty).shape), (0, 4))

        rng = np.random.default_rng(202614)
        for use_cuda in ((0, 1) if jt.has_cuda else (0,)):
            for dtype in ("float32", "float16", "bfloat16"):
                for shape, view_mode in (
                    ((16,), "contig"),
                    ((14,), "contig"),
                    ((3, 32), "contig"),
                    ((2, 3, 14), "contig"),
                    ((3, 32), "offset"),
                    ((3, 16), "strided"),
                ):
                    with self.subTest(cuda=use_cuda, dtype=dtype, shape=shape, view_mode=view_mode):
                        raw = (rng.normal(size=shape) * 5.0).astype("float32")
                        raw.ravel()[0] = np.nan
                        raw.ravel()[-1] = np.nan
                        with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                            if view_mode == "offset":
                                flat = np.concatenate(([0.0], raw.ravel())).astype("float32")
                                base = jt.array(flat).cast(dtype)
                                x = base[1:].reshape(shape)
                            elif view_mode == "strided":
                                wide = np.zeros((shape[0], shape[1] * 2), dtype="float32")
                                wide[:, ::2] = raw
                                x = jt.array(wide).cast(dtype)[:, ::2]
                            else:
                                x = jt.array(raw).cast(dtype)
                            x_q = x.float32().numpy()
                            with forbid_backend_fallbacks():
                                out_c = jt.nn.silu_and_mul_with_clamp(x, 7.0, alpha=1.25, beta=0.5)
                                out_o = jt.nn.swiglu_oai(x, alpha=1.702, limit=7.0)
                                jt.sync([out_c, out_o], True, False)
                            if use_cuda:
                                self.assertEqual(out_c.location(), "device")
                                self.assertEqual(out_o.location(), "device")
                                self.assertTrue(out_c.is_stop_grad() and out_o.is_stop_grad())
                            ref_c = self._ref_clamp(x_q, 7.0, 1.25, 0.5, dtype)
                            ref_o = self._ref_oai(x_q, 1.702, 7.0, dtype)
                            tol = 1e-5 if dtype == "float32" else (2e-3 if dtype == "float16" else 1e-2)
                            got_c = out_c.float32().numpy()
                            got_o = out_o.float32().numpy()
                            self.assertTrue(np.isnan(ref_c).any() and np.isnan(ref_o).any())
                            np.testing.assert_array_equal(np.isnan(got_c), np.isnan(ref_c))
                            np.testing.assert_array_equal(np.isnan(got_o), np.isnan(ref_o))
                            np.testing.assert_allclose(got_c, ref_c, rtol=tol, atol=tol, equal_nan=True)
                            np.testing.assert_allclose(got_o, ref_o, rtol=tol, atol=tol, equal_nan=True)

        # Autograd falls back cleanly and matches central finite differences.
        raw = rng.uniform(-2.0, 2.0, size=(2, 8)).astype("float32")
        eps = 1e-3
        for fn in (
            lambda t: jt.nn.silu_and_mul_with_clamp(t, 5.0, alpha=1.1, beta=0.25),
            lambda t: jt.nn.swiglu_oai(t, alpha=1.702, limit=5.0),
        ):
            x = jt.array(raw).start_grad()
            y = fn(x)
            self.assertTrue(y.requires_grad)
            gx = jt.grad(y.sum(), x).numpy()
            num = np.zeros_like(raw)
            for idx in np.ndindex(raw.shape):
                p = raw.copy(); p[idx] += eps
                m = raw.copy(); m[idx] -= eps
                num[idx] = (fn(jt.array(p)).sum().item() - fn(jt.array(m)).sum().item()) / (2 * eps)
            np.testing.assert_allclose(gx, num, rtol=2e-3, atol=2e-3)


class TestQkvSplitQkRmsNormRotary(unittest.TestCase):
    def test_validation_and_empty_tokens(self):
        qkv = jt.empty((0, 4 * 64), dtype="float32")
        qw = jt.ones((64,), dtype="float32")
        kw = jt.ones((64,), dtype="float32")
        pos = jt.empty((0,), dtype="int64")
        cache = jt.array(_rope_cache(8, 64))
        q, k, v = jt.nn.qkv_split_qk_rms_norm_rotary(
            qkv, qw, kw, pos, cache, 64, 2, 1)
        self.assertEqual((tuple(q.shape), tuple(k.shape), tuple(v.shape)),
                         ((0, 128), (0, 64), (0, 64)))
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 128)), qw, kw, jt.zeros((2,), dtype="int64"), cache, 64, 2, 1)
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 4 * 64)), qw, kw, jt.zeros((2,), dtype="int64"), cache, 64, 2, 1, rotary_dim=63)
        # Invalid cache rank (1D / 3D), weight shapes, and non-integer positions
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 4 * 64)), qw, kw, jt.zeros((2,), dtype="int64"), jt.ones((64,)), 64, 2, 1)
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 4 * 64)), qw, kw, jt.zeros((2,), dtype="int64"), jt.ones((8, 64, 2)), 64, 2, 1)
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 4 * 64)), jt.ones((32,)), kw, jt.zeros((2,), dtype="int64"), cache, 64, 2, 1)
        with self.assertRaises(ValueError):
            jt.nn.qkv_split_qk_rms_norm_rotary(
                jt.ones((2, 4 * 64)), qw, kw, jt.zeros((2,), dtype="float32"), cache, 64, 2, 1)

    def test_portable_cuda_vec_generic_partial_and_autograd(self):
        from jittor._runtime.dispatch import override_kernel
        from jittor._runtime.fallback import forbid_backend_fallbacks

        rng = np.random.default_rng(202615)
        cases = (
            ("bfloat16", (5,), 128, 128, 4, 2, False, "contig", 128, "bfloat16", "bfloat16"),  # aligned BF16 D=128 full vec path
            ("bfloat16", (1,), 128, 128, 3, 1, False, "contig", 128, "bfloat16", "bfloat16"),  # BF16 D=128 partial tail (<8 heads)
            ("bfloat16", (3,), 128, 128, 3, 1, False, "contig", 128, "bfloat16", "bfloat16"),  # BF16 D=128 multi-block tail (15 heads)
            ("bfloat16", (5,), 128, 128, 4, 2, False, "offset", 128, "bfloat16", "bfloat16"),  # unaligned BF16 D=128 runtime fallback
            ("bfloat16", (4,), 128, 128, 2, 1, False, "strided", 128, "bfloat16", "bfloat16"), # genuinely non-contiguous strided QKV
            ("bfloat16", (2, 3), 128, 64, 4, 2, True, "contig", 80, "bfloat16", "bfloat16"),   # 3D leading + partial RoPE + wide cache + rbw=True
            ("float16", (4,), 72, 72, 3, 1, False, "contig", 72, "float16", "float16"),        # non-power-of-2 head dim
            ("float16", (4,), 72, 72, 3, 1, False, "contig", 72, "float32", "float16"),        # mixed Q/K weight dtypes (fp16 + fp32, rbw=False)
            ("float16", (4,), 72, 72, 3, 1, True, "contig", 72, "float32", "float16"),         # mixed Q/K weight dtypes (fp16 + fp32, rbw=True)
            ("float16", (4,), 72, 72, 3, 1, False, "contig", 72, "float16", "float32"),        # mixed FP32 cache with FP16 QKV (rbw=False)
            ("float16", (4,), 72, 72, 3, 1, True, "contig", 72, "float16", "float32"),         # mixed FP32 cache with FP16 QKV (rbw=True)
            ("bfloat16", (4,), 128, 128, 3, 1, False, "contig", 128, "bfloat16", "float32"),   # mixed FP32 cache with BF16 QKV (rbw=False)
            ("bfloat16", (4,), 128, 128, 3, 1, True, "contig", 128, "bfloat16", "float32"),    # mixed FP32 cache with BF16 QKV (rbw=True)
            ("float32", (4,), 192, 64, 2, 2, False, "contig", 64, "float32", "float32"),       # FP32 non-power-of-2 partial RoPE
        )
        for use_cuda in ((0, 1) if jt.has_cuda else (0,)):
            for dtype, leading, head_dim, rot_dim, hq, hk, rbw, view_mode, cache_w, kw_dtype, cache_dtype in cases:
                with self.subTest(cuda=use_cuda, dtype=dtype, leading=leading,
                                  head_dim=head_dim, rot_dim=rot_dim, rbw=rbw,
                                  view_mode=view_mode, kw_dtype=kw_dtype, cache_dtype=cache_dtype):
                    toks = int(np.prod(leading))
                    width = (hq + 2 * hk) * head_dim
                    qkv_np = rng.normal(size=leading + (width,)).astype("float32")
                    qw_np = rng.uniform(0.5, 1.5, size=(head_dim,)).astype("float32")
                    kw_np = rng.uniform(0.5, 1.5, size=(head_dim,)).astype("float32")
                    pos_np = np.arange(toks, dtype=np.int64).reshape(leading)
                    pos_np.ravel()[-1] = -1
                    cache_np = _rope_cache(32, rot_dim)
                    if cache_w > rot_dim:
                        cache_np = np.concatenate(
                            [cache_np, np.zeros((32, cache_w - rot_dim), dtype="float32")], axis=-1)
                    with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                        if view_mode == "offset":
                            base = jt.array(np.concatenate(([0.0], qkv_np.ravel())).astype("float32")).cast(dtype)
                            qkv = base[1:].reshape(leading + (width,))
                        elif view_mode == "strided":
                            double = np.zeros((leading[0] * 2, width), dtype="float32")
                            double[::2] = qkv_np
                            qkv = jt.array(double).cast(dtype)[::2]
                        else:
                            qkv = jt.array(qkv_np).cast(dtype)
                        qw = jt.array(qw_np).cast(dtype)
                        kw = jt.array(kw_np).cast(kw_dtype)
                        pos = jt.array(pos_np)
                        cache = jt.array(cache_np).cast(cache_dtype)
                        with forbid_backend_fallbacks():
                            q_out, k_out, v_out = jt.nn.qkv_split_qk_rms_norm_rotary(
                                qkv, qw, kw, pos, cache, head_dim, hq, hk,
                                rotary_dim=rot_dim, is_neox=True, eps=1e-6,
                                round_before_weight=rbw)
                            jt.sync([q_out, k_out, v_out], True, False)
                        self.assertEqual(str(q_out.dtype).split(".")[-1], dtype)
                        self.assertEqual(str(k_out.dtype).split(".")[-1], dtype)
                        self.assertEqual(str(v_out.dtype).split(".")[-1], dtype)
                        if use_cuda:
                            for t in (q_out, k_out, v_out):
                                self.assertEqual(t.location(), "device")
                                self.assertTrue(t.is_stop_grad())
                        with override_kernel("nn.qkv_split_qk_rms_norm_rotary.inference",
                                             dispatch_context(qkv).backend, None):
                            q_ref, k_ref, v_ref = jt.nn.qkv_split_qk_rms_norm_rotary(
                                qkv, qw, kw, pos, cache, head_dim, hq, hk,
                                rotary_dim=rot_dim, is_neox=True, eps=1e-6,
                                round_before_weight=rbw)
                            jt.sync([q_ref, k_ref, v_ref], True, False)
                        self.assertEqual(str(q_ref.dtype).split(".")[-1], dtype)
                        self.assertEqual(str(k_ref.dtype).split(".")[-1], dtype)
                        tol = 1.5e-2 if dtype == "bfloat16" else (3e-3 if dtype == "float16" else 1e-5)
                        np.testing.assert_allclose(q_out.float32().numpy(), q_ref.float32().numpy(), rtol=tol, atol=tol)
                        np.testing.assert_allclose(k_out.float32().numpy(), k_ref.float32().numpy(), rtol=tol, atol=tol)
                        np.testing.assert_array_equal(v_out.float32().numpy(), v_ref.float32().numpy())

        # Subprocess-isolated CUDA OOB position check (prevents poisoning caller context)
        if jt.has_cuda:
            import textwrap
            from _helpers.child_process import run_child_script

            for head_dim, dtype in ((128, "bfloat16"), (72, "float16")):
                source = textwrap.dedent(f"""
                    import jittor as jt
                    from jittor._runtime.fallback import forbid_backend_fallbacks
                    with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad(), forbid_backend_fallbacks():
                        qkv = jt.ones((1, 4 * {head_dim}), dtype={dtype!r})
                        w = jt.ones(({head_dim},), dtype={dtype!r})
                        pos = jt.array([99], dtype="int64")
                        cache = jt.ones((8, {head_dim}), dtype={dtype!r})
                        q, k, v = jt.nn.qkv_split_qk_rms_norm_rotary(qkv, w, w, pos, cache, {head_dim}, 2, 1)
                        try:
                            jt.sync([q, k, v], True, False)
                        except RuntimeError as error:
                            msg = str(error)
                            assert "index 99 is out of bounds for dimension 0 with size 8" in msg, msg
                            print("FAULT_RECORDED", flush=True)
                        else:
                            raise AssertionError("expected RuntimeError for OOB position")
                """)
                result = run_child_script(
                    source, text=True, timeout=180, crash_isolated=True,
                    name=f"qkv_oob_{dtype}_{head_dim}",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("FAULT_RECORDED", result.stdout)

        # Autograd uses portable fallback and produces finite non-zero gradients.
        qkv = jt.array(rng.normal(size=(3, 4 * 16)).astype("float32")).start_grad()
        qw = jt.array(rng.uniform(0.5, 1.5, size=(16,)).astype("float32")).start_grad()
        kw = jt.array(rng.uniform(0.5, 1.5, size=(16,)).astype("float32")).start_grad()
        pos = jt.array(np.array([0, 2, 5], dtype=np.int64))
        cache = jt.array(_rope_cache(16, 16))
        q, k, v = jt.nn.qkv_split_qk_rms_norm_rotary(qkv, qw, kw, pos, cache, 16, 2, 1)
        self.assertTrue(q.requires_grad and k.requires_grad and v.requires_grad)
        grads = jt.grad((q.sum() + k.sum() + v.sum()), [qkv, qw, kw])
        for g in grads:
            arr = g.numpy()
            self.assertTrue(np.isfinite(arr).all() and np.abs(arr).sum() > 0)

    def test_amp_fallback_precision_and_single_dispatch_and_qkv_contracts(self):
        from jittor._runtime.dispatch import dispatch_context, override_kernel

        # 1. AMP precision preservation for weight_offset rms_norm & fused_add_rms_norm
        # Row of constant 256.0 in FP16 has 256^2 = 65536 (overflows FP16 if AMP downcasts).
        amp_modes = [jt.amp_flags.prefer16]
        if hasattr(jt.amp_flags, "prefer_bfloat16"):
            amp_modes.append(jt.amp_flags.prefer_bfloat16)
        modes = (0, 1) if jt.has_cuda else (0,)
        for use_cuda in modes:
            for amp_mode in amp_modes:
                with jt.flag_scope(use_cuda=use_cuda, amp_reg=amp_mode), jt.no_grad():
                    x = jt.full((2, 16), 256.0, dtype="float16")
                    r = jt.zeros((2, 16), dtype="float16")
                    w = jt.ones((16,), dtype="float16")
                    y_rn = jt.nn.rms_norm(x, w, 1e-6, round_before_weight=False, weight_offset=1.0)
                    np.testing.assert_allclose(y_rn.float32().numpy(), 2.0, rtol=2e-2, atol=2e-2)
                    for rbw in (True, False):
                        y_f, t_f = jt.nn.fused_add_rms_norm(
                            x, r, w, 1e-6, round_before_weight=rbw, weight_offset=1.0
                        )
                        np.testing.assert_allclose(y_f.float32().numpy(), 2.0, rtol=2e-2, atol=2e-2)
                        np.testing.assert_allclose(t_f.float32().numpy(), 256.0, rtol=0, atol=0)
                    y_fp32, t_fp32 = jt.nn.fused_add_rms_norm(
                        x, r, w, 1e-6, fp32_residual=True, weight_offset=1.0
                    )
                    np.testing.assert_allclose(y_fp32.float32().numpy(), 2.0, rtol=2e-2, atol=2e-2)
                    np.testing.assert_allclose(t_fp32.float32().numpy(), 256.0, rtol=0, atol=0)

        # 2. Declined fused_add_rms_norm provider is invoked at most once
        for use_cuda in modes:
            with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                x = jt.ones((2, 16), dtype="float32")
                r = jt.ones((2, 16), dtype="float32")
                w = jt.ones((16,), dtype="float32")
                backend = dispatch_context(x, r, w).backend
                for rbw, op_name in (
                    (True, "nn.add_rms_norm.inference"),
                    (False, "nn.add_rms_norm.single_round.inference"),
                ):
                    calls = [0]

                    def _declining(*args, **kwargs):
                        calls[0] += 1
                        return None

                    with override_kernel(op_name, backend, _declining):
                        jt.nn.fused_add_rms_norm(x, r, w, 1e-6, round_before_weight=rbw, weight_offset=1.0)
                    self.assertEqual(calls[0], 1, f"{op_name} invoked {calls[0]} times on backend={backend}")

        # 3. Empty packed QKV autograd keeps query_weight, key_weight, and cos_sin_cache connected
        with jt.flag_scope(missing_grad_error=1):
            qkv = jt.empty((0, 4 * 16), dtype="float32").start_grad()
            qw = jt.ones((16,), dtype="float32").start_grad()
            kw = jt.ones((16,), dtype="float32").start_grad()
            pos = jt.empty((0,), dtype="int64")
            cache = jt.array(_rope_cache(8, 16)).start_grad()
            q, k, v = jt.nn.qkv_split_qk_rms_norm_rotary(qkv, qw, kw, pos, cache, 16, 2, 1)
            grads = jt.grad(q.sum() + k.sum() + v.sum(), [qkv, qw, kw, cache])
            for g, ref in zip(grads, (qkv, qw, kw, cache)):
                self.assertEqual(tuple(g.shape), tuple(ref.shape))
                np.testing.assert_array_equal(g.numpy(), np.zeros(tuple(ref.shape), dtype=np.float32))

        # 4. Portable and CUDA v outputs do not alias qkv
        for use_cuda in modes:
            with jt.flag_scope(use_cuda=use_cuda, amp_reg=0), jt.no_grad():
                qkv_in = jt.ones((2, 4 * 16), dtype="float32")
                qw_in = jt.ones((16,), dtype="float32")
                kw_in = jt.ones((16,), dtype="float32")
                pos_in = jt.array([0, 1], dtype="int64")
                cache_in = jt.array(_rope_cache(8, 16))
                _, _, v_out = jt.nn.qkv_split_qk_rms_norm_rotary(
                    qkv_in, qw_in, kw_in, pos_in, cache_in, 16, 2, 1
                )
                v_out.assign(v_out * 5.0)
                jt.sync([qkv_in, v_out], True, False)
                np.testing.assert_allclose(qkv_in.numpy(), 1.0, rtol=0, atol=0)
                np.testing.assert_allclose(v_out.numpy(), 5.0, rtol=0, atol=0)

        # 5. Empty QKV output preserves explicit CUDA placement under ambient CPU (CUDA, portable, & autograd)
        if jt.has_cuda:
            from jittor._runtime.fallback import forbid_backend_fallbacks

            with jt.flag_scope(use_cuda=1):
                qkv_dev = jt.empty((0, 4 * 16), dtype="float32").to_device(0).stop_grad()
                qw_dev = jt.ones((16,), dtype="float32").to_device(0).stop_grad()
                kw_dev = jt.ones((16,), dtype="float32").to_device(0).stop_grad()
                pos_dev = jt.empty((0,), dtype="int64").to_device(0)
                cache_dev = jt.array(_rope_cache(8, 16)).to_device(0).stop_grad()
                jt.sync([qkv_dev, qw_dev, kw_dev, pos_dev, cache_dev], True, False)
            self.assertGreater(int(qkv_dev.placement_backend), 0)
            self.assertEqual(int(qkv_dev.device_id), 0)

            with jt.flag_scope(use_cuda=0):
                self.assertEqual(
                    dispatch_context(qkv_dev, qw_dev, kw_dev, pos_dev, cache_dev).backend,
                    "cuda",
                )
                # (a) CUDA empty inference path (forbid fallback confirms CUDA kernel selection)
                with forbid_backend_fallbacks():
                    q_e, k_e, v_e = jt.nn.qkv_split_qk_rms_norm_rotary(
                        qkv_dev, qw_dev, kw_dev, pos_dev, cache_dev, 16, 2, 1
                    )
                for out_t in (q_e, k_e, v_e):
                    self.assertEqual(int(out_t.placement_backend), int(qkv_dev.placement_backend))
                    self.assertEqual(int(out_t.device_id), 0)
                    self.assertEqual(dispatch_context(out_t).backend, "cuda")
                    self.assertTrue(out_t.is_stop_grad())

                # (b) Portable empty inference path via explicit kernel override
                with override_kernel("nn.qkv_split_qk_rms_norm_rotary.inference", "cuda", None):
                    q_ep, k_ep, v_ep = jt.nn.qkv_split_qk_rms_norm_rotary(
                        qkv_dev, qw_dev, kw_dev, pos_dev, cache_dev, 16, 2, 1
                    )
                for out_t in (q_ep, k_ep, v_ep):
                    self.assertEqual(int(out_t.placement_backend), int(qkv_dev.placement_backend))
                    self.assertEqual(int(out_t.device_id), 0)
                    self.assertEqual(dispatch_context(out_t).backend, "cuda")
                    self.assertTrue(out_t.is_stop_grad())

                # (c) Empty autograd path (_EmptyQkvSplitOutput) preserves placement & zero-grad connectivity
                qkv_g = qkv_dev.clone().start_grad()
                qw_g = qw_dev.clone().start_grad()
                kw_g = kw_dev.clone().start_grad()
                cache_g = cache_dev.clone().start_grad()
                with jt.flag_scope(missing_grad_error=1):
                    q_eg, k_eg, v_eg = jt.nn.qkv_split_qk_rms_norm_rotary(
                        qkv_g, qw_g, kw_g, pos_dev, cache_g, 16, 2, 1
                    )
                    for out_t in (q_eg, k_eg, v_eg):
                        self.assertEqual(int(out_t.placement_backend), int(qkv_dev.placement_backend))
                        self.assertEqual(int(out_t.device_id), 0)
                        self.assertEqual(dispatch_context(out_t).backend, "cuda")
                        self.assertTrue(out_t.requires_grad)
                    grads_g = jt.grad(q_eg.sum() + k_eg.sum() + v_eg.sum(), [qkv_g, qw_g, kw_g, cache_g])
                    for g, ref in zip(grads_g, (qkv_g, qw_g, kw_g, cache_g)):
                        self.assertEqual(tuple(g.shape), tuple(ref.shape))
                        np.testing.assert_array_equal(g.numpy(), np.zeros(tuple(ref.shape), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
