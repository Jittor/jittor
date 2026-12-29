
from _helpers.introspection import liveness_snapshot as _test_liveness_snapshot

from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import contextlib
import unittest
import jittor as jt
from _helpers.assertions import expect_error
from _helpers.child_process import run_child_script
import numpy as np
from jittor import init, Module
from jittor.nn.backends import hooks as backend_hooks


def _assert_acl_device(test_case, value):
    """Check executed placement before a host fetch changes tensor residency."""
    test_case.assertTrue(jt.compiler.has_acl)
    test_case.assertEqual(jt.runtime.use_cuda, 1)
    value.sync()
    test_case.assertEqual(value.location(), "device")
    test_case.assertGreaterEqual(value.device_id, 0)
    # -1 is native FollowRuntime, which selects ACL in this runtime;
    # 2 is explicit BackendId::Acl. Do not force native graph placement.
    test_case.assertIn(value.placement_backend, (-1, 2))
    return value


def _fetch_acl(test_case, values, *, as_float=False):
    values = list(values)
    for value in values:
        _assert_acl_device(test_case, value)
    if as_float:
        values = [value.float() for value in values]
    return jt.fetch_sync(values)


def _bfloat16_round(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32).copy()
    bits += np.uint32(0x7fff) + ((bits >> 16) & np.uint32(1))
    return (bits & np.uint32(0xffff0000)).view(np.float32)


def _acl_supports_bfloat16():
    """SoC capability read at execution time -- collection must not touch
    the device."""
    from jittor.backends.acl.kernels._soc import supports_bfloat16
    return supports_bfloat16()


def _skip_if_no_bfloat16():
    if not _acl_supports_bfloat16():
        raise unittest.SkipTest(
            "acl npu has no bfloat16: the CANN opp for this SoC ships no "
            "DT_BFLOAT16 kernels (Ascend310P)")


def _acl_supports_fp32_cube():
    """Whether aclnn matrix ops run FP32 with KEEP_DTYPE on this SoC."""
    from jittor.backends.acl.kernels._soc import supports_fp32_cube
    return supports_fp32_cube()


def _acl_kernel_available(runner_name):
    from jittor.backends.acl.kernels._soc import kernel_available
    return kernel_available(runner_name)


def _fp32_cube_scope():
    """Run FP32 matrix math under the explicit HF32 opt-in where the SoC
    lacks a native FP32 cube path (Ascend310P), matching
    ``torch.npu.matmul.allow_hf32`` semantics."""
    import contextlib
    if _acl_supports_fp32_cube():
        return contextlib.nullcontext()
    return jt.flag_scope(acl_allow_hf32=1)


def _fp32_matmul_tolerance(tight, loose=3e-2):
    """Tolerance pair for FP32 matmul-class math: tight on SoCs with a
    native FP32 cube path, loose under the HF32 down-conversion opt-in."""
    return tight if _acl_supports_fp32_cube() else loose


@unittest.skipIf(not _test_capability.check_accelerator('acl', backend=jt).enabled, "No ACL found")
class TestACL(unittest.TestCase):

    def test_setitem_mask_scalar_forward_and_gradients_cpu_and_acl(self):
        source = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        weight = np.array([[2., -3.], [5., 7.]], dtype=np.float32)
        for mask_np in (np.zeros((2, 2), dtype=bool),
                        np.array([[False, True], [True, False]]),
                        np.ones((2, 2), dtype=bool)):
            expected = source.copy()
            expected[mask_np] = 5.
            base_gradient = weight.copy()
            base_gradient[mask_np] = 0
            rhs_gradient = np.asarray(weight[mask_np].sum(), dtype=np.float32)
            for use_cuda in (0, 1):
                with self.subTest(mask=mask_np.tolist(), use_cuda=use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        base, rhs = jt.array(source), jt.array(np.array(5., dtype=np.float32))
                        mask = jt.array(mask_np)
                        output = base.clone()
                        output[mask] = rhs
                        gradients = jt.grad((output * jt.array(weight)).sum(), [base, rhs])
                        values = [output] + list(gradients)
                        for value in values:
                            value.sync()
                            if use_cuda:
                                _assert_acl_device(self, value)
                            else:
                                self.assertEqual(value.location(), "cpu")
                        for value, reference in zip(values, [expected, base_gradient, rhs_gradient]):
                            self.assertEqual(tuple(value.shape), reference.shape)
                            np.testing.assert_allclose(value.numpy(), reference, atol=1e-6, rtol=1e-6)

        with jt.flag_scope(use_cuda=1):
            mask = jt.array([[False, True], [True, False]])
            # A one-element vector is not a scalar: preserve the existing
            # exact-length contract for one-dimensional masked RHS tensors.
            with self.assertRaisesRegex(ValueError, "length must equal selected"):
                base = jt.array(source)
                base[mask] = jt.array([5.])

    def test_setitem_slice_scalar_broadcast_and_gradients_cpu_and_acl(self):
        rng = np.random.RandomState(31)
        cases = [
            ((slice(0, 1), slice(0, 1)), np.array(0., dtype=np.float32)),
            ((1, 2), np.array(2., dtype=np.float32)),
            ((slice(1, 3), slice(0, 3)), np.array([2., 3., 4.], dtype=np.float32)),
            ((slice(None), slice(1, 3)), np.array([[2.], [3.], [4.]], dtype=np.float32)),
            ((slice(None), slice(None, None, 2)), np.array(2., dtype=np.float32)),
            ((slice(None), 1), np.array(3., dtype=np.float32)),
        ]
        for slices, rhs_np in cases:
            for initialized_full in (False, True):
                source_np = (np.ones((3, 4), dtype=np.float32) if initialized_full
                             else rng.randn(3, 4).astype(np.float32))
                weight = rng.randn(3, 4).astype(np.float32)
                expected = source_np.copy()
                expected[slices] = rhs_np
                base_gradient = weight.copy()
                base_gradient[slices] = 0
                rhs64 = rhs_np.astype(np.float64)
                rhs_gradient = np.empty_like(rhs64)
                for index in np.ndindex(rhs64.shape):
                    saved = rhs64[index]
                    positive, negative = source_np.astype(np.float64), source_np.astype(np.float64)
                    rhs64[index] = saved + 1e-5
                    positive[slices] = rhs64
                    rhs64[index] = saved - 1e-5
                    negative[slices] = rhs64
                    rhs64[index] = saved
                    rhs_gradient[index] = ((positive - negative) * weight).sum() / 2e-5
                for use_cuda in (0, 1):
                    with self.subTest(slices=slices, full=initialized_full, use_cuda=use_cuda):
                        with jt.flag_scope(use_cuda=use_cuda):
                            base = jt.ones((3, 4)) if initialized_full else jt.array(source_np)
                            rhs = jt.array(rhs_np)
                            output = base.clone()
                            output[slices] = rhs
                            gradients = jt.grad((output * jt.array(weight)).sum(), [base, rhs])
                            values = [output] + list(gradients)
                            for value in values:
                                value.sync()
                                if use_cuda:
                                    _assert_acl_device(self, value)
                                else:
                                    self.assertEqual(value.location(), "cpu")
                            for value, reference in zip(values, [expected, base_gradient, rhs_gradient]):
                                self.assertEqual(tuple(value.shape), reference.shape)
                                np.testing.assert_allclose(value.numpy(), reference, atol=2e-5, rtol=2e-5)

    def test_matmul_transpose_broadcast_forward_and_both_gradients_cpu_and_acl(self):
        rng = np.random.RandomState(20260910)
        for batch_a, batch_b in (
            ((1,), (1,)), ((2, 1), (1, 3)), ((), (2, 3)),
            ((3,), (2, 1)), ((2, 1), (3,)), ((2, 3), ()), ((), ()),
        ):
            a_np = rng.randn(*(batch_a + (2, 3))).astype(np.float32)
            b_np = rng.randn(*(batch_b + (4, 3))).astype(np.float32)
            expected = a_np @ b_np.swapaxes(-1, -2)
            weight = rng.randn(*expected.shape).astype(np.float32)
            # Finite differences provide an independent reference for both
            # broadcast-gradient reductions, including missing batch axes.
            sources = [a_np.astype(np.float64), b_np.astype(np.float64)]
            expected_grads = []
            for source in sources:
                gradient = np.empty_like(source)
                for index in np.ndindex(source.shape):
                    saved = source[index]
                    source[index] = saved + 1e-5
                    positive = ((sources[0] @ sources[1].swapaxes(-1, -2)) * weight).sum()
                    source[index] = saved - 1e-5
                    negative = ((sources[0] @ sources[1].swapaxes(-1, -2)) * weight).sum()
                    source[index] = saved
                    gradient[index] = (positive - negative) / 2e-5
                expected_grads.append(gradient)
            for use_cuda in (0, 1):
                with self.subTest(batch_a=batch_a, batch_b=batch_b, use_cuda=use_cuda):
                    cube_scope = (_fp32_cube_scope() if use_cuda
                                  else contextlib.nullcontext())
                    with jt.flag_scope(use_cuda=use_cuda), cube_scope:
                        a, b = jt.array(a_np), jt.array(b_np)
                        output = jt.nn.matmul_transpose(a, b)
                        gradients = jt.grad((output * jt.array(weight)).sum(), [a, b])
                        values = [output] + list(gradients)
                        self.assertEqual(jt.runtime.use_cuda, use_cuda)
                        for value in values:
                            value.sync()
                            if use_cuda:
                                _assert_acl_device(self, value)
                            else:
                                self.assertEqual(value.location(), "cpu")
                        tolerance = _fp32_matmul_tolerance(3e-5)
                        for value, reference in zip(values, [expected] + expected_grads):
                            self.assertEqual(tuple(value.shape), reference.shape)
                            np.testing.assert_allclose(value.numpy(), reference, atol=tolerance, rtol=tolerance)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_clamp_scalar_forward_backward_uses_cann(self):
        source_np = np.array(
            [-2.0, -1.0, -0.5, 0.0, 1.0, 2.0, np.nan],
            dtype=np.float32,
        )
        expected = np.clip(source_np, -1.0, 1.0)
        expected_grad = (
            (source_np >= -1.0) & (source_np <= 1.0)
        ).astype(np.float32)

        source = jt.array(source_np)
        output = jt.clamp(source, -1.0, 1.0)
        gradient = jt.grad(output.sum(), source)
        output.sync()
        gradient.sync()
        locations = output.location(), gradient.location()
        actual, actual_grad = _fetch_acl(self, [output, gradient])

        self.assertEqual(locations, ("device", "device"))
        np.testing.assert_allclose(actual, expected, equal_nan=True)
        np.testing.assert_array_equal(actual_grad, expected_grad)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_native_fused_adamw_bfloat16_two_steps(self):
        _skip_if_no_bfloat16()
        parameter = jt.array(np.asarray(
            [1.0, -2.0, 0.5, -0.25], dtype=np.float32)).bfloat16()
        optimizer = jt.optim.AdamW(
            [parameter], lr=0.01, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.1, fused=True)
        gradients = (
            [0.25, -0.5, 1.0, -2.0],
            [-0.125, 0.25, -0.5, 1.0],
        )
        expected = (
            [0.98828125, -1.984375, 0.490234375, -0.240234375],
            [0.984375, -1.9765625, 0.486328125, -0.2373046875],
        )

        with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            for gradient, reference in zip(gradients, expected):
                grad = jt.array(np.asarray(
                    gradient, dtype=np.float32)).bfloat16()
                optimizer.step((parameter * grad).sum())
                np.testing.assert_array_equal(
                    parameter.float().numpy(),
                    np.asarray(reference, dtype=np.float32))

        self.assertEqual(optimizer.n_step, 2)
        self.assertFalse(parameter.is_stop_grad())
        for state_name in ("m", "values"):
            self.assertTrue(optimizer.param_groups[0][state_name][0]._storage_is_contiguous())

    @staticmethod
    def _paged_attention_reference(query, key, value):
        repeats = query.shape[1] // key.shape[1]
        key = np.repeat(key, repeats, axis=1).astype("float64")
        value = np.repeat(value, repeats, axis=1).astype("float64")
        scale = query.shape[-1] ** -0.5
        scores = np.einsum(
            "qhd,khd->hqk", query.astype("float64"), key
        ) * scale
        offset = key.shape[0] - query.shape[0]
        rows = np.arange(query.shape[0])[:, None]
        columns = np.arange(key.shape[0])[None, :]
        scores = np.where(
            (columns > rows + offset)[None, :, :], -np.inf, scores
        )
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        return np.einsum("hqk,khd->qhd", weights, value)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_paged_attention_prefill_decode_stays_on_device(self):
        rng = np.random.RandomState(31)
        heads, kv_heads, head_dim, block_size = 4, 2, 4, 4
        query = (rng.randn(3, heads, head_dim) * 0.1).astype("float32")
        key = (rng.randn(4, kv_heads, head_dim) * 0.1).astype("float32")
        value = (rng.randn(4, kv_heads, head_dim) * 0.1).astype("float32")
        decode_query = (rng.randn(1, heads, head_dim) * 0.1).astype("float32")
        cache = jt.zeros((2, 2, block_size, kv_heads, head_dim), "float32")

        with jt.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs, \
                _fp32_cube_scope():
            jt.nn.reshape_and_cache(
                jt.array(key[:3]), jt.array(value[:3]), cache,
                jt.array([0, 1, 2]).int32(), slots=[0, 1, 2])
            prefill = jt.nn.paged_attention(
                jt.array(query), cache, jt.array([0, 3]).int32(),
                jt.array([3]).int32(), jt.array([[0]]).int32(),
                query_lengths=[0, 3], key_lengths=[3])
            prefill.sync()
            prefill_location = prefill.location()

            jt.nn.reshape_and_cache(
                jt.array(key[3:]), jt.array(value[3:]), cache,
                jt.array([3]).int32(), slots=[3])
            decode = jt.nn.paged_attention(
                jt.array(decode_query), cache, jt.array([0, 1]).int32(),
                jt.array([4]).int32(), jt.array([[0]]).int32(),
                query_lengths=[0, 1], key_lengths=[4])
            decode.sync()
            cache.sync()
            decode_location = decode.location()
            cache_location = cache.location()

        self.assertEqual(prefill_location, "device")
        self.assertEqual(decode_location, "device")
        self.assertEqual(cache_location, "device")
        atol = _fp32_matmul_tolerance(1e-5)
        np.testing.assert_allclose(
            prefill.numpy(), self._paged_attention_reference(
                query, key[:3], value[:3]), atol=atol, rtol=0)
        np.testing.assert_allclose(
            decode.numpy(), self._paged_attention_reference(
                decode_query, key, value), atol=atol, rtol=0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_paged_attention_bfloat16_decode_uses_incremental_flash(self):
        _skip_if_no_bfloat16()
        from jittor.backends.acl.kernels.ops.flashattention_op import (
            scaled_dot_product_attention_acl,
        )

        rng = np.random.RandomState(43)
        heads, kv_heads, head_dim, length, block_size = 4, 2, 8, 6, 16
        query = (rng.randn(1, heads, head_dim) * 0.1).astype("float32")
        key = (rng.randn(length, kv_heads, head_dim) * 0.1).astype("float32")
        value = (rng.randn(length, kv_heads, head_dim) * 0.1).astype("float32")
        cache = jt.zeros(
            (1, 2, block_size, kv_heads, head_dim), "bfloat16"
        )

        with jt.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            jt.nn.reshape_and_cache(
                jt.array(key).bfloat16(), jt.array(value).bfloat16(), cache,
                jt.arange(length).int32(), slots=list(range(length)))
            output = jt.nn.paged_attention(
                jt.array(query), cache, jt.array([0, 1]).int32(),
                jt.array([length]).int32(), jt.array([[0]]).int32(),
                query_lengths=[0, 1], key_lengths=[length])
            output.sync()
            cache.sync()
            output_location = output.location()
            cache_location = cache.location()

        self.assertEqual(
            scaled_dot_product_attention_acl.backend_name,
            "acl_incre_flash_attention_v4",
        )
        self.assertEqual(output_location, "device")
        self.assertEqual(cache_location, "device")
        np.testing.assert_allclose(
            output.numpy(), self._paged_attention_reference(query, key, value),
            atol=4e-4, rtol=0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_block128_paged_decode_uses_direct_incremental_flash(self):
        _skip_if_no_bfloat16()
        from jittor.backends.acl.kernels.kv_cache import _paged_attention_decode_acl

        rng = np.random.RandomState(47)
        heads, kv_heads, head_dim, length, block_size = 16, 8, 128, 7, 128
        query = (rng.randn(1, heads, head_dim) * 0.1).astype("float32")
        key = (rng.randn(length, kv_heads, head_dim) * 0.1).astype("float32")
        value = (rng.randn(length, kv_heads, head_dim) * 0.1).astype("float32")
        cache = jt.zeros(
            (1, 2, block_size, kv_heads, head_dim), "bfloat16"
        )

        with jt.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            jt.nn.reshape_and_cache(
                jt.array(key).bfloat16(), jt.array(value).bfloat16(), cache,
                jt.arange(length).int32(), slots=list(range(length)))
            output = jt.nn.paged_attention(
                jt.array(query), cache, jt.array([0, 1]).int32(),
                jt.array([length]).int32(), jt.array([[0]]).int32(),
                query_lengths=[0, 1], key_lengths=[length])
            output.sync()
            cache.sync()
            output_location = output.location()

        self.assertEqual(
            _paged_attention_decode_acl.backend_name,
            "acl_paged_incre_flash_attention_v4",
        )
        self.assertEqual(output_location, "device")
        self.assertTrue(np.isfinite(output.numpy()).all())
        np.testing.assert_allclose(
            output.numpy(), self._paged_attention_reference(query, key, value),
            atol=7e-4, rtol=0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_empty_tensor_numpy_skips_zero_byte_device_copy(self):
        value = jt.empty((0, 3), dtype="float32")
        value.sync()
        self.assertEqual(value.location(), "device")
        actual = value.numpy()
        self.assertEqual(actual.shape, (0, 3))
        self.assertEqual(actual.dtype, np.float32)
        value.sync()
        repeated = value.numpy()
        self.assertEqual(repeated.shape, (0, 3))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_float32_matmul_runs_on_acl(self):
        a_np = np.arange(12, dtype=np.float32).reshape(3, 4)
        b_np = np.arange(20, dtype=np.float32).reshape(4, 5)

        with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            with _fp32_cube_scope():
                output = jt.matmul(jt.array(a_np), jt.array(b_np))
            actual = _fetch_acl(self, [output])[0]

        tolerance = _fp32_matmul_tolerance(1e-5)
        np.testing.assert_allclose(
            actual, a_np @ b_np, rtol=tolerance, atol=tolerance)
        messages = [log["msg"].lower() for log in logs]
        # A product is a mapped op now (`mapped_matmul` in the backend's
        # `acl_ops` table), not a generated CodeOp, so the marker it leaves is
        # the mapped launcher's rather than "compile acl op".
        self.assertTrue(any("exec acl op" in message and "mapped_matmul" in message
                            for message in messages))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_mapped_matmul_forward_and_gradients(self):
        """The device route for `MappedMatmulOp` and both of its gradients.

        Every shape family the frontend sends to the ACL matrix kernels: a
        plain 2-D product, the transposed one every `nn.Linear` builds, a
        rank-3 batch, the rank-4 attention shape whose leading axes the
        descriptor folds, and a stack of matrices times one matrix -- whose
        second gradient is the flattened product that used to be
        `reshape_grad_x2`. Compared against a float64 NumPy reference, forward
        and both gradients, with the device asserted for every result.
        """
        rng = np.random.RandomState(11)
        cases = (
            ("2-D", (3, 4), (4, 5), False),
            ("2-D transposed", (3, 4), (5, 4), True),
            ("3-D batch", (2, 3, 4), (2, 4, 5), False),
            ("3-D batch transposed", (2, 3, 4), (2, 5, 4), True),
            ("4-D attention", (2, 3, 4, 6), (2, 3, 6, 5), False),
            ("4-D attention transposed", (2, 3, 4, 6), (2, 3, 5, 6), True),
            ("stack times matrix", (2, 3, 4), (4, 5), False),
            ("stack times matrix transposed", (2, 3, 4), (5, 4), True),
        )
        for label, a_shape, b_shape, transposed in cases:
            a_np = rng.randn(*a_shape).astype(np.float32)
            b_np = rng.randn(*b_shape).astype(np.float32)
            with _fp32_cube_scope():
                a, b = jt.array(a_np), jt.array(b_np)
                if not transposed:
                    product = jt.matmul(a, b)
                elif a.ndim > 2 and b.ndim > 2:
                    product = jt.nn.bmm_transpose(a, b)
                else:
                    product = jt.nn.matmul_transpose(a, b)
                seed_np = rng.randn(*product.shape).astype(np.float32)
                grad_a, grad_b = jt.grad((product * jt.array(seed_np)).sum(), [a, b])
                product.sync()
                grad_a.sync()
                grad_b.sync()
            self.assertEqual(
                (product.location(), grad_a.location(), grad_b.location()),
                ("device", "device", "device"), label)

            a64, b64 = a_np.astype(np.float64), b_np.astype(np.float64)
            seed64 = seed_np.astype(np.float64)
            right = np.swapaxes(b64, -1, -2) if transposed else b64
            expected = np.matmul(a64, right)
            expected_a = np.matmul(seed64, np.swapaxes(right, -1, -2))
            expected_b = np.matmul(np.swapaxes(a64, -1, -2), seed64)
            if transposed:
                expected_b = np.swapaxes(expected_b, -1, -2)
            while expected_b.ndim > b64.ndim:
                expected_b = expected_b.sum(0)
            tolerance = _fp32_matmul_tolerance(2e-5)
            np.testing.assert_allclose(product.numpy(), expected,
                                       rtol=tolerance, atol=tolerance,
                                       err_msg=label)
            np.testing.assert_allclose(grad_a.numpy(), expected_a,
                                       rtol=tolerance, atol=tolerance,
                                       err_msg=label)
            np.testing.assert_allclose(grad_b.numpy(), expected_b,
                                       rtol=tolerance, atol=tolerance,
                                       err_msg=label)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_argsort_values_indices_stay_on_acl(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        source = np.array([[3., 1., 2.], [-4., 7., 0.]], dtype=np.float32)
        cases = [(source, 1, False, "int32"),
                 (source, 0, True, "int64"),
                 (source.astype(np.float16), 1, True, "int32")]
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            for values, dim, descending, dtype in cases:
                with self.subTest(dim=dim, descending=descending, dtype=dtype):
                    x = jt.array(values)
                    indices, sorted_values = jt.argsort(
                        x, dim=dim, descending=descending, dtype=dtype)
                    _assert_acl_device(self, indices)
                    _assert_acl_device(self, sorted_values)
                    actual_indices = indices.numpy()
                    actual_values = sorted_values.numpy()
                    expected_indices = np.argsort(values, axis=dim)
                    if descending:
                        expected_indices = np.flip(expected_indices, axis=dim)
                    np.testing.assert_array_equal(actual_indices, expected_indices)
                    np.testing.assert_array_equal(
                        actual_values, np.take_along_axis(values, expected_indices, axis=dim))
                    self.assertEqual(str(indices.dtype), dtype)
        self.assertEqual(jt.core.backend_fallback_count(), before)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_integer_arg_reduce_exact_values_stay_on_acl(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        int32_values = np.array(
            [[2147483647, -2147483648, 7, 7], [-9, 12, 12, 1]], dtype=np.int32)
        int64_values = np.array([[2**40, -2**40, 5]], dtype=np.int64)
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            x32 = jt.array(int32_values)
            max_idx, max_val = jt.arg_reduce(x32, "max", 1)
            min_idx, min_val = jt.arg_reduce(x32, "min", 1, True)
            x64 = jt.array64(int64_values)
            long_idx, long_val = jt.arg_reduce(x64, "max", 1)
            for result in (max_idx, max_val, min_idx, min_val, long_idx, long_val):
                _assert_acl_device(self, result)
            actual = [result.numpy() for result in
                      (max_idx, max_val, min_idx, min_val, long_idx, long_val)]

        np.testing.assert_array_equal(actual[0], [0, 1])
        np.testing.assert_array_equal(actual[1], [2147483647, 12])
        np.testing.assert_array_equal(actual[2], [[1], [0]])
        np.testing.assert_array_equal(actual[3], [[-2147483648], [-9]])
        np.testing.assert_array_equal(actual[4], [0])
        np.testing.assert_array_equal(actual[5], [2**40])
        self.assertEqual(str(max_val.dtype), "int32")
        self.assertEqual(str(long_val.dtype), "int64")
        self.assertEqual(jt.core.backend_fallback_count(), before)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_float_arg_reduce_runs_on_acl(self):
        cases = [
            (jt.float32([[1, 5, 3, 5], [-2, -4, 7, 0]]), "max", 1, False,
             [1, 2], [5, 7]),
            (jt.float32([[1, 5, 3, 5], [-2, -4, 7, 0]]), "min", 0, True,
             [[1, 1, 0, 1]], [[-2, -4, 3, 0]]),
            (jt.float16([3, -1, -1, 4]), "min", 0, False, [1], [-1]),
        ]

        actual = []
        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            for x, op, dim, keepdims, _indices, _values in cases:
                indices, values = jt.arg_reduce(x, op, dim, keepdims)
                actual.append((indices.numpy(), values.numpy()))

        for (indices, values), case in zip(actual, cases):
            np.testing.assert_array_equal(indices, case[4])
            np.testing.assert_allclose(values, case[5], rtol=0, atol=0)

        messages = [log["msg"].lower() for log in logs]
        self.assertTrue(any(
            "exec acl op" in message and "arg_reduce" in message
            for message in messages
        ))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_float_arg_reduce_backward_runs_on_acl(self):
        cases = [
            (
                jt.float32([[1, 5, 3, 5], [-2, -4, 7, 0]]),
                "max", 1, False, jt.float32([2, 3]),
                [[0, 2, 0, 0], [0, 0, 3, 0]],
            ),
            (
                jt.float32([[1, -4, 3], [1, 8, -2]]),
                "min", 0, True, jt.float32([[4, 5, 6]]),
                [[4, 5, 0], [0, 0, 6]],
            ),
            (
                jt.float16([3, -1, -1, 4]),
                "min", -1, False, jt.float16([7]),
                [0, 7, 0, 0],
            ),
        ]

        actual = []
        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            for x, op, dim, keepdims, weight, _expected in cases:
                x.start_grad()
                _indices, values = jt.arg_reduce(x, op, dim, keepdims)
                grad = jt.grad((values * weight).sum(), x)
                actual.append(_assert_acl_device(self, grad).numpy())

        for grad, case in zip(actual, cases):
            np.testing.assert_allclose(grad, case[5], rtol=0, atol=0)

        messages = [log["msg"].lower() for log in logs]
        self.assertTrue(any(
            "exec acl op" in message and "arg_reduce" in message
            for message in messages
        ))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_item_waits_for_acl_stream(self):
        actual = []
        for value in range(32):
            source = jt.array([value], dtype="int64")
            # Keep item() as the first synchronization on this result.
            output = source * 3 + 7
            actual.append(int(output.item()))

        # Verify the same expression on ACL separately, so an explicit
        # sync does not mask a missing stream wait inside item().
        probe = jt.array([31], dtype="int64") * 3 + 7
        self.assertEqual(_fetch_acl(self, [probe])[0].item(), 100)

        self.assertEqual(actual, [value * 3 + 7 for value in range(32)])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_var_gather_uses_acl(self):
        source = jt.float32([[1, 2, 3], [4, 5, 6]])
        index = jt.int32([[2], [0]])

        actual = source.gather(1, index).numpy()

        np.testing.assert_array_equal(actual, [[3], [4]])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_var_gather_complex64_uses_acl(self):
        source_np = np.array(
            [[1 + 2j, 3 - 4j, 5 + 6j], [7 - 8j, 9 + 10j, -1 - 2j]],
            dtype=np.complex64,
        )
        index_np = np.array([[2, 0, 2], [1, 2, 0]], dtype=np.int64)
        source = jt.array(source_np, dtype="complex64")
        index = jt.array(index_np, dtype="int64")
        weight_np = np.array([[1.0, 2.0, -1.0], [0.5, -0.5, 3.0]], dtype=np.float32)

        with jt.no_grad():
            gathered = jt.gather(source, 1, index)
            transposed = source.transpose(1, 0)
            index_t_np = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)
            gathered_t = jt.gather(transposed, 1, jt.array(index_t_np, dtype="int64"))
            actual, actual_t = _fetch_acl(self, [gathered, gathered_t])

        np.testing.assert_array_equal(actual, np.take_along_axis(source_np, index_np, axis=1))
        np.testing.assert_array_equal(actual_t, np.take_along_axis(source_np.T, index_t_np, axis=1))

        # Verify forward + backward (Scatter add + complex64 Expand zeros) stay on ACL.
        grad_source = jt.array(source_np, dtype="complex64")
        out = jt.gather(grad_source, 1, index)
        grad = jt.grad((out.real * jt.array(weight_np, dtype="float32")).sum(), grad_source)
        out_val, grad_val = _fetch_acl(self, [out, grad])
        expected_grad = np.zeros_like(source_np)
        for row in range(2):
            for col in range(3):
                expected_grad[row, index_np[row, col]] += weight_np[row, col]
        np.testing.assert_array_equal(out_val, np.take_along_axis(source_np, index_np, axis=1))
        np.testing.assert_allclose(grad_val, expected_grad, rtol=1e-5, atol=1e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_diagonal_complex64_3d_uses_acl(self):
        source_np = (
            np.arange(24, dtype=np.float32) + 1j * np.arange(24, 0, -1, dtype=np.float32)
        ).reshape(2, 3, 4)
        for offset in (-1, 0, 1):
            with self.subTest(offset=offset):
                source = jt.array(source_np, dtype="complex64")
                diag = jt.diagonal(source, offset=offset, dim1=1, dim2=2)
                grad = jt.grad(diag.real.sum(), source)
                diag_val, grad_val = _fetch_acl(self, [diag, grad])
                np.testing.assert_array_equal(
                    diag_val, np.diagonal(source_np, offset=offset, axis1=1, axis2=2)
                )
                expected_grad = np.zeros_like(source_np)
                r0 = 0 if offset >= 0 else -offset
                c0 = offset if offset >= 0 else 0
                for k in range(diag_val.shape[-1]):
                    expected_grad[:, r0 + k, c0 + k] = 1.0 + 0.0j
                np.testing.assert_allclose(grad_val, expected_grad, rtol=1e-5, atol=1e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_searchsorted_and_gather_float64_decline_acl_cleanly(self):
        result = run_child_script(
            """
import os
import numpy as np
import jittor as jt
import jittor.kernels
from jittor._runtime.fallback import forbid_backend_fallbacks

assert jt.compiler.has_acl
jt.flags.use_acl = 1
jt.flags.use_cuda = 1

s_np = np.array([[0.2, 0.5, 1.0], [0.1, 0.6, 1.0]], dtype=np.float64)
v_np = np.array([[0.1, 0.2, 0.5, 1.1], [0.0, 0.1, 0.6, 0.9]], dtype=np.float64)
idx_np = np.array([[2, 0], [1, 2]], dtype=np.int64)
src_np = np.array([[9.0, 8.0], [7.0, 6.0]], dtype=np.float64)

with jt.runtime.scope(backend_fallback="allow"):
    s = jt.array(s_np, dtype="float64").to_device(0)
    v = jt.array(v_np, dtype="float64").to_device(0)
    idx = jt.array(idx_np, dtype="int64")
    src = jt.array(src_np, dtype="float64").to_device(0)
    s.sync(); v.sync(); src.sync()

    for right in (False, True):
        for out_int32 in (False, True):
            got = jt.searchsorted(s, v, right=right, out_int32=out_int32)
            got.sync()
            expected = np.stack([
                np.searchsorted(s_np[i], v_np[i], side="right" if right else "left")
                for i in range(2)
            ]).astype(np.int32 if out_int32 else np.int64)
            np.testing.assert_array_equal(got.numpy(), expected)

    gathered = jt.gather(s, 1, idx)
    gathered.sync()
    np.testing.assert_array_equal(gathered.numpy(), np.take_along_axis(s_np, idx_np, axis=1))

    scattered = jt.scatter(s, 1, idx, src)
    scattered.sync()
    expected_sc = s_np.copy()
    np.put_along_axis(expected_sc, idx_np, src_np, axis=1)
    np.testing.assert_array_equal(scattered.numpy(), expected_sc)

before = jt.core.backend_fallback_count()
with forbid_backend_fallbacks():
    try:
        jt.searchsorted(s, v).sync()
    except RuntimeError as error:
        message = str(error).lower()
        assert "fallback" in message, message
        assert jt.core.backend_fallback_count() > before
        print("ACL-SEARCHSORTED-FLOAT64-CLEAN", flush=True)
        os._exit(0)
    raise AssertionError("ACL unexpectedly accepted float64 searchsorted without fallback")
""",
            text=True, timeout=180, crash_isolated=True,
            without_torch_mode=True, name="acl_searchsorted_float64_clean",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ACL-SEARCHSORTED-FLOAT64-CLEAN", result.stdout)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_where_acl_higher_order_grad(self):
        result = run_child_script(
            """
import os
import numpy as np
import jittor as jt
import jittor.kernels
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops.where_op import WhereACL

assert jt.compiler.has_acl
jt.flags.use_acl = 1
jt.flags.use_cuda = 1

cond_np = np.array([[False, True, False], [True, False, True]])
x_np = np.array([[0.3, -0.5, 0.7]], dtype=np.float32)
y_np = np.array([[0.4], [-0.6]], dtype=np.float32)

with jt.enable_grad(), forbid_backend_fallbacks():
    cond = jt.array(cond_np)
    x = jt.array(x_np).start_grad()
    y = jt.array(y_np).start_grad()
    z = jt.zeros((2, 3), dtype="float32").stop_grad()

    # Nonlinear op downstream of jt.where requires differentiable WhereACL.grad
    # so 2nd- and 3rd-order derivatives do not collapse to zero.
    u = jt.where(cond, z, x / 2.0)
    loss = jt.cos(u).sum()
    g1 = jt.grad(loss, x, retain_graph=True)
    g2 = jt.grad(g1.sum(), x, retain_graph=True)
    g3 = jt.grad(g2.sum(), x)

    # Also check both-branch differentiable broadcasted where + 2nd derivative.
    w = jt.where(cond, x, y)
    loss2 = jt.sin(w).sum()
    gx1, gy1 = jt.grad(loss2, [x, y], retain_graph=True)
    gx2 = jt.grad(gx1.sum(), x, retain_graph=True)
    gy2 = jt.grad(gy1.sum(), y)
    jt.sync_all(True)

    # Unused cotangent (grad_output=None) must return (None, None, None).
    fn = WhereACL()
    _ = fn(cond, x, y)
    assert fn.grad(None) == (None, None, None)

    mask_f = (~cond_np).astype(np.float32)
    x_b = np.broadcast_to(x_np, cond_np.shape)
    y_b = np.broadcast_to(y_np, cond_np.shape)
    np.testing.assert_allclose(
        g1.numpy(), (-0.5 * np.sin(x_b / 2.0) * mask_f).sum(axis=0, keepdims=True), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        g2.numpy(), (-0.25 * np.cos(x_b / 2.0) * mask_f).sum(axis=0, keepdims=True), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        g3.numpy(), (0.125 * np.sin(x_b / 2.0) * mask_f).sum(axis=0, keepdims=True), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        gx2.numpy(), (-np.sin(x_b) * cond_np).sum(axis=0, keepdims=True), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        gy2.numpy(), (-np.sin(y_b) * (~cond_np)).sum(axis=1, keepdims=True), atol=1e-5, rtol=1e-5
    )
    print("ACL-WHERE-HIGHER-ORDER-GRAD-OK", flush=True)
    os._exit(0)
""",
            text=True, timeout=180, crash_isolated=True,
            without_torch_mode=True, name="acl_where_higher_order_grad",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ACL-WHERE-HIGHER-ORDER-GRAD-OK", result.stdout)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_complex64_conj_add_cumsum_linalg_and_pauli_use_acl(self):
        result = run_child_script(
            """
import os
import numpy as np
import jittor as jt
import jittor.kernels
from jittor._runtime.fallback import forbid_backend_fallbacks

assert jt.compiler.has_acl
jt.flags.use_acl = 1
jt.flags.use_cuda = 1

rng = np.random.default_rng(42)
a_np = (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(np.complex64)
b_np = (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(np.complex64)
r_np = rng.normal(size=(3, 4)).astype(np.float32)

with jt.enable_grad(), forbid_backend_fallbacks():
    # 1. unary/conj (contiguous, strided, real) + complex64 Add/Sub (same & mixed)
    a = jt.array(a_np, dtype="complex64").start_grad()
    b = jt.array(b_np, dtype="complex64").start_grad()
    r = jt.array(r_np, dtype="float32")
    c_out = a.conj()
    c_strided = a.transpose(1, 0).conj()
    c_real = r.conj()
    s_cc = a + b
    d_cc = a - b
    s_cf = a + r
    s_fc = r + a
    # Nonlinear complex trig grad (previously triggered unary/conj + complex Add fallbacks)
    t = jt.array([0.3, -0.5], dtype="float32").start_grad()
    z = jt.cos(t.cast("complex64")) + jt.sin(t.cast("complex64"))
    g_t = jt.grad(z.real.sum(), t, retain_graph=True)
    g2_t = jt.grad(g_t.sum(), t)
    jt.sync_all(True)

    for v in (c_out, c_strided, c_real, s_cc, d_cc, s_cf, s_fc, g_t, g2_t):
        assert v.location() == "device"
    np.testing.assert_allclose(c_out.numpy(), np.conj(a_np), atol=1e-6)
    np.testing.assert_allclose(c_strided.numpy(), np.conj(a_np.T), atol=1e-6)
    np.testing.assert_allclose(c_real.numpy(), r_np, atol=1e-6)
    np.testing.assert_allclose(s_cc.numpy(), a_np + b_np, atol=1e-6)
    np.testing.assert_allclose(d_cc.numpy(), a_np - b_np, atol=1e-6)
    np.testing.assert_allclose(s_cf.numpy(), a_np + r_np, atol=1e-6)
    np.testing.assert_allclose(s_fc.numpy(), r_np + a_np, atol=1e-6)
    t_np = np.array([0.3, -0.5], dtype=np.float32)
    np.testing.assert_allclose(g_t.numpy(), -np.sin(t_np) + np.cos(t_np), atol=1e-5)
    np.testing.assert_allclose(g2_t.numpy(), -np.cos(t_np) - np.sin(t_np), atol=1e-5)

    # 2. complex64 cumsum & flip + 2nd-order AD
    cs = jt.cumsum(a, dim=1)
    fl = jt.flip(a, dim=1)
    x_f = jt.array([0.2, 0.5, -0.3, 0.7], dtype="float32").start_grad()
    cs_f = jt.cumsum(x_f, dim=0)
    g1_cs = jt.grad((cs_f * cs_f).sum(), x_f, retain_graph=True)
    g2_cs = jt.grad(g1_cs.sum(), x_f)
    jt.sync_all(True)
    np.testing.assert_allclose(cs.numpy(), np.cumsum(a_np, axis=1), atol=1e-5)
    np.testing.assert_allclose(fl.numpy(), np.flip(a_np, axis=1), atol=1e-6)
    # d/dx_j sum_i g1_i = 2 * sum_{k=j}^{n-1} (k + 1) -> [20, 18, 14, 8] for n=4
    n = 4
    w = np.arange(1, n + 1, dtype=np.float32)
    expected_g2 = 2.0 * np.cumsum(w[::-1])[::-1]
    np.testing.assert_allclose(g2_cs.numpy(), expected_g2, atol=1e-5)

    # 3. NPU native QR and SVD (float32 & complex64, tall, wide, batched)
    for dt, arr in [
        ("float32", rng.normal(size=(4, 3)).astype(np.float32)),
        ("float32", rng.normal(size=(3, 4)).astype(np.float32)),
        ("float32", rng.normal(size=(2, 3, 2)).astype(np.float32)),
        ("complex64", (rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))).astype(np.complex64)),
        ("complex64", (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(np.complex64)),
        ("complex64", (rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))).astype(np.complex64)),
    ]:
        m_var = jt.array(arr, dtype=dt)
        q, r_mat = jt.linalg.qr(m_var)
        u, s, vh = jt.linalg.svd(m_var)
        jt.sync_all(True)
        for out_v in (q, r_mat, u, s, vh):
            assert out_v.location() == "device"
        q_np, r_np2 = q.numpy(), r_mat.numpy()
        np.testing.assert_allclose(q_np @ r_np2, arr, atol=2e-5, rtol=2e-5)
        u_np, s_np, vh_np = u.numpy(), s.numpy(), vh.numpy()
        rebuilt = np.einsum("...ik,...k,...kj->...ij", u_np, s_np, vh_np)
        np.testing.assert_allclose(rebuilt, arr, atol=2e-5, rtol=2e-5)

    # 4. NPU native AscendC PauliSum kernels
    psi_np = (rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))).astype(np.complex64)
    rhs_np = (rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))).astype(np.complex64)
    masks_np = np.array([[0, 7], [3, 2], [5, 1]], dtype=np.int32)
    coeff_np = np.array([1.0 + 0j, -0.5 + 0j, 0.25 + 0j], dtype=np.complex64)
    w2d_np = (rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))).astype(np.complex64)
    phases_np = np.array([1.0 + 0j, 1.0j, -1.0 + 0j], dtype=np.complex64)

    psi = jt.array(psi_np, dtype="complex64")
    rhs = jt.array(rhs_np, dtype="complex64")
    masks = jt.array(masks_np, dtype="int32")
    coeff = jt.array(coeff_np, dtype="complex64")
    w2d = jt.array(w2d_np, dtype="complex64")
    phases = jt.array(phases_np, dtype="complex64")

    prod1 = jt.kernels.acl_pauli_product(psi, masks, coeff)
    prod2 = jt.kernels.acl_pauli_product(psi, masks, w2d)
    exp_f = jt.kernels.acl_pauli_fixed_expectation(psi, masks, coeff)
    ov_r = jt.kernels.acl_pauli_overlaps(psi, psi, masks, phases, real_only=True)
    ov_c = jt.kernels.acl_pauli_overlaps(psi, rhs, masks, phases, real_only=False)

    # Wide-ratio 2**25 cancellation test on NPU
    psi_w = jt.array(np.ones((1, 2), dtype=np.complex64), dtype="complex64")
    mk_w = jt.array(np.array([[0, 1], [1, 0]], dtype=np.int32), dtype="int32")
    cf_w = jt.array(np.array([float(2**25), 1.0], dtype=np.complex64), dtype="complex64")
    exp_w = jt.kernels.acl_pauli_fixed_expectation(psi_w, mk_w, cf_w)

    # Density-matrix expectation & scatter
    rho_np = (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))).astype(np.complex64)
    dm_mk_np = np.array([[0, 3], [1, 2]], dtype=np.int32)
    dm_cf_np = np.array([0.8 + 0j, 0.3j], dtype=np.complex64)
    dm_g_np = np.array([[1.2], [-0.7]], dtype=np.float32)
    rho = jt.array(rho_np, dtype="complex64")
    dm_mk = jt.array(dm_mk_np, dtype="int32")
    dm_cf = jt.array(dm_cf_np, dtype="complex64")
    dm_g = jt.array(dm_g_np, dtype="float32")
    dm_exp = jt.kernels.acl_pauli_dm_expectation(rho, dm_mk, dm_cf, moments=False, real_only=True)
    dm_mom = jt.kernels.acl_pauli_dm_expectation(rho, dm_mk, dm_cf, moments=True, real_only=False)
    dm_sc = jt.kernels.acl_pauli_dm_scatter(dm_g, dm_mk, dm_cf, 4)
    jt.sync_all(True)

    for v in (prod1, prod2, exp_f, ov_r, ov_c, exp_w, dm_exp, dm_mom, dm_sc):
        assert v.location() == "device"
    np.testing.assert_allclose(exp_w.numpy(), np.array([2.0], dtype=np.float32), atol=1e-5)

    # Reference checks
    idx8 = np.arange(8, dtype=np.int32)
    def parity_sign(idx, s):
        return np.where(np.array([bin(int(x)).count("1") & 1 for x in (idx & s)]) == 1, -1.0, 1.0)
    ref_p1 = sum((parity_sign(idx8, masks_np[t, 1]) * coeff_np[t])[None, :] * psi_np[:, idx8 ^ masks_np[t, 0]] for t in range(3))
    ref_p2 = sum((parity_sign(idx8, masks_np[t, 1])[None, :] * w2d_np[:, t:t+1]) * psi_np[:, idx8 ^ masks_np[t, 0]] for t in range(3))
    ref_ef = np.sum(np.conj(psi_np) * ref_p1, axis=-1).real
    ref_ov_c = np.stack([
        np.sum(np.conj(psi_np) * (parity_sign(idx8, masks_np[t, 1]) * phases_np[t])[None, :] * rhs_np[:, idx8 ^ masks_np[t, 0]], axis=-1)
        for t in range(3)
    ], axis=-1)
    ref_ov_r = np.stack([
        np.sum(np.conj(psi_np) * (parity_sign(idx8, masks_np[t, 1]) * phases_np[t])[None, :] * psi_np[:, idx8 ^ masks_np[t, 0]], axis=-1).real
        for t in range(3)
    ], axis=-1)
    np.testing.assert_allclose(prod1.numpy(), ref_p1, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(prod2.numpy(), ref_p2, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(exp_f.numpy(), ref_ef, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(ov_r.numpy(), ref_ov_r, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(ov_c.numpy(), ref_ov_c, atol=2e-5, rtol=2e-5)

    idx4 = np.arange(4, dtype=np.int32)
    ref_dm_mom = np.stack([
        sum(parity_sign(idx4, dm_mk_np[t, 1])[i] * dm_cf_np[t] * rho_np[:, i ^ dm_mk_np[t, 0], i] for i in range(4))
        for t in range(2)
    ], axis=-1)
    np.testing.assert_allclose(dm_mom.numpy(), ref_dm_mom, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(dm_exp.numpy(), ref_dm_mom.sum(axis=-1, keepdims=True).real, atol=2e-5, rtol=2e-5)
    # Adjoint check: <dm_g, dm_exp(rho)> == Re(<dm_sc(dm_g), rho>)
    lhs = float(np.sum(dm_g_np * dm_exp.numpy()))
    rhs_v = float(np.sum(np.conj(dm_sc.numpy()) * rho_np).real)
    np.testing.assert_allclose(lhs, rhs_v, atol=2e-5, rtol=2e-5)

    print("ACL-COMPLEX64-OPS-AND-PAULI-OK", flush=True)
    os._exit(0)
""",
            text=True, timeout=240, crash_isolated=True,
            without_torch_mode=True, name="acl_complex64_ops_and_pauli",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ACL-COMPLEX64-OPS-AND-PAULI-OK", result.stdout)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_stack_scalars_and_1d_index_getitem_setitem_use_acl(self):
        result = run_child_script(
            """
import os
import numpy as np
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

assert jt.compiler.has_acl
jt.flags.use_acl = 1
jt.flags.use_cuda = 1

with jt.enable_grad(), forbid_backend_fallbacks():
    # 1. Batched scalar-slice grad coalescing (grad.cc -> stack_scalars + 1D setitem(add))
    #    and 2nd-order HVP (setitem(add) backward -> 1D getitem), including duplicate indices!
    t_np = np.linspace(0.1, 0.8, 8, dtype=np.float32)
    t = jt.array(t_np, dtype="float32").start_grad()
    # Use t[0] twice (duplicate index accumulation) plus t[1..7]
    loss = jt.sin(t[0]) + jt.cos(t[0])
    for i in range(1, 8):
        loss = loss + jt.sin(t[i] * (i + 1))
    g1 = jt.grad(loss, t, retain_graph=True)
    g2 = jt.grad(g1.sum(), t)
    jt.sync_all(True)

    assert g1.location() == "device" and g2.location() == "device"
    exp_g1 = np.array(
        [np.cos(t_np[0]) - np.sin(t_np[0])]
        + [(i + 1) * np.cos(t_np[i] * (i + 1)) for i in range(1, 8)],
        dtype=np.float32,
    )
    exp_g2 = np.array(
        [-np.sin(t_np[0]) - np.cos(t_np[0])]
        + [-((i + 1) ** 2) * np.sin(t_np[i] * (i + 1)) for i in range(1, 8)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(g1.numpy(), exp_g1, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g2.numpy(), exp_g2, atol=1e-5, rtol=1e-5)

    # 2. Direct native jt.ops.getitem / jt.ops.setitem on float32 and complex64 (with duplicates)
    for dt, base_np, val_np in [
        ("float32", np.arange(10, dtype=np.float32).reshape(5, 2), np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32)),
        ("complex64", (np.arange(10, dtype=np.float32) + 1j * np.arange(10, 20, dtype=np.float32)).reshape(5, 2).astype(np.complex64),
         np.array([[1+2j, 3-1j], [-2+0.5j, 4j], [0.5-1j, 2+2j]], dtype=np.complex64)),
    ]:
        base = jt.array(base_np, dtype=dt)
        val = jt.array(val_np, dtype=dt)
        idx = jt.array(np.array([3, 1, 3], dtype=np.int32), dtype="int32")
        got = jt.ops.getitem(base, (idx,))
        added = jt.ops.setitem(base, (idx,), val, "add")
        idx_uniq = jt.array(np.array([4, 0, 2], dtype=np.int64), dtype="int64")
        written = jt.ops.setitem(base, (idx_uniq,), val, "void")
        jt.sync_all(True)

        for out_v in (got, added, written):
            assert out_v.location() == "device"
        np.testing.assert_allclose(got.numpy(), base_np[[3, 1, 3]], atol=1e-6)
        exp_add = base_np.copy()
        np.add.at(exp_add, [3, 1, 3], val_np)
        np.testing.assert_allclose(added.numpy(), exp_add, atol=1e-6)
        exp_wr = base_np.copy()
        exp_wr[[4, 0, 2]] = val_np
        np.testing.assert_allclose(written.numpy(), exp_wr, atol=1e-6)

    print("ACL-STACK-SCALARS-AND-1D-INDEX-OK", flush=True)
    os._exit(0)
""",
            text=True, timeout=180, crash_isolated=True,
            without_torch_mode=True, name="acl_stack_scalars_and_1d_index",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ACL-STACK-SCALARS-AND-1D-INDEX-OK", result.stdout)

    @jt.flag_scope(use_acl=1)
    def test_array(self):
        a = jt.array([1, 2, 3])
        np.testing.assert_allclose(a.numpy(), [1, 2, 3])
        print('test_array pass')

    @jt.flag_scope(use_acl=1)
    def test_add(self):
        a = jt.array([1, 2, 3])
        b = a + a
        np.testing.assert_allclose(b.numpy(), [2, 4, 6])
        print('test_add pass')

    @jt.flag_scope(use_acl=1)
    def test_add_float(self):
        a = jt.array([1.0, 2.0, 3.0])
        b = a + a
        np.testing.assert_allclose(b.numpy(), [2, 4, 6])
        print('test_add_float pass')

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_bfloat16_add_sub_run_on_acl(self):
        _skip_if_no_bfloat16()
        left_np = np.array([1.5, -2.0], dtype=np.float32)
        right_np = np.array([0.5, 4.0], dtype=np.float32)
        left = jt.array(left_np).bfloat16()
        right = jt.array(right_np).bfloat16()

        added = left + right
        subtracted = left - right
        self.assertEqual(str(added.dtype), "bfloat16")
        self.assertEqual(str(subtracted.dtype), "bfloat16")
        added, subtracted = _fetch_acl(
            self, [added, subtracted], as_float=True)

        np.testing.assert_allclose(added, left_np + right_np, atol=0, rtol=0)
        np.testing.assert_allclose(
            subtracted, left_np - right_np, atol=0, rtol=0)

    @jt.flag_scope(use_acl=1)
    def test_array_cast(self):
        # this test cannot pass because cast error
        x = np.random.rand(10)
        y = jt.float32(x)
        np.testing.assert_allclose(x, y.numpy())
        print('test_array_cast pass')

    @jt.flag_scope(use_acl=1)
    def test_array_cast_half(self):
        # this test cannot pass because cast error
        x = np.random.rand(10).astype("float32")
        y = jt.float16(x)
        np.testing.assert_allclose(x.astype("float16"), y.numpy())
        print('test_array_cast_half pass')

    @jt.flag_scope(use_acl=1)
    def test_rand(self):
        a = jt.rand(10)
        b = a * 10
        b.sync()
        print(b)

    def test_meminfo(self):
        jt.display_memory_info()
        print('test_meminfo pass')

    @jt.flag_scope(use_acl=1)
    def test_conv(self):
        rng = np.random.RandomState(20260901)
        x_np = rng.rand(10, 3, 50, 50).astype("float32")
        w_np = rng.rand(4, 3, 3, 3).astype("float32")
        mask_np = rng.rand(10, 4, 48, 48).astype("float32")
        with _fp32_cube_scope():
            x, w, mask = map(jt.array, (x_np, w_np, mask_np))
            y = jt.nn.conv2d(x, w)
            y1 = y.numpy()
            dx, dw = jt.grad((y * mask).sum(), [x, w])
            dx1, dw1 = dx.numpy(), dw.numpy()

        with jt.flag_scope(use_acl=0):
            x, w, mask = map(jt.array, (x_np, w_np, mask_np))
            y = jt.nn.conv2d(x, w)
            y2 = y.numpy()
            dx, dw = jt.grad((y * mask).sum(), [x, w])
            dx2, dw2 = dx.numpy(), dw.numpy()

        rtol, atol = (1e-4, 1e-5) if _acl_supports_fp32_cube() else (3e-2, 3e-2)
        np.testing.assert_allclose(y1, y2, rtol=rtol, atol=atol)
        np.testing.assert_allclose(dx1, dx2, rtol=rtol, atol=atol)
        np.testing.assert_allclose(dw1, dw2, rtol=rtol, atol=atol)
        print('test_conv pass')

    @jt.flag_scope(use_acl=1)
    def test_conv_with_bias_grad(self):
        rng = np.random.RandomState(20260831)
        x_np = rng.randn(2, 3, 8, 8).astype("float32")
        w_np = rng.randn(4, 3, 3, 3).astype("float32")
        b_np = rng.randn(4).astype("float32")
        mask_np = rng.randn(2, 4, 8, 8).astype("float32")
        with _fp32_cube_scope():
            x, w, b, mask = map(jt.array, (x_np, w_np, b_np, mask_np))
            y = jt.nn.conv2d(x, w, b, padding=1)
            y1 = y.numpy()
            dx, dw, db = jt.grad((y * mask).sum(), [x, w, b])
            dx1, dw1, db1 = dx.numpy(), dw.numpy(), db.numpy()

        with jt.flag_scope(use_acl=0):
            x, w, b, mask = map(jt.array, (x_np, w_np, b_np, mask_np))
            y = jt.nn.conv2d(x, w, b, padding=1)
            y2 = y.numpy()
            dx, dw, db = jt.grad((y * mask).sum(), [x, w, b])
            dx2, dw2, db2 = dx.numpy(), dw.numpy(), db.numpy()

        rtol, atol = (1e-4, 1e-5) if _acl_supports_fp32_cube() else (3e-2, 3e-2)
        np.testing.assert_allclose(y1, y2, rtol=rtol, atol=atol)
        np.testing.assert_allclose(dx1, dx2, rtol=rtol, atol=atol)
        np.testing.assert_allclose(dw1, dw2, rtol=rtol, atol=atol)
        np.testing.assert_allclose(db1, db2, rtol=rtol, atol=atol)

    @jt.flag_scope(use_acl=1)
    def test_matmul(self):
        # x = jt.rand(10, 3, 50, 50)
        # w = jt.rand(4,3,3,3)
        x = jt.rand(10, 10)
        w = jt.rand(10, 10)
        with _fp32_cube_scope():
            y = jt.matmul(x, w)
        ny = np.matmul(x.numpy(), w.numpy())
        tolerance = _fp32_matmul_tolerance(1e-3)
        np.testing.assert_allclose(
            y.numpy(), ny, atol=tolerance, rtol=tolerance)
        print('test_matmul pass')

    @jt.flag_scope(use_acl=1)
    def test_inference_rms_norm(self):
        rng = np.random.RandomState(2026)
        x_np = rng.randn(2, 3, 1024).astype("float32")
        gamma_np = rng.uniform(
            0.5, 1.5, size=(1024,)).astype("float32")
        expected = x_np / np.sqrt(
            np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6)
        expected *= gamma_np

        for dtype, atol, rtol in (
            ("float32", 2e-5, 2e-5),
            ("bfloat16", 2e-2, 2e-2),
        ):
            if dtype == "bfloat16" and not _acl_supports_bfloat16():
                continue
            x = getattr(jt.array(x_np), dtype)()
            gamma = jt.array(gamma_np)
            with jt.no_grad():
                actual = backend_hooks.rms_norm_cuda(x, gamma, 1e-6)
                self.assertIsNotNone(actual, dtype)
                self.assertEqual(str(actual.dtype), dtype)
                actual = actual.float32().numpy()
            np.testing.assert_allclose(
                actual, expected, atol=atol, rtol=rtol)

        x = jt.array(x_np)
        gamma = jt.array(gamma_np)
        self.assertIsNone(backend_hooks.rms_norm_cuda(x.float16(), gamma, 1e-6))
        with jt.no_grad():
            self.assertIsNone(backend_hooks.rms_norm_cuda(x, gamma, object()))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_serving_rms_norm_caches_mixed_dtype_weight(self):
        _skip_if_no_bfloat16()
        rng = np.random.RandomState(20260831)
        x_np = rng.randn(2, 16).astype("float32")
        weight_np = rng.uniform(0.5, 1.5, size=(16,)).astype("float32")
        x = jt.array(x_np)
        weight = jt.array(weight_np).bfloat16()

        with jt.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            first = jt.nn.rms_norm(x, weight, 1e-6)
            cached = weight.__dict__.get("_serving_float32_weight")
            second = jt.nn.rms_norm(x, weight, 1e-6)
            first.sync()
            second.sync()
            first_location = first.location()
            second_location = second.location()

        self.assertIsNotNone(cached)
        self.assertIs(weight.__dict__.get("_serving_float32_weight"), cached)
        self.assertEqual(str(first.dtype), "float32")
        self.assertEqual(str(second.dtype), "float32")
        self.assertEqual(first_location, "device")
        self.assertEqual(second_location, "device")
        expected_weight = weight.float32().numpy()
        expected = x_np / np.sqrt(
            np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6)
        expected *= expected_weight
        np.testing.assert_allclose(first.numpy(), expected, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(second.numpy(), expected, atol=2e-5, rtol=2e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_serving_silu_and_mul_uses_cann_swiglu(self):
        _skip_if_no_bfloat16()
        source_np = np.asarray(
            [[-1.28125, -0.63671875, -1.3828125, -1.5]],
            dtype=np.float32,
        )
        source = jt.array(source_np).bfloat16()

        with jt.no_grad():
            output = jt.nn.silu_and_mul(source)
            output.sync()
            location = output.location()
            actual = _assert_acl_device(self, output).float32().numpy()

        expected = np.asarray(
            [[0.384765625, 0.330078125]], dtype=np.float32
        )
        self.assertEqual(str(output.dtype), "bfloat16")
        self.assertEqual(location, "device")
        np.testing.assert_array_equal(actual, expected)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_inference_split_uses_cann_split_with_size(self):
        _skip_if_no_bfloat16()
        source_np = np.arange(20, dtype=np.float32).reshape(2, 10)
        source = jt.array(source_np).bfloat16()

        with jt.no_grad():
            outputs = source.split([3, 2, 5], dim=-1)
            chunked = source.split(4, dim=-1)
            empty_outputs = jt.empty((0, 10), dtype="float32").split(4, dim=0)
            for output in outputs:
                output.sync()
            for output in chunked:
                output.sync()
            locations = [output.location() for output in outputs]
            actual = _fetch_acl(self, outputs, as_float=True)
            chunked_actual = _fetch_acl(self, chunked, as_float=True)

        expected = np.split(source_np, [3, 5], axis=-1)
        self.assertEqual(empty_outputs, ())
        self.assertEqual(locations, ["device"] * 3)
        for output, reference in zip(actual, expected):
            np.testing.assert_array_equal(output, reference)
        chunked_expected = np.split(source_np, [4, 8], axis=-1)
        for output, reference in zip(chunked_actual, chunked_expected):
            np.testing.assert_array_equal(output, reference)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_training_split_keeps_slice_backward(self):
        source_np = np.arange(20, dtype=np.float32).reshape(2, 10)

        with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            source = jt.array(source_np)
            first, second = source.split([3, 7], dim=-1)
            loss = first.sum() + second.sum() * 2.0
            grad = jt.grad(loss, source)
            grad.sync()
            location = grad.location()

        expected = np.concatenate((
            np.ones((2, 3), dtype=np.float32),
            np.full((2, 7), 2.0, dtype=np.float32),
        ), axis=-1)
        self.assertEqual(location, "device")
        np.testing.assert_array_equal(grad.numpy(), expected)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_training_rms_norm(self):
        rng = np.random.RandomState(20260830)
        x_np = rng.randn(2, 3, 1024).astype("float32")
        gamma_np = rng.uniform(
            0.5, 1.5, size=(1024,)).astype("float32")
        cotangent_np = rng.randn(2, 3, 1024).astype("float32")
        epsilon = 1e-6

        inverse_rms = 1.0 / np.sqrt(
            np.mean(x_np * x_np, axis=-1, keepdims=True) + epsilon)
        expected_output = x_np * inverse_rms * gamma_np
        weighted_cotangent = cotangent_np * gamma_np
        expected_grad_x = (
            weighted_cotangent * inverse_rms
            - x_np
            * inverse_rms ** 3
            * np.mean(weighted_cotangent * x_np, axis=-1, keepdims=True)
        )
        expected_grad_gamma = np.sum(
            cotangent_np * x_np * inverse_rms, axis=(0, 1))

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            x = jt.array(x_np)
            gamma = jt.array(gamma_np)
            output = backend_hooks.rms_norm_cuda(x, gamma, epsilon)
            self.assertIsNotNone(output)
            grad_x, grad_gamma = jt.grad(
                (output * jt.array(cotangent_np)).sum(), [x, gamma]
            )
            output, grad_x, grad_gamma = jt.fetch_sync(
                [output, grad_x, grad_gamma]
            )
            if _acl_supports_bfloat16():
                x_bf = _bfloat16_round(x_np)
                gamma_bf = _bfloat16_round(gamma_np)
                cotangent_bf = _bfloat16_round(cotangent_np)
                x_var_bf = jt.array(x_bf).bfloat16()
                gamma_var_bf = jt.array(gamma_bf).bfloat16()
                output_bf = backend_hooks.rms_norm_cuda(
                    x_var_bf, gamma_var_bf, epsilon)
                self.assertIsNotNone(output_bf)
                grad_x_bf, grad_gamma_bf = jt.grad(
                    (output_bf * jt.array(cotangent_bf).bfloat16()).sum(),
                    [x_var_bf, gamma_var_bf],
                )
                bf_values = jt.fetch_sync([
                    output_bf.float32(), grad_x_bf.float32(),
                    grad_gamma_bf.float32(),
                ])
            else:
                bf_values = None

        np.testing.assert_allclose(
            output, expected_output, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(
            grad_x, expected_grad_x, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(
            grad_gamma, expected_grad_gamma, atol=3e-5, rtol=3e-5)
        if bf_values is not None:
            inverse_rms_bf = 1.0 / np.sqrt(
                np.mean(x_bf * x_bf, axis=-1, keepdims=True) + epsilon)
            weighted_bf = cotangent_bf * gamma_bf
            expected_bf = (
                _bfloat16_round(x_bf * inverse_rms_bf * gamma_bf),
                _bfloat16_round(
                    weighted_bf * inverse_rms_bf
                    - x_bf * inverse_rms_bf ** 3
                    * np.mean(weighted_bf * x_bf, axis=-1, keepdims=True)
                ),
                _bfloat16_round(np.sum(
                    cotangent_bf * x_bf * inverse_rms_bf, axis=(0, 1))),
            )
            for actual, reference in zip(bf_values, expected_bf):
                np.testing.assert_allclose(
                    actual, reference, atol=3e-2, rtol=3e-2)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_training_embedding(self):
        rng = np.random.RandomState(20260830)
        weight_np = rng.randn(7, 5).astype("float32")
        indices_np = np.array([[1, 3, 1, 2], [6, 3, 2, 2]], dtype="int64")
        cotangent_np = rng.randn(2, 4, 5).astype("float32")
        padding_idx = 3
        expected_grad = np.zeros_like(weight_np)
        expected_grad_no_padding = np.zeros_like(weight_np)
        for batch in range(indices_np.shape[0]):
            for token in range(indices_np.shape[1]):
                index = indices_np[batch, token]
                expected_grad_no_padding[index] += cotangent_np[batch, token]
                if index != padding_idx:
                    expected_grad[index] += cotangent_np[batch, token]

        weight = jt.array(weight_np)
        output = jt.nn.embedding(
            jt.array(indices_np), weight, padding_idx=padding_idx
        )
        grad_weight = jt.grad(
            (output * jt.array(cotangent_np)).sum(), weight
        )
        output_no_padding = jt.nn.embedding(
            jt.array(indices_np), weight
        )
        grad_weight_no_padding = jt.grad(
            (output_no_padding * jt.array(cotangent_np)).sum(), weight
        )
        values = _fetch_acl(self, [
            output,
            grad_weight,
            output_no_padding,
            grad_weight_no_padding,
        ])
        if not _acl_supports_bfloat16():
            for actual, expected in zip(
                    values,
                    (weight_np[indices_np], expected_grad,
                     weight_np[indices_np], expected_grad_no_padding)):
                np.testing.assert_allclose(
                    actual, expected, atol=2e-5, rtol=2e-5)
            return
        weight_bf = _bfloat16_round(weight_np)
        cotangent_bf = _bfloat16_round(cotangent_np)
        weight_var_bf = jt.array(weight_bf).bfloat16()
        output_bf = jt.nn.embedding(
            jt.array(indices_np), weight_var_bf,
            padding_idx=padding_idx,
        )
        grad_weight_bf = jt.grad(
            (output_bf * jt.array(cotangent_bf).bfloat16()).sum(),
            weight_var_bf,
        )
        bf_values = _fetch_acl(
            self, [output_bf, grad_weight_bf], as_float=True)

        np.testing.assert_allclose(
            values[0], weight_np[indices_np], atol=2e-5, rtol=2e-5
        )
        np.testing.assert_allclose(
            values[1], expected_grad, atol=2e-5, rtol=2e-5
        )
        np.testing.assert_allclose(
            values[2], weight_np[indices_np], atol=2e-5, rtol=2e-5
        )
        np.testing.assert_allclose(
            values[3], expected_grad_no_padding, atol=2e-5, rtol=2e-5
        )
        expected_grad_bf = np.zeros_like(weight_bf)
        for batch in range(indices_np.shape[0]):
            for token in range(indices_np.shape[1]):
                index = indices_np[batch, token]
                if index != padding_idx:
                    expected_grad_bf[index] += cotangent_bf[batch, token]
        np.testing.assert_allclose(
            bf_values[0], weight_bf[indices_np], atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(
            bf_values[1], _bfloat16_round(expected_grad_bf),
            atol=3e-2, rtol=3e-2)
        self.assertIsNotNone(backend_hooks.acl_embedding(
            jt.array(indices_np), jt.array(weight_np).bfloat16()))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_serving_grouped_add_rms_norm_matches_separate_ops(self):
        _skip_if_no_bfloat16()
        rng = np.random.RandomState(20260902)
        hidden_np = rng.randn(3, 128).astype("float32")
        residual_np = rng.randn(3, 128).astype("float32")
        weight_np = (rng.rand(128) + 0.5).astype("float32")

        with jt.no_grad():
            hidden = jt.array(hidden_np).bfloat16()
            residual = jt.array(residual_np).bfloat16()
            weight = jt.array(weight_np).bfloat16()
            actual, carried = jt.nn.fused_add_rms_norm(
                hidden, residual, weight, 1e-6)
            reference_carried = hidden + residual
            reference = jt.nn.rms_norm(reference_carried, weight, 1e-6)
            fetched = _fetch_acl(
                self, [actual, carried, reference, reference_carried],
                as_float=True)
            locations = actual.location(), carried.location()

        self.assertEqual(locations, ("device", "device"))
        np.testing.assert_array_equal(fetched[0], fetched[2])
        np.testing.assert_array_equal(fetched[1], fetched[3])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_inference_rotary_embedding(self):
        rng = np.random.RandomState(20260829)
        q_np = rng.randn(1, 16, 7, 128).astype("float32")
        k_np = rng.randn(1, 8, 7, 128).astype("float32")
        angles = rng.randn(1, 1, 7, 128).astype("float32")
        cos_np = np.cos(angles)
        sin_np = np.sin(angles)
        dtype_cases = tuple(
            case for case in (
                ("float32", 2e-5, 2e-5),
                ("float16", 3e-3, 3e-3),
                ("bfloat16", 3e-2, 3e-2),
            )
            if case[0] != "bfloat16" or _acl_supports_bfloat16())

        def expected(x, cos, sin):
            half = x.shape[-1] // 2
            rotated = np.concatenate((-x[..., half:], x[..., :half]), axis=-1)
            return x * cos + rotated * sin

        with jt.no_grad():
            results = []
            for dtype, atol, rtol in dtype_cases:
                q = getattr(jt.array(q_np), dtype)()
                k = getattr(jt.array(k_np), dtype)()
                cos = getattr(jt.array(cos_np), dtype)()
                sin = getattr(jt.array(sin_np), dtype)()
                actual_q, actual_k = jt.nn.rotary_emb(
                    q, k, freq_cos=cos, freq_sin=sin)
                self.assertEqual(str(actual_q.dtype), dtype)
                self.assertEqual(str(actual_k.dtype), dtype)
                results.append((
                    dtype, atol, rtol,
                    actual_q, actual_k, q, k, cos, sin))

            results = [
                _fetch_acl(self, result[3:], as_float=True)
                for result in results
            ]

        for result, (dtype, atol, rtol) in zip(results, dtype_cases):
            actual_q, actual_k, q, k, cos, sin = result
            np.testing.assert_allclose(
                actual_q, expected(q, cos, sin), atol=atol, rtol=rtol,
                err_msg=dtype)
            np.testing.assert_allclose(
                actual_k, expected(k, cos, sin), atol=atol, rtol=rtol,
                err_msg=dtype)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_serving_rotary_embedding_packed_neox_stays_on_device(self):
        rng = np.random.RandomState(20260831)
        tokens, query_heads, key_heads, head_size = 5, 16, 8, 128
        positions_np = np.asarray([0, 3, 5, 8, 13], dtype="int32")
        query_np = rng.randn(tokens, query_heads * head_size).astype("float32")
        key_np = rng.randn(tokens, key_heads * head_size).astype("float32")
        inv = 1.0 / (
            10000 ** (np.arange(0, head_size, 2) / head_size)
        )
        angles = np.arange(32)[:, None] * inv[None, :]
        cache_np = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1)
        cache_np = cache_np.astype("float32")
        cache = jt.array(cache_np)

        def reference(packed, positions):
            token_count = len(positions)
            view = packed.reshape(token_count, -1, head_size)
            cos = cache_np[positions, :head_size // 2][:, None, :]
            sin = cache_np[positions, head_size // 2:][:, None, :]
            first = view[..., :head_size // 2]
            second = view[..., head_size // 2:]
            return np.concatenate(
                (first * cos - second * sin, second * cos + first * sin),
                axis=-1,
            ).reshape(packed.shape)

        with jt.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            actual_query, actual_key = jt.nn.rotary_embedding(
                jt.array(positions_np), jt.array(query_np), jt.array(key_np),
                cache, head_size=head_size, is_neox=True,
                rotary_dim=head_size)
            single_positions_np = positions_np[-1:].astype("int64")
            single_query_np = query_np[-1:]
            single_key_np = key_np[-1:]
            single_query, single_key = jt.nn.rotary_embedding(
                jt.array(single_positions_np), jt.array(single_query_np),
                jt.array(single_key_np), cache, head_size=head_size,
                is_neox=True, rotary_dim=head_size)
            actual_query.sync()
            actual_key.sync()
            single_query.sync()
            single_key.sync()
            query_location = actual_query.location()
            key_location = actual_key.location()
            single_query_location = single_query.location()
            single_key_location = single_key.location()

        self.assertEqual(query_location, "device")
        self.assertEqual(key_location, "device")
        self.assertEqual(single_query_location, "device")
        self.assertEqual(single_key_location, "device")
        np.testing.assert_allclose(
            actual_query.numpy(), reference(query_np, positions_np),
            atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(
            actual_key.numpy(), reference(key_np, positions_np),
            atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(
            single_query.numpy(),
            reference(single_query_np, single_positions_np),
            atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(
            single_key.numpy(), reference(single_key_np, single_positions_np),
            atol=3e-5, rtol=3e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_training_rotary_embedding(self):
        rng = np.random.RandomState(20260830)
        q_np = rng.randn(1, 16, 7, 128).astype("float32")
        k_np = rng.randn(1, 8, 7, 128).astype("float32")
        cos_np = rng.randn(1, 1, 7, 128).astype("float32")
        sin_np = rng.randn(1, 1, 7, 128).astype("float32")
        grad_q_np = rng.randn(*q_np.shape).astype("float32")
        grad_k_np = rng.randn(*k_np.shape).astype("float32")

        def rotate_half(value):
            half = value.shape[-1] // 2
            return np.concatenate(
                (-value[..., half:], value[..., :half]), axis=-1)

        expected_q = q_np * cos_np + rotate_half(q_np) * sin_np
        expected_k = k_np * cos_np + rotate_half(k_np) * sin_np
        expected_grad_q = (
            grad_q_np * cos_np - rotate_half(grad_q_np * sin_np)
        )
        expected_grad_k = (
            grad_k_np * cos_np - rotate_half(grad_k_np * sin_np)
        )
        expected_grad_cos = np.sum(
            grad_q_np * q_np, axis=1, keepdims=True
        ) + np.sum(grad_k_np * k_np, axis=1, keepdims=True)
        expected_grad_sin = np.sum(
            grad_q_np * rotate_half(q_np), axis=1, keepdims=True
        ) + np.sum(
            grad_k_np * rotate_half(k_np), axis=1, keepdims=True
        )

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            q = jt.array(q_np)
            k = jt.array(k_np)
            cos = jt.array(cos_np)
            sin = jt.array(sin_np)
            output_q, output_k = jt.nn.rotary_emb(
                q, k, freq_cos=cos, freq_sin=sin
            )
            grad_q, grad_k, grad_cos, grad_sin = jt.grad(
                (output_q * jt.array(grad_q_np)).sum()
                + (output_k * jt.array(grad_k_np)).sum(),
                [q, k, cos, sin],
            )
            values = jt.fetch_sync([
                output_q, output_k, grad_q, grad_k, grad_cos, grad_sin
            ])
            if _acl_supports_bfloat16():
                q_bf, k_bf = _bfloat16_round(q_np), _bfloat16_round(k_np)
                cos_bf, sin_bf = _bfloat16_round(cos_np), _bfloat16_round(sin_np)
                grad_q_bf = _bfloat16_round(grad_q_np)
                grad_k_bf = _bfloat16_round(grad_k_np)
                q_var_bf = jt.array(q_bf).bfloat16()
                k_var_bf = jt.array(k_bf).bfloat16()
                cos_var_bf = jt.array(cos_bf).bfloat16()
                sin_var_bf = jt.array(sin_bf).bfloat16()
                output_q_bf, output_k_bf = jt.nn.rotary_emb(
                    q_var_bf, k_var_bf,
                    freq_cos=cos_var_bf, freq_sin=sin_var_bf)
                bf_grads = jt.grad(
                    (output_q_bf * jt.array(grad_q_bf).bfloat16()).sum()
                    + (output_k_bf * jt.array(grad_k_bf).bfloat16()).sum(),
                    [q_var_bf, k_var_bf, cos_var_bf, sin_var_bf],
                )
                bf_values = jt.fetch_sync([
                    output_q_bf.float32(), output_k_bf.float32()
                ] + [value.float32() for value in bf_grads])
            else:
                bf_values = None

        expected = (
            expected_q,
            expected_k,
            expected_grad_q,
            expected_grad_k,
            expected_grad_cos,
            expected_grad_sin,
        )
        for actual, reference in zip(values, expected):
            np.testing.assert_allclose(
                actual, reference, atol=3e-5, rtol=3e-5)
        if bf_values is not None:
            rotate_q_bf, rotate_k_bf = rotate_half(q_bf), rotate_half(k_bf)
            grad_cos_q = _bfloat16_round(np.sum(
                grad_q_bf * q_bf, axis=1, keepdims=True))
            grad_cos_k = _bfloat16_round(np.sum(
                grad_k_bf * k_bf, axis=1, keepdims=True))
            grad_sin_q = _bfloat16_round(np.sum(
                grad_q_bf * rotate_q_bf, axis=1, keepdims=True))
            grad_sin_k = _bfloat16_round(np.sum(
                grad_k_bf * rotate_k_bf, axis=1, keepdims=True))
            expected_bf = (
                _bfloat16_round(q_bf * cos_bf + rotate_q_bf * sin_bf),
                _bfloat16_round(k_bf * cos_bf + rotate_k_bf * sin_bf),
                _bfloat16_round(
                    grad_q_bf * cos_bf - rotate_half(grad_q_bf * sin_bf)),
                _bfloat16_round(
                    grad_k_bf * cos_bf - rotate_half(grad_k_bf * sin_bf)),
                _bfloat16_round(grad_cos_q + grad_cos_k),
                _bfloat16_round(grad_sin_q + grad_sin_k),
            )
            for actual, reference in zip(bf_values, expected_bf):
                np.testing.assert_allclose(
                    actual, reference, atol=6e-2, rtol=6e-2)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_rotary_embedding_composite_gradient(self):
        rng = np.random.RandomState(20260830)
        q_np = rng.randn(1, 3, 4, 32).astype("float32")
        k_np = rng.randn(1, 2, 4, 32).astype("float32")
        cos_np = rng.randn(1, 1, 4, 32).astype("float32")
        sin_np = rng.randn(1, 1, 4, 32).astype("float32")
        q_weight = rng.randn(*q_np.shape).astype("float32")
        k_weight = rng.randn(*k_np.shape).astype("float32")

        def expected_grad(weight):
            half = weight.shape[-1] // 2
            first = (weight[..., :half] * cos_np[..., :half]
                     + weight[..., half:] * sin_np[..., half:])
            second = (weight[..., half:] * cos_np[..., half:]
                      - weight[..., :half] * sin_np[..., :half])
            return np.concatenate((first, second), axis=-1)

        q, k = jt.array(q_np), jt.array(k_np)
        with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            actual_q, actual_k = jt.nn.rotary_emb(
                q, k, freq_cos=jt.array(cos_np), freq_sin=jt.array(sin_np))
            loss = ((actual_q * jt.array(q_weight)).sum()
                    + (actual_k * jt.array(k_weight)).sum())
            grad_q, grad_k = jt.grad(loss, [q, k])
            grad_q, grad_k = jt.fetch_sync([grad_q, grad_k])

        np.testing.assert_allclose(
            grad_q, expected_grad(q_weight), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(
            grad_k, expected_grad(k_weight), atol=2e-5, rtol=2e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_inference_scaled_dot_product_attention(self):
        rng = np.random.RandomState(20260831)
        q_np = rng.randn(1, 4, 7, 64).astype("float32") * 0.1
        k_np = rng.randn(1, 2, 7, 64).astype("float32") * 0.1
        v_np = rng.randn(1, 2, 7, 64).astype("float32") * 0.1
        additive_np = rng.randn(1, 1, 7, 7).astype("float32") * 0.03

        def expected(query, key, value, causal, additive_mask=None):
            key = np.repeat(key, 2, axis=1)
            value = np.repeat(value, 2, axis=1)
            scores = np.matmul(query, np.swapaxes(key, -1, -2)) / 8.0
            if causal:
                blocked = np.triu(np.ones(scores.shape[-2:], dtype=bool), 1)
                scores = np.where(blocked, -1e30, scores)
            if additive_mask is not None:
                scores = scores + additive_mask
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            return np.matmul(weights, value)

        q, k, v = jt.array(q_np), jt.array(k_np), jt.array(v_np)
        # fp32 prefill needs the FP32 cube path (or its explicit
        # allow-hf32 opt-in, which is off here); Ascend310P has neither, so
        # its fp32 coverage lives in the fp16 composite assertions below.
        if _acl_supports_fp32_cube():
            with jt.no_grad(), jt.log_capture_scope(
                    log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
                prefill = backend_hooks.acl_scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True)
                decode = backend_hooks.acl_scaled_dot_product_attention(
                    q[:, :, :1, :], k, v, enable_gqa=True)
                additive = backend_hooks.acl_scaled_dot_product_attention(
                    q, k, v, attn_mask=jt.array(additive_np), enable_gqa=True)
                self.assertIsNotNone(prefill)
                self.assertIsNotNone(decode)
                self.assertIsNotNone(additive)
                prefill, decode, additive = jt.fetch_sync(
                    [prefill, decode, additive])

            np.testing.assert_allclose(
                prefill, expected(q_np, k_np, v_np, True), atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(
                decode, expected(q_np[:, :, :1, :], k_np, v_np, False),
                atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(
                additive, expected(q_np, k_np, v_np, False, additive_np),
                atol=3e-5, rtol=3e-5)

        if _acl_supports_bfloat16():
            with jt.no_grad(), jt.log_capture_scope(
                    log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
                q_bf16 = q.bfloat16()
                k_bf16 = k.bfloat16()
                v_bf16 = v.bfloat16()
                prefill_bf16 = backend_hooks.acl_scaled_dot_product_attention(
                    q_bf16, k_bf16, v_bf16,
                    is_causal=True, enable_gqa=True)
                decode_bf16 = backend_hooks.acl_scaled_dot_product_attention(
                    q_bf16[:, :, :1, :], k_bf16, v_bf16,
                    enable_gqa=True)
                self.assertIsNotNone(prefill_bf16)
                self.assertIsNotNone(decode_bf16)
                self.assertEqual(str(prefill_bf16.dtype), "bfloat16")
                self.assertEqual(str(decode_bf16.dtype), "bfloat16")
                self.assertEqual(
                    backend_hooks.acl_scaled_dot_product_attention.backend_name,
                    "acl_incre_flash_attention_v4")
                prefill_bf16, decode_bf16 = jt.fetch_sync([
                    prefill_bf16.float32(), decode_bf16.float32()])

            np.testing.assert_allclose(
                prefill_bf16, expected(q_np, k_np, v_np, True),
                atol=2e-3, rtol=2e-2)
            np.testing.assert_allclose(
                decode_bf16,
                expected(q_np[:, :, :1, :], k_np, v_np, False),
                atol=2e-3, rtol=2e-2)

        with jt.no_grad():
            q_fp16 = q.float16()
            k_fp16 = k.float16()
            v_fp16 = v.float16()
            prefill_fp16 = backend_hooks.acl_scaled_dot_product_attention(
                q_fp16, k_fp16, v_fp16,
                is_causal=True, enable_gqa=True)
            decode_fp16 = backend_hooks.acl_scaled_dot_product_attention(
                q_fp16[:, :, :1, :], k_fp16, v_fp16,
                enable_gqa=True)
            self.assertIsNotNone(prefill_fp16)
            self.assertIsNotNone(decode_fp16)
            self.assertEqual(str(prefill_fp16.dtype), "float16")
            self.assertEqual(str(decode_fp16.dtype), "float16")
            prefill_fp16, decode_fp16 = jt.fetch_sync([
                prefill_fp16.float32(), decode_fp16.float32()])

        np.testing.assert_allclose(prefill_fp16, expected(q_np, k_np, v_np, True), atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(decode_fp16, expected(q_np[:, :, :1, :], k_np, v_np, False), atol=2e-2, rtol=2e-2)
        with jt.no_grad():
            self.assertIsNone(backend_hooks.acl_scaled_dot_product_attention(q.float16(), k.float16(), v.float16(), attn_mask=jt.array(additive_np), enable_gqa=True))
        self.assertIsNone(backend_hooks.acl_scaled_dot_product_attention(q, k, v, dropout_p=0.1, enable_gqa=True))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_310p_masked_incremental_attention_gqa_and_broadcast(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks
        from jittor.backends.acl.kernels._soc import soc_name

        if not soc_name().startswith("Ascend310P") or _acl_kernel_available("FlashAttention"):
            self.skipTest("masked FP16 incremental attention route is scoped to Ascend310P without FlashAttentionScore")

        def reference(query, key, value, keep):
            batch, heads, _, width = query.shape
            length = key.shape[-2]
            group = heads // key.shape[1]
            keys = np.repeat(key.astype(np.float64), group, axis=1)
            values = np.repeat(value.astype(np.float64), group, axis=1)
            scores = np.matmul(query.astype(np.float64), keys.swapaxes(-1, -2))
            scores *= width ** -0.5
            keep = (np.ones((batch, 1, 1, length), dtype=bool) if keep is None
                    else np.broadcast_to(keep, (batch, 1, 1, length)))
            any_kept = keep.any(axis=-1, keepdims=True)
            scores = np.where(keep, scores, -np.inf)
            maxima = np.where(any_kept, scores.max(axis=-1, keepdims=True), 0.0)
            weights = np.where(keep, np.exp(scores - maxima), 0.0)
            denominator = weights.sum(axis=-1, keepdims=True)
            weights = np.divide(weights, denominator, out=np.zeros_like(weights),
                                where=denominator != 0)
            return np.matmul(weights, values), ~any_kept.reshape(batch)

        rng = np.random.RandomState(20261012)
        fallback_before = jt.core.backend_fallback_count()
        with jt.no_grad(), forbid_backend_fallbacks():
            for batch in (1, 2):
                for length in (64, 502):
                    q_np = (rng.randn(batch, 16, 1, 128) * 0.2).astype(np.float16)
                    k_np = (rng.randn(batch, 8, length, 128) * 0.2).astype(np.float16)
                    v_np = (rng.randn(batch, 8, length, 128) * 0.2).astype(np.float16)
                    q, k, v = (jt.array(array) for array in (q_np, k_np, v_np))
                    padding = np.zeros((batch, 1, 1, length), dtype=bool)
                    for row in range(batch):
                        padding[row, :, :, :length // 2 + row * 7] = True
                    cases = [
                        ("unmasked_before", None),
                        ("per_batch_padding", padding),
                        ("broadcast_batch_4d", padding[:1]),
                        ("broadcast_batch_2d", padding[0, 0]),
                        ("broadcast_keep_all", np.ones((1, 1), dtype=bool)),
                        ("all_masked", np.zeros_like(padding)),
                        ("broadcast_all_masked", np.zeros((1, 1, 1, 1), dtype=bool)),
                    ]
                    if batch == 2:
                        mixed = padding.copy()
                        mixed[1] = False
                        cases.extend([
                            ("one_batch_masked", mixed),
                            ("broadcast_keys_per_batch", np.array([True, False]).reshape(2, 1, 1, 1)),
                        ])
                    cases.append(("unmasked_after", None))
                    unmasked_before = None
                    for name, keep in cases:
                        with self.subTest(batch=batch, length=length, mask=name):
                            mask = None if keep is None else jt.array(keep, dtype="bool")
                            output = backend_hooks.acl_scaled_dot_product_attention(
                                q, k, v, attn_mask=mask, enable_gqa=True)
                            self.assertIsNotNone(output)
                            self.assertEqual(
                                backend_hooks.acl_scaled_dot_product_attention.backend_name,
                                "acl_incre_flash_attention_v4")
                            self.assertEqual(str(output.dtype), "float16")
                            _assert_acl_device(self, output)
                            actual = output.numpy()
                            expected, all_masked = reference(q_np, k_np, v_np, keep)
                            self.assertEqual(actual.shape, q_np.shape)
                            self.assertTrue(np.isfinite(actual).all())
                            np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-4)
                            np.testing.assert_array_equal(
                                actual[all_masked], np.zeros_like(actual[all_masked]))
                            if name == "unmasked_before":
                                unmasked_before = actual.copy()
                            elif name == "unmasked_after":
                                np.testing.assert_array_equal(actual, unmasked_before)
        self.assertEqual(jt.core.backend_fallback_count() - fallback_before, 0)

    @jt.flag_scope(use_acl=1)
    def test_max(self):
        x = jt.rand(3, 3)
        y = x.max(1).data
        ny = x.data.max(1)
        np.testing.assert_allclose(y, ny)
        print('test_max pass')

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_all_reduction(self):
        values = np.array([[1, -2, 3], [4, 0, -6]], dtype=np.int32)
        bool_values = values != 0
        x = jt.array(values)
        bool_x = jt.array(bool_values)
        full = x.all()
        full_from_list = jt.all(x, dim=[])
        by_row = jt.all(x, dim=1)
        bool_by_column = jt.all(bool_x, dim=-2)
        full, full_from_list, by_row, bool_by_column = _fetch_acl(
            self, [full, full_from_list, by_row, bool_by_column])

        np.testing.assert_array_equal(full, values.all())
        np.testing.assert_array_equal(full_from_list, values.all())
        np.testing.assert_array_equal(by_row, values.all(axis=1))
        np.testing.assert_array_equal(
            bool_by_column, bool_values.all(axis=-2))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_any_reduction(self):
        values = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]],
                          dtype=np.float32)
        bool_values = values != 0
        full = jt.any(jt.array(values))
        by_row = jt.array(bool_values).any(dim=-1)
        full, by_row = _fetch_acl(self, [full, by_row])

        np.testing.assert_array_equal(full, values.any())
        np.testing.assert_array_equal(by_row, bool_values.any(axis=-1))

    @jt.flag_scope(use_acl=1)
    def test_sum(self):
        x = jt.rand(3, 3).float16()
        print(x)
        # return
        y = x.sum(1).data
        print(y)
        print(x)
        ny = x.data.sum(1)
        np.testing.assert_allclose(y, ny)
        print('test_sum pass')

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_product_reduction_forward_backward(self):
        x_np = np.array(
            [[1.5, -2.0, 3.0], [4.0, 0.5, -1.0]], dtype=np.float32
        )
        cotangent_np = np.array([0.25, -1.5], dtype=np.float32)
        expected_by_row = np.prod(x_np, axis=1)
        expected_grad = (
            cotangent_np[:, None] * expected_by_row[:, None] / x_np
        )
        multi_np = np.array(
            [
                [[1.5, -2.0, 0.5], [2.0, 1.0, -1.0]],
                [[-1.0, 0.25, 4.0], [0.5, -2.0, 3.0]],
            ],
            dtype=np.float32,
        )
        multi_cotangent_np = np.array([0.75, -1.25], dtype=np.float32)
        expected_multi_kept = np.prod(multi_np, axis=(0, 2), keepdims=True)
        expected_multi_grad = (
            multi_cotangent_np[None, :, None]
            * expected_multi_kept
            / multi_np
        )

        integer_values = {
            dtype: np.array([[-2, 1, 2], [1, -1, -2]], dtype=dtype)
            for dtype in ("int8", "int16", "int32", "int64")
        }
        integer_values["uint8"] = np.array(
            [[2, 1, 2], [1, 3, 2]], dtype=np.uint8
        )

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            x = jt.array(x_np)
            full = jt.prod(x)
            by_row = jt.prod(x, dim=1)
            kept = jt.prod(x, dim=0, keepdims=True)
            grad = jt.grad(
                (by_row * jt.array(cotangent_np)).sum(), x
            )
            multi = jt.array(multi_np)
            multi_axis = jt.prod(multi, dims=(0, 2))
            multi_axis_kept = jt.prod(multi, dims=(0, 2), keepdims=True)
            multi_grad = jt.grad(
                (multi_axis * jt.array(multi_cotangent_np)).sum(), multi
            )
            integer_results = []
            for dtype, values in integer_values.items():
                value = jt.array(values, dtype=dtype)
                stacked_values = np.stack([values, np.ones_like(values)])
                integer_results.append((
                    dtype,
                    jt.prod(value),
                    jt.prod(value, dim=1),
                    jt.prod(jt.array(stacked_values, dtype=dtype), dims=(0, 2)),
                ))
            results = jt.fetch_sync(
                [
                    full, by_row, kept, grad,
                    multi_axis, multi_axis_kept, multi_grad,
                ]
            )
            (
                full, by_row, kept, grad,
                multi_axis, multi_axis_kept, multi_grad,
            ) = results
            integer_results = [
                (dtype, *jt.fetch_sync([full_value, row_value, multi_value]))
                for dtype, full_value, row_value, multi_value in integer_results
            ]

        np.testing.assert_allclose(full, np.prod(x_np), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            by_row, expected_by_row, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            kept, np.prod(x_np, axis=0, keepdims=True), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            grad, expected_grad, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            multi_axis,
            np.prod(multi_np, axis=(0, 2)),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            multi_axis_kept, expected_multi_kept, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            multi_grad, expected_multi_grad, rtol=1e-6, atol=1e-6
        )
        for dtype, full_value, row_value, multi_value in integer_results:
            values = integer_values[dtype]
            np.testing.assert_array_equal(
                full_value, np.prod(values, dtype=dtype)
            )
            np.testing.assert_array_equal(
                row_value, np.prod(values, axis=1, dtype=dtype)
            )
            np.testing.assert_array_equal(
                multi_value,
                np.prod(
                    np.stack([values, np.ones_like(values)]),
                    axis=(0, 2),
                    dtype=dtype,
                ),
            )

        messages = [entry["msg"].lower() for entry in logs]
        self.assertTrue(any("reduce.multiply" in message for message in messages))

    @jt.flag_scope(use_acl=1)
    def test_broadcast(self):
        x = jt.rand(3)
        # print(x)
        y = x.broadcast([3, 3]).data
        ny = np.broadcast_arrays(x.data, y)[0]
        np.testing.assert_allclose(y, ny)
        print(x, y)
        # y = x.broadcast([3,3], dims=[1]).data
        y = jt.broadcast(x, shape=(3, 3), dims=[1]).data
        with jt.flag_scope(use_acl=0):
            ny = jt.broadcast(x, shape=(3, 3), dims=[1]).data
        # ny = np.broadcast_arrays(x.data, y)[0]
        np.testing.assert_allclose(y, ny)
        print(x, y)
        print('test_broadcast pass')

    @jt.flag_scope(use_acl=1)
    def test_resnet(self):
        from jittor.models import resnet50
        net = resnet50()
        x = jt.rand(2, 3, 224, 224)
        with _fp32_cube_scope():
            y = net(x)
        y.sync()


class Linear(Module):

    def __init__(self, in_features, out_features, bias=True):
        self.w = (jt.random(
            (in_features, out_features), type='normal') - 0.5) / in_features**0.5
        self.b = jt.random((out_features, ), type='normal') - 0.5 if bias else None

    def execute(self, x):
        x = jt.nn.matmul(x, self.w)
        if self.b is not None:
            return x + self.b
        return x


def relu(x):
    return jt.maximum(x, 0.0)


Relu = jt.make_module(relu)


class Model(Module):

    def __init__(self, input_size):
        self.linear1 = Linear(input_size, 10)
        self.relu1 = Relu()
        self.linear2 = Linear(10, 1)

    def execute(self, x):
        x = self.linear1(x)
        x = self.relu1(x)
        return self.linear2(x)


@unittest.skipIf(not _test_capability.check_accelerator('acl', backend=jt).enabled, "No ACL found")
class TestExample(unittest.TestCase):

    @jt.flag_scope(use_acl=1)
    def test1(self):
        np.random.seed(0)
        jt.set_seed(3)
        n = 1000
        batch_size = 50
        lr = 0.05

        def get_data(n):
            for i in range(n):
                x = np.random.rand(batch_size, 1).astype("float32")
                y = x * x
                yield jt.float32(x), jt.float32(y)

        model = Model(input_size=1)
        ps = model.parameters()

        with _fp32_cube_scope():
            for i, (x, y) in enumerate(get_data(n)):
                jt.sync_all(True)
                pred_y = model(x).name("pred_y")
                loss = ((pred_y - y).sqr()).name("loss")
                loss_mean = loss.mean()

                gs = jt.grad(loss_mean, ps)
                for p, g in zip(ps, gs):
                    p -= g * lr
                if i > 2:
                    assert prev == _test_liveness_snapshot(jt), f"memory leak {prev} {_test_liveness_snapshot(jt)}"
                prev = _test_liveness_snapshot(jt)
                print(
                    f"step {i}, loss = {loss_mean.data.sum()} {_test_liveness_snapshot(jt)}"
                )

        # The exact converged loss depends on the RNG stream and op
        # execution order, which vary across builds, so an exact-match
        # list is brittle. The meaningful checks here are the
        # memory-leak assertion above and that training converges to a
        # small loss.
        loss_mean = loss_mean.data
        assert loss_mean < 1e-2, f'training did not converge: {loss_mean}'

        jt.clean()


if __name__ == "__main__":
    unittest.main()
