"""Real deployed flash_attn adapter behavior on Jittor CUDA tensors."""

from _helpers import capability as _test_capability

import importlib.util
import unittest

import numpy as np

import torch
import jittor as _native_jittor


_HAS_FLASH_ATTN = importlib.util.find_spec("flash_attn") is not None


def _sdpa_reference(query, key, value, scale=None):
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    scores = np.einsum("blhd,bshd->bhls", query, key) * factor
    scores -= scores.max(axis=-1, keepdims=True)
    probability = np.exp(scores)
    probability /= probability.sum(axis=-1, keepdims=True)
    return np.einsum("bhls,bshd->blhd", probability, value)


@unittest.skipUnless(_HAS_FLASH_ATTN, "flash_attn adapter is not installed")
@unittest.skipUnless(_test_capability.check_accelerator('cuda', backend=_native_jittor).enabled, "CUDA is required")
class TestFlashAttnCompat(unittest.TestCase):
    def setUp(self):
        self.random = np.random.RandomState(20260824)

    def _tensor(self, value):
        return torch.tensor(value, device="cuda")

    def test_dense_packed_forward_and_backward(self):
        import flash_attn

        q_array = self.random.randn(2, 3, 2, 4).astype("float32")
        k_array = self.random.randn(2, 3, 2, 4).astype("float32")
        v_array = self.random.randn(2, 3, 2, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=1):
            q = torch.tensor(q_array, device="cuda", requires_grad=True)
            k = torch.tensor(k_array, device="cuda", requires_grad=True)
            v = torch.tensor(v_array, device="cuda", requires_grad=True)
            output = flash_attn.flash_attn_func(q, k, v)
            self.assertTrue(output.is_cuda)
            gradients = torch.grad(output.sum(), [q, k, v])
            packed = torch.tensor(np.stack((q_array, k_array, v_array), axis=2), device="cuda", requires_grad=True)
            packed_output = flash_attn.flash_attn_qkvpacked_func(packed)
            packed_grad = torch.grad(packed_output.sum(), [packed])[0]
            got_output = output.numpy()
            got_packed = packed_output.numpy()
            got_gradients = [gradient.numpy() for gradient in gradients]
            got_packed_grad = packed_grad.numpy()

        expected = _sdpa_reference(q_array, k_array, v_array)
        np.testing.assert_allclose(got_output, expected, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(got_packed, expected, atol=2e-5, rtol=2e-5)
        factor = q_array.shape[-1] ** -0.5
        scores = np.einsum("blhd,bshd->bhls", q_array, k_array) * factor
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        d_out = np.ones_like(expected)
        dv_ref = np.einsum("bhls,blhd->bshd", probs, d_out)
        dp = np.einsum("blhd,bshd->bhls", d_out, v_array)
        ds = probs * (dp - (dp * probs).sum(axis=-1, keepdims=True)) * factor
        dq_ref = np.einsum("bhls,bshd->blhd", ds, k_array)
        dk_ref = np.einsum("bhls,blhd->bshd", ds, q_array)
        for got, ref in zip(got_gradients, (dq_ref, dk_ref, dv_ref)):
            self.assertTrue(np.isfinite(got).all())
            self.assertGreater(float(np.abs(got).max()), 1e-4)
            np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(got_packed_grad, np.stack((dq_ref, dk_ref, dv_ref), axis=2), atol=2e-5, rtol=2e-5)

    def test_varlen_segments_do_not_leak(self):
        import flash_attn

        q_array = self.random.randn(5, 2, 4).astype("float32")
        k_array = self.random.randn(5, 2, 4).astype("float32")
        v_array = self.random.randn(5, 2, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=1):
            cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
            output = flash_attn.flash_attn_varlen_func(
                self._tensor(q_array),
                self._tensor(k_array),
                self._tensor(v_array),
                cu_seqlens,
                cu_seqlens,
                3,
                3,
            )
            self.assertTrue(output.is_cuda)
            got = output.numpy()

        expected = np.concatenate(
            (
                _sdpa_reference(q_array[None, :2], k_array[None, :2], v_array[None, :2])[0],
                _sdpa_reference(q_array[None, 2:], k_array[None, 2:], v_array[None, 2:])[0],
            ),
            axis=0,
        )
        np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)

    def test_math_fallback_honors_dropout_probability(self):
        import flash_attn

        value = np.ones((1, 3, 1, 4), dtype="float32")
        with _native_jittor.flag_scope(use_cuda=1):
            output = flash_attn.flash_attn_func(
                self._tensor(value),
                self._tensor(value),
                self._tensor(value),
                dropout_p=1.0,
            )
            got = output.numpy()

        np.testing.assert_array_equal(got, np.zeros_like(value))


class TestPackedEntryDeviceGuard(unittest.TestCase):
    """The generated direct entries must launch on the input's device.

    They used to emit ``at::cuda::CUDAGuard device_guard{0}``, so a call with
    device-1 tensors picked device 0 for the launch and ran the kernel against
    another device's pointers: index 0 was fine, every non-zero index died with
    ``cudaErrorIllegalAddress``. That is what killed TP2's rank 1 inside the
    text encoder's attention, where inference takes this direct entry
    (``no_grad`` makes ``_grad_enabled()`` false) rather than the slow path.
    The dense entry in ``csrc/flash_attn/flash_api.cpp`` has always guarded with
    ``q.device()``; these did not.
    """

    def test_every_generated_entry_binds_the_input_device(self):
        import pathlib as _pathlib
        import tempfile

        from jittor.compat.shim.backends.flash_attention import official_codegen

        with tempfile.TemporaryDirectory() as tmp:
            source = _pathlib.Path(
                official_codegen._official_packed_source(tmp)).read_text()

        self.assertNotIn(
            "device_guard{0}", source,
            "a generated entry pins the launch to device 0 again")
        # The address accessor returns metadata; the CodeOp executor binds its
        # device before invoking it. It is not another Tensor launch entry.
        accessors = source.count('m.def("_raw_dense_fwd_address"')
        self.assertEqual(accessors, 1)
        entries = source.count("m.def(") - accessors
        guards = source.count("at::cuda::CUDAGuard device_guard{")
        self.assertEqual(entries, 10, "the generated entry set changed")
        self.assertEqual(
            guards, entries,
            "every generated entry needs its own device guard")
        self.assertEqual(
            source.count("device_guard{q.device()}") +
            source.count("device_guard{qkv.device()}"),
            entries,
            "every guard must come from an input tensor")


if __name__ == "__main__":
    unittest.main()
