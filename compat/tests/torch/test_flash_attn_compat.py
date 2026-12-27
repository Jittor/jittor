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

        # Training/backward direct entries validate CUDA, device match, rank,
        # dtype, contiguity, shape, head_size, and zero-sized edge guards.
        for fn_name in ("jt_fwd_train(", "jt_varlen_fwd_train(", "jt_bwd_fast(", "jt_varlen_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            if next_pos < 0:
                next_pos = source.find("} // namespace FLASH_NAMESPACE", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("jt_check_cuda(q", body, f"{fn_name} missing jt_check_cuda(q)")
            self.assertIn("k.device() == q.device()", body, f"{fn_name} missing device-match check")
            self.assertIn("torch::kFloat16 || q.dtype() == torch::kBFloat16", body, f"{fn_name} missing fp16/bf16 check")
            self.assertIn("q.stride(-1) == 1", body, f"{fn_name} missing last-dim contiguity check")
            self.assertIn("head_size > 0 && head_size <= 256 && head_size % 8 == 0", body, f"{fn_name} missing head_size % 8 bounds check")
            self.assertIn("num_heads_k > 0", body, f"{fn_name} missing num_heads_k > 0 check")
        for fn_name in ("jt_fwd_train(", "jt_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("q.dim() == 4", body, f"{fn_name} missing 4D rank check")
            self.assertIn("k.size(0) == batch_size && v.size(0) == batch_size", body, f"{fn_name} missing batch match check")
            self.assertIn("k.size(1) == v.size(1)", body, f"{fn_name} missing k/v seqlen check")
        for fn_name in ("jt_varlen_fwd_train(", "jt_varlen_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            if next_pos < 0:
                next_pos = source.find("} // namespace FLASH_NAMESPACE", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("q.dim() == 3", body, f"{fn_name} missing 3D rank check")
            self.assertIn("cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1", body, f"{fn_name} missing cu_seqlens 1D check")
            self.assertIn("cu_seqlens_q.dtype() == torch::kInt32", body, f"{fn_name} missing cu_seqlens int32 check")
            self.assertIn("cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous()", body, f"{fn_name} missing cu_seqlens contiguity check")
            self.assertIn("max_seqlen_q >= 0 && max_seqlen_k >= 0", body, f"{fn_name} missing max_seqlen >= 0 check")
            self.assertIn("k.size(0) == v.size(0)", body, f"{fn_name} missing k/v total length check")
        for fn_name in ("jt_bwd_fast(", "jt_varlen_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            if next_pos < 0:
                next_pos = source.find("} // namespace FLASH_NAMESPACE", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("softmax_lse.dtype() == torch::kFloat", body, f"{fn_name} missing softmax_lse float32 check")
            self.assertIn("softmax_lse.is_contiguous()", body, f"{fn_name} missing softmax_lse contiguity check")
            self.assertIn("dout.sizes() == q.sizes() && out.sizes() == q.sizes()", body, f"{fn_name} missing dout/out shape check")
            self.assertIn("batch_size == 0 || num_heads == 0", body, f"{fn_name} missing zero batch/heads guard")
            self.assertIn("cudaMemsetAsync(ptrs[", body, f"{fn_name} missing zero-seqlen memset")
        pos = source.index("jt_bwd_fast(")
        body = source[pos:source.find("\nstd::vector<at::Tensor>\n", pos + 1)]
        self.assertIn("softmax_lse.dim() == 3", body)
        self.assertIn("softmax_lse.size(0) == batch_size && softmax_lse.size(1) == num_heads", body)
        pos = source.index("jt_varlen_bwd_fast(")
        body = source[pos:source.find("} // namespace FLASH_NAMESPACE", pos + 1)]
        self.assertIn("softmax_lse.dim() == 2", body)
        self.assertIn("softmax_lse.size(0) == num_heads && softmax_lse.size(1) == total_q", body)
        self.assertIn("max_seqlen_q > 0 && max_seqlen_k > 0 && total_q > 0 && total_k > 0", body)

        # Empty-sequence / zero-grid guards on training forward direct entries.
        pos = source.index("jt_fwd_train(")
        body = source[pos:source.find("\nstd::vector<at::Tensor>\n", pos + 1)]
        self.assertIn("batch_size == 0 || num_heads == 0 || seqlen_q == 0", body)
        self.assertIn("if (seqlen_k == 0)", body)
        self.assertIn("jt_fill_f32_value<<<", body)
        self.assertIn("INFINITY", body)

        pos = source.index("jt_varlen_fwd_train(")
        body = source[pos:source.find("\nstd::vector<at::Tensor>\n", pos + 1)]
        self.assertIn("batch_size == 0 || num_heads == 0 || total_q == 0", body)
        self.assertIn("total_k == 0", body)
        self.assertIn("max_seqlen_q == 0 || max_seqlen_k == 0 || used_q == 0 || used_k == 0", body)
        # Inference varlen bridges also validate cu_seqlens prefixes and zero-fill empty/tail outputs.
        for inf_fn in ("jt_varlen_fwd(", "jt_varlen_qkvpacked_fwd(", "jt_varlen_kvpacked_fwd("):
            ipos = source.index(inf_fn)
            inext = source.find("\nat::Tensor\n", ipos + 1)
            ibody = source[ipos:inext]
            self.assertIn("jt_validate_cu_seqlens(", ibody, f"{inf_fn} missing jt_validate_cu_seqlens")
            self.assertIn("cudaMemsetAsync(", ibody, f"{inf_fn} missing empty/tail zero-fill")
        self.assertIn("jt_fill_f32_value<<<", body)
        self.assertIn("INFINITY", body)

        # Real storage contiguity, 16B alignment, and cu_seqlens prefix validation in all direct entries.
        for fn_name in ("jt_fwd_train(", "jt_varlen_fwd_train(", "jt_bwd_fast(", "jt_varlen_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            if next_pos < 0:
                next_pos = source.find("} // namespace FLASH_NAMESPACE", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("jt_check_real_contiguous(q_obj", body, f"{fn_name} missing real contiguity check")
            self.assertIn("jt_check_ptr_aligned16(", body, f"{fn_name} missing 16B alignment check")
        for fn_name in ("jt_varlen_fwd_train(", "jt_varlen_bwd_fast("):
            pos = source.index(fn_name)
            next_pos = source.find("\nstd::vector<at::Tensor>\n", pos + 1)
            if next_pos < 0:
                next_pos = source.find("} // namespace FLASH_NAMESPACE", pos + 1)
            body = source[pos:next_pos]
            self.assertIn("jt_validate_cu_seqlens(", body, f"{fn_name} missing cu_seqlens validation")

        # adapter.py routes non-multiple-of-8 head_size and non-contiguous/unaligned inputs away from direct entries.
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter
        adapter_src = _pathlib.Path(fa_adapter.__file__).read_text(encoding="utf-8")
        self.assertIn("def _can_fast_train_head_size(", adapter_src)
        self.assertIn("def _can_fast_train_inputs(", adapter_src)
        self.assertEqual(adapter_src.count("and _can_fast_train_head_size(q) and _can_fast_train_inputs("), 4)
        self.assertIn("def _can_use_fa3_varlen_prefixes(", adapter_src)
        self.assertIn("can_fa3, prefix_info = _can_use_fa3_varlen_prefixes(", adapter_src)
        # Dense backward jt_bwd_fast must zero-fill nonempty dK/dV when num_heads == 0 or seqlen_q == 0.
        bwd_pos = source.index("jt_bwd_fast(")
        bwd_body = source[bwd_pos:source.find("\nstd::vector<at::Tensor>\n", bwd_pos + 1)]
        self.assertIn("batch_size == 0 || num_heads == 0 || seqlen_q == 0 || seqlen_k == 0", bwd_body)
        self.assertIn("cudaMemsetAsync(early_ptrs[6]", bwd_body)
        self.assertIn("cudaMemsetAsync(early_ptrs[7]", bwd_body)

    def test_stub_varlen_core_uses_cu_seqlens_kv_and_matches_per_segment_ref(self):
        import jittor as jt
        import numpy as np
        import torch
        from jittor.compat.shim.resources.stubs import flash_attn as fa_stub

        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for dt in (torch.bfloat16, torch.float16):
                q = torch.randn((5, 4, 64), device="cuda", dtype=dt)
                k = torch.randn((5, 4, 64), device="cuda", dtype=dt)
                v = torch.randn((5, 4, 64), device="cuda", dtype=dt)
                cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
                out = fa_stub._varlen_core(q, k, v, cu, cu, True, None, 0.0, max_seqlen_q=3, max_seqlen_k=3)
                self.assertEqual(tuple(out.shape), (5, 4, 64))
                self.assertEqual(out.dtype, dt)
                # Reference via per-segment SDPA
                r0 = fa_stub._sdpa_segment(q[:2], k[:2], v[:2], True, None, 0.0)
                r1 = fa_stub._sdpa_segment(q[2:], k[2:], v[2:], True, None, 0.0)
                ref = torch.cat([r0, r1], dim=0)
                np.testing.assert_allclose(
                    out.float().cpu().numpy(), ref.float().cpu().numpy(),
                    rtol=2e-2, atol=2e-2)

            # Empty segment fallback must not raise TypeError
            q_e = torch.randn((2, 4, 64), device="cuda", dtype=torch.bfloat16)
            k_e = torch.randn((2, 4, 64), device="cuda", dtype=torch.bfloat16)
            v_e = torch.randn((2, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu_e = torch.tensor([0, 0, 2], device="cuda", dtype=torch.int32)
            out_e = fa_stub._varlen_core(q_e, k_e, v_e, cu_e, cu_e, True, None, 0.0, max_seqlen_q=2, max_seqlen_k=2)
            self.assertEqual(tuple(out_e.shape), (2, 4, 64))

            # CPU fallback must also succeed without TypeError
            q_c = torch.randn((3, 2, 16), device="cpu", dtype=torch.float32)
            k_c = torch.randn((3, 2, 16), device="cpu", dtype=torch.float32)
            v_c = torch.randn((3, 2, 16), device="cpu", dtype=torch.float32)
            cu_c = torch.tensor([0, 1, 3], device="cpu", dtype=torch.int32)
            out_c = fa_stub._varlen_core(q_c, k_c, v_c, cu_c, cu_c, False, None, 0.0, max_seqlen_q=2, max_seqlen_k=2)
            self.assertEqual(tuple(out_c.shape), (3, 2, 16))



    def test_stub_varlen_core_asymmetric_bottom_right_causal_and_empty_cuda(self):
        """Astra P1-3 & P1-5: bottom-right causal alignment for Lq != Lk and empty varlen on CUDA."""
        import math
        import jittor as jt
        import numpy as np
        import torch
        from jittor.compat.shim.resources.stubs import flash_attn as fa_stub

        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")

        def _ref_bottom_right_causal(q_seg, k_seg, v_seg):
            qf = q_seg.float().cpu().numpy()  # [Lq, H, D]
            kf = k_seg.float().cpu().numpy()  # [Lk, H, D]
            vf = v_seg.float().cpu().numpy()
            lq, h, d = qf.shape
            lk = kf.shape[0]
            out = np.zeros((lq, h, d), dtype=np.float32)
            scale = 1.0 / math.sqrt(d)
            for hi in range(h):
                scores = (qf[:, hi, :] @ kf[:, hi, :].T) * scale
                for i in range(lq):
                    max_j = i + (lk - lq)
                    if max_j < 0:
                        out[i, hi, :] = 0.0
                        continue
                    valid = scores[i, : max_j + 1]
                    m = np.max(valid)
                    w = np.exp(valid - m)
                    w /= np.sum(w)
                    out[i, hi, :] = w @ vf[: max_j + 1, hi, :]
            return out

        with jt.flag_scope(use_cuda=1), torch.no_grad():
            # 1) Asymmetric causal: segment 0 has Lq=2 < Lk=5, segment 1 has Lq=5 > Lk=2 (3 leading rows masked!)
            torch.manual_seed(176)
            q = torch.randn((7, 4, 64), device="cuda", dtype=torch.bfloat16) * 0.5
            k = torch.randn((7, 4, 64), device="cuda", dtype=torch.bfloat16) * 0.5
            v = torch.randn((7, 4, 64), device="cuda", dtype=torch.bfloat16) * 0.5
            cu_q = torch.tensor([0, 2, 7], device="cuda", dtype=torch.int32)
            cu_k = torch.tensor([0, 5, 7], device="cuda", dtype=torch.int32)
            out = fa_stub._varlen_core(q, k, v, cu_q, cu_k, True, None, 0.0, max_seqlen_q=5, max_seqlen_k=5)
            out_np = out.float().cpu().numpy()
            self.assertFalse(np.isnan(out_np).any(), "asymmetric bottom-right causal produced NaN")
            ref0 = _ref_bottom_right_causal(q[:2], k[:5], v[:5])
            ref1 = _ref_bottom_right_causal(q[2:], k[5:], v[5:])
            ref = np.concatenate([ref0, ref1], axis=0)
            # Leading 3 rows of segment 1 (rows 2,3,4) must be exact 0.0
            np.testing.assert_array_equal(out_np[2:5], np.zeros((3, 4, 64), dtype=np.float32))
            np.testing.assert_allclose(out_np, ref, atol=3e-2, rtol=3e-2)

            # 2) Empty varlen CUDA cases: batch=0, total_q=0, total_k=0
            q0 = torch.zeros((0, 4, 64), device="cuda", dtype=torch.bfloat16)
            k0 = torch.zeros((0, 4, 64), device="cuda", dtype=torch.bfloat16)
            v0 = torch.zeros((0, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu0 = torch.tensor([0], device="cuda", dtype=torch.int32)
            o_b0 = fa_stub._varlen_core(q0, k0, v0, cu0, cu0, True, None, 0.0, max_seqlen_q=0, max_seqlen_k=0)
            self.assertEqual(tuple(o_b0.shape), (0, 4, 64))
            o_q0 = fa_stub._varlen_core(q0, k, v, torch.tensor([0, 0], device="cuda", dtype=torch.int32),
                                        torch.tensor([0, 7], device="cuda", dtype=torch.int32),
                                        True, None, 0.0, max_seqlen_q=0, max_seqlen_k=7)
            self.assertEqual(tuple(o_q0.shape), (0, 4, 64))
            o_k0 = fa_stub._varlen_core(q, k0, v0, torch.tensor([0, 7], device="cuda", dtype=torch.int32),
                                        torch.tensor([0, 0], device="cuda", dtype=torch.int32),
                                        True, None, 0.0, max_seqlen_q=7, max_seqlen_k=0)
            self.assertEqual(tuple(o_k0.shape), (7, 4, 64))
            np.testing.assert_array_equal(o_k0.float().cpu().numpy(), np.zeros((7, 4, 64), dtype=np.float32))

            # 3) Batch=0 with nonzero allocated token capacity -> zero-filled (4, 4, 64)
            q4 = torch.ones((4, 4, 64), device="cuda", dtype=torch.float16)
            o_b0_nz = fa_stub._varlen_core(q4, q4, q4, cu0, cu0, True, None, 0.0, max_seqlen_q=0, max_seqlen_k=0)
            self.assertEqual(tuple(o_b0_nz.shape), (4, 4, 64))
            np.testing.assert_array_equal(o_b0_nz.float().cpu().numpy(), np.zeros((4, 4, 64), dtype=np.float32))

            # 4) Unused tail: total_q=5 with cu_seqlens_q=[0, 3] -> full (5, 4, 64) with [3:5] == 0
            q5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            k5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            v5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu_3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            o_tail = fa_stub._varlen_core(q5, k5, v5, cu_3, cu_3, False, None, 0.0, max_seqlen_q=3, max_seqlen_k=3)
            self.assertEqual(tuple(o_tail.shape), (5, 4, 64))
            np.testing.assert_array_equal(o_tail[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))

            # 5) Invalid metadata MUST raise explicitly (not silently return zeros)
            with self.assertRaises(ValueError):
                fa_stub._varlen_core(q5, k5, v5, torch.tensor([0, 5], device="cuda", dtype=torch.int32),
                                     torch.tensor([0, 5], device="cuda", dtype=torch.int32),
                                     False, None, 0.0, max_seqlen_q=0, max_seqlen_k=5)
            with self.assertRaises(ValueError):
                fa_stub._varlen_core(q5, k5, v5, torch.tensor([0, 4, 2], device="cuda", dtype=torch.int32),
                                     torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
                                     False, None, 0.0, max_seqlen_q=4, max_seqlen_k=4)
            with self.assertRaises(ValueError):
                fa_stub._varlen_core(q5, k5, v5, torch.tensor([1, 3], device="cuda", dtype=torch.int32),
                                     torch.tensor([0, 2], device="cuda", dtype=torch.int32),
                                     False, None, 0.0, max_seqlen_q=3, max_seqlen_k=3)
            with self.assertRaises(ValueError):
                fa_stub._varlen_core(q5, k5, v5, torch.tensor([0, 6], device="cuda", dtype=torch.int32),
                                     torch.tensor([0, 5], device="cuda", dtype=torch.int32),
                                     False, None, 0.0, max_seqlen_q=6, max_seqlen_k=5)

        # 6) Astra #192 P1-4: FP16 grad-enabled fully masked rows (Lq=1024, Lk=0 & Lq=1025, Lk=1 causal)
        #    must NOT overflow q.sum() * 0 -> NaN and must propagate exact zero gradients!
        with jt.flag_scope(use_cuda=1), torch.enable_grad():
            qf1 = torch.ones((1024, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            kf0 = torch.ones((0, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            vf0 = torch.ones((0, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            out1 = fa_stub._varlen_core(
                qf1, kf0, vf0,
                torch.tensor([0, 1024], device="cuda", dtype=torch.int32),
                torch.tensor([0, 0], device="cuda", dtype=torch.int32),
                False, None, 0.0, max_seqlen_q=1024, max_seqlen_k=0,
            )
            out1_np = out1.float().cpu().numpy()
            self.assertFalse(np.isnan(out1_np).any(), "FP16 grad-enabled Lq=1024, Lk=0 produced NaN")
            np.testing.assert_array_equal(out1_np, np.zeros((1024, 2, 64), dtype=np.float32))
            gq1, gk0, gv0 = torch.autograd.grad(out1.float().sum(), (qf1, kf0, vf0))
            np.testing.assert_array_equal(gq1.float().cpu().numpy(), np.zeros((1024, 2, 64), dtype=np.float32))
            self.assertEqual(tuple(gk0.shape), (0, 2, 64))
            self.assertEqual(tuple(gv0.shape), (0, 2, 64))

            qf2 = torch.ones((1025, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            kf1 = torch.ones((1, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            vf1 = torch.ones((1, 2, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            out2 = fa_stub._varlen_core(
                qf2, kf1, vf1,
                torch.tensor([0, 1025], device="cuda", dtype=torch.int32),
                torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                True, None, 0.0, max_seqlen_q=1025, max_seqlen_k=1,
            )
            out2_np = out2.float().cpu().numpy()
            self.assertFalse(np.isnan(out2_np).any(), "FP16 grad-enabled Lq=1025, Lk=1 causal produced NaN")
            np.testing.assert_array_equal(out2_np[:1024], np.zeros((1024, 2, 64), dtype=np.float32))
            np.testing.assert_allclose(out2_np[1024:], np.ones((1, 2, 64), dtype=np.float32), atol=1e-2)
            gq2, gk1, gv1 = torch.autograd.grad(out2.float().sum(), (qf2, kf1, vf1))
            self.assertFalse(np.isnan(gq2.float().cpu().numpy()).any(), "FP16 grad-enabled Lq=1025, Lk=1 dQ has NaN")
            np.testing.assert_array_equal(gq2[:1024].float().cpu().numpy(), np.zeros((1024, 2, 64), dtype=np.float32))
            self.assertFalse(np.isnan(gk1.float().cpu().numpy()).any())
            self.assertFalse(np.isnan(gv1.float().cpu().numpy()).any())

        # 7) Astra #201 P1-1: Public packed varlen entries forward max_seqlen & enforce identical
        #    prefix validation and unused-tail zeroing as unpacked flash_attn_varlen_func.
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            qkv5 = torch.randn((5, 3, 4, 64), device="cuda", dtype=torch.bfloat16)
            kv5 = torch.randn((5, 2, 4, 64), device="cuda", dtype=torch.bfloat16)
            q5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            cu3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            for bad_max in (-1, 0, 3):
                with self.assertRaises((ValueError, RuntimeError)):
                    fa_stub.flash_attn_varlen_qkvpacked_func(qkv5, cu5, bad_max, causal=False)
                with self.assertRaises((ValueError, RuntimeError)):
                    fa_stub.flash_attn_varlen_kvpacked_func(q5, kv5, cu5, cu5, bad_max, 5, causal=False)
                with self.assertRaises((ValueError, RuntimeError)):
                    fa_stub.flash_attn_varlen_kvpacked_func(q5, kv5, cu5, cu5, 5, bad_max, causal=False)
            o_qkv_tail = fa_stub.flash_attn_varlen_qkvpacked_func(qkv5, cu3, 3, causal=False)
            self.assertEqual(tuple(o_qkv_tail.shape), (5, 4, 64))
            np.testing.assert_array_equal(o_qkv_tail[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))
            o_kv_tail = fa_stub.flash_attn_varlen_kvpacked_func(q5, kv5, cu3, cu3, 3, 3, causal=False)
            self.assertEqual(tuple(o_kv_tail.shape), (5, 4, 64))
            np.testing.assert_array_equal(o_kv_tail[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))


    def test_adapter_fa3_varlen_prefix_gate_validates_and_declines_unused_tail(self):
        """Astra #201 P1-4: Hopper FA3 varlen gate validates prefixes and declines unused tails."""
        import pathlib
        from types import SimpleNamespace
        from unittest import mock
        import jittor as jt
        import torch
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter
        from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3_mod

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        fa3_calls = []
        fa2_calls = []
        sentinel_fa3 = object()
        sentinel_fa2 = object()

        def fake_fa3(*args, **kwargs):
            fa3_calls.append(True)
            return sentinel_fa3

        def fake_fa2(*args, **kwargs):
            fa2_calls.append(True)
            return sentinel_fa2

        low_level = SimpleNamespace(fwd=None, varlen_fwd=None, bwd=None, varlen_bwd=None)
        packed = SimpleNamespace(varlen_fwd=fake_fa2)

        class _FlagsProxy:
            cuda_archs = (90,)
            def __getattr__(self, name):
                return getattr(jt.flags, name)

        real_flags = jt.flags
        try:
            jt.flags = _FlagsProxy()
            backend = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=packed)
        finally:
            jt.flags = real_flags

        with jt.flag_scope(use_cuda=1), torch.no_grad(), mock.patch.object(fa3_mod, "varlen_fwd_graph", side_effect=fake_fa3):
            q = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            cu3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            cu_bad_start = torch.tensor([1, 5], device="cuda", dtype=torch.int32)
            cu_bad_mono = torch.tensor([0, 3, 2], device="cuda", dtype=torch.int32)
            cu_bad_oob = torch.tensor([0, 6], device="cuda", dtype=torch.int32)

            for cu_in, max_q in ((cu5, -1), (cu5, 0), (cu5, 3), (cu_bad_start, 5), (cu_bad_mono, 5), (cu_bad_oob, 6)):
                with self.assertRaises(ValueError):
                    backend.flash_attn_varlen_func(q, k, v, cu_in, cu_in, max_q, max_q, causal=False)
            self.assertEqual(len(fa3_calls), 0)
            self.assertEqual(len(fa2_calls), 0)

            # Unused tail [0, 3] on total=5 must decline FA3 and route to validated FA2 bridge.
            res_tail = backend.flash_attn_varlen_func(q, k, v, cu3, cu3, 3, 3, causal=False)
            self.assertIs(res_tail, sentinel_fa2)
            self.assertEqual(len(fa3_calls), 0)
            self.assertEqual(len(fa2_calls), 1)

            # Valid full-capacity [0, 5] with max_seqlen=5 dispatches FA3.
            res_full = backend.flash_attn_varlen_func(q, k, v, cu5, cu5, 5, 5, causal=False)
            self.assertIs(res_full, sentinel_fa3)
            self.assertEqual(len(fa3_calls), 1)
            self.assertEqual(len(fa2_calls), 1)

            # Capture may only reuse a verdict for the exact, unchanged prefixes.
            from jittor._runtime import step_capture
            cu_k = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            cu_k.sync()
            cu5.sync()
            call = backend.flash_attn_varlen_func
            self.assertIs(call(q, k, v, cu5, cu_k, 5, 5), sentinel_fa3)
            cap = step_capture._Capture()
            with mock.patch.object(step_capture, "_ACTIVE", cap):
                self.assertIs(call(q, k, v, cu5, cu_k, 5, 5), sentinel_fa3)
                self.assertIsNone(cap.refused)
            with mock.patch.object(jt.core, "graph_capture_active", return_value=True):
                self.assertIs(call(q, k, v, cu5, cu_k, 5, 5), sentinel_fa3)
                self.assertIs(call(q, k, v, cu5, cu_k, 4, 5), sentinel_fa2)
                self.assertIs(call(q, k, v, cu5, cu3, 5, 5), sentinel_fa2)
            cu_k[1] = 3
            cu_k.sync()
            with mock.patch.object(jt.core, "graph_capture_active", return_value=True):
                self.assertIs(call(q, k, v, cu5, cu_k, 5, 5), sentinel_fa2)

    def test_native_bridge_varlen_and_empty_dense_when_available(self):
        """Astra #201 P1-3 / P2-3: direct bridge execution coverage when flashattn_jittor is available."""
        import numpy as np
        import jittor as jt
        import torch
        import flash_attn as fa_stub

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if not fa_stub.is_flashattn_jittor_available():
            self.skipTest("flashattn_jittor native backend not available")

        with jt.flag_scope(use_cuda=1):
            # Dense backward with num_heads == 0 must return zeroed nonempty dK/dV.
            q0 = torch.empty((1, 4, 0, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k2 = torch.randn((1, 4, 2, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v2 = torch.randn((1, 4, 2, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            o0 = fa_stub.flash_attn_func(q0, k2, v2, causal=False)
            self.assertEqual(tuple(o0.shape), (1, 4, 0, 128))
            gq0, gk2, gv2 = torch.autograd.grad(o0.float().sum(), (q0, k2, v2))
            self.assertIsNotNone(gk2)
            self.assertIsNotNone(gv2)
            np.testing.assert_array_equal(gk2.float().cpu().numpy(), np.zeros((1, 4, 2, 128), dtype=np.float32))
            np.testing.assert_array_equal(gv2.float().cpu().numpy(), np.zeros((1, 4, 2, 128), dtype=np.float32))

            # Varlen unused tail zeroing + invalid prefix rejection through the native bridge.
            q5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v5 = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            cu3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            with self.assertRaises((ValueError, RuntimeError)):
                fa_stub.flash_attn_varlen_func(q5, k5, v5, cu5, cu5, 3, 3, causal=False)
            out_tail = fa_stub.flash_attn_varlen_func(q5, k5, v5, cu3, cu3, 3, 3, causal=False)
            np.testing.assert_array_equal(out_tail[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))
            gq5, gk5, gv5 = torch.autograd.grad(out_tail.float().sum(), (q5, k5, v5))
            np.testing.assert_array_equal(gq5[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gk5[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gv5[3:].float().cpu().numpy(), np.zeros((2, 4, 64), dtype=np.float32))


    def test_adapter_low_varlen_fallback_validates_and_zeros_when_packed_unavailable(self):
        """Astra #207 P1: low_varlen_fwd/bwd fallback validates prefixes, handles empty, and sets zero_tensors on unused tail."""
        import pathlib
        from types import SimpleNamespace
        import numpy as np
        import jittor as jt
        import torch
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        fwd_calls = []
        bwd_calls = []

        def fake_low_varlen_fwd(q, k, v, out, cu_q, cu_k, seqused_k, leftpad_k,
                                block_table, alibi_slopes, max_q, max_k, dropout, scale,
                                zero_tensors, causal, wl, wr, softcap, return_probs, gen):
            fwd_calls.append(bool(zero_tensors))
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[1]), int(q.shape[0])), dtype=torch.float32, device=q.device)
            return o, lse, None, None

        def fake_low_varlen_bwd(dout, q, k, v, out, lse, dq, dk, dv, cu_q, cu_k, alibi,
                                max_q, max_k, dropout, scale, zero_tensors, causal, wl, wr,
                                softcap, deterministic, gen, rng_state):
            bwd_calls.append(bool(zero_tensors))
            return (
                torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device),
                torch.zeros(tuple(int(d) for d in k.shape), dtype=k.dtype, device=k.device),
                torch.zeros(tuple(int(d) for d in v.shape), dtype=v.dtype, device=v.device),
            )

        low_level = SimpleNamespace(
            fwd=None, varlen_fwd=fake_low_varlen_fwd,
            bwd=None, varlen_bwd=fake_low_varlen_bwd,
        )

        class _Sm89FlagsProxy:
            cuda_archs = (89,)
            def __getattr__(self, name):
                return getattr(jt.flags, name)

        real_flags = jt.flags
        try:
            jt.flags = _Sm89FlagsProxy()
            backend = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=None)
        finally:
            jt.flags = real_flags

        with jt.flag_scope(use_cuda=1):
            q = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            cu3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            cu0 = torch.tensor([0], device="cuda", dtype=torch.int32)

            with torch.no_grad():
                # 1) Invalid prefix raises ValueError without reaching low_varlen_fwd
                for bad_max in (-1, 0, 3):
                    with self.assertRaises(ValueError):
                        backend.flash_attn_varlen_func(q, k, v, cu5, cu5, bad_max, bad_max, causal=False)
                self.assertEqual(fwd_calls, [])

                # 2) batch=0 ([0] on capacity 5) returns zeroed (5, 4, 64) without calling low_varlen_fwd
                out_empty = backend.flash_attn_varlen_func(q, k, v, cu0, cu0, 0, 0, causal=False)
                self.assertEqual(tuple(out_empty.shape), (5, 4, 64))
                np.testing.assert_array_equal(out_empty.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
                self.assertEqual(fwd_calls, [])

                # 3) Unused tail [0, 3] on capacity 5 passes zero_tensors=True
                backend.flash_attn_varlen_func(q, k, v, cu3, cu3, 3, 3, causal=False)
                self.assertEqual(fwd_calls, [True])

                # 4) Full valid [0, 5] on capacity 5 passes zero_tensors=False
                backend.flash_attn_varlen_func(q, k, v, cu5, cu5, 5, 5, causal=False)
                self.assertEqual(fwd_calls, [True, False])

            # 5) Training path with packed_low_level=None: invalid raises, empty zeros grads without low_varlen_bwd,
            #    unused tail passes zero_tensors=True to BOTH low_varlen_fwd and low_varlen_bwd
            fwd_calls.clear()
            bwd_calls.clear()
            qt = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            kt = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            vt = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            with self.assertRaises(ValueError):
                backend.flash_attn_varlen_func(qt, kt, vt, cu5, cu5, 3, 3, causal=False)
            self.assertEqual(fwd_calls, [])

            oe = backend.flash_attn_varlen_func(qt, kt, vt, cu0, cu0, 0, 0, causal=False)
            np.testing.assert_array_equal(oe.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            gq_e, gk_e, gv_e = torch.autograd.grad(oe.float().sum(), (qt, kt, vt))
            np.testing.assert_array_equal(gq_e.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gk_e.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gv_e.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            self.assertEqual(fwd_calls, [])
            self.assertEqual(bwd_calls, [])

            ot = backend.flash_attn_varlen_func(qt, kt, vt, cu3, cu3, 3, 3, causal=False)
            torch.autograd.grad(ot.float().sum(), (qt, kt, vt))
            self.assertEqual(fwd_calls, [True])
            self.assertEqual(bwd_calls, [True])


    def test_adapter_packed_fwd_to_fallback_bwd_hook_offset1_and_leftpad_seqused_k_validation(self):
        """Astra #214 & #222 P1-1/P1-2: 16B alignment on native entries, packed fwd -> fallback bwd guards, and seqused_k/leftpad_k validation."""
        import pathlib
        from types import SimpleNamespace
        import numpy as np
        import jittor as jt
        import torch
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        packed_fwd_calls = []
        low_fwd_calls = []
        low_bwd_calls = []
        seen_bwd_align = []
        seen_fwd_align = []

        def fake_packed_varlen_fwd_train(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, wl, wr):
            packed_fwd_calls.append(True)
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[1]), int(q.shape[0])), dtype=torch.float32, device=q.device)
            return o, lse

        def fake_low_varlen_fwd(q, k, v, out, cu_q, cu_k, seqused_k, leftpad_k,
                                block_table, alibi_slopes, max_q, max_k, dropout, scale,
                                zero_tensors, causal, wl, wr, softcap, return_probs, gen):
            low_fwd_calls.append(bool(zero_tensors))
            seen_fwd_align.append((
                int(q._storage_offset()), int(q.data_ptr()) % 16,
                int(k._storage_offset()), int(k.data_ptr()) % 16,
                int(v._storage_offset()), int(v.data_ptr()) % 16,
            ))
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[1]), int(q.shape[0])), dtype=torch.float32, device=q.device)
            return o, lse, None, None

        def fake_low_varlen_bwd(dout, q, k, v, out, lse, dq, dk, dv, cu_q, cu_k, alibi,
                                max_q, max_k, dropout, scale, zero_tensors, causal, wl, wr,
                                softcap, deterministic, gen, rng_state):
            low_bwd_calls.append(bool(zero_tensors))
            seen_bwd_align.append((int(dout._storage_offset()), int(dout.data_ptr()) % 16))
            return (
                torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device),
                torch.zeros(tuple(int(d) for d in k.shape), dtype=k.dtype, device=k.device),
                torch.zeros(tuple(int(d) for d in v.shape), dtype=v.dtype, device=v.device),
            )

        low_level = SimpleNamespace(
            fwd=None, varlen_fwd=fake_low_varlen_fwd,
            bwd=None, varlen_bwd=fake_low_varlen_bwd,
        )
        # packed_fwd_only: forward uses packed_varlen_fwd_train, backward falls through to low_varlen_bwd
        packed_fwd_only = SimpleNamespace(
            varlen_fwd_train=fake_packed_varlen_fwd_train,
            varlen_bwd_fast=None,
        )

        class _Sm89FlagsProxy:
            cuda_archs = (89,)
            def __getattr__(self, name):
                return getattr(jt.flags, name)

        real_flags = jt.flags
        try:
            jt.flags = _Sm89FlagsProxy()
            backend_packed_fwd = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=packed_fwd_only)
            backend_unpacked = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=None)
        finally:
            jt.flags = real_flags

        with jt.flag_scope(use_cuda=1):
            # P1-1: Contiguous FP16 view at element offset 1 (2B misaligned) must be realigned to
            #       offset 0 / 16B-aligned before reaching low_varlen_fwd / low_varlen_bwd, AND
            #       packed forward -> fallback backward still zeros [0] (0 bwd calls) and sets zero_tensors=True on [0, 3].
            big_g = torch.ones((5 * 4 * 64 + 1,), device="cuda", dtype=torch.float16)
            unaligned_g = big_g[1:].view(5, 4, 64)
            self.assertEqual(int(unaligned_g._storage_offset()), 1)
            self.assertEqual(int(unaligned_g.data_ptr()) % 16, 2)

            cu0 = torch.tensor([0], device="cuda", dtype=torch.int32)
            cu3 = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)

            # Case A: batch=0 ([0] on capacity 5) with offset-1 hook
            q0 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            k0 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            v0 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            o0 = backend_packed_fwd.flash_attn_varlen_func(q0, k0, v0, cu0, cu0, 0, 0, causal=False)
            o0.register_hook(lambda _g: unaligned_g)
            gq0, gk0, gv0 = torch.autograd.grad(o0.float().sum(), (q0, k0, v0))
            self.assertEqual(len(packed_fwd_calls), 1)
            self.assertEqual(low_bwd_calls, [])
            np.testing.assert_array_equal(gq0.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gk0.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
            np.testing.assert_array_equal(gv0.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))

            # Case B: unused tail ([0, 3] on capacity 5) with offset-1 hook -> low_varlen_bwd receives
            #         zero_tensors=True AND a fresh 0-offset 16B-aligned grad_out buffer.
            q3 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            k3 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            v3 = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16, requires_grad=True)
            o3 = backend_packed_fwd.flash_attn_varlen_func(q3, k3, v3, cu3, cu3, 3, 3, causal=False)
            o3.register_hook(lambda _g: unaligned_g)
            torch.autograd.grad(o3.float().sum(), (q3, k3, v3))
            self.assertEqual(len(packed_fwd_calls), 2)
            self.assertEqual(low_bwd_calls, [True])
            self.assertEqual(seen_bwd_align, [(0, 0)])

            # Case C: offset-1 FP16 inputs to low_varlen_fwd are also realigned to 16B
            with torch.no_grad():
                backend_unpacked.flash_attn_varlen_func(
                    unaligned_g, unaligned_g, unaligned_g, cu5, cu5, 5, 5, causal=False)
                self.assertEqual(seen_fwd_align[-1], (0, 0, 0, 0, 0, 0))
            low_fwd_calls.clear()

            # P1-2: Non-paged inference with leftpad_k / seqused_k must validate cu_seqlens_k AND
            #       effective K bounds against upstream FA2 block_info.h:17-30.
            with torch.no_grad():
                q_inf = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
                k_inf = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
                v_inf = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
                leftpad0 = torch.tensor([0], device="cuda", dtype=torch.int32)
                seqused3 = torch.tensor([3], device="cuda", dtype=torch.int32)
                cu_k_oob = torch.tensor([0, 6], device="cuda", dtype=torch.int32)
                cu_k_bad_start = torch.tensor([1, 5], device="cuda", dtype=torch.int32)

                # Invalid cu_seqlens_k rejected
                for extra_kw in ({"leftpad_k": leftpad0}, {"seqused_k": seqused3}):
                    for bad_cu_k in (cu_k_oob, cu_k_bad_start):
                        with self.assertRaises(ValueError):
                            backend_unpacked.flash_attn_varlen_func(
                                q_inf, k_inf, v_inf, cu5, bad_cu_k, 5, 5, causal=False, **extra_kw)

                # Astra #222 P1-2 invalid seqused_k / leftpad_k cases on [0, 5] / 5 allocated K tokens:
                invalid_k_cases = [
                    (5, 6, {"seqused_k": torch.tensor([6], device="cuda", dtype=torch.int32)}),
                    (5, 3, {"seqused_k": torch.tensor([4], device="cuda", dtype=torch.int32)}),
                    (5, 5, {"leftpad_k": torch.tensor([6], device="cuda", dtype=torch.int32)}),
                    (5, 3, {"leftpad_k": torch.tensor([0], device="cuda", dtype=torch.int32)}),
                    (5, 5, {"leftpad_k": torch.tensor([-1], device="cuda", dtype=torch.int32)}),
                    (5, 5, {"seqused_k": torch.tensor([-1], device="cuda", dtype=torch.int32)}),
                    (5, 5, {
                        "leftpad_k": torch.tensor([4], device="cuda", dtype=torch.int32),
                        "seqused_k": torch.tensor([3], device="cuda", dtype=torch.int32),
                    }),
                    (5, 5, {"seqused_k": torch.tensor([1, 2], device="cuda", dtype=torch.int32)}),
                ]
                for mq, mk, kw in invalid_k_cases:
                    with self.assertRaises(ValueError):
                        backend_unpacked.flash_attn_varlen_func(
                            q_inf, k_inf, v_inf, cu5, cu5, mq, mk, causal=False, **kw)
                self.assertEqual(low_fwd_calls, [])

                # All-zero effective K (seqused_k=[0] or leftpad_k=[5] on [0, 5]) returns zero output without calling low_varlen_fwd
                out_z1 = backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu5, cu5, 5, 5, causal=False,
                    seqused_k=torch.tensor([0], device="cuda", dtype=torch.int32))
                out_z2 = backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu5, cu5, 5, 5, causal=False,
                    leftpad_k=torch.tensor([5], device="cuda", dtype=torch.int32))
                np.testing.assert_array_equal(out_z1.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
                np.testing.assert_array_equal(out_z2.float().cpu().numpy(), np.zeros((5, 4, 64), dtype=np.float32))
                self.assertEqual(low_fwd_calls, [])

                # Valid non-paged leftpad_k / seqused_k calls proceed to low_varlen_fwd
                backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu5, cu5, 5, 5, causal=False, leftpad_k=leftpad0)
                backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu5, cu5, 5, 3, causal=False, seqused_k=seqused3)
                backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu5, cu5, 5, 3, causal=False,
                    leftpad_k=torch.tensor([2], device="cuda", dtype=torch.int32),
                    seqused_k=torch.tensor([5], device="cuda", dtype=torch.int32))
                # Unused tail with leftpad_k sets zero_tensors=True
                backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_inf, v_inf, cu3, cu3, 3, 3, causal=False, leftpad_k=leftpad0)
                self.assertEqual(low_fwd_calls, [False, True, True, True])

                # Paged KV (block_table not None) remains separate from total_k validation
                k_paged = torch.randn((2, 16, 4, 64), device="cuda", dtype=torch.bfloat16)
                v_paged = torch.randn((2, 16, 4, 64), device="cuda", dtype=torch.bfloat16)
                bt = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
                backend_unpacked.flash_attn_varlen_func(
                    q_inf, k_paged, v_paged, cu5, cu5, 5, 5, causal=False, block_table=bt)
                self.assertEqual(low_fwd_calls, [False, True, True, True, False])


    def test_adapter_strided_optional_tensors_materialized_contiguous_for_native_bridge(self):
        """Astra #228 P1-1: strided seqused_k/leftpad_k/block_table/cu_seqlens must be contiguous & 0-offset before native bridge."""
        import pathlib
        from types import SimpleNamespace
        import jittor as jt
        import torch
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        captured = {}

        def _check_contig(t, name):
            self.assertTrue(bool(t._storage_is_contiguous()), f"{name} reached native bridge non-contiguous")
            self.assertEqual(int(t._storage_offset()), 0, f"{name} reached native bridge with non-zero offset")
            self.assertEqual(int(t.data_ptr()) % 16, 0, f"{name} reached native bridge unaligned")

        def fake_low_varlen_fwd(q, k, v, out, cu_q, cu_k, seqused_k, leftpad_k,
                                block_table, alibi_slopes, max_q, max_k, dropout, scale,
                                zero_tensors, causal, wl, wr, softcap, return_probs, gen):
            for name, val in (
                ("seqused_k", seqused_k),
                ("leftpad_k", leftpad_k),
                ("block_table", block_table),
                ("alibi_slopes", alibi_slopes),
            ):
                if val is not None:
                    _check_contig(val, name)
                    captured[name] = val.clone().cpu().tolist()
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[1]), int(q.shape[0])), dtype=torch.float32, device=q.device)
            return o, lse, None, None

        def fake_varlen_qkvpacked_fwd(qkv, cu, max_seqlen, scale, causal, wl, wr):
            _check_contig(qkv, "qkv")
            _check_contig(cu, "cu_seqlens")
            captured["qkv_cu"] = cu.clone().cpu().tolist()
            return torch.zeros((int(qkv.shape[0]), int(qkv.shape[2]), int(qkv.shape[3])), dtype=qkv.dtype, device=qkv.device)

        low_level = SimpleNamespace(fwd=None, varlen_fwd=fake_low_varlen_fwd, bwd=None, varlen_bwd=None)
        packed_level = SimpleNamespace(varlen_qkvpacked_fwd=fake_varlen_qkvpacked_fwd)

        class _Sm89FlagsProxy:
            cuda_archs = (89,)
            def __getattr__(self, name):
                return getattr(jt.flags, name)

        real_flags = jt.flags
        try:
            jt.flags = _Sm89FlagsProxy()
            backend = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=None)
            backend_packed = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=packed_level)
        finally:
            jt.flags = real_flags

        with jt.flag_scope(use_cuda=1), torch.no_grad():
            q = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((5, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu2 = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)

            # 1) Strided seqused_k = [3, 999, 2, 999][::2] -> [3, 2], strided leftpad_k = [1, 888, 0, 888][::2] -> [1, 0]
            su_base = torch.tensor([3, 999, 2, 999], device="cuda", dtype=torch.int32)
            lp_base = torch.tensor([1, 888, 0, 888], device="cuda", dtype=torch.int32)
            su_strided = su_base[::2]
            lp_strided = lp_base[::2]
            self.assertFalse(bool(su_strided._storage_is_contiguous()))
            self.assertFalse(bool(lp_strided._storage_is_contiguous()))

            backend.flash_attn_varlen_func(
                q, k, v, cu2, cu2, 3, 2, causal=False,
                seqused_k=su_strided, leftpad_k=lp_strided,
            )
            self.assertEqual(captured["seqused_k"], [3, 2])
            self.assertEqual(captured["leftpad_k"], [1, 0])

            # 2) Strided block_table = [[0, 99, 1, 99], [2, 99, 3, 99]][:, ::2] -> [[0, 1], [2, 3]]
            bt_base = torch.tensor([[0, 99, 1, 99], [2, 99, 3, 99]], device="cuda", dtype=torch.int32)
            bt_strided = bt_base[:, ::2]
            self.assertFalse(bool(bt_strided._storage_is_contiguous()))
            k_paged = torch.randn((4, 16, 4, 64), device="cuda", dtype=torch.bfloat16)
            v_paged = torch.randn((4, 16, 4, 64), device="cuda", dtype=torch.bfloat16)
            backend.flash_attn_varlen_func(
                q, k_paged, v_paged, cu2, cu2, 3, 3, causal=False, block_table=bt_strided,
            )
            self.assertEqual(captured["block_table"], [[0, 1], [2, 3]])

            # 3) Strided cu_seqlens in varlen_qkvpacked_fwd
            qkv = torch.randn((5, 3, 4, 64), device="cuda", dtype=torch.bfloat16)
            cu_base = torch.tensor([0, 777, 3, 777, 5, 777], device="cuda", dtype=torch.int32)
            cu_strided = cu_base[::2]
            self.assertFalse(bool(cu_strided._storage_is_contiguous()))
            backend_packed.flash_attn_varlen_qkvpacked_func(qkv, cu_strided, 3, causal=False)
            self.assertEqual(captured["qkv_cu"], [0, 3, 5])


    def test_adapter_paged_kv_validation_sm90_fa3_alignment_gqa_maxq1_and_alibi_reject(self):
        """Astra #241 P1-1..3 & P2-1: paged KV bounds/pages, SM90 FA3 offset-1 guard, GQA max_seqlen_q=1 guard, ALiBi rejection."""
        import pathlib
        from types import SimpleNamespace
        from unittest import mock
        import numpy as np
        import jittor as jt
        import torch
        from jittor.compat.shim.backends.flash_attention import adapter as fa_adapter
        from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3_mod

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        fa3_dense_calls = []
        fa3_varlen_calls = []
        low_fwd_calls = []
        low_varlen_calls = []

        def fake_fa3_dense(*args, **kwargs):
            fa3_dense_calls.append(True)
            return torch.zeros(tuple(int(d) for d in args[0].shape), dtype=args[0].dtype, device=args[0].device)

        def fake_fa3_varlen(*args, **kwargs):
            fa3_varlen_calls.append(True)
            return torch.zeros(tuple(int(d) for d in args[0].shape), dtype=args[0].dtype, device=args[0].device)

        def fake_low_fwd(q, k, v, *args, **kwargs):
            low_fwd_calls.append((int(q._storage_offset()), int(q.data_ptr()) % 16))
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[0]), int(q.shape[2]), int(q.shape[1])), dtype=torch.float32, device=q.device)
            return o, lse, None, None

        def fake_low_varlen_fwd(q, k, v, out, cu_q, cu_k, seqused_k, leftpad_k,
                                block_table, alibi_slopes, max_q, max_k, dropout, scale,
                                zero_tensors, causal, wl, wr, softcap, return_probs, gen):
            low_varlen_calls.append((int(max_q), int(max_k), bool(zero_tensors), int(q._storage_offset()), int(q.data_ptr()) % 16))
            o = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
            lse = torch.zeros((int(q.shape[1]), int(q.shape[0])), dtype=torch.float32, device=q.device)
            return o, lse, None, None

        low_level = SimpleNamespace(fwd=fake_low_fwd, varlen_fwd=fake_low_varlen_fwd, bwd=None, varlen_bwd=None)

        class _Sm90FlagsProxy:
            cuda_archs = (90,)
            def __getattr__(self, name):
                return getattr(jt.flags, name)

        real_flags = jt.flags
        try:
            jt.flags = _Sm90FlagsProxy()
            backend_sm90 = fa_adapter._make_official_backend(low_level, pathlib.Path("."), packed_low_level=None)
        finally:
            jt.flags = real_flags

        with jt.flag_scope(use_cuda=1), torch.no_grad(), \
             mock.patch.object(fa3_mod, "dense_fwd_graph", side_effect=fake_fa3_dense), \
             mock.patch.object(fa3_mod, "varlen_fwd_graph", side_effect=fake_fa3_varlen):
            # 1) P1-1: Paged KV validation (page capacity, referenced page IDs, empty effective K)
            q_pg = torch.randn((2, 4, 128), device="cuda", dtype=torch.bfloat16)
            k_1pg = torch.randn((1, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
            v_1pg = torch.randn((1, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
            cu_q2 = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
            bt_1 = torch.tensor([[0]], device="cuda", dtype=torch.int32)

            # 257 > 1 * 256 logical page capacity must raise ValueError
            with self.assertRaises(ValueError):
                backend_sm90.flash_attn_varlen_func(
                    q_pg, k_1pg, v_1pg, cu_q2, torch.tensor([0, 257], device="cuda", dtype=torch.int32),
                    2, 257, causal=False, block_table=bt_1)
            # seqused_k exceeding logical page capacity must raise ValueError
            with self.assertRaises(ValueError):
                backend_sm90.flash_attn_varlen_func(
                    q_pg, k_1pg, v_1pg, cu_q2, None,
                    2, 257, causal=False, block_table=bt_1,
                    seqused_k=torch.tensor([257], device="cuda", dtype=torch.int32))
            # Out-of-range referenced page index (1 >= num_blocks=1, or -1) must raise ValueError
            for bad_bt in (
                torch.tensor([[1]], device="cuda", dtype=torch.int32),
                torch.tensor([[-1]], device="cuda", dtype=torch.int32),
            ):
                with self.assertRaises(ValueError):
                    backend_sm90.flash_attn_varlen_func(
                        q_pg, k_1pg, v_1pg, cu_q2, torch.tensor([0, 16], device="cuda", dtype=torch.int32),
                        2, 16, causal=False, block_table=bad_bt)
            # Referenced 2nd page out-of-range when used_end=260 > 256
            k_2pg = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
            v_2pg = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
            with self.assertRaises(ValueError):
                backend_sm90.flash_attn_varlen_func(
                    q_pg, k_2pg, v_2pg, cu_q2, torch.tensor([0, 260], device="cuda", dtype=torch.int32),
                    2, 260, causal=False,
                    block_table=torch.tensor([[0, 2]], device="cuda", dtype=torch.int32))
            self.assertEqual(low_varlen_calls, [])

            # Unused trailing page slot (-1) is allowed when used_end <= 256 (only 1 page referenced)
            backend_sm90.flash_attn_varlen_func(
                q_pg, k_2pg, v_2pg, cu_q2, torch.tensor([0, 128], device="cuda", dtype=torch.int32),
                2, 128, causal=False,
                block_table=torch.tensor([[0, -1]], device="cuda", dtype=torch.int32))
            self.assertEqual(len(low_varlen_calls), 1)

            # All-zero effective paged K returns zeroed output directly without calling low_varlen_fwd
            out_pg_empty = backend_sm90.flash_attn_varlen_func(
                q_pg, k_1pg, v_1pg, cu_q2, torch.tensor([0, 16], device="cuda", dtype=torch.int32),
                2, 16, causal=False, block_table=bt_1,
                seqused_k=torch.tensor([0], device="cuda", dtype=torch.int32))
            np.testing.assert_array_equal(out_pg_empty.float().cpu().numpy(), np.zeros((2, 4, 128), dtype=np.float32))
            self.assertEqual(len(low_varlen_calls), 1)
            low_varlen_calls.clear()

            # 2) P1-2: SM90 FA3 dense & varlen decline offset-1 misaligned FP16 views and realign for FA2
            big_d = torch.ones((1 * 4 * 4 * 64 + 1,), device="cuda", dtype=torch.float16)
            q_d_bad = big_d[1:].view(1, 4, 4, 64)
            q_d_ok = torch.randn((1, 4, 4, 64), device="cuda", dtype=torch.float16)
            self.assertEqual(int(q_d_bad._storage_offset()), 1)
            backend_sm90.flash_attn_func(q_d_bad, q_d_ok, q_d_ok, causal=False)
            self.assertEqual(fa3_dense_calls, [])
            self.assertEqual(low_fwd_calls, [(0, 0)])
            backend_sm90.flash_attn_func(q_d_ok, q_d_ok, q_d_ok, causal=False)
            self.assertEqual(len(fa3_dense_calls), 1)

            big_v = torch.ones((5 * 4 * 64 + 1,), device="cuda", dtype=torch.float16)
            q_v_bad = big_v[1:].view(5, 4, 64)
            q_v_ok = torch.randn((5, 4, 64), device="cuda", dtype=torch.float16)
            cu5 = torch.tensor([0, 5], device="cuda", dtype=torch.int32)
            backend_sm90.flash_attn_varlen_func(q_v_bad, q_v_ok, q_v_ok, cu5, cu5, 5, 5, causal=False)
            self.assertEqual(fa3_varlen_calls, [])
            self.assertEqual(low_varlen_calls[-1][3:], (0, 0))
            backend_sm90.flash_attn_varlen_func(q_v_ok, q_v_ok, q_v_ok, cu5, cu5, 5, 5, causal=False)
            self.assertEqual(len(fa3_varlen_calls), 1)
            low_varlen_calls.clear()

            # 3) P1-3: Non-paged GQA max_seqlen_q=1 with empty Q segment / unused Q tail bumps call max_q to 2
            q_gqa = torch.randn((2, 4, 128), device="cuda", dtype=torch.bfloat16)
            k_gqa = torch.randn((2, 2, 128), device="cuda", dtype=torch.bfloat16)
            v_gqa = torch.randn((2, 2, 128), device="cuda", dtype=torch.bfloat16)
            cu_q_empty_seg = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
            cu_k_two = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
            su_two = torch.tensor([1, 1], device="cuda", dtype=torch.int32)
            backend_sm90.flash_attn_varlen_func(
                q_gqa, k_gqa, v_gqa, cu_q_empty_seg, cu_k_two, 1, 1, causal=False, seqused_k=su_two)
            self.assertEqual(low_varlen_calls[-1][:3], (2, 1, True))

            # Uniform 1-token-per-batch GQA (no empty segment, no unused Q tail) keeps max_seqlen_q=1
            cu_q_uniform = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
            backend_sm90.flash_attn_varlen_func(
                q_gqa, k_gqa, v_gqa, cu_q_uniform, cu_k_two, 1, 1, causal=False, seqused_k=su_two)
            self.assertEqual(low_varlen_calls[-1][:3], (1, 1, False))

            # 4) P2-1: Non-None alibi_slopes is rejected upfront by _check_args()
            alibi = torch.zeros((4,), device="cuda", dtype=torch.float32)
            with self.assertRaises((NotImplementedError, RuntimeError, ValueError)):
                backend_sm90.flash_attn_func(q_d_ok, q_d_ok, q_d_ok, alibi_slopes=alibi)
            with self.assertRaises((NotImplementedError, RuntimeError, ValueError)):
                backend_sm90.flash_attn_varlen_func(q_v_ok, q_v_ok, q_v_ok, cu5, cu5, 5, 5, alibi_slopes=alibi)


if __name__ == "__main__":
    unittest.main()
