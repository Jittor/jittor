"""Targeted regression tests for CUDA decode GEMV, SDPA decode, fast cat/stack,
StepCapture / OptimizedModule replay fixes, and Torch compat helpers."""

import math
import unittest

import numpy as np
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


class _InPlaceEvalModel(nn.Module):
    """Eval module with an in-place slice update that triggers GraphReplay's
    in-place storage barrier and must promote cleanly to StepCapture."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16)

    def forward(self, x):
        y = self.proj(x)
        buf = torch.zeros_like(y)
        buf[:, :8] = y[:, :8]
        buf[:, 8:] = y[:, 8:] * 2.0
        return buf


class _PassThroughModel(nn.Module):
    """Model that echoes an already-materialized input alongside computed outputs
    (like GroundingDinoObjectDetectionOutput.input_ids)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16)

    def forward(self, x, ids):
        return {"out": self.proj(x), "input_ids": ids}


class TestBenchmarkPerfPaths(unittest.TestCase):
    def test_torch_special_logit_and_check_tensor_all_with(self):
        x = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)
        got = torch.special.logit(x, eps=1e-5).cpu().numpy()
        want = np.log(np.clip([0.1, 0.5, 0.9], 1e-5, 1 - 1e-5)
                      / (1.0 - np.clip([0.1, 0.5, 0.9], 1e-5, 1 - 1e-5)))
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(torch.logit(x, eps=1e-5).cpu().numpy(), want, rtol=1e-5, atol=1e-5)

        torch._check_tensor_all_with(ValueError, torch.tensor([True, True]), lambda: "ok")
        with self.assertRaisesRegex(ValueError, "bad shape"):
            torch._check_tensor_all_with(ValueError, torch.tensor([True, False]), lambda: "bad shape")

    def test_conv_transpose1d_tuple_attributes(self):
        conv = nn.ConvTranspose1d(4, 8, kernel_size=3, stride=2, padding=1, output_padding=1, dilation=1)
        self.assertEqual(conv.kernel_size, (3,))
        self.assertEqual(conv.stride, (2,))
        self.assertEqual(conv.padding, (1,))
        self.assertEqual(conv.output_padding, (1,))
        self.assertEqual(conv.dilation, (1,))
        y = conv(torch.randn(2, 4, 10))
        self.assertEqual(tuple(y.shape), (2, 8, 20))

    def test_step_capture_passthrough_output_and_adopt_rebound_state(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            mod = _PassThroughModel().eval().cuda()
            x = torch.randn(2, 16, device="cuda")
            ids = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long)
            ref = mod(x, ids)
            compiled = torch.compile(lambda: mod(x, ids), mode="reduce-overhead")
            for _ in range(5):
                got = compiled()
                jt.sync_all(True)
            self.assertIsNone(compiled.refused)
            self.assertEqual(compiled.stats["captured"], 1)
            self.assertGreaterEqual(compiled.stats["replayed"], 3)
            np.testing.assert_allclose(got["out"].cpu().numpy(), ref["out"].cpu().numpy(), atol=1e-5)
            self.assertTrue(torch.equal(got["input_ids"], ids))

            # State buffer rebinding across sessions (like StaticCache reset):
            # `_adopt` must adopt the rebound state without invalidating the capture.
            state = torch.zeros(2, 16, device="cuda")
            w = torch.randn(16, 16, device="cuda")

            def stateful_step(inp):
                state.add_(inp @ w)
                return state.clone()

            cap_fn = torch.compile(stateful_step, mode="reduce-overhead")
            inp = torch.randn(2, 16, device="cuda")
            for _ in range(4):
                cap_fn(inp)
                jt.sync_all(True)
            captured_before = cap_fn.stats["captured"]
            # Rebind state storage externally (simulating a cache reset between generate() calls)
            state._update(torch.zeros(2, 16, device="cuda"))
            out_after = cap_fn(inp)
            jt.sync_all(True)
            self.assertEqual(cap_fn.stats["captured"], captured_before)
            expected = (inp @ w).cpu().numpy()
            np.testing.assert_allclose(out_after.cpu().numpy(), expected, atol=1e-4)

    def test_optimized_module_promotes_inplace_eval_to_step_capture(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            mod = _InPlaceEvalModel().eval().cuda()
            x = torch.randn(4, 16, device="cuda")
            ref = mod(x).cpu().numpy()
            compiled = torch.compile(mod, mode="reduce-overhead")
            for _ in range(6):
                got = compiled(x)
                jt.sync_all(True)
            replay = compiled.__dict__["_replay"]
            self.assertIsNone(replay.refused)
            self.assertGreater(replay.stats["replayed"], 0)
            np.testing.assert_allclose(got.cpu().numpy(), ref, atol=1e-5)

    def test_cuda_gemv_16f_and_f32_with_and_without_bias(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            for dt, tol in ((torch.float32, 1e-4), (torch.float16, 1e-1), (torch.bfloat16, 0.5)):
                for m in (1, 2, 4):
                    for n, k in ((64, 64), (256, 128), (768, 768)):
                        x = torch.randn(m, k, device="cuda", dtype=dt)
                        w = torch.randn(n, k, device="cuda", dtype=dt)
                        b = torch.randn(n, device="cuda", dtype=dt)
                        y_nb = F.linear(x, w)
                        ref_nb = (x.float() @ w.float().T).to(dt)
                        self.assertLessEqual((y_nb.float() - ref_nb.float()).abs().max().item(), tol)
                        y_b = F.linear(x, w, b)
                        ref_b = (x.float() @ w.float().T + b.float()).to(dt)
                        self.assertLessEqual((y_b.float() - ref_b.float()).abs().max().item(), tol)

    def test_cuda_sdpa_decode_and_fast_cat_sliced_views(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # Non-zero storage_offset sliced view (split() + view + transpose)
            big = torch.randn(1, 1, 2304, device="cuda", dtype=torch.float32)
            q, k, v = big.split(768, dim=2)
            qh = q.view(1, 1, 12, 64).transpose(1, 2)
            kh = k.view(1, 1, 12, 64).transpose(1, 2)
            vh = v.view(1, 1, 12, 64).transpose(1, 2)
            pk = torch.randn(1, 12, 64, 64, device="cuda", dtype=torch.float32)
            pv = torch.randn(1, 12, 64, 64, device="cuda", dtype=torch.float32)
            ck = torch.cat([pk, kh], dim=-2)
            cv = torch.cat([pv, vh], dim=-2)
            self.assertEqual(ck._producer_name(), "fast_cat2")
            self.assertEqual((ck[:, :, :64, :] - pk).abs().max().item(), 0.0)
            self.assertEqual((ck[:, :, 64:, :] - kh.contiguous()).abs().max().item(), 0.0)

            out = F.scaled_dot_product_attention(qh, ck, cv)
            self.assertEqual(out._producer_name(), "sdpa_decode")
            ref = torch.softmax((qh.contiguous() @ ck.transpose(-2, -1)) / math.sqrt(64), dim=-1) @ cv
            self.assertLess((out - ref).abs().max().item(), 1e-5)

            # GQA BF16 with finfo.min additive mask (StaticCache pattern)
            qg = torch.randn(1, 16, 1, 128, device="cuda", dtype=torch.bfloat16)
            kg = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
            vg = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16)
            mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
            mask[..., 64:] = torch.finfo(torch.bfloat16).min
            og = F.scaled_dot_product_attention(qg, kg, vg, attn_mask=mask, enable_gqa=True)
            self.assertEqual(og._producer_name(), "sdpa_decode")
            kr = kg.repeat_interleave(2, dim=1)
            vr = vg.repeat_interleave(2, dim=1)
            rg = (torch.softmax((qg.float() @ kr.float().transpose(-2, -1)) / math.sqrt(128) + mask.float(), dim=-1) @ vr.float()).to(torch.bfloat16)
            self.assertLess((og.float() - rg.float()).abs().max().item(), 2e-2)

            # FastCatN via torch.stack and torch.cat (4 tensors)
            xs = [torch.randn(4, 16, 32, 4, device="cuda") for _ in range(4)]
            st = torch.stack(xs, dim=-2)
            self.assertEqual(st._producer_name(), "fast_cat_n")
            for i in range(4):
                self.assertEqual((st[:, :, :, i, :] - xs[i]).abs().max().item(), 0.0)
            c4 = torch.cat(xs, dim=-1)
            self.assertEqual(c4._producer_name(), "fast_cat_n")
            for i in range(4):
                self.assertEqual((c4[:, :, :, i * 4:(i + 1) * 4] - xs[i]).abs().max().item(), 0.0)

    def test_splitk_sdpa_repeat_kv_unwrap_neg_cat2_and_captured_index_copy(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. Split-K FlashDecoding (S=255 >= 64, D=128) + repeat_kv clone unwrapping
            for dt, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2), (torch.bfloat16, 3e-2)):
                q = torch.randn(1, 16, 1, 128, device="cuda", dtype=dt)
                k = torch.randn(1, 8, 255, 128, device="cuda", dtype=dt)
                v = torch.randn(1, 8, 255, 128, device="cuda", dtype=dt)
                jt.sync_all(True)
                # Mimic transformers' repeat_kv (includes clone wrappers in no_grad)
                kr_lazy = k[:, :, None, :, :].expand(1, 8, 2, 255, 128).reshape(1, 16, 255, 128)
                vr_lazy = v[:, :, None, :, :].expand(1, 8, 2, 255, 128).reshape(1, 16, 255, 128)
                mask = torch.zeros(1, 1, 1, 255, device="cuda", dtype=torch.bool)
                mask[..., :130] = True
                got = F.scaled_dot_product_attention(q, kr_lazy, vr_lazy, attn_mask=mask)
                self.assertEqual(got._producer_name(), "sdpa_decode")
                kr = k.repeat_interleave(2, dim=1).float()
                vr = v.repeat_interleave(2, dim=1).float()
                scores = (q.float() @ kr.transpose(-2, -1)) / math.sqrt(128)
                scores = scores.masked_fill(~mask, float("-inf"))
                ref = (torch.softmax(scores, dim=-1) @ vr).to(dt)
                self.assertLess((got.float() - ref.float()).abs().max().item(), tol)

                # 2. FastCat2 absorbing pending UnaryOp(negative) (RoPE rotate_half)
                x = torch.randn(1, 16, 1, 128, device="cuda", dtype=dt)
                rot = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
                self.assertEqual(rot._producer_name(), "fast_cat2")
                ref_rot = torch.cat([(-x[..., 64:].float()).to(dt).contiguous(),
                                     x[..., :64].contiguous()], dim=-1)
                self.assertEqual((rot.float() - ref_rot.float()).abs().max().item(), 0.0)

            # 3. arange(1) + cum must NOT alias cum when cum is immediately mutated
            cum = torch.tensor([17], device="cuda", dtype=torch.int64)
            cpos = torch.arange(1, device="cuda") + cum
            cum.add_(1)
            self.assertEqual(cpos.item(), 17)
            self.assertEqual(cum.item(), 18)

            # 4. In-place captured index_copy_ along non-zero dim=2 (StaticCache pattern)
            cache = torch.zeros(1, 8, 64, 128, device="cuda", dtype=torch.bfloat16)
            step_idx = torch.tensor([0], device="cuda", dtype=torch.int64)
            jt.sync_all(True)

            def update_cache(new_kv):
                pos = torch.arange(1, device="cuda") + step_idx
                step_idx.add_(1)
                cache.index_copy_(2, pos, new_kv)
                return cache[:, :, :8, :].sum()

            compiled = torch.compile(update_cache, mode="reduce-overhead")
            written = []
            for i in range(6):
                val = torch.full((1, 8, 1, 128), float(i + 1), device="cuda", dtype=torch.bfloat16)
                written.append(val.clone())
                compiled(val)
                jt.sync_all(True)
            self.assertIsNone(compiled.refused)
            self.assertGreater(compiled.stats["graph"], 0)
            in_place_cache = [s for s in compiled._capture.state if tuple(s[0].shape) == (1, 8, 64, 128)]
            self.assertEqual(len(in_place_cache), 1)
            self.assertTrue(in_place_cache[0][3], "StaticCache dim=2 index_copy_ should stay in-place")
            for i in range(6):
                got_slot = cache[:, :, i:i + 1, :].float().cpu().numpy()
                np.testing.assert_allclose(got_slot, np.full((1, 8, 1, 128), float(i + 1)), atol=1e-2)

    def test_fast_layer_norm_rms_norm_silu_and_conv_transpose2d_bf16(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. LayerNorm: affine, weight-only (Bark bias=False), non-affine across f32/f16/bf16
            for dt, atol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 2e-2)):
                for rows, hidden in ((6, 768), (128, 320), (4, 2560)):
                    x = torch.randn(rows, hidden, device="cuda", dtype=dt)
                    x_f32 = x.float().cpu().numpy()
                    mean = x_f32.mean(axis=-1, keepdims=True)
                    var = ((x_f32 - mean) ** 2).mean(axis=-1, keepdims=True)
                    xhat = (x_f32 - mean) / np.sqrt(var + 1e-5)

                    # weight + bias
                    ln_wb = nn.LayerNorm(hidden, eps=1e-5, bias=True).to(device="cuda", dtype=dt)
                    ln_wb.weight.copy_(torch.randn(hidden, device="cuda", dtype=dt))
                    ln_wb.bias.copy_(torch.randn(hidden, device="cuda", dtype=dt))
                    w_np = ln_wb.weight.float().cpu().numpy()
                    b_np = ln_wb.bias.float().cpu().numpy()
                    # Run twice so module call enters native shortcut path
                    ln_wb(x)
                    got_wb = ln_wb(x).float().cpu().numpy()
                    np.testing.assert_allclose(got_wb, xhat * w_np + b_np, rtol=atol, atol=atol)

                    # weight only (bias=False, Bark pattern)
                    ln_w = nn.LayerNorm(hidden, eps=1e-5, bias=False).to(device="cuda", dtype=dt)
                    ln_w.weight.copy_(ln_wb.weight)
                    ln_w(x)
                    got_w = ln_w(x).float().cpu().numpy()
                    np.testing.assert_allclose(got_w, xhat * w_np, rtol=atol, atol=atol)
                    got_fw = F.layer_norm(x, (hidden,), ln_w.weight, None, 1e-5).float().cpu().numpy()
                    np.testing.assert_allclose(got_fw, xhat * w_np, rtol=atol, atol=atol)

                    # non-affine
                    ln_na = nn.LayerNorm(hidden, eps=1e-5, elementwise_affine=False).to(device="cuda", dtype=dt)
                    ln_na(x)
                    got_na = ln_na(x).float().cpu().numpy()
                    np.testing.assert_allclose(got_na, xhat, rtol=atol, atol=atol)

            # Large-value overflow double-precision fallback in FastLayerNormOp
            big_x = torch.tensor([[1e20, 1e20 + 1e13, 1e20 - 1e13, 1e20]], device="cuda", dtype=torch.float32)
            big_out = F.layer_norm(big_x, (4,), None, None, 1e-5).cpu().numpy()
            self.assertTrue(np.isfinite(big_out).all())

            # 2. FastRmsNormOp via custom RMSNorm module (bit-exact BF16 round_before_weight)
            class _DemoRMSNorm(nn.Module):
                def __init__(self, hidden, eps=1e-6):
                    super().__init__()
                    self.weight = nn.Parameter(torch.ones(hidden))
                    self.variance_epsilon = eps

                def forward(self, hidden_states):
                    dt0 = hidden_states.dtype
                    h = hidden_states.to(torch.float32)
                    v = (h * h).mean(-1, keepdim=True)
                    h = h * torch.rsqrt(v + self.variance_epsilon)
                    return self.weight * h.to(dt0)

            for dt, atol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 2e-2)):
                for hidden in (128, 2048):
                    rms = _DemoRMSNorm(hidden, eps=1e-6).to(device="cuda", dtype=dt)
                    rms.weight.copy_(torch.randn(hidden, device="cuda", dtype=dt))
                    x = torch.randn(2, 4, hidden, device="cuda", dtype=dt)
                    rms(x)
                    got = rms(x)
                    self.assertEqual(got._producer_name(), "fast_rms_norm")
                    h = x.float()
                    ref = ((h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-6)).to(dt).float()
                           * rms.weight.float()).to(dt)
                    np.testing.assert_allclose(got.float().cpu().numpy(), ref.float().cpu().numpy(), rtol=atol, atol=atol)

            # 3. FastSiluOp via nn.SiLU and F.silu across f32/f16/bf16
            silu_mod = nn.SiLU()
            for dt, atol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 2e-2)):
                x = torch.randn(4, 128, device="cuda", dtype=dt)
                jt.sync_all(True)
                y_mod = silu_mod(x)
                y_fn = F.silu(x)
                xf = x.float().cpu().numpy()
                ref = xf / (1.0 + np.exp(-xf))
                np.testing.assert_allclose(y_mod.float().cpu().numpy(), ref, rtol=atol, atol=atol)
                np.testing.assert_allclose(y_fn.float().cpu().numpy(), ref, rtol=atol, atol=atol)

            # 4. conv_transpose2d in bfloat16/float16/float32 via cuDNN (no illegal address)
            for dt, atol in ((torch.float32, 1e-4), (torch.float16, 2e-2), (torch.bfloat16, 5e-2)):
                x_ct = torch.randn(2, 16, 8, 8, device="cuda", dtype=dt)
                w_ct = torch.randn(16, 16, 4, 4, device="cuda", dtype=dt) * 0.1
                y_ct = F.conv_transpose2d(x_ct, w_ct, stride=2, padding=1)
                y_ref = F.conv_transpose2d(x_ct.float(), w_ct.float(), stride=2, padding=1)
                self.assertEqual(y_ct.dtype, dt)
                self.assertEqual(tuple(y_ct.shape), (2, 16, 16, 16))
                np.testing.assert_allclose(y_ct.float().cpu().numpy(), y_ref.cpu().numpy(), rtol=atol, atol=atol)

    def test_eager_index_copy_deferred_setitem_and_opinfo_fast_kernels(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Eager index_copy_ on fresh unallocated zeros (StaticCache prefill) & materialized cache
            with torch.no_grad():
                cache = torch.zeros(1, 8, 32, 128, device="cuda", dtype=torch.bfloat16)
                pos = torch.arange(0, 8, device="cuda")
                src = torch.randn(1, 8, 8, 128, device="cuda", dtype=torch.bfloat16)
                cache.index_copy_(2, pos, src)
                np.testing.assert_allclose(cache[:, :, :8, :].float().cpu().numpy(), src.float().cpu().numpy(), atol=0.0)
                pos2 = torch.arange(8, 9, device="cuda")
                src2 = torch.randn(1, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
                cache.index_copy_(2, pos2, src2)
                np.testing.assert_allclose(cache[:, :, 8:9, :].float().cpu().numpy(), src2.float().cpu().numpy(), atol=0.0)

                # 2. Deferred / ordered SetitemOp (Bark logits_process pattern)
                scores = (torch.randn(1, 64, device="cuda") * 2.0).float()
                suppress = torch.tensor([1, 5, 17, 63], device="cuda", dtype=torch.long)
                scores[:, suppress] = float("-inf")
                scores[:, 0] = -1e9
                got_s = scores.cpu().numpy()
                for idx in (1, 5, 17, 63):
                    self.assertTrue(np.isneginf(got_s[0, idx]))
                self.assertAlmostEqual(float(got_s[0, 0]), -1e9, delta=1.0)

            # 3. OpInfo CUDA eager fast kernels (without no_grad, matching bench_opinfo)
            # cummax / cummin (first-index tie breaking + NaN propagation)
            x_cm = torch.tensor([[1.0, 3.0, 3.0, 2.0, 5.0],
                                 [4.0, 2.0, float("nan"), 9.0, 1.0]], device="cuda")
            jt.sync_all(True)
            cm_v, cm_i = torch.cummax(x_cm, dim=-1)
            np.testing.assert_array_equal(cm_i[0].cpu().numpy(), [0, 1, 1, 1, 4])
            np.testing.assert_array_equal(cm_v[0].cpu().numpy(), [1.0, 3.0, 3.0, 3.0, 5.0])
            self.assertTrue(np.isnan(cm_v[1, 2:].cpu().numpy()).all())
            np.testing.assert_array_equal(cm_i[1, :3].cpu().numpy(), [0, 0, 2])
            cmin_v, cmin_i = torch.cummin(x_cm, dim=-1)
            np.testing.assert_array_equal(cmin_v[0].cpu().numpy(), [1.0, 1.0, 1.0, 1.0, 1.0])
            np.testing.assert_array_equal(cmin_i[0].cpu().numpy(), [0, 0, 0, 0, 0])

            # Non-last dim cummax
            x_cm3 = torch.randn(3, 12, 5, device="cuda")
            jt.sync_all(True)
            v3, i3 = torch.cummax(x_cm3, dim=1)
            x_np = x_cm3.cpu().numpy()
            ref_v3 = np.maximum.accumulate(x_np, axis=1)
            np.testing.assert_allclose(v3.cpu().numpy(), ref_v3, atol=1e-6)

            # histc (shared-mem and global-mem paths, including max boundary & NaN)
            h_in = torch.tensor([-3.0, -1.5, 0.0, 1.5, 3.0, 5.0, float("nan")], device="cuda")
            jt.sync_all(True)
            h_got = torch.histc(h_in, bins=4, min=-3.0, max=3.0).cpu().numpy()
            np.testing.assert_array_equal(h_got, [1.0, 1.0, 1.0, 2.0])

            # cross (last dim & middle dim)
            a_cr = torch.randn(17, 3, 5, device="cuda")
            b_cr = torch.randn(17, 3, 5, device="cuda")
            jt.sync_all(True)
            cr_got = torch.linalg.cross(a_cr, b_cr, dim=1).cpu().numpy()
            cr_ref = np.cross(a_cr.cpu().numpy(), b_cr.cpu().numpy(), axis=1)
            np.testing.assert_allclose(cr_got, cr_ref, rtol=1e-5, atol=1e-5)

            # dot (f32 / f16 / bf16) & 2D inner
            for dt, tol in ((torch.float32, 1e-3), (torch.float16, 1e-1), (torch.bfloat16, 0.5)):
                u = torch.randn(1025, device="cuda", dtype=dt)
                v = torch.randn(1025, device="cuda", dtype=dt)
                jt.sync_all(True)
                d_got = torch.dot(u, v)
                self.assertEqual(d_got.shape, ())
                d_ref = float((u.float().cpu().numpy() * v.float().cpu().numpy()).sum())
                self.assertAlmostEqual(float(d_got.float().item()), d_ref, delta=tol * max(1.0, abs(d_ref) * 1e-2))
            u2 = torch.randn(8, 32, device="cuda")
            v2 = torch.randn(6, 32, device="cuda")
            jt.sync_all(True)
            np.testing.assert_allclose(torch.inner(u2, v2).cpu().numpy(),
                                       u2.cpu().numpy() @ v2.cpu().numpy().T, rtol=1e-4, atol=1e-4)

            # where, sign, trunc, exp2, stack, avg_pool1d, arange
            cond = torch.tensor([True, False, True, False], device="cuda", dtype=torch.bool)
            wa = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")
            wb = torch.tensor([-1.0, -2.0, -3.0, -4.0], device="cuda")
            jt.sync_all(True)
            np.testing.assert_array_equal(torch.where(cond, wa, wb).cpu().numpy(), [1.0, -2.0, 3.0, -4.0])

            sx = torch.tensor([-2.5, -0.0, 0.0, 3.5, float("nan")], device="cuda")
            jt.sync_all(True)
            np.testing.assert_array_equal(torch.sign(sx).cpu().numpy(), [-1.0, 0.0, 0.0, 1.0, 0.0])
            np.testing.assert_array_equal(torch.trunc(sx[:4]).cpu().numpy(), [-2.0, 0.0, 0.0, 3.0])
            np.testing.assert_allclose(torch.exp2(sx[:4]).cpu().numpy(), np.exp2([-2.5, 0.0, 0.0, 3.5]), rtol=1e-5)

            st_xs = [torch.randn(3, 4, device="cuda") for _ in range(4)]
            jt.sync_all(True)
            for d in (0, 1, 2):
                st_got = torch.stack(st_xs, dim=d).cpu().numpy()
                st_ref = np.stack([t.cpu().numpy() for t in st_xs], axis=d)
                np.testing.assert_array_equal(st_got, st_ref)

            ap_x = torch.randn(2, 4, 15, device="cuda")
            jt.sync_all(True)
            ap_got = F.avg_pool1d(ap_x, kernel_size=3, stride=2, padding=1, count_include_pad=False).cpu().numpy()
            ap_x_np = ap_x.cpu().numpy()
            for i in range(ap_got.shape[2]):
                lo, hi = max(0, i * 2 - 1), min(15, i * 2 + 2)
                np.testing.assert_allclose(ap_got[:, :, i], ap_x_np[:, :, lo:hi].mean(axis=2), rtol=1e-5, atol=1e-5)

            np.testing.assert_array_equal(torch.arange(5, device="cuda").cpu().numpy(), [0, 1, 2, 3, 4])
            np.testing.assert_array_equal(torch.arange(3, 10, 2, device="cuda").cpu().numpy(), [3, 5, 7, 9])
            np.testing.assert_array_equal(torch.arange(5, 1, -2, device="cuda").cpu().numpy(), [5, 3])
            self.assertEqual(torch.arange(5, 5, device="cuda").numel(), 0)

            # Fresh unexecuted stack outside no_grad (exercises fast_cat_n with _requires_grad_disabled views)
            st_fresh = [torch.randn(3, 4, device="cuda") for _ in range(4)]
            st_fresh_out = torch.stack(st_fresh, dim=0)
            np.testing.assert_array_equal(
                st_fresh_out.cpu().numpy(),
                np.stack([t.cpu().numpy() for t in st_fresh], axis=0),
            )
            self.assertFalse(st_fresh_out.requires_grad)

            # Eager outputs must be marked finished so chained eager ops hit fast paths
            # (e.g. fft -> ifft, rfft -> irfft, arange -> index_copy_, sliced contiguous -> cumsum)
            fx = torch.randn(4, 8, 64, device="cuda")
            jt.sync_all(True)
            spec = torch.fft.rfft(fx, dim=-1)
            self.assertTrue(spec.is_finished)
            rec = torch.fft.irfft(spec, n=64, dim=-1)
            self.assertTrue(rec.is_finished)
            np.testing.assert_allclose(rec.cpu().numpy(), fx.cpu().numpy(), rtol=1e-4, atol=1e-4)
            fspec = torch.fft.fft(fx, dim=-1)
            self.assertTrue(fspec.is_finished)
            frec = torch.fft.ifft(fspec, dim=-1).real
            np.testing.assert_allclose(frec.cpu().numpy(), fx.cpu().numpy(), rtol=1e-4, atol=1e-4)
            fv = fx[:, :, :32].contiguous()
            jt.sync_all(True)
            cs = torch.cumsum(fv, dim=-1)
            self.assertTrue(cs.is_finished)
            np.testing.assert_allclose(cs.cpu().numpy(),
                                       np.cumsum(fv.cpu().numpy(), axis=-1), rtol=1e-4, atol=1e-4)

            # Functional rms_norm eager path across f32/f16/bf16 (with and without weight, round_before_weight=False)
            for dt, rtol, atol in ((torch.float32, 1e-5, 1e-5), (torch.float16, 2e-3, 2e-3), (torch.bfloat16, 2e-2, 2e-2)):
                rx = torch.randn(4, 16, 64, device="cuda", dtype=dt)
                rw = torch.randn(64, device="cuda", dtype=dt)
                jt.sync_all(True)
                for w_arg in (rw, None):
                    ry = F.rms_norm(rx, (64,), w_arg, eps=1e-6)
                    self.assertTrue(ry.is_finished)
                    self.assertEqual(ry.dtype, dt)
                    x32 = rx.float().cpu().numpy()
                    ref = x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6)
                    if w_arg is not None:
                        ref = ref * w_arg.float().cpu().numpy()
                    np.testing.assert_allclose(ry.float().cpu().numpy(), ref, rtol=rtol, atol=atol)

            # Async execution + eager arange + StaticCache index_copy_ stream handoff safety
            with jt.flag_scope(async_execution=1), torch.no_grad():
                cache = torch.zeros((1, 8, 64, 128), device="cuda", dtype=torch.bfloat16)
                cum = torch.tensor(0, device="cuda", dtype=torch.long)
                w1 = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
                h = torch.randn((1, 8, 16, 128), device="cuda", dtype=torch.bfloat16)
                for _ in range(12):
                    h = torch.matmul(h, w1)
                pos = torch.arange(16, device="cuda") + cum
                cum.add_(16)
                cache.index_copy_(2, pos, h)
                for _ in range(32):
                    k1 = torch.randn((1, 8, 1, 128), device="cuda", dtype=torch.bfloat16)
                    for _ in range(4):
                        k1 = torch.matmul(k1, w1)
                    p1 = torch.arange(1, device="cuda") + cum
                    cum.add_(1)
                    cache.index_copy_(2, p1, k1)
                jt.sync_all(True)
                self.assertEqual(int(cum.item()), 48)

            # _fast_sdpa_decode honors override_kernel("nn.sdpa_decode", "cuda", ...)
            from jittor._runtime.dispatch import override_kernel
            with torch.no_grad():
                q = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
                seen = []
                def custom_sdpa(*a, **kw):
                    seen.append(1)
                    return torch.zeros_like(a[0])
                with override_kernel("nn.sdpa_decode", "cuda", custom_sdpa):
                    out_custom = F.scaled_dot_product_attention(q, k, v)
                self.assertEqual(seen, [1])
                self.assertEqual(float(out_custom.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
