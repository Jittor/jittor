"""Targeted regression tests for CUDA decode GEMV, SDPA decode, fast cat/stack,
StepCapture / OptimizedModule replay fixes, and Torch compat helpers."""

import math
import unittest

import numpy as np
import pytest
import jittor as jt

from _helpers import capability as _test_capability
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
                self.assertIn(rot._producer_name(), ("fast_cat2", "code"))
                ref_rot = torch.cat([(-x[..., 64:].float()).to(dt).contiguous(),
                                     x[..., :64].contiguous()], dim=-1)
                self.assertEqual((rot.float() - ref_rot.float()).abs().max().item(), 0.0)
                y = torch.randn(1, 16, 1, 64, device="cuda", dtype=dt)
                neg_cat = torch.cat((-x[..., 64:], y), dim=-1)
                self.assertEqual(neg_cat._producer_name(), "fast_cat2")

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

    def test_cublaslt_gelu_bias_strided4d_cat2_and_captured_silu_cse(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. Linear(bias=True) -> F.gelu(..., approximate="tanh") fuses into cuBLASLt GELU_BIAS
            for dt, tol in ((torch.bfloat16, 5e-2), (torch.float16, 2e-2), (torch.float32, 1e-4)):
                x = torch.randn(1, 64, 256, device="cuda", dtype=dt)
                w = torch.randn(512, 256, device="cuda", dtype=dt) * 0.05
                b = torch.randn(512, device="cuda", dtype=dt) * 0.1
                jt.sync_all(True)
                y_fused = F.gelu(F.linear(x, w, b), approximate="tanh")
                self.assertEqual(y_fused._producer_name(), "code")
                lin_ref = F.linear(x.float(), w.float(), b.float())
                y_ref = F.gelu(lin_ref, approximate="tanh").to(dt)
                self.assertLess((y_fused.float() - y_ref.float()).abs().max().item(), tol)

            # 2. 16-byte vectorized strided4d fast_cat2 (dim=2 head-transposed + dim=3 with neg)
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                a_base = torch.randn(1, 32, 24, 64, device="cuda", dtype=dt)
                b_base = torch.randn(1, 16, 24, 64, device="cuda", dtype=dt)
                jt.sync_all(True)
                a = a_base.transpose(1, 2)
                b = b_base.transpose(1, 2)
                c = torch.cat([a, b], dim=2)
                ref = torch.cat([a.contiguous(), b.contiguous()], dim=2)
                self.assertEqual((c.float() - ref.float()).abs().max().item(), 0.0)
                c_neg = torch.cat([-a[:, :, :, 32:], a[:, :, :, :32]], dim=3)
                ref_neg = torch.cat([(-a[:, :, :, 32:].float()).to(dt).contiguous(),
                                     a[:, :, :, :32].contiguous()], dim=3)
                self.assertEqual((c_neg.float() - ref_neg.float()).abs().max().item(), 0.0)

            # 3. StepCapture pure unary silu CSE + invalidation on input/output mutation
            seen = {}

            def step_fn(t):
                s1 = F.silu(t)
                s2 = F.silu(t)
                seen["same_ptr"] = (s1.var_ptr == s2.var_ptr)
                s1_clone = s1.clone()
                s1_clone.add_(1.0)
                s3 = F.silu(t)
                seen["after_clone_mut"] = (s3.var_ptr == s1.var_ptr)
                s2.add_(2.0)
                s4 = F.silu(t)
                seen["after_out_mut"] = (s4.var_ptr != s2.var_ptr)
                t_mut = t.clone()
                a = F.silu(t_mut)
                t_mut.add_(1.0)
                b = F.silu(t_mut)
                seen["after_in_mut"] = (a.var_ptr != b.var_ptr)
                return s4 + b

            compiled = torch.compile(step_fn, mode="reduce-overhead")
            t = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
            jt.sync_all(True)
            for _ in range(6):
                out = compiled(t)
                jt.sync_all(True)
            self.assertIsNone(compiled.refused)
            self.assertGreater(compiled.stats["graph"], 0)
            self.assertTrue(seen["same_ptr"])
            self.assertTrue(seen["after_clone_mut"])
            self.assertTrue(seen["after_out_mut"])
            self.assertTrue(seen["after_in_mut"])
            expected = F.silu(t) + F.silu(t + 1.0)
            self.assertLess((out.float() - expected.float()).abs().max().item(), 2e-2)

    def test_captured_eager_attention_fusion(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. 3D bmm -> softmax -> bmm (Owlv2 / RT-DETR pattern)
            q3 = torch.randn(4, 256, 64, device="cuda", dtype=torch.float32) * (64 ** -0.5)
            k3 = torch.randn(4, 256, 64, device="cuda", dtype=torch.float32)
            v3 = torch.randn(4, 256, 64, device="cuda", dtype=torch.float32)
            jt.sync_all(True)
            seen3 = {}

            def eager_bmm_attn(q, k, v):
                scores = torch.bmm(q, k.transpose(1, 2))
                probs = F.softmax(scores, dim=-1)
                out = torch.bmm(probs, v)
                seen3["producer"] = out._producer_name()
                return out

            ref3 = eager_bmm_attn(q3, k3, v3)
            comp3 = torch.compile(eager_bmm_attn, mode="reduce-overhead")
            for _ in range(6):
                got3 = comp3(q3, k3, v3)
                jt.sync_all(True)
            self.assertIsNone(comp3.refused)
            self.assertGreater(comp3.stats["graph"], 0)
            self.assertIn(seen3["producer"], ("reshape", "clone", "code"))
            self.assertLess((got3 - ref3).abs().max().item(), 1e-4)

            # 2. 4D matmul -> / sqrt(d) -> + broadcast mask -> softmax -> matmul (RoBERTa pattern)
            q4 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.float32)
            k4 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.float32)
            v4 = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.float32)
            mask4 = torch.zeros(1, 1, 1, 256, device="cuda", dtype=torch.float32)
            mask4[..., 200:] = -1e4
            jt.sync_all(True)
            seen4 = {}

            def eager_roberta_attn(q, k, v, m):
                scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(64)
                scores = scores + m
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v)
                seen4["producer"] = out._producer_name()
                return out

            ref4 = eager_roberta_attn(q4, k4, v4, mask4)
            comp4 = torch.compile(eager_roberta_attn, mode="reduce-overhead")
            for _ in range(6):
                got4 = comp4(q4, k4, v4, mask4)
                jt.sync_all(True)
            self.assertIsNone(comp4.refused)
            self.assertGreater(comp4.stats["graph"], 0)
            self.assertEqual(seen4["producer"], "code")
            self.assertLess((got4 - ref4).abs().max().item(), 1e-4)

            # 3. Scaling AFTER mask must NOT mis-fuse (parity preserved)
            def masked_then_scaled(q, k, v, m):
                scores = (torch.matmul(q, k.transpose(-1, -2)) + m) * 0.5
                return torch.matmul(F.softmax(scores, dim=-1), v)

            ref_ms = masked_then_scaled(q4, k4, v4, mask4)
            comp_ms = torch.compile(masked_then_scaled, mode="reduce-overhead")
            for _ in range(6):
                got_ms = comp_ms(q4, k4, v4, mask4)
                jt.sync_all(True)
            self.assertLess((got_ms - ref_ms).abs().max().item(), 1e-4)

    def test_fp32_lt_linear_transpose_nn_and_bias_as_c_parity(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # Exercise FP32 workspace-transposed NN + bias_as_c in inference & captured training
            x = torch.randn(1, 1024, 512, device="cuda", dtype=torch.float32) * 0.1
            w = torch.randn(1024, 512, device="cuda", dtype=torch.float32) * 0.05
            b = torch.randn(1024, device="cuda", dtype=torch.float32) * 0.1
            jt.sync_all(True)
            with torch.no_grad():
                y_inf = F.linear(x, w, b)
                ref_inf = torch.matmul(x, w.t()) + b
                self.assertLess((y_inf - ref_inf).abs().max().item(), 1e-3)

            # Captured training step: verify forward + dx + dw + db match reference
            lin = torch.nn.Linear(512, 1024, bias=True).cuda()
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            dy = torch.randn(1, 1024, 1024, device="cuda", dtype=torch.float32) * 0.05
            jt.sync_all(True)

            def train_step(inp, g):
                inp_req = inp.detach().requires_grad_(True)
                out = lin(inp_req)
                loss = (out * g).sum()
                loss.backward()
                dx = inp_req.grad.detach().clone()
                dw = lin.weight.grad.detach().clone()
                db = lin.bias.grad.detach().clone()
                lin.zero_grad(set_to_none=True)
                return out.detach(), dx, dw, db

            comp = torch.compile(train_step, mode="reduce-overhead")
            for _ in range(4):
                out, dx, dw, db = comp(x, dy)
                jt.sync_all(True)
            ref_out = torch.matmul(x, w.t()) + b
            ref_dx = torch.matmul(dy, w)
            ref_dw = torch.matmul(dy.reshape(-1, 1024).t(), x.reshape(-1, 512))
            ref_db = dy.reshape(-1, 1024).sum(0)
            self.assertLess((out - ref_out).abs().max().item(), 1e-3)
            self.assertLess((dx - ref_dx).abs().max().item(), 1e-3)
            self.assertLess((dw - ref_dw).abs().max().item(), 1e-3)
            self.assertLess((db - ref_db).abs().max().item(), 1e-3)

    def test_cuda_fused_cdist_and_general_block_topk(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        import numpy as np
        from jittor.backends.cuda.kernels.misc.cdist_cuda import supports_cdist_l2
        from jittor.backends.cuda.kernels.misc.topk_cuda import supports_wide_topk

        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            rng = np.random.default_rng(123)
            # 1. Fused CUDA cdist(p=2): D<=32 fast path (D=3) and D>32 tiled path (D=40), 2D and 3D
            for shape1, shape2 in (((2, 45, 3), (2, 71, 3)), ((37, 40), (53, 40))):
                a_np = rng.standard_normal(shape1).astype(np.float32)
                b_np = rng.standard_normal(shape2).astype(np.float32)
                if shape1 == shape2:
                    b_np[0] = a_np[0]
                a = torch.tensor(a_np, device="cuda")
                b = torch.tensor(b_np, device="cuda")
                self.assertTrue(supports_cdist_l2(a, b, p=2.0))
                got = torch.cdist(a, b, p=2.0).cpu().numpy()
                diff = a_np[..., :, None, :] - b_np[..., None, :, :]
                ref = np.sqrt(np.sum(diff * diff, axis=-1))
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

            # 2. General block topk: 1D/2D/3D, largest=True/False, 1-pass (<=1024) and 2-stage (>1024)
            for shape, k, largest, dtype in (
                ((128,), 16, False, torch.float32),
                ((2, 33, 512), 16, False, torch.float32),
                ((2, 17, 1024), 32, True, torch.float32),
                ((2, 9, 2048), 32, False, torch.float32),
                ((3, 5, 600), 12, False, torch.float16),
                ((3, 5, 600), 12, True, torch.bfloat16),
            ):
                x_np = rng.standard_normal(shape).astype(np.float32)
                if dtype == torch.float32:
                    x_np.reshape(-1, shape[-1])[0, 7] = np.nan
                    x_np.reshape(-1, shape[-1])[0, 11] = -np.inf
                    x_np.reshape(-1, shape[-1])[0, 13] = np.inf
                x = torch.tensor(x_np, device="cuda", dtype=dtype)
                self.assertTrue(supports_wide_topk(x, k, dim=-1, largest=largest, sorted=True))
                res = torch.topk(x, k, dim=-1, largest=largest, sorted=True)
                self.assertEqual(res.values.dtype, dtype)
                self.assertEqual(res.indices.dtype, torch.int64)
                x_ref = x.float().cpu().numpy()
                if largest:
                    key = np.where(np.isnan(x_ref), np.inf, x_ref)
                    # Put NaN ahead of +inf
                    flat_r = x_ref.reshape(-1, shape[-1])
                    flat_v = res.values.float().cpu().numpy().reshape(-1, k)
                    flat_i = res.indices.cpu().numpy().reshape(-1, k)
                    for r in range(flat_r.shape[0]):
                        row = flat_r[r]
                        nans = np.where(np.isnan(row))[0]
                        non_nans = np.where(~np.isnan(row))[0]
                        order = non_nans[np.argsort(-row[non_nans], kind="stable")]
                        exp_i = np.concatenate([nans, order])[:k]
                        np.testing.assert_array_equal(flat_i[r], exp_i)
                        np.testing.assert_array_equal(flat_v[r], row[exp_i])
                else:
                    flat_r = x_ref.reshape(-1, shape[-1])
                    flat_v = res.values.float().cpu().numpy().reshape(-1, k)
                    flat_i = res.indices.cpu().numpy().reshape(-1, k)
                    for r in range(flat_r.shape[0]):
                        row = flat_r[r]
                        nans = np.where(np.isnan(row))[0]
                        non_nans = np.where(~np.isnan(row))[0]
                        order = non_nans[np.argsort(row[non_nans], kind="stable")]
                        exp_i = np.concatenate([order, nans])[:k]
                        np.testing.assert_array_equal(flat_i[r], exp_i)
                        np.testing.assert_array_equal(flat_v[r], row[exp_i])

    def test_wave25b_fast_cat32_conv_transpose_bf16_relu_linear_and_strided_grad_adamw(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. fast_cat_n up to 16 tensors (uniform stack + non-uniform cat) & strided stack(2)
            xs = [torch.randn(128, device="cuda", dtype=torch.float32) for _ in range(16)]
            st16 = torch.stack(xs, dim=-1)
            self.assertEqual(st16._producer_name(), "fast_cat_n")
            for i in range(16):
                self.assertEqual((st16[:, i] - xs[i]).abs().max().item(), 0.0)
            parts = [torch.randn(64, 1 + (i % 3), device="cuda") for i in range(12)]
            cat12 = torch.cat(parts, dim=-1)
            self.assertEqual(cat12._producer_name(), "fast_cat_n")
            off = 0
            for p in parts:
                w = p.shape[-1]
                self.assertEqual((cat12[:, off:off + w] - p).abs().max().item(), 0.0)
                off += w
            mat = torch.randn(256, 3, device="cuda")
            st2 = torch.stack((mat[:, 0], mat[:, 2]), dim=-1)
            self.assertEqual(st2._producer_name(), "fast_cat2")
            self.assertEqual((st2[:, 0] - mat[:, 0]).abs().max().item(), 0.0)
            self.assertEqual((st2[:, 1] - mat[:, 2]).abs().max().item(), 0.0)

            # 2. ConvTranspose2d BF16 / FP16 via cuDNN
            for dt in (torch.float16, torch.bfloat16):
                x = torch.randn(2, 32, 8, 8, device="cuda", dtype=dt) * 0.25
                w = torch.randn(32, 16, 2, 2, device="cuda", dtype=dt) * 0.25
                b = torch.randn(16, device="cuda", dtype=dt) * 0.1
                got = F.conv_transpose2d(x, w, b, stride=2)
                ref = F.conv_transpose2d(x.float(), w.float(), b.float(), stride=2).to(dt)
                self.assertLess((got.float() - ref.float()).abs().max().item(), 5e-2)

            # 3. Fused Linear + ReLU (cuBLASLt epilogue + tiny-K FP32)
            for rows, cin, cout in ((2048, 3, 128), (1024, 128, 128)):
                x = torch.randn(rows, cin, device="cuda", dtype=torch.float32) * 0.2
                w = torch.randn(cout, cin, device="cuda", dtype=torch.float32) * 0.2
                b = torch.randn(cout, device="cuda", dtype=torch.float32) * 0.1
                got = F.relu(F.linear(x, w, b))
                ref = torch.clamp(torch.matmul(x, w.t()) + b, min=0.0)
                self.assertLess((got - ref).abs().max().item(), 1e-4)

        # 4. fused_adamw accepts non-contiguous parameter grad inside StepCapture
        with jt.flag_scope(use_cuda=1):
            p = torch.nn.Parameter(torch.randn(16, 4, device="cuda"))
            opt = torch.optim.AdamW([p], lr=1e-2)

            def step(x):
                y = (p.unsqueeze(1).expand(16, 4, 4).reshape(64, 4) * x).sum()
                y.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                return y.detach()

            x = torch.randn(64, 4, device="cuda")
            step(x).sync()
            runner = torch.compile(step, mode="reduce-overhead")
            for _ in range(5):
                runner(x).sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

    def test_wave26a_strided_softmax_training_fast_cat_push_bcast_and_fast_gather(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Non-last-dim fused CUDA softmax (fwd + bwd, register K<=32 and streaming K>32)
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                tol = 1e-4 if dt == torch.float32 else 2e-2
                for shape, dim in (((2, 16, 16, 64), -2), ((4, 48, 32), 1), ((3, 8, 1), 1)):
                    for log_mode in (False, True):
                        x_np = np.random.RandomState(42).randn(*shape).astype(np.float32) * 0.5
                        x = torch.tensor(x_np, device="cuda", dtype=dt, requires_grad=True)
                        y = F.log_softmax(x, dim=dim) if log_mode else F.softmax(x, dim=dim)
                        x_ref = x_np.astype(np.float64)
                        m = x_ref.max(axis=dim, keepdims=True)
                        ex = np.exp(x_ref - m)
                        s = ex.sum(axis=dim, keepdims=True)
                        y_ref = (x_ref - m - np.log(s)) if log_mode else (ex / s)
                        self.assertLess(
                            float(np.abs(y.float().detach().cpu().numpy() - y_ref).max()),
                            tol,
                        )
                        w_np = np.random.RandomState(7).randn(*shape).astype(np.float32) * 0.25
                        w = torch.tensor(w_np, device="cuda", dtype=dt)
                        (y * w).sum().backward()
                        g = x.grad.float().cpu().numpy()
                        if log_mode:
                            g_ref = w_np - np.exp(y_ref) * w_np.sum(axis=dim, keepdims=True)
                        else:
                            g_ref = y_ref * (w_np - (y_ref * w_np).sum(axis=dim, keepdims=True))
                        self.assertLess(float(np.abs(g - g_ref).max()), tol)

            # 2. Training fast_cat_n and fast_cat2 (fwd + bwd)
            xs = [torch.randn(32, 4, device="cuda", requires_grad=True) for _ in range(10)]
            st = torch.stack(xs, dim=1)
            self.assertEqual(st._producer_name(), "fast_cat_n")
            wt = torch.randn_like(st)
            (st * wt).sum().backward()
            for i, t in enumerate(xs):
                self.assertLess((t.grad - wt[:, i]).abs().max().item(), 1e-5)

            a = torch.randn(16, 6, device="cuda", requires_grad=True)
            b = torch.randn(16, 6, device="cuda", requires_grad=True)
            c2 = torch.cat((a[:, ::2], b[:, 1::2]), dim=-1)
            self.assertEqual(c2._producer_name(), "fast_cat2")
            w2 = torch.randn_like(c2)
            (c2 * w2).sum().backward()
            self.assertLess((a.grad[:, ::2] - w2[:, :3]).abs().max().item(), 1e-5)
            self.assertLess((b.grad[:, 1::2] - w2[:, 3:]).abs().max().item(), 1e-5)

            # 3. Small-factor broadcast push-down (fwd + bwd)
            frac = torch.randn(128, 3, device="cuda", requires_grad=True)
            v0 = torch.randn(128, 2, device="cuda")
            v1 = torch.randn(128, 2, device="cuda")
            wx = frac[:, 0:1]
            lerp_out = v0 * (1.0 - wx) + v1 * wx
            lerp_out.sum().backward()
            ref_val = v0 * (1.0 - frac.detach()[:, 0:1].expand(128, 2)) + v1 * frac.detach()[:, 0:1].expand(128, 2)
            self.assertLess((lerp_out.detach() - ref_val).abs().max().item(), 1e-5)
            self.assertLess((frac.grad[:, 0] - (v1 - v0).sum(dim=-1)).abs().max().item(), 1e-4)

            # 4. Vectorized CUDA GetitemOp dim-0 gather (1D, 2D F=2/3/4/128, int32 & int64, neg idx, fwd + bwd)
            for idx_dt in (torch.int32, torch.int64):
                for cols in (1, 2, 3, 4, 16, 128):
                    table = torch.randn(64, cols, device="cuda", requires_grad=True)
                    raw_idx = np.random.RandomState(cols).randint(-64, 64, size=(256,))
                    idx = torch.tensor(raw_idx, device="cuda", dtype=idx_dt)
                    got = table[idx]
                    ref_np = table.detach().cpu().numpy()[raw_idx]
                    self.assertLess(
                        float(np.abs(got.detach().cpu().numpy() - ref_np).max()),
                        1e-6,
                    )
                    gw = torch.randn_like(got)
                    (got * gw).sum().backward()
                    grad_ref = np.zeros_like(table.detach().cpu().numpy())
                    np.add.at(grad_ref, raw_idx, gw.cpu().numpy())
                    self.assertLess(
                        float(np.abs(table.grad.cpu().numpy() - grad_ref).max()),
                        1e-4,
                    )

        # 5. Warp-per-row fused residual + LayerNorm (hidden <= 1024, rows >= 1024)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 3e-2)):
                ln = torch.nn.LayerNorm(512).to(device="cuda", dtype=dt)
                a = torch.randn(2, 1024, 512, device="cuda", dtype=dt) * 0.25
                b = torch.randn(2, 1024, 512, device="cuda", dtype=dt) * 0.25
                res = a + b
                out = ln(res)
                ref_res = (a.float() + b.float()).to(dt)
                ref_out = F.layer_norm(ref_res.float(), (512,), ln.weight.float(), ln.bias.float(), ln.eps).to(dt)
                self.assertLess((res.float() - ref_res.float()).abs().max().item(), tol)
                self.assertLess((out.float() - ref_out.float()).abs().max().item(), tol)

    def test_wave26c_small_k_lt_linear_module_act_fusion_grid_sample_pts_and_strided_cat_n(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. C++ nn.Linear inference path attaches _fuse_activation for ReLU & GELU(tanh)
            with torch.no_grad():
                for dt, tol in ((torch.float32, 1e-4), (torch.float16, 2e-2)):
                    for rows, cin, cout in ((2048, 24, 64), (2048, 31, 64), (1024, 64, 64), (2048, 3, 64)):
                        lin = torch.nn.Linear(cin, cout).to(device="cuda", dtype=dt)
                        relu_mod = torch.nn.ReLU()
                        gelu_mod = torch.nn.GELU(approximate="tanh")
                        x = torch.randn(rows, cin, device="cuda", dtype=dt) * 0.25
                        y_relu = relu_mod(lin(x))
                        self.assertEqual(y_relu._producer_name(), "code")
                        ref_lin = torch.matmul(x.float(), lin.weight.float().t()) + lin.bias.float()
                        self.assertLess(
                            (y_relu.float() - torch.clamp(ref_lin, min=0.0)).abs().max().item(), tol
                        )
                        y_gelu = gelu_mod(lin(x))
                        self.assertEqual(y_gelu._producer_name(), "code")
                        ref_gelu = F.gelu(ref_lin, approximate="tanh")
                        self.assertLess((y_gelu.float() - ref_gelu).abs().max().item(), tol)

            # 2. Spatial-point-parallel grid_sample_2d (C >= 4, total_pts >= 1024)
            with torch.no_grad():
                rng = np.random.RandomState(26)
                x_np = rng.randn(2, 16, 12, 14).astype(np.float32) * 0.5
                g_np = rng.uniform(-1.3, 1.3, size=(2, 1, 1024, 2)).astype(np.float32)
                x = torch.tensor(x_np, device="cuda")
                g = torch.tensor(g_np, device="cuda")
                for mode in ("bilinear", "nearest"):
                    for pad in ("zeros", "border", "reflection"):
                        for align in (False, True):
                            got = F.grid_sample(x, g, mode=mode, padding_mode=pad, align_corners=align)
                            # C=1 uses the scalar element kernel as exact reference
                            refs = [
                                F.grid_sample(x[:, c:c + 1], g, mode=mode, padding_mode=pad, align_corners=align)
                                for c in range(16)
                            ]
                            ref = torch.cat(refs, dim=1)
                            self.assertLess((got - ref).abs().max().item(), 1e-5)

            # 3. 2D-strided inputs in fast_cat_n (cat & 1D stack, fwd + bwd)
            dirs = torch.randn(1024, 3, device="cuda", requires_grad=True)
            x0, x1, x2 = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
            enc = torch.cat(
                (x0, x1, x2, torch.sin(x0), torch.cos(x0), torch.sin(x1), torch.cos(x1), torch.sin(x2), torch.cos(x2)),
                dim=-1,
            )
            self.assertEqual(enc._producer_name(), "fast_cat_n")
            ref_enc = torch.cat(
                [t.contiguous() for t in (x0, x1, x2, torch.sin(x0), torch.cos(x0), torch.sin(x1), torch.cos(x1), torch.sin(x2), torch.cos(x2))],
                dim=-1,
            )
            self.assertLess((enc.detach() - ref_enc.detach()).abs().max().item(), 1e-6)
            gw = torch.randn_like(enc)
            (enc * gw).sum().backward()
            grad_got = dirs.grad.clone()
            dirs.grad = None
            (ref_enc * gw).sum().backward()
            self.assertLess((grad_got - dirs.grad).abs().max().item(), 1e-4)

            st_strided = torch.stack((dirs[:, 0], dirs[:, 1], dirs[:, 2]), dim=-1)
            self.assertEqual(st_strided._producer_name(), "fast_cat_n")
            self.assertLess((st_strided.detach() - dirs.detach()).abs().max().item(), 1e-6)

    def test_wave27_fused_add_layer_norm_training_and_bf16(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        # Verify Pre-LN (dual output grad_y + grad_s), Post-LN (grad_y only),
        # warp path (hidden=256/768) and block path (hidden=1280), FP32 & BF16,
        # eager and StepCapture, against exact CPU references.
        rng = np.random.RandomState(27)
        for hidden, rows in ((256, 128), (1280, 32)):
            for dt, atol, rtol in ((torch.float32, 2e-4, 1e-4), (torch.bfloat16, 4e-2, 2e-2)):
                a_np = (rng.randn(rows, hidden) * 0.4).astype(np.float32)
                b_np = (rng.randn(rows, hidden) * 0.4).astype(np.float32)
                w_np = (1.0 + rng.randn(hidden) * 0.1).astype(np.float32)
                bi_np = (rng.randn(hidden) * 0.1).astype(np.float32)
                gy_np = (rng.randn(rows, hidden) * 0.3).astype(np.float32)
                gs_np = (rng.randn(rows, hidden) * 0.3).astype(np.float32)

                # CPU reference (Pre-LN: loss uses both y and residual s)
                with jt.flag_scope(use_cuda=0):
                    a_c = torch.tensor(a_np, dtype=torch.float32, requires_grad=True)
                    b_c = torch.tensor(b_np, dtype=torch.float32, requires_grad=True)
                    w_c = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
                    bi_c = torch.tensor(bi_np, dtype=torch.float32, requires_grad=True)
                    s_c = a_c + b_c
                    y_c = F.layer_norm(s_c, (hidden,), w_c, bi_c, 1e-5)
                    loss_pre_c = (y_c * torch.tensor(gy_np)).sum() + (s_c * torch.tensor(gs_np)).sum()
                    loss_pre_c.backward()
                    ref_pre = (
                        y_c.detach().numpy(), s_c.detach().numpy(),
                        a_c.grad.numpy(), b_c.grad.numpy(), w_c.grad.numpy(), bi_c.grad.numpy(),
                    )
                    # Post-LN reference (loss uses only y)
                    a_c2 = torch.tensor(a_np, dtype=torch.float32, requires_grad=True)
                    b_c2 = torch.tensor(b_np, dtype=torch.float32, requires_grad=True)
                    w_c2 = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
                    bi_c2 = torch.tensor(bi_np, dtype=torch.float32, requires_grad=True)
                    y_c2 = F.layer_norm(a_c2 + b_c2, (hidden,), w_c2, bi_c2, 1e-5)
                    (y_c2 * torch.tensor(gy_np)).sum().backward()
                    ref_post = (
                        y_c2.detach().numpy(),
                        a_c2.grad.numpy(), b_c2.grad.numpy(), w_c2.grad.numpy(), bi_c2.grad.numpy(),
                    )

                with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
                    # 1. Pre-LN fused add+LN on CUDA
                    a = torch.tensor(a_np, device="cuda", dtype=dt, requires_grad=True)
                    b = torch.tensor(b_np, device="cuda", dtype=dt, requires_grad=True)
                    w = torch.tensor(w_np, device="cuda", dtype=dt, requires_grad=True)
                    bi = torch.tensor(bi_np, device="cuda", dtype=dt, requires_grad=True)
                    s = a + b
                    y = F.layer_norm(s, (hidden,), w, bi, 1e-5)
                    self.assertEqual(y._producer_name(), "code")
                    self.assertEqual(s._producer_name(), "code")
                    loss = (y * torch.tensor(gy_np, device="cuda", dtype=dt)).sum() + (
                        s * torch.tensor(gs_np, device="cuda", dtype=dt)
                    ).sum()
                    loss.backward()
                    for got, exp in zip(
                        (y.float().detach().cpu().numpy(), s.float().detach().cpu().numpy(),
                         a.grad.float().cpu().numpy(), b.grad.float().cpu().numpy(),
                         w.grad.float().cpu().numpy(), bi.grad.float().cpu().numpy()),
                        ref_pre,
                    ):
                        self.assertTrue(
                            np.allclose(got, exp, atol=atol, rtol=rtol),
                            f"max_abs={float(np.abs(got - exp).max()):.6f} atol={atol} rtol={rtol}",
                        )

                    # 2. Post-LN fused add+LN on CUDA
                    a2 = torch.tensor(a_np, device="cuda", dtype=dt, requires_grad=True)
                    b2 = torch.tensor(b_np, device="cuda", dtype=dt, requires_grad=True)
                    w2 = torch.tensor(w_np, device="cuda", dtype=dt, requires_grad=True)
                    bi2 = torch.tensor(bi_np, device="cuda", dtype=dt, requires_grad=True)
                    y2 = F.layer_norm(a2 + b2, (hidden,), w2, bi2, 1e-5)
                    self.assertEqual(y2._producer_name(), "code")
                    (y2 * torch.tensor(gy_np, device="cuda", dtype=dt)).sum().backward()
                    for got, exp in zip(
                        (y2.float().detach().cpu().numpy(),
                         a2.grad.float().cpu().numpy(), b2.grad.float().cpu().numpy(),
                         w2.grad.float().cpu().numpy(), bi2.grad.float().cpu().numpy()),
                        ref_post,
                    ):
                        self.assertTrue(
                            np.allclose(got, exp, atol=atol, rtol=rtol),
                            f"max_abs={float(np.abs(got - exp).max()):.6f} atol={atol} rtol={rtol}",
                        )

        # 2b. AMP BF16 autocast Pre-LN fused add+LN (bf16 a+b -> bf16 s, fp32 y, fp32 weight/bias)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            hidden, rows = 256, 128
            a_np = (rng.randn(rows, hidden) * 0.4).astype(np.float32)
            b_np = (rng.randn(rows, hidden) * 0.4).astype(np.float32)
            w_np = (1.0 + rng.randn(hidden) * 0.1).astype(np.float32)
            bi_np = (rng.randn(hidden) * 0.1).astype(np.float32)
            gy_np = (rng.randn(rows, hidden) * 0.3).astype(np.float32)
            gs_np = (rng.randn(rows, hidden) * 0.3).astype(np.float32)
            a_amp = torch.tensor(a_np, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            b_amp = torch.tensor(b_np, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w_amp = torch.tensor(w_np, device="cuda", dtype=torch.float32, requires_grad=True)
            bi_amp = torch.tensor(bi_np, device="cuda", dtype=torch.float32, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_amp = a_amp + b_amp
                y_amp = F.layer_norm(s_amp, (hidden,), w_amp, bi_amp, 1e-5)
            self.assertEqual(y_amp.dtype, torch.float32)
            self.assertEqual(s_amp.dtype, torch.bfloat16)
            self.assertEqual(y_amp._producer_name(), "code")
            self.assertEqual(s_amp._producer_name(), "code")
            loss_amp = (y_amp * torch.tensor(gy_np, device="cuda")).sum() + (
                s_amp.float() * torch.tensor(gs_np, device="cuda")
            ).sum()
            loss_amp.backward()
            with jt.flag_scope(use_cuda=0):
                a_r = torch.tensor(a_np, dtype=torch.float32, requires_grad=True)
                b_r = torch.tensor(b_np, dtype=torch.float32, requires_grad=True)
                w_r = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
                bi_r = torch.tensor(bi_np, dtype=torch.float32, requires_grad=True)
                s_r = a_r + b_r
                y_r = F.layer_norm(s_r, (hidden,), w_r, bi_r, 1e-5)
                ((y_r * torch.tensor(gy_np)).sum() + (s_r * torch.tensor(gs_np)).sum()).backward()
                for got, exp in zip(
                    (y_amp.detach().cpu().numpy(), s_amp.float().detach().cpu().numpy(),
                     a_amp.grad.float().cpu().numpy(), b_amp.grad.float().cpu().numpy(),
                     w_amp.grad.cpu().numpy(), bi_amp.grad.cpu().numpy()),
                    (y_r.detach().numpy(), s_r.detach().numpy(),
                     a_r.grad.numpy(), b_r.grad.numpy(), w_r.grad.numpy(), bi_r.grad.numpy()),
                ):
                    self.assertTrue(
                        np.allclose(got, exp, atol=4e-2, rtol=2e-2),
                        f"max_abs={float(np.abs(got - exp).max()):.6f}",
                    )

            # 2c. Mixed fp32 + bf16 -> fp32 residual add + LN (AMP residual stream)
            a_mix = torch.tensor(a_np, device="cuda", dtype=torch.float32, requires_grad=True)
            b_mix = torch.tensor(b_np, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w_mix = torch.tensor(w_np, device="cuda", dtype=torch.float32, requires_grad=True)
            bi_mix = torch.tensor(bi_np, device="cuda", dtype=torch.float32, requires_grad=True)
            s_mix = a_mix + b_mix
            y_mix = F.layer_norm(s_mix, (hidden,), w_mix, bi_mix, 1e-5)
            self.assertEqual(y_mix.dtype, torch.float32)
            self.assertEqual(s_mix.dtype, torch.float32)
            self.assertEqual(y_mix._producer_name(), "code")
            self.assertEqual(s_mix._producer_name(), "code")
            ((y_mix * torch.tensor(gy_np, device="cuda")).sum()
             + (s_mix * torch.tensor(gs_np, device="cuda")).sum()).backward()
            self.assertEqual(a_mix.grad.dtype, torch.float32)
            self.assertEqual(b_mix.grad.dtype, torch.bfloat16)
            for got, exp in zip(
                (y_mix.detach().cpu().numpy(), s_mix.detach().cpu().numpy(),
                 a_mix.grad.cpu().numpy(), b_mix.grad.float().cpu().numpy(),
                 w_mix.grad.cpu().numpy(), bi_mix.grad.cpu().numpy()),
                (y_r.detach().numpy(), s_r.detach().numpy(),
                 a_r.grad.numpy(), b_r.grad.numpy(), w_r.grad.numpy(), bi_r.grad.numpy()),
            ):
                self.assertTrue(
                    np.allclose(got, exp, atol=4e-2, rtol=2e-2),
                    f"max_abs={float(np.abs(got - exp).max()):.6f}",
                )

        # 3. StepCapture / CUDA Graph replay on a 2-block Pre-LN residual MLP
        with jt.flag_scope(use_cuda=1):
            ln1 = torch.nn.LayerNorm(256).cuda()
            ln2 = torch.nn.LayerNorm(256).cuda()
            fc1 = torch.nn.Linear(256, 256).cuda()
            fc2 = torch.nn.Linear(256, 256).cuda()
            opt = torch.optim.AdamW(list(ln1.parameters()) + list(ln2.parameters()) + list(fc1.parameters()) + list(fc2.parameters()), lr=1e-3)

            def train_step(x):
                x = x + fc1(ln1(x))
                x = x + fc2(ln2(x))
                loss = (x * x).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                return loss.detach()

            inp = torch.randn(128, 256, device="cuda")
            train_step(inp).sync()
            runner = torch.compile(train_step, mode="reduce-overhead")
            for _ in range(5):
                runner(inp).sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

    @pytest.mark.cuda
    @_test_capability.accelerator_required("cuda", backend=jt)
    def test_wave28_fusable_gather_and_softmax_scale(self):
        rng = np.random.RandomState(20261130)
        # 1. Fused pending scalar multiply / divide in strided softmax (no_grad)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            x_np = rng.randn(4, 16, 16, 32).astype(np.float32)
            x = torch.tensor(x_np, device="cuda")
            scale = 1.0 / np.sqrt(32.0)
            with torch.no_grad():
                y_mul = torch.softmax(x * float(scale), dim=2)
                y_div = torch.softmax(x / float(1.0 / scale), dim=2)
            # Producer of y_mul should read x directly (unwrapping pending scalar multiply)
            self.assertEqual(y_mul._producer_name(), "code")
            self.assertNotEqual(y_mul._inputs()[0]._producer_op(), "binary.multiply")
            self.assertNotEqual(y_div._inputs()[0]._producer_op(), "binary.divide")
            scaled = x_np * float(scale)
            scaled -= scaled.max(axis=2, keepdims=True)
            exp_x = np.exp(scaled)
            ref = exp_x / exp_x.sum(axis=2, keepdims=True)
            self.assertLess(float(np.abs(y_mul.cpu().numpy() - ref).max()), 1e-5)
            self.assertLess(float(np.abs(y_div.cpu().numpy() - ref).max()), 1e-5)

        # 2. Fusable GetitemOp -> ReindexOp (PointTransformer + InstantNGP + neg index training)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            B, N, K, C = 2, 32, 8, 16
            feat_np = rng.randn(B * N, C).astype(np.float32)
            idx_np = rng.randint(0, B * N, size=(B * N * K,)).astype(np.int64)
            q_np = rng.randn(B, N, 1, C).astype(np.float32)
            d_np = rng.randn(B, N, K, C).astype(np.float32)
            w_np = rng.randn(B, N, K, C).astype(np.float32)
            feat = torch.tensor(feat_np, device="cuda")
            idx = torch.tensor(idx_np, device="cuda")
            q = torch.tensor(q_np, device="cuda")
            delta = torch.tensor(d_np, device="cuda")
            w = torch.tensor(w_np, device="cuda")
            with torch.no_grad():
                k = feat.index_select(0, idx).reshape(B, N, K, C)
                v = feat.index_select(0, idx).reshape(B, N, K, C)
                out1 = q - k + delta
                out2 = (w * (v + delta)).sum(dim=2)
                jt.sync([out1, out2])
            kv_ref = feat_np[idx_np].reshape(B, N, K, C)
            self.assertLess(float(np.abs(out1.cpu().numpy() - (q_np - kv_ref + d_np)).max()), 1e-5)
            self.assertLess(
                float(np.abs(out2.cpu().numpy() - (w_np * (kv_ref + d_np)).sum(axis=2)).max()), 1e-4
            )

            # Training with negative indices through index_select -> reshape -> elementwise
            tbl_np = rng.randn(16, 4).astype(np.float32)
            neg_np = np.array([0, -1, 3, -16, 7, -2], dtype=np.int64)
            tbl = torch.tensor(tbl_np, device="cuda", requires_grad=True)
            neg_idx = torch.tensor(neg_np, device="cuda")
            g = tbl.index_select(0, neg_idx).reshape(2, 3, 4)
            loss = (g * 2.5 + 1.0).sum()
            loss.backward()
            ref_loss = (tbl_np[neg_np].reshape(2, 3, 4) * 2.5 + 1.0).sum()
            ref_grad = np.zeros_like(tbl_np)
            for i in neg_np:
                ref_grad[i] += 2.5
            self.assertLess(abs(float(loss.cpu().numpy()) - float(ref_loss)), 1e-4)
            self.assertLess(float(np.abs(tbl.grad.cpu().numpy() - ref_grad).max()), 1e-5)

        # 3. CUDA Graph replay with fusable gather + scaled strided softmax
        with jt.flag_scope(use_cuda=1):
            B, N, K, C = 2, 32, 8, 16
            feat = torch.randn(B * N, C, device="cuda")
            idx = torch.randint(0, B * N, (B * N * K,), device="cuda")
            q = torch.randn(B, N, 1, C, device="cuda")
            delta = torch.randn(B, N, K, C, device="cuda")
            scale = float(1.0 / np.sqrt(C))

            def infer_step(f, ix, qv, dv):
                with torch.no_grad():
                    kv = f.index_select(0, ix).reshape(B, N, K, C)
                    w = torch.softmax((qv - kv + dv) * scale, dim=2)
                    return (w * (kv + dv)).sum(dim=2)

            with torch.no_grad():
                infer_step(feat, idx, q, delta).sync()
                runner = torch.compile(infer_step, mode="reduce-overhead")
                for _ in range(5):
                    runner(feat, idx, q, delta).sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave29_exclusive_cumprod_cat_and_vec4(self):
        rng = np.random.RandomState(29)

        def np_cumprod_bwd(x_np, g_np, axis, exclusive=False):
            x_m = np.moveaxis(x_np, axis, -1).astype(np.float64)
            g_m = np.moveaxis(g_np, axis, -1).astype(np.float64)
            D = x_m.shape[-1]
            if exclusive:
                y_m = np.ones_like(x_m)
                for k in range(1, D):
                    y_m[..., k] = y_m[..., k - 1] * x_m[..., k - 1]
                dx_m = np.zeros_like(x_m)
                suf = np.zeros(x_m.shape[:-1], dtype=np.float64)
                for k in range(D - 2, -1, -1):
                    suf = g_m[..., k + 1] if k == D - 2 else g_m[..., k + 1] + x_m[..., k + 1] * suf
                    dx_m[..., k] = y_m[..., k] * suf
            else:
                y_m = np.cumprod(x_m, axis=-1)
                dx_m = np.zeros_like(x_m)
                suf = np.zeros(x_m.shape[:-1], dtype=np.float64)
                for k in range(D - 1, -1, -1):
                    suf = g_m[..., k] if k == D - 1 else g_m[..., k] + x_m[..., k + 1] * suf
                    excl = np.ones(x_m.shape[:-1], dtype=np.float64) if k == 0 else y_m[..., k - 1]
                    dx_m[..., k] = excl * suf
            return (
                np.moveaxis(y_m, -1, axis).astype(np.float32),
                np.moveaxis(dx_m, -1, axis).astype(np.float32),
            )

        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Strided float4 vec4 exclusive cumprod (2DGS/3DGS shape: inner=256)
            x_np = rng.uniform(0.7, 1.0, size=(6, 24, 256)).astype(np.float32)
            x_np[1, 10, 7] = 0.0
            x_np[3, 0, 128] = 0.0
            g_np = rng.randn(6, 24, 256).astype(np.float32)
            x = torch.tensor(x_np, device="cuda", requires_grad=True)
            cp = torch.cumprod(x, dim=1)
            ones = torch.ones((6, 1, 256), device="cuda", dtype=x.dtype)
            trans = torch.cat((ones, cp[:, :-1, :]), dim=1)
            self.assertNotEqual(trans._producer_op(), "concat")
            loss = (trans * torch.tensor(g_np, device="cuda")).sum()
            loss.backward()
            y_ref, dx_ref = np_cumprod_bwd(x_np, g_np, axis=1, exclusive=True)
            self.assertLess(float(np.abs(trans.detach().cpu().numpy() - y_ref).max()), 1e-5)
            self.assertLess(float(np.abs(x.grad.cpu().numpy() - dx_ref).max()), 2e-4)

            # 2. Warp-shuffle exclusive & inclusive cumprod (InstantNGP inner=1, multi-tile + non-32)
            for width in (1, 17, 32, 45, 64):
                x2_np = rng.uniform(0.85, 1.0, size=(32, width)).astype(np.float32)
                if width > 5:
                    x2_np[3, 4] = 0.0
                    x2_np[7, width - 1] = 0.0
                g2_np = rng.randn(32, width).astype(np.float32)
                # Inclusive
                x_inc = torch.tensor(x2_np, device="cuda", requires_grad=True)
                y_inc = torch.cumprod(x_inc, dim=1)
                (y_inc * torch.tensor(g2_np, device="cuda")).sum().backward()
                yi_ref, dxi_ref = np_cumprod_bwd(x2_np, g2_np, axis=1, exclusive=False)
                self.assertLess(float(np.abs(y_inc.detach().cpu().numpy() - yi_ref).max()), 1e-5)
                self.assertLess(float(np.abs(x_inc.grad.cpu().numpy() - dxi_ref).max()), 2e-4)
                # Exclusive via cat (when width >= 2)
                if width >= 2:
                    x_exc = torch.tensor(x2_np, device="cuda", requires_grad=True)
                    cp2 = torch.cumprod(x_exc, dim=1)
                    ones2 = torch.ones((32, 1), device="cuda", dtype=x_exc.dtype)
                    y_exc = torch.cat((ones2, cp2[:, :-1]), dim=1)
                    self.assertNotEqual(y_exc._producer_op(), "concat")
                    (y_exc * torch.tensor(g2_np, device="cuda")).sum().backward()
                    ye_ref, dxe_ref = np_cumprod_bwd(x2_np, g2_np, axis=1, exclusive=True)
                    self.assertLess(float(np.abs(y_exc.detach().cpu().numpy() - ye_ref).max()), 1e-5)
                    self.assertLess(float(np.abs(x_exc.grad.cpu().numpy() - dxe_ref).max()), 2e-4)

            # 3. Non-fusion safety guards (suffix slice, non-ones prefix, requires_grad prefix, dim=0 rev)
            xs_np = rng.uniform(0.7, 1.0, size=(6, 5, 8)).astype(np.float32)
            xs = torch.tensor(xs_np, device="cuda")
            cp_s = torch.cumprod(xs, dim=1)
            cp_s_np = np.cumprod(xs_np, axis=1)
            ones_s = torch.ones((6, 1, 8), device="cuda")
            zeros_s = torch.zeros((6, 1, 8), device="cuda")
            def _cat_root_op(v):
                cur = v
                while cur._producer_op() == "clone" and len(cur._inputs()) == 1:
                    cur = cur._inputs()[0]
                return cur._producer_op()

            suf_out = torch.cat((ones_s, cp_s[:, 1:, :]), dim=1)
            self.assertIn(_cat_root_op(suf_out), ("concat", "code", "fast_cat2"))
            self.assertLess(
                float(np.abs(suf_out.cpu().numpy() - np.concatenate([np.ones((6, 1, 8)), cp_s_np[:, 1:, :]], axis=1)).max()),
                1e-5,
            )
            zero_out = torch.cat((zeros_s, cp_s[:, :-1, :]), dim=1)
            self.assertIn(_cat_root_op(zero_out), ("concat", "code", "fast_cat2"))
            self.assertLess(
                float(np.abs(zero_out.cpu().numpy() - np.concatenate([np.zeros((6, 1, 8)), cp_s_np[:, :-1, :]], axis=1)).max()),
                1e-5,
            )
            ones_req = torch.ones((6, 1, 8), device="cuda", requires_grad=True)
            req_out = torch.cat((ones_req, cp_s[:, :-1, :]), dim=1)
            req_out.sum().backward()
            self.assertLess(float(np.abs(ones_req.grad.cpu().numpy() - 1.0).max()), 1e-5)

            # Use a lazy (non-finished) input so torch.cumprod runs through the
            # graph-captured _cumprod_cuda_fast path rather than cuda_eager_scan.
            cp_d0 = torch.cumprod(xs + 0.0, dim=0)
            cp_d0_np = np.cumprod(xs_np, axis=0)
            ones_d0 = torch.ones((1, 5, 8), device="cuda")
            d0_pre = torch.cat((ones_d0, cp_d0[:-1, :, :]), dim=0)
            self.assertNotIn(_cat_root_op(d0_pre), ("concat", "fast_cat2"))
            self.assertLess(
                float(np.abs(d0_pre.cpu().numpy() - np.concatenate([np.ones((1, 5, 8)), cp_d0_np[:-1, :, :]], axis=0)).max()),
                1e-5,
            )
            d0_rev = torch.cat((ones_d0, cp_d0[-2::-1, :, :]), dim=0)
            self.assertIn(_cat_root_op(d0_rev), ("concat", "code", "fast_cat2"))
            self.assertLess(
                float(np.abs(d0_rev.cpu().numpy() - np.concatenate([np.ones((1, 5, 8)), cp_d0_np[-2::-1, :, :]], axis=0)).max()),
                1e-5,
            )

        # 4. CUDA Graph replay (inference + training step capture) with exclusive cumprod fusion
        with jt.flag_scope(use_cuda=1):
            alpha = torch.rand((8, 32, 256), device="cuda") * 0.2

            def render_step(a):
                one_minus = (1.0 - a).clamp(min=1e-4)
                tf = torch.cumprod(one_minus, dim=1)
                ones_g = torch.ones((8, 1, 256), device=a.device, dtype=a.dtype)
                tr = torch.cat((ones_g, tf[:, :-1, :]), dim=1)
                return (tr * a).sum(dim=1)

            with torch.no_grad():
                render_step(alpha).sync()
                runner = torch.compile(render_step, mode="reduce-overhead")
                for _ in range(5):
                    out = runner(alpha)
                    out.sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

            # Training step capture must NOT refuse due to host read in _is_const_ones_var
            param = torch.nn.Parameter(torch.rand((8, 32, 256), device="cuda") * 0.2)
            opt = torch.optim.Adam([param], lr=1e-3)

            def train_step():
                opt.zero_grad()
                a = param.clamp(0.0, 0.99)
                one_minus = (1.0 - a).clamp(min=1e-4)
                tf = torch.cumprod(one_minus, dim=1)
                ones_g = torch.ones((8, 1, 256), device=a.device, dtype=a.dtype)
                tr = torch.cat((ones_g, tf[:, :-1, :]), dim=1)
                loss = (tr * a).sum()
                loss.backward()
                opt.step()
                return loss

            train_runner = torch.compile(train_step, mode="reduce-overhead")
            for _ in range(6):
                train_runner()
            self.assertGreater(
                train_runner.stats["graph"], 0, train_runner.refused or train_runner.graph_refused
            )

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave29b_packed_kv_sdpa_and_tiled_grid_sample(self):
        rng = np.random.RandomState(292)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Cross-attention packed KV cuDNN SDPA (zero contiguous copies for k, v)
            B, Sq, Skv, H, Dh = 2, 128, 64, 8, 64
            for dt, tol in ((torch.bfloat16, 3e-2), (torch.float16, 1e-2)):
                q_raw = torch.tensor(rng.randn(B, Sq, H, Dh).astype(np.float32), device="cuda").to(dt)
                kv_raw = torch.tensor(rng.randn(B, Skv, 2, H, Dh).astype(np.float32), device="cuda").to(dt)
                with torch.no_grad():
                    q = q_raw.transpose(1, 2)
                    k = kv_raw[:, :, 0].transpose(1, 2)
                    v = kv_raw[:, :, 1].transpose(1, 2)
                    out = F.scaled_dot_product_attention(q, k, v)
                    # Packed KV cuDNN SDPA takes 2 inputs (q_seq, packed_kv) without copying k/v
                    core = out
                    while core._producer_op() in ("clone", "transpose") and len(core._inputs()) == 1:
                        core = core._inputs()[0]
                    self.assertEqual(core._producer_op(), "code")
                    self.assertEqual(len(core._inputs()), 2)
                    # Reference in float32
                    qf = q.contiguous().float()
                    kf = k.contiguous().float()
                    vf = v.contiguous().float()
                    ref = torch.matmul(
                        torch.softmax(torch.matmul(qf, kf.transpose(-2, -1)) / np.sqrt(Dh), dim=-1),
                        vf,
                    )
                    self.assertLess(float((out.float() - ref).abs().max().item()), tol)

            # 2. Tiled shared-memory grid_sample 2D bilinear forward (TriplaneLRM + non-aligned shapes)
            for shape_x, shape_g, dt, tol in (
                ((6, 64, 32, 32), (6, 4096, 1, 2), torch.bfloat16, 2e-2),
                ((3, 13, 15, 17), (3, 37, 5, 2), torch.float32, 1e-5),
            ):
                x_np = rng.randn(*shape_x).astype(np.float32)
                g_np = rng.uniform(-1.2, 1.2, size=shape_g).astype(np.float32)
                for pad in ("zeros", "border", "reflection"):
                    for align in (True, False):
                        with torch.no_grad():
                            x_cu = torch.tensor(x_np, device="cuda").to(dt)
                            g_cu = torch.tensor(g_np, device="cuda").to(dt)
                            y_cu = F.grid_sample(
                                x_cu, g_cu, mode="bilinear", padding_mode=pad, align_corners=align
                            ).float().cpu().numpy()
                            x_q = x_cu.float().cpu().numpy()
                            g_q = g_cu.float().cpu().numpy()
                        with jt.flag_scope(use_cuda=0):
                            with torch.no_grad():
                                y_cpu = F.grid_sample(
                                    torch.tensor(x_q),
                                    torch.tensor(g_q),
                                    mode="bilinear",
                                    padding_mode=pad,
                                    align_corners=align,
                                ).numpy()
                        self.assertLess(
                            float(np.abs(y_cu - y_cpu).max()),
                            tol,
                            f"mismatch for shape={shape_x} dt={dt} pad={pad} align={align}",
                        )

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave30_small_axis_reduce_zero_atomic(self):
        rng = np.random.RandomState(30)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Dual-output 3D dot-product reduction (2DGS shape: (64, 48, 3) -> (64, 48, 1))
            a_np = rng.randn(64, 48, 3).astype(np.float32)
            b_np = rng.randn(64, 48, 3).astype(np.float32)
            c_np = rng.randn(64, 48, 3).astype(np.float32)
            a = torch.tensor(a_np, device="cuda")
            b = torch.tensor(b_np, device="cuda")
            c = torch.tensor(c_np, device="cuda")
            d1 = (a * b).sum(dim=-1, keepdim=True)
            d2 = (a * c).sum(dim=-1, keepdim=True)
            jt.sync([d1, d2])
            self.assertLess(float(np.abs(d1.cpu().numpy() - (a_np * b_np).sum(axis=-1, keepdims=True)).max()), 1e-5)
            self.assertLess(float(np.abs(d2.cpu().numpy() - (a_np * c_np).sum(axis=-1, keepdims=True)).max()), 1e-5)

            # 2. Sum, max, min, prod on small inner axis (size 3, 4, 15) + bfloat16 + small outer (4, 3)
            for shape in ((1024, 3), (512, 4), (300, 15), (4, 3)):
                x_np = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
                x = torch.tensor(x_np, device="cuda")
                self.assertLess(float(np.abs(x.sum(dim=-1).cpu().numpy() - x_np.sum(axis=-1)).max()), 1e-4)
                self.assertLess(float(np.abs(x.max(dim=-1).values.cpu().numpy() - x_np.max(axis=-1)).max()), 1e-5)
                self.assertLess(float(np.abs(x.min(dim=-1).values.cpu().numpy() - x_np.min(axis=-1)).max()), 1e-5)
                self.assertLess(float(np.abs(x.prod(dim=-1).cpu().numpy() - x_np.prod(axis=-1)).max()), 1e-3)

            xb_np = rng.randn(1024, 3).astype(np.float32)
            xb = torch.tensor(xb_np, device="cuda").to(torch.bfloat16)
            self.assertLess(float(np.abs(xb.sum(dim=-1).float().cpu().numpy() - xb_np.sum(axis=-1)).max()), 5e-2)

            # 3. Empty small-axis reduction (512, 0) -> zeros
            xe = torch.empty((512, 0), device="cuda", dtype=torch.float32)
            self.assertEqual(float(np.abs(xe.sum(dim=-1).cpu().numpy()).max()), 0.0)

        # 4. CUDA Graph replay with small-axis fused reductions
        with jt.flag_scope(use_cuda=1):
            p = torch.randn(64, 48, 3, device="cuda")
            u = torch.randn(64, 48, 3, device="cuda")
            v = torch.randn(64, 48, 3, device="cuda")

            def dot_step(x, y, z):
                return (x * y).sum(dim=-1) + (x * z).sum(dim=-1)

            with torch.no_grad():
                dot_step(p, u, v).sync()
                runner = torch.compile(dot_step, mode="reduce-overhead")
                for _ in range(5):
                    runner(p, u, v).sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave32_fast_grid_sample_and_thin_cout_linear(self):
        rng = np.random.RandomState(32)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Fast branchless 4x-unrolled grid_sample forward & backward (border + zeros + reflection)
            for (N, C, H, W, oH, oW), pad_mode, align in [
                ((6, 16, 32, 32, 1024, 1), "border", True),
                ((3, 13, 16, 16, 512, 1), "zeros", False),
                ((1, 64, 16, 16, 128, 1), "border", True),   # triggers c_tiles > 1
                ((2, 24, 12, 12, 64, 2), "reflection", True),
            ]:
                x_np = rng.randn(N, C, H, W).astype(np.float32)
                g_np = rng.uniform(-1.15, 1.15, size=(N, oH, oW, 2)).astype(np.float32)
                go_np = rng.randn(N, C, oH, oW).astype(np.float32)
                # CPU reference
                with jt.flag_scope(use_cuda=0):
                    xc = torch.tensor(x_np, requires_grad=True)
                    gc = torch.tensor(g_np, requires_grad=True)
                    yc = torch.nn.functional.grid_sample(
                        xc, gc, mode="bilinear", padding_mode=pad_mode, align_corners=align
                    )
                    (yc * torch.tensor(go_np)).sum().backward()
                    y_ref = yc.detach().numpy()
                    dx_ref = xc.grad.numpy()
                    dg_ref = gc.grad.numpy()
                # CUDA no_grad forward
                with torch.no_grad():
                    xg = torch.tensor(x_np, device="cuda")
                    gg = torch.tensor(g_np, device="cuda")
                    yg = torch.nn.functional.grid_sample(
                        xg, gg, mode="bilinear", padding_mode=pad_mode, align_corners=align
                    )
                    self.assertLess(float(np.abs(yg.cpu().numpy() - y_ref).max()), 1e-4)
                # CUDA train forward + backward
                xt = torch.tensor(x_np, device="cuda", requires_grad=True)
                gt = torch.tensor(g_np, device="cuda", requires_grad=True)
                yt = torch.nn.functional.grid_sample(
                    xt, gt, mode="bilinear", padding_mode=pad_mode, align_corners=align
                )
                (yt * torch.tensor(go_np, device="cuda")).sum().backward()
                self.assertLess(float(np.abs(yt.detach().cpu().numpy() - y_ref).max()), 1e-4)
                self.assertLess(float(np.abs(xt.grad.cpu().numpy() - dx_ref).max()), 2e-3)
                self.assertLess(float(np.abs(gt.grad.cpu().numpy() - dg_ref).max()), 2e-3)

            # 2. Thin-output FP32 Linear (with & without fused ReLU) across shapes
            with torch.no_grad():
                for rows, cin, cout, do_relu in [
                    (2048, 64, 10, False),
                    (2048, 64, 10, True),
                    (1537, 96, 16, True),   # non-multiple-of-16 rows
                    (1024, 16, 1, False),
                    (1024, 256, 3, True),
                ]:
                    x_np = rng.randn(rows, cin).astype(np.float32)
                    w_np = rng.randn(cout, cin).astype(np.float32)
                    b_np = rng.randn(cout).astype(np.float32)
                    ref = x_np @ w_np.T + b_np
                    if do_relu:
                        ref = np.maximum(ref, 0.0)
                    xt = torch.tensor(x_np, device="cuda")
                    wt = torch.tensor(w_np, device="cuda")
                    bt = torch.tensor(b_np, device="cuda")
                    out = torch.nn.functional.linear(xt, wt, bt)
                    if do_relu:
                        out = torch.nn.functional.relu(out)
                    self.assertLess(float(np.abs(out.cpu().numpy() - ref).max()), 1e-4)

        # 3. CUDA Graph replay on thin-output FP32 Linear + grid_sample
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            planes = torch.randn((6, 16, 32, 32), device="cuda")
            grids = torch.rand((6, 2048, 1, 2), device="cuda") * 2.0 - 1.0
            w1 = torch.randn((10, 96), device="cuda")
            b1 = torch.randn((10,), device="cuda")

            def fn(p, g):
                s = torch.nn.functional.grid_sample(p, g, mode="bilinear", padding_mode="border", align_corners=True)
                f = s.squeeze(-1).permute(2, 0, 1).reshape(2048, 96)
                return torch.nn.functional.relu(torch.nn.functional.linear(f, w1, b1))

            fn(planes, grids).sync()
            runner = torch.compile(fn, mode="reduce-overhead")
            for _ in range(5):
                o = runner(planes, grids)
                o.sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave33_cudnn_conv_epilogue(self):
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            for dtype in (torch.float16, torch.bfloat16):
                tol = 3e-2 if dtype == torch.bfloat16 else 1.5e-2
                # 1. NCHW first conv -> BN -> ReLU (ResNet stem)
                c1 = torch.nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False).to("cuda", dtype).eval()
                bn1 = torch.nn.BatchNorm2d(64).to("cuda", dtype).eval()
                bn1.running_mean.uniform_(-0.2, 0.2)
                bn1.running_var.uniform_(0.5, 1.5)
                bn1.weight.uniform_(0.5, 1.5)
                bn1.bias.uniform_(-0.2, 0.2)
                x0 = torch.randn((4, 3, 32, 32), device="cuda", dtype=dtype)
                # Reference with FP32 CPU
                with jt.flag_scope(use_cuda=0):
                    y1_ref = torch.nn.functional.relu(
                        torch.nn.functional.batch_norm(
                            torch.nn.functional.conv2d(x0.float().cpu(), c1.weight.float().cpu(), None, 2, 3),
                            bn1.running_mean.float().cpu(), bn1.running_var.float().cpu(),
                            bn1.weight.float().cpu(), bn1.bias.float().cpu(), training=False, eps=bn1.eps,
                        )
                    ).numpy()
                y1 = torch.nn.functional.relu(bn1(c1(x0)))
                self.assertEqual(y1._inputs()[0]._producer_op(), "code")
                self.assertLess(float(np.abs(y1.float().cpu().numpy() - y1_ref).max()), tol)

                # 2. ResNet bottleneck: Conv -> BN + Residual -> ReLU & Conv -> BN -> SiLU
                c2 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False).to("cuda", dtype).eval()
                bn2 = torch.nn.BatchNorm2d(64).to("cuda", dtype).eval()
                bn2.running_mean.uniform_(-0.2, 0.2)
                bn2.running_var.uniform_(0.5, 1.5)
                bn2.weight.uniform_(0.5, 1.5)
                bn2.bias.uniform_(-0.2, 0.2)
                c3 = torch.nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=True).to("cuda", dtype).eval()

                with jt.flag_scope(use_cuda=0):
                    y1_cpu = torch.tensor(y1.float().cpu().numpy())
                    b2_cpu = torch.nn.functional.batch_norm(
                        torch.nn.functional.conv2d(y1_cpu, c2.weight.float().cpu(), None, 1, 1),
                        bn2.running_mean.float().cpu(), bn2.running_var.float().cpu(),
                        bn2.weight.float().cpu(), bn2.bias.float().cpu(), training=False, eps=bn2.eps,
                    )
                    y2_ref = torch.nn.functional.relu(b2_cpu + y1_cpu).numpy()
                    y3_ref = torch.nn.functional.silu(
                        torch.nn.functional.conv2d(torch.tensor(y2_ref), c3.weight.float().cpu(), c3.bias.float().cpu())
                    ).numpy()

                h = bn2(c2(y1))
                h_sum = h + y1
                y2 = torch.nn.functional.relu(h_sum)
                self.assertEqual(y2._inputs()[0]._producer_op(), "code")
                y3 = torch.nn.functional.silu(c3(y2))
                self.assertEqual(y3._inputs()[0]._producer_op(), "code")
                self.assertLess(float(np.abs(y2.float().cpu().numpy() - y2_ref).max()), tol)
                self.assertLess(float(np.abs(y3.float().cpu().numpy() - y3_ref).max()), tol)

        # 3. CUDA Graph replay on ResNet block with fused Conv+BN+Residual+ReLU
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            conv = torch.nn.Conv2d(64, 64, 3, padding=1, bias=False).to("cuda", torch.float16).eval()
            bn = torch.nn.BatchNorm2d(64).to("cuda", torch.float16).eval()
            bn.running_mean.uniform_(-0.2, 0.2)
            bn.running_var.uniform_(0.5, 1.5)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.2, 0.2)
            inp = torch.randn((4, 64, 16, 16), device="cuda", dtype=torch.float16)

            def block(x):
                out = bn(conv(x))
                out += x
                return torch.nn.functional.relu(out)

            ref = block(inp).float().cpu().numpy()
            runner = torch.compile(block, mode="reduce-overhead")
            for _ in range(5):
                o = runner(inp)
                o.sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)
            self.assertLess(float(np.abs(o.float().cpu().numpy() - ref).max()), 1.5e-2)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave34_lt_linear_bf16_fp16_tuning(self):
        # 1. Bias-free BF16/FP16 captured inference + fused gelu_tanh / relu
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for dtype in (torch.bfloat16, torch.float16):
                tol = 3e-2 if dtype == torch.bfloat16 else 1.5e-2
                x = torch.randn((256, 768), device="cuda", dtype=dtype)
                w = torch.randn((768, 768), device="cuda", dtype=dtype) * 0.02

                def proj_gelu(inp):
                    return torch.nn.functional.gelu(
                        torch.nn.functional.linear(inp, w, None), approximate="tanh"
                    )

                ref = proj_gelu(x).float().cpu().numpy()
                runner = torch.compile(proj_gelu, mode="reduce-overhead")
                for _ in range(5):
                    out = runner(x)
                    out.sync()
                self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)
                self.assertLess(float(np.abs(out.float().cpu().numpy() - ref).max()), tol)

        # 2. BF16/FP16 captured training with fused forward bias + folded dW/db
        with jt.flag_scope(use_cuda=1):
            for dtype in (torch.bfloat16, torch.float16):
                tol = 4e-2 if dtype == torch.bfloat16 else 2e-2
                x_np = np.random.RandomState(34).randn(128, 512).astype(np.float32) * 0.1
                w_np = np.random.RandomState(35).randn(1024, 512).astype(np.float32) * 0.05
                b_np = np.random.RandomState(36).randn(1024).astype(np.float32) * 0.05
                g_np = np.random.RandomState(37).randn(128, 1024).astype(np.float32) * 0.1
                y_ref = x_np @ w_np.T + b_np
                dx_ref = g_np @ w_np
                dw_ref = g_np.T @ x_np
                db_ref = g_np.sum(axis=0)

                x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
                w = torch.nn.Parameter(torch.tensor(w_np, device="cuda", dtype=dtype))
                b = torch.nn.Parameter(torch.tensor(b_np, device="cuda", dtype=dtype))
                g = torch.tensor(g_np, device="cuda", dtype=dtype)

                def step():
                    if x.grad is not None:
                        x.grad = None
                    if w.grad is not None:
                        w.grad = None
                    if b.grad is not None:
                        b.grad = None
                    y = torch.nn.functional.linear(x, w, b)
                    (y * g).sum().backward()
                    return y

                runner = torch.compile(step, mode="reduce-overhead")
                for _ in range(5):
                    y = runner()
                    y.sync()
                self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)
                self.assertLess(float(np.abs(y.detach().float().cpu().numpy() - y_ref).max()), tol)
                self.assertLess(float(np.abs(x.grad.float().cpu().numpy() - dx_ref).max()), tol)
                self.assertLess(float(np.abs(w.grad.float().cpu().numpy() - dw_ref).max()), tol)
                self.assertLess(float(np.abs(b.grad.float().cpu().numpy() - db_ref).max()), tol)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave35_tiny_cin_vec4_and_small_mlp_f32(self):
        rng = np.random.RandomState(35)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            for (rows, cin, cout), use_relu in [
                ((4099, 3, 128), True),
                ((2048, 6, 64), False),
                ((4096, 96, 64), True),
                ((2051, 64, 64), False),
                ((1025, 20, 32), True),
            ]:
                x_np = rng.randn(rows, cin).astype(np.float32)
                w_np = rng.randn(cout, cin).astype(np.float32) * 0.1
                b_np = rng.randn(cout).astype(np.float32) * 0.1
                ref = x_np @ w_np.T + b_np
                if use_relu:
                    ref = np.maximum(ref, 0.0)
                x = torch.tensor(x_np, device="cuda")
                w = torch.tensor(w_np, device="cuda")
                b = torch.tensor(b_np, device="cuda")
                y = torch.nn.functional.linear(x, w, b)
                if use_relu:
                    y = torch.nn.functional.relu(y)
                self.assertLess(
                    float(np.abs(y.cpu().numpy() - ref).max()), 1e-4,
                    f"mismatch for ({rows}, {cin}, {cout}) relu={use_relu}",
                )

            # FP16 bias-free capture linear keeps tight FP32-accum split-K parity
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            x_np = rng.randn(128, 1280).astype(np.float16)
            w_np = (rng.randn(2048, 1280) * 0.02).astype(np.float16)
            ref = x_np.astype(np.float32) @ w_np.astype(np.float32).T
            xh = torch.tensor(x_np, device="cuda", dtype=torch.float16)
            wh = torch.tensor(w_np, device="cuda", dtype=torch.float16)

            def lm_head(inp):
                return torch.nn.functional.linear(inp, wh, None)

            lm_head(xh).sync()
            runner = torch.compile(lm_head, mode="reduce-overhead")
            for _ in range(5):
                o = runner(xh)
                o.sync()
            self.assertGreater(runner.stats["graph"], 0, runner.refused or runner.graph_refused)
            self.assertLess(float(np.abs(o.float().cpu().numpy() - ref).max()), 2e-2)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave36_half_adamw_vec2_and_small_mlp_16k(self):
        rng = np.random.RandomState(36)
        # 1. Small-MLP SMEM FP32 kernel on 16384x96->64 (4DGS deformation MLP scale)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            x_np = rng.randn(16384, 96).astype(np.float32)
            w_np = (rng.randn(64, 96) * 0.1).astype(np.float32)
            b_np = (rng.randn(64) * 0.1).astype(np.float32)
            ref = np.maximum(x_np @ w_np.T + b_np, 0.0)
            y = torch.nn.functional.relu(
                torch.nn.functional.linear(
                    torch.tensor(x_np, device="cuda"),
                    torch.tensor(w_np, device="cuda"),
                    torch.tensor(b_np, device="cuda"),
                )
            )
            self.assertLess(float(np.abs(y.cpu().numpy() - ref).max()), 1e-4)

        # 2. Vectorized uint2 FP16/BF16 fused_adamw matches exact scalar update (bit-exact on aligned vs tail)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            for dtype, tol in ((torch.bfloat16, 2e-2), (torch.float16, 5e-3)):
                p_vec_np = rng.randn(1027).astype(np.float32)
                g_vec_np = (rng.choice([-1.0, 1.0], size=1027) * rng.uniform(0.1, 1.0, size=1027)).astype(np.float32)
                p_al = torch.nn.Parameter(torch.tensor(p_vec_np[:1024], device="cuda").to(dtype))
                p_un = torch.nn.Parameter(torch.tensor(p_vec_np, device="cuda").to(dtype))
                opt_al = torch.optim.AdamW([p_al], lr=1e-2, betas=(0.9, 0.99), eps=1e-3, weight_decay=0.05)
                opt_un = torch.optim.AdamW([p_un], lr=1e-2, betas=(0.9, 0.99), eps=1e-3, weight_decay=0.05)
                p_al.grad = torch.tensor(g_vec_np[:1024], device="cuda").to(dtype)
                p_un.grad = torch.tensor(g_vec_np, device="cuda").to(dtype)
                opt_al.step()
                opt_un.step()
                # Vectorized uint2 (1024) must match scalar (1027[:1024]) bit-for-bit
                self.assertEqual(
                    float(np.abs(p_al.detach().float().cpu().numpy() - p_un.detach().float().cpu().numpy()[:1024]).max()),
                    0.0,
                )
                # Reference 1-step AdamW in FP32
                pf = p_vec_np[:1024] * (1.0 - 1e-2 * 0.05)
                gf = g_vec_np[:1024]
                m = 0.1 * gf
                v = 0.01 * gf * gf
                pf = pf - m * (1e-2 / 0.1) / (np.sqrt(v) / np.sqrt(0.01) + 1e-3)
                self.assertLess(float(np.abs(p_al.detach().float().cpu().numpy() - pf).max()), tol)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave37_strided_warp_reduce_reshape_grad_and_tiled_depthwise(self):
        rng = np.random.RandomState(37)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Fused strided-lane warp reduction on small-inner-dim axis-0 sums (range1 = 2, 3, 5, 10, 16)
            for c in (2, 3, 5, 10, 16):
                a_np = rng.randn(8192, c).astype(np.float32)
                b_np = rng.randn(8192, c).astype(np.float32)
                a = torch.tensor(a_np, device="cuda")
                b = torch.tensor(b_np, device="cuda")
                y = ((1.0 - a) * b * a).sum(dim=0)
                ref = ((1.0 - a_np) * b_np * a_np).sum(axis=0)
                self.assertLess(float(np.abs(y.cpu().numpy() - ref).max()), 1e-2)

            # 2. Zero-copy stride-compatible ReshapeOp::grad through torch.stack backward
            xs_np = [rng.randn(2048).astype(np.float32) for _ in range(16)]
            xs = [torch.nn.Parameter(torch.tensor(v, device="cuda")) for v in xs_np]
            w_np = rng.randn(2048, 16).astype(np.float32)
            loss = (torch.stack(xs, dim=-1) * torch.tensor(w_np, device="cuda")).sum()
            loss.backward()
            for i, p in enumerate(xs):
                self.assertLess(float(np.abs(p.grad.cpu().numpy() - w_np[:, i]).max()), 1e-5)

            # 3. Spatially-tiled 5x5 depthwise conv fwd + bwd with frozen filter (need_dw=False) and trainable filter
            x_np = rng.randn(1, 3, 64, 64).astype(np.float32)
            k_np = (rng.randn(3, 1, 5, 5) * 0.1).astype(np.float32)
            # Frozen filter (SSIM pattern)
            x_f = torch.nn.Parameter(torch.tensor(x_np, device="cuda"))
            k_f = torch.tensor(k_np, device="cuda")
            y_f = torch.nn.functional.conv2d(x_f, k_f, padding=2, groups=3)
            g_np = rng.randn(*y_f.shape).astype(np.float32)
            (y_f * torch.tensor(g_np, device="cuda")).sum().backward()
            # Trainable filter with stride=2 (exercises tiled KernelDepthwiseConv + InputGrad + FilterGrad)
            x_t = torch.nn.Parameter(torch.tensor(x_np, device="cuda"))
            k_t = torch.nn.Parameter(torch.tensor(k_np, device="cuda"))
            y_t = torch.nn.functional.conv2d(x_t, k_t, stride=2, padding=2, groups=3)
            g_t = rng.randn(*y_t.shape).astype(np.float32)
            (y_t * torch.tensor(g_t, device="cuda")).sum().backward()
            # Verify against explicit numpy convolution
            ref_y = np.zeros_like(x_np)
            pad_x = np.pad(x_np, ((0, 0), (0, 0), (2, 2), (2, 2)))
            for kh in range(5):
                for kw in range(5):
                    ref_y += k_np[:, 0, kh, kw][None, :, None, None] * pad_x[:, :, kh:kh+64, kw:kw+64]
            self.assertLess(float(np.abs(y_f.detach().cpu().numpy() - ref_y).max()), 1e-4)
            ref_dx = np.zeros_like(x_np)
            pad_g = np.pad(g_np, ((0, 0), (0, 0), (2, 2), (2, 2)))
            for kh in range(5):
                for kw in range(5):
                    ref_dx += k_np[:, 0, 4 - kh, 4 - kw][None, :, None, None] * pad_g[:, :, kh:kh+64, kw:kw+64]
            self.assertLess(float(np.abs(x_f.grad.cpu().numpy() - ref_dx).max()), 1e-4)
            self.assertIsNotNone(x_t.grad)
            self.assertIsNotNone(k_t.grad)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave38_half_depthwise_rows_and_block_filter_grad(self):
        rng = np.random.RandomState(38)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # BF16/FP16 7x7 depthwise conv fwd + dx (4x2 row reuse) + dw (1D block reduction, no atomicAdd)
            for dtype, tol in ((torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
                x_np = (rng.randn(4, 16, 28, 28) * 0.25).astype(np.float32)
                k_np = (rng.randn(16, 1, 7, 7) * 0.1).astype(np.float32)
                b_np = (rng.randn(16) * 0.1).astype(np.float32)
                g_np = (rng.randn(4, 16, 28, 28) * 0.25).astype(np.float32)
                x = torch.nn.Parameter(torch.tensor(x_np, device="cuda").to(dtype))
                k = torch.nn.Parameter(torch.tensor(k_np, device="cuda").to(dtype))
                b = torch.nn.Parameter(torch.tensor(b_np, device="cuda").to(dtype))
                y = torch.nn.functional.conv2d(x, k, b, padding=3, groups=16)
                (y * torch.tensor(g_np, device="cuda").to(dtype)).sum().backward()
                # Compare against FP32 reference
                xf = torch.nn.Parameter(torch.tensor(x_np, device="cuda"))
                kf = torch.nn.Parameter(torch.tensor(k_np, device="cuda"))
                bf = torch.nn.Parameter(torch.tensor(b_np, device="cuda"))
                yf = torch.nn.functional.conv2d(xf, kf, bf, padding=3, groups=16)
                (yf * torch.tensor(g_np, device="cuda")).sum().backward()
                self.assertLess(float(np.abs(y.detach().float().cpu().numpy() - yf.detach().cpu().numpy()).max()), tol)
                self.assertLess(float(np.abs(x.grad.float().cpu().numpy() - xf.grad.cpu().numpy()).max()), tol)
                self.assertLess(float(np.abs(k.grad.float().cpu().numpy() - kf.grad.cpu().numpy()).max()), tol * 4)
                self.assertLess(float(np.abs(b.grad.float().cpu().numpy() - bf.grad.cpu().numpy()).max()), tol * 4)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave39_cublaslt_post_act_sdpa_pending_and_half_scalar_fold(self):
        rng = np.random.RandomState(39)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            # 1. cuBLASLt fused vs post-act GELU/ReLU tuning (biased and biasless, BF16 & FP16)
            for dt, tol in ((torch.bfloat16, 3e-2), (torch.float16, 1.5e-2)):
                x_np = (rng.randn(256, 512) * 0.25).astype(np.float32)
                w_np = (rng.randn(1024, 512) * 0.1).astype(np.float32)
                b_np = (rng.randn(1024) * 0.1).astype(np.float32)
                x = torch.tensor(x_np, device="cuda").to(dt)
                w = torch.tensor(w_np, device="cuda").to(dt)
                b = torch.tensor(b_np, device="cuda").to(dt)
                lin_ref = x.float().cpu().numpy() @ w.float().cpu().numpy().T
                for bias_t, bias_np in ((b, b.float().cpu().numpy()), (None, 0.0)):
                    y_gelu = torch.nn.functional.gelu(
                        torch.nn.functional.linear(x, w, bias_t), approximate="tanh"
                    )
                    y_relu = torch.nn.functional.relu(torch.nn.functional.linear(x, w, bias_t))
                    z = lin_ref + bias_np
                    c = np.sqrt(2.0 / np.pi) * (z + 0.044715 * z ** 3)
                    ref_gelu = 0.5 * z * (1.0 + np.tanh(c))
                    ref_relu = np.maximum(z, 0.0)
                    self.assertLess(float(np.abs(y_gelu.float().cpu().numpy() - ref_gelu).max()), tol)
                    self.assertLess(float(np.abs(y_relu.float().cpu().numpy() - ref_relu).max()), tol)

            # 2. FP32 & FP16/BF16 SDPA unwrapping pending contiguous (0, 2, 1, 3) transpose inputs
            B, S, H, D = 2, 64, 4, 64
            for dt, tol in ((torch.float32, 1e-4), (torch.float16, 1e-2), (torch.bfloat16, 3e-2)):
                q_src = torch.tensor((rng.randn(B, S, H, D) * 0.3).astype(np.float32), device="cuda").to(dt)
                k_src = torch.tensor((rng.randn(B, S, H, D) * 0.3).astype(np.float32), device="cuda").to(dt)
                v_src = torch.tensor((rng.randn(B, S, H, D) * 0.3).astype(np.float32), device="cuda").to(dt)
                for is_causal in (False, True):
                    q = q_src.transpose(1, 2).contiguous()
                    k = k_src.transpose(1, 2).contiguous()
                    v = v_src.transpose(1, 2).contiguous()
                    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
                    # Sequence-major output means out.transpose(1, 2) is already contiguous (zero copy!)
                    self.assertTrue(out.transpose(1, 2)._storage_is_contiguous())
                    qf = q_src.transpose(1, 2).float().cpu().numpy()
                    kf = k_src.transpose(1, 2).float().cpu().numpy()
                    vf = v_src.transpose(1, 2).float().cpu().numpy()
                    scores = np.matmul(qf, np.swapaxes(kf, -2, -1)) / np.sqrt(D)
                    if is_causal:
                        mask = np.triu(np.ones((S, S), dtype=bool), k=1)
                        scores = np.where(mask, -1e9, scores)
                    scores -= scores.max(axis=-1, keepdims=True)
                    probs = np.exp(scores)
                    probs /= probs.sum(axis=-1, keepdims=True)
                    ref = np.matmul(probs, vf)
                    self.assertLess(float(np.abs(out.float().cpu().numpy() - ref).max()), tol)

            # 3. Host folding of Python float -> float16/bfloat16 scalar cast (zero standalone cast op)
            for dt_pt, tol in ((torch.float16, 1e-2), (torch.bfloat16, 2e-2)):
                x_np = (rng.randn(4, 16) * 2.0).astype(np.float32)
                x = torch.tensor(x_np, device="cuda").to(dt_pt)
                y = torch.clamp(x, min=-1.25, max=1.25)
                # Walk inputs: no scalar unary.cast op should remain on the clamp bounds
                stack = list(y._inputs())
                seen = set()
                while stack:
                    node = stack.pop()
                    if id(node) in seen or node is x:
                        continue
                    seen.add(id(node))
                    if tuple(node.shape) == ():
                        self.assertNotEqual(node._producer_op(), "unary.cast")
                    stack.extend(node._inputs())
                ref = np.clip(x_np, -1.25, 1.25)
                self.assertLess(float(np.abs(y.float().cpu().numpy() - ref).max()), tol)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_wave40_dx_tn_gelu_bias_vec16_and_const_clamp_ln(self):
        rng = np.random.RandomState(40)
        # 1. FP32 training linear dx TN-vs-NN + vec16 GELU backward with bias (captured step)
        with jt.flag_scope(use_cuda=1):
            lin = torch.nn.Linear(256, 512).cuda()
            x_np = (rng.randn(512, 256) * 0.25).astype(np.float32)
            g_np = (rng.randn(512, 512) * 0.25).astype(np.float32)
            w_np = lin.weight.detach().cpu().numpy().copy()
            b_np = lin.bias.detach().cpu().numpy().copy()
            # Reference on CPU
            with jt.flag_scope(use_cuda=0):
                xc = torch.tensor(x_np, requires_grad=True)
                wc = torch.tensor(w_np, requires_grad=True)
                bc = torch.tensor(b_np, requires_grad=True)
                yc = torch.nn.functional.gelu(torch.nn.functional.linear(xc, wc, bc))
                (yc * torch.tensor(g_np)).sum().backward()
                dx_ref = xc.grad.numpy()
                dw_ref = wc.grad.numpy()
                db_ref = bc.grad.numpy()
            x = torch.tensor(x_np, device="cuda", requires_grad=True)
            g = torch.tensor(g_np, device="cuda")

            def step(inp, grad_out):
                if inp.grad is not None:
                    inp.grad = None
                lin.zero_grad(set_to_none=True)
                y = torch.nn.functional.gelu(lin(inp))
                (y * grad_out).sum().backward()
                return inp.grad, lin.weight.grad, lin.bias.grad

            runner = torch.compile(step, mode="reduce-overhead")
            for _ in range(3):
                dx, dw, db = runner(x, g)
                jt.sync([dx, dw, db])
            self.assertLess(float(np.abs(dx.cpu().numpy() - dx_ref).max()), 1e-3)
            self.assertLess(float(np.abs(dw.cpu().numpy() - dw_ref).max()), 2e-3)
            self.assertLess(float(np.abs(db.cpu().numpy() - db_ref).max()), 2e-3)

        # 2. Clamped residual LayerNorm passes host-known bounds via data (4 inputs, not 6)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            class _ClampedResidualLN(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.ln = torch.nn.LayerNorm(256)

                def forward(self, x, y):
                    s = torch.clamp(x + y, min=-1.5, max=1.5)
                    return self.ln(s), s

            block = _ClampedResidualLN().to("cuda", torch.float16).eval()
            a_np = (rng.randn(2, 64, 256) * 2.0).astype(np.float32)
            b_np = (rng.randn(2, 64, 256) * 2.0).astype(np.float32)
            a = torch.tensor(a_np, device="cuda").half()
            b = torch.tensor(b_np, device="cuda").half()
            # First call publishes the submodule for native dispatch; second hits residual_layer_norm
            y0, s0 = block(a, b)
            jt.sync([y0, s0])
            y, s = block(a, b)
            self.assertEqual(y._producer_name(), "code")
            self.assertEqual(s._producer_name(), "code")
            self.assertEqual(len(y._inputs()), 4)
            with jt.flag_scope(use_cuda=0):
                s_ref = torch.clamp(a.float().cpu() + b.float().cpu(), min=-1.5, max=1.5)
                y_ref = torch.nn.functional.layer_norm(
                    s_ref, (256,), block.ln.weight.float().cpu(), block.ln.bias.float().cpu(), block.ln.eps
                ).numpy()
            self.assertLess(float(np.abs(y.float().cpu().numpy() - y_ref).max()), 2e-2)
            self.assertLess(float(np.abs(s.float().cpu().numpy() - s_ref.numpy()).max()), 2e-2)

    def test_wave41_eager_16f_gemv_and_single_seg_arg_reduce(self):
        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        rng = np.random.RandomState(41)

        # 1. Eager & pending BF16/FP16 GEMV (bias=False & bias=True, rows=1..4, large cout)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            for dt, tol in ((torch.bfloat16, 4e-2), (torch.float16, 1.5e-2)):
                for bias in (False, True):
                    class _LinBlock(torch.nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.fc = torch.nn.Linear(256, 512, bias=bias)

                        def forward(self, x):
                            return self.fc(x)

                    mod = _LinBlock().to("cuda", dt).eval()
                    # Warm once to publish module for native dispatch
                    x1 = torch.tensor((rng.randn(1, 1, 256) * 0.25).astype(np.float32), device="cuda", dtype=dt)
                    jt.sync([x1, mod.fc.weight] + ([mod.fc.bias] if bias else []))
                    jt.sync([mod(x1)])

                    for rows in (1, 3):
                        x_np = (rng.randn(1, rows, 256) * 0.25).astype(np.float32)
                        x = torch.tensor(x_np, device="cuda", dtype=dt)
                        jt.sync([x])
                        y_eager = mod(x)
                        # Pending input (goes through CublasMatmulOp::run / lt_linear)
                        y_pend = mod(x + x)
                        w_cpu = mod.fc.weight.float().cpu().numpy()
                        b_cpu = mod.fc.bias.float().cpu().numpy() if bias else 0.0
                        x_cpu = x.float().cpu().numpy()
                        ref_eager = x_cpu @ w_cpu.T + b_cpu
                        ref_pend = (x_cpu * 2.0) @ w_cpu.T + b_cpu
                        self.assertLess(float(np.abs(y_eager.float().cpu().numpy() - ref_eager).max()), tol)
                        self.assertLess(float(np.abs(y_pend.float().cpu().numpy() - ref_pend).max()), tol * 2.0)

            # Large vocab projection (cout > 32768) in BF16
            w_big = torch.tensor((rng.randn(40960, 128) * 0.1).astype(np.float32), device="cuda", dtype=torch.bfloat16)
            x_big = torch.tensor((rng.randn(1, 1, 128) * 0.25).astype(np.float32), device="cuda", dtype=torch.bfloat16)
            jt.sync([w_big, x_big])
            y_big = torch.nn.functional.linear(x_big, w_big)
            ref_big = x_big.float().cpu().numpy() @ w_big.float().cpu().numpy().T
            self.assertLess(float(np.abs(y_big.float().cpu().numpy() - ref_big).max()), 4e-2)

        # 2. Single-segment & small-segment argmax/argmin (1-block <=8192, 2-stage >8192, warp 2..7)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for shape in ((1, 4096), (1, 151936), (3, 1024)):
                arr = rng.randn(*shape).astype(np.float32)
                # Inject exact tie on max and min to verify smallest-index tie-breaking
                arr[..., 17] = 99.5
                arr[..., shape[-1] - 13] = 99.5
                arr[..., 23] = -99.5
                arr[..., shape[-1] - 7] = -99.5
                t = torch.tensor(arr, device="cuda")
                self.assertEqual(torch.argmax(t, dim=-1).cpu().numpy().tolist(),
                                 np.argmax(arr, axis=-1).tolist())
                self.assertEqual(torch.argmin(t, dim=-1).cpu().numpy().tolist(),
                                 np.argmin(arr, axis=-1).tolist())

    def test_wave42_non_last_dim_reduce_smem_grid_sample_and_const_cat(self):
        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        rng = np.random.RandomState(42)

        # 1. Non-last-dim reductions (dim=1 of 3D with K=48 and dim=0 of 2D)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            a_np = rng.randn(64, 48, 256).astype(np.float32)
            b_np = rng.randn(64, 48, 256).astype(np.float32)
            a = torch.tensor(a_np, device="cuda")
            b = torch.tensor(b_np, device="cuda")
            s1 = (a * b).sum(dim=1)
            m1 = a.max(dim=1).values
            self.assertLess(float(np.abs(s1.cpu().numpy() - (a_np * b_np).sum(axis=1)).max()), 2e-4)
            self.assertLess(float(np.abs(m1.cpu().numpy() - a_np.max(axis=1)).max()), 1e-6)

            c_np = rng.randn(48, 4096).astype(np.float32)
            c = torch.tensor(c_np, device="cuda")
            self.assertLess(float(np.abs(c.sum(dim=0).cpu().numpy() - c_np.sum(axis=0)).max()), 2e-4)

        # 2. Shared-memory grid_sample 2D backward (N=6, C=16, H=32, W=32, oHW=4096)
        for pad_mode, align in (("zeros", True), ("border", False)):
            x_np = rng.randn(6, 16, 32, 32).astype(np.float32)
            g_np = rng.uniform(-1.1, 1.1, (6, 4096, 1, 2)).astype(np.float32)
            # Concentrate y coords (like space-time HexPlane) to stress heavy collisions
            g_np[3:, :, :, 1] = 0.25
            go_np = rng.randn(6, 16, 4096, 1).astype(np.float32)
            with jt.flag_scope(use_cuda=0):
                xc = torch.tensor(x_np, requires_grad=True)
                gc = torch.tensor(g_np, requires_grad=True)
                yc = torch.nn.functional.grid_sample(xc, gc, mode="bilinear", padding_mode=pad_mode, align_corners=align)
                (yc * torch.tensor(go_np)).sum().backward()
                dx_ref = xc.grad.numpy()
                dg_ref = gc.grad.numpy()
            with jt.flag_scope(use_cuda=1):
                xg = torch.tensor(x_np, device="cuda", requires_grad=True)
                gg = torch.tensor(g_np, device="cuda", requires_grad=True)
                yg = torch.nn.functional.grid_sample(xg, gg, mode="bilinear", padding_mode=pad_mode, align_corners=align)
                (yg * torch.tensor(go_np, device="cuda")).sum().backward()
                self.assertLess(float(np.abs(xg.grad.cpu().numpy() - dx_ref).max()), 2e-3)
                self.assertLess(float(np.abs(gg.grad.cpu().numpy() - dg_ref).max()), 1e-3)

        # 3. Constant-fill FastCat2Op (ones/zeros folded into 1-input fast_cat2, strided & grad)
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            x_np = rng.randn(8, 48, 64).astype(np.float32)
            x = torch.tensor(x_np, device="cuda")
            jt.sync([x])
            ones = torch.ones((8, 1, 64), device="cuda", dtype=torch.float32)
            y1 = torch.cat((ones, x[:, :-1, :]), dim=1)
            self.assertEqual(y1._producer_name(), "fast_cat2")
            self.assertEqual(len(y1._inputs()), 1)
            ref1 = np.concatenate([np.ones((8, 1, 64), dtype=np.float32), x_np[:, :-1, :]], axis=1)
            np.testing.assert_array_equal(y1.cpu().numpy(), ref1)

            zeros = torch.zeros((8, 3, 64), device="cuda", dtype=torch.float32)
            y2 = torch.cat((x, zeros), dim=1)
            self.assertEqual(y2._producer_name(), "fast_cat2")
            self.assertEqual(len(y2._inputs()), 1)
            ref2 = np.concatenate([x_np, np.zeros((8, 3, 64), dtype=np.float32)], axis=1)
            np.testing.assert_array_equal(y2.cpu().numpy(), ref2)

        with jt.flag_scope(use_cuda=1):
            x_np = rng.randn(4, 15, 32).astype(np.float32)
            go_np = rng.randn(4, 16, 32).astype(np.float32)
            xg = torch.tensor(x_np, device="cuda", requires_grad=True)
            ones = torch.ones((4, 1, 32), device="cuda", dtype=torch.float32)
            yg = torch.cat((ones, xg), dim=1)
            (yg * torch.tensor(go_np, device="cuda")).sum().backward()
            np.testing.assert_allclose(xg.grad.cpu().numpy(), go_np[:, 1:, :], atol=1e-6)

    def test_wave43_warp_scatter_add_argsort_and_scalar_setitem(self):
        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        rng = np.random.RandomState(43)

        # 1. Warp-aggregated 2D row scatter-add (D=1,2,3,4; heavy collisions + negative + int32/int64)
        for D in (1, 2, 3, 4):
            for idx_dtype in (torch.int64, torch.int32):
                N, M = 128, 4099  # non-multiple of 32 to test tail warp
                w_np = rng.randn(N, D).astype(np.float32)
                # Mix heavy warp collisions (first half all in [0, 3]) + scattered + negative indices
                idx_np = np.concatenate([
                    rng.randint(0, 4, size=M // 2),
                    rng.randint(-N, N, size=M - M // 2),
                ]).astype(np.int64 if idx_dtype == torch.int64 else np.int32)
                go_np = rng.randn(M, D).astype(np.float32)
                ref = np.zeros_like(w_np)
                np.add.at(ref, idx_np % N, go_np)
                with jt.flag_scope(use_cuda=1):
                    w = torch.tensor(w_np, device="cuda", requires_grad=True)
                    idx = torch.tensor(idx_np, device="cuda", dtype=idx_dtype)
                    out = w.index_select(0, idx)
                    (out * torch.tensor(go_np, device="cuda")).sum().backward()
                    self.assertLess(float(np.abs(w.grad.cpu().numpy() - ref).max()), 2e-4)

        # 2. Multi-CTA rowwise argsort/topk for small batch wide widths (e.g. (1, 8400), (2, 8400))
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for rows, width in ((1, 8400), (2, 8400), (4, 4096)):
                x_np = rng.randn(rows, width).astype(np.float32)
                x = torch.tensor(x_np, device="cuda")
                vals, inds = torch.topk(x, 300, dim=-1, largest=True, sorted=True)
                ref_idx = np.argsort(-x_np, axis=-1, kind="stable")[:, :300]
                ref_val = np.take_along_axis(x_np, ref_idx, axis=-1)
                np.testing.assert_allclose(vals.cpu().numpy(), ref_val, atol=0, rtol=0)
                self.assertEqual(inds.cpu().numpy().tolist(), ref_idx.tolist())

        # 3. Inline scalar constant SetitemOp (zero array input node, void/add/sub + grad)
        with jt.flag_scope(use_cuda=1, keep_graph=2, auto_graph_replay=0), torch.no_grad():
            base_np = rng.randn(2, 8, 8, 4).astype(np.float32)
            base = torch.tensor(base_np, device="cuda")
            jt.sync([base])
            y = base + 0.0
            y[:, 1:4, 2:5, :] = 3
            self.assertEqual(y._producer_name(), "setitem")
            self.assertEqual(len(y._inputs()), 1)
            ref = base_np.copy()
            ref[:, 1:4, 2:5, :] = 3.0
            np.testing.assert_allclose(y.cpu().numpy(), ref, atol=1e-6)

            y2 = jt.ops.setitem(base + 0.0, (slice(None), slice(0, 2), slice(None), slice(None)), 5, "add")
            self.assertEqual(y2._producer_name(), "setitem")
            self.assertEqual(len(y2._inputs()), 1)
            ref2 = base_np.copy()
            ref2[:, 0:2, :, :] += 5.0
            np.testing.assert_allclose(y2.cpu().numpy(), ref2, atol=1e-5)

        with jt.flag_scope(use_cuda=1):
            base_np = rng.randn(2, 6, 4).astype(np.float32)
            x = torch.tensor(base_np, device="cuda", requires_grad=True)
            y = x.clone()
            y[:, 2:5, :] = 7
            go_np = rng.randn(2, 6, 4).astype(np.float32)
            (y * torch.tensor(go_np, device="cuda")).sum().backward()
            ref_g = go_np.copy()
            ref_g[:, 2:5, :] = 0.0
            np.testing.assert_allclose(x.grad.cpu().numpy(), ref_g, atol=1e-6)

    def test_wave44_lowp_short_gemm_and_f32_sdpa_occupancy(self):
        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        rng = np.random.RandomState(44)

        # 1. Wide/medium BF16 and FP16 linear (bias=False) through CublasMatmulOp short_gemm
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for dt in (torch.bfloat16, torch.float16):
                for rows, inner, cols in ((512, 1024, 1024), (1536, 512, 1024)):
                    x_np = rng.randn(rows, inner).astype(np.float32) * 0.1
                    w_np = rng.randn(cols, inner).astype(np.float32) * 0.1
                    x = torch.tensor(x_np, device="cuda", dtype=dt)
                    w = torch.tensor(w_np, device="cuda", dtype=dt)
                    y = torch.nn.functional.linear(x, w, None)
                    ref = x.float().cpu().numpy() @ w.float().cpu().numpy().T
                    tol = 5e-2 if dt == torch.bfloat16 else 1e-2
                    self.assertLess(float(np.abs(y.float().cpu().numpy() - ref).max()), tol)

        # 2. FP32 FlashAttention forward & backward for D=64 (RPT=4, 2 blocks/SM) and D=96 (RPT=2, 2 blocks/SM)
        for B, H, L, D, causal in (
            (2, 8, 512, 64, False),
            (2, 8, 512, 64, True),
            (1, 4, 1024, 96, False),
            (1, 4, 517, 96, False),
        ):
            q_np = (rng.randn(B, H, L, D) * 0.25).astype(np.float32)
            k_np = (rng.randn(B, H, L, D) * 0.25).astype(np.float32)
            v_np = (rng.randn(B, H, L, D) * 0.25).astype(np.float32)
            go_np = (rng.randn(B, H, L, D) * 0.25).astype(np.float32)
            # Reference on CPU
            scale = 1.0 / (D ** 0.5)
            scores = np.matmul(q_np, np.swapaxes(k_np, -1, -2)) * scale
            if causal:
                mask = np.triu(np.ones((L, L), dtype=bool), k=1)
                scores = np.where(mask, -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            out_ref = np.matmul(probs, v_np)
            with jt.flag_scope(use_cuda=1):
                q = torch.tensor(q_np, device="cuda", requires_grad=True)
                k = torch.tensor(k_np, device="cuda", requires_grad=True)
                v = torch.tensor(v_np, device="cuda", requires_grad=True)
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
                self.assertLess(float(np.abs(out.cpu().numpy() - out_ref).max()), 2e-4)
                (out * torch.tensor(go_np, device="cuda")).sum().backward()
                self.assertTrue(np.isfinite(q.grad.cpu().numpy()).all())
                self.assertTrue(np.isfinite(k.grad.cpu().numpy()).all())
                self.assertTrue(np.isfinite(v.grad.cpu().numpy()).all())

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
            # cummax / cummin (PyTorch latest-index tie breaking + latest-NaN propagation)
            x_cm = torch.tensor([[1.0, 3.0, 3.0, 2.0, 5.0],
                                 [4.0, 2.0, float("nan"), 9.0, float("nan")]], device="cuda")
            jt.sync_all(True)
            cm_v, cm_i = torch.cummax(x_cm, dim=-1)
            np.testing.assert_array_equal(cm_i[0].cpu().numpy(), [0, 1, 2, 2, 4])
            np.testing.assert_array_equal(cm_v[0].cpu().numpy(), [1.0, 3.0, 3.0, 3.0, 5.0])
            self.assertTrue(np.isnan(cm_v[1, 2:].cpu().numpy()).all())
            np.testing.assert_array_equal(cm_i[1].cpu().numpy(), [0, 0, 2, 2, 4])
            cmin_v, cmin_i = torch.cummin(x_cm, dim=-1)
            np.testing.assert_array_equal(cmin_v[0].cpu().numpy(), [1.0, 1.0, 1.0, 1.0, 1.0])
            np.testing.assert_array_equal(cmin_i[0].cpu().numpy(), [0, 0, 0, 0, 0])
            np.testing.assert_array_equal(cmin_i[1].cpu().numpy(), [0, 1, 2, 2, 4])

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
            self.assertTrue(cs.is_finished or cs._producer_op() == "fast_scan")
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

    def test_constant_folding_fast_cat_and_fast_cuda_step_replay(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. Constant folding folds fast_cat_n / fast_cat2 / fast_silu subgraphs
            #    (e.g. quaternion->rotmat in 2DGS/3DGS/4DGS) and invalidates on param mutation.
            quats = torch.nn.Parameter(torch.randn(512, 4, device="cuda"))
            scales = torch.nn.Parameter(torch.randn(512, 2, device="cuda") * 0.1)
            jt.sync_all(True)

            def gs_step(viewmat, projmat, scale_mul=1.0):
                q = quats / (quats.norm(dim=-1, keepdim=True) + 1e-8)
                w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
                r0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1)
                r1 = torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1)
                r2 = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1)
                rot = torch.stack([r0, r1, r2], dim=1)
                s = torch.cat([torch.exp(scales), torch.ones(512, 1, device="cuda")], dim=-1)
                feat = rot * s.unsqueeze(1)
                out = torch.matmul(feat.reshape(512, 9), viewmat) + projmat * scale_mul
                return out

            vmat = torch.randn(9, 4, device="cuda")
            pmat = torch.randn(512, 4, device="cuda")
            jt.sync_all(True)

            compiled = torch.compile(gs_step, mode="reduce-overhead")
            with torch.no_grad():
                for _ in range(6):
                    got = compiled(vmat, pmat, scale_mul=0.5)
                ref = gs_step(vmat, pmat, scale_mul=0.5)
                self.assertIsNone(compiled.refused)
                self.assertGreater(compiled.stats["graph"], 0)
                self.assertIsNotNone(compiled._fast_replay)
                self.assertTrue(compiled._capture.folded_leaves)
                self.assertLess((got - ref).abs().max().item(), 1e-4)

                # Pending input still works cleanly through fast replay
                got_pending = compiled(vmat + 0.1, pmat * 2.0, scale_mul=0.5)
                ref_pending = gs_step(vmat + 0.1, pmat * 2.0, scale_mul=0.5)
                self.assertLess((got_pending - ref_pending).abs().max().item(), 1e-4)

                # Parameter mutation invalidates folded constant cleanly
                quats.add_(0.25)
                got_mut = compiled(vmat, pmat, scale_mul=0.5)
                ref_mut = gs_step(vmat, pmat, scale_mul=0.5)
                self.assertLess((got_mut - ref_mut).abs().max().item(), 1e-4)

                # Scalar kwarg change invalidates cleanly
                got_kw = compiled(vmat, pmat, scale_mul=2.0)
                ref_kw = gs_step(vmat, pmat, scale_mul=2.0)
                self.assertLess((got_kw - ref_kw).abs().max().item(), 1e-4)

                # Shape change invalidates cleanly
                vmat2 = torch.randn(9, 6, device="cuda")
                pmat2 = torch.randn(512, 6, device="cuda")
                got_sh = compiled(vmat2, pmat2, scale_mul=2.0)
                ref_sh = gs_step(vmat2, pmat2, scale_mul=2.0)
                self.assertLess((got_sh - ref_sh).abs().max().item(), 1e-4)

            # 2. Tuple & dict outputs through fast CUDA step replay
            def multi_out(a, b):
                return {"sum": a + b, "diff": a - b}

            comp_dict = torch.compile(multi_out, mode="reduce-overhead")
            a = torch.randn(16, 16, device="cuda")
            b = torch.randn(16, 16, device="cuda")
            jt.sync_all(True)
            with torch.no_grad():
                for _ in range(6):
                    res = comp_dict(a, b)
                self.assertIsNotNone(comp_dict._fast_replay)
                self.assertEqual(comp_dict._fast_replay_output_kind, 3)
                self.assertLess((res["sum"] - (a + b)).abs().max().item(), 1e-5)
                self.assertLess((res["diff"] - (a - b)).abs().max().item(), 1e-5)

    def test_wave46_stateful_training_fast_cuda_replay_and_tapes_preserve(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # Build two identical small MLPs + AdamW optimizers: eager vs compiled
            torch.manual_seed(42)
            m_ref = torch.nn.Sequential(
                torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 32)
            ).cuda()
            m_cmp = torch.nn.Sequential(
                torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 32)
            ).cuda()
            with torch.no_grad():
                for pr, pc in zip(m_ref.parameters(), m_cmp.parameters()):
                    pc.copy_(pr)
            opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
            opt_cmp = torch.optim.AdamW(m_cmp.parameters(), lr=1e-3)

            def make_step(model, opt):
                def step(x, y):
                    out = model(x)
                    loss = ((out - y) ** 2).mean()
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    return [loss]  # non-detached loss (exact benchmark pattern)
                return step

            ref_step = make_step(m_ref, opt_ref)
            cmp_step = torch.compile(make_step(m_cmp, opt_cmp), mode="reduce-overhead")
            batches = [
                (torch.randn(16, 64, device="cuda"), torch.randn(16, 32, device="cuda"))
                for _ in range(12)
            ]
            jt.sync_all(True)

            ref_losses, cmp_losses = [], []
            last_loss = None
            for i, (bx, by) in enumerate(batches):
                lr_val = ref_step(bx, by)[0]
                lc_val = cmp_step(bx, by)[0]
                last_loss = lc_val
                if i < 5:
                    jt.sync_all(True)
                ref_losses.append(float(lr_val.item()))
                cmp_losses.append(float(lc_val.item()))
            jt.sync_all(True)

            self.assertIsNone(cmp_step.refused)
            self.assertGreater(cmp_step.stats["graph"], 0)
            self.assertIsNotNone(cmp_step._fast_replay)
            self.assertEqual(cmp_step.stats.get("preserved", 0), 0)
            for r, c in zip(ref_losses, cmp_losses):
                self.assertAlmostEqual(r, c, delta=2e-4)
            for pr, pc in zip(m_ref.parameters(), m_cmp.parameters()):
                self.assertLess((pr - pc).abs().max().item(), 2e-4)

            # Backward through replayed non-detached loss must still raise
            p0 = next(m_cmp.parameters())
            with self.assertRaisesRegex(RuntimeError, "no autograd history"):
                jt.grad(last_loss, p0)
            # Differentiating an unrelated variable combined with last_loss works
            unrelated = jt.array([2.0]).start_grad()
            g_unrel = jt.grad(last_loss * unrelated.sum() + unrelated.sum(), unrelated)
            self.assertAlmostEqual(float(g_unrel.item()), cmp_losses[-1] + 1.0, delta=1e-4)

    def test_wave47_getitem_no_refcycle_and_cpu_fast_path(self):
        import gc
        import sys

        # Warm NumPy's lazy numpy.testing import before disabling GC so
        # importlib.metadata lookup cycles do not pollute gc.collect().
        _ = np.testing.assert_allclose
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            # 1. Explicit CPU tensor hits _fast_getitem (no provider registered)
            # and leaves zero reference cycles.
            x = torch.tensor([1.5, 2.5, 3.5, 4.5], device="cpu", dtype=torch.float32)
            base_rc = sys.getrefcount(x)
            fast = jt.core._fast_getitem(x, 0)
            self.assertIsNot(fast, NotImplemented)
            self.assertEqual(fast.device.type, "cpu")
            self.assertAlmostEqual(float(fast.item()), 1.5, places=6)
            del fast
            self.assertEqual(sys.getrefcount(x), base_rc)

            # View write-through on explicit CPU fast_getitem
            x[1].fill_(9.25)
            self.assertAlmostEqual(float(x[1].item()), 9.25, places=6)

            # 2. Fallback path (_torch_getitem when _fast_getitem declines, e.g.
            # legacy force_cpu hint or list/bool mask index) must ALSO leave
            # zero reference cycles (no nested closure capturing self).
            y = torch.tensor([10.0, 20.0, 30.0, 40.0], device="cpu", dtype=torch.float32)
            y._jittor_torch_force_cpu = True
            self.assertIs(jt.core._fast_getitem(y, 0), NotImplemented)
            base_y_rc = sys.getrefcount(y)
            for _ in range(16):
                elem = y[0]
                self.assertAlmostEqual(float(elem.item()), 10.0, places=6)
                del elem
                masked = y[[True, False, True, False]]
                np.testing.assert_allclose(masked.numpy(), [10.0, 30.0])
                del masked
            self.assertEqual(sys.getrefcount(y), base_y_rc)
            del x, y
            self.assertEqual(gc.collect(), 0)
        finally:
            if was_enabled:
                gc.enable()

    def test_wave47_h2d_d2h_transfer_and_alloc_churn_cuda(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        import gc
        import sys

        with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
            # 1. rt_h2d_d2h_transfer pattern: numerical parity + no refcycle leak
            rng = np.random.default_rng(123)
            host_arrays = [rng.standard_normal((n,), dtype=np.float32) for n in (1024, 32768, 131072)]
            host_tensors = [torch.tensor(a, device="cpu") for a in host_arrays]
            _ = np.testing.assert_allclose
            gc.collect()
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.no_grad():
                    for _ in range(4):
                        last_dev = None
                        total = 0.0
                        for h, arr in zip(host_tensors, host_arrays):
                            d = h.to("cuda")
                            # CUDA tensor from .to("cuda") must still hit _fast_getitem
                            sl = jt.core._fast_getitem(d, slice(None, 16))
                            self.assertIsNot(sl, NotImplemented)
                            del sl
                            back = d.to("cpu")
                            back_rc = sys.getrefcount(back)
                            v0 = float(back[0].item())
                            self.assertEqual(sys.getrefcount(back), back_rc)
                            self.assertAlmostEqual(v0, float(arr[0]), places=6)
                            total += v0
                            last_dev = d
                        out = last_dev + (total * 0.0)
                        np.testing.assert_allclose(out.cpu().numpy(), host_arrays[-1], rtol=1e-6, atol=1e-6)
                        del out, last_dev, d, back
                self.assertEqual(gc.collect(), 0)
            finally:
                if was_enabled:
                    gc.enable()

            # 2. rt_alloc_churn pattern: fast empty + fast slice + fast D2D copy_
            # (>64 KiB on Compute stream) + scalar eager binary arithmetic.
            sizes = (1024, 32768, 131072, 524288)
            src_np = rng.standard_normal((max(sizes),), dtype=np.float32)
            src = torch.tensor(src_np, device="cuda")
            jt.sync_all(True)

            with torch.no_grad():
                acc = torch.zeros((1,), device="cuda", dtype=torch.float32)
                ref_acc = np.zeros((1,), dtype=np.float32)
                for _ in range(3):
                    live = []
                    for n in sizes:
                        buf = torch.empty((n,), device="cuda", dtype=torch.float32)
                        self.assertTrue(getattr(buf, "_jittor_torch_ext_mutable", False))
                        self.assertFalse(buf.requires_grad)
                        self.assertTrue(buf.is_leaf)
                        buf.copy_(src[:n])
                        live.append(buf * 1.001 + 0.5)
                    acc = acc + live[-1].mean()
                    ref_acc = ref_acc + (src_np[:sizes[-1]] * np.float32(1.001) + np.float32(0.5)).mean()
                    del live
                np.testing.assert_allclose(acc.cpu().numpy(), ref_acc, rtol=1e-4, atol=1e-4)

                # Verify buf is freshly allocated, _cuda_fast_copy hits on pending
                # slice src[:n] (including non-zero offset src[32:1056]), and buf
                # is independent from src (no aliasing).
                buf2 = torch.empty((1024,), device="cuda", dtype=torch.float32)
                self.assertTrue(buf2.is_finished)
                self.assertTrue(jt.core._cuda_fast_copy(buf2, src[32:1056]))
                np.testing.assert_allclose(buf2.cpu().numpy(), src_np[32:1056], rtol=1e-6, atol=1e-6)
                buf2.copy_(src[:1024])
                buf2.fill_(0.0)
                np.testing.assert_allclose(src[:1024].cpu().numpy(), src_np[:1024], rtol=1e-6, atol=1e-6)

                # Verify pending reader of dst is preserved when overwritten via copy_
                dst_r = torch.empty((256,), device="cuda", dtype=torch.float32)
                dst_r.fill_(3.0)
                pending = dst_r * 2.0
                dst_r.copy_(src[:256])
                np.testing.assert_allclose(pending.cpu().numpy(), np.full((256,), 6.0, dtype=np.float32))
                np.testing.assert_allclose(dst_r.cpu().numpy(), src_np[:256], rtol=1e-6, atol=1e-6)

                # Verify scalar binary ops (add/sub/mul, reflected, and +1 tag)
                x = torch.tensor([1.0, 2.0, -3.0, 4.0], device="cuda", dtype=torch.float32)
                np.testing.assert_allclose((x * 1.001 + 0.5).cpu().numpy(),
                                           np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float32) * np.float32(1.001) + np.float32(0.5),
                                           rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose((2.5 - 0.5 * x).cpu().numpy(),
                                           np.float32(2.5) - np.float32(0.5) * np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float32),
                                           rtol=1e-6, atol=1e-6)
                one_plus = x + 1.0
                self.assertIs(getattr(one_plus, "_jt_one_plus_src", None), x)

            # 3. Verify empty leaf can later enable requires_grad_(True) and copy_ in grad mode works
            leaf = torch.empty((16,), device="cuda", dtype=torch.float32)
            leaf.requires_grad_(True)
            self.assertTrue(leaf.requires_grad)
            dst_g = torch.empty((16,), device="cuda", dtype=torch.float32)
            dst_g.copy_(leaf)
            dst_g.sum().backward()
            np.testing.assert_allclose(leaf.grad.cpu().numpy(), np.ones((16,), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
