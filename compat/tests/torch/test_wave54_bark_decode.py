import unittest
from unittest.mock import patch

import numpy as np
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FakeDynamicLayer:
    def __init__(self, keys=None, values=None):
        self.keys = keys
        self.values = values

    def update(self, k, v):
        if self.keys is None:
            self.keys = k
            self.values = v
        else:
            self.keys = torch.cat((self.keys, k), dim=-2)
            self.values = torch.cat((self.values, v), dim=-2)
        return self.keys, self.values


class _FakeDynamicCache:
    """Mimics transformers >= 4.5x DynamicCache with an immutable class reference."""

    def __init__(self, num_layers):
        self.layers = [_FakeDynamicLayer() for _ in range(num_layers)]
        self.layer_classes = _FakeDynamicLayer
        self.layer_init_kwargs = {}
        self.num_hidden_layers = num_layers
        self.cache_processor = None


class _TinyCausalBlock(nn.Module):
    def __init__(self, dim, num_heads, layer_idx):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.layer_idx = layer_idx
        self.ln1 = nn.LayerNorm(dim, bias=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.LayerNorm(dim, bias=False)
        self.fc1 = nn.Linear(dim, 2 * dim, bias=False)
        self.fc2 = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x, past_key_values):
        b, t, c = x.size()
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(c, dim=2)
        q = q.view(b, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(b, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(b, t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k, v = past_key_values.layers[self.layer_idx].update(k, v)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        probs = F.softmax(scores, dim=-1).to(v.dtype)
        attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.out(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class _TinyCausalDecoder(nn.Module):
    def __init__(self, vocab=32, dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([
            _TinyCausalBlock(dim, num_heads, i) for i in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, past_key_values):
        h = self.embed(input_ids)
        for blk in self.blocks:
            h = blk(h, past_key_values)
        return self.lm_head(self.ln_f(h)), past_key_values


class TestWave54BarkDecode(unittest.TestCase):
    def setUp(self):
        self._prev_use_cuda = jt.flags.use_cuda
        if not jt.has_cuda:
            self.skipTest("CUDA unavailable")
        jt.flags.use_cuda = 1

    def tearDown(self):
        jt.flags.use_cuda = self._prev_use_cuda

    def test_dynamic_cache_module_regions_cuda_graph_parity_and_mutation(self):
        torch.manual_seed(0)
        model = _TinyCausalDecoder(vocab=32, dim=64, num_heads=4, num_layers=2).eval().cuda()

        def generate(prompt_ids, steps=4):
            cache = _FakeDynamicCache(len(model.blocks))
            # Prefill (cache layers start empty -> eager)
            logits, cache = model(prompt_ids, cache)
            # First decode after prefill (prefill K/V is permuted non-contiguous)
            # plus subsequent contiguous decode steps with host readback per token.
            tokens = [logits[:, -1, :].argmax(dim=-1, keepdim=True)]
            for _ in range(steps):
                # Host readback breaks whole-step StepCapture, activating ModuleRegions.
                if int(tokens[-1].item()) < 0:
                    break
                logits, cache = model(tokens[-1], cache)
                tokens.append(logits[:, -1, :].argmax(dim=-1, keepdim=True))
            return torch.cat(tokens, dim=1), logits

        prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.int64, device="cuda")
        compiled = torch.compile(lambda: generate(prompt, steps=5), mode="reduce-overhead")

        scope = patch("jittor._runtime.module_replay._MIN_HOST_TIME", 0.0)
        with scope, torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            ref_tokens, ref_logits = generate(prompt, steps=5)
            ref_tok_np = ref_tokens.cpu().numpy()
            ref_log_np = ref_logits.cpu().numpy()

            for _ in range(6):
                out_tokens, out_logits = compiled()
                np.testing.assert_array_equal(out_tokens.cpu().numpy(), ref_tok_np)
                np.testing.assert_allclose(out_logits.cpu().numpy(), ref_log_np, atol=1e-5, rtol=1e-5)

            self.assertGreater(compiled.stats["region_graph"], 0)
            self.assertGreater(compiled.stats["graph"], 0)
            # Outer decoder owns regions; inner blocks must not be spuriously registered.
            self.assertIn(id(model), compiled._regions.modules)
            for blk in model.blocks:
                self.assertNotIn(id(blk), compiled._regions.modules)

            # Real in-place input mutation safety check (x.copy_(x_alt)).
            alt = torch.tensor([[17, 2, 29, 7]], dtype=torch.int64, device="cuda")
            prompt.copy_(alt)
            mut_tokens_c, mut_logits_c = compiled()
            mut_tokens_e, mut_logits_e = generate(prompt, steps=5)
            np.testing.assert_array_equal(mut_tokens_c.cpu().numpy(), mut_tokens_e.cpu().numpy())
            np.testing.assert_allclose(
                mut_logits_c.cpu().numpy(), mut_logits_e.cpu().numpy(), atol=1e-5, rtol=1e-5)
            self.assertFalse(np.allclose(mut_logits_c.cpu().numpy(), ref_log_np, atol=1e-4))

            # Hook registration must invalidate _ModuleState via C++ _module_state_valid.
            hook_hits = []
            handle = model.blocks[0].register_forward_hook(lambda *_: hook_hits.append(1))
            try:
                compiled()
            finally:
                handle.remove()
            self.assertGreater(len(hook_hits), 0)

    def test_module_state_valid_and_region_tensor_specs_native(self):
        from jittor._runtime.module_replay import _ModuleState

        model = _TinyCausalDecoder(vocab=16, dim=32, num_heads=2, num_layers=1).eval().cuda()
        state = _ModuleState(model)
        self.assertTrue(state.valid())

        # Training mode toggle invalidates state.
        model.blocks[0].train()
        self.assertFalse(state.valid())
        model.blocks[0].eval()
        self.assertTrue(state.valid())

        # New attribute invalidates state.
        model.blocks[0]._extra_marker = 123
        self.assertFalse(state.valid())
        del model.blocks[0]._extra_marker
        self.assertTrue(state.valid())

        # Parameter replacement invalidates state.
        orig_w = model.lm_head.weight
        model.lm_head.weight = nn.Parameter(orig_w.clone())
        self.assertFalse(state.valid())
        model.lm_head.weight = orig_w
        # Re-snapshotting after restoration is valid again.
        self.assertTrue(_ModuleState(model).valid())

        # _region_tensor_specs accepts contiguous tensors and rejects non-contiguous views.
        a = torch.randn(2, 4, 8, device="cuda")
        specs = jt.core._region_tensor_specs([a])
        self.assertIsNotNone(specs)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0][1], (2, 4, 8))
        non_contig = a.transpose(1, 2)
        self.assertIsNone(jt.core._region_tensor_specs([non_contig]))

    def test_module_regions_auto_disables_when_no_candidates(self):
        class _OpaqueState:
            def __init__(self, data):
                self.data = data
                self.callback = lambda z: z  # unreplayable callable

        class _InplaceChild(nn.Module):
            def forward(self, x, state):
                state.data.add_(x)
                return state.data

        child = _InplaceChild().eval().cuda()

        def step(x, gate, state):
            if float(gate.item()) < 0:
                x = -x
            return child(x, state)

        compiled = torch.compile(step, mode="reduce-overhead")
        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            st = _OpaqueState(None)
            for i in range(6):
                st.data = torch.tensor([1.0], device="cuda")
                x = torch.tensor([float(i)], device="cuda")
                gate = torch.tensor(1.0, device="cuda")
                out = compiled(x, gate, st)
                np.testing.assert_allclose(out.cpu().numpy(), [1.0 + i])
            self.assertEqual(compiled.stats.get("region_graph", 0), 0)
            self.assertIn("region_graph", compiled.stats)
            self.assertIsNone(compiled._regions)

    def test_compat_shape_to_and_softmax_fast_paths(self):
        with torch.no_grad():
            x = torch.randn(2, 3, 16, device="cuda", dtype=torch.float32)
            sz = x.size()
            self.assertIsInstance(sz, torch.Size)
            self.assertEqual(tuple(sz), (2, 3, 16))
            self.assertEqual(x.size(2), 16)
            v = x.view(2, 3, 4, 4)
            self.assertEqual(tuple(v.shape), (2, 3, 4, 4))
            r = x.reshape(6, 16)
            self.assertEqual(tuple(r.shape), (6, 16))
            self.assertIs(x.to(torch.float32), x)
            self.assertEqual(x.to(torch.float16).dtype, torch.float16)
            sm = F.softmax(x, dim=-1)
            np.testing.assert_allclose(
                sm.sum(dim=-1).cpu().numpy(), np.ones((2, 3), dtype=np.float32), atol=1e-5)
            sm_f64 = F.softmax(x, dim=-1, dtype=torch.float64)
            self.assertEqual(sm_f64.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
