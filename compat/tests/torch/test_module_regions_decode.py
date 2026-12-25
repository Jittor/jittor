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


class TestModuleRegionsDecode(unittest.TestCase):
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

    def test_module_regions_sets_is_compiling_during_observe(self):
        """ModuleRegions.observe() must expose torch.compiler.is_compiling() == True.

        Libraries such as transformers >= 5.5 masking_utils skip host-readback
        fast paths (e.g. `padding_mask.all()`) only when `is_compiling()` is
        True. Without `_TRACING` active during observe(), every candidate call
        triggers a host readback and is permanently rejected.
        """
        torch.manual_seed(7)

        class _MaskGuardedDecoder(_TinyCausalDecoder):
            def forward(self, input_ids, past_key_values, attention_mask):
                if not torch.compiler.is_compiling():
                    # Host readback matching transformers 5.5 _ignore_bidirectional_mask_sdpa
                    if bool(attention_mask.all()):
                        bias = None
                    else:
                        bias = (1.0 - attention_mask.to(torch.float32)) * -1e4
                else:
                    bias = (1.0 - attention_mask.to(torch.float32)) * -1e4
                h = self.embed(input_ids)
                for blk in self.blocks:
                    h = blk(h, past_key_values)
                logits = self.lm_head(self.ln_f(h))
                if bias is not None:
                    logits = logits + bias[:, :1, None] * 0.0
                return logits, past_key_values

        model = _MaskGuardedDecoder(vocab=32, dim=64, num_heads=4, num_layers=2).eval().cuda()

        def generate(prompt_ids, attn_mask, steps=4):
            cache = _FakeDynamicCache(len(model.blocks))
            logits, cache = model(prompt_ids, cache, attn_mask)
            tokens = [logits[:, -1, :].argmax(dim=-1, keepdim=True)]
            for _ in range(steps):
                if int(tokens[-1].item()) < 0:
                    break
                logits, cache = model(tokens[-1], cache, attn_mask)
                tokens.append(logits[:, -1, :].argmax(dim=-1, keepdim=True))
            return torch.cat(tokens, dim=1), logits

        prompt = torch.tensor([[3, 8, 12, 19]], dtype=torch.int64, device="cuda")
        mask = torch.ones_like(prompt, dtype=torch.bool)
        compiled = torch.compile(lambda: generate(prompt, mask, steps=4), mode="reduce-overhead")

        scope = patch("jittor._runtime.module_replay._MIN_HOST_TIME", 0.0)
        with scope, torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            self.assertFalse(torch.compiler.is_compiling())
            ref_tokens, ref_logits = generate(prompt, mask, steps=4)
            ref_tok_np = ref_tokens.cpu().numpy()
            ref_log_np = ref_logits.cpu().numpy()

            for _ in range(6):
                out_tokens, out_logits = compiled()
                np.testing.assert_array_equal(out_tokens.cpu().numpy(), ref_tok_np)
                np.testing.assert_allclose(out_logits.cpu().numpy(), ref_log_np, atol=1e-5, rtol=1e-5)

            self.assertFalse(torch.compiler.is_compiling())
            self.assertGreater(compiled.stats["region_graph"], 0)
            self.assertGreater(compiled.stats["graph"], 0)

            # In-place input mutation must invalidate/propagate through replayed regions.
            alt = torch.tensor([[21, 4, 15, 2]], dtype=torch.int64, device="cuda")
            prompt.copy_(alt)
            mut_tokens_c, mut_logits_c = compiled()
            mut_tokens_e, mut_logits_e = generate(prompt, mask, steps=4)
            np.testing.assert_array_equal(mut_tokens_c.cpu().numpy(), mut_tokens_e.cpu().numpy())
            np.testing.assert_allclose(
                mut_logits_c.cpu().numpy(), mut_logits_e.cpu().numpy(), atol=1e-5, rtol=1e-5)
            self.assertFalse(np.allclose(mut_logits_c.cpu().numpy(), ref_log_np, atol=1e-4))

            # Exception inside observe() must restore is_compiling() to False.
            class _FailingModule(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lin = nn.Linear(4, 4)

                def forward(self, x):
                    raise RuntimeError("boom inside observe")

            boom = _FailingModule().eval().cuda()
            x_err = torch.randn(1, 4, device="cuda")
            compiled_err = torch.compile(
                lambda: boom(x_err) if float(x_err[0, 0].item()) > -1e9 else x_err,
                mode="reduce-overhead",
            )
            with self.assertRaisesRegex(RuntimeError, "boom inside observe"):
                compiled_err()
            self.assertFalse(torch.compiler.is_compiling())

    def test_reset_parameters_respects_torch_nn_init_guards_across_modules(self):
        """Module reset_parameters() must route through torch.nn.init so init guards work.

        transformers >= 5.5 wraps initialize_weights() with guard_torch_init_functions(),
        patching torch.nn.init.* to skip tensors marked `_is_hf_initialized = True`.
        Direct jt.init calls bypass the guard and overwrite loaded checkpoint biases/weights.
        """
        from contextlib import contextmanager

        @contextmanager
        def guard_init():
            originals = {}
            for fn_name in ("kaiming_uniform_", "uniform_", "normal_", "ones_", "zeros_"):
                orig = getattr(torch.nn.init, fn_name)
                originals[fn_name] = orig

                def make_guarded(fn):
                    def guarded(tensor, *args, **kwargs):
                        if not getattr(tensor, "_is_hf_initialized", False):
                            return fn(tensor, *args, **kwargs)
                        return tensor
                    guarded.__name__ = fn.__name__
                    return guarded

                setattr(torch.nn.init, fn_name, make_guarded(orig))
            try:
                yield
            finally:
                for fn_name, orig in originals.items():
                    setattr(torch.nn.init, fn_name, orig)

        ct1d_wn = nn.utils.parametrizations.weight_norm(nn.ConvTranspose1d(4, 6, 3, stride=2)).cuda()
        modules = [
            nn.ConvTranspose1d(4, 6, 3, stride=2).cuda(),
            ct1d_wn,
            nn.Conv1d(4, 6, 3).cuda(),
            nn.Conv2d(4, 6, 3).cuda(),
            nn.ConvTranspose2d(4, 6, 3).cuda(),
            nn.Linear(6, 4).cuda(),
            nn.LayerNorm(6).cuda(),
            nn.RMSNorm(6).cuda(),
            nn.Embedding(8, 4, padding_idx=0).cuda(),
        ]

        # Guarded reset_parameters() must NOT overwrite loaded parameters.
        sentinel = 7.25
        with torch.no_grad():
            for mod in modules:
                for p in mod.parameters():
                    p.fill_(sentinel)
                    p._is_hf_initialized = True
        with guard_init():
            for mod in modules:
                mod.reset_parameters()
        for mod in modules:
            for pname, p in mod.named_parameters():
                np.testing.assert_allclose(
                    p.detach().cpu().numpy(),
                    np.full(tuple(p.shape), sentinel, dtype=np.float32),
                    err_msg=f"{type(mod).__name__}.{pname} was overwritten under torch.nn.init guard",
                )

        # Unguarded reset_parameters() must still re-initialize in-place, preserving identity & leaf.
        for mod in modules:
            before_ids = {n: (p, bool(p.requires_grad)) for n, p in mod.named_parameters()}
            for p in mod.parameters():
                p._is_hf_initialized = False
            mod.reset_parameters()
            for n, p in mod.named_parameters():
                orig_p, orig_rg = before_ids[n]
                self.assertIs(p, orig_p)
                self.assertTrue(p.is_leaf)
                self.assertEqual(bool(p.requires_grad), orig_rg)
            if isinstance(mod, nn.ConvTranspose1d) and not hasattr(mod, "parametrizations"):
                self.assertFalse(np.allclose(mod.bias.detach().cpu().numpy(), sentinel))
            if isinstance(mod, nn.Embedding):
                np.testing.assert_array_equal(
                    mod.weight.detach().cpu().numpy()[0], np.zeros(4, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
