"""Targeted regression tests for Wave 47 decode & eager dispatch runtime optimizations."""

import unittest

import jittor as jt
import torch
import torch.nn as nn


class _DummyStaticCache:
    """Minimal static KV cache mimicking Transformers' StaticCache host & tensor state."""

    def __init__(self, layers, max_len, dim, device="cuda"):
        self.max_len = max_len
        self.layers = [
            _DummyStaticLayer(max_len, dim, device=device) for _ in range(layers)
        ]
        self.mode = "static"
        self.extra = {"active": True, "version": 1}


class _DummyStaticLayer:
    def __init__(self, max_len, dim, device="cuda"):
        self.keys = torch.zeros((1, max_len, dim), dtype=torch.float32, device=device)
        self.values = torch.zeros((1, max_len, dim), dtype=torch.float32, device=device)
        self.is_initialized = True


class _SlottedState:
    __slots__ = ("scale", "tag", "unset_slot")

    def __init__(self, scale, tag):
        self.scale = scale
        self.tag = tag


class _DictOutput(dict):
    """Minimal ModelOutput-like dict subclass storing attributes alongside items."""

    def __init__(self, logits=None, past_key_values=None):
        super().__init__(logits=logits, past_key_values=past_key_values)
        self.logits = logits
        self.past_key_values = past_key_values

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        setattr(self, k, v)


class _StaticDecodeModel(nn.Module):
    def __init__(self, dim=16, layers=2):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.layers = layers

    def forward(self, x, cache_position, past_key_values=None, attention_mask=None):
        h = self.proj(x)
        pos = cache_position
        for layer in past_key_values.layers:
            layer.keys[:, pos, :] = h
            layer.values[:, pos, :] = h * 0.5
        if isinstance(attention_mask, dict):
            mask = attention_mask["full_attention"]
        else:
            mask = attention_mask
        out = h + past_key_values.layers[0].keys.sum(dim=1, keepdim=True) * 0.01
        if mask is not None:
            out = out + mask.to(out.dtype).sum() * 0.0
        return _DictOutput(logits=out, past_key_values=past_key_values)


@unittest.skipUnless(jt.flags.use_cuda, "CUDA required for CUDA-Graph FastCudaStepReplay tests")
class TestWave47FastReplayObjectArgs(unittest.TestCase):
    def test_fast_replay_activates_with_static_cache_and_dict_arg(self):
        torch.manual_seed(0)
        model = _StaticDecodeModel(dim=16, layers=2).cuda().eval()
        cache = _DummyStaticCache(layers=2, max_len=8, dim=16, device="cuda")

        def step(x, pos, past_key_values=None, attention_mask=None):
            return model(x, pos, past_key_values=past_key_values, attention_mask=attention_mask)

        captured = jt.capture_step(step)
        mask = {"full_attention": torch.ones((1, 1, 1, 8), dtype=torch.bool, device="cuda")}
        with torch.no_grad():
            for i in range(7):
                x = torch.full((1, 1, 16), float(i + 1), device="cuda")
                pos = torch.tensor([i % 8], dtype=torch.int64, device="cuda")
                out = captured(x, pos, past_key_values=cache, attention_mask=mask)
                jt.sync_all(True)
                self.assertIsInstance(out, _DictOutput)
                self.assertIs(out.past_key_values, cache)
                self.assertIs(out["past_key_values"], cache)

        self.assertIsNotNone(captured._fast_replay)
        self.assertEqual(captured._fast_replay_output_kind, 3)
        self.assertGreaterEqual(captured.stats["graph"], 3)

        # Mutate host scalar inside StaticCache -> fast replay must detect and invalidate/recapture!
        prev_captured = captured.stats["captured"]
        cache.extra["version"] = 2
        with torch.no_grad():
            x = torch.full((1, 1, 16), 9.0, device="cuda")
            pos = torch.tensor([1], dtype=torch.int64, device="cuda")
            out2 = captured(x, pos, past_key_values=cache, attention_mask=mask)
            jt.sync_all(True)
            self.assertEqual(out2.logits.shape, (1, 1, 16))
        self.assertEqual(captured.last_invalidated, "Python argument state changed")
        self.assertGreaterEqual(captured.stats["captured"], prev_captured)

    def test_fast_replay_detects_object_list_append_and_slot_mutation(self):
        torch.manual_seed(1)
        w = torch.randn((8, 8), device="cuda")
        slotted = _SlottedState(scale=1.0, tag="v1")
        bucket = [slotted]

        def step(x, state_obj):
            s = state_obj[0]
            return (x @ w) * s.scale

        captured = jt.capture_step(step)
        with torch.no_grad():
            for i in range(6):
                x = torch.full((1, 8), float(i + 1), device="cuda")
                ref = (x @ w) * slotted.scale
                got = captured(x, bucket)
                jt.sync_all(True)
                self.assertLess((got - ref).abs().max().item(), 1e-4)

        self.assertIsNotNone(captured._fast_replay)

        # Mutate __slots__ scalar -> must invalidate and recompute with new scale!
        slotted.scale = 3.0
        with torch.no_grad():
            x = torch.ones((1, 8), device="cuda")
            ref = (x @ w) * 3.0
            got = captured(x, bucket)
            jt.sync_all(True)
            self.assertLess((got - ref).abs().max().item(), 1e-4)
        self.assertEqual(captured.last_invalidated, "Python argument state changed")

    def test_auto_replay_policy_step_uses_fast_replay_and_guards_params(self):
        torch.manual_seed(2)
        model = _StaticDecodeModel(dim=16, layers=2).cuda().eval()
        cache = _DummyStaticCache(layers=2, max_len=8, dim=16, device="cuda")
        mask = torch.ones((1, 1, 1, 8), dtype=torch.bool, device="cuda")

        with jt.flag_scope(auto_graph_replay=1), torch.no_grad():
            for i in range(8):
                x = torch.full((1, 1, 16), float(i + 1), device="cuda")
                pos = torch.tensor([i % 8], dtype=torch.int64, device="cuda")
                out = model(x, pos, past_key_values=cache, attention_mask=mask)
                jt.sync_all(True)
                self.assertEqual(out.logits.shape, (1, 1, 16))

            state = model.__dict__.get("_auto_graph_replay")
            self.assertIsNotNone(state)
            self.assertEqual(len(state.entries), 1)
            entry = next(iter(state.entries.values()))
            self.assertIsNotNone(
                entry.step,
                f"unstable={state.unstable} give_up={state.give_up} recap={state.recaptures} last_is_none={entry.last is None}",
            )
            self.assertIsNotNone(entry.step._fast_replay)
            self.assertGreaterEqual(entry.step.stats["graph"], 2)

            # Rebinding a parameter's underlying Var must invalidate the PolicyStep capture!
            old_w = model.proj.weight
            old_w._update(torch.zeros_like(old_w))
            cache2 = _DummyStaticCache(layers=2, max_len=8, dim=16, device="cuda")
            for l1, l2 in zip(cache.layers, cache2.layers):
                l2.keys.copy_(l1.keys)
                l2.values.copy_(l1.values)
            x = torch.ones((1, 1, 16), device="cuda")
            pos = torch.tensor([0], dtype=torch.int64, device="cuda")
            out_zero = model(x, pos, past_key_values=cache, attention_mask=mask)
            jt.sync_all(True)
            with jt.flag_scope(auto_graph_replay=0):
                ref_zero = model(x, pos, past_key_values=cache2, attention_mask=mask)
                jt.sync_all(True)
            self.assertLess((out_zero.logits - ref_zero.logits).abs().max().item(), 1e-4)
            self.assertEqual(entry.step.last_invalidated, "a value the step baked in has changed")


@unittest.skipUnless(jt.flags.use_cuda, "CUDA required for module_call fast activation tests")
class TestWave47ModuleCallActivations(unittest.TestCase):
    def test_silu_and_gelu_module_fast_paths_match_functional(self):
        torch.manual_seed(3)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            lin = nn.Linear(64, 128, bias=True).cuda().to(dtype).eval()
            act = nn.SiLU().cuda().eval()
            mod = nn.Sequential(lin, act).eval()
            x = torch.randn((16, 64), device="cuda", dtype=dtype)
            with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
                y = mod(x)
                ref = torch.nn.functional.silu(lin(x))
                jt.sync_all(True)
                tol = 1e-5 if dtype == torch.float32 else 1e-2
                self.assertLess((y - ref).abs().max().item(), tol)

        for approx in ("none", "tanh"):
            lin = nn.Linear(64, 128, bias=True).cuda().eval()
            act = nn.GELU(approximate=approx).cuda().eval()
            mod = nn.Sequential(lin, act).eval()
            x = torch.randn((16, 64), device="cuda", dtype=torch.float32)
            with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
                y = mod(x)
                ref = torch.nn.functional.gelu(lin(x), approximate=approx)
                jt.sync_all(True)
                self.assertLess((y - ref).abs().max().item(), 1e-5)

    def test_silu_and_gelu_honor_monkeypatch_and_hooks(self):
        torch.manual_seed(4)
        lin = nn.Linear(32, 64).cuda().eval()
        act = nn.SiLU().cuda().eval()
        mod = nn.Sequential(lin, act).eval()
        seen = []
        handle = act.register_forward_hook(lambda m, inp, out: seen.append(out.shape))
        try:
            x = torch.randn((4, 32), device="cuda")
            with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
                _ = mod(x)
                jt.sync_all(True)
            self.assertEqual(seen, [(4, 64)])
        finally:
            handle.remove()

        # Verify monkeypatching jt.nn.gelu bypasses the C++ shortcut.
        orig_gelu = jt.nn.gelu
        called = [0]

        def custom_gelu(t, approximate="none"):
            called[0] += 1
            return t * 0.0

        jt.nn.gelu = custom_gelu
        try:
            gmod = nn.Sequential(nn.Linear(32, 64).cuda().eval(), nn.GELU().cuda().eval()).eval()
            x = torch.randn((32, 32), device="cuda")
            with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
                out = gmod(x)
                jt.sync_all(True)
            self.assertEqual(called[0], 1)
            self.assertEqual(out.abs().max().item(), 0.0)
        finally:
            jt.nn.gelu = orig_gelu


class TestWave47CompiledRebuilder(unittest.TestCase):
    def test_compile_rebuilder_matches_rebuild_for_ordered_dict_model_output(self):
        from collections import OrderedDict
        from jittor._runtime.graph_replay import _compile_rebuilder, _output_template, _rebuild

        class _FakeModelOutput(OrderedDict):
            def __init__(self, logits=None, past_key_values=None, loss=None):
                super().__init__()
                self.loss = loss
                self.logits = logits
                self.past_key_values = past_key_values
                if logits is not None:
                    self["logits"] = logits
                if past_key_values is not None:
                    self["past_key_values"] = past_key_values

            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                super().__setattr__(key, value)

        v0 = jt.array([1.0, 2.0])
        v1 = jt.array([3.0, 4.0])
        sentinel = object()
        proto = _FakeModelOutput(logits=v0, past_key_values=sentinel, loss=None)
        leaves = []
        template = _output_template(proto, leaves, {}, passthrough={id(sentinel)})
        self.assertEqual(len(leaves), 1)
        fn = _compile_rebuilder(template)
        rebuilt_ref = _rebuild(template, [v1])
        rebuilt_fast = fn([v1])
        self.assertIs(type(rebuilt_fast), _FakeModelOutput)
        self.assertEqual(list(rebuilt_fast.keys()), list(rebuilt_ref.keys()))
        self.assertIs(rebuilt_fast["logits"], v1)
        self.assertIs(rebuilt_fast.logits, v1)
        self.assertIs(rebuilt_fast["past_key_values"], sentinel)
        self.assertIs(rebuilt_fast.past_key_values, sentinel)
        self.assertIsNone(rebuilt_fast.loss)


if __name__ == "__main__":
    unittest.main()
