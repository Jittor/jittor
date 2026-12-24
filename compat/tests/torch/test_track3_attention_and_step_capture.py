"""Regression tests for Track 3 SDPA autograd, padded-causal rewrite, and StepCapture replay."""
import unittest

import numpy as np
import jittor as jt
import jittor_core as _core
import torch
import torch.nn.functional as F

from jittor._runtime import step_capture
from jittor._runtime.graph_replay import _ModuleBindings
from jittor.nn.functional.attention import padded_causal_mask_rewrite


def _cuda_ready():
    return bool(getattr(jt.compiler, "has_cuda", False)) and bool(jt.flags.use_cuda)


class TestCudnnAttentionTransposedAutograd(unittest.TestCase):
    def setUp(self):
        if not _cuda_ready():
            self.skipTest("CUDA is required")

    def test_autograd_grad_on_transposed_gqa_and_mha_views(self):
        rng = np.random.default_rng(17)
        for hq, hkv, seq in ((16, 8, 256), (8, 8, 128)):
            q_leaf = torch.tensor(rng.standard_normal((1, seq, hq, 128)), dtype=torch.bfloat16, device="cuda", requires_grad=True)
            k_leaf = torch.tensor(rng.standard_normal((1, seq, hkv, 128)), dtype=torch.bfloat16, device="cuda", requires_grad=True)
            v_leaf = torch.tensor(rng.standard_normal((1, seq, hkv, 128)), dtype=torch.bfloat16, device="cuda", requires_grad=True)
            do = torch.tensor(rng.standard_normal((1, hq, seq, 128)), dtype=torch.bfloat16, device="cuda")

            q = q_leaf.transpose(1, 2)
            k = k_leaf.transpose(1, 2)
            v = v_leaf.transpose(1, 2)

            # Autograd directly wrt the transposed views (used to crash with "not used in graph")
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(hq != hkv))
            dq, dk, dv = torch.autograd.grad(y, (q, k, v), do)
            self.assertEqual(tuple(dq.shape), tuple(q.shape))
            self.assertEqual(tuple(dk.shape), tuple(k.shape))
            self.assertEqual(tuple(dv.shape), tuple(v.shape))

            # Compare against explicit math reference
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_cudnn=False, enable_math=True):
                y_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(hq != hkv))
                dq_ref, dk_ref, dv_ref = torch.autograd.grad(y_ref, (q, k, v), do)
            for actual, ref in ((y, y_ref), (dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
                a = actual.detach().float().cpu().numpy()
                r = ref.detach().float().cpu().numpy()
                rel = np.linalg.norm(a - r) / (np.linalg.norm(r) + 1e-6)
                self.assertLess(rel, 0.02)

            # Also verify standard .backward() populates leaf .grad cleanly
            q2 = q_leaf.detach().clone().requires_grad_(True)
            k2 = k_leaf.detach().clone().requires_grad_(True)
            v2 = v_leaf.detach().clone().requires_grad_(True)
            y2 = F.scaled_dot_product_attention(
                q2.transpose(1, 2), k2.transpose(1, 2), v2.transpose(1, 2),
                is_causal=True, enable_gqa=(hq != hkv),
            )
            y2.backward(do)
            self.assertIsNotNone(q2.grad)
            self.assertIsNotNone(k2.grad)
            self.assertIsNotNone(v2.grad)
            self.assertTrue(np.allclose(
                q2.grad.float().cpu().numpy(),
                dq.transpose(1, 2).detach().float().cpu().numpy(),
                atol=1e-2, rtol=1e-2,
            ))


class TestPaddedCausalMaskRewrite(unittest.TestCase):
    def setUp(self):
        if not _cuda_ready():
            self.skipTest("CUDA is required")

    def test_padded_causal_predicate_and_sdpa_parity(self):
        lq, lk = 64, 96
        q = torch.randn((1, 8, lq, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, 4, lk, 128), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, 4, lk, 128), dtype=torch.bfloat16, device="cuda")

        mask = torch.zeros((1, 1, lq, lk), dtype=torch.bool, device="cuda")
        mask[:, :, :, :lq] = torch.tril(torch.ones((lq, lq), dtype=torch.bool, device="cuda"))
        self.assertTrue(padded_causal_mask_rewrite(q, k, mask, False))

        # Flipping one tail bit must decline rewrite
        bad_tail = mask.clone()
        bad_tail[0, 0, 0, lq] = True
        self.assertFalse(padded_causal_mask_rewrite(q, k, bad_tail, False))

        # Flipping one prefix bit must decline rewrite
        bad_prefix = mask.clone()
        bad_prefix[0, 0, 0, 1] = True
        self.assertFalse(padded_causal_mask_rewrite(q, k, bad_prefix, False))

        # Verify SDPA with repeat_kv + padded causal mask matches explicit causal prefix
        k_rep = k[:, :, None, :, :].expand(1, 4, 2, lk, 128).reshape(1, 8, lk, 128)
        v_rep = v[:, :, None, :, :].expand(1, 4, 2, lk, 128).reshape(1, 8, lk, 128)
        with torch.no_grad():
            out_padded = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask, is_causal=False)
            out_ref = F.scaled_dot_product_attention(
                q, k[:, :, :lq, :], v[:, :, :lq, :], is_causal=True, enable_gqa=True
            )
        diff = (out_padded.float() - out_ref.float()).abs().max().item()
        self.assertLess(diff, 1e-3)


class TestStepCaptureFastGuardsAndStatefulReplay(unittest.TestCase):
    def test_fast_module_bindings_guard_invalidation_and_benign_fallback(self):
        class Tiny(jt.Module):
            def __init__(self):
                super().__init__()
                self.w = jt.ones((4,), dtype="float32")
                self.layers = {"a": jt.nn.Linear(4, 4)}

            def execute(self, x):
                return self.layers["a"](x) + self.w

        m = Tiny()
        m.eval()
        bindings = _ModuleBindings(m)
        fast_valid = step_capture._make_fast_module_bindings_guard(bindings)
        self.assertTrue(fast_valid())

        # Benign non-Var/non-Module attribute triggers exact fallback and stays valid
        m.debug_label = "benign"
        self.assertTrue(fast_valid())

        # Training mode toggle invalidates
        m.train()
        self.assertFalse(fast_valid())
        m.eval()
        self.assertTrue(fast_valid())

        # Var attribute rebinding invalidates
        old_w = m.w
        m.w = jt.zeros((4,), dtype="float32")
        self.assertFalse(fast_valid())
        m.w = old_w
        self.assertTrue(fast_valid())

        # Container dict mutation invalidates
        old_layer = m.layers["a"]
        m.layers["a"] = jt.nn.Linear(4, 4)
        self.assertFalse(fast_valid())
        m.layers["a"] = old_layer
        self.assertTrue(fast_valid())

    def test_stateful_fast_replay_hits_with_dict_pending_input(self):
        if not _cuda_ready():
            self.skipTest("CUDA is required")

        state = jt.zeros((1,), dtype="int64").cuda()
        state.sync()

        def step(x, mask_dict=None):
            nonlocal state
            m = mask_dict["full_attention"]
            state.assign(state + 1)
            return x + m.cast("float32").sum()

        sc = jt.capture_step(step)
        x = jt.ones((1, 4), dtype="float32").cuda()
        x.sync()

        hits = [0]
        orig_fast = _core._try_fast_cuda_step_replay

        def spy(*a):
            res = orig_fast(*a)
            if res is not None:
                hits[0] += 1
            return res

        _core._try_fast_cuda_step_replay = spy
        try:
            with jt.no_grad():
                results = []
                for _ in range(8):
                    # Pending mask depending on `state` inside a dict kwarg (mirrors Transformers StaticCache)
                    mask = (jt.arange(16, dtype="int64").cuda() <= state).reshape(1, 1, 1, 16)
                    out = sc(x, mask_dict={"full_attention": mask})
                    results.append(float(out[0, 0].item()))
        finally:
            _core._try_fast_cuda_step_replay = orig_fast

        self.assertEqual(results, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        self.assertGreaterEqual(hits[0], 3)


if __name__ == "__main__":
    unittest.main()


def test_exact_causal_cache_hits_across_distinct_slice_views_and_invalidates():
    """Distinct slice views of the same base mask share the cache key and invalidate on write."""
    import jittor.nn.functional.attention as jt_attn

    jt_attn._EXACT_CAUSAL = (None, False)
    jt_attn._EXACT_PADDED_CAUSAL = (None, False)
    base_sq = torch.tril(torch.ones((1, 1, 8, 8), dtype=torch.bool, device="cuda"))
    v1 = base_sq[:, :, :, :8]
    v2 = base_sq[:, :, :, :8]
    assert v1._is_view() and v2._is_view()
    assert v1._saved_storage_version()[0] != v2._saved_storage_version()[0]
    assert jt_attn._exactly_causal(v1, 8, 8, 1) is True
    cached_key_1 = jt_attn._EXACT_CAUSAL[0]
    # Second distinct view must hit the exact cached key without re-evaluating.
    orig_make = jt_attn._make_on_device
    called = [0]
    def _spy(*a, **kw):
        called[0] += 1
        return orig_make(*a, **kw)
    jt_attn._make_on_device = _spy
    try:
        assert jt_attn._exactly_causal(v2, 8, 8, 1) is True
        assert called[0] == 0
        assert jt_attn._EXACT_CAUSAL[0] == cached_key_1
        # Mutating the base storage must invalidate the cached verdict.
        base_sq.fill_(True)
        v3 = base_sq[:, :, :, :8]
        assert jt_attn._exactly_causal(v3, 8, 8, 1) is False
        assert called[0] == 1
    finally:
        jt_attn._make_on_device = orig_make

    # Padded causal cache must behave identically across views and mutations.
    base_pad = torch.zeros((1, 1, 8, 16), dtype=torch.bool, device="cuda")
    base_pad[:, :, :, :8] = torch.tril(torch.ones((8, 8), dtype=torch.bool, device="cuda"))
    p1 = base_pad[:, :, :, :16]
    p2 = base_pad[:, :, :, :16]
    assert jt_attn._exactly_padded_causal(p1, 8, 16, 1) is True
    called[0] = 0
    jt_attn._make_on_device = _spy
    try:
        assert jt_attn._exactly_padded_causal(p2, 8, 16, 1) is True
        assert called[0] == 0
        base_pad[:, :, :, 8:] = True
        p3 = base_pad[:, :, :, :16]
        assert jt_attn._exactly_padded_causal(p3, 8, 16, 1) is False
        assert called[0] == 1
    finally:
        jt_attn._make_on_device = orig_make


def test_collect_pending_inputs_handles_cycles_and_deduplicates():
    """P2-2: cyclic containers must not recurse infinitely and duplicate Vars deduplicate."""
    from jittor._runtime.step_capture import _collect_pending_inputs

    v = jt.ones((4,)) + 1.0
    cyc = [v]
    cyc.append(cyc)
    d = {"x": v, "list": cyc}
    d["self"] = d
    pending = _collect_pending_inputs((cyc, v), {"d": d})
    assert pending is not None and len(pending) == 1
    assert pending[0].var_ptr == v.var_ptr


def test_torch_diff_prepend_uses_pure_ops_under_step_capture():
    """P1-6: torch.diff(..., prepend=...) avoids setitem so guarded predicates succeed."""
    pos = torch.arange(16, device="cuda").unsqueeze(0)
    expected = torch.ones((1, 16), device="cuda", dtype=pos.dtype)

    def fn(p):
        first = p[:, :1] - 1
        d = torch.diff(p, prepend=first, dim=-1)
        return (d != 1).cumsum(-1)

    cap = jt.capture_step(fn)
    out = cap(pos)
    assert int(out.abs().sum().item()) == 0
    out2 = cap(pos)
    assert int(out2.abs().sum().item()) == 0
    # Non-trivial packed positions still compute exact diffs.
    packed = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 0]], device="cuda")
    first_p = packed[:, :1] - 1
    diff_p = torch.diff(packed, prepend=first_p, dim=-1)
    assert diff_p.cpu().tolist() == [[1, 1, 1, -2, 1, 1, 1, -3]]
