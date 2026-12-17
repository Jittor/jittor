"""CUDA inference scratch lifetimes across warmup, capture and fallback."""

import numpy as np
import pytest

import jittor as jt
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_winograd_filter_transform_is_temporary():
    from jittor.backends.cuda.kernels.nn.winograd_conv2d_cuda import _transform_filter_u

    with torch.no_grad():
        weights = [torch.ones((256, 3, 3, 256), device="cuda", dtype=torch.float16)
                   for _ in range(4)]
        jt.sync_all(True)
        before = torch.cuda.memory_allocated()
        for weight in weights:
            transformed = _transform_filter_u(weight)
            jt.sync([transformed])
            del transformed
        jt.sync_all(True)
        # A single 36-plane transform takes 4.5 MiB. Keeping the weights
        # alive must not retain even one of these buffers.
        assert torch.cuda.memory_allocated() - before < 4 << 20


class _GatedMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(128, 256, bias=False)
        self.up_proj = torch.nn.Linear(128, 256, bias=False)
        self.down_proj = torch.nn.Linear(256, 128, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_refused_capture_releases_only_speculative_gated_packs(monkeypatch):
    from jittor._runtime import step_capture
    from jittor.backends.cuda.kernels.cublas import gated_pack, lt_linear_cuda as lt

    layers = torch.nn.ModuleList([_GatedMLP() for _ in range(4)]).cuda().half().eval()
    x = torch.randn((32, 128), device="cuda", dtype=torch.float16)
    pairs = [(layer.gate_proj.weight, layer.up_proj.weight) for layer in layers]
    keys = [(id(g), id(u)) for g, u in pairs]
    size = 2 * 128 * 256 * 2
    previous_limit = lt._GATED_MAX_PACK_BYTES
    seen = []

    def step(value):
        for layer in layers:
            value = value + layer(value)
        if step_capture.tracing():
            seen.append(lt._GATED_PACKED_BYTES)
            step_capture.refuse("test fallback")
        return value

    with torch.no_grad():
        jt.sync_all(True)
        lt.prepack_gated_mlp_weights(pairs[:1])
        existing = lt._GATED_WEIGHT_CACHE[keys[0]]
        baseline = lt._GATED_PACKED_BYTES
        monkeypatch.setattr(gated_pack, "_CAPTURE_PACK_BYTES", baseline + size)
        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        reference = compiled(x).cpu().float().numpy()
        result = compiled(x)
        jt.sync_all(True)
        assert compiled.refused
        assert seen == [baseline + size]
        assert lt._GATED_WEIGHT_CACHE[keys[0]] is existing
        assert all(key not in lt._GATED_WEIGHT_CACHE for key in keys[1:])
        np.testing.assert_allclose(result.cpu().float().numpy(), reference, atol=0.01, rtol=0.01)
        result = compiled(x)
        jt.sync_all(True)
        assert lt._GATED_PACKED_BYTES <= baseline + size
        assert lt._GATED_MAX_PACK_BYTES == previous_limit
        np.testing.assert_allclose(result.cpu().float().numpy(), reference, atol=0.01, rtol=0.01)


def test_empty_cache_releases_packed_weights_while_parameters_are_live(monkeypatch):
    from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

    layer = _GatedMLP().cuda().half().eval()
    gate, up = layer.gate_proj.weight, layer.up_proj.weight
    with torch.no_grad():
        jt.sync_all(True)
        torch.cuda.empty_cache()
        lt.prepack_gated_mlp_weights([(gate, up)])
        assert lt._lookup_packed_gate_up(gate, up) is not None
        torch.cuda.empty_cache()
        assert not lt._GATED_PACKED_BYTES
        assert lt._lookup_packed_gate_up(gate, up) is None
        monkeypatch.setattr(lt, "_GATED_MIN_FREE_BYTES", 0)
        size = (gate.numel() + up.numel()) * 2
        monkeypatch.setattr(lt, "_cuda_free_bytes", lambda: 4 * size)
        assert lt._lookup_or_pack_gate_up_eager(gate, up) is None
        torch.cuda.empty_cache()
        monkeypatch.setattr(lt, "_cuda_free_bytes", lambda: 16 * size)
        assert lt._lookup_or_pack_gate_up_eager(gate, up) is not None
        torch.cuda.empty_cache()
