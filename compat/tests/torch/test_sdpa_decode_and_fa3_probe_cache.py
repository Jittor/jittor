"""Single-token CUDA dispatch and live Hopper eligibility probes."""

from types import SimpleNamespace

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F


@pytest.fixture
def decode():
    if not torch.cuda.is_available() or not jt.compiler.is_cuda:
        pytest.skip("requires NVIDIA CUDA")
    from jittor.backends.cuda.kernels.nn.sdpa_decode_cuda import _sdpa_decode_cuda

    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, auto_flush_ops=0, backend_fallback="error"):
        yield _sdpa_decode_cuda


def _assert_decode(actual, expected):
    assert actual is not None and actual._producer_name() == "sdpa_decode"
    assert actual.dtype == expected.dtype
    assert actual.sync().location() == "device"
    np.testing.assert_array_equal(actual.float32().numpy(), expected.float32().numpy())


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("heads", [2, 4])
def test_decode_masks_and_gqa(decode, dtype, heads):
    with torch.no_grad():
        dt = getattr(torch, dtype)
        q = torch.randn(2, 4, 1, 64, device="cuda", dtype=dt)
        k, v = [torch.randn(2, heads, 37, 64, device="cuda", dtype=dt).sync()
                for _ in range(2)]
        for shape, kind in [
            (None, None), ((37,), torch.bool), ((1, 37), torch.float32),
            ((4, 1, 37), torch.float16), ((2, 1, 1, 37), torch.bfloat16),
            ((1, 4, 1, 1), torch.float32),
        ]:
            mask = None
            if shape:
                raw = torch.randn(shape, device="cuda")
                mask = (raw > 0) if kind == torch.bool else raw.to(kind)
            args = () if mask is None else (mask,)
            expected = jt.core.ops.sdpa_decode(q, k, v, *args, 0.25)
            for call in (decode, F.scaled_dot_product_attention):
                actual = call(q, k, v, attn_mask=mask, scale=0.25, enable_gqa=heads == 2)
                _assert_decode(actual, expected)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_decode_unwraps_repeated_heads(decode, dtype):
    with torch.no_grad():
        dt = getattr(torch, dtype)
        q = torch.randn(1, 4, 1, 64, device="cuda", dtype=dt)
        k, v = [torch.randn(1, 2, 67, 64, device="cuda", dtype=dt).sync()
                for _ in range(2)]
        for call in (decode, F.scaled_dot_product_attention):
            for pending in (False, True):
                # A ready tensor can be reshaped eagerly, losing the repeat
                # graph. Pending projections must still pass compact KV to CUDA.
                keys, values = (k + 1, v + 1) if pending else (k, v)
                expected = jt.core.ops.sdpa_decode(q, keys, values, 0.0)
                kr, vr = [x[:, :, None, :, :].expand(1, 2, 2, 67, 64).reshape(1, 4, 67, 64)
                          for x in (keys, values)]
                out = call(q, kr, vr)
                if pending:
                    assert out._input(1).shape[1] == out._input(2).shape[1] == 2
                _assert_decode(out, expected)


def test_decode_uses_native_dtype_membership(decode):
    from jittor.backends.cuda.kernels.nn import sdpa_decode_cuda as kernel

    with torch.no_grad():
        for name in ("float32", "bfloat16", "float16"):
            q = torch.ones(1, 1, 1, 64, device="cuda", dtype=getattr(torch, name))
            mask = torch.ones(1, device="cuda", dtype=torch.bool)
            assert decode(q, q, q, mask) is not None
            assert kernel._NATIVE_DTYPE(q) in kernel._ALLOWED_DTYPES_SET
            assert kernel._NATIVE_DTYPE(mask) in kernel._ALLOWED_MASK_DTYPES_SET
        assert all(isinstance(dt, jt.core.NanoString) for dt in kernel._ALLOWED_MASK_DTYPES_SET)


def test_decode_declines_invalid_inputs(decode):
    q = torch.randn(1, 4, 1, 64, device="cuda")
    k = torch.randn(1, 4, 17, 64, device="cuda")
    with torch.enable_grad():
        assert decode(q, k, k) is None
    with torch.no_grad():
        assert decode(k, k, k) is None
        assert decode(q, k, k, is_causal=True) is None
        assert decode(q, k, k, scale=0.0) is None
        assert decode(q, k, k, dropout_p=0.1) is None
        assert decode(q, k.half(), k) is None
        assert decode(q, k, k.half()) is None
        assert decode(q.double(), k.double(), k.double()) is None
        assert decode(q, k, q) is None
        assert decode(q, k[:, :2], k[:, :2]) is None
        assert decode(q, k[:, :3], k[:, :3], enable_gqa=True) is None
        wide = torch.randn(1, 4, 1, 257, device="cuda")
        assert decode(wide, wide, wide) is None
        for shape in [(), (16,), (2, 17), (3, 1, 17), (2, 1, 1, 17), (1, 1, 1, 1, 17)]:
            assert decode(q, k, k, torch.ones(shape, device="cuda")) is None
        for kind in (torch.int32, torch.float64):
            assert decode(q, k, k, torch.ones(17, device="cuda", dtype=kind)) is None
        _assert_decode(decode(q, q, q, is_causal=True), jt.core.ops.sdpa_decode(q, q, q, 0.0))


def test_fa3_live_flags_and_cached_architectures(monkeypatch):
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    monkeypatch.delenv("JITTOR_FLASH_ATTN_FA3", raising=False)
    monkeypatch.setattr(fa3, "_STATE", {"lib": object()})
    monkeypatch.setattr(fa3, "_SM90_PROBE", None)
    flags = SimpleNamespace(use_cuda=1, cuda_archs=["90", 90])
    monkeypatch.setattr(fa3, "jt", SimpleNamespace(flags=flags))
    assert fa3._is_sm90_only()
    first = fa3._SM90_PROBE
    assert fa3.ensure_loaded() and fa3._SM90_PROBE is first
    flags.use_cuda = 0
    assert not fa3.ensure_loaded()
    flags.use_cuda = 1
    flags.cuda_archs[1] = 89
    assert not fa3._is_sm90_only()
    second = fa3._SM90_PROBE
    assert not fa3.ensure_loaded() and fa3._SM90_PROBE is second
    flags.cuda_archs = []
    assert not fa3.ensure_loaded()
    flags.cuda_archs = [90]
    assert fa3.ensure_loaded()
    fa3.jt.flags = SimpleNamespace(use_cuda=1, cuda_archs=[89])
    assert not fa3.ensure_loaded()
    monkeypatch.setattr(fa3, "jt", SimpleNamespace(flags=flags))
    assert fa3.ensure_loaded()
    monkeypatch.setattr(fa3, "_STATE", {})
    monkeypatch.delenv("JITTOR_FLASH_ATTN_JITTOR_SRC", raising=False)
    assert not fa3.ensure_loaded()


def test_fa3_environment_cache_and_late_source(monkeypatch, tmp_path):
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    flags = SimpleNamespace(use_cuda=1, cuda_archs=[90])
    monkeypatch.setattr(fa3, "jt", SimpleNamespace(flags=flags))
    monkeypatch.setattr(fa3, "_STATE", {})
    monkeypatch.setattr(fa3, "_SM90_PROBE", None)
    key = "JITTOR_FLASH_ATTN_FA3"
    monkeypatch.delenv("JITTOR_FLASH_ATTN_JITTOR_SRC", raising=False)
    monkeypatch.delenv(key, raising=False)
    assert not fa3.ensure_loaded()
    for raw in ("0", " fALse ", "NO", " Off "):
        monkeypatch.setenv(key, raw)
        assert fa3._disabled_by_env()
        hits = fa3._fa3_disabled.cache_info().hits
        assert not fa3.ensure_loaded()
        assert fa3._fa3_disabled.cache_info().hits == hits + 1
    monkeypatch.setenv(key, "yes")
    assert not fa3._disabled_by_env()
    assert not fa3.ensure_loaded()
    for name in ["hopper/flash.h", "csrc/cutlass/include/cutlass/cutlass.h",
                 *("hopper/instantiations/" + f for f in fa3._INSTANTIATIONS)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    builds = []
    monkeypatch.setattr(fa3, "_build_or_load", lambda root: builds.append(root) or object())
    monkeypatch.setenv("JITTOR_FLASH_ATTN_JITTOR_SRC", str(tmp_path))
    assert fa3.ensure_loaded()
    monkeypatch.setenv(key, "off")
    assert not fa3.ensure_loaded()
    monkeypatch.delenv(key)
    assert fa3.ensure_loaded()
    assert builds == [tmp_path.resolve()]
