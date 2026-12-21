"""Regression and edge-case tests for Wave 5 PR-1: Triton, Hopper FA3, and CUDA op acceleration."""

import importlib.machinery
import importlib.util
import math
import os
import sys

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import select_kernel
import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_CUDA = torch.cuda.is_available()
_HAS_NVIDIA_CUDA = _HAS_CUDA and bool(getattr(jt.compiler, "is_cuda", False))
_HAS_CUDA_OR_ROCM = _HAS_CUDA and (
    _HAS_NVIDIA_CUDA or bool(getattr(jt.compiler, "has_rocm", False))
)
try:
    _triton_spec = importlib.util.find_spec("triton")
    _triton_paths = getattr(_triton_spec, "submodule_search_locations", None)
    _HAS_TRITON = bool(
        _triton_paths
        and getattr(_triton_spec, "loader", None) is not None
        and not getattr(sys.modules.get("triton"), "__triton_shim__", False)
        and not getattr(sys.modules.get("triton"), "__jittor_triton_shim__", False)
        and importlib.machinery.PathFinder.find_spec("triton.compiler", _triton_paths) is not None
    )
except (ImportError, ValueError):
    _HAS_TRITON = False


# =============================================================================
# 1. Triton TTIR analyzer & hot graph-node launch cache
# =============================================================================


def test_ttir_analyzer_pure_inline_asm_and_reduce_scan_and_escapes():
    """TTIR parser accepts pure inline asm + reduce/scan and rejects unsafe/tainted forms."""
    from jittor.compat.triton import backend as tb

    # Pure elementwise_inline_asm with quoted braces and non-pointer operands
    ttir_pure_asm = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32) {
    %v = tt.load %x : !tt.ptr<f32>
    %r = tt.elementwise_inline_asm "{ mov.f32 $0, $1; // \"brace } inside str\" }" {constraints = "=f,f", packed_element = 1 : i32, pure = true} %v : f32 -> f32
    tt.store %y, %r : !tt.ptr<f32>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_pure_asm, 3) == frozenset({1})

    # Impure inline asm must be rejected (even if string contains "pure = true")
    ttir_impure_asm = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %v = tt.load %x : !tt.ptr<f32>
    %r = tt.elementwise_inline_asm "{ /* pure = true */ mov.f32 $0, $1; }" {constraints = "=f,f", packed_element = 1 : i32, pure = false} %v : f32 -> f32
    tt.store %y, %r : !tt.ptr<f32>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_impure_asm, 2) is None

    # Pure inline asm given a pointer operand must be rejected
    ttir_ptr_asm = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %r = tt.elementwise_inline_asm "mov.b64 $0, $1;" {constraints = "=l,l", packed_element = 1 : i32, pure = true} %x : !tt.ptr<f32> -> i64
    tt.store %y, %r : !tt.ptr<i64>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_ptr_asm, 2) is None

    # Void generic-syntax inline asm must be rejected (never silently ignored)
    ttir_void_quoted_asm = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %v = tt.load %x : !tt.ptr<f32>
    "tt.elementwise_inline_asm"(%v) <{asm_string = "trap;", constraints = "f", packed_element = 1 : i32, pure = false}> : (f32) -> ()
    tt.store %y, %v : !tt.ptr<f32>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_void_quoted_asm, 2) is None

    # Generic-form tt.reduce and tt.scan regions with combiner blocks
    ttir_reduce_scan = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %v = tt.load %x : !tt.ptr<f32>
    %s = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.addf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<128xf32>) -> f32
    %p = "tt.scan"(%v) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: f32, %b0: f32):
      %c0 = arith.addf %a0, %b0 : f32
      tt.scan.return %c0 : f32
    }) : (tensor<128xf32>) -> tensor<128xf32>
    tt.store %y, %s : !tt.ptr<f32>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_reduce_scan, 2) == frozenset({1})

    # tt.reduce receiving a tainted pointer must be rejected
    ttir_reduce_ptr = r'''
module {
  tt.func public @k(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>):
      tt.reduce.return %a : !tt.ptr<f32>
    }) : (tensor<128x!tt.ptr<f32>>) -> !tt.ptr<f32>
    tt.return
  }
}
'''
    assert tb._analyze_ttir_written_params(ttir_reduce_ptr, 2) is None


@pytest.mark.skipif(not (_HAS_NVIDIA_CUDA and _HAS_TRITON), reason="requires NVIDIA CUDA (PTX) and Triton")
def test_triton_reduce_scan_pure_asm_and_hot_graph_cache(monkeypatch):
    """Real @triton.jit kernels with tl.sum/tl.cumsum/pure inline asm hit hot graph cache safely."""
    import triton
    import triton.language as tl
    from jittor.compat.triton import backend as tb

    monkeypatch.setenv("JITTOR_TRITON_GRAPH_NODE", "1")
    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "0")
    monkeypatch.setattr(tb, "GUARD_ENABLE", False)

    @triton.jit
    def _reduce_scan_kernel(x_ptr, sum_ptr, scan_ptr, scale, N, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # Pure inline asm elementwise op (doubling via add.f32)
        doubled = tl.inline_asm_elementwise(
            asm="add.f32 $0, $1, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        total = tl.sum(doubled, axis=0) * scale
        scanned = tl.cumsum(x, axis=0)
        tl.store(sum_ptr, total)
        tl.store(scan_ptr + offs, scanned, mask=mask)

    with torch.no_grad():
        x1 = torch.linspace(1.0, 16.0, 16, device="cuda", dtype=torch.float32)
        sum1 = torch.empty((1,), device="cuda", dtype=torch.float32)
        scan1 = torch.empty((16,), device="cuda", dtype=torch.float32)
        _reduce_scan_kernel[(1,)](x1, sum1, scan1, 0.5, 16, BLOCK=32)

        assert hasattr(_reduce_scan_kernel, "_jt_hot_graph_cache")
        cache = _reduce_scan_kernel._jt_hot_graph_cache
        assert len(cache) >= 1
        np.testing.assert_allclose(sum1.cpu().numpy(), [float(x1.sum().cpu().item())], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(scan1.cpu().numpy(), np.cumsum(x1.cpu().numpy()), rtol=1e-5, atol=1e-5)

        # Second call with new buffers + different scalar value hits hot graph cache directly
        x2 = torch.linspace(2.0, 32.0, 16, device="cuda", dtype=torch.float32)
        sum2 = torch.empty((1,), device="cuda", dtype=torch.float32)
        scan2 = torch.empty((16,), device="cuda", dtype=torch.float32)
        _reduce_scan_kernel[(1,)](x2, sum2, scan2, 0.25, 16, BLOCK=32)
        np.testing.assert_allclose(sum2.cpu().numpy(), [0.5 * float(x2.sum().cpu().item())], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(scan2.cpu().numpy(), np.cumsum(x2.cpu().numpy()), rtol=1e-5, atol=1e-5)

        # Hot cache must invalidate cleanly when _COMPILE_CACHE is cleared
        saved_cache = dict(tb._COMPILE_CACHE)
        try:
            tb._COMPILE_CACHE.clear()
            assert tb._try_hot_graph_node_launch(
                _reduce_scan_kernel, (x2, sum2, scan2, 0.25, 16), {"BLOCK": 32}, (1,)
            ) is False
        finally:
            tb._COMPILE_CACHE.update(saved_cache)

        # Hot cache must miss when env disables graph node or enables debug
        with monkeypatch.context() as mp:
            mp.setenv("JITTOR_TRITON_GRAPH_NODE", "0")
            assert tb._try_hot_graph_node_launch(
                _reduce_scan_kernel, (x2, sum2, scan2, 0.25, 16), {"BLOCK": 32}, (1,)
            ) is False
        with monkeypatch.context() as mp:
            mp.setenv("JT_TRITON_DEBUG", "0")
            assert tb._try_hot_graph_node_launch(
                _reduce_scan_kernel, (x2, sum2, scan2, 0.25, 16), {"BLOCK": 32}, (1,)
            ) is False


@pytest.mark.skipif(not (_HAS_CUDA_OR_ROCM and _HAS_TRITON), reason="requires CUDA or ROCm and real Triton")
def test_triton_hot_cache_scalar_width_and_constexpr_type_safety(monkeypatch):
    """Hot cache never truncates i64->i32, confuses bool/int constexpr, or crashes on None->Var."""
    import triton
    import triton.language as tl
    from jittor.compat.triton import backend as tb

    monkeypatch.setenv("JITTOR_TRITON_GRAPH_NODE", "1")
    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "0")
    monkeypatch.setattr(tb, "GUARD_ENABLE", False)

    @triton.jit
    def _width_and_opt_kernel(out_ptr, opt_ptr, val, MODE: tl.constexpr):
        v = val.to(tl.int64)
        if opt_ptr is not None:
            v = v + tl.load(opt_ptr).to(tl.int64)
        if MODE is True:
            v = v + 100
        elif MODE == 1:
            v = v + 1
        tl.store(out_ptr, v)

    with torch.no_grad():
        out = torch.empty((1,), device="cuda", dtype=torch.int64)
        # 1. First launch: i32 scalar, opt_ptr=None, MODE=1 (int)
        _width_and_opt_kernel[(1,)](out, None, 42, MODE=1)
        assert int(out.cpu().item()) == 43

        # 2. Pass int64 scalar (> 2**31 - 1): MUST NOT truncate to i32!
        big_val = (1 << 35) + 7
        _width_and_opt_kernel[(1,)](out, None, big_val, MODE=1)
        assert int(out.cpu().item()) == big_val + 1

        # 3. Pass MODE=True (bool) where MODE=1 (int) was cached: MUST distinguish bool vs int!
        _width_and_opt_kernel[(1,)](out, None, 42, MODE=True)
        assert int(out.cpu().item()) == 142

        # 4. Pass jt.Var where opt_ptr=None was cached: MUST NOT evaluate Var != None!
        extra = torch.tensor([5], device="cuda", dtype=torch.int64)
        _width_and_opt_kernel[(1,)](out, extra, 42, MODE=1)
        assert int(out.cpu().item()) == 48

        # 5. Passing a view as written output must miss hot cache cleanly and still succeed
        big_out = torch.zeros((8,), device="cuda", dtype=torch.int64)
        out_view = big_out[2:3]
        assert out_view._has_view_provenance()
        assert tb._try_hot_graph_node_launch(
            _width_and_opt_kernel, (out_view, None, 42), {"MODE": 1}, (1,)
        ) is False


@pytest.mark.skipif(not (_HAS_CUDA_OR_ROCM and _HAS_TRITON), reason="requires CUDA or ROCm and real Triton")
def test_triton_callable_grid_constexpr_and_hot_cache(monkeypatch):
    """Callable grid matches upstream Triton constexpr specialization and skips hot-cache recording."""
    import triton
    import triton.language as tl
    from jittor.compat.triton import backend as tb

    monkeypatch.setenv("JITTOR_TRITON_GRAPH_NODE", "1")
    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "0")
    monkeypatch.setattr(tb, "GUARD_ENABLE", False)

    @triton.jit
    def _probe(y_ptr, x_val, C: tl.constexpr):
        tl.store(y_ptr, x_val + C)

    def _const_mutating_grid(meta):
        meta["C"] = 9
        return (1,)

    def _runtime_mutating_grid(meta):
        meta["x_val"] = 100
        return (1,)

    with torch.no_grad():
        y = torch.empty((1,), device="cuda", dtype=torch.int32)
        # Upstream Triton specializes constexpr C=1 before calling grid(meta)
        _probe[_const_mutating_grid](y, 3, C=1)
        assert int(y.cpu().item()) == 4
        assert not getattr(_probe, "_jt_hot_graph_cache", None)

        # Runtime operand update in grid(meta) takes effect and still skips hot-cache recording
        _probe[_runtime_mutating_grid](y, 3, C=1)
        assert int(y.cpu().item()) == 101
        assert not getattr(_probe, "_jt_hot_graph_cache", None)

        # Static-grid launch uses original runtime arg and records a hot-cache plan
        _probe[(1,)](y, 3, C=1)
        assert int(y.cpu().item()) == 4
        assert bool(getattr(_probe, "_jt_hot_graph_cache", None))

        # Implicit-None arguments are also specialized as compile-time constants in Triton
        @triton.jit
        def _optional_probe(dst_ptr, v):
            tl.store(dst_ptr, 10 if v is None else 20 + v)

        def _none_mutating_grid(meta):
            meta["v"] = 7
            return (1,)

        _optional_probe[_none_mutating_grid](y, None)
        assert int(y.cpu().item()) == 10
        assert not getattr(_optional_probe, "_jt_hot_graph_cache", None)

        # Verify the eager _run path preserves implicit-None and explicit constexpr identically
        monkeypatch.setenv("JITTOR_TRITON_GRAPH_NODE", "0")
        _optional_probe[_none_mutating_grid](y, None)
        assert int(y.cpu().item()) == 10
        _probe[_const_mutating_grid](y, 3, C=1)
        assert int(y.cpu().item()) == 4


# =============================================================================
# 2. Hopper FA3 graceful fallback, view peeling, and short_attention SM90 guard
# =============================================================================


def test_hopper_fa3_non_sm90_and_cpu_graceful_fallback(monkeypatch):
    """Hopper FA3 declines cleanly on non-SM90 (e.g. RTX 4090 SM 89) and CPU-only builds."""
    from types import SimpleNamespace
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    # Clear cached lib state cleanly via monkeypatch
    monkeypatch.setattr(fa3, "_STATE", {})

    # CPU-only check
    with monkeypatch.context() as mp:
        mp.setattr(fa3, "jt", SimpleNamespace(flags=SimpleNamespace(use_cuda=0, cuda_archs=[])))
        assert fa3._is_sm90_only() is False
        assert fa3.ensure_loaded() is False

    # SM89 (Ada / RTX 4090) check
    with monkeypatch.context() as mp:
        mp.setattr(fa3, "jt", SimpleNamespace(flags=SimpleNamespace(use_cuda=1, cuda_archs=[89])))
        assert fa3._is_sm90_only() is False
        assert fa3.ensure_loaded() is False

    # Pure SM90 detection + env disable switch
    with monkeypatch.context() as mp:
        mp.setattr(fa3, "jt", SimpleNamespace(flags=SimpleNamespace(use_cuda=1, cuda_archs=[90])))
        assert fa3._is_sm90_only() is True
        mp.setenv("JITTOR_FLASH_ATTN_FA3", "0")
        assert fa3._disabled_by_env() is True
        assert fa3.ensure_loaded() is False

    # Heterogeneous SM89+SM90 must NOT claim SM90-only
    with monkeypatch.context() as mp:
        mp.setattr(fa3, "jt", SimpleNamespace(flags=SimpleNamespace(use_cuda=1, cuda_archs=[89, 90])))
        assert fa3._is_sm90_only() is False

    # can_run_inference boundary checks
    assert fa3.can_run_inference("bfloat16", 64, 8, 2) is True
    assert fa3.can_run_inference("float16", 128, 8, 8) is True
    assert fa3.can_run_inference("float32", 64, 8, 8) is False
    assert fa3.can_run_inference("float16", 192, 8, 8) is False
    assert fa3.can_run_inference("float16", 60, 8, 8) is False
    assert fa3.can_run_inference("float16", 64, 7, 2) is False
    assert fa3.can_run_inference("float16", 64, 8, 8, dropout_p=0.1) is False
    assert fa3.can_run_inference("float16", 64, 8, 8, softcap=1.0) is False
    assert fa3.can_run_inference("float16", 64, 8, 8, return_attn_probs=True) is False


def test_hopper_fa3_ensure_loaded_does_not_cache_missing_root(monkeypatch, tmp_path):
    """A rootless source-lookup miss must not permanently block a later explicit valid root."""
    from types import SimpleNamespace
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    monkeypatch.setattr(fa3, "_STATE", {})
    monkeypatch.setattr(fa3, "jt", SimpleNamespace(flags=SimpleNamespace(use_cuda=1, cuda_archs=[90])))
    monkeypatch.delenv("JITTOR_FLASH_ATTN_JITTOR_SRC", raising=False)
    monkeypatch.delenv("JITTOR_FLASH_ATTN_FA3", raising=False)

    # First rootless lookup with no env var returns False without caching a permanent miss
    assert fa3.ensure_loaded() is False

    # Create a minimal valid source-root directory structure
    hopper_inst = tmp_path / "hopper" / "instantiations"
    hopper_inst.mkdir(parents=True)
    (tmp_path / "hopper" / "flash.h").write_text("// stub\n", encoding="utf-8")
    for name in fa3._INSTANTIATIONS:
        (hopper_inst / name).write_text("// stub\n", encoding="utf-8")
    cutlass_inc = tmp_path / "csrc" / "cutlass" / "include" / "cutlass"
    cutlass_inc.mkdir(parents=True)
    (cutlass_inc / "cutlass.h").write_text("// stub\n", encoding="utf-8")

    build_calls = []
    sentinel = object()
    monkeypatch.setattr(fa3, "_build_or_load", lambda root: (build_calls.append(root), sentinel)[1])

    assert fa3.ensure_loaded(root=tmp_path) is True
    assert build_calls == [tmp_path.resolve()]
    # Repeat calls (with explicit root or root=None from SDPA) hit cache without rebuilding
    assert fa3.ensure_loaded(root=tmp_path) is True
    assert fa3.ensure_loaded() is True
    assert len(build_calls) == 1


def test_hopper_fa3_declines_cpu_operands_even_when_loaded(monkeypatch):
    """FA3 graph entrypoints must verify CUDA placement and decline CPU operands without calling jt.code."""
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    monkeypatch.setattr(fa3, "ensure_loaded", lambda root=None: True)

    def _forbid_code(*args, **kwargs):
        raise AssertionError("jt.code must not be called for CPU operands")

    monkeypatch.setattr(fa3.jt, "code", _forbid_code)

    q_cpu = torch.randn((2, 8, 4, 64), device="cpu", dtype=torch.float16)
    k_cpu = torch.randn((2, 8, 4, 64), device="cpu", dtype=torch.float16)
    v_cpu = torch.randn((2, 8, 4, 64), device="cpu", dtype=torch.float16)
    assert fa3.dense_fwd_graph(q_cpu, k_cpu, v_cpu, 0.125) is None

    q_sdpa_cpu = torch.randn((2, 4, 8, 64), device="cpu", dtype=torch.float16)
    assert fa3.sdpa_fwd_graph(q_sdpa_cpu, q_sdpa_cpu, q_sdpa_cpu, 0.125) is None

    qv_cpu = torch.randn((8, 4, 64), device="cpu", dtype=torch.float16)
    cu_cpu = torch.tensor([0, 4, 8], device="cpu", dtype=torch.int32)
    assert fa3.varlen_fwd_graph(qv_cpu, qv_cpu, qv_cpu, cu_cpu, cu_cpu, 4, 4, 0.125) is None

    if _HAS_CUDA:
        # Mixed device (CUDA Q/K/V with CPU cu_seqlens) must also decline cleanly
        qv_cu = qv_cpu.cuda()
        assert fa3.varlen_fwd_graph(qv_cu, qv_cu, qv_cu, cu_cpu, cu_cpu, 4, 4, 0.125) is None


def test_hopper_fa3_view_peeling_and_shape_guards(monkeypatch):
    """Audit _peel_4d_qkv_view, _peel_varlen_view, and shape/dtype guards across tricky layouts."""
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as fa3

    dev = "cuda" if _HAS_CUDA else "cpu"

    # 1. Contiguous BHSD & BSHD
    q_bhsd = torch.randn((2, 4, 8, 16), device=dev, dtype=torch.float16)
    p, m = fa3._peel_4d_qkv_view(q_bhsd, is_bshd=False)
    assert m == 0 and p is q_bhsd

    q_bshd = torch.randn((2, 8, 4, 16), device=dev, dtype=torch.float16)
    p, m = fa3._peel_4d_qkv_view(q_bshd, is_bshd=True)
    assert m == 1 and p is q_bshd

    # 2. Transposed BSHD -> BHSD peels zero-copy to mode 1
    q_t = q_bshd.transpose(1, 2)
    p, m = fa3._peel_4d_qkv_view(q_t, is_bshd=False)
    assert m == 1
    np.testing.assert_array_equal(p.cpu().numpy(), q_bshd.cpu().numpy())

    # 3. Genuine storage-backed fused QKV views (GQA) exercise exact optimized modes 2/3/4
    b, s, h, hk, d = 2, 6, 4, 2, 16
    c_tot = (h + 2 * hk) * d
    qkv = torch.randn((b, s, c_tot), device=dev, dtype=torch.float16)
    qkv.sync()
    q4 = torch.as_strided(qkv, (b, s, h, d), (s * c_tot, c_tot, d, 1), 0)
    k4 = torch.as_strided(qkv, (b, s, hk, d), (s * c_tot, c_tot, d, 1), h * d)
    v4 = torch.as_strided(qkv, (b, s, hk, d), (s * c_tot, c_tot, d, 1), (h + hk) * d)
    for t_view, exp_mode, offset_col, nh in (
        (q4, 2, 0, h),
        (k4, 3, h * d, hk),
        (v4, 4, (h + hk) * d, hk),
    ):
        # BSHD fused QKV peeling
        phys, mode = fa3._peel_4d_qkv_view(t_view, is_bshd=True)
        assert mode == exp_mode
        assert phys._saved_storage_version()[1] == qkv._saved_storage_version()[1]
        arr = phys.cpu().numpy()[:, :, offset_col : offset_col + nh * d].reshape(b, s, nh, d)
        np.testing.assert_array_equal(arr, t_view.contiguous().cpu().numpy())

        # BHSD transposed fused QKV peeling
        t_bhsd = t_view.transpose(1, 2)
        phys_t, mode_t = fa3._peel_4d_qkv_view(t_bhsd, is_bshd=False)
        assert mode_t == exp_mode
        assert phys_t._saved_storage_version()[1] == qkv._saved_storage_version()[1]

    # 4. Non-zero offset base must NOT peel with stale offset
    big = torch.randn((4, s, c_tot), device=dev, dtype=torch.float16)
    big.sync()
    sub = big[1:3]
    sub_q = sub.split([h * d, hk * d, hk * d], dim=-1)[0].view(2, s, h, d)
    phys, mode = fa3._peel_4d_qkv_view(sub_q, is_bshd=True)
    assert int(phys._storage_offset()) == 0
    if mode == 1:
        np.testing.assert_array_equal(phys.cpu().numpy(), sub_q.contiguous().cpu().numpy())

    # 5. Cloned view must NOT alias original tensor if original is later mutated
    base_clone_test = torch.randn((b, s, c_tot), device=dev, dtype=torch.float16)
    base_clone_test.sync()
    v_cloned = base_clone_test[:, :, : h * d].view(b, s, h, d).clone()
    expected_clone = v_cloned.cpu().numpy().copy()
    base_clone_test.zero_()
    phys, mode = fa3._peel_4d_qkv_view(v_cloned, is_bshd=True)
    assert mode == 1
    np.testing.assert_array_equal(phys.cpu().numpy(), expected_clone)

    # 6. Negative-stride (flipped) & broadcast views fall back cleanly to contiguous
    q_flip = torch.flip(q_bshd, dims=[1])
    phys_f, mode_f = fa3._peel_4d_qkv_view(q_flip, is_bshd=True)
    assert mode_f == 1
    np.testing.assert_array_equal(phys_f.cpu().numpy(), q_flip.contiguous().cpu().numpy())

    q_bcast = torch.randn((1, s, h, d), device=dev, dtype=torch.float16).expand(b, s, h, d)
    phys_b, mode_b = fa3._peel_4d_qkv_view(q_bcast, is_bshd=True)
    assert mode_b == 1
    np.testing.assert_array_equal(phys_b.cpu().numpy(), q_bcast.contiguous().cpu().numpy())

    # 7. Varlen storage-backed fused QKV view peeling exercises exact modes 1/2/3
    total = 10
    qkv_v = torch.randn((total, c_tot), device=dev, dtype=torch.float16)
    qkv_v.sync()
    qv = torch.as_strided(qkv_v, (total, h, d), (c_tot, d, 1), 0)
    kv = torch.as_strided(qkv_v, (total, hk, d), (c_tot, d, 1), h * d)
    vv = torch.as_strided(qkv_v, (total, hk, d), (c_tot, d, 1), (h + hk) * d)
    for tv, exp_m, off_c, nh in (
        (qv, 1, 0, h),
        (kv, 2, h * d, hk),
        (vv, 3, (h + hk) * d, hk),
    ):
        phys_v, mode_v = fa3._peel_varlen_view(tv)
        assert mode_v == exp_m
        assert phys_v._saved_storage_version()[1] == qkv_v._saved_storage_version()[1]
        arr = phys_v.cpu().numpy()[:, off_c : off_c + nh * d].reshape(total, nh, d)
        np.testing.assert_array_equal(arr, tv.contiguous().cpu().numpy())

    # 8. Shape/dtype/empty guards in dense_fwd_graph / sdpa_fwd_graph / varlen_fwd_graph
    monkeypatch.setattr(fa3, "ensure_loaded", lambda root=None: True)
    q_ok = torch.randn((2, 8, 4, 64), device=dev, dtype=torch.float16)
    k_bad_d = torch.randn((2, 8, 4, 32), device=dev, dtype=torch.float16)
    v_bad_dt = torch.randn((2, 8, 4, 64), device=dev, dtype=torch.bfloat16)
    k_empty = torch.empty((2, 0, 4, 64), device=dev, dtype=torch.float16)
    assert fa3.dense_fwd_graph(q_ok, k_bad_d, k_bad_d, 0.125) is None
    assert fa3.dense_fwd_graph(q_ok, q_ok, v_bad_dt, 0.125) is None
    assert fa3.dense_fwd_graph(q_ok, k_empty, k_empty, 0.125) is None

    q_sdpa = torch.randn((2, 4, 8, 64), device=dev, dtype=torch.float16)
    k_bcast_batch = torch.randn((1, 4, 8, 64), device=dev, dtype=torch.float16)
    assert fa3.sdpa_fwd_graph(q_sdpa, k_bcast_batch, k_bcast_batch, 0.125) is None
    assert fa3.sdpa_fwd_graph(q_sdpa, q_sdpa, v_bad_dt.transpose(1, 2), 0.125) is None

    qv_ok = torch.randn((8, 4, 64), device=dev, dtype=torch.float16)
    cu = torch.tensor([0, 4, 8], device=dev, dtype=torch.int32)
    cu_bad = torch.tensor([0, 8], device=dev, dtype=torch.int32)
    assert fa3.varlen_fwd_graph(qv_ok, qv_ok, qv_ok, cu, cu_bad, 4, 4, 0.125) is None
    assert fa3.varlen_fwd_graph(qv_ok, qv_ok, qv_ok, cu, cu, 0, 4, 0.125) is None


def test_short_attention_sm90_guard_and_sdpa_autocast_transpose(monkeypatch):
    """short_attention declines on SM90+; SDPA autocast handles BSHD->BHSD transpose views."""
    from jittor.backends.cuda.kernels.nn import short_attention_cuda as sac

    dev = "cuda" if _HAS_CUDA else "cpu"
    q = torch.randn((2, 4, 256, 64), device=dev, dtype=torch.float16)
    k = torch.randn((2, 4, 256, 64), device=dev, dtype=torch.float16)
    v = torch.randn((2, 4, 256, 64), device=dev, dtype=torch.float16)
    with monkeypatch.context() as mp:
        mp.setattr(sac, "_cuda_min_arch", lambda: 90)
        assert sac._fast_encoder_attention_supports(q, k, v, None, 0.0, False, None, False) is False

    # SDPA with BSHD->BHSD transposed FP32 views under autocast works cleanly on both CUDA & CPU
    q_bshd = torch.randn((2, 16, 4, 32), device=dev, dtype=torch.float32)
    k_bshd = torch.randn((2, 16, 4, 32), device=dev, dtype=torch.float32)
    v_bshd = torch.randn((2, 16, 4, 32), device=dev, dtype=torch.float32)
    qt, kt, vt = q_bshd.transpose(1, 2), k_bshd.transpose(1, 2), v_bshd.transpose(1, 2)
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(qt.contiguous(), kt.contiguous(), vt.contiguous(), is_causal=True)
        ac_dt = torch.bfloat16 if _HAS_CUDA else torch.bfloat16
        with torch.amp.autocast(dev, dtype=ac_dt):
            out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
    assert out.shape == ref.shape
    np.testing.assert_allclose(out.float().cpu().numpy(), ref.float().cpu().numpy(), rtol=3e-2, atol=3e-2)


# =============================================================================
# 3. Coalesced depthwise conv1d & conv_transpose1d (via select_kernel layering)
# =============================================================================


def _ref_dw_conv1d_np(x_np, w_np, b_np, stride, padding, dilation):
    n, c, l_in = x_np.shape
    _, _, k = w_np.shape
    l_out = (l_in + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    out = np.zeros((n, c, l_out), dtype=np.float64)
    for o in range(l_out):
        acc = np.zeros((n, c), dtype=np.float64)
        if b_np is not None:
            acc += b_np[None, :]
        for j in range(k):
            pos = o * stride - padding + j * dilation
            if 0 <= pos < l_in:
                acc += x_np[:, :, pos].astype(np.float64) * w_np[:, 0, j][None, :].astype(np.float64)
        out[:, :, o] = acc
    return out


def _ref_dw_conv_transpose1d_np(x_np, w_np, b_np, stride, padding, output_padding, dilation):
    n, c, l_in = x_np.shape
    _, _, k = w_np.shape
    l_out = (l_in - 1) * stride - 2 * padding + dilation * (k - 1) + output_padding + 1
    out = np.zeros((n, c, l_out), dtype=np.float64)
    if b_np is not None:
        out += b_np[None, :, None]
    for i in range(l_in):
        for j in range(k):
            o = i * stride - padding + j * dilation
            if 0 <= o < l_out:
                out[:, :, o] += x_np[:, :, i].astype(np.float64) * w_np[:, 0, j][None, :].astype(np.float64)
    return out


def test_depthwise_conv1d_select_kernel_registration_and_cpu_fallback():
    """nn.depthwise_conv1d / nn.depthwise_conv_transpose1d dispatch via select_kernel, not direct import."""
    x_cpu = torch.randn((2, 4, 16), dtype=torch.float32)
    w_cpu = torch.randn((4, 1, 5), dtype=torch.float32)
    assert select_kernel("nn.depthwise_conv1d", x_cpu, w_cpu, None, 1, 2, 1, 4) is None
    assert select_kernel("nn.depthwise_conv_transpose1d", x_cpu, w_cpu, None, 2, 1, 0, 4, 1) is None

    if _HAS_NVIDIA_CUDA:
        with torch.no_grad():
            x_cu = x_cpu.cuda()
            w_cu = w_cpu.cuda()
            assert select_kernel("nn.depthwise_conv1d", x_cu, w_cu, None, 1, 2, 1, 4) is not None
            assert select_kernel("nn.depthwise_conv_transpose1d", x_cu, w_cu, None, 2, 1, 0, 4, 1) is not None
            # float64 must NOT select the fp16/bf16/fp32 kernel
            assert select_kernel("nn.depthwise_conv1d", x_cu.double(), w_cu.double(), None, 1, 2, 1, 4) is None
        # requires_grad=True with grad enabled must NOT select inference-only kernel
        x_g = x_cpu.cuda().requires_grad_(True)
        w_g = w_cpu.cuda()
        assert select_kernel("nn.depthwise_conv1d", x_g, w_g, None, 1, 2, 1, 4) is None
        assert select_kernel("nn.depthwise_conv_transpose1d", x_g, w_g, None, 2, 1, 0, 4, 1) is None


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@pytest.mark.parametrize("dtype,rtol,atol", [
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 2e-2, 2e-2),
    (torch.bfloat16, 4e-2, 4e-2),
    (torch.float64, 1e-6, 1e-6),
])
def test_depthwise_conv1d_and_transpose1d_dtypes_and_params(dtype, rtol, atol):
    """Parity across fp32/fp16/bf16/fp64, bias/None, stride/pad/dilation/output_padding, smem & direct paths."""
    if dtype == torch.float64 and not _HAS_NVIDIA_CUDA:
        pytest.skip("float64 depthwise conv1d requires NVIDIA CUDA")
    rng = np.random.default_rng(123)
    with torch.no_grad():
        # Conv1d cases: small tile, multi-tile (>1024), strided/dilated, and direct fallback (tile_span > 10240)
        conv1d_cases = [
            (2, 8, 64, 7, 1, 3, 1, True),
            (2, 6, 1200, 12, 1, 5, 1, False),      # multi-tile L_out > 1024, bias=None
            (2, 4, 95, 5, 3, 2, 2, True),          # stride=3, dilation=2
            (1, 4, 128, 15, 12, 4, 1, True),       # tile_span = 1023*12 + 15 = 12291 > 10240 -> direct kernel!
        ]
        for n, c, l_in, k, stride, pad, dil, use_bias in conv1d_cases:
            x_np = rng.standard_normal((n, c, l_in)).astype(np.float32) * 0.5
            w_np = rng.standard_normal((c, 1, k)).astype(np.float32) * 0.5
            b_np = rng.standard_normal((c,)).astype(np.float32) * 0.25 if use_bias else None
            x = torch.tensor(x_np, device="cuda", dtype=dtype)
            w = torch.tensor(w_np, device="cuda", dtype=dtype)
            b = torch.tensor(b_np, device="cuda", dtype=dtype) if use_bias else None
            y = F.conv1d(x, w, b, stride=stride, padding=pad, dilation=dil, groups=c)
            ref = _ref_dw_conv1d_np(
                x.float().cpu().numpy(), w.float().cpu().numpy(),
                b.float().cpu().numpy() if use_bias else None,
                stride, pad, dil,
            )
            assert y.dtype == dtype
            np.testing.assert_allclose(y.float().cpu().numpy(), ref, rtol=rtol, atol=atol)

        # ConvTranspose1d cases: 256 % stride == 0 fast path, non-divisor stride, output_padding, dilation > 1 (direct)
        convt_cases = [
            (2, 6, 40, 12, 2, 5, 0, 1, True),      # 256 % 2 == 0
            (1, 4, 600, 16, 4, 6, 2, 1, False),    # L_out > 2000, 256 % 4 == 0, output_padding=2, bias=None
            (2, 4, 50, 7, 3, 2, 1, 1, True),       # 256 % 3 != 0 general smem path
            (2, 4, 30, 5, 2, 1, 1, 2, True),       # dilation=2 -> direct kernel
        ]
        for n, c, l_in, k, stride, pad, out_pad, dil, use_bias in convt_cases:
            x_np = rng.standard_normal((n, c, l_in)).astype(np.float32) * 0.5
            w_np = rng.standard_normal((c, 1, k)).astype(np.float32) * 0.5
            b_np = rng.standard_normal((c,)).astype(np.float32) * 0.25 if use_bias else None
            x = torch.tensor(x_np, device="cuda", dtype=dtype)
            w = torch.tensor(w_np, device="cuda", dtype=dtype)
            b = torch.tensor(b_np, device="cuda", dtype=dtype) if use_bias else None
            y = F.conv_transpose1d(
                x, w, b, stride=stride, padding=pad, output_padding=out_pad, groups=c, dilation=dil
            )
            ref = _ref_dw_conv_transpose1d_np(
                x.float().cpu().numpy(), w.float().cpu().numpy(),
                b.float().cpu().numpy() if use_bias else None,
                stride, pad, out_pad, dil,
            )
            assert y.dtype == dtype
            np.testing.assert_allclose(y.float().cpu().numpy(), ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_depthwise_conv1d_edge_cases_broadcast_noncontig_large_nc_and_grad():
    """Audit broadcast weight peeling (incl. (1,1,1)->(C,1,K)), non-contiguous, NC>65535, empty, and autograd."""
    rng = np.random.default_rng(456)
    with torch.no_grad():
        # 1. Broadcast (1, 1, K) -> (C, 1, K) filter peeling (BigVGAN/DAC pattern)
        x = torch.tensor(rng.standard_normal((2, 8, 64)).astype(np.float32), device="cuda")
        w1 = torch.tensor(rng.standard_normal((1, 1, 12)).astype(np.float32), device="cuda")
        w_exp = w1.expand(8, 1, 12)
        w_rep = w1.repeat(8, 1, 1)
        np.testing.assert_allclose(
            F.conv1d(x, w_exp, stride=2, padding=5, groups=8).cpu().numpy(),
            F.conv1d(x, w_rep, stride=2, padding=5, groups=8).cpu().numpy(),
            rtol=1e-4, atol=1e-4,
        )
        np.testing.assert_allclose(
            F.conv_transpose1d(x, w_exp, stride=2, padding=5, groups=8).cpu().numpy(),
            F.conv_transpose1d(x, w_rep, stride=2, padding=5, groups=8).cpu().numpy(),
            rtol=1e-4, atol=1e-4,
        )

        # 2. Spatial-broadcast (1, 1, 1) -> (C, 1, K) must keep kernel width K intact
        w_scalar = torch.tensor([[[0.75]]], device="cuda", dtype=torch.float32)
        w_bcast_k = jt.broadcast(w_scalar, (8, 1, 5))
        w_dense_k = torch.full((8, 1, 5), 0.75, device="cuda", dtype=torch.float32)
        np.testing.assert_allclose(
            F.conv1d(x, w_bcast_k, padding=2, groups=8).cpu().numpy(),
            F.conv1d(x, w_dense_k, padding=2, groups=8).cpu().numpy(),
            rtol=1e-4, atol=1e-4,
        )
        np.testing.assert_allclose(
            F.conv_transpose1d(x, w_bcast_k, stride=2, padding=1, groups=8).cpu().numpy(),
            F.conv_transpose1d(x, w_dense_k, stride=2, padding=1, groups=8).cpu().numpy(),
            rtol=1e-4, atol=1e-4,
        )

        # 3. Non-contiguous input, weight, bias + offsetted slices
        x_big = torch.tensor(rng.standard_normal((2, 6, 40)).astype(np.float32), device="cuda")
        w_big = torch.tensor(rng.standard_normal((6, 1, 10)).astype(np.float32), device="cuda")
        b_big = torch.tensor(rng.standard_normal((12,)).astype(np.float32), device="cuda")
        x_nc = x_big[:, :, 2:38:2]
        w_nc = w_big[:, :, ::2]
        b_nc = b_big[::2]
        y_nc = F.conv1d(x_nc, w_nc, b_nc, stride=1, padding=2, groups=6)
        ref_nc = _ref_dw_conv1d_np(
            x_nc.contiguous().cpu().numpy(), w_nc.contiguous().cpu().numpy(),
            b_nc.contiguous().cpu().numpy(), 1, 2, 1,
        )
        np.testing.assert_allclose(y_nc.cpu().numpy(), ref_nc, rtol=1e-4, atol=1e-4)

        yt_nc = F.conv_transpose1d(x_nc, w_nc, b_nc, stride=2, padding=1, output_padding=1, groups=6)
        reft_nc = _ref_dw_conv_transpose1d_np(
            x_nc.contiguous().cpu().numpy(), w_nc.contiguous().cpu().numpy(),
            b_nc.contiguous().cpu().numpy(), 2, 1, 1, 1,
        )
        np.testing.assert_allclose(yt_nc.cpu().numpy(), reft_nc, rtol=1e-4, atol=1e-4)

        # 4. Large NC > 65535 (tests CUDA gridDim.y <= 65535 grid-stride loop!)
        n_lg, c_lg, l_lg = 1024, 65, 8  # NC = 66560 > 65535
        x_lg = torch.ones((n_lg, c_lg, l_lg), device="cuda", dtype=torch.float32)
        w_lg = torch.full((c_lg, 1, 3), 2.0, device="cuda", dtype=torch.float32)
        b_lg = torch.arange(c_lg, device="cuda", dtype=torch.float32) * 0.1
        y_lg = F.conv1d(x_lg, w_lg, b_lg, stride=1, padding=1, groups=c_lg)
        assert tuple(y_lg.shape) == (n_lg, c_lg, l_lg)
        # Check last batch item (nc = 66559 > 65535!) interior element = 3*2.0 + b[64] = 6.0 + 6.4 = 12.4
        np.testing.assert_allclose(float(y_lg[-1, -1, 3].cpu().item()), 12.4, rtol=1e-5, atol=1e-5)

        yt_lg = F.conv_transpose1d(x_lg, w_lg, b_lg, stride=2, padding=1, groups=c_lg)
        assert tuple(yt_lg.shape) == (n_lg, c_lg, (l_lg - 1) * 2 - 2 + 2 + 1)
        # Interior even index receives weight[1]=2.0, odd receives weight[0]+weight[2]=4.0
        np.testing.assert_allclose(float(yt_lg[-1, -1, 4].cpu().item()), 2.0 + 6.4, rtol=1e-5, atol=1e-5)

        # 5. Empty batch N == 0
        x_empty = torch.empty((0, 4, 8), device="cuda", dtype=torch.float32)
        w_empty = torch.randn((4, 1, 3), device="cuda", dtype=torch.float32)
        assert tuple(F.conv1d(x_empty, w_empty, padding=1, groups=4).shape) == (0, 4, 8)
        assert tuple(F.conv_transpose1d(x_empty, w_empty, padding=1, groups=4).shape) == (0, 4, 8)

    # 6. requires_grad=True falls through to autograd with exact gradients
    x_g = torch.tensor(rng.standard_normal((2, 4, 16)).astype(np.float32), device="cuda", requires_grad=True)
    w_g = torch.tensor(rng.standard_normal((4, 1, 5)).astype(np.float32), device="cuda", requires_grad=True)
    b_g = torch.tensor(rng.standard_normal((4,)).astype(np.float32), device="cuda", requires_grad=True)
    y_g = F.conv1d(x_g, w_g, b_g, stride=2, padding=2, groups=4)
    y_g.sum().backward()
    assert x_g.grad is not None and w_g.grad is not None and b_g.grad is not None
    # Analytical bias grad for sum() is N * L_out
    np.testing.assert_allclose(b_g.grad.cpu().numpy(), np.full((4,), 2 * y_g.shape[2], dtype=np.float32), atol=1e-5)

    xt_g = torch.tensor(rng.standard_normal((2, 4, 10)).astype(np.float32), device="cuda", requires_grad=True)
    wt_g = torch.tensor(rng.standard_normal((4, 1, 4)).astype(np.float32), device="cuda", requires_grad=True)
    bt_g = torch.tensor(rng.standard_normal((4,)).astype(np.float32), device="cuda", requires_grad=True)
    yt_g = F.conv_transpose1d(xt_g, wt_g, bt_g, stride=2, padding=1, groups=4)
    yt_g.sum().backward()
    assert xt_g.grad is not None and wt_g.grad is not None and bt_g.grad is not None
    np.testing.assert_allclose(bt_g.grad.cpu().numpy(), np.full((4,), 2 * yt_g.shape[2], dtype=np.float32), atol=1e-5)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@pytest.mark.parametrize("ac_dtype,rtol,atol", [
    (torch.float16, 2e-2, 2e-2),
    (torch.bfloat16, 4e-2, 4e-2),
])
def test_depthwise_conv1d_and_transpose1d_autocast_parity(ac_dtype, rtol, atol):
    """Depthwise conv1d and conv_transpose1d honor active FP16/BF16 autocast on FP32 and cast inputs."""
    rng = np.random.default_rng(314)
    x_np = rng.standard_normal((2, 6, 32)).astype(np.float32) * 0.5 + 1.0
    w_np = rng.standard_normal((6, 1, 5)).astype(np.float32) * 0.5 + 0.5
    b_np = rng.standard_normal((6,)).astype(np.float32) * 0.25

    with torch.no_grad():
        x_f32 = torch.tensor(x_np, device="cuda", dtype=torch.float32)
        w_f32 = torch.tensor(w_np, device="cuda", dtype=torch.float32)
        b_f32 = torch.tensor(b_np, device="cuda", dtype=torch.float32)

        x_ac = x_f32.to(ac_dtype)
        w_ac = w_f32.to(ac_dtype)
        b_ac = b_f32.to(ac_dtype)

        # Reference computed directly in target autocast dtype outside autocast
        ref_c1 = F.conv1d(x_ac, w_ac, b_ac, stride=2, padding=2, groups=6)
        ref_ct1 = F.conv_transpose1d(x_ac, w_ac, b_ac, stride=2, padding=1, output_padding=1, groups=6)

        with torch.amp.autocast("cuda", dtype=ac_dtype):
            # FP32 operands must NOT select FP32 depthwise kernel under half autocast
            assert select_kernel("nn.depthwise_conv1d", x_f32, w_f32, b_f32, 2, 2, 1, 6) is None
            assert select_kernel("nn.depthwise_conv_transpose1d", x_f32, w_f32, b_f32, 2, 1, 1, 6, 1) is None

            # Already-cast operands in the active autocast dtype DO use the fast CUDA kernel
            if _HAS_NVIDIA_CUDA:
                assert select_kernel("nn.depthwise_conv1d", x_ac, w_ac, b_ac, 2, 2, 1, 6) is not None
                assert select_kernel("nn.depthwise_conv_transpose1d", x_ac, w_ac, b_ac, 2, 1, 1, 6, 1) is not None

            # FP32 inputs under autocast must emit target autocast dtype matching cast reference
            y_c1 = F.conv1d(x_f32, w_f32, b_f32, stride=2, padding=2, groups=6)
            y_ct1 = F.conv_transpose1d(x_f32, w_f32, b_f32, stride=2, padding=1, output_padding=1, groups=6)
            assert y_c1.dtype == ac_dtype
            assert y_ct1.dtype == ac_dtype
            np.testing.assert_allclose(y_c1.float().cpu().numpy(), ref_c1.float().cpu().numpy(), rtol=rtol, atol=atol)
            np.testing.assert_allclose(y_ct1.float().cpu().numpy(), ref_ct1.float().cpu().numpy(), rtol=rtol, atol=atol)

            # Already-cast operands under autocast match too
            y_c1_ac = F.conv1d(x_ac, w_ac, b_ac, stride=2, padding=2, groups=6)
            y_ct1_ac = F.conv_transpose1d(x_ac, w_ac, b_ac, stride=2, padding=1, output_padding=1, groups=6)
            assert y_c1_ac.dtype == ac_dtype and y_ct1_ac.dtype == ac_dtype
            np.testing.assert_allclose(y_c1_ac.float().cpu().numpy(), ref_c1.float().cpu().numpy(), rtol=rtol, atol=atol)
            np.testing.assert_allclose(y_ct1_ac.float().cpu().numpy(), ref_ct1.float().cpu().numpy(), rtol=rtol, atol=atol)


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="requires NVIDIA CUDA depthwise conv1d kernel")
@pytest.mark.parametrize("dt,xv,wv,bv,expected_c1,expected_ct", [
    (torch.float16, 128.125, 256.25, -32832.0, 0.03125, 0.0),
    (torch.bfloat16, 129.0, 258.0, -33280.0, 2.0, 0.0),
    (torch.float16, 256.0, 256.0, -1024.0, 64512.0, float("inf")),
])
def test_depthwise_conv1d_and_transpose1d_bias_rounding_and_overflow(
    dt, xv, wv, bv, expected_c1, expected_ct
):
    """Match PyTorch 2.11 bias rounding semantics: FP32-accumulated for conv1d, target-dtype for conv_transpose1d."""
    with torch.no_grad():
        x = torch.full((2, 5, 47), xv, device="cuda", dtype=dt)
        w = torch.full((5, 1, 5), wv, device="cuda", dtype=dt)
        b = torch.full((5,), bv, device="cuda", dtype=dt)

        # conv_transpose1d: smem tail (stride=5, dilation=1), smem 4-way unrolled (stride=4, L_out>=1024), direct (dilation=2)
        for x_ct, st, dil in (
            (x, 5, 1),
            (torch.full((1, 5, 260), xv, device="cuda", dtype=dt), 4, 1),
            (x, 5, 2),
        ):
            w_ct = w if st == 5 else torch.zeros((5, 1, 4), device="cuda", dtype=dt)
            if st == 4:
                w_ct[:, :, 0] = wv
            assert select_kernel("nn.depthwise_conv_transpose1d", x_ct, w_ct, b, st, 0, 0, 5, dil) is not None
            y_ct = F.conv_transpose1d(x_ct, w_ct, b, stride=st, dilation=dil, groups=5)
            out_ct = float(y_ct.float().cpu().numpy()[0, 0, 0])
            if math.isinf(expected_ct):
                assert math.isinf(out_ct) and out_ct > 0
            else:
                assert out_ct == expected_ct

        # conv1d: smem tail (L_out<1024), smem 4-way unrolled (L_out>=1024), direct (large dilation)
        w1 = torch.zeros((5, 1, 5), device="cuda", dtype=dt)
        w1[:, :, 0] = wv
        for x_c1, st, dil in (
            (x, 5, 1),
            (torch.full((1, 5, 1030), xv, device="cuda", dtype=dt), 1, 1),
            (torch.full((2, 5, 11000), xv, device="cuda", dtype=dt), 5, 2600),
        ):
            assert select_kernel("nn.depthwise_conv1d", x_c1, w1, b, st, 0, dil, 5) is not None
            y_c1 = F.conv1d(x_c1, w1, b, stride=st, dilation=dil, groups=5)
            out_c1 = float(y_c1.float().cpu().numpy()[0, 0, 0])
            assert out_c1 == expected_c1


# =============================================================================
# 4. RMSNorm FP32 under autocast + gamma=None + mixed dtype guards
# =============================================================================


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@pytest.mark.parametrize("ac_dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_autocast_fp32_weightless_and_mixed_dtypes(ac_dtype):
    """FP32 RMSNorm under autocast stays FP32; gamma=None never crashes; mixed dtypes stay safe."""
    from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rc

    rng = np.random.default_rng(789)
    x_np = rng.standard_normal((4, 128)).astype(np.float32)
    w_np = rng.standard_normal((128,)).astype(np.float32) + 1.0
    eps = 1e-6

    def _ref_rms(x_a, w_a):
        x32 = x_a.astype(np.float32)
        rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
        y = x32 / rms
        if w_a is not None:
            y = y * w_a.astype(np.float32)
        return y

    with torch.no_grad():
        x_f32 = torch.tensor(x_np, device="cuda", dtype=torch.float32)
        w_f32 = torch.tensor(w_np, device="cuda", dtype=torch.float32)
        mod_w = nn.RMSNorm(128, eps=eps).cuda()
        mod_w.weight.copy_(w_f32)
        mod_nw = nn.RMSNorm(128, eps=eps, elementwise_affine=False).cuda()

        with torch.amp.autocast("cuda", dtype=ac_dtype):
            # 1. Direct kernel calls with gamma=None MUST NOT raise AttributeError
            assert rc._rms_norm_cuda(x_f32, None, eps) is None
            assert rc._rms_norm_single_round_cuda(x_f32, None, eps) is None
            assert rc._rms_norm_view_cuda(x_f32, None, eps) is None
            wl_out = rc._rms_norm_weightless_cuda(x_f32, eps)
            assert wl_out is not None and wl_out.dtype == torch.float32
            np.testing.assert_allclose(wl_out.cpu().numpy(), _ref_rms(x_np, None), rtol=1e-5, atol=1e-5)

            # 2. nn.RMSNorm & F.rms_norm with FP32 weight under autocast
            y_mod = mod_w(x_f32)
            assert y_mod.dtype == torch.float32
            np.testing.assert_allclose(y_mod.cpu().numpy(), _ref_rms(x_np, w_np), rtol=1e-5, atol=1e-5)

            y_fn = F.rms_norm(x_f32, (128,), w_f32, eps)
            assert y_fn.dtype == torch.float32
            np.testing.assert_allclose(y_fn.cpu().numpy(), _ref_rms(x_np, w_np), rtol=1e-5, atol=1e-5)

            # 3. nn.RMSNorm & F.rms_norm with weight=None under autocast
            y_nw = mod_nw(x_f32)
            assert y_nw.dtype == torch.float32
            np.testing.assert_allclose(y_nw.cpu().numpy(), _ref_rms(x_np, None), rtol=1e-5, atol=1e-5)

            y_fn_nw = F.rms_norm(x_f32, (128,), None, eps)
            assert y_fn_nw.dtype == torch.float32
            np.testing.assert_allclose(y_fn_nw.cpu().numpy(), _ref_rms(x_np, None), rtol=1e-5, atol=1e-5)

            # 4. Mixed dtypes MUST NOT take the wrong precision fast path
            w_f16 = w_f32.half()
            x_f16 = x_f32.half()
            assert rc._rms_norm_contract(x_f32, w_f16, eps) is None
            assert rc._rms_norm_contract(x_f16, w_f32, eps) is None
            assert rc._rms_norm_contract(x_f16, w_f16, eps) is None

            mod_mix1 = nn.RMSNorm(128, eps=eps).cuda()
            mod_mix1.weight = nn.Parameter(w_f16.clone())
            y_mix1 = mod_mix1(x_f32)
            assert y_mix1.dtype == torch.float32
            np.testing.assert_allclose(
                y_mix1.cpu().numpy(), _ref_rms(x_np, w_f16.float().cpu().numpy()), rtol=1e-4, atol=1e-4
            )

            mod_mix2 = nn.RMSNorm(128, eps=eps).cuda()
            mod_mix2.weight.copy_(w_f32)
            y_mix2 = mod_mix2(x_f16)
            assert y_mix2.dtype == torch.float16
            np.testing.assert_allclose(
                y_mix2.float().cpu().numpy(), _ref_rms(x_f16.float().cpu().numpy(), w_np), rtol=2e-2, atol=2e-2
            )

            # 5. Functional F.rms_norm mixed-dtype parity under autocast (including large constant 300.0)
            w_bf16 = w_f32.to(torch.bfloat16)
            y_fn_mix_f16 = F.rms_norm(x_f32, (128,), w_f16, eps)
            assert y_fn_mix_f16.dtype == torch.float32
            np.testing.assert_allclose(
                y_fn_mix_f16.cpu().numpy(), _ref_rms(x_np, w_f16.float().cpu().numpy()), rtol=1e-5, atol=1e-5
            )
            y_fn_mix_bf16 = F.rms_norm(x_f32, (128,), w_bf16, eps)
            assert y_fn_mix_bf16.dtype == torch.float32
            np.testing.assert_allclose(
                y_fn_mix_bf16.cpu().numpy(), _ref_rms(x_np, w_bf16.float().cpu().numpy()), rtol=1e-5, atol=1e-5
            )
            x300 = torch.full((2, 64), 300.0, device="cuda", dtype=torch.float32)
            w1_bf16 = torch.ones((64,), device="cuda", dtype=torch.bfloat16)
            y300_fn = F.rms_norm(x300, (64,), w1_bf16, eps)
            assert y300_fn.dtype == torch.float32
            np.testing.assert_allclose(y300_fn.cpu().numpy(), np.ones((2, 64), dtype=np.float32), rtol=1e-5, atol=1e-5)


def test_functional_rmsnorm_cpu_autocast_mixed_weighted_and_weightless():
    """Functional F.rms_norm preserves FP32 statistics under CPU BF16 autocast across all weight modes."""
    rng = np.random.default_rng(790)
    x_np = rng.standard_normal((4, 64)).astype(np.float32)
    w_np = rng.standard_normal((64,)).astype(np.float32) + 1.0
    eps = 1e-6

    def _ref_rms(x_a, w_a):
        rms = np.sqrt(np.mean(x_a * x_a, axis=-1, keepdims=True) + eps)
        y = x_a / rms
        return y if w_a is None else y * w_a

    with torch.no_grad():
        x_f32 = torch.tensor(x_np, device="cpu", dtype=torch.float32)
        w_f32 = torch.tensor(w_np, device="cpu", dtype=torch.float32)
        w_bf16 = w_f32.to(torch.bfloat16)
        x300 = torch.full((2, 64), 300.0, device="cpu", dtype=torch.float32)
        w1_bf16 = torch.ones((64,), device="cpu", dtype=torch.bfloat16)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yw = F.rms_norm(x_f32, (64,), w_f32, eps)
            ynw = F.rms_norm(x_f32, (64,), None, eps)
            ymix = F.rms_norm(x_f32, (64,), w_bf16, eps)
            y300 = F.rms_norm(x300, (64,), w1_bf16, eps)
        assert yw.dtype == torch.float32 and ynw.dtype == torch.float32
        assert ymix.dtype == torch.float32 and y300.dtype == torch.float32
        np.testing.assert_allclose(yw.numpy(), _ref_rms(x_np, w_np), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ynw.numpy(), _ref_rms(x_np, None), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ymix.numpy(), _ref_rms(x_np, w_bf16.float().numpy()), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y300.numpy(), np.ones((2, 64), dtype=np.float32), rtol=1e-5, atol=1e-5)


# =============================================================================
# 5. nn_init (_erf_np / _erfinv_np / trunc_normal_), nan_to_num, scatter_
# =============================================================================


def test_nn_init_erfinv_fallback_and_trunc_normal(monkeypatch):
    """Vectorized _erf_np / _erfinv_np fallback matches exact math.erf and bounds trunc_normal_."""
    from jittor.compat.torch.installers import nn_init

    # Force pure-NumPy fallback even if scipy is installed
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.special", None)

    xs = np.concatenate([
        np.linspace(-0.999999, 0.999999, 2001),
        np.array([0.0, 1e-12, -1e-12, 1.0 - 1e-12, -1.0 + 1e-12]),
    ])
    ys = nn_init._erfinv_np(xs)
    assert ys.shape == xs.shape
    assert np.all(np.isfinite(ys))
    assert float(nn_init._erfinv_np(0.0)) == 0.0
    # Direct float64 accuracy of _erf_np against math.erf across [-6, 6]
    erf_pts = np.linspace(-6.0, 6.0, 2001)
    erf_ref = np.fromiter(map(math.erf, erf_pts), dtype=np.float64, count=erf_pts.size)
    assert float(np.max(np.abs(nn_init._erf_np(erf_pts) - erf_ref))) < 1e-15
    assert nn_init._erfinv_np(np.array([], dtype=np.float64)).shape == (0,)

    roundtrip = np.fromiter(map(math.erf, ys), dtype=np.float64, count=ys.size)
    assert float(np.max(np.abs(roundtrip - xs))) < 1e-14

    # Direct float64 accuracy of _erfc_np and extreme-tail _erfinv_np
    erfc_pts = np.linspace(-6.0, 10.0, 2001)
    erfc_ref = np.fromiter(map(math.erfc, erfc_pts), dtype=np.float64, count=erfc_pts.size)
    assert float(np.max(np.abs(nn_init._erfc_np(erfc_pts) - erfc_ref))) < 1e-15
    for eps, expected_y in (
        (1e-10, 4.572824958544925),
        (1e-12, 5.042031898572696),
        (1e-15, 5.675915739744713),
    ):
        for sgn in (1.0, -1.0):
            got_y = float(nn_init._erfinv_np(sgn * (1.0 - eps)))
            assert abs(got_y - sgn * expected_y) < 1e-12

    # Narrow-interval FP64 sampling (50,000 samples) must have zero boundary pile-up
    for a_lo, b_hi in ((1.0, 1.0000001), (5.0, 5.001)):
        t_narrow = torch.empty((50000,), device="cpu", dtype=torch.float64)
        gen = torch.Generator()
        gen.manual_seed(42)
        nn.init.trunc_normal_(t_narrow, mean=0.0, std=1.0, a=a_lo, b=b_hi, generator=gen)
        arr_n = t_narrow.numpy()
        assert np.all(np.isfinite(arr_n))
        assert float(arr_n.min()) >= a_lo and float(arr_n.max()) <= b_hi
        # Exact float64 inverse-CDF must not pile up samples at either bound
        assert float(np.mean(arr_n == a_lo)) < 1e-3
        assert float(np.mean(arr_n == b_hi)) < 1e-3
        width = b_hi - a_lo
        q25, q50, q75 = np.quantile(arr_n, [0.25, 0.5, 0.75])
        assert a_lo + 0.15 * width < q25 < a_lo + 0.35 * width
        assert a_lo + 0.40 * width < q50 < a_lo + 0.60 * width
        assert a_lo + 0.65 * width < q75 < a_lo + 0.85 * width

    # trunc_normal_ respects [a, b] bounds and statistics on CPU and CUDA
    for dev in (["cpu", "cuda"] if _HAS_CUDA else ["cpu"]):
        t = torch.empty((256, 64), device=dev, dtype=torch.float32)
        nn.init.trunc_normal_(t, mean=0.5, std=1.0, a=-1.0, b=2.0)
        arr = t.cpu().numpy()
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= -1.0 - 1e-5
        assert float(arr.max()) <= 2.0 + 1e-5
        assert abs(float(arr.mean()) - 0.5) < 0.1


def test_nan_to_num_all_dtypes_edge_cases_and_grad():
    """nan_to_num matches PyTorch across fp16/bf16/fp32/fp64/int/empty/custom/sliced/grad."""
    devices = ["cpu", "cuda"] if _HAS_CUDA else ["cpu"]
    for dev in devices:
        with torch.no_grad():
            for dt, exp_fmax in (
                (torch.float16, 65504.0),
                (torch.bfloat16, 3.3895313892515355e38),
                (torch.float32, 3.4028234663852886e38),
                (torch.float64, 1.7976931348623157e308),
            ):
                base = torch.tensor(
                    [float("nan"), float("inf"), float("-inf"), -0.0, 1.5, -2.25, float("nan")],
                    device=dev, dtype=dt,
                )
                # Default replacement
                out = torch.nan_to_num(base)
                assert out.dtype == dt
                arr = out.float().cpu().numpy() if dt == torch.bfloat16 else out.cpu().numpy()
                assert arr[0] == 0.0
                np.testing.assert_allclose(arr[1], exp_fmax, rtol=1e-5)
                np.testing.assert_allclose(arr[2], -exp_fmax, rtol=1e-5)
                assert arr[3] == 0.0 and np.signbit(arr[3])
                np.testing.assert_allclose(arr[4], 1.5, rtol=1e-3)
                np.testing.assert_allclose(arr[5], -2.25, rtol=1e-3)

                # Custom nan/posinf/neginf + nan=None
                out_c = torch.nan_to_num(base, nan=-3.5, posinf=12.0, neginf=-14.0)
                arr_c = out_c.float().cpu().numpy() if dt == torch.bfloat16 else out_c.cpu().numpy()
                np.testing.assert_allclose(arr_c[:6], [-3.5, 12.0, -14.0, 0.0, 1.5, -2.25], rtol=1e-3, atol=1e-3)

                out_none = torch.nan_to_num(base, nan=None, posinf=5.0, neginf=-5.0)
                arr_n = out_none.float().cpu().numpy() if dt == torch.bfloat16 else out_none.cpu().numpy()
                assert arr_n[0] == 0.0 and arr_n[1] == 5.0 and arr_n[2] == -5.0

                # Non-contiguous / offsetted slice
                sl = base[1:6:2]
                out_sl = torch.nan_to_num(sl, nan=1.0, posinf=2.0, neginf=-2.0)
                arr_sl = out_sl.float().cpu().numpy() if dt == torch.bfloat16 else out_sl.cpu().numpy()
                np.testing.assert_allclose(arr_sl, [2.0, 0.0, -2.25], rtol=1e-3, atol=1e-3)

                # Empty tensor
                emp = torch.empty((0, 4), device=dev, dtype=dt)
                out_emp = torch.nan_to_num(emp)
                assert tuple(out_emp.shape) == (0, 4) and out_emp.dtype == dt

            # Overflowing custom posinf/neginf on float16 matches PyTorch (casts to +/-inf)
            x16 = torch.tensor([float("nan"), float("inf"), float("-inf"), 2.0], device=dev, dtype=torch.float16)
            y16 = torch.nan_to_num(x16, nan=1e10, posinf=1e10, neginf=-1e10).cpu().numpy()
            assert np.isposinf(y16[0]) and np.isposinf(y16[1]) and np.isneginf(y16[2]) and y16[3] == 2.0

            # Integer tensor returns clone unchanged
            xi = torch.tensor([1, -2, 3], device=dev, dtype=torch.int64)
            yi = torch.nan_to_num(xi)
            assert yi.dtype == torch.int64 and yi is not xi
            np.testing.assert_array_equal(yi.cpu().numpy(), [1, -2, 3])

        # Differentiable path (requires_grad=True) preserves gradients on finite entries
        xg = torch.tensor([1.0, float("nan"), 3.0], device=dev, dtype=torch.float32, requires_grad=True)
        yg = torch.nan_to_num(xg, nan=0.0)
        (yg * 2.0).sum().backward()
        assert xg.grad is not None
        np.testing.assert_allclose(xg.grad.cpu().numpy(), [2.0, 0.0, 2.0], atol=1e-5)


def test_scatter_inplace_jt_import_and_parity():
    """scatter_ works without NameError for both void and add reductions under no_grad and grad."""
    devices = ["cpu", "cuda"] if _HAS_CUDA else ["cpu"]
    for dev in devices:
        with torch.no_grad():
            x = torch.zeros((3, 5), device=dev, dtype=torch.float32)
            idx_unique = torch.tensor([[0, 1, 2], [2, 3, 4], [4, 1, 0]], device=dev, dtype=torch.long)
            src = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device=dev, dtype=torch.float32)
            ret = x.scatter_(1, idx_unique, src)
            assert ret is x
            np.testing.assert_allclose(
                x.cpu().numpy(),
                [[1.0, 2.0, 3.0, 0.0, 0.0],
                 [0.0, 0.0, 4.0, 5.0, 6.0],
                 [9.0, 8.0, 0.0, 0.0, 7.0]],
                atol=1e-5,
            )

            idx_dup = torch.tensor([[0, 1, 2], [2, 3, 4], [1, 1, 0]], device=dev, dtype=torch.long)
            x2 = torch.ones((3, 5), device=dev, dtype=torch.float32)
            ret2 = x2.scatter_(1, idx_dup, src, reduce="add")
            assert ret2 is x2
            np.testing.assert_allclose(
                x2.cpu().numpy(),
                [[2.0, 3.0, 4.0, 1.0, 1.0],
                 [1.0, 1.0, 5.0, 6.0, 7.0],
                 [10.0, 16.0, 1.0, 1.0, 1.0]],
                atol=1e-5,
            )

        # Also outside no_grad with requires_grad=False tensors
        x3 = torch.zeros((2, 4), device=dev, dtype=torch.float32)
        idx3 = torch.tensor([[3, 0], [1, 2]], device=dev, dtype=torch.long)
        src3 = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=dev, dtype=torch.float32)
        x3.scatter_(1, idx3, src3)
        np.testing.assert_allclose(x3.cpu().numpy(), [[6.0, 0.0, 0.0, 5.0], [0.0, 7.0, 8.0, 0.0]], atol=1e-5)
