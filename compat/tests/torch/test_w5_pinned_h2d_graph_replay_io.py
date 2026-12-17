"""Regression and stress tests for Wave 5 PR-2:
pinned host allocator, async H2D DMA, zero-copy .numpy(), GraphReplay unaliased
in-place chains / index_add_ / frozen dataclasses, and sequential safetensors IO.
"""

from dataclasses import dataclass, field
import gc
import json
import os
import struct
import sys
import tempfile

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


_HAS_CUDA = torch.cuda.is_available()


def _write_safetensors_file(path, parts, metadata=None):
    """Write a raw safetensors archive from (name, st_dtype, shape, raw_bytes) tuples."""
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    off = 0
    for name, st_dt, shp, raw in parts:
        header[name] = {
            "dtype": st_dt,
            "shape": list(shp),
            "data_offsets": [off, off + len(raw)],
        }
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * (-len(hdr_bytes) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for _, _, _, raw in parts:
            fh.write(raw)


# ---------------------------------------------------------------------------
# 1. Pinned Host Allocator & .pin_memory()
# ---------------------------------------------------------------------------


def test_pin_memory_factories_and_edge_cases():
    """empty(..., pin_memory=True), zeros(..., pin_memory=True), and .pin_memory() edge cases."""
    p_default = torch.empty((32, 64), dtype=torch.bfloat16, pin_memory=True)
    assert p_default.device.type == "cpu"
    assert p_default.is_pinned()
    assert tuple(p_default.shape) == (32, 64)

    p_cpu = torch.empty((16, 16), dtype=torch.float32, device="cpu", pin_memory=True)
    assert p_cpu.device.type == "cpu"
    assert p_cpu.is_pinned()

    ref = torch.randn((32, 64), dtype=torch.bfloat16, device="cpu")
    p_default.copy_(ref)
    assert torch.allclose(p_default.float(), ref.float())

    p_zeros = torch.zeros((8, 8), dtype=torch.float32, device="cpu", pin_memory=True)
    assert p_zeros.is_pinned()
    np.testing.assert_array_equal(p_zeros.numpy(), np.zeros((8, 8), dtype=np.float32))

    # .pin_memory() returns an independent pinned copy; repeated pin_memory() is idempotent.
    pinned = ref.pin_memory()
    assert pinned.is_pinned()
    assert pinned is not ref
    assert pinned.pin_memory() is pinned
    assert torch.allclose(pinned.float(), ref.float())

    # Non-contiguous tensor .pin_memory() preserves exact strides
    nc = torch.arange(24, dtype=torch.float32, device="cpu").reshape(4, 6).t()
    assert not nc.is_contiguous()
    nc_pinned = nc.pin_memory()
    assert nc_pinned.is_pinned()
    assert nc_pinned is not nc
    assert nc_pinned.stride() == nc.stride()
    assert not nc_pinned.is_contiguous()
    np.testing.assert_array_equal(nc_pinned.numpy(), nc.contiguous().numpy())

    # 0-d scalar pinned tensor
    p0d = torch.empty((), dtype=torch.float32, device="cpu", pin_memory=True)
    assert p0d.ndim == 0
    assert p0d.is_pinned()
    s0d = torch.tensor(3.25, dtype=torch.float32, device="cpu").pin_memory()
    assert s0d.ndim == 0
    assert s0d.is_pinned()
    assert float(s0d.item()) == pytest.approx(3.25)

    # 0-element tensor must not crash and reports is_pinned() == False (matching PyTorch 2.11)
    p_empty = torch.empty((0, 4), dtype=torch.float32, device="cpu", pin_memory=True)
    assert tuple(p_empty.shape) == (0, 4)
    assert not p_empty.is_pinned()

    if _HAS_CUDA:
        # Also verify pinning works after CUDA kernels have run and from a CUDA tensor.
        g = (torch.randn((16, 16), device="cuda", dtype=torch.float32) * 2.0).relu()
        g_pin = g.pin_memory()
        assert g_pin.device.type == "cpu"
        assert g_pin.is_pinned()
        np.testing.assert_allclose(g_pin.numpy(), g.cpu().numpy(), rtol=1e-5, atol=1e-5)


def test_pin_memory_preserves_autograd_when_requires_grad():
    """pin_memory() must preserve requires_grad and backward gradients when grad is enabled."""
    x = torch.randn((4, 8), dtype=torch.float32, device="cpu", requires_grad=True)
    p = x.pin_memory()
    assert p.is_pinned()
    assert p.requires_grad
    loss = (p * 3.0).sum()
    loss.backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), np.full((4, 8), 3.0, dtype=np.float32))


def test_pin_memory_preserves_noncontiguous_strides_and_rejects_overlap():
    """pin_memory() preserves strides of transposed/stepped views and rejects internal overlap."""
    base = torch.arange(24, dtype=torch.float32, device="cpu").reshape(4, 6)
    cases = [
        base.t(),
        base.reshape(2, 3, 4).permute(0, 2, 1),
        torch.arange(20, dtype=torch.float32, device="cpu")[::2],
        base[:, ::2],
        base[1:3, 1:5],
    ]
    for src in cases:
        assert not src.is_contiguous()
        pinned = src.pin_memory()
        assert pinned.is_pinned()
        assert pinned.device.type == "cpu"
        assert tuple(pinned.shape) == tuple(src.shape)
        assert pinned.stride() == src.stride()
        assert not pinned.is_contiguous()
        np.testing.assert_array_equal(pinned.numpy(), src.numpy())

    # Internal overlap (expanded stride-0 or overlapping strides) raises RuntimeError like PyTorch 2.11.
    expanded = torch.arange(4, dtype=torch.float32, device="cpu").unsqueeze(0).expand(3, 4)
    with pytest.raises(RuntimeError):
        expanded.pin_memory()

    flat = torch.arange(9, dtype=torch.float32, device="cpu")
    overlapping = flat.as_strided((3, 3), (1, 1), 0)
    with pytest.raises(RuntimeError):
        overlapping.pin_memory()


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_pin_memory_10k_iterations_no_leak():
    """Repeated pinned allocations and .pin_memory() calls reuse pool memory without leaking."""
    src = torch.ones((128,), dtype=torch.float32, device="cpu")
    # Warm up pool & caches
    for _ in range(32):
        _ = torch.empty((128,), dtype=torch.float32, device="cpu", pin_memory=True)
        _ = src.pin_memory()
    gc.collect()
    jt.gc()
    base_ref = sys.getrefcount(src)
    for _ in range(10000):
        t = torch.empty((128,), dtype=torch.float32, device="cpu", pin_memory=True)
        p = src.pin_memory()
        del t, p
    gc.collect()
    jt.gc()
    assert sys.getrefcount(src) == base_ref


# ---------------------------------------------------------------------------
# 2. Async H2D DMA, CPU Fast Copy, and copy_ Semantics
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_pin_memory_and_async_stream_h2d_copy():
    """Async H2D copy_ into fresh empty CUDA dst on user stream and default stream."""
    cpu_src = torch.empty((256, 256), dtype=torch.bfloat16, pin_memory=True)
    assert cpu_src.is_pinned()
    ref = torch.randn((256, 256), dtype=torch.bfloat16, device="cpu")
    cpu_src.copy_(ref)
    assert torch.allclose(cpu_src.float(), ref.float())

    stream = torch.cuda.Stream()
    evt = torch.cuda.Event()
    with torch.no_grad():
        with torch.cuda.stream(stream):
            gpu_dst = torch.empty(cpu_src.shape, dtype=cpu_src.dtype, device="cuda")
            gpu_dst.copy_(cpu_src, non_blocking=True)
            evt.record(stream)
        torch.cuda.current_stream().wait_event(evt)
        out = gpu_dst.cpu()
    assert torch.allclose(out.float(), ref.float())

    # Synchronous non_blocking=False on default stream allows immediate source overwrite.
    gpu_sync = torch.empty((256, 256), dtype=torch.float32, device="cuda")
    host_buf = torch.empty((256, 256), dtype=torch.float32, pin_memory=True)
    expected = torch.arange(256 * 256, dtype=torch.float32, device="cpu").reshape(256, 256)
    host_buf.copy_(expected)
    gpu_sync.copy_(host_buf, non_blocking=False)
    host_buf.fill_(-1.0)
    np.testing.assert_array_equal(gpu_sync.cpu().numpy(), expected.numpy())


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_async_h2d_temporary_pinned_source_lifetime():
    """Dropping a temporary pinned source immediately after non_blocking=True copy_
    and immediately allocating and overwriting another pinned buffer keeps transferred values intact."""
    shape = (1024, 1024)  # 4 MB per transfer
    stream = torch.cuda.Stream()
    gpu_dst = torch.empty(shape, dtype=torch.float32, device="cuda")

    with torch.no_grad():
        for i in range(32):
            val = float(i + 1)
            tmp = torch.empty(shape, dtype=torch.float32, pin_memory=True)
            tmp.fill_(val)
            with torch.cuda.stream(stream):
                gpu_dst.copy_(tmp, non_blocking=True)
            # Drop tmp immediately; pool reuse must wait until the stream finishes reading it.
            del tmp
            scratch = torch.empty(shape, dtype=torch.float32, pin_memory=True)
            scratch.fill_(-999.0)
            stream.synchronize()
            got_min = float(gpu_dst.min().item())
            got_max = float(gpu_dst.max().item())
            assert got_min == val and got_max == val, (
                f"iter {i}: transferred value mismatch (min={got_min}, max={got_max}, expected={val})"
            )
            del scratch


def test_copy_non_bool_rejected_overlap_autograd_broadcast_and_views():
    """copy_ rejects non-bool non_blocking without calling __bool__, rejects partial overlap,
    enforces autograd, and handles broadcasting and views."""

    class _CountingBool:
        def __init__(self, val):
            self.val = val
            self.calls = 0

        def __bool__(self):
            self.calls += 1
            return self.val

    devices = ("cpu", "cuda") if _HAS_CUDA else ("cpu",)
    for d in devices:
        for bad in (1, 0, None, "true", _CountingBool(True)):
            dst = torch.zeros((4,), dtype=torch.float32, device=d)
            src = torch.ones((4,), dtype=torch.float32, device=d)
            with pytest.raises(TypeError):
                dst.copy_(src, bad)
            np.testing.assert_array_equal(dst.cpu().numpy(), np.zeros((4,), dtype=np.float32))
            if isinstance(bad, _CountingBool):
                assert bad.calls == 0

            bad_kw = _CountingBool(True) if isinstance(bad, _CountingBool) else bad
            with pytest.raises(TypeError):
                dst.copy_(src, non_blocking=bad_kw)
            np.testing.assert_array_equal(dst.cpu().numpy(), np.zeros((4,), dtype=np.float32))
            if isinstance(bad_kw, _CountingBool):
                assert bad_kw.calls == 0

        # Self-copy, exact same view, and disjoint slices succeed.
        a = torch.arange(8, dtype=torch.float32, device=d)
        a.copy_(a)
        np.testing.assert_array_equal(a.cpu().numpy(), np.arange(8, dtype=np.float32))
        a.view(8).copy_(a)
        np.testing.assert_array_equal(a.cpu().numpy(), np.arange(8, dtype=np.float32))
        a[:4].copy_(a[4:])
        np.testing.assert_array_equal(a.cpu().numpy(), [4, 5, 6, 7, 4, 5, 6, 7])

        # Partially overlapping slices raise RuntimeError (matching PyTorch 2.11).
        for slice_fn in (
            lambda t: t[1:].copy_(t[:-1]),
            lambda t: t[:-1].copy_(t[1:]),
            lambda t: t[2:6].copy_(t[1:5]),
        ):
            ov = torch.arange(8, dtype=torch.float32, device=d)
            with pytest.raises(RuntimeError):
                slice_fn(ov)

    dev = "cuda" if _HAS_CUDA else "cpu"
    # Broadcast copy_ with valid bool non_blocking
    dst = torch.zeros((4, 8), dtype=torch.float32, device=dev)
    src = torch.arange(8, dtype=torch.float32, device=dev).reshape(1, 8)
    dst.copy_(src, non_blocking=True)
    np.testing.assert_allclose(dst.cpu().numpy(), np.broadcast_to(src.cpu().numpy(), (4, 8)))

    # Leaf with requires_grad=True raises RuntimeError on in-place copy_
    leaf = torch.zeros((4,), dtype=torch.float32, device=dev, requires_grad=True)
    with pytest.raises(RuntimeError):
        leaf.copy_(torch.ones((4,), dtype=torch.float32, device=dev))

    # Non-leaf differentiable copy_ propagates gradient to source
    base = torch.zeros((4,), dtype=torch.float32, device=dev)
    non_leaf = base + 1.0
    grad_src = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=dev, requires_grad=True)
    non_leaf.copy_(grad_src)
    (non_leaf * 2.0).sum().backward()
    assert grad_src.grad is not None
    np.testing.assert_allclose(grad_src.grad.cpu().numpy(), [2.0, 2.0, 2.0, 2.0])

    # Cross-dtype copy_
    dst_f32 = torch.zeros((4, 4), dtype=torch.float32, device=dev)
    src_f16 = torch.full((4, 4), 2.5, dtype=torch.float16, device=dev)
    dst_f32.copy_(src_f16)
    np.testing.assert_allclose(dst_f32.cpu().numpy(), np.full((4, 4), 2.5, dtype=np.float32))

    # View slice copy_ updates underlying base and bumps version
    mat = torch.zeros((4, 4), dtype=torch.float32, device=dev)
    row_view = mat[1:3]
    ver_before = mat._autograd_version()
    row_view.copy_(torch.full((2, 4), 7.0, dtype=torch.float32, device=dev))
    assert mat._autograd_version() > ver_before
    expected_mat = np.zeros((4, 4), dtype=np.float32)
    expected_mat[1:3] = 7.0
    np.testing.assert_array_equal(mat.cpu().numpy(), expected_mat)

    # CPU-to-CPU fast copy with pending CPU source
    cpu_dst = torch.zeros((16, 16), dtype=torch.float32, device="cpu")
    cpu_pending = torch.arange(256, dtype=torch.float32, device="cpu").reshape(16, 16) + 1.0
    cpu_dst.copy_(cpu_pending)
    np.testing.assert_array_equal(cpu_dst.numpy(), cpu_pending.numpy())

    # 0-element and 0-d copy_
    z_dst = torch.empty((0, 4), dtype=torch.float32, device=dev)
    z_src = torch.empty((0, 4), dtype=torch.float32, device=dev)
    z_dst.copy_(z_src)
    s_dst = torch.tensor(0.0, dtype=torch.float32, device=dev)
    s_dst.copy_(torch.tensor(5.5, dtype=torch.float32, device=dev))
    assert float(s_dst.item()) == pytest.approx(5.5)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_cuda_fast_copy_10k_iterations_no_leak():
    """10k iterations of non_blocking H2D and CPU fast copy leak neither refs nor VRAM."""
    cpu_src = torch.empty((256,), dtype=torch.float32, pin_memory=True)
    cpu_src.fill_(1.25)
    cpu_dst = torch.empty((256,), dtype=torch.float32, pin_memory=True)
    gpu_dst = torch.empty((256,), dtype=torch.float32, device="cuda")

    with torch.no_grad():
        for _ in range(32):
            gpu_dst.copy_(cpu_src, non_blocking=True)
            cpu_dst.copy_(cpu_src)
        torch.cuda.synchronize()
        gc.collect()
        jt.gc()
        mem_before = torch.cuda.memory_allocated()
        ref_src = sys.getrefcount(cpu_src)
        ref_dst = sys.getrefcount(gpu_dst)

        for _ in range(10000):
            gpu_dst.copy_(cpu_src, non_blocking=True)
            cpu_dst.copy_(cpu_src)
        torch.cuda.synchronize()
        gc.collect()
        jt.gc()

        assert sys.getrefcount(cpu_src) == ref_src
        assert sys.getrefcount(gpu_dst) == ref_dst
        assert torch.cuda.memory_allocated() == mem_before
        assert float(gpu_dst[0].item()) == pytest.approx(1.25)


# ---------------------------------------------------------------------------
# 3. Zero-Copy .numpy() & Pending CPU Copy Safety
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_to_memory_format_contiguous_and_numpy_zero_copy():
    """_to(memory_format=contiguous_format) + zero-copy .numpy() parity, safety, and VRAM release."""
    x = torch.randn((4, 8, 16, 3), device="cuda", dtype=torch.float32)
    xt = x.permute(0, 3, 1, 2)
    assert not xt.is_contiguous()
    xc = xt.to(device="cpu", dtype=torch.float32, memory_format=torch.contiguous_format)
    assert xc.is_contiguous()
    arr = xc.numpy()
    expected = np.transpose(x.cpu().numpy(), (0, 3, 1, 2))
    np.testing.assert_allclose(arr, expected, rtol=1e-5, atol=1e-5)

    # Mutating returned numpy array must leave the live GPU tensor unchanged.
    snap = x.numpy().copy()
    arr_mut = x.numpy()
    arr_mut[...] = -12345.0
    np.testing.assert_array_equal(x.numpy(), snap)

    # Pending CPU copy mutated in-place before .numpy() must reflect the mutation!
    g = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
    c = g.cpu()
    c.add_(10.0)
    np.testing.assert_allclose(c.numpy(), [11.0, 12.0, 13.0, 14.0])

    # Original GPU tensor mutated in-place after c = g.cpu() must leave c.numpy() unchanged.
    g2 = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
    c2 = g2.cpu()
    g2.add_(100.0)
    np.testing.assert_allclose(c2.numpy(), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(g2.numpy(), [101.0, 102.0, 103.0, 104.0])

    # Releasing GPU tensor after c = g.cpu(); c.sync() must release GPU VRAM (no strong-ref leak).
    torch.cuda.synchronize()
    gc.collect()
    jt.gc()
    base_vram = torch.cuda.memory_allocated()
    big_gpu = torch.ones((1024, 1024), device="cuda", dtype=torch.float32)  # 4 MB
    big_gpu.sync()
    assert torch.cuda.memory_allocated() >= base_vram + 4 * 1024 * 1024
    big_cpu = big_gpu.cpu()
    del big_gpu
    big_cpu.sync()
    gc.collect()
    jt.gc()
    assert torch.cuda.memory_allocated() == base_vram
    assert float(big_cpu[0, 0].item()) == 1.0

    # Edge dtypes & shapes: 0-d, 0-element, bf16, force=True
    s0 = torch.tensor(42.0, device="cuda", dtype=torch.float32)
    a0 = s0.cpu().numpy()
    assert a0.shape == () and float(a0) == 42.0
    ze = torch.empty((0, 5), device="cuda", dtype=torch.float32)
    assert ze.cpu().numpy().shape == (0, 5)
    bf = torch.tensor([1.5, -2.0], device="cuda", dtype=torch.bfloat16)
    np.testing.assert_allclose(bf.cpu().numpy(), [1.5, -2.0], rtol=1e-2, atol=1e-2)
    rg = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
    np.testing.assert_allclose(rg.cpu().numpy(force=True), [3.0, 4.0])


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_numpy_zero_copy_10k_iterations_no_leak():
    """10k iterations of GPU .numpy() PyCapsule export leak no refs/memory and keep views valid."""
    x = torch.arange(64, dtype=torch.float32, device="cuda")
    x.sync()
    # Check capsule ownership keeps sliced view valid after parent array is dropped.
    arr = x.numpy()
    view = arr[10:20]
    del arr
    gc.collect()
    np.testing.assert_array_equal(view, np.arange(10, 20, dtype=np.float32))
    del view

    ref_before = sys.getrefcount(x)
    for _ in range(10000):
        a = x.numpy()
        assert a.shape == (64,)
        del a
    gc.collect()
    assert sys.getrefcount(x) == ref_before


# ---------------------------------------------------------------------------
# 4. _to(memory_format=...), _set_, _true_division, _tensor_pow
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_to_memory_format_combos():
    """_to(memory_format=...) matches PyTorch across contiguous_format and preserve_format."""
    x = torch.randn((2, 3, 4, 5), device="cuda", dtype=torch.float32)
    xt = x.permute(0, 3, 1, 2)
    assert not xt.is_contiguous()

    # GPU non-contiguous -> GPU contiguous_format
    y_gpu = xt.to(memory_format=torch.contiguous_format)
    assert y_gpu.device.type == "cuda"
    assert y_gpu.is_contiguous()
    np.testing.assert_allclose(y_gpu.cpu().numpy(), np.transpose(x.cpu().numpy(), (0, 3, 1, 2)), atol=1e-5)

    # GPU non-contiguous -> GPU dtype cast + contiguous_format
    y_f16 = xt.to(dtype=torch.float16, memory_format=torch.contiguous_format)
    assert y_f16.device.type == "cuda"
    assert y_f16.dtype == torch.float16
    assert y_f16.is_contiguous()

    # GPU non-contiguous -> preserve_format stays non-contiguous
    y_pres = xt.to(memory_format=torch.preserve_format)
    assert not y_pres.is_contiguous()

    # CPU non-contiguous -> GPU contiguous_format (copy=True and copy=False)
    xc_t = x.cpu().permute(0, 3, 1, 2)
    assert not xc_t.is_contiguous()
    for copy_flag in (False, True):
        yg = xc_t.to(device="cuda", memory_format=torch.contiguous_format, copy=copy_flag)
        assert yg.device.type == "cuda"
        assert yg.is_contiguous()
        np.testing.assert_allclose(yg.cpu().numpy(), np.transpose(x.cpu().numpy(), (0, 3, 1, 2)), atol=1e-5)


def test_truediv_scalar_device_and_pow_square_parity():
    """_true_division CPU 0-d promotion matches PyTorch 2.11, and pow(2) matches x*x."""
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        a = torch.tensor([-2.5, 0.0, 3.0], dtype=dt, device="cpu", requires_grad=True)
        p = a.pow(2)
        p.sum().backward()
        a2 = torch.tensor([-2.5, 0.0, 3.0], dtype=dt, device="cpu", requires_grad=True)
        m = a2 * a2
        m.sum().backward()
        np.testing.assert_allclose(p.float().detach().numpy(), m.float().detach().numpy())
        np.testing.assert_allclose(a.grad.float().numpy(), a2.grad.float().numpy())

    # Integer ** float still promotes to float (must not take float square shortcut)
    ai = torch.tensor([2, 3], dtype=torch.int64, device="cpu")
    pi = ai.pow(2.0)
    assert pi.dtype.is_floating_point
    np.testing.assert_allclose(pi.numpy(), [4.0, 9.0])

    if _HAS_CUDA:
        t_gpu = torch.tensor([4.0, 6.0], device="cuda", dtype=torch.float32)
        s_cpu = torch.tensor(2.0, device="cpu", dtype=torch.float32)
        r1 = t_gpu / s_cpu
        r2 = s_cpu / t_gpu
        assert r1.device.type == "cuda"
        assert r2.device.type == "cuda"
        np.testing.assert_allclose(r1.cpu().numpy(), [2.0, 3.0])
        np.testing.assert_allclose(r2.cpu().numpy(), [0.5, 1.0 / 3.0], rtol=1e-5)

        s_gpu = torch.tensor(2.0, device="cuda", dtype=torch.float32)
        r3 = s_gpu / s_cpu
        assert r3.device.type == "cuda"
        assert float(r3.item()) == pytest.approx(1.0)

        # PyTorch 2.11 refuses cpu_1d / gpu_0d (CUDA scalar must NOT silently migrate to CPU)
        t_cpu = torch.tensor([4.0, 6.0], device="cpu", dtype=torch.float32)
        with pytest.raises(RuntimeError):
            _ = t_cpu / s_gpu


def test_set_contiguous_empty_and_0d_storage():
    """Tensor.set_ handles contiguous storage fast path, 0-d scalar, 0-elem, and strided views."""
    dev = "cuda" if _HAS_CUDA else "cpu"
    src = torch.arange(12, dtype=torch.float32, device=dev)
    dst = torch.empty((0,), dtype=torch.float32, device=dev)
    dst.set_(src.untyped_storage(), 0, (3, 4), (4, 1))
    np.testing.assert_array_equal(dst.cpu().numpy(), np.arange(12, dtype=np.float32).reshape(3, 4))

    dst0d = torch.empty((0,), dtype=torch.float32, device=dev)
    dst0d.set_(src.untyped_storage(), 2, (), ())
    assert dst0d.ndim == 0 and float(dst0d.item()) == pytest.approx(2.0)

    dst_empty = torch.empty((0,), dtype=torch.float32, device=dev)
    dst_empty.set_(src.untyped_storage(), 0, (0, 4), (4, 1))
    assert tuple(dst_empty.shape) == (0, 4)

    dst_strided = torch.empty((0,), dtype=torch.float32, device=dev)
    dst_strided.set_(src.untyped_storage(), 0, (2, 3), (6, 2))
    np.testing.assert_array_equal(dst_strided.cpu().numpy(), np.array([[0, 2, 4], [6, 8, 10]], dtype=np.float32))


# ---------------------------------------------------------------------------
# 5. GraphReplay Unaliased In-Place Chains, Frozen Dataclasses & index_add_
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_graph_replay_repeated_unaliased_inplace_add_and_frozen_dataclass():
    """Repeated `xs += block(x)` and nested frozen dataclass inputs capture and replay cleanly."""

    @dataclass(frozen=True)
    class _Sub:
        bias: float

    @dataclass(frozen=True)
    class _Cfg:
        scale: float
        iters: int
        nested: tuple

    class _AddChain(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(16, 16) * 0.1)
            self.w2 = nn.Parameter(torch.randn(16, 16) * 0.1)

        def forward(self, x, cfg: _Cfg):
            xs = None
            for _ in range(cfg.iters):
                y = F.linear(x, self.w1) + F.linear(x, self.w2)
                if xs is None:
                    xs = y
                else:
                    xs += y
            return (xs + cfg.nested[0].bias) * cfg.scale

    mod = _AddChain().to("cuda").eval()
    cfg_a = _Cfg(scale=0.5, iters=3, nested=(_Sub(0.25), (1, 2)))
    cfg_b = _Cfg(scale=0.25, iters=3, nested=(_Sub(0.5), (1, 2)))
    x0 = torch.randn((8, 16), device="cuda", dtype=torch.float32)
    x1 = torch.randn((8, 16), device="cuda", dtype=torch.float32)

    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        ref0 = mod(x0, cfg_a).clone()
        ref1 = mod(x1, cfg_a).clone()
        ref_b = mod(x1, cfg_b).clone()

    rep = jt.graph_replay(mod)
    with torch.no_grad():
        for _ in range(4):
            y0 = rep(x0, cfg_a)
        y1 = rep(x1, cfg_a)
        yb = rep(x1, cfg_b)

    assert rep.refused is None, f"unexpected refusal: {rep.refused}"
    assert rep.stats["captured"] >= 2
    assert rep.stats["replayed"] >= 3
    assert torch.allclose(y0, ref0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y1, ref1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(yb, ref_b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_graph_replay_frozen_dataclass_uninitialized_and_cyclic_safe():
    """Incomplete or cyclic frozen dataclasses do not crash _is_frozen_value_dataclass."""
    from jittor._runtime.graph_replay import _is_frozen_value_dataclass

    @dataclass(frozen=True)
    class _Uninit:
        a: int
        b: int = field(init=False)

    u = _Uninit(1)
    assert not _is_frozen_value_dataclass(u)

    @dataclass(frozen=True)
    class _Node:
        child: object = None

    cyc = _Node()
    object.__setattr__(cyc, "child", cyc)
    assert not _is_frozen_value_dataclass(cyc)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_graph_replay_index_add_inplace():
    """index_add_ inside GraphReplay stays pure graph and matches eager parity across inputs."""

    class _IdxAdd(nn.Module):
        def forward(self, x, idx, src):
            out = x + 1.0
            out.index_add_(0, idx, src)
            return out

    mod = _IdxAdd().eval()
    x0 = torch.randn((8, 16), device="cuda", dtype=torch.float32)
    idx0 = torch.tensor([0, 2, 2, 5], device="cuda", dtype=torch.long)
    src0 = torch.randn((4, 16), device="cuda", dtype=torch.float32)
    x1 = torch.randn((8, 16), device="cuda", dtype=torch.float32)
    idx1 = torch.tensor([1, 3, 3, 7], device="cuda", dtype=torch.long)
    src1 = torch.randn((4, 16), device="cuda", dtype=torch.float32)

    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        ref0 = mod(x0, idx0, src0).clone()
        ref1 = mod(x1, idx1, src1).clone()

    rep = jt.graph_replay(mod)
    with torch.no_grad():
        for _ in range(3):
            out0 = rep(x0, idx0, src0)
        out1 = rep(x1, idx1, src1)
    assert rep.refused is None, f"unexpected refusal: {rep.refused}"
    assert rep.stats["replayed"] >= 2
    assert torch.allclose(out0, ref0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out1, ref1, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_graph_replay_refuses_module_buffer_and_input_mutation():
    """Mutating a module buffer or input argument in-place must refuse GraphReplay."""

    class _MutBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("counter", torch.zeros((4,), device="cuda"))

        def forward(self, x):
            self.counter += 1.0
            return x + self.counter

    mod_buf = _MutBuf().eval()
    x = torch.ones((4,), device="cuda")
    rep_buf = jt.graph_replay(mod_buf)
    with torch.no_grad():
        y1 = rep_buf(x)
        y2 = rep_buf(x)
    assert rep_buf.refused is not None
    np.testing.assert_allclose(y1.cpu().numpy(), [2.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(y2.cpu().numpy(), [3.0, 3.0, 3.0, 3.0])

    class _MutArg(nn.Module):
        def forward(self, x):
            x += 1.0
            return x * 2.0

    mod_arg = _MutArg().eval()
    rep_arg = jt.graph_replay(mod_arg)
    a = torch.ones((4,), device="cuda")
    with torch.no_grad():
        r1 = rep_arg(a)
        r2 = rep_arg(a)
    assert rep_arg.refused is not None
    np.testing.assert_allclose(r1.cpu().numpy(), [4.0, 4.0, 4.0, 4.0])
    np.testing.assert_allclose(r2.cpu().numpy(), [6.0, 6.0, 6.0, 6.0])


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_inplace_autograd_saved_tensor_and_alias_guards():
    """Autograd saved-tensor version checks and alias semantics remain intact after PR-2."""
    # 1. Saved-tensor in-place mutation during grad mode raises RuntimeError on backward.
    x = torch.randn((4, 4), device="cuda", requires_grad=True)
    y = x.relu()
    z = y * y
    y.add_(1.0)
    with pytest.raises(RuntimeError):
        z.sum().backward()

    # 2. Aliased tensor under no_grad still observes in-place updates on base.
    with torch.no_grad():
        a = torch.ones((4, 4), device="cuda")
        v = a.view(16)
        a.add_(3.0)
        np.testing.assert_allclose(v.cpu().numpy(), np.full(16, 4.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# 6. Sequential safetensors.py Reader
# ---------------------------------------------------------------------------


def test_safetensors_sequential_readinto_roundtrip_dtypes_empty_and_slice():
    """Sequential readinto handles all dtypes, out-of-order offsets, 0-byte tensors, slicing, and CUDA."""
    from safetensors.torch import load, load_file, safe_open

    f32 = np.arange(32 * 64, dtype=np.float32).reshape(32, 64) / 100.0
    f64 = np.linspace(-1.0, 1.0, 12, dtype=np.float64).reshape(3, 4)
    f16 = np.arange(16, dtype=np.float16).reshape(4, 4)
    bf_f32 = np.arange(16 * 32, dtype=np.float32).reshape(16, 32) / 50.0
    bf_u16 = (bf_f32.view(np.uint32) >> 16).astype(np.uint16)
    i64 = np.arange(-10, 10, dtype=np.int64)
    i32 = np.arange(8, dtype=np.int32)
    u8 = np.arange(16, dtype=np.uint8)
    bl = np.array([True, False, True, True], dtype=np.bool_)
    scalar_f32 = np.array(7.5, dtype=np.float32)

    # Out-of-alphabetical offset order + 0-byte empty F32 & BF16 tensors + 0-d scalar.
    parts = [
        ("z_bf16", "BF16", [16, 32], bf_u16.tobytes()),
        ("empty_f32", "F32", [0, 4], b""),
        ("a_f32", "F32", [32, 64], f32.tobytes()),
        ("empty_bf16", "BF16", [0, 4], b""),
        ("s_scalar", "F32", [], scalar_f32.tobytes()),
        ("m_i64", "I64", [20], i64.tobytes()),
        ("f64", "F64", [3, 4], f64.tobytes()),
        ("f16", "F16", [4, 4], f16.tobytes()),
        ("i32", "I32", [8], i32.tobytes()),
        ("u8", "U8", [16], u8.tobytes()),
        ("bl", "BOOL", [4], bl.tobytes()),
    ]

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "test.safetensors")
        _write_safetensors_file(path, parts, metadata={"format": "pt"})

        loaded = load_file(path, device="cpu")
        assert set(loaded.keys()) == {p[0] for p in parts}
        np.testing.assert_allclose(loaded["a_f32"].numpy(), f32)
        np.testing.assert_allclose(loaded["f64"].numpy(), f64)
        np.testing.assert_allclose(loaded["f16"].numpy(), f16)
        assert loaded["z_bf16"].dtype == torch.bfloat16
        expected_bf16 = (bf_u16.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(loaded["z_bf16"].float().numpy(), expected_bf16)
        np.testing.assert_array_equal(loaded["m_i64"].numpy(), i64)
        np.testing.assert_array_equal(loaded["i32"].numpy(), i32)
        np.testing.assert_array_equal(loaded["u8"].numpy(), u8)
        np.testing.assert_array_equal(loaded["bl"].numpy(), bl)
        assert tuple(loaded["empty_f32"].shape) == (0, 4)
        assert loaded["empty_f32"].dtype == torch.float32
        assert tuple(loaded["empty_bf16"].shape) == (0, 4)
        assert loaded["empty_bf16"].dtype == torch.bfloat16
        assert loaded["s_scalar"].ndim == 0 and float(loaded["s_scalar"].item()) == pytest.approx(7.5)

        # device="cpu:0" also stays on CPU
        loaded_cpu0 = load_file(path, device="cpu:0")
        assert loaded_cpu0["a_f32"].device.type == "cpu"

        # load(bytes) round-trip
        with open(path, "rb") as fh:
            raw_bytes = fh.read()
        loaded_bytes = load(raw_bytes)
        np.testing.assert_allclose(loaded_bytes["a_f32"].numpy(), f32)

        # safe_open + get_slice (contiguous row slice, non-contiguous stride slice, Ellipsis)
        with safe_open(path, framework="pt", device="cpu") as f:
            assert f.metadata() == {"format": "pt"}
            sl = f.get_slice("a_f32")
            assert sl.get_shape() == [32, 64]
            assert sl.get_dtype() == "F32"
            np.testing.assert_allclose(sl[4:10].numpy(), f32[4:10])
            np.testing.assert_allclose(sl[:, ::2].numpy(), f32[:, ::2])
            np.testing.assert_allclose(sl[...].numpy(), f32)
            sl_bf = f.get_slice("z_bf16")
            np.testing.assert_allclose(sl_bf[2:5].float().numpy(), expected_bf16[2:5])

        if _HAS_CUDA:
            loaded_gpu = load_file(path, device="cuda:0")
            assert loaded_gpu["a_f32"].device.type == "cuda"
            assert loaded_gpu["z_bf16"].device.type == "cuda"
            np.testing.assert_allclose(loaded_gpu["a_f32"].cpu().numpy(), f32)
            np.testing.assert_allclose(loaded_gpu["z_bf16"].float().cpu().numpy(), expected_bf16)


def test_safetensors_invalid_header_and_range_raise():
    """Truncated, malformed, mismatched-length, and out-of-range safetensors headers raise cleanly."""
    from safetensors import SafetensorError
    from safetensors.torch import load_file, safe_open

    with tempfile.TemporaryDirectory() as td:
        # 1. File smaller than 8-byte header prefix
        p1 = os.path.join(td, "short.safetensors")
        with open(p1, "wb") as fh:
            fh.write(b"\x01\x02")
        with pytest.raises((SafetensorError, ValueError)):
            load_file(p1)

        # 2. Header length larger than file
        p2 = os.path.join(td, "huge_hdr.safetensors")
        with open(p2, "wb") as fh:
            fh.write(struct.pack("<Q", 1024 * 1024) + b"{}")
        with pytest.raises((SafetensorError, ValueError)):
            load_file(p2)

        # 3. Offset range exceeds file size
        p3 = os.path.join(td, "range_exceeds.safetensors")
        hdr3 = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
        with open(p3, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr3)) + hdr3 + b"\x00" * 8)
        with pytest.raises((SafetensorError, ValueError)):
            load_file(p3)

        # 4. Shape vs byte-length mismatch in header
        p4 = os.path.join(td, "mismatch.safetensors")
        hdr4 = json.dumps({"w": {"dtype": "F32", "shape": [10], "data_offsets": [0, 8]}}).encode()
        with open(p4, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr4)) + hdr4 + b"\x00" * 8)
        with pytest.raises((SafetensorError, ValueError)):
            load_file(p4)

        # 5. Inverted offsets (start > end)
        p5 = os.path.join(td, "inverted.safetensors")
        hdr5 = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}).encode()
        with open(p5, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr5)) + hdr5 + b"\x00" * 16)
        with pytest.raises((SafetensorError, ValueError)):
            load_file(p5)

        # 6. File truncated after open -> EOFError on get_tensor
        p6 = os.path.join(td, "shrunk.safetensors")
        _write_safetensors_file(p6, [("w", "F32", [16], b"\x00" * 64)])
        with safe_open(p6, framework="pt", device="cpu") as f:
            os.truncate(p6, 8)
            with pytest.raises(EOFError):
                f.get_tensor("w")


def test_safetensors_file_handle_closed_on_exit_and_exception():
    """safe_open closes its kept-open file handle on both normal exit and exceptions."""
    from safetensors.torch import safe_open

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "fh.safetensors")
        _write_safetensors_file(path, [("w", "F32", [4], np.ones(4, dtype=np.float32).tobytes())])

        # Normal exit
        with safe_open(path, framework="pt", device="cpu") as f:
            fh = f._owned_fh
            assert fh is not None and not fh.closed
            _ = f.get_tensor("w")
        assert fh.closed
        assert f._owned_fh is None

        # Exception inside context manager
        with pytest.raises(RuntimeError, match="boom"):
            with safe_open(path, framework="pt", device="cpu") as f2:
                fh2 = f2._owned_fh
                assert fh2 is not None and not fh2.closed
                raise RuntimeError("boom")
        assert fh2.closed
        assert f2._owned_fh is None
