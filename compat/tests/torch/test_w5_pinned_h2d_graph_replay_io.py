"""Regression and stress tests for Wave 5 PR-2:
pinned host allocator, async H2D DMA, zero-copy .numpy(), GraphReplay unaliased
in-place chains / index_add_ / frozen dataclasses, and sequential safetensors IO.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import InitVar, dataclass, field
import gc
import json
import os
import struct
from _helpers.child_process import run_python_child
import sys
import tempfile

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


_HAS_CUDA = torch.cuda.is_available()
_HAS_NVIDIA_CUDA = _HAS_CUDA and bool(getattr(jt.compiler, "is_cuda", False))
_HAS_PINNED_MEMORY = (not _HAS_CUDA) or _HAS_NVIDIA_CUDA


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


@pytest.mark.skipif(not _HAS_PINNED_MEMORY, reason="pinned host allocator requires CPU-only or NVIDIA CUDA")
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


@pytest.mark.skipif(not _HAS_PINNED_MEMORY, reason="pinned host allocator requires CPU-only or NVIDIA CUDA")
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


@pytest.mark.skipif(not _HAS_PINNED_MEMORY, reason="pinned host allocator requires CPU-only or NVIDIA CUDA")
def test_pin_memory_preserves_noncontiguous_strides_and_rejects_broadcast():
    """pin_memory() preserves strides of transposed/stepped/interleaved/singleton views
    and rejects zero-stride broadcast views, matching PyTorch 2.11."""
    flat = torch.arange(24, dtype=torch.float32, device="cpu")
    base = flat.reshape(4, 6)
    cases = [
        base.t(),
        base.reshape(2, 3, 4).permute(0, 2, 1),
        torch.arange(20, dtype=torch.float32, device="cpu")[::2],
        base[:, ::2],
        base[1:3, 1:5],
        flat.as_strided((3, 2), (2, 3), 0),
        flat.as_strided((3, 3), (1, 1), 0),
        flat.as_strided((2, 1, 3), (3, 10, 1), 0),
        flat.as_strided((1, 4), (0, 1), 0),
    ]
    for src in cases:
        pinned = src.pin_memory()
        assert pinned.is_pinned()
        assert pinned.device.type == "cpu"
        assert tuple(pinned.shape) == tuple(src.shape)
        assert pinned.stride() == src.stride()
        np.testing.assert_array_equal(pinned.numpy(), src.numpy())

    # Zero-stride broadcast view (size > 1 with stride 0) raises RuntimeError like PyTorch 2.11.
    expanded = torch.arange(4, dtype=torch.float32, device="cpu").unsqueeze(0).expand(3, 4)
    with pytest.raises(RuntimeError):
        expanded.pin_memory()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="requires NVIDIA CUDA (libcudart)")
def test_pin_memory_grad_tracked_physically_pinned_before_first_gpu_kernel():
    """In a fresh process before any GPU kernel runs, gradient-tracked .pin_memory()
    must allocate physical page-locked host memory (cudaMemoryTypeHost) and preserve grads."""
    script = """
import ctypes, glob, os, sys
import numpy as np
import torch

cudart = None
for cand in [None, "libcudart.so", "libcudart.so.13", "libcudart.so.12"] + glob.glob(
    os.path.join(sys.prefix, "lib", "python*", "site-packages", "nvidia", "*", "lib", "libcudart.so*")
):
    try:
        lib = ctypes.CDLL(cand)
        if hasattr(lib, "cudaPointerGetAttributes"):
            cudart = lib
            break
    except OSError:
        continue
assert cudart is not None, "libcudart not found"

class CudaPointerAttributes(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("devicePointer", ctypes.c_void_p),
        ("hostPointer", ctypes.c_void_p),
        ("reserved", ctypes.c_long * 8),
    ]

def ptr_type(t):
    attr = CudaPointerAttributes()
    rc = cudart.cudaPointerGetAttributes(ctypes.byref(attr), ctypes.c_void_p(int(t._mem_ptr_now)))
    return rc, attr.type

# 1. Ordinary CPU tensor before GPU launch is pageable and is_pinned() == False.
x = torch.randn((4, 6), dtype=torch.float32, device="cpu", requires_grad=True)
x.sync(False, False)
assert not x.is_pinned()
rc_x, ty_x = ptr_type(x)
assert ty_x == 0, f"expected pageable source before GPU launch, got rc={rc_x} type={ty_x}"

# 2. Gradient-tracked contiguous .pin_memory() is physically pinned (type == 1) and differentiable.
p = x.pin_memory()
assert p.is_pinned()
assert p.requires_grad
assert p.stride() == x.stride()
rc_p, ty_p = ptr_type(p)
assert rc_p == 0 and ty_p == 1, f"expected cudaMemoryTypeHost (1), got rc={rc_p} type={ty_p}"
(p * 3.0).sum().backward()
np.testing.assert_allclose(x.grad.numpy(), np.full((4, 6), 3.0, dtype=np.float32))

# 3. Gradient-tracked transposed .pin_memory() is physically pinned, keeps strides, and differentiates.
x2 = torch.randn((4, 6), dtype=torch.float32, device="cpu", requires_grad=True)
xt = x2.t()
pt = xt.pin_memory()
assert pt.is_pinned()
assert pt.requires_grad
assert pt.stride() == xt.stride()
rc_pt, ty_pt = ptr_type(pt)
assert rc_pt == 0 and ty_pt == 1, f"expected cudaMemoryTypeHost (1) for transposed grad tensor, got rc={rc_pt} type={ty_pt}"
(pt * 2.0).sum().backward()
np.testing.assert_allclose(x2.grad.numpy(), np.full((4, 6), 2.0, dtype=np.float32))

# 4. Factory pin_memory=True allocations before GPU launch are also physically pinned.
e = torch.empty((4, 6), dtype=torch.float32, device="cpu", pin_memory=True)
assert e.is_pinned()
rc_e, ty_e = ptr_type(e)
assert rc_e == 0 and ty_e == 1, f"expected cudaMemoryTypeHost (1) for empty(pin_memory=True), got rc={rc_e} type={ty_e}"
z = torch.zeros((4, 6), dtype=torch.float32, device="cpu", pin_memory=True, requires_grad=True)
assert z.is_pinned() and z.requires_grad
rc_z, ty_z = ptr_type(z)
assert rc_z == 0 and ty_z == 1, f"expected cudaMemoryTypeHost (1) for zeros(pin_memory=True, requires_grad=True), got rc={rc_z} type={ty_z}"

# 5. torch.tensor(..., pin_memory=True) before GPU launch is also physically pinned.
t1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cpu", pin_memory=True)
assert t1.is_pinned() and t1.is_leaf
rc_t1, ty_t1 = ptr_type(t1)
assert rc_t1 == 0 and ty_t1 == 1, f"expected cudaMemoryTypeHost (1) for tensor(pin_memory=True), got rc={rc_t1} type={ty_t1}"
t2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu", pin_memory=True, requires_grad=True)
assert t2.is_pinned() and t2.requires_grad and t2.is_leaf
rc_t2, ty_t2 = ptr_type(t2)
assert rc_t2 == 0 and ty_t2 == 1, f"expected cudaMemoryTypeHost (1) for tensor(pin_memory=True, requires_grad=True), got rc={rc_t2} type={ty_t2}"
(t2 * 4.0).sum().backward()
np.testing.assert_allclose(t2.grad.numpy(), [4.0, 4.0])
t0 = torch.tensor(3.5, dtype=torch.float32, device="cpu", pin_memory=True)
assert t0.ndim == 0 and t0.is_pinned()
rc_t0, ty_t0 = ptr_type(t0)
assert rc_t0 == 0 and ty_t0 == 1
print("SUBPROCESS_PIN_OK")
"""
    proc = run_python_child(["-c", script], timeout=120)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SUBPROCESS_PIN_OK" in proc.stdout


@pytest.mark.parametrize("value,dtype", [
    (True, torch.bool), (37, torch.int64), (1.25, torch.float32),
    (2.5, torch.float64), (0.125, torch.bfloat16),
])
def test_pinned_scalar_preserves_dtype_and_value(value, dtype):
    scalar = torch.tensor(value, dtype=dtype, device="cpu", pin_memory=True)
    assert scalar.ndim == 0 and scalar.device.type == "cpu"
    assert scalar.is_pinned() and scalar.is_leaf and not scalar.requires_grad
    assert scalar.dtype == dtype and scalar.item() == value
    assert not torch.tensor(value, dtype=dtype, device="cpu").is_pinned()


@pytest.mark.skipif(not _HAS_PINNED_MEMORY, reason="pinned host allocator requires CPU-only or NVIDIA CUDA")
def test_tensor_constructor_pin_memory_parity():
    """torch.tensor(..., pin_memory=True) pins CPU tensors (including 0-d and requires_grad) and ignores CUDA."""
    t_def = torch.tensor([1.0, 2.0], pin_memory=True)
    assert t_def.device.type == "cpu"
    assert t_def.is_pinned()
    assert t_def.is_leaf

    t_grad = torch.tensor([1.0, 2.0], device="cpu", pin_memory=True, requires_grad=True)
    assert t_grad.is_pinned() and t_grad.requires_grad and t_grad.is_leaf
    (t_grad * 5.0).sum().backward()
    np.testing.assert_allclose(t_grad.grad.numpy(), [5.0, 5.0])

    t_0d = torch.tensor(3.0, device="cpu", pin_memory=True)
    assert t_0d.ndim == 0 and t_0d.is_pinned() and float(t_0d.item()) == pytest.approx(3.0)

    t_empty = torch.tensor([], device="cpu", pin_memory=True)
    assert t_empty.numel() == 0 and not t_empty.is_pinned()

    # PyTorch 2.11 rejects pin_memory=True when constructing from an existing Tensor/Var.
    existing_cpu = torch.tensor([1.0, 2.0], device="cpu")
    with pytest.raises(RuntimeError, match="Can't pin tensor constructed from a variable"):
        torch.tensor(existing_cpu, pin_memory=True)
    with pytest.raises(RuntimeError, match="Can't pin tensor constructed from a variable"):
        torch.tensor(t_def, pin_memory=True)
    with pytest.raises(RuntimeError, match="Can't pin tensor constructed from a variable"):
        torch.tensor(t_empty, pin_memory=True)
    # pin_memory=False and sequence of scalar tensors with pin_memory=True are allowed.
    t_copy = torch.tensor(existing_cpu, pin_memory=False)
    assert not t_copy.is_pinned()
    t_seq = torch.tensor([torch.tensor(1.0), torch.tensor(2.0)], device="cpu", pin_memory=True)
    assert t_seq.is_pinned()

    if _HAS_CUDA:
        t_cuda = torch.tensor([1.0, 2.0], device="cuda", pin_memory=True)
        assert t_cuda.device.type == "cuda" and not t_cuda.is_pinned()
        with pytest.raises(RuntimeError, match="Can't pin tensor constructed from a variable"):
            torch.tensor(t_cuda, pin_memory=True)
        with pytest.raises(RuntimeError, match="Can't pin tensor constructed from a variable"):
            torch.tensor(existing_cpu, device="cuda", pin_memory=True)


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="requires NVIDIA CUDA pinned host allocator")
def test_pin_memory_views_and_aliases_preserve_is_pinned_and_identity():
    """Zero-copy views/aliases of a pinned tensor stay is_pinned()==True and return self on pin_memory()."""
    # Ensure a GPU op has run so ambient CPU allocator state is exercised too.
    g = torch.ones((4,), device="cuda", dtype=torch.float32) + 1.0
    g.sync(False, False)
    ordinary_ones = torch.ones((4,), device="cpu", dtype=torch.float32)
    ordinary_ones.sync(False, False)
    ordinary_empty = torch.empty((4,), device="cpu", dtype=torch.float32)
    ordinary_empty.sync(False, False)
    assert not ordinary_ones.is_pinned()
    assert not ordinary_empty.is_pinned()

    p = torch.empty((2, 4), dtype=torch.float32, device="cpu", pin_memory=True)
    p.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
    x = torch.randn((2, 4), dtype=torch.float32, device="cpu", requires_grad=True)
    pg = x.pin_memory()
    idx = torch.tensor([0, 1], dtype=torch.long, device="cpu")

    pinned_views = [
        p.detach(),
        p[:, 1:3],
        p[1:],
        p.view(-1),
        p.t(),
        p[:1].expand(3, 4),
        p.as_strided((2, 2), (2, 1), 1),
        p.contiguous(),
        pg.detach(),
        pg[:, 1:3],
        pg.view(-1),
        pg.t(),
        pg[:1].expand(3, 4),
    ]
    for view in pinned_views:
        assert view.is_pinned(), f"expected is_pinned()==True for view shape={view.shape} stride={view.stride()}"
        assert view.pin_memory() is view

    # Dropping the original wrapper must keep live views pinned.
    v_live = p.t()
    del p
    gc.collect()
    assert v_live.is_pinned()
    assert v_live.pin_memory() is v_live

    non_pinned_copies = [
        v_live.clone(),
        v_live.reshape(-1),
        v_live.contiguous(),
        v_live + 1.0,
        v_live.to("cuda"),
        pg.clone(),
        pg.t().reshape(-1),
        pg[idx],
    ]
    for copy_t in non_pinned_copies:
        assert not copy_t.is_pinned(), f"expected is_pinned()==False for copy shape={copy_t.shape}"

    # Pinned residency survives subsequent allocator flag scopes.
    p_flag = torch.empty((2, 4), dtype=torch.float32, device="cpu", pin_memory=True)
    exp_flag = p_flag[:1].expand(3, 4)
    for flag_kw in (
        {"use_stat_allocator": 1},
        {"use_sfrl_allocator": 0},
        {"use_cuda_host_allocator": 0},
    ):
        with jt.flag_scope(**flag_kw):
            assert p_flag.is_pinned(), f"lost is_pinned under {flag_kw}"
            assert exp_flag.is_pinned(), f"expanded view lost is_pinned under {flag_kw}"
            assert exp_flag.pin_memory() is exp_flag, f"expanded view re-pinned under {flag_kw}"
    with jt.flag_scope(use_stat_allocator=1):
        p_stat = torch.empty((2, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        assert p_stat.is_pinned()
    assert p_stat.is_pinned()
    with jt.flag_scope(use_sfrl_allocator=0):
        p_nosfrl = torch.empty((2, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        assert p_nosfrl.is_pinned()
    assert p_nosfrl.is_pinned()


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


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="requires NVIDIA CUDA pinned host allocator")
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


@pytest.mark.skipif(
    not (_HAS_CUDA and not getattr(jt.compiler, "has_rocm", False)),
    reason="requires CUDA or ACL unaliased in-place GraphReplay deferral",
)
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
def test_graph_replay_frozen_dataclass_initvar_and_extra_state_not_stale():
    """Frozen dataclasses with InitVar / extra attributes or slots do not reuse stale captures."""
    from jittor._runtime.graph_replay import _is_frozen_value_dataclass

    @dataclass(frozen=True)
    class _InitVarCfg:
        bias: InitVar[float]

        def __post_init__(self, bias):
            object.__setattr__(self, "offset", bias)

    @dataclass(frozen=True)
    class _SlottedExtraCfg:
        __slots__ = ("offset",)
        bias: InitVar[float]

        def __post_init__(self, bias):
            object.__setattr__(self, "offset", bias)

    @dataclass(frozen=True, slots=True)
    class _SlottedPureCfg:
        offset: float

    @dataclass(frozen=True)
    class _DeclaredInitVarCfg:
        bias: InitVar[float]
        offset: float = field(init=False)

        def __post_init__(self, bias):
            object.__setattr__(self, "offset", bias)

    assert not _is_frozen_value_dataclass(_InitVarCfg(1.0))
    assert not _is_frozen_value_dataclass(_SlottedExtraCfg(1.0))
    assert _is_frozen_value_dataclass(_SlottedPureCfg(1.0))
    assert _is_frozen_value_dataclass(_DeclaredInitVarCfg(1.0))

    class _AddOffset(nn.Module):
        def forward(self, x, cfg):
            return x + cfg.offset

    x = torch.ones((4,), device="cuda", dtype=torch.float32)

    # 1. Temporary InitVar dataclass instances (may reuse same memory address)
    rep1 = jt.graph_replay(_AddOffset().eval())
    with torch.no_grad():
        y1 = rep1(x, _InitVarCfg(1.0))
        y2 = rep1(x, _InitVarCfg(5.0))
        y3 = rep1(x, _InitVarCfg(10.0))
    np.testing.assert_allclose(y1.cpu().numpy(), [2.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(y2.cpu().numpy(), [6.0, 6.0, 6.0, 6.0])
    np.testing.assert_allclose(y3.cpu().numpy(), [11.0, 11.0, 11.0, 11.0])

    # 2. Live distinct InitVar dataclass instances
    c_a = _InitVarCfg(2.0)
    c_b = _InitVarCfg(7.0)
    with torch.no_grad():
        ya1 = rep1(x, c_a)
        ya2 = rep1(x, c_a)
        yb = rep1(x, c_b)
    np.testing.assert_allclose(ya1.cpu().numpy(), [3.0, 3.0, 3.0, 3.0])
    np.testing.assert_allclose(ya2.cpu().numpy(), [3.0, 3.0, 3.0, 3.0])
    np.testing.assert_allclose(yb.cpu().numpy(), [8.0, 8.0, 8.0, 8.0])

    # 3. Non-weakrefable slotted dataclass with extra slot
    rep2 = jt.graph_replay(_AddOffset().eval())
    with torch.no_grad():
        s1 = rep2(x, _SlottedExtraCfg(1.0))
        s2 = rep2(x, _SlottedExtraCfg(5.0))
    np.testing.assert_allclose(s1.cpu().numpy(), [2.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(s2.cpu().numpy(), [6.0, 6.0, 6.0, 6.0])

    # 4. Pure slotted frozen value dataclass captures and replays by value
    rep3 = jt.graph_replay(_AddOffset().eval())
    with torch.no_grad():
        for _ in range(3):
            p1 = rep3(x, _SlottedPureCfg(3.0))
        p2 = rep3(x, _SlottedPureCfg(9.0))
    assert rep3.refused is None
    assert rep3.stats["replayed"] >= 2
    np.testing.assert_allclose(p1.cpu().numpy(), [4.0, 4.0, 4.0, 4.0])
    np.testing.assert_allclose(p2.cpu().numpy(), [10.0, 10.0, 10.0, 10.0])

    # 5. InitVar writing to declared field captures and distinguishes values
    rep4 = jt.graph_replay(_AddOffset().eval())
    with torch.no_grad():
        for _ in range(3):
            d1 = rep4(x, _DeclaredInitVarCfg(4.0))
        d2 = rep4(x, _DeclaredInitVarCfg(8.0))
    assert rep4.refused is None
    assert rep4.stats["replayed"] >= 2
    np.testing.assert_allclose(d1.cpu().numpy(), [5.0, 5.0, 5.0, 5.0])
    np.testing.assert_allclose(d2.cpu().numpy(), [9.0, 9.0, 9.0, 9.0])


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@pytest.mark.parametrize("mode", ["iadd", "add_", "copy_"])
def test_graph_replay_pending_buffer_mutation_applied_once(mode):
    """Pending (unmaterialized) registered buffer mutated via +=, add_, or copy_ is applied once per call."""

    class _PendingBufMut(nn.Module):
        def __init__(self):
            super().__init__()
            # Deliberately leave buf pending (unmaterialized before first forward).
            self.register_buffer("buf", torch.ones((4,), device="cuda", dtype=torch.float32) * 2.0)

        def forward(self, x):
            if mode == "iadd":
                self.buf += 1.0
            elif mode == "add_":
                self.buf.add_(1.0)
            else:
                self.buf.copy_(self.buf + 1.0)
            return self.buf + x

    mod = _PendingBufMut().eval()
    rep = jt.graph_replay(mod)
    x = torch.ones((4,), device="cuda", dtype=torch.float32)
    outs = []
    bufs = []
    with torch.no_grad():
        for _ in range(3):
            outs.append(float(rep(x)[0].item()))
            bufs.append(float(mod.buf[0].item()))
    assert rep.refused is not None
    assert bufs == [3.0, 4.0, 5.0], f"mode={mode}: buffer values {bufs} != [3.0, 4.0, 5.0]"
    assert outs == [4.0, 5.0, 6.0], f"mode={mode}: outputs {outs} != [4.0, 5.0, 6.0]"


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
def test_graph_replay_external_pending_empty_slice_write_hits_barrier():
    """Closure-held pending external torch.empty mutated by basic slice assignment hits GraphReplay barrier."""
    ext = torch.empty((4, 8), device="cuda", dtype=torch.float32)
    if getattr(jt.compiler, "has_rocm", False):
        assert not ext._mem_ptr_now, "expected ROCm torch.empty destination to start pending"
    calls = [0]

    def fn(v):
        calls[0] += 1
        ext[:2] = v
        return ext[:2].sum()

    rep = jt.graph_replay(fn)
    with torch.no_grad():
        out = rep(torch.ones((2, 8), device="cuda", dtype=torch.float32))
    assert calls[0] == 1, f"expected single warm-up execution before refusal, got {calls[0]}"
    assert rep.stats["captured"] == 0
    assert rep.refused is not None and "warm-up" in rep.refused and "in-place" in rep.refused, (
        f"expected warm-up in-place storage-update refusal, got {rep.refused!r}"
    )
    assert float(out.cpu().item()) == pytest.approx(16.0)


def test_empty_like_and_zeros_like_honor_delegate_replacement_and_subclasses(monkeypatch):
    """empty_like/zeros_like/ones_like/empty/zeros shortcuts respect subclasses and replaced delegates."""
    import functools
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.installers import factories as _factories

    dev = "cuda" if _HAS_CUDA else "cpu"
    x = torch.randn((4, 8), device=dev, dtype=torch.float32)

    class _TrackedSub(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("sub", func.__name__)

    sub = x.as_subclass(_TrackedSub)
    assert torch.empty_like(sub) == ("sub", "empty_like")
    assert torch.zeros_like(sub) == ("sub", "zeros_like")
    assert torch.tril(sub) == ("sub", "tril")
    assert torch.triu(sub) == ("sub", "triu")

    # Metaclass __eq__ (raising or permissive) must never be invoked or bypass tril/triu dispatch.
    _tensor_meta = type(torch.Tensor)

    class _RaisingEqMeta(_tensor_meta):
        __hash__ = _tensor_meta.__hash__

        def __eq__(cls, other):
            if cls is other:
                return True
            raise RuntimeError("metaclass __eq__ must not be called")

    class _PermissiveEqMeta(_tensor_meta):
        __hash__ = _tensor_meta.__hash__

        def __eq__(cls, other):
            return True

    class _RaisingMetaSub(torch.Tensor, metaclass=_RaisingEqMeta):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("raising_meta", func.__name__)

    class _PermissiveMetaSub(torch.Tensor, metaclass=_PermissiveEqMeta):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("permissive_meta", func.__name__)

    sub_r = x.as_subclass(_RaisingMetaSub)
    sub_p = x.as_subclass(_PermissiveMetaSub)
    assert torch.tril(sub_r) == ("raising_meta", "tril")
    assert torch.triu(sub_r) == ("raising_meta", "triu")
    assert torch.tril(sub_p) == ("permissive_meta", "tril")
    assert torch.triu(sub_p) == ("permissive_meta", "triu")

    ctx = get_install_context(jt)
    impls = dict(ctx.state["factory_implementations"])
    calls = []
    orig_empty_like = impls["empty_like"]
    orig_zeros_like = impls["zeros_like"]

    def custom_empty_like(*a, **kw):
        calls.append("empty_like")
        return orig_empty_like(*a, **kw)

    def custom_zeros_like(*a, **kw):
        calls.append("zeros_like")
        return orig_zeros_like(*a, **kw)

    monkeypatch.setitem(ctx.state, "factory_implementations", {
        **impls, "empty_like": custom_empty_like, "zeros_like": custom_zeros_like,
    })
    out_e = torch.empty_like(x)
    out_z = torch.zeros_like(x)
    assert calls == ["empty_like", "zeros_like"]
    assert tuple(out_e.shape) == (4, 8)
    assert tuple(out_z.shape) == (4, 8)

    # Replacement partials with permissive __eq__ or extra positional args or wrong
    # accepts_dtype must never be mistaken for stock constructor delegates.
    eq_calls = []

    class _PermissiveEqCallable:
        def __init__(self, tag, wrapped):
            self._tag = tag
            self._wrapped = wrapped

        def __eq__(self, other):
            return True

        def __call__(self, *a, **kw):
            eq_calls.append(self._tag)
            return self._wrapped(*a, **kw)

    bad_partials = {
        "zeros_like": functools.partial(
            _factories._constructor_adapter,
            "zeros_like",
            _PermissiveEqCallable("zeros_like_eq", _factories._native_creation.zeros_like),
            True,
        ),
        "ones_like": functools.partial(
            _factories._constructor_adapter,
            "ones_like",
            _PermissiveEqCallable("ones_like_eq", _factories._native_creation.ones_like),
            False,
        ),
        "empty": functools.partial(
            _factories._constructor_adapter,
            "empty",
            _PermissiveEqCallable("empty_eq", _factories._native_creation.empty),
            True,
        ),
        "zeros": functools.partial(
            _factories._constructor_adapter,
            "zeros",
            _PermissiveEqCallable("zeros_eq", _factories._native_creation.zeros),
            True,
        ),
    }
    monkeypatch.setitem(ctx.state, "factory_implementations", {**impls, **bad_partials})
    torch.zeros_like(x)
    torch.ones_like(x)
    torch.empty((2, 3), device=dev, dtype=torch.float32)
    torch.zeros((2, 3), device=dev, dtype=torch.float32)
    assert eq_calls == ["zeros_like_eq", "ones_like_eq", "empty_eq", "zeros_eq"]

    extra_arg_partial = functools.partial(
        _factories._constructor_adapter,
        "zeros_like",
        _factories._native_creation.zeros_like,
        True,
        x,
    )
    wrong_flag_partial = functools.partial(
        _factories._constructor_adapter,
        "zeros_like",
        _factories._native_creation.zeros_like,
        False,
    )
    assert not _factories._is_stock_constructor_partial("zeros_like", extra_arg_partial)
    assert not _factories._is_stock_constructor_partial("zeros_like", wrong_flag_partial)

    # arange / tril / triu shortcuts must also respect replaced delegates.
    extra_calls = []

    def _wrap_delegate(tag, orig):
        def _fn(*a, **kw):
            extra_calls.append(tag)
            return orig(*a, **kw)
        return _fn

    monkeypatch.setitem(ctx.state, "factory_implementations", {
        **impls,
        "arange": _wrap_delegate("arange", impls["arange"]),
        "tril": _wrap_delegate("tril", impls["tril"]),
        "triu": _wrap_delegate("triu", impls["triu"]),
    })
    torch.arange(4, device=dev)
    torch.tril(x)
    torch.triu(x)
    assert extra_calls == ["arange", "tril", "triu"]


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_graph_replay_buffer_replacement_addition_and_removal_refused(dev):
    """Rebinding, adding, or removing registered buffers in forward refuses capture without double execution."""
    if dev == "cuda" and not _HAS_CUDA:
        pytest.skip("requires CUDA")

    # 1. Rebinding self.buf = self.buf + x
    class _RebindBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.ones((4,), device=dev, dtype=torch.float32) * 2.0)

        def forward(self, x):
            self.buf = self.buf + x
            return self.buf * 2.0

    mod = _RebindBuf().eval()
    rep = jt.graph_replay(mod)
    x = torch.ones((4,), device=dev, dtype=torch.float32)
    outs, bufs = [], []
    with torch.no_grad():
        for _ in range(3):
            outs.append(float(rep(x)[0].item()))
            bufs.append(float(mod.buf[0].item()))
    assert rep.refused is not None
    assert bufs == [3.0, 4.0, 5.0], f"dev={dev}: bufs={bufs}"
    assert outs == [6.0, 8.0, 10.0], f"dev={dev}: outs={outs}"

    # 2. Adding a registered buffer during forward
    class _AddBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            self.register_buffer(f"b{self.calls}", x + float(self.calls))
            return x + float(self.calls)

    mod_add = _AddBuf().eval()
    rep_add = jt.graph_replay(mod_add)
    with torch.no_grad():
        a1 = float(rep_add(x)[0].item())
        a2 = float(rep_add(x)[0].item())
    assert rep_add.refused is not None
    assert [a1, a2] == [2.0, 3.0]

    # 3. Removing a registered buffer during forward
    class _DelBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("temp", torch.ones((4,), device=dev, dtype=torch.float32))

        def forward(self, x):
            if "temp" in self._buffers:
                val = self._buffers.pop("temp")
                return x + val
            return x * 2.0

    mod_del = _DelBuf().eval()
    rep_del = jt.graph_replay(mod_del)
    with torch.no_grad():
        d1 = float(rep_del(x)[0].item())
        d2 = float(rep_del(x)[0].item())
    assert rep_del.refused is not None
    assert [d1, d2] == [2.0, 2.0]

    # 4. Read-only pending registered buffer still captures and replays cleanly
    class _ReadOnlyPendingBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.ones((4,), device=dev, dtype=torch.float32) * 2.0)

        def forward(self, x):
            return self.buf + x

    mod_ro = _ReadOnlyPendingBuf().eval()
    rep_ro = jt.graph_replay(mod_ro)
    with torch.no_grad():
        for _ in range(3):
            ro_out = rep_ro(x)
    assert rep_ro.refused is None
    assert rep_ro.stats["replayed"] >= 2
    np.testing.assert_allclose(ro_out.cpu().numpy(), [3.0, 3.0, 3.0, 3.0])

    # 5. Adding a shared buffer alias pointing to an existing buffer refuses capture
    class _AddAliasBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("b", torch.ones((4,), device=dev, dtype=torch.float32) * 2.0)

        def forward(self, x):
            if "alias" not in self._buffers:
                self.register_buffer("alias", self.b)
                return x + self.b
            return x + self.alias * 3.0

    mod_aa = _AddAliasBuf().eval()
    rep_aa = jt.graph_replay(mod_aa)
    with torch.no_grad():
        aa1 = float(rep_aa(x)[0].item())
        aa2 = float(rep_aa(x)[0].item())
    assert rep_aa.refused is not None
    assert [aa1, aa2] == [3.0, 7.0], f"dev={dev}: add alias got {[aa1, aa2]}"

    # 6. Removing a shared buffer alias pointing to an existing buffer refuses capture
    class _RemoveAliasBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("b", torch.ones((4,), device=dev, dtype=torch.float32) * 2.0)
            self.register_buffer("alias", self.b)

        def forward(self, x):
            if "alias" in self._buffers:
                val = self._buffers.pop("alias")
                return x + val
            return x + self.b * 4.0

    mod_ra = _RemoveAliasBuf().eval()
    rep_ra = jt.graph_replay(mod_ra)
    with torch.no_grad():
        ra1 = float(rep_ra(x)[0].item())
        ra2 = float(rep_ra(x)[0].item())
    assert rep_ra.refused is not None
    assert [ra1, ra2] == [3.0, 9.0], f"dev={dev}: remove alias got {[ra1, ra2]}"

    # 7. Rebinding a shared buffer alias to another existing buffer refuses capture
    class _RebindAliasBuf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("b1", torch.ones((4,), device=dev, dtype=torch.float32) * 2.0)
            self.register_buffer("b2", torch.ones((4,), device=dev, dtype=torch.float32) * 5.0)
            self.register_buffer("alias", self.b1)

        def forward(self, x):
            out = x + self.alias
            self.register_buffer("alias", self.b2 if self.alias is self.b1 else self.b1)
            return out

    mod_rb = _RebindAliasBuf().eval()
    rep_rb = jt.graph_replay(mod_rb)
    with torch.no_grad():
        rb1 = float(rep_rb(x)[0].item())
        rb2 = float(rep_rb(x)[0].item())
        rb3 = float(rep_rb(x)[0].item())
    assert rep_rb.refused is not None
    assert [rb1, rb2, rb3] == [3.0, 6.0, 3.0], f"dev={dev}: rebind alias got {[rb1, rb2, rb3]}"


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_graph_replay_signed_zero_in_frozen_dataclass_and_scalars(dev):
    """+0.0 and -0.0 produce distinct signatures for both top-level floats and nested frozen dataclasses."""
    if dev == "cuda" and not _HAS_CUDA:
        pytest.skip("requires CUDA")
    import math

    @dataclass(frozen=True)
    class _InnerZero:
        bias: float

    @dataclass(frozen=True)
    class _OuterZero:
        inner: _InnerZero

    class _SignZeroMod(nn.Module):
        def forward(self, x, cfg: _OuterZero, direct: float):
            s1 = math.copysign(1.0, cfg.inner.bias)
            s2 = math.copysign(10.0, direct)
            return x + (s1 + s2)

    mod = _SignZeroMod().eval()
    rep = jt.graph_replay(mod)
    x = torch.zeros((4,), device=dev, dtype=torch.float32)
    with torch.no_grad():
        y_pp = rep(x, _OuterZero(_InnerZero(0.0)), 0.0)
        y_mp = rep(x, _OuterZero(_InnerZero(-0.0)), 0.0)
        y_pm = rep(x, _OuterZero(_InnerZero(0.0)), -0.0)
        y_mm = rep(x, _OuterZero(_InnerZero(-0.0)), -0.0)
    np.testing.assert_allclose(y_pp.cpu().numpy(), [11.0, 11.0, 11.0, 11.0])
    np.testing.assert_allclose(y_mp.cpu().numpy(), [9.0, 9.0, 9.0, 9.0])
    np.testing.assert_allclose(y_pm.cpu().numpy(), [-9.0, -9.0, -9.0, -9.0])
    np.testing.assert_allclose(y_mm.cpu().numpy(), [-11.0, -11.0, -11.0, -11.0])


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


def test_safetensors_concurrent_shared_handle_reads():
    """Concurrent get_tensor() calls on one shared safe_open handle return exact payloads."""
    from safetensors.torch import safe_open

    expected = {}
    parts = []
    for idx in range(8):
        name = f"tensor_{idx}"
        n = 1024 * (idx + 1)
        arr = np.full((n,), float(idx + 1) * 1.5, dtype=np.float32)
        expected[name] = arr
        parts.append((name, "F32", [n], arr.tobytes()))

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "concurrent.safetensors")
        _write_safetensors_file(path, parts)
        with safe_open(path, framework="pt", device="cpu") as reader:
            def _worker(tid):
                keys = list(expected.keys())
                for step in range(20):
                    key = keys[(tid + step) % len(keys)]
                    got = reader.get_tensor(key).numpy()
                    np.testing.assert_array_equal(got, expected[key])
                return True

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_worker, range(4)))
            assert results == [True, True, True, True]


def test_safetensors_header_range_coverage_validation():
    """Header parser validates exact contiguous non-overlapping coverage from 0 to payload_size."""
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    def _write_raw(path, header_dict, payload):
        hb = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)))
            fh.write(hb)
            fh.write(payload)

    with tempfile.TemporaryDirectory() as td:
        invalid_cases = [
            (
                "overlap.safetensors",
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                },
                b"\x00" * 4,
            ),
            (
                "leading_gap.safetensors",
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}},
                b"\x00" * 8,
            ),
            (
                "trailing_gap.safetensors",
                {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
                b"\x00" * 8,
            ),
            (
                "middle_gap.safetensors",
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
                },
                b"\x00" * 12,
            ),
            (
                "empty_with_trailing_bytes.safetensors",
                {},
                b"\x00" * 4,
            ),
            (
                "zero_len_wrong_offset.safetensors",
                {"z": {"dtype": "F32", "shape": [0], "data_offsets": [4, 4]}},
                b"\x00" * 4,
            ),
        ]
        for fname, hdr, payload in invalid_cases:
            fpath = os.path.join(td, fname)
            _write_raw(fpath, hdr, payload)
            with pytest.raises((SafetensorError, ValueError)):
                load_file(fpath)

        # Valid out-of-order and zero-length boundary cases must succeed.
        valid_cases = [
            (
                "out_of_order.safetensors",
                {
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                },
                np.array([1.0, 2.0], dtype=np.float32).tobytes(),
                {"a", "b"},
            ),
            (
                "zero_len_start.safetensors",
                {
                    "z": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                },
                np.array([3.0], dtype=np.float32).tobytes(),
                {"z", "a"},
            ),
            (
                "zero_len_end.safetensors",
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "z": {"dtype": "F32", "shape": [0], "data_offsets": [4, 4]},
                },
                np.array([4.0], dtype=np.float32).tobytes(),
                {"a", "z"},
            ),
            (
                "only_zero_len.safetensors",
                {"z": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}},
                b"",
                {"z"},
            ),
            (
                "empty_archive.safetensors",
                {},
                b"",
                set(),
            ),
        ]
        for fname, hdr, payload, expected_keys in valid_cases:
            fpath = os.path.join(td, fname)
            _write_raw(fpath, hdr, payload)
            loaded = load_file(fpath)
            assert set(loaded.keys()) == expected_keys
