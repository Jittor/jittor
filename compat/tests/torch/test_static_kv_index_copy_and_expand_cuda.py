"""CUDA storage writes and lazy, bit-preserving strided materialization."""
from pathlib import Path
from unittest import mock
import os

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script


@pytest.fixture
def cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_graph_replay=0,
                       transpose_storage_view=1, lazy_execution=1, auto_flush_ops=0):
        yield


def _jit():
    return (set((Path(jt.flags.cache_path) / "jit").glob("*.so")),
            jt.core._nvrtc_stats()[1])


def _tensor(x, dtype=None):
    return torch.tensor(x, dtype=dtype, device="cuda")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
@torch.no_grad()
def test_fallback_and_empty(device, dtype):
    if device == "cuda":
        require_accelerator("cuda")
    k = torch.zeros((3, 2), dtype=dtype, device=device)
    index = torch.tensor([1], device=device, dtype=torch.long)
    k.index_copy_(0, index, torch.ones((1, 2), dtype=dtype, device=device))
    np.testing.assert_array_equal(k.cpu().numpy(), [[0, 0], [1, 1], [0, 0]])
    assert torch.empty((0, 2), device=device).transpose(0, 1).contiguous().numel() == 0
    assert torch.tensor(7, device=device).contiguous().item() == 7


@pytest.mark.parametrize("dim", [0, 1, 2, -2, -1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("index,itype", [(1, torch.int32), ([0], torch.int64),
                                        ([2, 0], torch.int32), ([2, 1], torch.int64)])
@pytest.mark.parametrize("pending", [False, True])
@torch.no_grad()
def test_index_copy(cuda, dim, dtype, index, itype, pending):
    expected = np.zeros((3, 5, 8), np.float32)
    shape = list(expected.shape)
    shape[dim] = np.size(index)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    k, idx, src = _tensor(expected.copy(), dtype), _tensor(index, itype), _tensor(data, dtype)
    jt.sync([k, idx, src])
    version = k._version
    if pending:
        src = src + 1
        assert not src.is_finished
    assert k.index_copy_(dim, idx, src) is k
    if pending:
        assert k._producer_name() == "indexed_storage_write"
    else:
        assert k.is_finished
    jt.sync([k])
    assert k._version == version + 1
    np.moveaxis(expected, dim, 0)[np.atleast_1d(index)] = np.moveaxis(data + pending, dim, 0)
    np.testing.assert_array_equal(k.float().cpu().numpy(), expected)


@torch.no_grad()
def test_duplicate_indices_and_scalar_dimension(cuda):
    # Duplicate writes have no guaranteed winner. Equal values avoid
    # imposing an artificial ordering across CUDA threads.
    k = torch.zeros(3, 8, device="cuda")
    idx = _tensor([1, 1], torch.long)
    src = torch.ones(2, 8, device="cuda")
    jt.sync([k, idx, src])
    k.index_copy_(torch.tensor(0, device="cpu"), idx, src)
    expected = np.zeros((3, 8), np.float32)
    expected[1] = 1
    np.testing.assert_array_equal(k.cpu().numpy(), expected)


@torch.no_grad()
def test_bad_storage_extent(cuda):
    x = torch.zeros(16, device="cuda")
    with pytest.raises((ValueError, RuntimeError, OverflowError)):
        x.as_strided((4, 2), (1 << 62, 1))
    with pytest.raises((ValueError, RuntimeError)):
        x.as_strided((3, 3), (8, 1))


@torch.no_grad()
def test_pending_repeat_and_offset_write(cuda):
    raw = np.arange(1 + 3 * 17, dtype=np.float32)
    x = _tensor(raw).sync()
    source = x[1:].reshape(3, 1, 17)
    idx = _tensor([1], torch.long)
    k = torch.zeros(3, 4, 17, device="cuda")
    jt.sync([source, idx, k])
    start = _jit()
    k.index_copy_(1, idx, source)
    assert k.is_finished
    with jt.flag_scope(eager_storage_views=0):
        pending = source._strided_view((3, 5, 17), (17, 0, 1), 0)
        assert not pending.is_finished
        out = pending.contiguous()
        assert not out.is_finished
        jt.sync([out])
    assert _jit() == start
    expected = raw[1:].reshape(3, 1, 17)
    np.testing.assert_array_equal(k.cpu().numpy()[:, 1:2], expected)
    np.testing.assert_array_equal(out.cpu().numpy(), np.broadcast_to(expected, (3, 5, 17)))


@torch.no_grad()
def test_finished_loop_and_pending_reader(cuda):
    k = torch.zeros(1, 8, 23, 128, device="cuda")
    idx, src = _tensor([3], torch.long), torch.ones(1, 8, 1, 128, device="cuda")
    jt.sync([k, src, idx])
    start = _jit()
    for _ in range(1000):
        k.index_copy_(2, idx, src)
        assert k.is_finished
    jt.sync([k], True)
    assert _jit() == start
    assert k._version == 1000
    before = k + 5
    assert not before.is_finished
    k.index_copy_(2, idx, src + 2)
    jt.sync([k])
    np.testing.assert_array_equal(before.cpu().numpy()[:, :, 3], 6)
    np.testing.assert_array_equal(k.cpu().numpy()[:, :, 3], 3)


@torch.no_grad()
def test_strides_offsets_and_alias_guards(cuda):
    base = torch.zeros(7, 4, device="cuda")
    k = base[1:].transpose(0, 1)
    src = _tensor(np.arange(12, dtype=np.float32).reshape(3, 4)).transpose(0, 1)
    idx = _tensor([1, 9, 3, 9, 5, 9], torch.long)[::2]
    jt.sync([base, k, src, idx])
    assert not any(t.is_contiguous() for t in (k, src, idx))
    k.index_copy_(1, idx, src)
    expected = np.zeros((7, 4), dtype=np.float32)
    expected[[2, 4, 6]] = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(k.cpu().numpy(), expected[1:].T)
    np.testing.assert_array_equal(base.cpu().numpy(), expected)
    a = _tensor(np.arange(16, dtype=np.float32).reshape(4, 4))
    b = a[1:3]
    i = _tensor([0, 1], torch.long)
    jt.sync([a, b, i])
    assert not a._try_index_copy_inplace(0, i, b)
    assert not a._try_index_copy_inplace(0, _tensor([0, 1, 2, 3], torch.long), a)
    assert not a[:1].expand(4, 4)._try_index_copy_inplace(0, i, b)
    empty = _tensor([], torch.long)
    assert not a._try_index_copy_inplace(0, empty, a[:0])


@torch.no_grad()
def test_dispatch_hooks_and_bad_arguments(cuda):
    k, idx, src = _tensor(np.zeros((3, 4), np.float32)), _tensor([1], torch.long), _tensor([[2.] * 4])
    jt.sync([k, idx, src])
    native = jt.Var._try_indexed_storage_write
    calls = []

    def observed(self, values, indices, axes):
        calls.append(axes)
        return native(self, values, indices, axes)

    with jt.flag_scope(auto_graph_replay=1), mock.patch.object(
            jt, "graph_replay_barrier", wraps=jt.graph_replay_barrier) as barrier:
        torch.index_copy_(k, 0, idx, src)
        assert barrier.called
    with mock.patch.object(jt.Var, "_try_indexed_storage_write", observed):
        torch.index_copy_(k, 0, idx, src)
        assert calls == [[0]]
    jt.sync([k])
    with mock.patch.object(jt.Var, "_try_index_copy_inplace",
                           side_effect=AssertionError("data owner bypassed")):
        k.data.index_copy_(0, idx, src + 1)
    np.testing.assert_array_equal(k.cpu().numpy()[1], 3)
    with pytest.raises(IndexError):
        k.index_copy_(5, idx, src)
    with pytest.raises(TypeError):
        k.index_copy_(1.5, idx, src)
    for bad in (torch.float32, torch.bool):
        with pytest.raises(RuntimeError):
            k.index_copy_(0, idx.to(bad), src)


def test_saved_version_and_backward(cuda):
    k = torch.ones((4, 4), device="cuda", requires_grad=True)
    idx, src = _tensor([0], torch.long), _tensor([[3.] * 4])
    with pytest.raises(RuntimeError, match="leaf"):
        torch.index_copy_(k, 0, idx, src)
    saved = (k * k).sum()
    jt.sync([saved])
    alias = k.detach()
    v = k._version
    with torch.no_grad():
        alias.index_copy_(0, idx, src)
        jt.sync([alias])
    assert k._version == alias._version == v + 1
    with pytest.raises(RuntimeError, match="version|modified|inplace"):
        saved.backward()
    x = torch.ones(2, 1, 7, device="cuda", requires_grad=True)
    x.expand(2, 5, 7).contiguous().log().sum().backward()
    np.testing.assert_array_equal(x.grad.cpu().numpy(), 5)


def _unaligned(data):
    raw = np.concatenate((np.zeros(1, np.uint8), data.reshape(-1).view(np.uint8)))
    storage = _tensor(raw).sync()
    span = jt.from_dlpack(storage._strided_view((raw.size - 1,), (1,), 1).dlpack())
    assert span.device_ptr_ready % data.itemsize == 1
    return jt.reinterpret_view(span, data.shape, data.dtype.name).sync()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("misalign_data", [False, True])
@torch.no_grad()
def test_dlpack_alignment(cuda, dtype, misalign_data):
    make = _unaligned if misalign_data else _tensor
    k = make(np.zeros((4, 8), np.float32))
    data = np.arange(16, dtype=np.float32).reshape(2, 8)
    src = make(data)
    idx = _unaligned(np.array([3, 1], dtype=dtype))
    jt.sync([k, idx, src])
    torch.index_copy_(k, 0, idx, src)
    jt.sync([k])
    expected = np.zeros((4, 8), np.float32)
    expected[[3, 1]] = data
    out = jt.contiguous(k._strided_view((8, 4), (1, 8), 0)).sync()
    np.testing.assert_array_equal(out.cpu().numpy(), expected.T)


@pytest.mark.parametrize("dtype", ["bool", "uint8", "float16", "bfloat16", "int16",
                                   "float32", "int32", "float64", "int64", "complex64", "complex128"])
@torch.no_grad()
def test_exact_transpose_payloads(cuda, dtype):
    width = 2 if dtype == "bfloat16" else np.dtype(dtype).itemsize
    bits = np.random.default_rng(431).integers(256, size=(3, 37, 68, width), dtype=np.uint8)
    special = np.array([0x8000, 1, 0x7c00, 0xfc00, 0x7e45, 0x7f80, 0xff80, 0x7fc5,
                        0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc12345,
                        0x8000000000000000, 1, 0x7ff0000000000000,
                        0xfff0000000000000, 0x7ff8123456789abc], np.uint64).view(np.uint8)
    bits.flat[:special.size] = special
    if dtype == "bool":
        bits &= 1
    x = _tensor(bits.ravel())
    if dtype.startswith("complex"):
        x = jt.reinterpret_view(x, (*bits.shape[:-1], 2), "float32" if width == 8 else "float64")
    x = jt.reinterpret_view(x, bits.shape[:-1], dtype).sync()
    view = x._strided_view((3, 65, 37), (37 * 68, 1, 68), 1)
    start = _jit()
    # A finished Torch view also has a separate binding-level eager copy.
    # Request the standalone core op explicitly to test its codegen decision.
    out = jt.contiguous(view)
    assert not out.is_finished
    jt.sync([out])
    assert _jit() == start
    if dtype.startswith("complex"):
        out = jt.reinterpret_view(out, (*out.shape, 2), "float32" if width == 8 else "float64")
    raw = jt.reinterpret_view(out, (3 * 65 * 37 * width,), "uint8")
    np.testing.assert_array_equal(raw.cpu().numpy(), bits[:, :, 1:66].swapaxes(1, 2).ravel())


@pytest.mark.parametrize("shape,strides", [
    ((7, 4), (8, 1)), ((7, 2), (6, 1)),  # one packed vector per row
    ((11, 9), (21, 2)), ((3, 5, 7), (49, 0, 1)), ((257, 129), (0, 0)),
    ((65536, 128), (0, 1)), ((65536, 2, 2), (2, 0, 1)), ((9, 1024), (0, 1)),
    ((1, 8, 2, 255, 128), (0, 255 * 128, 0, 128, 1)),
    ((2, 257, 3, 32), (3 * 257 * 32, 32, 257 * 32, 1)),
    ((4, 64, 16, 128), (16 * 64 * 128, 128, 64 * 128, 1)),
])
@torch.no_grad()
def test_strided_layouts(cuda, shape, strides):
    count = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    data = np.arange(count, dtype=np.float32)
    x = _tensor(data).sync()
    start = _jit()
    view = x._strided_view(shape, strides, 0)
    # A finished Torch view also has a separate binding-level eager copy.
    # Request the standalone core op explicitly to test its codegen decision.
    out = jt.contiguous(view)
    assert out._producer_name() == "contiguous"
    jt.sync([out])
    assert _jit() == start
    expected = np.ndarray(shape, data.dtype, buffer=data, strides=tuple(s * 4 for s in strides))
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


@torch.no_grad()
def test_user_stream_and_async_ordering(cuda):
    dev = jt.current_device()
    prev = jt.core._cuda_user_stream_get_current(dev)
    stream = jt.core._cuda_user_stream_create(dev)
    try:
        jt.core._cuda_user_stream_set_current(dev, stream)
        k = torch.zeros(5, 257, device="cuda")
        src = _tensor(np.arange(257, dtype=np.float32).reshape(1, 257))
        idx = _tensor([2], torch.long)
        jt.sync([k, src, idx], True)
        torch.index_copy_(k, 0, idx, src)
        assert k.is_finished
        k.index_copy_(0, idx, src + 5)
        assert k._producer_name() == "indexed_storage_write"
        jt.sync([k])
        out = jt.contiguous(k.transpose(0, 1))
        assert out._producer_name() == "contiguous"
        jt.sync([out])
        jt.core._cuda_user_stream_synchronize(dev, stream)
    finally:
        jt.core._cuda_user_stream_set_current(dev, prev)
        jt.core._cuda_user_stream_destroy(dev, stream)
    np.testing.assert_array_equal(out.cpu().numpy()[:, 2], np.arange(257) + 5)
    with jt.flag_scope(async_execution=1):
        for n in range(8):
            k.index_copy_(0, idx, src + n)
            jt.sync([k], False)
        jt.sync_all(True)
    np.testing.assert_array_equal(k.cpu().numpy()[2], np.arange(257) + 7)


@pytest.mark.parametrize("compile_step", [False, True])
@torch.no_grad()
def test_capture_with_changing_rows(cuda, compile_step):
    k = torch.zeros((8, 2, 32), device="cuda")
    jt.sync([k])

    def update(x, idx):
        k.index_copy_(0, idx, x)
        return k.transpose(0, 1).contiguous()

    step = torch.compile(update, mode="reduce-overhead") if compile_step else jt.capture_step(update)
    expected = np.zeros((8, 2, 32), np.float32)
    try:
        for n in range(7):
            expected[n] = n + 1
            out = step(_tensor(expected[n:n + 1].copy()), _tensor([n], torch.long))
            np.testing.assert_array_equal(out.cpu().numpy(), expected.swapaxes(0, 1))
        assert step.refused is None
        assert step.stats["graph"] >= 2
    finally:
        step.invalidate()


@torch.no_grad()
def test_repeat_kv_stays_lazy_for_decode(cuda):
    q = torch.zeros(1, 16, 1, 128, device="cuda")
    k = torch.ones(1, 8, 255, 128, device="cuda")
    jt.sync([q, k])
    pending_k = k + 1
    assert not pending_k.is_finished
    expanded = pending_k[:, :, None, :, :].expand(1, 8, 2, 255, 128)
    repeated = expanded.reshape(1, 16, 255, 128)
    assert not repeated.is_finished
    out = torch.nn.functional.scaled_dot_product_attention(q, repeated, repeated)
    assert out._producer_name() == "sdpa_decode"
    assert [x.shape[1] for x in out._inputs()[1:3]] == [8, 8]
    jt.sync([out])
    np.testing.assert_allclose(out.cpu().numpy(), 2, atol=1e-5)
    np.testing.assert_allclose(expanded.contiguous().log().cpu().numpy(), np.log(2), atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("indices,shape,reason", [
    ([[2, 5]], (2, 128), "scalar or vector"),
    ([2, 5], (128,), "rank"),
    ([2, 5], (1, 128), "number of indices"),
    ([2, 5], (2, 1), "slice shape"),
])
@torch.no_grad()
def test_index_copy_rejects_broadcasting(device, indices, shape, reason):
    if device == "cuda":
        require_accelerator("cuda")
    k = torch.zeros(8, 128, device=device)
    idx = torch.tensor(indices, dtype=torch.long, device=device)
    src = torch.ones(shape, device=device)
    with pytest.raises(RuntimeError, match=reason):
        k.index_copy_(-2, idx, src)
    with torch.enable_grad(), pytest.raises(RuntimeError, match=reason):
        k.index_copy_(0, idx, src)
    np.testing.assert_array_equal(k.cpu().numpy(), 0)


def test_index_copy_cpu_bounds():
    k = torch.zeros(3, 8, device="cpu")
    with pytest.raises(IndexError, match="out of bounds"):
        k.index_copy_(0, torch.tensor([-1], device="cpu"), torch.ones(1, 8, device="cpu"))
    np.testing.assert_array_equal(k.numpy(), 0)


def test_index_copy_strict_negative_index_jit_fallback(cuda):
    """An unsupported dtype must still reject index_copy_'s negative index."""
    code = """
import torch, jittor as jt
with torch.no_grad(), jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0):
    # float64 is outside IndexedStorageWriteOp's precompiled dtype set and
    # takes the fallback/JIT route. index_copy_ still has strict bounds.
    k = torch.zeros(3, 8, device='cuda', dtype=torch.float64)
    src = torch.ones(1, 8, device='cuda', dtype=torch.float64)
    idx = torch.tensor([-1], device='cuda', dtype=torch.long)
    torch.index_copy_(k, 0, idx, src)
    jt.sync([k], True)
"""
    result = run_child_script(code, text=True, merge_stderr=True, crash_isolated=True)
    assert result.returncode != 0
    assert "out of bounds" in result.stdout, result.stdout[-2000:]


@torch.no_grad()
def test_generic_storage_write_wraps_negative_indices(cuda):
    k = torch.zeros(3, 8, device="cuda")
    src = torch.ones(1, 8, device="cuda")
    idx = _tensor([-1], torch.long)
    jt.sync([k, src, idx])
    assert k._try_indexed_storage_write(src, [idx], [0])
    np.testing.assert_array_equal(k.cpu().numpy()[:, 0], [0, 0, 1])


@pytest.mark.parametrize("indices,path", [
    ([-1], "eager"), ([-1], "deferred"), ([-1], "fallback"),
    ([0, -1], "eager"), ([0, -1], "deferred"), ([3], "eager"),
])
def test_oob_traps_in_child(cuda, indices, path):
    code = f"""
import torch, jittor as jt
with torch.no_grad(), jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0):
    k = torch.zeros(3, 8, device='cuda')
    src = torch.ones({len(indices)}, 8, device='cuda')
    idx = torch.tensor({indices}, device='cuda', dtype=torch.long)
    jt.sync([k, src, idx], True)
    if {path == "fallback"}:
        k, src = k.double(), src.double()
    if {path == "deferred"}:
        src = src + 1
        assert not src.is_finished
    torch.index_copy_(k, 0, idx, src)
    jt.sync([k], True)
"""
    result = run_child_script(code, text=True, merge_stderr=True, crash_isolated=True)
    assert result.returncode != 0
    assert "out of bounds" in result.stdout, result.stdout[-2000:]
