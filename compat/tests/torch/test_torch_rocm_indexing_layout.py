"""Torch-compat ROCm transpose/copy, setitem, empty factory, gather/index_copy, concat/stack, argsort, and version tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_dense_transpose_copy.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch

from _helpers.rocm import assert_torch_rocm_tensor




def check_device():
    if not torch.cuda.is_available():
        pytest.skip('ROCm device unavailable')


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.int32])
@pytest.mark.parametrize('shape,axes,offset,layout', [
    ((2,71,45,43), (0,2,3,1), 0, 'dense'),
    ((2,45,43,71), (0,3,1,2), 0, 'dense'),
    ((3,257,173), (0,2,1), 1, 'dense'),
    ((2,3,67,5,73), (0,3,4,1,2), 0, 'dense'),
    ((2,142,45,43), (0,2,3,1), 0, 'strided'),
    ((2,71,45,43), (0,2,3,1), 0, 'broadcast'),
    ((3,127,5,80), (0,2,1,3), 0, 'dense'),
    ((3,127,5,80), (0,2,1,3), 1, 'dense'),  # unaligned pointer fallback
    ((2,254,5,80), (0,2,1,3), 0, 'strided'),
    ((3,127,5,80), (0,2,1,3), 0, 'broadcast'),
    ((2,7,9,11,5,40), (0,1,3,2,4,5), 0, 'dense'),
    ((2,5,257,64), (0,2,1,3), 0, 'dense'),
    ((3,127,5,81), (0,2,1,3), 0, 'dense'),  # partial vector fallback
])
def test_materialized_dense_group_transpose(dtype, shape, axes, offset, layout):
    check_device()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        size = int(np.prod(shape))
        values = ((np.arange(size+offset, dtype=np.int32)*1777)%253 - 126)
        if dtype != torch.int32:
            values = values.astype(np.float32) / 8
            values[offset:offset+4] = [0., -0., np.inf, np.nan]
        storage = torch.tensor(values, dtype=dtype, device='cuda')
        root = storage[offset:].reshape(shape)
        if layout == 'strided':
            root = root[:,::2]
        elif layout == 'broadcast':
            root = root[:, :1].expand(shape)
        source = root.permute(axes)
        reference = values[offset:].reshape(shape)
        if layout == 'strided':
            reference = reference[:,::2]
        elif layout == 'broadcast':
            reference = np.broadcast_to(reference[:, :1], shape)
        reference = reference.transpose(axes)
        out = source.contiguous()
        out.sync()
        assert_torch_rocm_tensor(out)
        assert out.is_contiguous() and out.dtype == dtype
        assert out.data_ptr() != source.data_ptr()
        actual = (out if dtype == torch.int32 else out.float()).cpu().numpy()
        np.testing.assert_array_equal(actual, reference)
        if dtype != torch.int32:
            zeros = reference == 0
            np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(reference[zeros]))
        out.fill_(9)
        np.testing.assert_array_equal((source if dtype == torch.int32 else source.float()).cpu().numpy(), reference)


def test_fused_remainder_before_index_select_replays_live_indices():
    check_device()
    rows, cols = 53, 7
    raw = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    source = (np.arange(2053, dtype=np.int64) - 1024) * (1 << 35) + 17
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        table = torch.tensor(raw, device='cuda')
        table.sync()

        def workload(x, modulus):
            a = torch.index_select(table, 0, x % modulus)
            b = torch.index_select(table, 0, (x % modulus) + 7)
            return a * 2 + b

        step = jt.capture_step(workload, record=False)
        try:
            for i, divisor in enumerate((16, 13, 32, 17, 16, 7)):
                ids = torch.tensor(source + i, device='cuda')
                modulus = torch.tensor([divisor], device='cuda')
                output = step(ids, modulus)
                output.sync()
                assert_torch_rocm_tensor(output)
                idx = (source + i) % divisor
                expected = raw[idx] * 2 + raw[idx + 7]
                np.testing.assert_array_equal(output.cpu().numpy(), expected)
            assert step.refused is None and step.stats['replayed'] > 0
        finally:
            step.invalidate()


def test_materialized_transpose_gradient_and_replay():
    check_device()
    shape = (2, 137, 501)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback='error'):
        root = torch.ones(shape, dtype=torch.float32, device='cuda', requires_grad=True)
        out = root.permute(0,2,1).contiguous()
        out.sync()
        assert_torch_rocm_tensor(out)
        gradient, = torch.autograd.grad((out * 7).sum(), (root,))
        np.testing.assert_array_equal(gradient.cpu().numpy(), np.full(shape, 7, dtype=np.float32))
        with torch.no_grad():
            step = jt.capture_step(lambda x: x.permute(0,2,1).contiguous(), record=False)
            try:
                base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                for offset in range(5):
                    result = step(torch.tensor(base+offset, device='cuda'))
                    result.sync()
                    assert_torch_rocm_tensor(result)
                    np.testing.assert_array_equal(result.cpu().numpy(), (base+offset).transpose(0,2,1))
                assert step.refused is None and step.stats['replayed'] > 0
            finally:
                step.invalidate()


# ========================================================================
# test_rocm_fresh_basic_setitem.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


def _require_device(device):
    if device == "cuda" and (not jt.compiler.has_rocm or not torch.cuda.is_available()):
        pytest.skip("ROCm device required")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_fresh_basic_setitem_preserves_rounding_layout_and_version(device, dtype):
    _require_device(device)
    with torch.no_grad(), forbid_backend_fallbacks():
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        values.reshape(-1)[:6] = [-0., 0., -np.inf, np.inf, np.nan, -3.]
        a = torch.tensor(values, device=device, dtype=getattr(torch, dtype))
        b = torch.tensor(values + 5, device=device, dtype=a.dtype)
        x = torch.empty_like(torch.empty((2, 3, 8), device=device, dtype=a.dtype))
        old = x._version
        x[..., ::2] = a
        assert x._version == old + 1
        if device == "cuda":
            assert x._producer_name() == "setitem" and not x._mem_ptr_now
        x[..., 1::2] = b
        assert x._version == old + 2
        if device == "cuda":
            assert x._producer_name() == "setitem" and not x._mem_ptr_now
        expected = np.stack((values, values+5), axis=-1).reshape(2, 3, 8)
        actual = x.float().cpu().numpy()
        assert x.device == a.device and x.dtype == a.dtype
        np.testing.assert_array_equal(actual, expected)
        zeros = expected == 0
        np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(expected[zeros]))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_source_updates_before_and_after_second_slice(device):
    _require_device(device)
    with torch.no_grad(), forbid_backend_fallbacks():
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        a = torch.tensor(values, device=device)
        b = torch.tensor(values+5, device=device)
        x = torch.empty_like(torch.empty((2, 3, 8), device=device))
        x[..., ::2] = a
        a.add_(100)
        x[..., 1::2] = b
        b.mul_(2)
        expected = np.stack((values, values+5), axis=-1).reshape(2, 3, 8)
        np.testing.assert_array_equal(x.cpu().numpy(), expected)
        assert x._version == 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("after_first", [False, True])
def test_retained_view_keeps_storage_and_mutation_order(device, after_first):
    _require_device(device)
    with torch.no_grad(), forbid_backend_fallbacks():
        a = torch.arange(12, device=device, dtype=torch.float32).reshape(3, 4)
        b = a + 20
        x = torch.empty_like(torch.empty((3, 8), device=device))
        if not after_first:
            view = x[..., ::2]
        x[..., ::2] = a
        if after_first:
            view = x[..., ::2]
        ptr = view.data_ptr()
        x[..., 1::2] = b
        assert view.data_ptr() == ptr
        assert x._version == view._version == 2
        np.testing.assert_array_equal(view.cpu().numpy(), a.cpu().numpy())
        view.mul_(2)
        expected = np.stack((a.cpu().numpy()*2, b.cpu().numpy()), axis=-1).reshape(3, 8)
        np.testing.assert_array_equal(x.cpu().numpy(), expected)
        assert x._version == 3


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_fresh_basic_setitem_replays_varying_inputs(dtype):
    _require_device("cuda")

    class Assemble(torch.nn.Module):
        def forward(self, even, odd):
            y = torch.empty_like(torch.empty((*even.shape[:-1], even.shape[-1]*2),
                                             device=even.device, dtype=even.dtype))
            y[..., ::2] = even
            y[..., 1::2] = odd
            return y

    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        model = torch.compile(Assemble().eval(), mode="reduce-overhead")
        replay = model._replay
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        try:
            for i in range(8):
                a = torch.tensor(values+i, device="cuda", dtype=getattr(torch, dtype))
                b = torch.tensor(values-2*i, device="cuda", dtype=a.dtype)
                result = model(a,b)
                expected = np.stack((values+i, values-2*i), axis=-1).reshape(3, 8)
                np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
            assert replay.refused is None
            assert replay.stats["replayed"] >= 4
        finally:
            replay.invalidate()


def test_rocm_copy_from_live_functional_setitem_is_independent():
    _require_device("cuda")
    with torch.no_grad(), forbid_backend_fallbacks():
        values = np.arange(24, dtype=np.float32).reshape(3, 8)
        source = torch.tensor(values, device="cuda")
        x = torch.empty_like(source)
        # A live RHS is not a privately created functional Setitem result of
        # the public indexed write. Even a matching pending producer must
        # decline the deferred path without explicit fresh-write provenance.
        rhs = x.setitem(Ellipsis, source)
        assert not jt.core._try_defer_unaliased_inplace(x, rhs, False)
        x.copy_(rhs)
        xv, rv = x._version, rhs._version
        rhs.add_(20)
        np.testing.assert_array_equal(x.cpu().numpy(), values)
        np.testing.assert_array_equal(rhs.cpu().numpy(), values + 20)
        assert x._version == xv and rhs._version == rv + 1
        assert x.data_ptr() != rhs.data_ptr()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fresh_basic_setitem_snapshot_with_view_sources_and_clone(device):
    _require_device(device)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_flush_ops=0):
        raw = np.arange(24, dtype=np.float32).reshape(3, 8)
        base = torch.tensor(raw, device=device)
        a, b = base[..., ::2], base[..., 1::2]
        x = torch.empty_like(base)
        old_version = x._version
        x[..., ::2] = a
        first = x[..., ::2].clone()
        base.add_(100)
        x[..., 1::2] = b
        clone = x.clone()
        base.mul_(2)
        expected = raw.copy()
        expected[..., 1::2] += 100
        np.testing.assert_array_equal(x.cpu().numpy(), expected)
        np.testing.assert_array_equal(clone.cpu().numpy(), expected)
        np.testing.assert_array_equal(first.cpu().numpy(), raw[..., ::2])
        assert x._version == old_version + 2


def test_varying_replays_keep_all_prior_outputs():
    _require_device("cuda")

    class Assemble(torch.nn.Module):
        def forward(self, even, odd):
            y = torch.empty_like(torch.empty((*even.shape[:-1], even.shape[-1]*2),
                                             device=even.device, dtype=even.dtype))
            y[..., ::2] = even
            y[..., 1::2] = odd
            return y

    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        model = torch.compile(Assemble().eval(), mode="reduce-overhead")
        replay = model._replay
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        seen = []
        try:
            for i in range(8):
                a = torch.tensor(values+i, device="cuda")
                b = torch.tensor(values-2*i, device="cuda")
                out = model(a, b)
                seen.append((out, np.stack((values+i, values-2*i), axis=-1).reshape(3, 8)))
                a.add_(100)
                b.mul_(2)
            assert replay.refused is None
            assert replay.stats["replayed"] >= 4
            for value, expected in seen:
                np.testing.assert_array_equal(value.cpu().numpy(), expected)
        finally:
            replay.invalidate()


# ========================================================================
# test_torch_rocm_fresh_copy.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm



def test_fresh_copy_orders_reads_and_updates_outstanding_views():
    raw = np.arange(48, dtype=np.float32).reshape(6, 8)
    with torch.no_grad():
        src = torch.tensor(raw, device='cuda')
        # A strided slice is materialized by the storage writer.
        dst = torch.empty((6, 4), device='cuda')
        alias = dst[:, 1:3]
        old_version = dst._version
        assert dst.copy_(src[:, ::2]) is dst
        assert dst._version == old_version + 1 and alias._version == dst._version
        src.fill_(7.)
        host = dst.cpu()
        expected = raw[:, ::2].copy()
        np.testing.assert_array_equal(host.numpy(), expected)
        np.testing.assert_array_equal(alias.cpu().numpy(), expected[:, 1:3])
        alias.add_(3.)
        expected[:, 1:3] += 3
        np.testing.assert_array_equal(dst.cpu().numpy(), expected)
        np.testing.assert_array_equal(host.numpy(), raw[:, ::2])
        assert dst.location() == 'device'


@pytest.mark.parametrize('offset', [0, 1, 16])
@pytest.mark.parametrize('length', [1, 255, 1048593])
def test_fresh_dense_copy_is_independent_and_versioned(offset, length, monkeypatch):
    raw = np.random.default_rng(92).integers(0, 256, length + offset, dtype=np.uint8)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        src = torch.tensor(raw, device='cuda')
        view = src[offset:]
        dst = torch.empty(length, dtype=torch.uint8, device='cuda')
        version = dst._version
        assert not dst._mem_ptr_now

        def python_sync(*args, **kwargs):
            pytest.fail("ordinary fresh copy re-entered the Python storage writer")

        with monkeypatch.context() as patch:
            patch.setattr(jt, "sync", python_sync)
            assert dst.copy_(view) is dst
        assert dst._version == version + 1
        src.fill_(0)
        np.testing.assert_array_equal(dst.cpu().numpy(), raw[offset:])
        assert dst.location() == 'device'
        dst.fill_(1)
        np.testing.assert_array_equal(src.cpu().numpy(), np.zeros_like(raw))


def test_rocm_explicit_empty_and_copy_survive_hip_graph_replay():
    # Keep a materialized destination for raw HIP capture. The public copy
    # must route around both eager storage shortcuts while capture is active.
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        src = torch.full((3, 5), 1, device="cuda")
        dst = torch.empty(src.shape, device=src.device, dtype=src.dtype)
        dst.copy_(src)
        jt.sync([src, dst], True, False)
        ptr = dst.data_ptr()
        assert jt.core.graph_capture_begin()
        try:
            assert dst.copy_(src) is dst
        finally:
            graph = jt.core.graph_capture_end()
        assert graph
        try:
            for value in (3, 7):
                src.fill_(value)
                jt.core.graph_launch(graph)
                jt.sync_all(True)
                assert dst.data_ptr() == ptr
                np.testing.assert_array_equal(dst.cpu().numpy(), np.full((3, 5), value))
        finally:
            jt.core.graph_release(graph)


def test_fresh_copy_keeps_broadcast_and_gradients():
    row = torch.tensor([1., 2., 3.], device='cuda')
    with torch.no_grad():
        dst = torch.empty((2, 3), device='cuda', dtype=torch.float16)
        dst.copy_(row)
        np.testing.assert_array_equal(dst.cpu().numpy(), [[1,2,3],[1,2,3]])
        assert dst.dtype == torch.float16
    row.requires_grad_(True)
    dst = torch.empty((2, 3), device='cuda')
    dst.copy_(row)
    dst.sum().backward()
    np.testing.assert_array_equal(row.grad.cpu().numpy(), [2, 2, 2])


# ========================================================================
# test_torch_rocm_empty_factory.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
import torch
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.compat.torch.installers import factories


@pytest.mark.parametrize("ambient_cuda", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64, torch.bfloat16])
def test_explicit_rocm_empty_keeps_dtype_placement_and_independent_storage(monkeypatch, ambient_cuda, dtype):
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip("ROCm device required")
    original = factories._fresh_cuda_empty
    hits = []

    def observed(namespace, name, *args):
        result = original(namespace, name, *args)
        if result is not None:
            hits.append(name)
        return result

    monkeypatch.setattr(factories, "_fresh_cuda_empty", observed)
    with jt.flag_scope(use_cuda=ambient_cuda), forbid_backend_fallbacks(), torch.no_grad():
        source = torch.full((3, 5), 2, dtype=dtype, device="cuda")
        dest = torch.empty((3, 5), dtype=dtype, device=torch.device("cuda:0"))
        assert type(dest) is torch.Tensor and dest.is_leaf and not dest.requires_grad
        assert dest.dtype == dtype and jt.core.dispatch_context([dest]) == ("rocm", 0)
        assert dest.copy_(source) is dest
        version = dest._version
        source.fill_(5)
        assert dest._version == version and dest.data_ptr() != source.data_ptr()
        np.testing.assert_array_equal(dest.float().cpu().numpy(), np.full((3, 5), 2))
        zero = torch.empty(0, 3, dtype=dtype, device="cuda")
        assert zero.shape == (0, 3) and zero.dtype == dtype
        host = torch.empty(3, dtype=dtype, device="cpu")
        assert host.device.type == "cpu"
        ordinary = torch.empty_like(dest)
        assert ordinary.shape == dest.shape
        with pytest.raises(RuntimeError, match="Invalid cuda device index"):
            torch.empty(1, device="cuda:9999")
        assert hits == ["empty", "empty", "empty_like"]


def test_rocm_empty_fast_path_uses_live_dtype_and_respects_overrides(monkeypatch):
    original_dtype = torch.get_default_dtype()

    def slow_path(*args, **kwargs):
        pytest.fail("ordinary explicit ROCm allocation re-entered the Python factory")

    try:
        with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
            with monkeypatch.context() as patch:
                patch.setattr(factories, "_invoke_factory", slow_path)
                for dtype in (torch.float32, torch.float64):
                    torch.set_default_dtype(dtype)
                    out = torch.empty(torch.Size((3, 5)), device=torch.device("cuda"))
                    assert out.dtype == dtype and out.is_leaf and not out.requires_grad
                    assert not out._mem_ptr_now
                    assert jt.core.dispatch_context([out]) == ("rocm", 0)
            with monkeypatch.context() as patch:
                patch.setattr(torch, "get_default_dtype", lambda: torch.int64)
                assert torch.empty(3, 5, device="cuda").dtype == torch.int64
            with monkeypatch.context() as patch:
                original = torch.Tensor.requires_grad_
                calls = []

                def record_requires_grad(tensor, enabled=True):
                    calls.append(enabled)
                    return original(tensor, enabled)

                patch.setattr(torch.Tensor, "requires_grad_", record_requires_grad)
                assert not torch.empty(3, 5, device="cuda").requires_grad
                assert calls == [False]
            # The common wrapper must not consume options it does not own.
            image = torch.empty((2, 3, 4, 5, 6), device="cuda", pin_memory=False,
                                layout=torch.strided, memory_format=torch.channels_last_3d)
            assert image.is_contiguous(memory_format=torch.channels_last_3d)
            assert jt.core.dispatch_context([image]) == ("rocm", 0)
    finally:
        torch.set_default_dtype(original_dtype)


def test_rocm_copy_fallbacks_keep_placement_aliases_and_versions(monkeypatch):
    with torch.no_grad():
        host = torch.arange(12, dtype=torch.int32).reshape(3, 4)
        dst = torch.empty((3, 4), device="cuda", dtype=torch.float32)
        assert dst.copy_(host, non_blocking=True) is dst
        assert jt.core.dispatch_context([dst]) == ("rocm", 0)
        expected = np.arange(12, dtype=np.float32).reshape(3, 4)
        np.testing.assert_array_equal(dst.cpu().numpy(), expected)
        host_dst = torch.empty((3, 4), device="cpu")
        assert host_dst.copy_(dst) is host_dst and host_dst.device.type == "cpu"
        np.testing.assert_array_equal(host_dst.numpy(), expected)
        with pytest.raises(RuntimeError, match="overlap"):
            dst[:, 1:].copy_(dst[:, :-1])
        np.testing.assert_array_equal(dst.cpu().numpy(), expected)
        version = dst._version
        assert dst.copy_(dst) is dst and dst._version == version + 1

        fresh = torch.empty((3, 4), dtype=dst.dtype, device=dst.device)
        native_writer = torch.Tensor._copy_into
        calls = []

        def writer(self, source, sync_source=True):
            calls.append(self)
            return native_writer(self, source, sync_source)

        monkeypatch.setattr(torch.Tensor, "_copy_into", writer)
        assert fresh.copy_(dst) is fresh
        assert len(calls) == 1 and calls[0] is fresh
        np.testing.assert_array_equal(fresh.cpu().numpy(), expected)


def test_explicit_rocm_empty_with_grad_still_creates_a_leaf():
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip("ROCm device required")
    with forbid_backend_fallbacks(), torch.enable_grad():
        value = torch.empty((2, 3), device="cuda", requires_grad=True)
        assert value.is_leaf and value.requires_grad
        assert jt.core.dispatch_context([value]) == ("rocm", 0)


# ========================================================================
# test_torch_rocm_broadcast_gather.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks




@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('shape,axis,index_shape', [
    ((3, 13, 17), 2, (1, 13, 11)),
    ((7, 13, 17), 2, (7, 1, 11)),
    ((5, 13, 17, 19), 1, (1, 11, 1, 19)),
    ((5, 13), 1, (1, 11)),
])
def test_rocm_gather_broadcast_indices(index_dtype, shape, axis, index_shape):
    rng = np.random.default_rng(42)
    expected_shape = list(shape)
    expected_shape[axis] = index_shape[axis]
    data = rng.integers(-(1 << 52), 1 << 52, size=shape, dtype=np.int64)
    compact = rng.integers(0, shape[axis], size=index_shape, dtype=np.int64)
    backing = np.concatenate([compact, compact[::-1]], axis=0)
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(data, device='cuda')
        backing_tensor = torch.tensor(backing, dtype=index_dtype, device='cuda')
        index = backing_tensor[index_shape[0]:].expand(expected_shape)
        assert index.storage_offset() != 0 and not index.is_contiguous()
        expected = np.take_along_axis(data, np.broadcast_to(compact[::-1], expected_shape), axis=axis)
        for ids in (index, index.contiguous()):
            result = torch.gather(x, dim=axis, index=ids)
            assert jt.core.dispatch_context([result])[0] == 'rocm'
            np.testing.assert_array_equal(result.cpu().numpy(), expected)


@pytest.mark.parametrize('mask_shape', [(1, 5, 1), (5, 1)])
def test_rocm_broadcast_masked_scatter_guarded_count(mask_shape):
    # The expanded mask is larger than the guarded scalar-read budget.
    # Validation depends only on the small original mask and broadcast factor.
    raw = np.array([False, True, False, True, False]).reshape(mask_shape)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        mask = torch.tensor(raw, device='cuda')
        mask.sync()
        source = torch.arange(2 * 1025, dtype=torch.float32, device='cuda')
        source.sync()

        def forward(x):
            return x.masked_scatter(mask, source)

        step = torch.compile(forward, mode='reduce-overhead')
        try:
            def check(value):
                x = torch.full((1, 5, 1025), float(value), device='cuda')
                expected = np.full((1, 5, 1025), value, dtype=np.float32)
                expanded = np.broadcast_to(raw, expected.shape)
                expected[expanded] = np.arange(np.count_nonzero(expanded), dtype=np.float32)
                out = step(x)
                assert_torch_rocm_tensor(out)
                np.testing.assert_array_equal(out.cpu().numpy(), expected)

            for i in range(8):
                check(i)
            assert step.refused is None
            assert step.stats['graph'] > 0, step.graph_refused

            # Change coordinates at fixed count, then shrink the count to zero.
            raw.reshape(-1)[:] = [True, False, True, False, False]
            mask.copy_(torch.tensor(raw, device='cuda'))
            check(9)
            raw.fill(False)
            mask.zero_()
            check(10)
            # A larger count must still raise rather than silently clamping.
            mask.fill_(True)
            with pytest.raises(RuntimeError, match='number of elements of source'):
                step(torch.zeros((1, 5, 1025), device='cuda'))
        finally:
            step.invalidate()


@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
def test_rocm_masked_edge_indices_and_scatter_replay(index_dtype):
    # The edge tensor has fixed shape, but a boolean selection has a genuine
    # dynamic extent. Changing the selected positions without changing the
    # count must refresh the coordinates before HIP graph launch.
    data = np.arange(35, dtype=np.float32).reshape(7, 5)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        table = torch.tensor(data, device='cuda')

        def aggregate(edges):
            pairs = edges[:, edges[0] != edges[1]]
            source, target = pairs[0], pairs[1]
            messages = table.index_select(0, source)
            out = torch.zeros_like(table)
            out.scatter_add_(0, target[:, None].expand_as(messages), messages)
            return out

        step = jt.capture_step(aggregate, record=True)
        try:
            def check(i, remove):
                source = (np.arange(43) * 3 + i) % len(data)
                target = (source + 1 + i % 4) % len(data)
                loops = (np.arange(len(source)) + i) % len(source) < remove
                target[loops] = source[loops]
                keep = source != target
                expected = np.zeros_like(data)
                np.add.at(expected, target[keep], data[source[keep]])
                edges = torch.tensor(np.stack([source, target]), dtype=index_dtype, device='cuda')
                result = step(edges)
                assert_torch_rocm_tensor(result)
                np.testing.assert_array_equal(result.cpu().numpy(), expected)

            for i in range(8):
                check(i, 9)
            assert step.refused is None
            assert step.stats['graph'] > 0, step.graph_refused
            check(9, 0)  # The next compaction grows up to its original capacity.
            assert 'dynamic prefix changed' in step.last_invalidated
            launches = step.stats['graph']
            for i in range(10, 18):
                check(i, 0)
            assert step.refused is None
            assert step.stats['graph'] > launches, step.graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64])
def test_rocm_fixed_shape_scatter_replays_live_strided_indices(dtype):
    shape = (9, 13)
    raw = (np.arange(np.prod(shape)).reshape(shape) % 17).astype(np.int64)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        # Keep offset/strided views inside the captured step, not in its feeds.
        storage = np.empty((shape[1] * 2, shape[0]), dtype=np.int64)
        storage[::2], storage[1::2] = 99, raw.T
        backing = torch.tensor(storage, device='cuda', dtype=dtype)

        def body(packed):
            table = backing[1::2].transpose(0, 1)
            ids = packed[1::2]
            messages = table[ids]
            out = torch.ones_like(table)
            out.scatter_add_(0, ids[:, None].expand_as(messages), messages)
            return out, table.index_add(0, ids, messages)

        step = jt.capture_step(body, record=True)
        try:
            for i in range(8):
                ids = (np.arange(21, dtype=np.int64) * 5 + i) % shape[0] - shape[0]
                packed_ids = np.zeros(2 * len(ids), dtype=np.int64)
                packed_ids[1::2] = ids
                packed = torch.tensor(packed_ids, device='cuda')
                expected = np.zeros_like(raw)
                np.add.at(expected, ids, raw[ids])
                out, added = step(packed)
                for actual, reference in ((out, expected + 1), (added, raw + expected)):
                    assert_torch_rocm_tensor(actual)
                    readout = actual.float() if dtype == torch.bfloat16 else actual
                    np.testing.assert_array_equal(readout.cpu().numpy(), reference,
                                                  err_msg=f'iteration {i}: {step.stats}')
            assert step.refused is None
            assert step.stats['graph'] > 0, step.graph_refused
        finally:
            step.invalidate()


def test_rocm_gather_broadcast_indices_replay_reads_new_values():
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        data = np.arange(7 * 9 * 13, dtype=np.float32).reshape(7, 9, 13)
        fixed = torch.tensor(data, device='cuda')
        step = jt.capture_step(lambda indices: torch.gather(fixed, dim=-1, index=indices.expand(7, 9, 5)),
                              record=False)
        try:
            for i in range(6):
                compact = np.full((1, 9, 5), i, dtype=np.int64)
                tensor = torch.tensor(compact, device='cuda')
                expected = np.take_along_axis(data, np.broadcast_to(compact, (7, 9, 5)), axis=2)
                out = step(tensor)
                assert jt.core.dispatch_context([out])[0] == 'rocm'
                np.testing.assert_array_equal(out.cpu().numpy(), expected)
            assert step.refused is None and step.stats['replayed'] >= 2
        finally:
            step.invalidate()


# ========================================================================
# test_torch_rocm_single_index_copy.py
# ========================================================================

from unittest import mock
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor
from jittor.compat.torch.installers.numerical import indexing



@pytest.mark.parametrize('shape,dim,dtype', [((2,7,9),1,torch.float32),
    ((1,3,127,64),-2,torch.bfloat16),((7,32),0,torch.float16)])
def test_index_copy_single_slice_keeps_owner_and_history(shape, dim, dtype):
    rng=np.random.default_rng(877);base=rng.integers(-8,9,shape).astype('float32');axis=dim%len(shape)
    new_shape=shape[:axis]+(1,)+shape[axis+1:]
    with torch.no_grad():
        x=torch.tensor(base,dtype=dtype,device='cuda');alias=x.view(shape)
        pointer=x.data_ptr();previous=x.clone();expected=base.copy()
        src=torch.zeros(new_shape,device='cuda',dtype=dtype)
        # Mutate both the value and index while preserving outstanding reads.
        idx=torch.tensor([0],dtype=torch.int64,device='cuda')
        for step,pos in enumerate((0,shape[axis]-1,shape[axis]//2)):
            idx.fill_(pos);src.fill_(step+11);snapshot=x+2
            ver=x._version
            with mock.patch.object(indexing,'index_copy',side_effect=AssertionError('redundant clone')):
                ret=x.index_copy_(dim,idx,src)
            assert ret is x and x.data_ptr()==pointer
            assert x._version==ver+1
            assert_torch_rocm_tensor(x)
            np.testing.assert_array_equal(snapshot.float().cpu().numpy(),expected+2)
            selection=[slice(None)]*len(shape);selection[axis]=pos
            expected[tuple(selection)]=step+11
            np.testing.assert_array_equal(x.float().cpu().numpy(),expected)
            np.testing.assert_array_equal(alias.float().cpu().numpy(),expected)
        np.testing.assert_array_equal(previous.float().cpu().numpy(),base)


def test_index_copy_out_of_place_and_overlap_retain_generic_owner():
    raw=np.arange(24,dtype=np.float32).reshape(4,6)
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda'); idx=torch.tensor([2],device='cuda',dtype=torch.int64)
        source=x[0:1]; changed=x.index_copy(0,idx,source)
        np.testing.assert_array_equal(x.cpu().numpy(),raw)
        expected=raw.copy();expected[2]=raw[0];np.testing.assert_array_equal(changed.cpu().numpy(),expected)
        with mock.patch.object(indexing,'index_copy',wraps=indexing.index_copy) as generic:
            x.index_copy_(0,idx,source);assert generic.call_count==1
        np.testing.assert_array_equal(x.cpu().numpy(),expected)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('captured', [False, True])
def test_public_slice_store_reuses_live_storage(axis, captured):
    shape = (2, 5, 7)
    expected = np.zeros(shape, dtype=np.float32)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        x = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
        x.sync()
        alias = x.transpose(1, 2)
        pointer = x.data_ptr()
        version = x._version
        snapshot = alias + 1
        source_shape = shape[:axis] + (1,) + shape[axis+1:]
        accepted = []
        native = torch.Tensor._try_indexed_storage_write

        def observed(self, value, indices, axes):
            result = native(self, value, indices, axes)
            accepted.append(result)
            return result

        def write(values, index):
            x.index_copy_(axis, index, values)
            return x + 2

        step = torch.compile(write, mode='reduce-overhead') if captured else write
        try:
            with mock.patch.object(torch.Tensor, '_try_indexed_storage_write', observed):
                for i in range(7):
                    pos = i % shape[axis]
                    index = torch.tensor([pos], dtype=torch.int64, device='cuda')
                    values = torch.full(source_shape, i + 1, dtype=x.dtype, device='cuda')
                    old_version = x._version
                    old_captured = step.stats.get('captured', 0) if captured else 0
                    result = step(values, index)
                    selector = [slice(None)] * len(shape)
                    selector[axis] = pos
                    expected[tuple(selector)] = i + 1
                    np.testing.assert_array_equal(result.float().cpu().numpy(), expected + 2)
                    np.testing.assert_array_equal(alias.float().cpu().numpy(), expected.transpose(0, 2, 1))
                    assert x.data_ptr() == pointer
                    assert x._version == alias._version
                    if captured and step.stats.get('captured', 0) > old_captured:
                        # The existing StepCapture state commit rebinding also
                        # counts a version update once at initial capture.
                        assert old_version < x._version <= old_version + 2
                    else:
                        assert x._version == old_version + 1
            assert accepted and all(accepted)
            if captured:
                assert step.refused is None and step.stats['replayed'] >= 2
            np.testing.assert_array_equal(snapshot.float().cpu().numpy(), 1)
        finally:
            if captured:
                step.invalidate()


def test_eager_slice_store_survives_dropped_holder_with_detached_alias():
    with torch.no_grad():
        target = torch.zeros((5, 3), device='cuda')
        target.sync()
        alias = target.detach()
        before = alias + 5
        expected = np.zeros((5, 3), dtype=np.float32)
        expected[2] = 9
        original = torch.Tensor._try_indexed_storage_write
        hits = []

        def observed(self, value, indices, axes):
            ok = original(self, value, indices, axes)
            hits.append(ok)
            return ok

        with mock.patch.object(torch.Tensor, '_try_indexed_storage_write', observed):
            target.index_copy_(0, torch.tensor([2], device='cuda', dtype=torch.int64),
                               torch.full((1, 3), 9.0, device='cuda'))
        del target
        assert hits == [True]
        np.testing.assert_array_equal(alias.cpu().numpy(), expected)
        np.testing.assert_array_equal(before.cpu().numpy(), np.full((5, 3), 5))
        assert alias._version == 1


def test_multi_index_copy_is_not_sent_to_single_store():
    with torch.no_grad():
        x = torch.zeros((4, 6), device='cuda')
        x.sync()
        values = torch.ones((2, 6), device='cuda') * 7
        idx = torch.tensor([1, 1], device='cuda', dtype=torch.int64)
        with mock.patch.object(torch.Tensor, '_try_indexed_storage_write',
                               side_effect=AssertionError('single-index path on duplicates')):
            x.index_copy_(0, idx, values)
        expected = np.zeros((4, 6), dtype=np.float32)
        expected[1] = 7
        np.testing.assert_array_equal(x.cpu().numpy(), expected)


@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
def test_captured_single_advanced_axis_keeps_negative_index_semantics(index_dtype):
    expected = np.zeros((3,5,7), dtype=np.float32)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        x = torch.zeros((3,5,7), device='cuda')
        x.sync()
        snapshots = []
        calls = []
        direct = torch.Tensor._try_indexed_storage_write

        def observed(self, value, indices, axes):
            accepted = direct(self, value, indices, axes)
            calls.append(accepted)
            return accepted

        def write(value, index):
            x[:, index, :] = value
            return x + 1

        step = torch.compile(write, mode='reduce-overhead')
        try:
            with mock.patch.object(torch.Tensor, '_try_indexed_storage_write', observed):
                for i, idx in enumerate((-1, 0, 3, -3, 1, -2, 2)):
                    snapshots.append((x + 4, expected.copy()+4))
                    value = torch.full((3,1,7), float(i+1), device='cuda')
                    result = step(value, torch.tensor([idx], dtype=index_dtype, device='cuda'))
                    expected[:,idx,:] = i+1
                    np.testing.assert_array_equal(result.cpu().numpy(), expected+1)
                assert any(calls)
                assert step.stats['replayed'] >= 2 and step.refused is None
            for actual, reference in snapshots:
                np.testing.assert_array_equal(actual.cpu().numpy(), reference)
        finally:
            step.invalidate()


def test_single_store_declines_alias_roots_and_unsafe_execution_contexts():
    with torch.no_grad():
        x = torch.arange(35, device='cuda').float().reshape(5,7).clone()
        x.sync()
        idx = torch.tensor([4], dtype=torch.int64, device='cuda')
        expected = x.cpu().numpy().copy()
        # The alias's pending physical slice names a different holder, not
        # the source root. Its shared allocation still intersects x.
        alias = x.detach()
        src = alias[0:1]
        assert not x._try_indexed_storage_write(src, [idx], [0])
        dense = torch.ones((1,7), device='cuda')
        with jt.flag_scope(keep_graph=1):
            assert not x._try_indexed_storage_write(dense, [idx], [0])
        cpu = torch.ones((1,7), device='cpu')
        assert not x._try_indexed_storage_write(cpu, [idx], [0])
        np.testing.assert_array_equal(x.cpu().numpy(), expected)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_single_slice_store_preserves_special_values(dtype):
    raw = np.array([0., -0., np.nan, np.inf, -np.inf, .125, -.125], dtype=np.float32)
    with torch.no_grad():
        x = torch.ones((3,7), device='cuda', dtype=dtype)
        x.sync()
        src = torch.tensor(raw.reshape(1,7), device='cuda', dtype=dtype)
        x.index_copy_(0, torch.tensor([1], device='cuda', dtype=torch.int64), src)
        out = x.float().cpu().numpy()
        np.testing.assert_array_equal(out[1], raw)
        finite_sign = ~np.isnan(raw)
        np.testing.assert_array_equal(np.signbit(out[1][finite_sign]), np.signbit(raw[finite_sign]))
        np.testing.assert_array_equal(out[[0,2]], np.ones((2,7),dtype=np.float32))


def test_inplace_nograd_slice_increments_saved_version():
    x = torch.tensor([[1., 2.], [3., 4.]], device='cuda', requires_grad=True)
    value = (x * x).sum()
    value.sync()
    version = x._version
    pointer = x.data_ptr()
    with torch.no_grad():
        x.index_copy_(0, torch.tensor([0],device='cuda',dtype=torch.int64),
                      torch.tensor([[5.,6.]],device='cuda'))
    assert x.requires_grad and x._version == version + 1 and x.data_ptr() == pointer
    with pytest.raises(RuntimeError, match='modified by an inplace'):
        value.backward()



def test_eager_single_slice_orders_auto_flushed_readers():
    from jittor._runtime.fallback import forbid_backend_fallbacks
    expected = np.zeros((64,128), dtype=np.float32)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(
            auto_graph_replay=0, async_execution=1, auto_flush_ops=1, async_flush_ops=1):
        x = torch.zeros((64,128),device='cuda')
        x.sync()
        alias=x.transpose(0,1)
        seen=[]
        hits=[]
        native=torch.Tensor._try_indexed_storage_write
        def observed(self,*args):
            ok=native(self,*args);hits.append(ok);return ok
        with mock.patch.object(torch.Tensor,'_try_indexed_storage_write',observed):
            for i in range(4):
                old = alias * 2 + 1
                seen.append((old, expected.transpose().copy()*2+1))
                idx=torch.tensor([i*7],device='cuda',dtype=torch.int64)
                source=torch.full((1,128),i+2.,device='cuda')
                x.index_copy_(0,idx,source)
                expected[i*7]=i+2
        assert hits == [True]*4
        for result, ref in seen:
            np.testing.assert_array_equal(result.float().cpu().numpy(),ref)
        np.testing.assert_array_equal(alias.float().cpu().numpy(),expected.transpose())
        assert_torch_rocm_tensor(x)


# ========================================================================
# test_torch_rocm_channels_last_join.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor
from jittor.backends.rocm.kernels import concatenation
from jittor._runtime.dispatch import override_kernel



def _inputs(n, h, w, channels, dtype):
    rng = np.random.default_rng(81)
    values = []
    inputs = []
    for i, c in enumerate(channels):
        raw = rng.standard_normal((n,h,w,c), dtype=np.float32)
        raw.reshape(-1)[:5] = [0., -0., np.nan, np.inf, -np.inf]
        x = torch.tensor(raw, device='cuda', dtype=dtype).permute(0,3,1,2)
        x.sync()
        inputs.append(x)
        values.append(x.float().cpu().numpy())
    return inputs, values


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('n,h,w,channels,dim', [
    (1,64,64,[64,128],1), (2,53,47,[17,33,80],-3), (1,35,99,[91,112,71],1),
])
def test_channel_join_layout_and_full_output(dtype,n,h,w,channels,dim):
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'),torch.no_grad():
        xs,values=_inputs(n,h,w,channels,dtype)
        assert concatenation._geometry(xs,dim,channels_last=True) is not None
        assert concatenation._geometry(xs,dim) is None
        # The provider publishes a detached holder, which may add a CloneOp.
        # Count the actual tiled builder rather than asserting the outer op name.
        with mock.patch.object(concatenation, '_channel_join', wraps=concatenation._channel_join) as routed:
            output=torch.cat(xs,dim=dim)
            assert routed.call_count == 1
        assert_torch_rocm_tensor(output)
        assert output.is_contiguous() and output.dtype == dtype and not output.requires_grad
        expected=np.concatenate(values,axis=1)
        actual=output.float().cpu().numpy()
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(np.signbit(actual[actual==0]),np.signbit(expected[expected==0]))
        with override_kernel('tensor.concat','rocm',None):
            old=torch.cat(xs,dim=dim)
            assert old.is_contiguous()
            np.testing.assert_array_equal(old.float().cpu().numpy(),expected)


def test_channel_join_replay_retains_snapshots_and_unequal_widths():
    with jt.flag_scope(auto_graph_replay=0,backend_fallback='error'),torch.no_grad():
        def work(*xs):
            return torch.cat(xs,dim=1)
        runner=torch.compile(work,mode='reduce-overhead')
        pool=[_inputs(2,31,65,[17,80],torch.float16)[0] for i in range(3)]
        saved=[]
        try:
            for i in range(7):
                xs=pool[i%3]
                if i==5:
                    xs[0].add_(1)
                expected=np.concatenate([x.float().cpu().numpy() for x in xs],1)
                result=runner(*xs)
                assert_torch_rocm_tensor(result)
                np.testing.assert_array_equal(result.float().cpu().numpy(),expected)
                saved.append((result,expected))
            assert runner.stats['replayed'] > 0
            for result,expected in saved:
                np.testing.assert_array_equal(result.float().cpu().numpy(),expected)
        finally:
            runner.invalidate()


def test_channel_join_reads_inputs_before_mutations_and_rejects_unsupported_views():
    with jt.flag_scope(auto_graph_replay=0,backend_fallback='error'),torch.no_grad():
        xs,values=_inputs(1,64,64,[64,128],torch.bfloat16)
        expected=np.concatenate([values[0],values[1],values[0]],1)
        out=torch.cat([xs[0],xs[1],xs[0]],dim=1)
        xs[0].fill_(2.)
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.float().cpu().numpy(),expected)
        out.fill_(3.)
        np.testing.assert_array_equal(xs[0].float().cpu().numpy(),np.full(values[0].shape,2.))
        assert concatenation._geometry([xs[0][:,:,:,::2]]*4,1,channels_last=True) is None
        assert concatenation._geometry([xs[0],xs[0].contiguous()],1,channels_last=True) is None
        assert concatenation._geometry([xs[0],xs[1].float()],1,channels_last=True) is None


def test_channel_join_keeps_training_owner():
    with jt.flag_scope(auto_graph_replay=0,backend_fallback='error'),torch.enable_grad():
        root=torch.ones((1,64,64,64),device='cuda',dtype=torch.float16,requires_grad=True)
        x=root.permute(0,3,1,2)
        assert concatenation._geometry([x]*2,1,channels_last=True) is None
        y=torch.cat([x,x],dim=1)
        y.float().sum().backward()
        assert_torch_rocm_tensor(root.grad)
        np.testing.assert_array_equal(root.grad.float().cpu().numpy(),np.full((1,64,64,64),2.))


def test_channel_join_nonzero_batch_offset_and_cpu_placement_decline():
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        rng = np.random.default_rng(83)
        raw = rng.integers(-7, 8, size=(3, 41, 57, 41)).astype(np.float32)
        root = torch.tensor(raw, device='cuda', dtype=torch.float16)
        root.sync()
        x = root[1:].permute(0, 3, 1, 2)
        assert x._storage_offset() != 0
        assert concatenation._geometry((x, x), 1, channels_last=True) is None
        expected = np.concatenate([raw[1:].transpose(0, 3, 1, 2)] * 2, axis=1)
        with mock.patch.object(concatenation, '_channel_join', wraps=concatenation._channel_join) as routed:
            out = torch.cat((x, x), 1)
            assert routed.call_count == 0
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.float().cpu().numpy(), expected)

        cpu = torch.tensor(raw, device='cpu', dtype=torch.float16).permute(0, 3, 1, 2)
        cpu.sync()
        assert concatenation._geometry((cpu, cpu), 1, channels_last=True) is None
        out = torch.cat((cpu, cpu), 1)
        assert out.device.type == 'cpu'
        np.testing.assert_array_equal(out.float().numpy(), np.concatenate([raw.transpose(0, 3, 1, 2)] * 2, 1))
        gpu = root.permute(0, 3, 1, 2)
        with pytest.raises(RuntimeError, match='same backend and device|same device'):
            torch.cat((gpu, cpu), 1).sync()


def test_channel_join_live_code_constructor_and_eligibility_override():
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        xs, values = _inputs(1, 64, 64, [17, 80], torch.float16)
        assert concatenation._geometry(xs, 1, channels_last=True) is not None
        expected = np.concatenate(values, 1)
        with mock.patch.object(jt, 'code', wraps=jt.code) as constructor:
            result = torch.cat(xs, 1)
            assert any(call.kwargs.get('backend') == 'rocm' and call.kwargs.get('cuda_header') == concatenation._CL_HEADER
                       for call in constructor.call_args_list)
        np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
        # The C++ ineligible shortcut must not bypass live Python admission.
        small, values = _inputs(1, 11, 13, [5, 7], torch.float16)
        assert not concatenation.supported(small, 1)
        with mock.patch.object(concatenation, '_CL_MIN_ELEMENTS', 1):
            assert concatenation.supported(small, 1)
            with mock.patch.object(concatenation, '_channel_join', wraps=concatenation._channel_join) as routed:
                result = torch.cat(small, 1)
                assert routed.call_count == 1
        assert_torch_rocm_tensor(result)
        np.testing.assert_array_equal(result.float().cpu().numpy(), np.concatenate(values, 1))


def test_channel_join_leaves_no_grad_view_history_pending():
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        root = torch.ones((2, 47, 41, 35), device='cuda', dtype=torch.float16, requires_grad=True)
        x = root.permute(0, 3, 1, 2)
        root.requires_grad_(False)
        with torch.no_grad():
            root.fill_(2.)
            assert concatenation._geometry((x, x), 1, channels_last=True) is not None
            version = root._autograd_version()
            output = torch.cat((x, x), 1)
            assert_torch_rocm_tensor(output)
            np.testing.assert_array_equal(output.float().cpu().numpy(), np.full(tuple(output.shape), 2.))
            assert root._autograd_version() == version
        root.requires_grad_(True)
        expected = (np.arange(x.numel(), dtype=np.float32) % 7 - 3).reshape(tuple(x.shape))
        weight = torch.tensor(expected, device='cuda')
        gx, gy = torch.autograd.grad((x.float() * weight).sum(), (root, x), allow_unused=True)
        assert gx is not None
        assert_torch_rocm_tensor(gx)
        np.testing.assert_array_equal(gx.float().cpu().numpy(), expected.transpose(0, 2, 3, 1))
        np.testing.assert_array_equal(gy.float().cpu().numpy(), expected)


# ========================================================================
# test_torch_rocm_multi_join.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel
from jittor.backends.rocm.kernels import concatenation



@pytest.mark.parametrize('kind,dim', [('cat', 1), ('cat', -1), ('stack', 0), ('stack', -1)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_ordinary_torch_route_matches_full_output(kind, dim, dtype):
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        raw = [np.arange(2*3*8, dtype=np.float32).reshape(2, 3, 8) % 9 + i for i in range(8)]
        xs = tuple(torch.tensor(a, device='cuda', dtype=dtype) for a in raw)
        expected = (np.concatenate if kind == 'cat' else np.stack)(raw, axis=dim)
        # Assert the public call reaches the fast provider rather than simply
        # checking an independent direct-call kernel on the same device.
        provider_name = 'concat' if kind == 'cat' else 'stack'
        provider = getattr(concatenation, provider_name)
        with mock.patch.object(concatenation, provider_name, wraps=provider) as called:
            out = getattr(torch, kind)(xs, dim=dim)
            assert_torch_rocm_tensor(out)
            assert called.call_count == 1
        assert out.dtype == dtype and out.is_contiguous() and not out.requires_grad
        np.testing.assert_array_equal(out.float().cpu().numpy(), expected)


@pytest.mark.parametrize('kind,dim', [('cat', 1), ('stack', 0)])
def test_join_snapshot_with_repeated_overlapping_inputs(kind, dim):
    raw = np.arange(5*8, dtype=np.float32).reshape(5, 8)
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        owner = torch.tensor(raw, device='cuda', requires_grad=True)
        # Two overlapping, contiguous slices with an offset; the copy must
        # respect each logical pointer and not alias either storage.
        a, b = owner[:4], owner[1:]
        assert a._storage_is_contiguous() and b._storage_is_contiguous()
        xs = [a, b] * 4
        want = (np.concatenate if kind == 'cat' else np.stack)([raw[:4], raw[1:]]*4, axis=dim)
        out = getattr(torch, kind)(xs, dim=dim)
        owner.add_(100)  # update before materializing the pending join
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.cpu().numpy(), want)
        owner.add_(100)  # update after consuming the join
        np.testing.assert_array_equal(out.cpu().numpy(), want)
        out.fill_(-5)
        np.testing.assert_array_equal(owner.cpu().numpy(), raw+200)
        np.testing.assert_array_equal(out.cpu().numpy(), np.full(want.shape, -5, np.float32))


@pytest.mark.parametrize('kind,dim', [('cat', 1), ('stack', 0)])
def test_compile_join_replay_new_inputs_and_old_outputs(kind, dim):
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        op = getattr(torch, kind)
        oracle = np.concatenate if kind == 'cat' else np.stack
        def fn(*inputs):
            return op(inputs, dim=dim)
        compiled = torch.compile(fn, mode='reduce-overhead')
        saved = []
        # Rotating pool of distinct argument values and addresses, then an
        # in-place update to a previously used argument. None of this may
        # change an earlier returned join or leave stale captured pointers.
        raw = [[np.full((2, 3, 8), 64*j+i, dtype=np.float32) for i in range(8)]
               for j in range(3)]
        pool = [tuple(torch.tensor(v, device='cuda') for v in batch) for batch in raw]
        for step in range(7):
            i = step % 3
            out = compiled(*pool[i])
            assert_torch_rocm_tensor(out)
            want = oracle(raw[i], axis=dim)
            saved.append((out, want))
            np.testing.assert_array_equal(out.cpu().numpy(), want)
        for x, a in zip(pool[0], raw[0]):
            x.add_(17)
            a += 17
        new = compiled(*pool[0])
        assert_torch_rocm_tensor(new)
        np.testing.assert_array_equal(new.cpu().numpy(), oracle(raw[0], axis=dim))
        for out, want in saved:
            np.testing.assert_array_equal(out.cpu().numpy(), want)
        assert compiled.stats['replayed'] > 0


def test_join_override_and_unsupported_paths():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        raw = np.arange(24, dtype=np.float32).reshape(4, 6)
        x = torch.tensor(raw, device='cuda')
        xs = [x]*8
        with override_kernel('tensor.concat', 'rocm', None):
            np.testing.assert_array_equal(torch.cat(xs, dim=1).cpu().numpy(), np.concatenate([raw]*8, 1))
        original = registered_kernel('tensor.concat', 'rocm')
        assert original is not None
        calls = []
        def trace(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)
        with override_kernel('tensor.concat', 'rocm', trace):
            out = torch.cat(xs, dim=1)
            assert_torch_rocm_tensor(out)
            np.testing.assert_array_equal(out.cpu().numpy(), np.concatenate([raw]*8, 1))
            assert len(calls) == 1
        # The existing stack override must still own the public stack call.
        with override_kernel('misc.stack_no_grad', 'rocm', lambda *args, **kw: None):
            np.testing.assert_array_equal(torch.stack(xs, dim=-1).cpu().numpy(), np.stack([raw]*8, -1))
        for kind in ('cat', 'stack'):
            view = x.transpose(0, 1)
            assert not view._storage_is_contiguous()
            expected = (np.concatenate if kind == 'cat' else np.stack)([raw.T]*8, axis=0)
            out = getattr(torch, kind)([view]*8, dim=0)
            assert_torch_rocm_tensor(out)
            np.testing.assert_array_equal(out.cpu().numpy(), expected)
        # out= and promotion stay owned by the public Torch API.
        target = torch.empty((4, 48), device='cuda')
        assert torch.cat(xs, dim=1, out=target) is target
        np.testing.assert_array_equal(target.cpu().numpy(), np.concatenate([raw]*8, 1))
        mixed = [x, x.half()]
        assert not concatenation.supported(mixed, 0)
        with override_kernel('tensor.concat', 'rocm', None):
            ref = torch.cat(mixed, 0)
        got = torch.cat(mixed, 0)
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got.cpu().numpy(), ref.cpu().numpy())


@pytest.mark.parametrize('kind,dim', [('cat', 1), ('stack', 0)])
def test_join_training_gradient_unchanged(kind, dim):
    x = torch.ones((2, 3), device='cuda', requires_grad=True)
    assert not concatenation.supported([x]*4, 1)
    out = getattr(torch, kind)([x]*4, dim=dim)
    out.sum().backward()
    assert_torch_rocm_tensor(x.grad)
    np.testing.assert_array_equal(x.grad.cpu().numpy(), np.full((2,3), 4, np.float32))


def test_join_does_not_force_mixed_placement_to_hip():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        gpu = torch.ones((2, 3), device='cuda')
        cpu = torch.ones((2, 3), device='cpu')
        # Materialize both explicit placements: pending scalar constants may
        # legitimately retarget, but actual CPU/GPU tensors must not be joined.
        assert_torch_rocm_tensor(gpu)
        cpu.sync()
        for kind in ('cat', 'stack'):
            with pytest.raises(RuntimeError, match='same backend and device|same device'):
                getattr(torch, kind)([gpu, cpu] * 4, dim=0).sync()


@pytest.mark.parametrize('kind,dim', [('cat', 1), ('stack', -1)])
def test_join_to_mean_replay_with_live_inputs(kind, dim):
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        op = getattr(torch, kind)
        def fn(*args):
            return op(args, dim=dim).mean()
        raw = [[np.full((128, 80), 8*k+i, dtype=np.float32)
                for i in range(4)] for k in range(3)]
        pool = [tuple(torch.tensor(a, device='cuda') for a in arrays) for arrays in raw]
        probe = fn(*pool[0])
        assert probe._producer_name() == 'code'
        assert probe.shape == () and probe.dtype == torch.float32 and not probe.requires_grad
        assert_torch_rocm_tensor(probe)
        runner = torch.compile(fn, mode='reduce-overhead')
        saved = []
        for i in range(7):
            coords = i % len(pool)
            output = runner(*pool[coords])
            assert_torch_rocm_tensor(output)
            expected = 8*coords + 1.5
            np.testing.assert_allclose(output.item(), expected)
            saved.append((output, expected))
        pool[0][2].add_(16)
        np.testing.assert_allclose(runner(*pool[0]).item(), 5.5)
        resized = tuple(torch.full((96, 102), 4.0+i, device='cuda') for i in range(4))
        np.testing.assert_allclose(runner(*resized).item(), 5.5)
        for output, expected in saved:
            np.testing.assert_allclose(output.item(), expected)
        assert runner.stats['replayed'] > 0


def test_join_mean_alias_input_and_output_mutations():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        owner = torch.ones((256, 128), device='cuda')
        other = torch.full((256, 128), 3.0, device='cuda')
        joined = torch.cat([owner, other], dim=1)
        avg = joined.mean()
        assert avg._producer_name() == 'code'
        owner[:128].fill_(5.)
        assert_torch_rocm_tensor(avg)
        np.testing.assert_allclose(avg.item(), 2.)
        np.testing.assert_allclose(joined.mean().item(), 2.)
        joined[:, :128].fill_(-2.)
        np.testing.assert_allclose(joined.mean().item(), .5)
        np.testing.assert_allclose(owner.mean().item(), 3.)
        late = torch.cat([owner, other], dim=1)
        owner.fill_(11.)
        np.testing.assert_allclose(late.mean().item(), 3.)


def test_join_mean_leaves_other_reductions_with_existing_owner():
    x = torch.ones((128, 128), device='cuda', requires_grad=True)
    y = torch.cat([x] * 4, dim=1)
    mean = y.mean()
    assert mean.requires_grad and mean._producer_name() != 'code'
    mean.backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(), np.full((128, 128), 1/(128*128)))
    with torch.no_grad():
        y = torch.cat([x] * 4, dim=0)
        assert y.mean(dim=0)._producer_name() != 'code'
        assert y.mean(dtype=torch.float64).dtype == torch.float64
        assert y.sum()._producer_name() != 'code'


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.int64])
@pytest.mark.parametrize('strided', [False, True])
def test_native_eager_join_metadata_route(dtype, strided):
    # A profiler observes calls but cannot replace the bound implementation.
    import cProfile
    from jittor.ops import concatenation as primitive
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        raw = np.arange(5 * 7 * 11, dtype=np.float32).reshape(5, 7, 11) % 17
        x = torch.tensor(raw, device='cuda', dtype=dtype)
        if strided:
            inputs = (x[..., 6:], x[..., :6])
            want = np.concatenate((raw[..., 6:], raw[..., :6]), -1)
            axis = -1
        else:
            # Contiguous views with a nonzero offset; lengths along the join
            # axis differ, and the raw owner may be updated later.
            inputs = (x[1:3], x[4:])
            want = np.concatenate((raw[1:3], raw[4:]), 0)
            axis = 0
        prof = cProfile.Profile()
        with prof:
            result = torch.cat(inputs, dim=axis)
        codes = {entry.code for entry in prof.getstats()}
        assert concatenation._geometry.__code__ not in codes
        assert primitive._concat_after_kernel.__code__ not in codes
        x.add_(1)
        assert_torch_rocm_tensor(result)
        assert result.dtype == dtype and not result.requires_grad
        np.testing.assert_array_equal(result.float().cpu().numpy(), want)
        result.fill_(7)
        np.testing.assert_array_equal(x.float().cpu().numpy(), raw + 1)


def test_native_eager_join_reuses_code_across_length_and_dtype_changes():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        # Keep rank, axis and arity fixed but interleave dtype signatures and
        # change both row count and widths. Do not reuse any operand storage.
        for rows, width, append in ((2, 5, 1), (3, 8, 4), (1, 21, 7)):
            for dtype in (torch.bfloat16, torch.int32, torch.float32):
                raw = np.arange(rows * (width + append), dtype=np.float32)
                raw = (raw % 43).reshape(rows, width + append)
                left = torch.tensor(raw[:, :width].copy(), device='cuda', dtype=dtype)
                right = torch.tensor(raw[:, width:].copy(), device='cuda', dtype=dtype)
                result = torch.cat((left, right), dim=-1)
                assert result.dtype == dtype and not result.requires_grad
                assert_torch_rocm_tensor(result)
                np.testing.assert_array_equal(result.float().cpu().numpy(), raw)


def test_large_float_join_only_bypasses_marker_for_views():
    import cProfile
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        # The dense slices have both a nonzero offset and real view provenance.
        # A large FP32 join of them never receives the join-to-mean marker.
        raw = np.arange(300 * 128, dtype=np.float32).reshape(300, 128) % 43
        root = torch.tensor(raw, device='cuda')
        a, b = root[1:145], root[150:294]
        assert a._has_view_provenance() and b._has_view_provenance()
        assert a._storage_is_contiguous() and b._storage_is_contiguous()
        assert a._storage_offset() and b._storage_offset()
        assert a.numel() + b.numel() >= concatenation._MEAN_MIN_ELEMENTS
        prof = cProfile.Profile()
        with prof:
            joined = torch.cat((a, b), dim=0)
        assert concatenation._geometry.__code__ not in {e.code for e in prof.getstats()}
        assert getattr(joined, '_rocm_join_mean_provenance', None) is None
        expected = np.concatenate((raw[1:145], raw[150:294]))
        root.add_(1)
        assert_torch_rocm_tensor(joined)
        np.testing.assert_array_equal(joined.cpu().numpy(), expected)
        joined.fill_(0)
        np.testing.assert_array_equal(root.cpu().numpy(), raw + 1)

        # For large plain inputs the Python owner still supplies the marker
        # and its lazy full-mean provider. The existing optimization is intact.
        p = torch.tensor(raw[:144].copy(), device='cuda')
        q = torch.tensor(raw[144:288].copy(), device='cuda')
        assert not p._has_view_provenance() and not q._has_view_provenance()
        prof = cProfile.Profile()
        with prof:
            large = torch.cat((p, q), dim=0)
        assert concatenation._geometry.__code__ in {e.code for e in prof.getstats()}
        assert getattr(large, '_rocm_join_mean_provenance', None) is not None
        mean = large.mean()
        assert mean._producer_name() == 'code'
        np.testing.assert_allclose(mean.item(), raw[:288].mean(), rtol=2e-6)

        # A live user-visible provenance override keeps the Python path.
        # The native metadata test cannot stand in for that override.
        owner = type(a)
        bound = owner._has_view_provenance
        calls = []
        def observe(t):
            calls.append(t)
            return bound(t)
        with mock.patch.object(owner, '_has_view_provenance', observe):
            again = torch.cat((a, b), dim=0)
            assert calls
            assert_torch_rocm_tensor(again)
            np.testing.assert_array_equal(again.cpu().numpy(), expected + 1)


def test_native_eager_join_owner_mutations_do_not_bypass_python():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        x = torch.arange(60, device='cuda', dtype=torch.float16).reshape(3, 4, 5)
        expected = np.concatenate([x.float().cpu().numpy()] * 2, axis=1)
        orig = concatenation._geometry
        with mock.patch.object(concatenation, '_geometry', wraps=orig) as observed:
            output = torch.cat((x, x), dim=1)
            assert observed.call_count >= 1
            np.testing.assert_array_equal(output.float().cpu().numpy(), expected)
        owner = type(x)
        native_numel = owner.numel
        calls = []
        def observed_numel(self):
            calls.append(self)
            return native_numel(self)
        with mock.patch.object(owner, 'numel', observed_numel):
            output = torch.cat((x, x), dim=1)
            np.testing.assert_array_equal(output.float().cpu().numpy(), expected)
        assert calls
        # A live override must own the operation even where the standard
        # provider's exact metadata would otherwise enter the shortcut.
        hits = []
        def choose(inputs, dim):
            hits.append(dim)
            return concatenation.concat(inputs, dim)
        with override_kernel('tensor.concat', 'rocm', choose):
            output = torch.cat((x, x), dim=1)
            np.testing.assert_array_equal(output.float().cpu().numpy(), expected)
        assert hits == [1]


@pytest.mark.parametrize('strided', [False, True])
def test_eager_join_leaves_no_grad_view_history_pending(strided):
    # A no-grad concat reads bytes but must not consume the view's pending AD
    # epoch while its root is temporarily frozen. Reactivation before a real
    # grad-mode use should behave like the existing Python owner.
    x = torch.tensor(np.arange(6, dtype=np.float32).reshape(2, 3),
                     device='cuda', requires_grad=True)
    y = x.t() if strided else x.view(2, 3)
    x.requires_grad_(False)
    with torch.no_grad():
        x.fill_(7)
        joined = torch.cat((y, y), dim=0)
        assert_torch_rocm_tensor(joined)
        np.testing.assert_array_equal(joined.float().cpu().numpy(), np.full(tuple(joined.shape), 7.))
    x.requires_grad_(True)
    raw = np.arange(1, 7, dtype=np.float32).reshape(tuple(y.shape))
    weight = torch.tensor(raw, device='cuda')
    gx, gy = torch.autograd.grad((y * weight).sum(), (x, y), allow_unused=True)
    assert gx is not None
    np.testing.assert_array_equal(gx.cpu().numpy(), raw.T if strided else raw)
    np.testing.assert_array_equal(gy.cpu().numpy(), raw)


@pytest.mark.parametrize('restriction', ['dtype', 'mode', 'limits'])
def test_join_binding_respects_restricted_default_registration(restriction):
    # Simulate the registry/contract seen by a newly installed frontend, with
    # the same function identities but nonstandard eligibility.
    import cProfile
    from jittor.backends.rocm import kernels
    from jittor.ops import concatenation as primitive
    from jittor.compat.torch.installers.tensor.methods import _bind_rocm_join_builder
    from contextlib import ExitStack
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        x = torch.ones((3, 5), device='cuda', dtype=torch.bfloat16)
        try:
            with ExitStack() as stack:
                if restriction == 'limits':
                    stack.enter_context(mock.patch.object(concatenation, '_MAX_INPUTS', 1))
                else:
                    dtypes = {'float32'} if restriction == 'dtype' else concatenation.DTYPES
                    modes = {0} if restriction == 'mode' else None
                    stack.enter_context(override_kernel('tensor.concat', 'rocm', kernels._concat,
                        supports=kernels._supports_concat, dtypes=dtypes, runtime_modes=modes, priority=100))
                _bind_rocm_join_builder(jt, torch.Tensor)
                prof = cProfile.Profile()
                with prof:
                    result = torch.cat((x, x), dim=0)
                assert primitive._concat_after_kernel.__code__ in {entry.code for entry in prof.getstats()}
                assert_torch_rocm_tensor(result)
                np.testing.assert_array_equal(result.float().cpu().numpy(), np.ones((6, 5)))
        finally:
            _bind_rocm_join_builder(jt, torch.Tensor)


# ========================================================================
# test_torch_rocm_stack.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt

from jittor._runtime.dispatch import registered_kernel, override_kernel
from jittor.backends.cuda.kernels.misc.tensor_ops import _stack_no_grad_cuda_fast
from jittor.ops.shape_ops import _stack_cpu_source
from _helpers.rocm import native_rocm



def _device(value):
    value.sync()
    assert value.device.type == "cuda" and value.location() == "device"
    assert jt.core.dispatch_context([value])[0] == "rocm"


def test_rocm_stack_rotary_style_strided_views():
    raw = np.arange(48, dtype=np.float32).reshape(2, 3, 4, 2) / 16
    with torch.no_grad():
        x = torch.tensor(raw, device="cuda", dtype=torch.bfloat16)
        real, imag = x.unbind(-1)
        assert not real._storage_is_contiguous()
        assert not imag._storage_is_contiguous()
        xs = [-imag, real]
        assert _stack_no_grad_cuda_fast(xs, -1, _stack_cpu_source) is not None
        result = torch.stack(xs, -1)
        _device(result)
        assert result.dtype == torch.bfloat16 and result.is_contiguous()
        assert not result.requires_grad
        want = np.stack([-raw[..., 1], raw[..., 0]], axis=-1)
        np.testing.assert_array_equal(result.float().cpu().numpy(), want)


@pytest.mark.parametrize("view", [False, True])
def test_rocm_stack_result_is_independent_of_input_mutations(view):
    old = np.arange(12, dtype=np.float32).reshape(3, 4)
    with torch.no_grad():
        owner = torch.tensor(old, device="cuda", requires_grad=True)
        x = owner[:, 1::2] if view else owner
        expected = old[:, 1::2] if view else old
        if view:
            assert not x._storage_is_contiguous()
        result = torch.stack([x, x], dim=-1)
        # In-place update after graph construction, before materializing result.
        # Stack is a copy in Torch, including repeated or aliased inputs.
        owner.add_(100)
        _device(result)
        assert not result.requires_grad
        np.testing.assert_array_equal(result.cpu().numpy(), np.stack([expected]*2, axis=-1))
        result.fill_(-5)
        _device(result)
        np.testing.assert_array_equal(owner.cpu().numpy(), old+100)
        np.testing.assert_array_equal(result.cpu().numpy(), np.full(result.shape, -5, np.float32))


def test_rocm_stack_scalar_and_out():
    with torch.no_grad():
        xs = [torch.tensor(2.0, device="cuda"), torch.tensor(-3.0, device="cuda")]
        out = torch.empty((2,), device="cuda")
        result = torch.stack(xs, out=out)
        assert result is out
        _device(result)
        assert tuple(result.shape) == (2,)
        np.testing.assert_array_equal(result.cpu().numpy(), [2, -3])


def test_rocm_stack_declines_mixed_dtype_and_grad():
    x = torch.tensor([1.0, 2.0], device="cuda", requires_grad=True)
    y = torch.tensor([3.0, 4.0], device="cuda", requires_grad=True)
    assert _stack_no_grad_cuda_fast([x, y], 0, _stack_cpu_source) is None
    torch.stack([x, y], dim=0).sum().backward()
    for item in (x, y):
        _device(item.grad)
        np.testing.assert_array_equal(item.grad.cpu().numpy(), [1, 1])
    with torch.no_grad():
        mixed = [x, y.half()]
        assert _stack_no_grad_cuda_fast(mixed, -1, _stack_cpu_source) is None
        got = torch.stack(mixed, dim=-1)
        # Compare the exact existing concat fallback rather than changing its
        # dtype-promotion policy as part of this optional optimization.
        with override_kernel("misc.stack_no_grad", "rocm", None):
            reference = torch.stack(mixed, dim=-1)
        _device(got)
        assert got.dtype == reference.dtype
        np.testing.assert_array_equal(got.cpu().numpy(), reference.cpu().numpy())
        empty = [torch.empty((2, 0), device="cuda")]*2
        assert _stack_no_grad_cuda_fast(empty, 0, _stack_cpu_source) is None
        assert tuple(torch.stack(empty, dim=0).shape) == (2, 2, 0)
    assert registered_kernel("misc.stack_no_grad", "rocm") is _stack_no_grad_cuda_fast.__wrapped__


# ========================================================================
# test_torch_rocprim_argsort.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm



@pytest.mark.parametrize('descending', [False, True])
def test_rocprim_torch_sort_noncontiguous_and_stable(descending):
    data = np.array([[8, 3, 1, 1], [2, 3, 3, 1], [6, 4, 2, 2]], dtype=np.float32)
    x = torch.tensor(data, device='cuda').transpose(0, 1)
    assert not x.is_contiguous()
    indices = torch.argsort(x, dim=-2, descending=descending, stable=True)
    result = torch.sort(x, dim=-2, descending=descending, stable=True)
    expected = np.argsort(-data.T if descending else data.T, axis=0, kind='stable')
    for y in (indices, result.indices, result.values):
        assert_torch_rocm_tensor(y)
    assert indices.dtype == result.indices.dtype == torch.int64
    np.testing.assert_array_equal(indices.numpy(), expected)
    np.testing.assert_array_equal(result.indices.numpy(), expected)
    np.testing.assert_array_equal(result.values.numpy(), np.take_along_axis(data.T, expected, 0))


@pytest.mark.parametrize('largest', [False, True])
def test_rocprim_torch_topk_outer_axis_and_gradient(largest):
    data = np.array([[9., -2., 1.], [6., 3., 8.], [0., 1., 6.], [2., 5., 3.]], dtype=np.float32)
    x = torch.tensor(data, device='cuda', requires_grad=True)
    out = torch.topk(x, 2, dim=-2, largest=largest, sorted=True)
    weight = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    (out.values * torch.tensor(weight, device='cuda')).sum().backward()
    order = np.argsort(-data if largest else data, axis=0, kind='stable')[:2]
    wanted_grad = np.zeros_like(data)
    np.put_along_axis(wanted_grad, order, weight, axis=0)
    for value in (out.values, out.indices, x.grad):
        assert_torch_rocm_tensor(value)
    assert out.indices.dtype == torch.int64
    assert not out.indices.requires_grad
    np.testing.assert_array_equal(out.indices.numpy(), order)
    np.testing.assert_array_equal(out.values.numpy(), np.take_along_axis(data, order, axis=0))
    np.testing.assert_array_equal(x.grad.numpy(), wanted_grad)


def test_rocprim_torch_argmax_first_tie_and_nan():
    data = np.array([[1., 9., 9., -1.], [7., np.nan, 8., np.nan]], np.float32)
    x = torch.tensor(data.T.copy(), device='cuda').transpose(0, 1)
    result = torch.argmax(x, dim=-1, keepdim=True)
    assert_torch_rocm_tensor(result)
    assert result.dtype == torch.int64
    np.testing.assert_array_equal(result.numpy(), [[1], [1]])


# ========================================================================
# test_rocm_version_reporting.py
# ========================================================================

import re

import numpy as np
import pytest
import jittor as jt
import torch
from jittor._runtime import forbid_backend_fallbacks




def test_hip_identity_with_native_device_execution():
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0):
        with forbid_backend_fallbacks():
            value = jt.array([1.0, 2.0]) + 1
            value.sync()
            assert value.location() == "device"
            np.testing.assert_array_equal(value.numpy(), [2.0, 3.0])
        assert torch.cuda.is_available()
        assert isinstance(torch.version.hip, str)
        assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", torch.version.hip)
        assert torch.version.cuda is None
    assert jt.core.backend_fallback_count() == before
