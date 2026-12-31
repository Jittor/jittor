"""ACL partition VJPs, descriptor lifetimes and AdamW updates in Torch mode."""

import gc
import os
from pathlib import Path

import numpy as np
import pytest

import jittor as jt
import torch
from jittor._runtime.fallback import forbid_backend_fallbacks


pytestmark = pytest.mark.skipif(not getattr(jt.compiler, "has_acl", False),
                                reason="requires ACL")


@pytest.fixture(autouse=True)
def _strict_acl(request):
    if getattr(request.node, "callspec", None) and request.node.callspec.params.get("dtype") == torch.bfloat16:
        from jittor.backends.acl.kernels._soc import supports_bfloat16
        if not supports_bfloat16():
            pytest.skip("BF16 is unavailable on this Ascend SoC")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        yield
        jt.sync_all()
    assert jt.core.backend_fallback_count() == before


def _array(t):
    return t.detach().float().cpu().numpy()


def _parts(x, kind):
    if kind == "getitem":
        return tuple(x[:, :, i] for i in range(3))
    if kind == "unbind":
        return x.unbind(2)
    if kind == "chunk":
        return x.chunk(3, dim=-3)
    return x.split([1, 1, 1], dim=2)


@pytest.mark.parametrize("kind", ["getitem", "unbind", "chunk", "split"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("partial", [False, True])
def test_partition(kind, dtype, partial):
    # Exactly representable values and VJPs even in BF16. Use the decoder's
    # [batch, sequence, 3, heads, head_dim] and a strided variant.
    data = (np.arange(2 * 5 * 3 * 4 * 8, dtype=np.float32) % 13 - 6).reshape(2, 5, 3, 4, 8)
    leaf = torch.tensor(data, device="npu", dtype=dtype, requires_grad=True)
    x = leaf.transpose(0, 1) if partial else leaf
    parts = _parts(x, kind)
    expected = data.swapaxes(0, 1) if partial else data
    assert len(parts) == 3
    for i, part in enumerate(parts):
        ref = expected[:, :, i] if part.ndim == 4 else expected[:, :, i:i + 1]
        np.testing.assert_array_equal(_array(part), ref)
    # Deliberately traverse V before Q. Partial partitions must leave K zero.
    used = (2, 0) if partial else (2, 0, 1)
    producers = []
    leaf.register_hook(lambda g: producers.append(g._producer_name()))
    loss = sum((parts[i].transpose(1, 2) * (i + 1)).float().sum() for i in used)
    loss.backward()
    if not partial:
        assert producers == ["mapped_concat"]
    grad = np.zeros_like(data)
    for i in used:
        grad[:, :, i] = i + 1
    np.testing.assert_array_equal(_array(leaf.grad), grad)


@pytest.mark.parametrize("kind", ["getitem", "unbind", "chunk", "split"])
def test_partition_observers(kind):
    x = torch.ones((2, 4, 3, 2, 8), device="npu", requires_grad=True)
    q, k, v = _parts(x, kind)
    q.retain_grad()
    k.register_hook(lambda g: g * 5)
    seen = []
    x.register_hook(lambda g: seen.append(g))
    (q.sum() + 2 * k.sum() + 3 * v.sum()).backward()
    np.testing.assert_array_equal(_array(q.grad), np.ones(tuple(q.shape)))
    assert len(seen) == 1
    ref = np.broadcast_to(np.array([1, 10, 3])[None, None, :, None, None], tuple(x.shape))
    np.testing.assert_array_equal(_array(seen[0]), ref)
    np.testing.assert_array_equal(_array(x.grad), ref)


@pytest.mark.parametrize("kind", ["getitem", "unbind", "chunk", "split"])
def test_partition_create_graph(kind):
    x = torch.randn((2, 4, 3, 2, 8), device="npu", requires_grad=True)
    loss = sum((p * p).sum() for p in _parts(x, kind))
    dx, = torch.autograd.grad(loss, (x,), create_graph=True)
    ddx, = torch.autograd.grad(dx.sum(), (x,))
    np.testing.assert_allclose(_array(dx), 2 * _array(x))
    np.testing.assert_array_equal(_array(ddx), np.full(tuple(x.shape), 2))


def test_slice_node_prehook_can_replace_gradient():
    x = torch.ones((2, 4, 3, 2, 8), device="npu", requires_grad=True)
    q, k, v = _parts(x, "getitem")
    handle = k.grad_fn.register_prehook(lambda grads: (grads[0] * 7,))
    try:
        (q.sum() + k.sum() + v.sum()).backward()
    finally:
        handle.remove()
    ref = np.ones(tuple(x.shape), dtype=np.float32)
    ref[:, :, 1] = 7
    np.testing.assert_array_equal(_array(x.grad), ref)


def test_index_list_backward_repeated_rows():
    x = torch.ones((5, 8), device="npu", requires_grad=True)
    indices = torch.tensor([3, 1, 3], device="npu", dtype=torch.long)
    x[indices].sum().backward()
    ref = np.zeros((5, 8), dtype=np.float32)
    ref[1] = 1
    ref[3] = 2
    np.testing.assert_array_equal(_array(x.grad), ref)


def test_last_axis_chunk_and_overlapping_slices():
    x = torch.ones((4, 24), device="npu", requires_grad=True)
    a, b, c = x.chunk(3, dim=-1)
    (a.sum() + 2 * b.sum() + 3 * c.sum() + x[:, 4:12].sum()).backward()
    expected = np.repeat([[1., 2., 3.]], 8, axis=1).repeat(4, axis=0)
    expected[:, 4:12] += 1
    np.testing.assert_array_equal(_array(x.grad), expected)


def test_complete_noncontiguous_partition():
    data = np.arange(96, dtype=np.float32).reshape(24, 4)
    x = torch.tensor(data, device="npu", requires_grad=True)
    view = x.transpose(0, 1)
    a, b, c = view.chunk(3, dim=-1)
    np.testing.assert_array_equal(_array(b), data[8:16].T)
    (a.sum() + 2 * b.sum() + 3 * c.sum()).backward()
    np.testing.assert_array_equal(_array(x.grad), np.repeat([1., 2., 3.], 32).reshape(24, 4))


def test_descriptor_stress():
    # Exercise actual SliceV2 and SplitWithSize even when public indexing
    # can return native storage views. Warm up CANN's allocator caches first.
    from jittor.backends.acl.kernels.ops.getitem_op import basic_slice_acl
    from jittor.backends.acl.kernels.ops.concat_op import ConcatACL, SplitWithSizeACL

    x = torch.ones((8, 32), device="npu", requires_grad=True)
    split, cat = SplitWithSizeACL(), ConcatACL()

    def run(n):
        for _ in range(n):
            part = basic_slice_acl(x, (slice(None), slice(4, 28)))
            pieces = split(part, [8, 8, 8], 1)
            y = cat(pieces, 1)
            y.sync()
        np.testing.assert_array_equal(_array(y), np.ones((8, 24)))

    def usage():
        gc.collect()
        jt.sync_all()
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE"), torch.cuda.memory_allocated()

    run(256)
    host, device = usage()
    run(2048)
    after_host, after_device = usage()
    assert after_device <= device
    # RSS is page-granular and includes Python and CANN pools.
    assert after_host - host < 4 * 1024 * 1024


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_adamw_multiple_steps(dtype):
    data = np.linspace(-0.25, 0.25, 1024, dtype=np.float32)
    p = torch.nn.Parameter(torch.tensor(data, device="npu", dtype=dtype))
    opt = torch.optim.AdamW([p], lr=0.01, betas=(0.75, 0.875), weight_decay=0.05)
    ref = _array(p).copy()
    m, v = np.zeros_like(ref), np.zeros_like(ref)
    for step in range(1, 7):
        grad = ((np.arange(data.size) + step) % 7 - 3).astype(np.float32) / 8
        p.grad = torch.tensor(grad, dtype=dtype, device="npu")
        opt.step()
        opt.zero_grad(set_to_none=True)
        m = 0.75 * m + 0.25 * grad
        v = 0.875 * v + 0.125 * grad ** 2
        ref *= 1 - 0.01 * 0.05
        ref -= 0.01 * (m / (1 - 0.75 ** step)) / (np.sqrt(v / (1 - 0.875 ** step)) + 1e-8)
        atol = {torch.float32: 2e-6, torch.float16: 5e-4, torch.bfloat16: 0.004}[dtype]
        np.testing.assert_allclose(_array(p), ref, rtol=0, atol=atol)
        state = opt.state[p]
        assert state["step"].item() == step
        np.testing.assert_allclose(_array(state["exp_avg"]), m, rtol=0, atol=atol)
        np.testing.assert_allclose(_array(state["exp_avg_sq"]), v, rtol=0, atol=atol)


@pytest.mark.parametrize("selected", [(1,), (2, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_selective_grad_strided_seeds(selected, dtype):
    x = torch.zeros((4, 32, 3, 2, 8), dtype=dtype, device="npu", requires_grad=True)
    parts = _parts(x, "getitem")
    ref = np.zeros(tuple(x.shape), dtype=np.float32)
    seeds = []
    for i in selected:
        data = (np.arange(2048, dtype=np.float32).reshape(4, 32, 8, 2) % 13) + i
        seed = torch.tensor(data, dtype=dtype, device="npu").transpose(-1, -2)
        assert not seed.is_contiguous()
        seeds.append(seed)
        ref[:, :, i] = data.swapaxes(-1, -2)
    dx, = torch.autograd.grad(tuple(parts[i] for i in selected), (x,), grad_outputs=tuple(seeds))
    np.testing.assert_array_equal(_array(dx), ref)


def test_slice_posthook_replaces_full_input_gradient():
    x = torch.ones((2, 32, 3, 8), device="npu", requires_grad=True)
    q, k, v = _parts(x, "getitem")
    seen = []

    def replace(inputs, outputs):
        seen.append(tuple(inputs[0].shape))
        return (inputs[0] + 4,)

    handle = k.grad_fn.register_hook(replace)
    try:
        (q.sum() + k.sum() + v.sum()).backward()
    finally:
        handle.remove()
    assert seen == [tuple(x.shape)]
    np.testing.assert_array_equal(_array(x.grad), np.full(tuple(x.shape), 5.))


def test_repeated_coordinate_index_and_index_put(monkeypatch):
    from jittor.backends.acl.kernels._soc import kernel_available
    from jittor.backends.acl.kernels.ops import getitem_op, setitem_op

    calls = []

    def record(fn):
        def wrapped(name, *args, **kwargs):
            calls.append(name)
            return fn(name, *args, **kwargs)
        return wrapped

    monkeypatch.setattr(getitem_op, "getitem_cmd", record(getitem_op.getitem_cmd))
    monkeypatch.setattr(setitem_op, "setitem_cmd", record(setitem_op.setitem_cmd))
    data = np.arange(20, dtype=np.float32).reshape(4, 5)
    x = torch.tensor(data, device="npu", requires_grad=True)
    i = torch.tensor([2, 1, 2], device="npu", dtype=torch.long)
    j = torch.tensor([3, 0, 3], device="npu", dtype=torch.long)
    y = x[i, j]
    np.testing.assert_array_equal(_array(y), [13, 5, 13])
    y.sum().backward()
    grad = np.zeros_like(data)
    grad[2, 3], grad[1, 0] = 2, 1
    np.testing.assert_array_equal(_array(x.grad), grad)
    dest = torch.zeros_like(x)
    # Identical duplicate writes avoid relying on an unspecified winner.
    dest[i, j] = torch.tensor([7., 6., 7.], device="npu")
    ref = np.zeros_like(data)
    ref[2, 3], ref[1, 0] = 7, 6
    np.testing.assert_array_equal(_array(dest), ref)
    assert {"Index", "IndexPutImpl"} <= set(calls)
    assert ("IndexPutImplAccumulate" in calls) == kernel_available(
        "IndexPutImplAccumulate"
    )


@pytest.mark.parametrize("width", [8, 16])
def test_aligned_overlap_and_broadcast(width):
    x = torch.ones((4, 16, 32), device="npu", requires_grad=True)
    a, b = x[:, :, 0:16], x[:, :, 0:width]
    assert a._producer_name() == b._producer_name() == "getitem"
    bias = torch.ones((width,), device="npu", requires_grad=True)
    (a.sum() + (b * bias).sum()).backward()
    ref = np.zeros(tuple(x.shape), dtype=np.float32)
    ref[..., :16] += 1
    ref[..., :width] += 1
    np.testing.assert_array_equal(_array(x.grad), ref)
    np.testing.assert_array_equal(_array(bias.grad), np.full((width,), 64))


@pytest.mark.parametrize("extent,start", [(24, 24), (0, 0)])
def test_empty_slice_not_a_partition(extent, start):
    from jittor.backends.acl.kernels.tensor import _partition_view
    x = torch.ones((4, extent), device="npu", requires_grad=True)
    assert not _partition_view(x, (slice(None), slice(start, start + 8)))
    y = x[:, start:start + 8]
    assert tuple(y.shape) == (4, 0)
    y.sum().backward()
    np.testing.assert_array_equal(_array(x.grad), np.zeros((4, extent)))


def test_slice_mutation_invalidates_saved_view():
    x = torch.ones((4, 16, 3, 8), device="npu", requires_grad=True)
    q = x[:, :, 0]
    loss = (q * q).sum()
    version = x._version
    with torch.no_grad():
        q.add_(1)
    assert x._version > version and q._version == x._version
    np.testing.assert_array_equal(_array(x)[:, :, 0], np.full(tuple(q.shape), 2))
    with pytest.raises(RuntimeError, match="inplace|in-place|version"):
        loss.backward()


def test_partition_saved_tensor_hooks():
    x = torch.ones((2, 16, 3, 8), device="npu", requires_grad=True)
    packed, unpacked = [], []

    def pack(t):
        packed.append(tuple(t.shape))
        return t.detach() * 2

    def unpack(t):
        unpacked.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = sum((v * v).sum() for v in _parts(x, "getitem"))
    loss.backward()
    assert packed and sorted(packed) == sorted(unpacked)
    np.testing.assert_array_equal(_array(x.grad), np.full(tuple(x.shape), 4))


@pytest.mark.skipif(os.environ.get("ACL_FUSED_ADAMW_ASCENDC") != "0",
                    reason="run in a fresh process with ACL_FUSED_ADAMW_ASCENDC=0")
@pytest.mark.parametrize("mixed", [False, True])
def test_aclnn_adamw_upload_wrap(mixed):
    # Sixteen small FP32 tensors force foreach. A tensor above the foreach
    # limit also forces ApplyAdamWV2, so both pinned rings wrap in one call.
    sizes = [32] * 16 + ([262145] if mixed else [])

    def run(serial):
        values = [tuple(torch.full((size,), val, device="npu", dtype=torch.float32)
                        for val in (1., 0., 0., 0.25)) for size in sizes]
        jt.sync_all(True)
        for index in range(512):
            # Revisit low steps after wrap so a stale scalar is observable.
            step = (index * 13) % 509
            entries = [(*row, step) for row in values]
            assert jt.core._try_acl_eager_fused_adamw(entries, 0.001, 0.9, 0.999, 0.01, 1e-8)
            if serial:
                jt.sync_all(True)
        jt.sync_all(True)
        return [_array(t).copy() for row in values for t in row[:3]]

    with torch.no_grad():
        actual, expected = run(False), run(True)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(a).all()
    assert actual[0][0] < 1
    np.testing.assert_allclose(actual[1], 0.25, atol=2e-6)
    np.testing.assert_allclose(actual[2], 0.25 ** 2 * (1 - 0.999 ** 512), atol=2e-6)
