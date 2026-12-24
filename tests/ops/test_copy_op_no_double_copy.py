"""Logical copies of strided inputs need just one independent allocation."""

import jittor as jt
import numpy as np
import pytest

from _helpers import capability


@pytest.fixture(params=[0, 1], ids=["cpu", "cuda"])
def location(request):
    if request.param and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA compiler and device required")
    with jt.flag_scope(use_cuda=request.param, backend_fallback="error",
                       transpose_storage_view=1, lazy_execution=1, auto_flush_ops=0,
                       async_execution=0, auto_graph_replay=0):
        yield "device" if request.param else "cpu"


def _view(x, layout):
    if layout == "transpose":
        return x.transpose(1, 0)
    if layout == "slice":
        return x[:, 1::2]
    if layout == "expand":
        return np.broadcast_to(x[:1], x.shape) if isinstance(x, np.ndarray) else x[:1].expand(4, 6)
    if layout == "reverse":
        # Negative steps may materialize. Transpose to exercise packing too.
        return x[::-1, ::-2].transpose(1, 0)
    if layout == "overlap":
        return x._strided_view((3, 4), (1, 1), 1)
    assert layout == "dense"
    return x


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "int32", "bool"])
@pytest.mark.parametrize("layout", ["transpose", "slice", "expand", "reverse"])
def test_copy_bits(location, dtype, layout):
    data = np.arange(-12, 12, dtype=np.float32).reshape(4, 6)
    if dtype == "bool":
        data = data % 3 == 0
    elif dtype != "int32":
        data[0, 1] = -0.0
    x = jt.array(data, dtype=dtype).sync()
    view = _view(x, layout).sync()
    assert not view._storage_is_contiguous()
    y = jt.ops.copy(view)
    assert y._storage_is_contiguous() and y._storage_offset() == 0
    assert y.dtype == view.dtype
    assert y.sync().location() == location
    assert y._storage_address != view._storage_address
    if dtype == "bfloat16":
        actual = jt.reinterpret_view(y, tuple(y.shape), "uint16").numpy()
        expected = (data.view(np.uint32) >> 16).astype(np.uint16)
    else:
        actual = y.numpy()
        expected = data.astype(dtype)
    assert actual.tobytes() == _view(expected, layout).tobytes()


@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("layout", ["dense", "transpose", "slice", "expand", "overlap"])
def test_copy_graph_and_format(location, layout, preserve):
    x = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6)).sync()
    view = _view(x, layout).sync().name("source")
    y = jt.ops.copy(view, preserve_format=preserve)
    pack = layout != "dense" and not (preserve and layout == "transpose")
    assert y._producer_op() == ("contiguous" if pack else "copy")
    assert [v.id for v in y._inputs()] == [view.id]
    assert y.name() == "source"
    assert not y._has_view_provenance()
    if pack:
        assert y.is_stop_fuse()
        assert y._storage_is_contiguous()
    else:
        assert tuple(y._storage_strides()) == tuple(view._storage_strides())
    assert y.sync().location() == location
    assert y._storage_address != view._storage_address
    np.testing.assert_array_equal(y.numpy(), view.numpy())


@pytest.mark.parametrize("sync_before_write", ["neither", "copy", "consumer"])
def test_copy_snapshot(location, sync_before_write):
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    with jt.no_grad():
        x = jt.array(data.copy()).sync()
        y = jt.ops.copy(x.transpose(1, 0))
        assert y.is_stop_grad()
        if sync_before_write == "copy":
            y.sync()
        z = y + 1
        if sync_before_write == "consumer":
            z.sync()
        x._copy_into(jt.zeros_like(x).sync())
        assert y.sync().location() == z.sync().location() == location
        np.testing.assert_array_equal(x.numpy(), np.zeros_like(data))
        np.testing.assert_array_equal(y.numpy(), data.T)
        np.testing.assert_array_equal(z.numpy(), data.T + 1)


@pytest.mark.parametrize("layout", ["transpose", "slice", "expand"])
def test_copy_gradient(location, layout):
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    x = jt.array(data).start_grad()
    y = jt.ops.copy(_view(x, layout))
    assert not y.is_stop_grad()
    grad = jt.grad((y * y).sum(), x)
    assert grad.sync().location() == location
    expected = 2 * data
    if layout == "slice":
        expected[:, ::2] = 0
    elif layout == "expand":
        expected[0] *= 4
        expected[1:] = 0
    np.testing.assert_array_equal(grad.numpy(), expected)
