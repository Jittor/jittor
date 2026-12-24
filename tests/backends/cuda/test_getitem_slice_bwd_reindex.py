"""CUDA basic-slice VJPs, including the layout of the incoming gradient."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator


pytestmark = pytest.mark.cuda
DTYPES = ("float32", "float16", "bfloat16")
S = np.s_


@pytest.fixture(autouse=True)
def cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", lazy_execution=1, auto_flush_ops=0):
        yield


def assert_bits(dx, expected, dtype):
    dx.sync(device_sync=True)
    if expected.size:
        assert dx.location() == "device"
    assert str(dx.dtype) == dtype
    # numpy() widens BF16 by shifting its raw bits into the high 16 bits.
    actual = dx.numpy()
    expected = expected.astype(np.float16 if dtype == "float16" else np.float32)
    bits = np.uint16 if dtype == "float16" else np.uint32
    np.testing.assert_array_equal(actual.view(bits), expected.view(bits))


def seeded_grad(y, x, seed):
    # Supply the actual view as dout without a multiply that could densify it.
    handle = y.register_hook(lambda _: seed)
    try:
        return jt.grad(y, x)
    finally:
        handle.remove()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape,key,axis,reduce", [
    ((8, 8192), S[:, :7168], 1, "sum"),
    ((8, 8192), S[:, 100:7168], 1, "sum"),
    ((24, 8, 20), S[10:20, :, 5:15], 1, "mean"),
    ((9, 128), S[:, -100:-10], -1, "sum"),
    ((6, 8192), S[:, None, :7168], -1, "sum"),
    ((5, 8192), S[3, :7168], -1, "sum"),
    ((4, 9, 96), S[-1, :, :64], 1, "mean"),
    ((3, 5, 96), S[..., :64], -1, "sum"),
    ((12, 32), S[2:9], 1, "mean"),
    ((4, 12, 8), S[:, 2:7], -1, "sum"),
    ((8, 17, 4), S[None, ..., 2:9, :, None], 1, "sum"),
])
def test_reduced_slice(shape, key, axis, reduce, dtype):
    expected = np.zeros(shape, np.float32)
    selected = expected[key]
    x = jt.ones(shape, dtype=dtype).start_grad()
    y = getattr(x[key], reduce)(dim=axis)
    # Powers of two for means keep the reference exact for all three dtypes.
    seed = (np.arange(y.numel(), dtype=np.float32) % 7 + 1).reshape(tuple(y.shape))
    dx = seeded_grad(y, x, jt.array(seed).cast(y.dtype).stop_grad())
    selected[...] = np.expand_dims(seed, axis) / (selected.shape[axis] if reduce == "mean" else 1)
    assert_bits(dx, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["dense", "transpose", "offset"])
def test_slice_layout_and_special_values(dtype, layout):
    x = jt.ones((7, 19), dtype=dtype).start_grad()
    y = x[:, 3:15]
    data = np.arange(84, dtype=np.float32).reshape(7, 12) - 42
    data[0, :5] = [np.nan, np.inf, -np.inf, -0.0, 0.0]
    if layout == "transpose":
        seed = jt.array(data.T.copy()).cast(dtype)._strided_view([7, 12], [1, 7], 0)
    elif layout == "offset":
        padded = np.zeros((7, 25), np.float32)
        padded[:, 1::2] = data
        seed = jt.array(padded).cast(dtype)[:, 1::2]
    else:
        seed = jt.array(data).cast(dtype)
    seed.stop_grad().sync(device_sync=True)
    assert bool(seed._storage_is_contiguous()) == (layout == "dense")
    expected = np.zeros((7, 19), np.float32)
    dx = seeded_grad(y, x, seed)
    assert dx._producer_op() == "reindex"
    dx.sync(device_sync=True)
    expected[:, 3:15] = seed.numpy()
    assert_bits(dx, expected, dtype)


@pytest.mark.parametrize("shape,key", [
    ((3, 16), S[:, 5:5]), ((3, 16), S[:, 10:5]), ((0, 8), S[:, :5]),
    ((3, 16), S[:, :]), ((3, 16), S[:, :999999]),
    ((3, 16), S[:, -999999:11]), ((3, 16), S[:, ::2]),
    ((3, 16), S[:, ::-1]), ((3, 16), S[-1, 2]),
])
def test_basic_edges(shape, key):
    x = jt.ones(shape).start_grad()
    y = x[key]
    expected = np.zeros(shape, np.float32)
    seed = np.arange(expected[key].size, dtype=np.float32).reshape(expected[key].shape) + 1
    expected[key] = seed
    if seed.size:
        dx = seeded_grad(y, x, jt.array(np.asarray(seed, dtype=np.float32)))
    else:
        dx = jt.grad(y.sum(), x)
    assert_bits(dx, expected, "float32")


def test_repeated_tensor_indices():
    x = jt.ones((6, 8)).start_grad()
    ids = np.array([4, 0, 4, 2], np.int32)
    dx = jt.grad(x[jt.array(ids)].sum(), x)
    expected = np.zeros((6, 8), np.float32)
    np.add.at(expected, ids, 1)
    assert_bits(dx, expected, "float32")


def test_boolean_mask():
    x = jt.ones((6, 8)).start_grad()
    mask = np.arange(48).reshape(6, 8) % 3 == 1
    dx = jt.grad(x[jt.array(mask)].sum(), x)
    assert_bits(dx, mask, "float32")


def test_mixed_dtype():
    class FloatGradient(jt.Function):
        def execute(self, value):
            return value.float32()

        def grad(self, dout):
            return dout

    x = jt.ones((5, 12), dtype="float16").start_grad()
    y = FloatGradient()(x[:, 2:10])
    seed = np.linspace(-2, 2, 40, dtype=np.float32).reshape(5, 8)
    dx = seeded_grad(y, x, jt.array(seed))
    expected = np.zeros((5, 12), np.float32)
    expected[:, 2:10] = seed
    assert_bits(dx, expected, "float16")


@pytest.mark.parametrize("start", [2048, 4096])
def test_overlapping_or_complete_partition(start):
    x = jt.ones((4, 8192)).start_grad()
    dx = jt.grad(x[:, :4096].sum() + x[:, start:].sum(), x)
    expected = np.zeros((4, 8192), np.float32)
    expected[:, :4096] += 1
    expected[:, start:] += 1
    assert_bits(dx, expected, "float32")


@pytest.mark.parametrize("dtype", DTYPES)
def test_double_backward(dtype):
    x = jt.ones((4, 5, 16), dtype=dtype).start_grad()
    key = S[-1, None, ..., 3:12]

    def squared(t):
        y = t[key]
        return (y * y).sum()

    _, dx = jt.gradfunctional.vjp(squared, x, create_graph=True)
    weights = np.arange(320, dtype=np.float32).reshape(4, 5, 16) % 31
    ddx = jt.grad((dx * jt.array(weights).cast(dtype)).sum(), x)
    expected = np.zeros_like(weights)
    expected[key] = 2 * weights[key]
    assert_bits(ddx, expected, dtype)


@pytest.mark.parametrize("width,broadcast,producer", [
    (2, False, "setitem"),  # dense_1024
    (7, False, "setitem"), (8, False, "reindex"),
    (3, True, "setitem"), (4, True, "reindex"),
])
def test_fraction_cutoffs(width, broadcast, producer):
    x = jt.ones((8, 16)).start_grad()
    y = x[:, :width]
    if broadcast:
        dx = jt.grad(y.sum(dim=1), x)
    else:
        dx = seeded_grad(y, x, jt.ones((8, width)).stop_grad())
    assert dx._producer_op() == producer
    expected = np.zeros((8, 16), np.float32)
    expected[:, :width] = 1
    assert_bits(dx, expected, "float32")


@pytest.mark.parametrize("planes,producer", [(64, "setitem"), (2, "reindex")])
def test_integer_slice_fraction(planes, producer):
    x = jt.ones((planes, 12, 16)).start_grad()
    dx = jt.grad(x[-1, :, :12].sum(dim=0), x)
    assert dx._producer_op() == producer
    expected = np.zeros((planes, 12, 16), np.float32)
    expected[-1, :, :12] = 1
    assert_bits(dx, expected, "float32")


@pytest.mark.parametrize("index", [4, -5, 2**32 + 1, -(2**32 + 1)])
def test_integer_out_of_bounds(index):
    x = jt.ones((4, 8)).start_grad()
    with pytest.raises(IndexError, match="out of bounds"):
        x[index, :6]


def test_detached_first_order_seed():
    # The real-valued Torch create_graph=False VJP builds this scalar loss.
    x = jt.ones((4, 16)).start_grad()
    y = x[:, :12].sum(dim=1)
    weights = np.arange(1, 5, dtype=np.float32)
    loss = (y * jt.array(weights).detach().stop_grad()).sum()
    dx = jt.grad(loss, x, retain_graph=False)
    assert dx._producer_op() == "reindex"
    expected = np.zeros((4, 16), np.float32)
    expected[:, :12] = weights[:, None]
    assert_bits(dx, expected, "float32")


def test_scalar_input():
    x = jt.array(2.0).start_grad()
    assert tuple(x.shape) == ()
    dx = jt.grad(x[None].sum(), x)
    assert_bits(dx, np.array(1, np.float32), "float32")


def test_resolved_dynamic_input():
    data = jt.ones((6, 16)).start_grad()
    x = data[jt.array(np.array([True, False, True, True, False, True]))]
    x.sync(device_sync=True)
    assert tuple(x.shape) == (4, 16)
    dx = jt.grad(x[:, 3:15].sum(dim=1), x)
    assert dx._producer_op() == "reindex"
    expected = np.zeros((4, 16), np.float32)
    expected[:, 3:15] = 1
    assert_bits(dx, expected, "float32")


def test_wide_slice_bounds_and_padded_stride():
    start = 2**16 + 3
    x = jt.ones((4, 2 * start)).start_grad()
    dx = jt.grad(x[:, start:2**33 + 1].sum(dim=1), x)
    assert dx._producer_op() == "reindex"
    expected = np.zeros((4, 2 * start), np.float32)
    expected[:, start:] = 1
    assert_bits(dx, expected, "float32")

    # The singleton axis needs no extra storage, but computing the padded
    # coordinate times this stride in a 32-bit reindex would overflow.
    x = jt.ones((4, 2)).start_grad()
    seed = jt.ones((4,)).stop_grad()._strided_view([4, 1], [1, 2**31 + 1], 0)
    dx = seeded_grad(x[:, 1:], x, seed.stop_grad())
    assert dx._producer_op() == "setitem"
    assert_bits(dx, np.tile([0, 1], (4, 1)), "float32")


@pytest.mark.parametrize("dtype", DTYPES)
def test_double_backward_preserves_negative_zero(dtype):
    x = jt.ones((4, 16), dtype=dtype).start_grad()
    seed = jt.ones((4, 12), dtype=dtype).start_grad()
    _, dx = jt.gradfunctional.vjp(lambda t: t[:, 2:14], x, v=seed, create_graph=True)
    # Directly seed the adjoint so no reduction can canonicalize -0 first.
    values = np.arange(64, dtype=np.float32).reshape(4, 16)
    values[:, 2::2] = -0.0
    dseed = seeded_grad(dx, seed, jt.array(values).cast(dtype).stop_grad())
    assert_bits(dseed, values[:, 2:14], dtype)


def test_broadcast_peak_excludes_dense_dout():
    rows, cols, width = 2048, 4096, 3584
    x = jt.ones((rows, cols)).start_grad()
    x.sync(device_sync=True)
    y = x[:, :width].sum(dim=1)
    y.sync(device_sync=True)
    dev = x.device_id
    base = jt.core.device_memory_used(dev)
    jt.core.reset_device_memory_peak(dev)
    with jt.flag_scope(profile_memory_enable=2):
        dx = jt.grad(y, x)
        assert dx._producer_op() == "reindex"
        assert not dx._inputs()[0]._storage_is_contiguous()
        dx.sync(device_sync=True)
        peak = jt.core.get_peak_device_used_memory(dev)
    assert dx.location() == "device"
    # Include allocations between executor samples. The input stays live;
    # allow 2 MiB for the row seed and pool rounding, versus 28 MiB for dout.
    extra = max(peak, jt.core.device_memory_peak(dev)) - base
    output_bytes = rows * cols * 4
    assert output_bytes <= extra <= output_bytes + (2 << 20)
