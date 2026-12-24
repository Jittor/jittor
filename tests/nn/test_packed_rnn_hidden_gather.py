"""Packed RNN batch permutations, including gradients through both reorders."""

from collections import namedtuple

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.nn.modules.recurrent_base import RNNBase
from _helpers.common import device_flags_for, get_all_device_types


@pytest.fixture(params=[d for d in get_all_device_types() if d in ("cpu", "cuda")])
def device(request):
    with jt.flag_scope(**device_flags_for(request.param)), forbid_backend_fallbacks():
        yield request.param


def _parts(hx):
    return hx if isinstance(hx, tuple) else (hx,)


def _slice_stack(hx, indices):
    order = indices.numpy().tolist() if isinstance(indices, jt.Var) else indices
    result = tuple(jt.stack([h[:, i] for i in order], dim=1) for h in _parts(hx))
    return result if isinstance(hx, tuple) else result[0]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_strided_tuple_and_repeated_grad(device, dtype, index_dtype):
    order = [-1, 0, 2, -3, 2]
    indices = jt.array(order, dtype=index_dtype)
    hx = tuple(jt.array(np.arange(12 * width).reshape(3, 4, width), dtype=dtype)
               .transpose(0, 1) for width in (2, 5))
    assert all(not h._storage_is_contiguous() for h in hx)
    jt.sync_all(True)
    before = jt.core._host_readback_count()
    actual = RNNBase._reorder_batch_hidden(hx, indices)
    jt.sync_all(True)
    assert jt.core._host_readback_count() == before
    expected = _slice_stack(hx, order)
    weights = jt.array([1, 2, 3, 4, 5], dtype=dtype).reshape(1, 5, 1)
    for h, y, ref in zip(hx, actual, expected):
        assert y.dtype == h.dtype and y.device == h.device
        np.testing.assert_array_equal(y.float32().numpy(), ref.float32().numpy())
        grad = jt.grad((y * weights).sum(), h)
        ref_grad = jt.grad((ref * weights).sum(), h)
        np.testing.assert_array_equal(grad.float32().numpy(), ref_grad.float32().numpy())
        np.testing.assert_array_equal(grad.float32().numpy(),
                                      np.broadcast_to([[[6], [0], [9]]], h.shape))


def test_index_sources(device):
    h = jt.randn(2, 4, 3, requires_grad=True)
    order = [3, 2, 1, 0]
    sources = [order, tuple(order), range(3, -1, -1), np.array(order, np.int32),
               jt.array(order, dtype="int16"), jt.array(order, dtype="uint8")]
    for indices in sources:
        y = RNNBase._reorder_batch_hidden(h, indices)
        assert y.device == h.device
        np.testing.assert_array_equal(y.numpy(), h.numpy()[:, order])


@pytest.mark.parametrize("batch", [0, 3])
def test_empty_indices(device, batch):
    h = jt.randn(2, batch, 4, requires_grad=True)
    for indices in ([], jt.array([], dtype="int64")):
        y = RNNBase._reorder_batch_hidden(h, indices)
        assert tuple(y.shape) == (2, 0, 4)
        assert y.dtype == h.dtype and y.device == h.device
        np.testing.assert_array_equal(jt.grad(y.sum(), h).numpy(), np.zeros(h.shape))


@pytest.fixture
def cuda():
    if "cuda" not in get_all_device_types():
        pytest.skip("requires CUDA")
    with jt.flag_scope(**device_flags_for("cuda")), forbid_backend_fallbacks():
        yield


def test_cross_device_indices(cuda):
    order = [1, 2, 0]
    for target, source in (("cuda", "cpu"), ("cpu", "cuda")):
        h = jt.randn(2, 3, 4).to(target)
        for indices in (jt.array(order, dtype="int32").to(source), order):
            y = RNNBase._reorder_batch_hidden(h, indices)
            assert y.device == h.device
            y.sync()
            assert y.location() == ("device" if target == "cuda" else "cpu")
            np.testing.assert_array_equal(y.numpy(), h.numpy()[:, order])


def test_peer_device_indices(cuda):
    if jt.core.get_device_count() < 2:
        pytest.skip("requires two CUDA devices")
    order = [1, 2, 0]
    for target, source in (("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
        h = jt.randn(2, 3, 4).to(target)
        indices = jt.array(order, dtype="int64").to(source)
        jt.sync_all(True)
        before = jt.core._host_readback_count()
        y = RNNBase._reorder_batch_hidden(h, indices)
        y.sync()
        assert jt.core._host_readback_count() == before
        assert y.device == target and indices.device == source
        np.testing.assert_array_equal(y.numpy(), h.numpy()[:, order])


# Native RNNBase accepts this protocol. The public packer lives in the Torch shim.
_Packed = namedtuple("PackedSequence", "data batch_sizes sorted_indices unsorted_indices")


@pytest.mark.parametrize("kind,projection", [("LSTM", 2), ("LSTM", 0), ("GRU", 0), ("RNN", 0)])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_unsorted_packed_forward_backward(device, kind, projection, bidirectional):
    # enforce_sorted=False for lengths [1, 3, 2, 3], with distinct inverse permutation.
    packed = _Packed(jt.randn(9, 3, requires_grad=True), [4, 3, 2],
                     jt.array([1, 3, 2, 0], dtype="int64"),
                     jt.array([3, 0, 2, 1], dtype="int64"))
    kwargs = {"proj_size": projection} if projection else {}
    model = getattr(jt.nn, kind)(3, 5, num_layers=2, bidirectional=bidirectional, **kwargs)
    states = 4 if bidirectional else 2
    h = jt.randn(states, 4, projection or 5, requires_grad=True)
    hx = (h, jt.randn(states, 4, 5, requires_grad=True)) if kind == "LSTM" else h

    # Materialize lazy parameter initialization before either graph is built.
    jt.sync_all(True)

    def run(reference):
        if reference:
            # Bypass both reorders and the CUDA last-state gather.
            sorted_input = _Packed(packed.data, packed.batch_sizes, None, None)
            out, state = model(sorted_input, _slice_stack(hx, packed.sorted_indices))
            state = _slice_stack(state, packed.unsorted_indices)
        else:
            out, state = model(packed, hx)
            assert out.sorted_indices is packed.sorted_indices
            assert out.unsorted_indices is packed.unsorted_indices
        outputs = (out.data,) + _parts(state)
        loss = sum(t.sum() for t in outputs)
        grads = jt.grad(loss, [packed.data, *_parts(hx), *model.parameters()])
        return [v.numpy().copy() for v in (*outputs, *grads)]

    expected = run(reference=True)
    actual = run(reference=False)
    assert len(actual) == len(expected)
    for y, ref in zip(actual, expected):
        np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)
