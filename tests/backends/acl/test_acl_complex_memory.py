"""Bit transport on ACL. The directory fixture forbids backend fallback."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor.backends.acl.kernels import tensor
from jittor.ops.search import _searchsorted_acl


@pytest.fixture(autouse=True)
def acl_device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), jt.no_grad():
        yield


def payload():
    rng = np.random.RandomState(19055)
    data = rng.normal(size=(4, 6, 2)).astype(np.float32).view(np.complex64).reshape(4, 6)
    data.view(np.uint64)[0] = [
        0, 0x8000000000000000, 0x80000000, 0xff8000007f800000,
        0x7fc01234ffc05678, 0x0000000180000001,
    ]
    return data


def exact(value, expected):
    value.sync()
    assert str(value.dtype) == "complex64"
    assert tuple(value.shape) == expected.shape
    if expected.size:
        assert value.location() == "device"
    np.testing.assert_array_equal(value.numpy().view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("literal", [1 + 2j, complex(-0., -0.), payload()[0, 4]])
def test_literals_and_device_scalars(literal):
    shape = (3, 4)
    expected = np.full(shape, literal, dtype=np.complex64)
    exact(jt.full(shape, literal, dtype="complex64"), expected)
    scalar = jt.array(np.asarray(literal, dtype=np.complex64))
    scalar.sync()
    exact(scalar.broadcast(shape).contiguous(), expected)
    exact(jt.ones_like(scalar.broadcast(shape)), np.ones_like(expected))
    exact(jt.zeros_like(scalar.broadcast(shape)), np.zeros_like(expected))


def test_offset_strides_broadcast_permutation_and_empty():
    a = payload()
    x = jt.array(a)
    offset = jt.core.ops.getitem(x, (slice(None), slice(1, None, 2)))
    exact(offset.contiguous(), a[:, 1::2])
    exact(offset.broadcast((4, 2, 3), [1]).contiguous(),
          np.broadcast_to(a[:, None, 1::2], (4, 2, 3)))
    exact(x.permute(1, 0).contiguous(), a.T)
    exact(jt.flip(x, [-1]), a[:, ::-1])
    exact(x[:0], a[:0])
    exact(jt.full((3, 0), 1 + 2j, "complex64"), np.empty((3, 0), np.complex64))


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_gather_overwrite_and_leading_index(dtype):
    a = payload()
    x = jt.array(a)
    rows = np.array([2, 0, 2], dtype=dtype)
    exact(x[jt.array(rows)], a[rows])
    exact(jt.core.ops.getitem(x, jt.array(rows)), a[rows])
    idx = np.array([[4, 1, 4], [2, 5, 0]], dtype=dtype)
    exact(jt.gather(x, -1, jt.array(idx)), np.take_along_axis(a[:2], idx, axis=1))
    idx[0, 2] = 3
    expected = a.copy()
    expected[np.arange(2)[:, None], idx] = a[:2, :3]
    exact(jt.scatter(x, -1, jt.array(idx), jt.array(a[:2, :3])), expected)
    expected = a.copy()
    expected[[1, 3]] = a[:2]
    exact(jt.setitem(jt.array(a), jt.array(rows[:2] + 1), jt.array(a[1::-1].copy())), expected)
    expected = a.copy()
    expected[:, 1::2] = a[:, ::2]
    exact(jt.setitem(jt.array(a), (slice(None), slice(1, None, 2)),
                     jt.array(a[:, ::2].copy())), expected)


def test_mask_where_and_collections():
    a = payload()
    mask = np.arange(a.size).reshape(a.shape) % 3 != 1
    x, cond = jt.array(a), jt.array(mask)
    exact(x[cond], a[mask])
    exact(jt.where(cond, x, 2.), np.where(mask, a, np.complex64(2)))
    exact(jt.where(cond, 1 + 2j, 1 + 2j), np.full(a.shape, 1 + 2j, np.complex64))
    exact(jt.where(cond, x, jt.array(a[::-1].copy())), np.where(mask, a, a[::-1]))
    exact(jt.concat([x, x], dim=-1), np.concatenate([a, a], axis=-1))
    exact(jt.stack([x, x], dim=1), np.stack([a, a], axis=1))


def test_stack_scalars_from_batched_slice_gradients():
    # stack_scalars is internal to grad.cc. Its consumer accumulates numerical
    # values, so exercise it with float32 until complex scatter-add is available.
    with jt.flag_scope(no_grad=0, batch_slice_grads=4):
        x = jt.array(np.arange(8, dtype=np.float32)).start_grad()
        weights = jt.array(np.arange(1, 9, dtype=np.float32)).stop_grad()
        loss = sum(x[i] * weights[i] for i in range(8))
        actual = jt.grad(loss.sum(), x)
        np.testing.assert_array_equal(actual.numpy(), np.arange(1, 9))


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_unsupported_types_decline_before_emission(dtype):
    x = jt.array([1, 2], dtype=dtype)
    assert str(x.dtype) == dtype
    index = jt.array([0, 1], dtype="int32")
    assert tensor.gather_acl(x, 0, index) is None
    assert tensor.scatter_acl(x, 0, index, x) is None
    assert tensor.flip_acl(x, [0]) is None
    assert tensor.cumsum_acl(x, 0) is None
    assert _searchsorted_acl(x, index, False, "int32", None) is None
    assert _searchsorted_acl(index, x, False, "int32", None) is None


def test_invalid_index_metadata_and_complex_add_decline():
    x = jt.array(payload())
    idx = jt.zeros((4, 6), dtype="int32")
    assert tensor.gather_acl(x, 2, idx) is None
    assert tensor.gather_acl(x, 0, jt.zeros((4, 7), "int32")) is None
    assert tensor.gather_acl(x, 0, idx.float32()) is None
    assert tensor.scatter_acl(x, 0, idx, x, "add") is None
    assert tensor.scatter_acl(x, 0, idx, idx) is None
