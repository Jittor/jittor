"""Split cotangents start defined and retain overlapping carry contributions."""
import numpy as np
import pytest
import jittor as jt
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def _array(x, device):
    x.sync()
    assert x.location() == ("device" if device == "cuda" else "cpu")
    assert str(x.dtype) == "float32"
    return np.asarray(x.numpy())


@pytest.mark.parametrize('used', [(0, 1, 2), (2,), (0, 1), (1,)])
def test_split_seed_with_selected_output_cotangents(device, used):
    # Last-output participation used to make the backward seed uninitialized.
    # Omission controls exercise a missing carry without that optimization.
    for _ in range(5):
        x = jt.array(np.arange(1, 13, dtype=np.float32).reshape(3, 4))
        parts = x.split(1, dim=0)
        loss = sum((i + 1) * parts[i].sum() for i in used)
        expected = np.zeros((3, 4), dtype=np.float32)
        for i in used:
            expected[i] = i + 1
        np.testing.assert_array_equal(_array(jt.grad(loss, x), device), expected)


@pytest.mark.parametrize('last_marker', [0, 1])
def test_multioutput_getitem_keeps_overlapping_carry_cotangent(device, last_marker):
    # Public two-output getitem: piece and the full-input carry BOTH contribute
    # on indices 1:3. Reverting ns_add to ns_void would lose carry's five there.
    x = jt.array(np.arange(1, 5, dtype=np.float32))
    piece, carry = x.getitem((slice(1, 3),), last_marker)
    gradient = jt.grad(3 * piece.sum() + 5 * carry.sum(), x)
    np.testing.assert_array_equal(_array(gradient, device), [5, 8, 8, 5])


@pytest.mark.parametrize('sizes', [(1, 2, 3), (1, 0, 2, 3)])
def test_split_uneven_and_empty_fragments_define_all_gradients(device, sizes):
    x = jt.array(np.arange(1, 7, dtype=np.float32))
    parts = x.split(list(sizes))
    loss = sum((i + 1) * part.sum() for i, part in enumerate(parts) if sizes[i])
    expected = np.concatenate([np.full(n, i + 1, dtype=np.float32) for i, n in enumerate(sizes)])
    np.testing.assert_array_equal(_array(jt.grad(loss, x), device), expected)


def test_split_carry_plus_independent_input_contribution(device):
    x = jt.array(np.arange(1, 4, dtype=np.float32))
    parts = x.split(1)
    loss = 5 * x.sum() + sum((i + 1) * part.sum() for i, part in enumerate(parts))
    np.testing.assert_array_equal(_array(jt.grad(loss, x), device), [6, 7, 8])


def test_split_second_derivative_preserves_real_source_edges(device):
    x = jt.array(np.arange(1, 4, dtype=np.float32))
    parts = x.split(1)
    loss = sum((i + 1) * (part * part * part).sum() for i, part in enumerate(parts))
    first = jt.grad(loss, x, retain_graph=True)
    second = jt.grad(first.sum(), x)
    np.testing.assert_array_equal(_array(first, device), [3, 24, 81])
    np.testing.assert_array_equal(_array(second, device), [6, 24, 54])


def test_split_transposed_control_and_negative_axis(device):
    x = jt.array(np.arange(1, 7, dtype=np.float32).reshape(2, 3))
    parts = x.transpose(1, 0).split(1, dim=-1)
    loss = parts[0].sum() + 2 * parts[1].sum()
    np.testing.assert_array_equal(_array(jt.grad(loss, x), device), [[1, 1, 1], [2, 2, 2]])
