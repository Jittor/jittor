"""Storage metadata shared by inference attention and normalization readers."""

import itertools

import numpy as np
import pytest

import jittor as jt
from jittor.nn.functional._layout import _packed_strides, resolve_dense_view_layout
from jittor.nn.functional._parallel_linear import (
    PackedLinears, packed_linear_slices, parallel_linear_active, parallel_linear_scope,
)


def test_packed_projection_mapping_is_scoped_and_preserves_gradient_owners():
    from jittor.backends.cuda.kernels.nn import flash_attention_cuda as flash
    from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rms

    source = jt.array(np.arange(2 * 3 * 24, dtype=np.float32).reshape(2, 3, 24)).start_grad()
    planner = PackedLinears([], None)
    with jt.flag_scope(transpose_storage_view=1), parallel_linear_scope(planner):
        assert parallel_linear_active() and packed_linear_slices() is None
        narrow = source[:, :, 8:16].contiguous()
        planner.slices[narrow.id] = (source, 8, 16)
        q = narrow.reshape(2, 3, 2, 4).transpose(0, 2, 1, 3)
        plain = resolve_dense_view_layout(q, allow_packed=False)
        assert plain[1:] == ((24, 4, 8, 1), 0, False)
        root, strides, offset, packed = rms._resolve_dense_view_layout(q)
        assert packed and strides == (72, 4, 24, 1) and offset == 8
        assert source.requires_grad and not root.requires_grad
        for reader in (q, q.contiguous()):
            base, steps, start = flash._dense_storage_layout_4d_bf16(reader)
            assert (steps, start) == (strides, offset)
            assert base.shape == source.shape
        # A nested discovery scope must not read the outer replay metadata.
        with parallel_linear_scope(object()):
            assert parallel_linear_active() and packed_linear_slices() is None
            assert not resolve_dense_view_layout(q)[3]
        assert resolve_dense_view_layout(q)[3]
    assert not parallel_linear_active() and packed_linear_slices() is None
    assert not resolve_dense_view_layout(q)[3]
    assert q.requires_grad and source.requires_grad and not root.requires_grad
    gradient = jt.grad(q.sum(), source, retain_graph=True)
    expected = np.zeros((2, 3, 24), dtype=np.float32)
    expected[:, :, 8:16] = 1.
    np.testing.assert_array_equal(gradient.numpy(), expected)
    values = root.numpy().reshape(-1)
    stored = [values[offset + sum(i * s for i, s in zip(index, strides))]
              for index in np.ndindex(tuple(q.shape))]
    np.testing.assert_array_equal(np.array(stored).reshape(tuple(q.shape)), q.numpy())


@pytest.mark.parametrize("shape,strides,offset", [
    ((2, 3, 4), (24, 8, 1), 3),
    ((2, 2, 4), (4, 8, 1), 0),
    ((1, 3, 2), (11, 8, 1), 9),
    ((3, 2, 3), (0, 8, 1), 5),
])
def test_row_mapping_matches_each_logical_element(shape, strides, offset):
    start, width, pitch = 5, 8, 24
    steps, base = _packed_strides(shape, strides, offset, start, width, pitch)
    for index in itertools.product(*map(range, shape)):
        row, column = divmod(offset + sum(i * s for i, s in zip(index, strides)), width)
        assert base + sum(i * s for i, s in zip(index, steps)) == row * pitch + start + column


def test_never_read_across_the_projection_boundary():
    assert _packed_strides((2, 4), (8, 1), 5, 0, 8, 24) is None
    assert _packed_strides((2, 4), (13, 1), 0, 0, 8, 24) is None
    with jt.flag_scope(transpose_storage_view=1):
        assert resolve_dense_view_layout(jt.ones((2, 3)).transpose(1, 0)) is None
    for invalid in (None, jt.empty((0, 4)), jt.array(2.).reshape(())):
        assert resolve_dense_view_layout(invalid) is None

def test_resolve_dense_view_layout_ignores_rebound_python_provenance_base():
    """P1-2: Holder rebinding on a base Var must not redirect resolve_dense_view_layout to the new storage."""
    src = jt.array(np.arange(2 * 3 * 8, dtype=np.float32).reshape(2, 3, 8))
    src.sync()
    with jt.flag_scope(transpose_storage_view=1):
        view = src[:, :, 2:6].transpose(0, 2, 1)
        expected = view.numpy().copy()
        # Simulate .data replacement: rebind src to a new same-shaped storage while view keeps old storage
        replacement = jt.full((2, 3, 8), 999.0, dtype="float32")
        replacement.sync()
        src.swap(replacement)
        layout = resolve_dense_view_layout(view, allow_packed=False)
        if layout is not None:
            root, strides, offset, _ = layout
            vals = root.numpy().reshape(-1)
            reconstructed = np.array(
                [vals[offset + sum(i * s for i, s in zip(idx, strides))]
                 for idx in np.ndindex(tuple(view.shape))],
                dtype=np.float32,
            ).reshape(tuple(view.shape))
            np.testing.assert_array_equal(reconstructed, expected)
        np.testing.assert_array_equal(view.numpy(), expected)
