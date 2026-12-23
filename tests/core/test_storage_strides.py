"""Materialized stride-zero views remain usable by generated kernels."""

from _helpers import capability as _test_capability
import numpy as np
import pytest
import jittor as jt

pytestmark = pytest.mark.usefixtures("storage_device")


@pytest.fixture(params=("cpu", "cuda"))
def storage_device(request):
    if request.param == "cuda" and not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA compiler and device required")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield


def test_host_copy_packs_offset_slices_transposes_and_broadcasts():
    data = np.arange(257 * 263 * 5, dtype=np.int32).reshape(257, 263, 5)
    x = jt.array(data).sync()
    for view, expected in (
        (x[:, :, 1:4], data[:, :, 1:4]),
        (x[:, :, 3], data[:, :, 3]),
        (x._storage_permute((1, 0, 2)), data.transpose(1, 0, 2)),
        (x[:1].expand(257, 263, 5), np.broadcast_to(data[:1], data.shape)),
    ):
        view.sync()
        assert not view._storage_is_contiguous()
        if jt.introspection.policy.runtime.use_cuda:
            assert view.location() == "device"
        snapshot = view.numpy()
        assert snapshot.flags.c_contiguous
        np.testing.assert_array_equal(snapshot, expected)
        snapshot.fill(-1)
        if jt.introspection.policy.runtime.use_cuda:
            assert view.location() == "device"
        host = view._copy_to_cpu().sync()
        assert host.location() == "cpu"
        assert host._storage_is_contiguous()
        assert host._storage_address != view._storage_address
        np.testing.assert_array_equal(host.numpy(), expected)


def test_host_copy_walks_nonadjacent_axes_with_and_without_dense_rows():
    values = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float32).reshape(2, 3, 4, 5, 6)
    source = jt.array(values).sync()
    for order in ((3, 2, 1, 0, 4), (4, 3, 2, 1, 0)):
        view = source._storage_permute(order).sync()
        host = view._copy_to_cpu().sync()
        np.testing.assert_array_equal(host.numpy(), values.transpose(order))


def test_expanded_storage_consumers_and_readback():
    a = jt.array([[1.], [2.]])
    a.sync()
    b = a.expand(2, 3)
    b.sync()
    assert b._storage_address == a._storage_address
    assert b.raw_ptr == a.raw_ptr
    assert list(b._storage_strides()) == [1, 0]
    expected = np.array([[1., 1., 1.], [2., 2., 2.]])
    np.testing.assert_array_equal(b.numpy(), expected)
    assert b.data.strides == (4, 0)
    assert not b.data.flags.writeable
    added = b + b
    added.sync()
    if jt.introspection.policy.runtime.use_cuda:
        assert added.location() == "device"
    np.testing.assert_array_equal(added.numpy(), expected * 2)
    np.testing.assert_array_equal((-b).numpy(), -expected)
    np.testing.assert_array_equal(b.sum(1).numpy(), [3, 6])
    np.testing.assert_array_equal(jt.where(b > 1, b, b + 2).numpy(), [[3, 3, 3], [2, 2, 2]])
    np.testing.assert_array_equal(b.reindex([3, 2], ["i1", "i0"]).numpy(), expected.T)
    np.testing.assert_array_equal(b.reindex_reduce("add", [2], ["i0"]).numpy(), [3, 6])
    np.testing.assert_array_equal(b.copy().numpy(), expected)
    dense = b.contiguous()
    dense.sync()
    assert dense.raw_ptr != b.raw_ptr
    np.testing.assert_array_equal(dense.numpy(), expected)


def test_expand_and_materialized_slice_follow_source_assignment():
    a = jt.array([[1.], [2.]])
    b = a.expand(2, 3)
    v = b[1:2]
    b.sync()
    v.sync()
    a.assign(jt.array([[4.], [5.]]))
    np.testing.assert_array_equal(b.numpy(), [[4, 4, 4], [5, 5, 5]])
    np.testing.assert_array_equal(v.numpy(), [[5, 5, 5]])
    with pytest.raises(RuntimeError, match="overlapping storage"):
        b.assign(jt.ones((2, 3)))


def test_expanded_view_and_explicit_dense_library_boundary():
    a = jt.array([[1.], [2.]])
    b = a.expand(2, 3)
    v = b.view(2, 1, 3)
    v.sync()
    assert v.raw_ptr == a.raw_ptr
    with pytest.raises(jt.JittorShapeError, match="incompatible with input shape .*and storage strides") as exc:
        b.view(6)
    message = str(exc.value)
    for detail in ("view shape [6,]", "incompatible", "input shape [2,3,]",
                   "storage strides", "contiguous()"):
        assert detail in message
    np.testing.assert_array_equal(b.reshape(6).numpy(), [1, 1, 1, 2, 2, 2])
    # Opaque code kernels declare dense input access; the graph gets an
    # explicit contiguous node instead of reinterpreting physical storage.
    out = jt.code(b.shape, b.dtype, [b],
                  cpu_src="for (int i=0;i<6;++i) out0_p[i]=in0_p[i]*3;",
                  cuda_src="""
__global__ void scale3(@ARGS_DEF) {
    @PRECALC
    int i=threadIdx.x;
    if (i<6) out0_p[i]=in0_p[i]*3;
}
scale3<<<1,32>>>(@ARGS);
""")
    np.testing.assert_array_equal(out.numpy(), [[3, 3, 3], [6, 6, 6]])


def test_expanded_storage_gradient_reduces_broadcast_axes():
    a = jt.array([[1.], [2.]])
    b = a.expand(2, 3)
    b.sync()
    gradient = jt.grad((b*b).sum(), a)
    np.testing.assert_array_equal(gradient.numpy(), [[6], [12]])


def test_positive_step_slice_has_storage_offset_and_strides():
    a = jt.array(np.arange(8, dtype=np.float32))
    v = a[1::2]
    assert v._storage_offset() == 1
    assert list(v._storage_strides()) == [2]
    v.sync()
    assert v._storage_address == a._storage_address + 4
    np.testing.assert_array_equal(v.numpy(), [1, 3, 5, 7])
    np.testing.assert_array_equal((v*2).numpy(), [2, 6, 10, 14])


def test_materialized_channels_last_layout_with_singleton_batch():
    values = np.arange(1 * 5 * 7 * 8, dtype=np.float32).reshape(1, 5, 7, 8)
    with jt.no_grad(), jt.flag_scope(propagate_storage_layout=1):
        x = jt.array(values)._storage_permute((0, 3, 1, 2))
        x.sync()
        assert x.is_finished
        y = (x + 1).float16()
        assert tuple(y._storage_strides()) == (280, 1, 56, 8)
        np.testing.assert_array_equal(y.numpy(), (values + 1).transpose(0, 3, 1, 2))


@pytest.mark.parametrize("extent, first, last", (
    (16, 0, 16), (12, 0, 12), (6, 0, 6), (7, 0, 6), (16, 2, 6), (16, 1, 9),
))
def test_contiguous_copy_with_variable_row_alignment(extent, first, last):
    values = np.arange(3 * 5 * 17 * extent, dtype=np.float32).reshape(3, 5, 17, extent)
    values = (values / 64).astype(np.float16)
    with jt.flag_scope(transpose_storage_view=1):
        source = jt.array(values).transpose(1, 2, 0, 3)[..., first:last]
        result = source.contiguous()
        result.sync()
        assert result.location() == ("device" if jt.flags.use_cuda else "cpu")
        assert result._storage_is_contiguous()
        assert result._storage_address != source._storage_address
        np.testing.assert_array_equal(result.numpy(), values.transpose(1, 2, 0, 3)[..., first:last])


def test_split_last_axis_preserves_multidimensional_prefix():
    # A getitem copy collapsed consecutive implicit dims into one loop that
    # walked the first dim's stride, so splitting the last axis of a
    # transposed (non-contiguous) storage read the wrong elements.
    values = np.arange(2 * 8 * 192, dtype=np.float32).reshape(2, 8, 192)
    with jt.flag_scope(transpose_storage_view=1):
        dense = jt.array(values) * 0.5 + 3
        strided = jt.array(values.transpose(0, 2, 1)).transpose(1, 2)
        assert list(strided._storage_strides()) == [1536, 1, 8]
        for source, expected_source in (
            (dense, values * 0.5 + 3),
            (strided, values),
        ):
            parts = source.split(64, dim=2)
            expected_parts = np.split(expected_source, [64, 128], axis=2)
            assert [tuple(part.shape) for part in parts] == [(2, 8, 64)] * 3
            for part, expected in zip(parts, expected_parts):
                np.testing.assert_array_equal(part.numpy(), expected)
