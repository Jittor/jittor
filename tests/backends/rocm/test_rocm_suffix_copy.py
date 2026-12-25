"""Packed ROCm copies with compact and irregular runtime geometries."""
import numpy as np
import pytest
import jittor as jt

from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('dtype', ['float32', 'bfloat16', 'float16'])
@pytest.mark.parametrize('shape,axes', [
    ((3, 47, 59, 144), (0, 2, 1, 3)),  # wide non-power-of-two suffix
    ((1, 7, 11, 9, 13, 20), (0, 3, 4, 1, 2, 5)),  # merge adjacent outer dimensions
    ((2, 3, 7, 11, 13, 24), (4, 2, 0, 3, 1, 5)),  # all six axes participate
    ((2, 17, 31, 64), (0, 2, 1, 3)),  # power-of-two divisor
    ((3, 29, 53, 68), (0, 2, 1, 3)),  # odd FP32 pack count
    ((3, 53, 13, 128), (0, 2, 1, 3)),  # wide suffix, partial tile on both axes
    ((3, 137, 16, 128), (0, 2, 1, 3)),  # wide suffix, tall rectangular tile
    ((2, 37, 19, 256), (0, 2, 1, 3)),  # wider suffix
    ((2, 3, 5, 11, 13, 64), (4, 2, 0, 3, 1, 5)),  # wide suffix, six-axis decoder
    ((3, 37, 53, 4, 32), (0, 2, 1, 3, 4)),  # multi-axis dense suffix
])
def test_compact_suffix_copy(dtype, shape, axes):
    raw = ((np.arange(np.prod(shape)) % 997) - 499).astype(np.float32).reshape(shape) / 16
    raw.flat[:4] = [0., -0., np.inf, np.nan]
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).sync()
        result = x._storage_permute(axes).contiguous().sync()
        assert result.location() == 'device' and result._storage_is_contiguous()
        expected = x.float32().numpy().transpose(axes)
        np.testing.assert_array_equal(result.float32().numpy().view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize('dtype,raw_dtype', [('float32', np.uint32),
                                            ('float16', np.uint16),
                                            ('bfloat16', np.uint16)])
@pytest.mark.parametrize('shape,axes,offset', [
    ((7, 13, 9, 11, 5, 96), (0, 1, 3, 2, 4, 5), 0),  # partition
    ((2, 3, 5, 7, 13, 720), (0, 1, 3, 2, 4, 5), 0),  # very wide, partial chunk
    ((2, 7, 5, 9, 8, 144), (0, 1, 3, 2, 4, 5), 0),  # 288 FP32 packs
    ((2, 7, 5, 9, 7, 144), (0, 1, 3, 2, 4, 5), 0),  # unpartition, short axis
    ((3, 1, 7, 53, 192, 1), (0, 1, 3, 2, 4, 5), 8),  # singletons, aligned offset
    ((3, 2, 137, 144), (0, 2, 1, 3), 8),  # very short axis
    ((3, 37, 53, 96), (0, 2, 1, 3), 0),
    ((3, 37, 53, 24), (0, 2, 1, 3), 0),
    ((3, 71, 53, 12), (0, 2, 1, 3), 0),
    ((3, 37, 53, 130), (0, 2, 1, 3), 4),  # 4/8-byte pack
    ((3, 37, 53, 129), (0, 2, 1, 3), 1),  # odd suffix, scalar alignment
    ((3, 37, 53, 144), (0, 2, 1, 3), 1),  # deliberately misaligned storage
    ((2, 3, 17, 19, 5, 144), (4, 2, 0, 3, 1, 5), 8),  # not a dense group swap
])
def test_suffix_permutation_raw_bits(dtype, raw_dtype, shape, axes, offset):
    # Compare the actual storage bytes, including arbitrary NaN payloads,
    # rather than round-tripping through a floating-point conversion.
    count = int(np.prod(shape))
    bits = np.random.default_rng(123).integers(0, np.iinfo(raw_dtype).max,
                                               size=count + offset, dtype=raw_dtype)
    with jt.no_grad():
        storage = jt.array(bits).sync()
        x = jt.reinterpret_view(storage, (count + offset,), dtype)[offset:].reshape(shape)
        assert x._storage_offset() == offset
        result = x._storage_permute(axes).contiguous().sync()
        assert result.location() == 'device' and result._storage_is_contiguous()
        expected = bits[offset:].reshape(shape).transpose(axes)
        actual = jt.reinterpret_view(result, result.shape, str(np.dtype(raw_dtype))).numpy()
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('suffix', [64, 144])
def test_packed_suffix_copy_aligned_offset_broadcast(suffix):
    shape = (1, 29, 19, suffix)
    raw = np.arange(4 + np.prod(shape), dtype=np.float32)
    with jt.no_grad():
        x = jt.array(raw).sync()[4:].reshape(shape).broadcast((4, *shape[1:]))
        assert x._storage_strides()[0] == 0 and x._storage_offset() == 4
        result = x._storage_permute((2, 0, 1, 3)).contiguous().sync()
        assert result.location() == 'device'
        expected = np.broadcast_to(raw[4:].reshape(shape), (4, *shape[1:])).transpose(2, 0, 1, 3)
        np.testing.assert_array_equal(result.numpy(), expected)
