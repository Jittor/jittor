"""ROCm pooling and resize/interpolate tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_pooling.py
# ========================================================================

import itertools
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('repeat', [False, True])
def test_overlapping_windows_nonuniform_gradient_and_first_ties(rank, repeat):
    shape = (1, 2) + (4,) * rank
    raw = (np.arange(np.prod(shape)).reshape(shape) % 11).astype('float32')
    # Equal maxima exercise the forward's first-position tie contract.
    raw[..., 1, 1] = 10
    output_shape = (1, 2) + (3,) * rank
    seed = (np.arange(np.prod(output_shape)).reshape(output_shape) % 7 - 3).astype('float32') / 8
    expected = np.empty(output_shape, dtype='float32')
    gradient = np.zeros(shape, dtype='float32')
    for index in itertools.product(*(range(s) for s in output_shape)):
        prefix, spatial = index[:2], index[2:]
        window = raw[prefix + tuple(slice(i,i+2) for i in spatial)]
        maximum = int(window.argmax())
        target = tuple(a+b for a,b in zip(spatial,np.unravel_index(maximum,window.shape)))
        expected[index] = window.flat[maximum]
        gradient[prefix+target] += seed[index]
    for _ in range(2 if repeat else 1):
        x = jt.array(raw)
        pool = jt.nn.MaxPool2d(2, stride=1) if rank == 2 else jt.nn.MaxPool3d(2, stride=1)
        y = pool(x)
        dx = jt.grad((y*jt.array(seed)).sum(),x)
        for actual,truth in [(y,expected),(dx,gradient)]:
            actual.sync()
            assert actual.location()=='device'
            np.testing.assert_array_equal(actual.numpy(),truth)


# ========================================================================
# test_rocm_resize_pooling.py
# ========================================================================

from unittest import mock

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels import pooling, resize
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.nn.functional import adaptive_avg_pool2d, avg_pool3d



@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('size,aligned', [((8, 10), False), ((3, 7), False), ((7, 8), True), ((1, 5), True), ((4, 5), False)])
def test_native_bilinear_matches_legacy_coordinate_graph(dtype, size, aligned):
    raw = np.random.default_rng(401).normal(size=(2, 3, 4, 5)).astype('float32')
    raw[0, 1, 0, 0] = np.nan
    raw[0, 2, 3, 4] = np.inf
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        assert select_kernel('nn.resize', x, size, 'bilinear', aligned, False) is not None
        y = jt.nn.resize(x, size, mode='bilinear', align_corners=aligned)
        # Disable only this provider to compare against exactly the old native
        # graph, including its float32 result for narrow input and zero sentinel.
        with mock.patch.object(resize, 'supports_resize', return_value=False):
            reference = jt.nn.resize(x, size, mode='bilinear', align_corners=aligned)
        y.sync(); reference.sync()
        assert y.location() == 'device' and str(y.dtype) == str(reference.dtype) == dtype
        tol = 1e-2 if dtype == 'bfloat16' else (2e-3 if dtype == 'float16' else 2e-6)
        np.testing.assert_allclose(y.float32().numpy(), reference.float32().numpy(), atol=tol, rtol=tol, equal_nan=True)


@pytest.mark.parametrize('mode', ['nearest', 'nearest-exact'])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
def test_native_nearest_twice_preserves_values_dtype_and_storage(mode, dtype):
    raw=np.arange(2*3*5*7,dtype='float32').reshape(2,3,5,7)/8
    with jt.no_grad():
        x=jt.array(raw).cast(dtype)
        assert select_kernel('nn.resize', x, (10,14), mode, False, False) is not None
        y=jt.nn.resize(x,(10,14),mode=mode)
        y.sync()
        assert y.location()=='device' and y._storage_is_contiguous()
        assert str(y.dtype)==dtype
        np.testing.assert_array_equal(y.float32().numpy(),np.repeat(np.repeat(x.float32().numpy(),2,-2),2,-1))


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('kernel,stride', [((2,2),(2,2)),((3,2),(1,2))])
def test_native_narrow_pool_preserves_legacy_values_and_nan(dtype,kernel,stride):
    raw=np.random.default_rng(717).normal(size=(2,3,7,9)).astype('float32')
    raw[0,1,:2,:2]=[[0.,-0.],[0.,-0.]]
    raw[0,2,:3,:2]=[[np.nan,0.],[np.inf,np.nan],[0.,1.]]
    raw[1,0,:3,:2]=-np.inf
    with jt.no_grad():
        x=jt.array(raw).cast(dtype)
        args=(kernel,stride,(0,0),None,None,False,True,'maximum')
        assert select_kernel('nn.pool2d',x,*args) is not None
        y=jt.nn.max_pool2d(x,kernel_size=kernel,stride=stride)
        with mock.patch.object(pooling,'supported',return_value=False):
            reference=jt.nn.max_pool2d(x,kernel_size=kernel,stride=stride)
        y.sync();reference.sync();assert y.location()=='device' and str(y.dtype)==dtype
        got=y.float32().numpy(); ref=reference.float32().numpy()
        np.testing.assert_array_equal(got,ref)
        np.testing.assert_array_equal(np.signbit(got[got==0]),np.signbit(ref[ref==0]))


@pytest.mark.parametrize('kernel,stride,padding,ceil', [
    ((3,5),(1,2),(1,2),False), ((3,3),(2,2),(1,1),True), ((13,13),(1,1),(6,6),False)])
@pytest.mark.parametrize('dtype', ['float16','bfloat16'])
def test_extended_max_pool_matches_previous_native_ties_and_nan(kernel, stride, padding, ceil, dtype):
    raw = np.random.default_rng(287).normal(size=(1,4,9,11)).astype('float32')
    raw[0,0] = -0.; raw[0,0,::2,1::2] = 0.
    raw[0,1,:4,:4] = np.nan; raw[0,2] = -np.inf; raw[0,3,0,0] = np.inf
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        args = (kernel, stride, padding, None, None, ceil, True, 'maximum')
        assert select_kernel('nn.pool2d', x, *args) is not None
        y = jt.nn.max_pool2d(x, kernel, stride, padding, ceil_mode=ceil)
        with mock.patch.object(pooling, 'supported', return_value=False):
            old = jt.nn.max_pool2d(x, kernel, stride, padding, ceil_mode=ceil)
        y.sync()
        assert str(y.dtype) == dtype and y.location() == 'device'
        got, expected = y.float32().numpy(), old.float32().numpy()
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(np.signbit(got[got==0]), np.signbit(expected[expected==0]))


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('out', [(3, 4), (10, 9)])
def test_adaptive_average_uses_overlapping_bins(dtype, out):
    with jt.no_grad(), forbid_backend_fallbacks():
        raw = np.arange(2*3*7*8, dtype=np.float32).reshape(2, 3, 7, 8) % 17 - 8
        x = jt.array(raw).cast(dtype)
        assert select_kernel('nn.adaptive_avg_pool2d', x, out) is not None
        result = adaptive_avg_pool2d(x, out).sync()
        assert result.location() == 'device' and result.dtype == x.dtype
        expected = np.empty((*raw.shape[:2], *out), dtype=np.float32)
        for i in range(out[0]):
            for j in range(out[1]):
                expected[..., i, j] = raw[..., i*7//out[0]:((i+1)*7+out[0]-1)//out[0],
                                         j*8//out[1]:((j+1)*8+out[1]-1)//out[1]].mean((-2, -1))
        tolerance = {'float32': 1e-6, 'float16': .002, 'bfloat16': .016}[dtype]
        np.testing.assert_allclose(result.float32().numpy(), expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize('count_pad', [False, True])
@pytest.mark.parametrize('ceil_mode', [False, True])
def test_average_pool3d_clips_each_edge_divisor(count_pad, ceil_mode):
    kernel, stride, padding = (2, 3, 3), (2, 3, 2), (1, 1, 1)
    raw = (np.arange(2*3*5*6*8, dtype=np.float32).reshape(2, 3, 5, 6, 8) % 13 - 6)
    with jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(raw).float16()
        args = (kernel, stride, padding, ceil_mode, count_pad)
        assert select_kernel('nn.avg_pool3d', x, *args) is not None
        y = avg_pool3d(x, *args).sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        # Ceil mode admits the final partially padded row; padding beyond
        # the padded rectangle does not count toward the divisor.
        assert tuple(y.shape[2:]) == ((3, 3, 5) if ceil_mode else (3, 2, 4))
        expected = np.empty(y.shape, dtype=np.float32)
        for position in np.ndindex(*y.shape[2:]):
            start = [i*s-p for i, s, p in zip(position, stride, padding)]
            end = [a+k for a, k in zip(start, kernel)]
            slices = tuple(slice(max(a, 0), min(b, n)) for a, b, n in zip(start, end, raw.shape[2:]))
            volume = np.prod([min(b, n+p)-a if count_pad else min(b,n)-max(a,0)
                              for a, b, n, p in zip(start, end, raw.shape[2:], padding)])
            expected[(slice(None), slice(None), *position)] = raw[(..., *slices)].sum((-3,-2,-1)) / volume
        np.testing.assert_array_equal(y.float32().numpy(), expected.astype(np.float16).astype(np.float32))
    x = jt.array(raw).start_grad()
    assert select_kernel('nn.avg_pool3d', x, *args) is None
    assert select_kernel('nn.adaptive_avg_pool2d', x[:, :, 0], (2, 2)) is None


def test_resize_pooling_grad_layout_amp_and_invalid_geometry_decline():
    x=jt.ones((1,2,5,7),'float32').start_grad()
    assert select_kernel('nn.resize',x,(10,14),'bilinear',False,False) is None
    with jt.no_grad():
        narrow=x.float16()
        args=((2,2),(2,2),(0,0),None,None,False,True,'maximum')
        view=narrow._storage_permute((0,1,3,2))
        assert not view._storage_is_contiguous()
        assert select_kernel('nn.resize',view,(14,10),'bilinear',False,False) is None
        assert select_kernel('nn.pool2d',view,*args) is None
        assert select_kernel('nn.resize',narrow,(10,14),'bicubic',False,False) is None
        assert select_kernel('nn.resize',narrow,(10,14),'bilinear',False,True) is None
        assert select_kernel('nn.resize',narrow,(7,11),'nearest',False,False) is None
        assert select_kernel('nn.resize',narrow,(0,14),'bilinear',False,False) is None
        assert select_kernel('nn.pool2d',narrow,(2,2),(2,2),(2,1),None,None,False,True,'maximum') is None
        assert select_kernel('nn.pool2d',narrow,(2,2),(2,2),(0,0),None,True,False,True,'maximum') is None
        with jt.flag_scope(amp_reg=18):
            assert select_kernel('nn.resize',narrow,(10,14),'bilinear',False,False) is None
            assert select_kernel('nn.pool2d',narrow,*args) is None
    narrow=jt.ones((1,2,5,7),'float16').start_grad()
    assert select_kernel('nn.pool2d',narrow,*args) is None
