"""Rank-three linear interpolation values and VJP against an independent stencil."""
import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from _helpers import capability as _test_capability
from jittor._runtime.fallback import forbid_backend_fallbacks


DEVICES = ['cpu'] + (['cuda'] if _test_capability.any_accelerator_enabled(backend=jt) else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('length,kwargs', [(5, {'size': (9,)}), (5, {'scale_factor': .63}),
    (7, {'scale_factor': 1.61, 'recompute_scale_factor': True}), (7, {'size': 1}),
    (1, {'size': 11}), (7, {'scale_factor': 1.1})])
@pytest.mark.parametrize('align', [False, True])
def test_linear_ncl_interpolation_and_view_gradient(device, dtype, length, kwargs, align):
    # Deliberately use NLC backing storage. The producer is a transposed view.
    rng = np.random.default_rng(1613)
    with jt.flag_scope(use_cuda=int(device=='cuda')), forbid_backend_fallbacks():
        x = torch.tensor(rng.integers(-7,8,(2,length,3))/8, device=device, dtype=dtype).requires_grad_()
        source = x.transpose(-1,-2)
        y = F.interpolate(source, mode='linear', align_corners=align, **kwargs)
        target = y.shape[-1]
        seed = torch.tensor(rng.integers(-7,8,tuple(y.shape))/8, device=device, dtype=dtype)
        grad = torch.autograd.grad((y*seed).sum(), x)[0]
        host = source.detach().float().cpu().numpy().astype(np.float64)
        cot = seed.float().cpu().numpy().astype(np.float64)
        want = np.empty(y.shape, dtype=np.float64)
        dx = np.zeros_like(host)
        scale = ((length-1)/max(1,target-1) if align else
                 (1./kwargs['scale_factor'] if 'scale_factor' in kwargs and not kwargs.get('recompute_scale_factor') else length/target))
        for i in range(target):
            coordinate = i*scale if align else max((i+.5)*scale-.5,0.)
            lo = min(int(coordinate),length-1)
            hi = min(lo+1,length-1)
            t = coordinate-lo
            if target == length:
                lo = hi = i
                t = 0.
            want[:,:,i] = (1.-t)*host[:,:,lo]+t*host[:,:,hi]
            dx[:,:,lo] += (1.-t)*cot[:,:,i]
            dx[:,:,hi] += t*cot[:,:,i]
        tol = .01 if dtype == torch.bfloat16 else (.002 if dtype == torch.float16 else 3e-6)
        assert y.dtype == grad.dtype == dtype
        assert y.device.type == grad.device.type == device
        np.testing.assert_allclose(y.detach().float().cpu().numpy(),want,rtol=tol,atol=tol)
        np.testing.assert_allclose(grad.float().cpu().numpy(),dx.swapaxes(-1,-2),rtol=tol,atol=tol)


def test_linear_rejects_invalid_spatial_parameters_and_rank():
    with jt.flag_scope(use_cuda=0):
        x=torch.zeros((2,3,7))
        for kwargs in ({}, {'size': (3,4)}, {'size': 3,'scale_factor': 2}, {'scale_factor': 0},
                       {'scale_factor': float('inf')}, {'size': 4,'recompute_scale_factor': True}):
            with pytest.raises((ValueError, RuntimeError)):
                F.interpolate(x,mode='linear',**kwargs)
        with pytest.raises((ValueError, RuntimeError)):
            F.interpolate(x.unsqueeze(0),size=9,mode='linear')
        with pytest.raises((ValueError, RuntimeError)):
            F.interpolate(x,size=9,mode='linear',antialias=True)


@pytest.mark.parametrize('device', DEVICES)
def test_linear_identity_preserves_accelerator_special_values(device):
    with jt.flag_scope(use_cuda=int(device == 'cuda')), forbid_backend_fallbacks():
        raw = np.array([[[float('inf'), 3., -float('inf'), -0., 0.]]], np.float32)
        x = torch.tensor(raw, device=device)
        y = F.interpolate(x, size=5, mode='linear')
        actual = y.cpu().numpy()
        expected = raw
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
