"""The row-grouped custom-op integration accepts either offset spelling."""
import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.compat.integrations import _transformers_grouped_mm_fallback as grouped_mm


DEVICES = ['cpu'] + (['cuda'] if capability.any_accelerator_enabled(backend=jt) else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', ('float32', 'float16', 'bfloat16'))
@pytest.mark.parametrize('counts', ([3,3,11,17], [0,0,0,0], [0,2,2,15]))
@pytest.mark.parametrize('layout', ('dense', 'transpose'))
def test_valid_groups_layout_dtype_empty_groups_and_tail(device, name, counts, layout):
    dtype = getattr(torch, name)
    rng = np.random.default_rng(1976)
    left = rng.integers(-3, 4, (17,7)).astype(np.float32)/8
    weights = rng.integers(-3, 4, (4,7,11)).astype(np.float32)/8
    if layout == 'transpose':
        a = torch.tensor(left.T.copy(), dtype=dtype, device=device).t()
        w = torch.tensor(weights.transpose(0,2,1).copy(), dtype=dtype, device=device).transpose(-1,-2)
    else:
        a = torch.tensor(left, dtype=dtype, device=device)
        w = torch.tensor(weights, dtype=dtype, device=device)
    # The upstream fallback reads offsets on the host; they need not be on
    # the matrix device. Normal expert routing can also create device offsets.
    o = torch.tensor(counts, dtype=torch.int32 if layout=='dense' else torch.int64,
        device=device if layout=='dense' else 'cpu')
    expected = np.zeros((17,11), dtype=np.float32)
    start = 0
    for i,end in enumerate(counts):
        expected[start:end] = left[start:end] @ weights[i]
        start=end
    with torch.no_grad(), forbid_backend_fallbacks():
        y = grouped_mm(a,w,offs=o)
        assert isinstance(y, torch.Tensor) and y.device.type == device
        assert y.dtype==dtype and tuple(y.shape)==expected.shape
        actual = y.float().cpu().numpy()
    # Dyadic products/sums are exactly representable for these magnitudes.
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('device',DEVICES)
def test_invalid_grouped_mm_metadata(device):
    a = torch.ones((6, 8), device=device)
    w = torch.ones((3, 8, 12), device=device)
    o = torch.tensor([1,3,6], dtype=torch.int32, device=device)
    with pytest.raises(TypeError, match='requires input'):
        grouped_mm(a,w)
    with pytest.raises(TypeError, match='both offs and offsets'):
        grouped_mm(a,w,o,offsets=o)
    with pytest.raises(RuntimeError, match='one offset per expert'):
        grouped_mm(a,w,o[:2])
    with pytest.raises(RuntimeError, match='one offset per expert'):
        grouped_mm(a,w,o.unsqueeze(0))
    with pytest.raises(RuntimeError, match='int32 or int64'):
        grouped_mm(a,w,o.float())
    for counts in ([1,3,2], [-1,2,6], [1,3,7]):
        with pytest.raises(RuntimeError, match='nondecreasing'):
            grouped_mm(a,w,torch.tensor(counts,dtype=torch.int64,device=device))
    with pytest.raises(RuntimeError, match='operands'):
        grouped_mm(a,w[:,:7],o)
    with pytest.raises(RuntimeError, match='same dtype'):
        grouped_mm(a,w.half(),o)
    if device == 'cuda':
        with pytest.raises(RuntimeError, match='same device'):
            grouped_mm(a,w.cpu(),o)


def test_zero_rows_and_all_inactive_groups():
    a=torch.empty((0,7),device='cpu')
    w=torch.ones((3,7,11),device='cpu')
    o=torch.tensor([0,0,0],dtype=torch.int64)
    with torch.no_grad(), forbid_backend_fallbacks():
        y = grouped_mm(a,w,o)
        assert tuple(y.shape)==(0,11)
        assert y.dtype == a.dtype and y.device == a.device
        assert y.cpu().numpy().size==0
