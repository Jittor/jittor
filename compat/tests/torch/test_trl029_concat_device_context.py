"""CPU concatenation inside a CUDA module's construction scope."""
from contextlib import contextmanager

import numpy as np
import pytest
from _helpers import capability as _test_capability


@contextmanager
def _cuda_placement(jt):
    before = jt.core._current_tensor_placement()
    token = jt.core._set_tensor_placement(1, 0)
    construction = jt.core._set_construction_placement(1, 0)
    try:
        yield
    finally:
        jt.core._restore_construction_placement(construction)
        jt.core._reset_tensor_placement(token)
    assert jt.core._current_tensor_placement() == before


@pytest.mark.parametrize('op,expected', [
    ('cat', [1., 2., 3., 4.]),
    ('stack', [[1., 2.], [3., 4.]]),
])
def test_cpu_inputs_inside_cuda_context_keep_device_and_gradients(op, expected):
    import jittor as jt
    import torch
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime unavailable')
    with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
        a = torch.tensor([1., 2.], device='cpu', requires_grad=True)
        b = torch.tensor([3., 4.], device='cpu', requires_grad=True)
        with _cuda_placement(jt):
            result = getattr(torch, op)([a, b])
        da, db = torch.autograd.grad(result.sum(), (a, b))
        jt.sync_all(True)
        for value in (a, b, result, da, db):
            assert value.device.type == 'cpu'
            assert value.location() == 'cpu'
        np.testing.assert_array_equal(result.numpy(), expected)
        np.testing.assert_array_equal(da.numpy(), [1., 1.])
        np.testing.assert_array_equal(db.numpy(), [1., 1.])
        device_tensor = torch.tensor([5., 6.], device='cuda')
        with _cuda_placement(jt), pytest.raises(RuntimeError, match='same backend and device'):
            getattr(torch, op)([a, device_tensor])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_cat_same_device_promotion_and_out(device):
    import jittor as jt
    import torch
    if device == 'cuda' and not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime unavailable')
    with jt.flag_scope(use_cuda=int(device == 'cuda'), auto_flush_ops=0):
        a = torch.tensor([1, 2], dtype=torch.int32, device=device)
        b = torch.tensor([3., 4.], device=device)
        empty = torch.empty(0, device=device)
        result = torch.cat((a, empty, b))
        assert result.device.type == device and result.dtype == torch.float32
        np.testing.assert_array_equal(result.cpu().numpy(), [1., 2., 3., 4.])
        out = torch.full((2,), -1., device=device)
        assert torch.cat([empty, b], axis=0, out=out) is out
        np.testing.assert_array_equal(out.cpu().numpy(), [3., 4.])


@pytest.mark.parametrize('left,right,output', [
    ('cpu', 'cuda', None),
    ('cuda', 'cpu', None),
    ('empty_cpu', 'cuda', None),
    ('empty_cuda', 'empty_cpu', None),
    ('cpu', 'double_cuda', None),
    ('cpu', 'cpu', 'cuda'),
    ('cuda', 'cuda', 'cpu'),
])
def test_cat_rejects_mixed_devices_before_writing(left, right, output):
    import jittor as jt
    import torch
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime unavailable')

    def make(spec):
        device = spec.split('_')[-1]
        if spec.startswith('empty_'):
            return torch.empty(0, device=device)
        dtype = torch.float64 if spec.startswith('double_') else torch.float32
        return torch.tensor([1., 2.], dtype=dtype, device=device)

    def state(value):
        return value.placement_backend, value.device_id, value.is_finished, value._version

    with jt.flag_scope(use_cuda=1, auto_flush_ops=0):
        a, b = make(left), make(right)
        out = None if output is None else torch.full((4,), -1., device=output)
        values = [a, b] if out is None else [a, b, out]
        reader = None if out is None else out + 3
        pending = torch.arange(7, device='cuda').square()
        assert not pending.is_finished
        before = [state(t) for t in values]
        with _cuda_placement(jt):
            placement = jt.core._current_tensor_placement()
            with pytest.raises(RuntimeError, match='same backend and device'):
                torch.cat((a, b), out=out)
            assert jt.core._current_tensor_placement() == placement
        assert [state(t) for t in values] == before
        assert not pending.is_finished
        for t in (a, b):
            np.testing.assert_array_equal(t.cpu().numpy(), [1., 2.] if t.numel() else [])
        if out is not None:
            np.testing.assert_array_equal(out.cpu().numpy(), [-1.] * 4)
            np.testing.assert_array_equal(reader.cpu().numpy(), [2.] * 4)
