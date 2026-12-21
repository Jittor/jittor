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


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('parameter', [False, True])
def test_cat_delegates_to_tensor_subclasses_before_device_checks(device, parameter):
    import jittor as jt
    import torch
    if device == 'cuda' and not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime unavailable')
    calls = []
    keywords = []
    sentinel = object()

    class Hooked(torch.nn.Parameter if parameter else torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.cat:
                assert types == (cls,) and len(args) == 1
                calls.append(args[0])
                keywords.append(kwargs or {})
                return sentinel
            return super().__torch_function__(func, types, args, kwargs or {})

    with jt.flag_scope(use_cuda=int(device == 'cuda'), auto_flush_ops=0):
        cpu = torch.tensor([1., 2.], device='cpu')
        hooked = torch.Tensor._make_subclass(Hooked, cpu, False)
        plain = torch.tensor([3., 4.], device=device)
        for pair in ((hooked, plain), (plain, hooked)):
            calls.clear()
            assert torch.cat(pair) is sentinel
            assert len(calls) == 1 and all(a is b for a, b in zip(calls[0], pair))
            assert calls[0] is pair and not keywords[-1]
            if device == 'cuda':
                with pytest.raises(RuntimeError, match='same backend and device'):
                    torch._C._disabled_torch_function_impl(torch.cat, (), (pair,))
                assert len(calls) == 1

        target = torch.full((4,), -1., device='cpu')
        hooked_out = torch.Tensor._make_subclass(Hooked, target, False)
        for values, out in (([plain, hooked], target), ((plain, plain), hooked_out)):
            calls.clear()
            assert torch.cat(values, dim=-1, out=out) is sentinel
            assert len(calls) == 1 and calls[0] is values
            assert set(keywords[-1]) == {'dim', 'out'}
            assert keywords[-1]['dim'] == -1 and keywords[-1]['out'] is out
        np.testing.assert_array_equal(target.numpy(), [-1.] * 4)


def test_cat_torch_function_multi_handler_precedence_and_decline():
    import torch
    calls = []

    class Base(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls.__name__, types))
            return "from_base"

    class Sub(Base):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls.__name__, types))
            return "from_sub"

    class Declining(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls.__name__, types))
            return NotImplemented

    b = torch.ones((1,)).as_subclass(Base)
    sub = torch.ones((1,)).as_subclass(Sub)
    dec = torch.ones((1,)).as_subclass(Declining)

    calls.clear()
    assert torch.cat([b, sub]) == "from_sub"
    assert calls[0][0] == "Sub"
    assert calls[0][1] == (Sub, Base)

    calls.clear()
    assert torch.cat([dec, b]) == "from_base"
    assert [name for name, _ in calls] == ["Declining", "Base"]

    calls.clear()
    with pytest.raises(TypeError, match="no implementation found"):
        torch.cat([dec, dec])


def test_cat_rejects_mixed_meta_and_cpu_without_mutating_out():
    import numpy as np
    import torch
    out = torch.full((2,), -1.0, device="cpu")
    with pytest.raises(RuntimeError, match="same device"):
        torch.cat([torch.ones(2, device="meta")], out=out)
    np.testing.assert_allclose(out.numpy(), [-1.0, -1.0])

    with pytest.raises(RuntimeError, match="same device"):
        torch.cat([torch.empty(0, device="meta"), torch.ones(2, device="cpu")])
