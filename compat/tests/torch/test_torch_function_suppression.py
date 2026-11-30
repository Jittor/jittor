"""Real subclass dispatch suppression, nesting, errors and thread isolation."""
from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from torch._C import DisableTorchFunctionSubclass
from torch import overrides


class Override:
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return ('override', cls, types)


def plain(value):
    if overrides.has_torch_function((value,)):
        return overrides.handle_torch_function(plain, (value,), value)
    return 'plain'


def test_real_state_change_and_restore():
    value = Override()
    assert plain(value)[0] == 'override'
    with DisableTorchFunctionSubclass() as entered:
        assert entered is None
        assert not overrides.has_torch_function((value,))
        assert plain(value) == 'plain'
    assert plain(value)[0] == 'override'


def test_nesting_and_exception_preserve_previous_state():
    value = Override()
    error = ValueError('exact exception')
    with pytest.raises(ValueError) as caught:
        with DisableTorchFunctionSubclass():
            with DisableTorchFunctionSubclass():
                assert plain(value) == 'plain'
            assert plain(value) == 'plain'
            raise error
    assert caught.value is error
    assert plain(value)[0] == 'override'


def test_disabled_explicit_dispatch_does_not_silently_run_public_api():
    value = Override()
    with DisableTorchFunctionSubclass():
        with pytest.raises(TypeError, match='no implementation found'):
            overrides.handle_torch_function(plain, (value,), value)


def test_thread_isolation():
    value = Override()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with DisableTorchFunctionSubclass():
            assert plain(value) == 'plain'
            assert pool.submit(plain, value).result()[0] == 'override'
        assert pool.submit(plain, value).result()[0] == 'override'


def test_native_override_precedence_notimplemented_and_duplicate_types():
    calls = []
    class Base:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, types))
            return NotImplemented
    class Child(Base):
        pass
    values = (Base(), Child(), Child())
    with pytest.raises(TypeError, match='no implementation found'):
        overrides.handle_torch_function(plain, values, *values)
    assert calls == [(Child, (Child, Base)), (Base, (Child, Base))]


def test_normal_cpu_tensor_math_unchanged():
    value = torch.tensor([1.0, 2.0], device='cpu')
    with DisableTorchFunctionSubclass():
        assert (value * 2 + 1).tolist() == [3.0, 5.0]
    assert torch.cat([value, value]).tolist() == [1.0, 2.0, 1.0, 2.0]
