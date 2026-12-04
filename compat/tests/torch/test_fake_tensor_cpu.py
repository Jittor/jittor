"""Real static FakeTensor boundaries; no simulated numerical backend."""
import gc
import threading
import weakref

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


def test_context_restores_after_exception_and_nested_entry():
    import jittor as jt
    original = jt.core._set_meta_construction(False)
    try:
        mode = FakeTensorMode()
        with pytest.raises(ValueError, match='body'):
            with mode:
                with mode:
                    value = torch.empty((2, 3), device='cpu')
                    assert isinstance(value, FakeTensor) and value._is_meta
                    assert str(value.device) == 'cpu'
                    assert value.data_ptr() == 0
                raise ValueError('body')
        real = torch.ones(2, device='cpu')
        assert not real._is_meta
        assert real.tolist() == [1., 1.]
    finally:
        jt.core._set_meta_construction(original)


def test_converter_does_not_merge_distinct_owners_and_preserves_small_view():
    x = torch.arange(12., device='cpu').reshape(3, 4)
    y = torch.ones((3, 4), device='cpu')
    small = x[:1, :2]
    mode = FakeTensorMode()
    a = mode.from_tensor(small, static_shapes=True)
    b = mode.from_tensor(x, static_shapes=True)
    c = mode.from_tensor(y, static_shapes=True)
    assert a.untyped_storage()._cdata == b.untyped_storage()._cdata
    assert a.untyped_storage()._cdata != c.untyped_storage()._cdata
    assert a.untyped_storage().nbytes() == 48
    assert tuple(a.stride()) == (4, 1)
    assert mode.from_tensor(small, static_shapes=True) is a


def test_fake_lifetime_does_not_make_mode_cache_cycle():
    real = torch.ones(2, device='cpu')
    mode = FakeTensorMode()
    fake = mode.from_tensor(real, static_shapes=True)
    mode_ref, fake_ref = weakref.ref(mode), weakref.ref(fake)
    del mode
    gc.collect()
    assert mode_ref() is not None
    assert tuple(fake.shape) == (2,)
    del fake
    gc.collect()
    assert fake_ref() is None and mode_ref() is None


def test_mixed_mode_and_real_arguments_are_refused():
    a, b = FakeTensorMode(), FakeTensorMode()
    real = torch.ones(2, device='cpu')
    fake = a.from_tensor(real, static_shapes=True)
    with pytest.raises(RuntimeError, match='Mixing'):
        b.from_tensor(fake, static_shapes=True)
    with a, pytest.raises(AssertionError, match='Convert all'):
        torch.add(fake, real)


def test_real_mode_is_thread_local():
    outcomes = []
    mode = FakeTensorMode()
    with mode:
        def worker():
            tensor = torch.ones(2, device='cpu')
            outcomes.append((tensor._is_meta, tensor.tolist()))
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert isinstance(torch.empty(2, device='cpu'), FakeTensor)
    assert outcomes == [(False, [1., 1.])]


@pytest.mark.parametrize('kwargs', [{'static_shapes': False}, {'shape_env': object()}, {'export': True}])
def test_symbolic_modes_are_not_advertised_as_static_success(kwargs):
    with pytest.raises(Exception, match='symbolic/export'):
        FakeTensorMode(**kwargs)


def test_data_access_is_refused_and_caller_values_are_unchanged():
    mode = FakeTensorMode()
    real = torch.tensor([1., 2.], device='cpu')
    fake = mode.from_tensor(real, static_shapes=True)
    for read in (fake.numpy, fake.tolist, fake.item):
        with pytest.raises(Exception, match='FakeTensor'):
            read()
    assert real.tolist() == [1., 2.]


def test_temporarily_unset_fake_restores_real_factories_and_outer_mode():
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    with FakeTensorMode():
        assert isinstance(torch.empty(2, device='cpu'), FakeTensor)
        with unset_fake_temporarily():
            value = torch.ones(2, device='cpu')
            assert not value._is_meta and value.tolist() == [1., 1.]
        assert isinstance(torch.empty(2, device='cpu'), FakeTensor)


def test_same_shape_storage_rebinding_is_not_stale_memo_success():
    real = torch.ones(2, device='cpu')
    replacement = torch.zeros(2, device='cpu')
    mode = FakeTensorMode()
    before = mode.from_tensor(real)
    real.set_(replacement)
    with pytest.raises(Exception, match='metadata mutation'):
        mode.from_tensor(real)
    assert before.untyped_storage().data_ptr() == 0


def test_registered_autograd_does_not_bypass_fake_grad_semantics():
    import uuid
    namespace = 'fake_grad_' + uuid.uuid4().hex
    library = torch.library.Library(namespace, 'DEF')
    library.define('f(Tensor x) -> Tensor')
    library.impl('f', lambda x: x + 1, 'CPU')
    op = getattr(getattr(torch.ops, namespace), 'f').default
    torch.library.register_fake(op, lambda x: torch.empty_like(x))
    torch.library.register_autograd(op, lambda ctx, grad: grad)
    mode = FakeTensorMode()
    fake = mode.from_tensor(torch.ones(2, device='cpu', requires_grad=True))
    with mode, pytest.raises(Exception, match='autograd wrapping'):
        op(fake)


def test_dynamic_fake_check_is_explicitly_unsupported():
    import uuid
    library = torch.library.Library('fake_dynamic_' + uuid.uuid4().hex, 'DEF')
    library.define('f(Tensor x) -> Tensor', tags=(torch.Tag.dynamic_output_shape,))
    library.impl('f', lambda x: x + 1, 'CPU')
    op = getattr(getattr(torch.ops, library.ns), 'f').default
    torch.library.register_fake(op, lambda x: x.new_empty((7,)))
    outcome = torch.library.opcheck(op, (torch.ones(2, device='cpu'),),
        test_utils=('test_faketensor',), raise_exception=False)['test_faketensor']
    assert isinstance(outcome, NotImplementedError)


def test_fake_owner_reenters_outside_mode_without_real_kernel():
    import uuid
    events = []
    library = torch.library.Library('fake_owner_' + uuid.uuid4().hex, 'DEF')
    library.define('f(Tensor x) -> Tensor')
    library.impl('f', lambda x: events.append('real') or (x + 1), 'CPU')
    op = getattr(getattr(torch.ops, library.ns), 'f').default
    torch.library.register_fake(op, lambda x: torch.empty_like(x))
    mode = FakeTensorMode()
    fake = mode.from_tensor(torch.ones(2, device='cpu'))
    for result in (op(fake), torch.add(fake, 1), fake + 1, fake * 2):
        assert isinstance(result, FakeTensor) and result.fake_mode is mode
        assert result._is_meta and str(result.device) == 'cpu'
    assert events == []
    with pytest.raises(Exception, match='reverse arithmetic'):
        2 + fake
