"""Native-derived static CPU fake parity. Run against Native Torch and compat.

Symbolic/dynamic and more permissive Native boundaries have separate evidence;
this file contains only contracts implemented by the bounded CPU provider.
"""
import uuid
import pytest
import torch

@pytest.fixture
def register():
    libraries = []
    def make(schema, real, fake=None, tags=()):
        lib = torch.library.Library('fake_contract_' + uuid.uuid4().hex, 'DEF')
        libraries.append(lib)
        lib.define('f' + schema, tags=tags)
        lib.impl('f', real, 'CPU')
        op = getattr(getattr(torch.ops, lib.ns), 'f').default
        if fake is not None:
            torch.library.register_fake(op, fake)
        return op
    return make

def sample():
    return torch.ones((2, 3), device='cpu')

def result(op, args):
    return torch.library.opcheck(op, args, test_utils=('test_faketensor',),
                                raise_exception=False)['test_faketensor']

def rejected(op, args, message):
    failure = result(op, args)
    assert isinstance(failure, Exception), repr(failure)
    assert message.lower() in str(failure).lower(), str(failure)


def test_real_and_registered_fake_both_execute(register):
    from torch._subclasses.fake_tensor import FakeTensor
    events = []
    def real(x):
        assert not isinstance(x, FakeTensor)
        events.append('real')
        return x + 1
    def fake(x):
        assert isinstance(x, FakeTensor)
        assert str(x.device) == 'cpu'
        events.append('fake')
        return torch.empty_like(x)
    op = register('(Tensor x) -> Tensor', real, fake)
    assert result(op, (sample(),)) == 'SUCCESS'
    assert sorted(events) == ['fake', 'real']


@pytest.mark.parametrize('case,message', [
    ('shape', 'shape'), ('dtype', 'dtype'), ('stride', 'stride'),
    ('device', 'device'), ('offset', 'offset'), ('requires_grad', 'requires_grad'),
])
def test_output_metadata_mismatch(register, case, message):
    real = lambda x: x + 1
    fake = lambda x: torch.empty_like(x)
    if case == 'shape': fake = lambda x: x.new_empty((3, 2))
    if case == 'dtype': fake = lambda x: torch.empty_like(x, dtype=torch.float64)
    if case == 'stride':
        fake = lambda x: torch.empty_strided(x.shape, (1, 2), dtype=x.dtype, device=x.device)
    if case == 'device':
        fake = lambda x: torch.empty(x.shape, dtype=x.dtype, device='meta')
    if case == 'offset': real = lambda x: torch.empty(7, device='cpu')[1:].view(2, 3)
    if case == 'requires_grad': real = lambda x: torch.ones_like(x, requires_grad=True)
    op = register('(Tensor x) -> Tensor', real, fake)
    rejected(op, (sample(),), message)


def test_input_storage_alias_mismatch(register):
    op = register('(Tensor(a) x) -> Tensor(a)', lambda x: x.view_as(x), lambda x: x.clone())
    rejected(op, (sample(),), 'outputs_alias_inputs')


def test_input_object_identity_mismatch(register):
    op = register('(Tensor(a) x) -> Tensor(a)', lambda x: x, lambda x: x.view_as(x))
    rejected(op, (sample(),), 'outputs_are_inputs')


def test_output_storage_alias_mismatch(register):
    def fake(x):
        y = x.clone()
        return y, y
    op = register('(Tensor x) -> (Tensor(a), Tensor(a))',
                  lambda x: (x.clone(), x.clone()), fake)
    rejected(op, (sample(),), 'outputs_alias_each_other')


def test_significant_strides_ignore_singleton_dimension(register):
    op = register('(Tensor x) -> Tensor', lambda x: x + 1,
                  lambda x: torch.empty_strided(x.shape, (99, 1), dtype=x.dtype, device=x.device))
    assert result(op, (torch.ones((1, 3), device='cpu'),)) == 'SUCCESS'


def test_real_mode_preserves_view_storage_and_identity():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    real = sample()
    view = real[:, 1:]
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(real, static_shapes=True)
        fake_view = mode.from_tensor(view, static_shapes=True)
        assert isinstance(fake, FakeTensor)
        assert str(fake.device) == 'cpu'
        assert str(fake.untyped_storage().device) == 'meta'
        assert fake.untyped_storage()._cdata == fake_view.untyped_storage()._cdata
        assert tuple(fake_view.shape) == (2, 2)
        assert tuple(fake_view.stride()) == (3, 1)
        assert fake_view.storage_offset() == 1
        assert mode.from_tensor(real, static_shapes=True) is fake


def test_missing_fake_for_tensor_return_is_rejected(register):
    op = register('(Tensor x) -> Tensor', lambda x: x + 1)
    failure = result(op, (sample(),))
    assert isinstance(failure, Exception), repr(failure)


def test_mutable_void_has_native_inferred_fake(register):
    from torch._subclasses.fake_tensor import FakeTensorMode
    calls = []
    def real(x):
        calls.append('real')
        x.add_(1)
    op = register('(Tensor(a!) x) -> ()', real)
    x = sample()
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(x, static_shapes=True)
        assert op(fake) is None
    assert calls == []  # No real computation under FakeTensorMode.
    assert result(op, (x,)) == 'SUCCESS'
    assert calls == ['real']
    assert x.tolist() == [[1., 1., 1.], [1., 1., 1.]]


def test_immutable_void_does_not_get_trivial_fake(register):
    op = register('(Tensor x) -> ()', lambda x: None)
    assert isinstance(result(op, (sample(),)), Exception)








def test_returned_input_metadata_mismatch(register):
    def real(x):
        x.transpose_(0, 1)
        return x
    op = register('(Tensor(a!) x) -> Tensor(a!)', real, lambda x: x)
    rejected(op, (sample(),), 'shape')




def test_data_dependent_concrete_size_is_rejected(register):
    op = register('(Tensor x) -> Tensor', lambda x: x + 1,
                  lambda x: x.new_empty((int(x[0, 0].item()),)))
    assert isinstance(result(op, (sample(),)), Exception)


@pytest.mark.parametrize('kind', ['void_scalar', 'void_tuple', 'tensor_list', 'tensor_tuple'])
@pytest.mark.parametrize('selector', ['test_faketensor', 'test_aot_dispatch_dynamic'])
def test_fake_return_schema_rejects_wrong_value_or_container(register, kind, selector):
    is_void = kind.startswith('void')
    def kernel(x):
        x.add_(1)
        return None if is_void else x + 2
    factories = {'void_scalar': lambda x: 1, 'void_tuple': lambda x: (),
                 'tensor_list': lambda x: [torch.empty_like(x)],
                 'tensor_tuple': lambda x: (torch.empty_like(x),)}
    op = register('(Tensor(a!) x) -> ' + ('()' if is_void else 'Tensor'),
                  kernel, factories[kind])
    original = sample()
    checked = torch.library.opcheck(op, (original,), test_utils=selector, raise_exception=False)
    assert isinstance(checked[selector], Exception), checked
    assert original.tolist() == [[1., 1., 1.], [1., 1., 1.]]


@pytest.mark.parametrize('kind', ['void_scalar', 'void_tuple', 'tensor_list', 'tensor_tuple'])
def test_direct_fake_dispatch_validates_return_schema(register, kind):
    from torch._subclasses.fake_tensor import FakeTensorMode
    is_void = kind.startswith('void')
    factories = {'void_scalar': lambda x: 1, 'void_tuple': lambda x: (),
                 'tensor_list': lambda x: [torch.empty_like(x)],
                 'tensor_tuple': lambda x: (torch.empty_like(x),)}
    calls = []
    def kernel(x): calls.append(1); return None if is_void else x + 1
    op = register('(Tensor(a!) x) -> ' + ('()' if is_void else 'Tensor'), kernel, factories[kind])
    mode = FakeTensorMode(); fake = mode.from_tensor(sample())
    with mode, pytest.raises((TypeError, RuntimeError)):
        op(fake)
    assert calls == []


@pytest.mark.parametrize('container', [tuple, list])
def test_multiple_fake_returns_use_schema_arity_not_container_identity(register, container):
    op = register('(Tensor x) -> (Tensor, Tensor)',
                  lambda x: container((x + 1, x + 2)),
                  lambda x: container((torch.empty_like(x), torch.empty_like(x))))
    assert result(op, (sample(),)) == 'SUCCESS'


def test_scalar_fake_metadata_does_not_compare_data_values(register):
    op = register('(Tensor x) -> int', lambda x: 1, lambda x: 2)
    assert result(op, (sample(),)) == 'SUCCESS'
