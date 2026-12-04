import operator
import uuid
import pytest
import torch
from jittor.compat.torch.aot_inference import compile_operator, _Capture


@pytest.fixture
def make_op():
    libraries = []
    def make(schema='(Tensor(a!) x, float scale=2.) -> ()', kernel=None, fake=None):
        library = torch.library.Library('aot_bounds_' + uuid.uuid4().hex, 'DEF')
        libraries.append(library); library.define('f' + schema)
        if kernel is None:
            def kernel(x, scale=2.): x.mul_(scale)
        library.impl('f', kernel, 'CPU')
        op = getattr(getattr(torch.ops, library.ns), 'f').default
        if fake is not None: torch.library.register_fake(op, fake)
        return op
    return make


def aot(op, args, **options):
    return torch.library.opcheck(op, args, test_utils='test_aot_dispatch_dynamic', **options)


def test_runtime_never_reenters_capture_and_holds_no_example_tensor(make_op, monkeypatch):
    import weakref, gc
    op = make_op(); x = torch.ones(2)
    ref = weakref.ref(x)
    compiled = compile_operator(op, (x,))
    del x; gc.collect(); assert ref() is None
    def refuse(*args, **kwargs): raise AssertionError('capture re-entered')
    monkeypatch.setattr(_Capture, '__torch_dispatch__', refuse)
    code = compiled.graph_module.code
    for n in (3, 8):
        y = torch.arange(n, dtype=torch.float32)
        expected = y * 2; expected.data_ptr()
        assert compiled(y) is None
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        assert compiled.graph_module.code == code and compiled.capture_count == 1


@pytest.mark.parametrize('kind', ['rank', 'dtype', 'scalar', 'alias', 'grad', 'meta', 'empty', 'schema'])
def test_runtime_guard_refuses_before_kernel(make_op, kind):
    calls = []
    def kernel(x, y, scale=2.): calls.append(1); x.mul_(scale)
    op = make_op('(Tensor(a!) x, Tensor y, float scale=2.) -> ()', kernel)
    x, y = torch.ones(2), torch.ones(2)
    compiled = compile_operator(op, (x, y))
    scale = 2.
    if kind == 'rank': x = torch.ones(1, 2)
    elif kind == 'dtype': x = x.to(torch.float16)
    elif kind == 'scalar': scale = 3.
    elif kind == 'alias': y = x.view(-1)
    elif kind == 'grad': x.requires_grad_(True)
    elif kind == 'meta': x = torch.empty(2, device='meta')
    elif kind == 'empty': x = torch.empty(0)
    elif kind == 'schema': op._schema = str(op._schema).replace('scale=2.', 'scale=3.')
    with pytest.raises((RuntimeError, NotImplementedError)):
        compiled(x, y, scale)
    assert calls == []


def test_static_shape_guard_and_dynamic_dimension_bindings(make_op):
    op = make_op()
    compiled = compile_operator(op, (torch.ones(2, 3),), dynamic=False)
    assert compiled.symbolic_dimensions == {}
    with pytest.raises(RuntimeError, match='static shape'):
        compiled(torch.ones(5, 3))
    dynamic = compile_operator(op, (torch.ones(2, 3),), dynamic=True)
    assert dynamic.symbolic_dimensions == {'x': ('x_d0', 'x_d1')}
    x = torch.ones(5, 7); dynamic(x); assert x.tolist() == [[2.] * 7] * 5


@pytest.mark.parametrize('fake', ['missing', 'wrong_shape', 'wrong_dtype'])
def test_aot_alone_validates_fake_metadata(make_op, fake):
    def kernel(x): x.add_(1); return x + 2
    fake_impl = None
    if fake == 'wrong_shape': fake_impl = lambda x: torch.empty(7, dtype=x.dtype, device=x.device)
    if fake == 'wrong_dtype': fake_impl = lambda x: torch.empty_like(x, dtype=torch.float16)
    op = make_op('(Tensor(a!) x) -> Tensor', kernel, fake_impl)
    result = aot(op, (torch.ones(2),), raise_exception=False)
    assert isinstance(result['test_aot_dispatch_dynamic'], Exception)


def test_tensor_return_and_mutation_compare(make_op):
    def kernel(x): x.add_(1); return x * 3
    op = make_op('(Tensor(a!) x) -> Tensor', kernel, lambda x: torch.empty_like(x))
    x = torch.ones(3)
    assert aot(op, (x,)) == {'test_aot_dispatch_dynamic': 'SUCCESS'}
    assert x.tolist() == [1., 1., 1.]


@pytest.mark.parametrize('failure', ['skip_commit', 'baked_data', 'raise_graph'])
def test_void_check_cannot_pass_broken_graph_or_mutation_commit(make_op, monkeypatch, failure):
    from jittor.compat.torch import aot_opcheck
    real = aot_opcheck.compile_operator
    def corrupt(*args, **kwargs):
        compiled = real(*args, **kwargs)
        if failure == 'skip_commit': return lambda *a, **k: None
        graph = compiled.graph_module.graph
        custom = next(n for n in graph.nodes if n.op == 'call_function' and n.target.__name__ == '_custom')
        if failure == 'baked_data':
            def bad(op, names, values): return None, torch.zeros_like(values[0])
        else:
            def bad(op, names, values): raise RuntimeError('real graph failure')
        custom.target = bad; compiled.graph_module.recompile()
        return compiled
    monkeypatch.setattr(aot_opcheck, 'compile_operator', corrupt)
    x = torch.tensor([3., 5.]); op = make_op()
    result = aot(op, (x,), raise_exception=False)
    assert isinstance(result['test_aot_dispatch_dynamic'], Exception)
    assert x.tolist() == [3., 5.]


def test_training_aot_and_external_aliases_are_not_silently_eager(make_op):
    op = make_op()
    for x in (torch.ones(2, requires_grad=True), torch.ones(2, device='meta')):
        result = aot(op, (x,), raise_exception=False)
        assert isinstance(result['test_aot_dispatch_dynamic'], NotImplementedError)


@pytest.mark.parametrize('kind', ['function', 'method', 'module'])
def test_fx_keyword_only_call_codegen(kind):
    graph = torch.fx.Graph(); x = graph.placeholder('x')
    if kind == 'function': result = graph.call_function(torch.add, (), {'input': x, 'other': 2})
    elif kind == 'method': result = graph.call_method('add', (x,), {'other': 2})
    else:
        class Child(torch.nn.Module):
            def forward(self, *, value): return value + 2
        result = graph.call_module('child', (), {'value': x})
    graph.output(result)
    module = torch.fx.GraphModule({'child': Child()} if kind == 'module' else {}, graph)
    assert module(torch.ones(2)).tolist() == [3., 3.]

@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('fused', [False, True])
def test_rmsnorm_schema_real_default_opcheck_consumer(make_op, dtype, fused):
    def kernel(out, x, weight, eps):
        if fused:
            x.add_(out)
        z = x.float()
        z = z * torch.rsqrt((z * z).mean(-1, keepdim=True) + eps)
        if weight is not None: z = z * weight.float()
        out.copy_(z.to(dtype))
    schema = '(Tensor(a!) out, Tensor' + ('(b!)' if fused else '') + ' x, Tensor? weight, float eps) -> ()'
    op = make_op(schema, kernel)
    backing = torch.arange(18, dtype=torch.float32).reshape(3, 6).to(dtype)
    out = (backing + 1)[:, :4]; x = (backing + 2)[:, :4]
    old_out, old_x = out.clone(), x.clone(); old_out.data_ptr(); old_x.data_ptr()
    result = torch.library.opcheck(op, (out, x, None, 1e-5))
    assert result == {name: 'SUCCESS' for name in ('test_schema', 'test_autograd_registration',
                                                  'test_faketensor', 'test_aot_dispatch_dynamic')}
    torch.testing.assert_close(out, old_out, rtol=0, atol=0)
    torch.testing.assert_close(x, old_x, rtol=0, atol=0)


def test_schema_names_do_not_replace_positional_kernel_names(make_op):
    calls = []
    def kernel(x, factor=2., *, bias=1.):
        calls.append((factor, bias)); x.mul_(factor); x.add_(bias)
    op = make_op('(Tensor(a!) input, float scale=2., *, float bias=1.) -> ()', kernel)
    x = torch.tensor([3., 5.])
    compiled = compile_operator(op, (x,), {'bias': 3.})
    assert calls == []
    compiled(x, bias=3.)
    assert calls == [(2., 3.)] and x.tolist() == [9., 13.]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('padded', [False, True])
def test_commit_materializes_all_lazy_updates_and_return(make_op, dtype, padded):
    import jittor as jt
    calls = []
    def kernel(x, residual):
        calls.append(1)
        total = x + residual
        normalized = (total.float() * jt.rsqrt((total.float() ** 2).mean(-1, keepdims=True) + 1e-6)).cast(x.dtype)
        result = total.float() + 7
        x.assign(normalized); residual.assign(total)
        return result
    op = make_op('(Tensor(a!) x, Tensor(b!) residual) -> Tensor', kernel)
    base = torch.arange(112 if padded else 56, dtype=torch.float32).reshape(7, 16 if padded else 8)
    x = (base / 100 + 1).to(dtype)[:, :8]
    residual = (base / 200 + 2).to(dtype)[:, :8]
    expected = (x + residual).float().tolist()
    compiled = compile_operator(op, (x, residual))
    result = compiled(x, residual)
    assert calls == [1]
    assert residual.float().tolist() == expected
    assert result.tolist() == [[value + 7 for value in row] for row in expected]
    torch.library.register_fake(op, lambda x, residual: torch.empty(x.shape, dtype=torch.float32, device=x.device))
    assert aot(op, (x, residual)) == {'test_aot_dispatch_dynamic': 'SUCCESS'}


def test_schema_keyword_only_argument_rejects_positional_rebinding(make_op):
    calls = []
    def kernel(x, *, bias): calls.append(1); x.add_(bias)
    op = make_op('(Tensor(a!) input, *, float bias) -> ()', kernel)
    with pytest.raises(TypeError):
        compile_operator(op, (torch.ones(2), 3.))
    assert calls == []


def test_compiled_view_commit_updates_existing_sibling_and_preserves_padding(make_op):
    def kernel(x, residual): x.add_(residual); residual.mul_(2)
    op = make_op('(Tensor(a!) x, Tensor(b!) residual) -> ()', kernel)
    parent = torch.arange(18, dtype=torch.float16).reshape(3, 6)
    other = torch.full((3, 6), 2., dtype=torch.float16)
    x, sibling, residual = parent[:, :4], parent[:, :4], other[:, :4]
    before = (parent.tolist(), other.tolist())
    pointers = (x.data_ptr(), sibling.data_ptr(), residual.data_ptr())
    strides = (tuple(x.stride()), tuple(sibling.stride()), tuple(residual.stride()))
    compiled = compile_operator(op, (x, residual)); compiled(x, residual)
    expected = [[value + 2 for value in row[:4]] for row in before[0]]
    assert x.tolist() == sibling.tolist() == expected
    assert parent.tolist() == [head + row[4:] for head, row in zip(expected, before[0])]
    assert other.tolist() == [[4.] * 4 + row[4:] for row in before[1]]
    assert pointers == (x.data_ptr(), sibling.data_ptr(), residual.data_ptr())
    assert strides == (tuple(x.stride()), tuple(sibling.stride()), tuple(residual.stride()))
