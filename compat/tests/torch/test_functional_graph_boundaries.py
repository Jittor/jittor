"""Reject uncaptured effects; verify actual functional graph execution."""
import operator
import pytest
import torch
from jittor.compat.torch.functionalization import functionalize_graph


def simple():
    def fn(x):
        x.add_(2)
        return x
    return functionalize_graph(torch.fx.symbolic_trace(fn))


def test_no_inplace_called_and_no_reexecution_of_python(monkeypatch):
    calls = []
    def fn(x):
        calls.append(1)
        x[:, 1:].add_(2)
        x.mul_(3)
        return x
    program = functionalize_graph(torch.fx.symbolic_trace(fn))
    assert calls == [1]
    def refuse(*args, **kwargs):
        raise AssertionError('an original in-place method executed')
    for name in ('add_', 'mul_', 'copy_', '__setitem__'):
        monkeypatch.setattr(torch.Tensor, name, refuse)
    for rows in (2, 7):
        x = torch.ones(rows, 4)
        version = x._version
        result, (update,) = program(x)
        assert x._version == version
        torch.testing.assert_close(x, torch.ones(rows, 4), atol=0, rtol=0)
        torch.testing.assert_close(result[:, :1], torch.ones(rows, 1) * 3, atol=0, rtol=0)
        torch.testing.assert_close(update[:, 1:], torch.ones(rows, 3) * 9, atol=0, rtol=0)
    assert calls == [1]


@pytest.mark.parametrize('kind', ['resize_', 'detach', 'as_strided', 'random_'])
def test_unknown_or_metadata_method_is_rejected(kind):
    graph = torch.fx.Graph(); x = graph.placeholder('x')
    result = graph.call_method(kind, (x,)); graph.output(result)
    with pytest.raises(NotImplementedError, match='unsupported'):
        functionalize_graph(torch.fx.GraphModule({}, graph))


def test_undeclared_python_effect_and_out_argument_rejected():
    for target, kwargs in ((lambda x: x, {}), (torch.add, {'out': 1})):
        graph = torch.fx.Graph(); x = graph.placeholder('x')
        value = graph.call_function(target, (x, 1), kwargs); graph.output(value)
        with pytest.raises(NotImplementedError):
            functionalize_graph(torch.fx.GraphModule({}, graph))


@pytest.mark.parametrize('kind', ['meta', 'grad', 'empty', 'subclass'])
def test_invalid_storage_refused_before_execution(kind):
    if kind == 'meta': x = torch.empty(2, device='meta')
    elif kind == 'grad': x = torch.ones(2, requires_grad=True)
    elif kind == 'empty': x = torch.empty(0)
    else:
        class Child(torch.Tensor): pass
        x = torch.Tensor._make_subclass(Child, torch.ones(2), False)
    with pytest.raises(NotImplementedError):
        simple()(x)


def test_external_input_aliases_rejected_even_after_dce():
    def fn(x, y):
        x.add_(1)
        return y + 1
    program = functionalize_graph(torch.fx.symbolic_trace(fn))
    program.graph.eliminate_dead_code(); program.recompile()
    x = torch.ones(3)
    with pytest.raises(NotImplementedError, match='aliased external'):
        program(x, x.view(-1))
    assert x.tolist() == [1., 1., 1.]


@pytest.mark.parametrize('key', [slice(None, None, 2), [0, 1], None])
def test_unsupported_index_rejected_at_lowering(key):
    graph = torch.fx.Graph(); x = graph.placeholder('x')
    view = graph.call_function(operator.getitem, (x, key))
    graph.call_method('add_', (view, 1)); graph.output(x)
    with pytest.raises(NotImplementedError, match='basic unit-step'):
        functionalize_graph(torch.fx.GraphModule({}, graph))


def test_noncontiguous_reshape_refused_without_input_changes():
    def fn(x):
        x.reshape(-1).add_(2)
        return x
    x = torch.ones(2, 3).transpose(0, 1)
    with pytest.raises(NotImplementedError, match='contiguous'):
        functionalize_graph(torch.fx.symbolic_trace(fn))(x)
    assert x.tolist() == [[1., 1.], [1., 1.], [1., 1.]]


@pytest.mark.parametrize('other', [torch.tensor([1., 2.]), torch.ones(2, 3)])
def test_mutation_shape_or_dtype_mismatch_does_not_commit(other):
    def fn(x, y):
        x.add_(y)
        return x
    x = torch.ones(2, dtype=torch.int64)
    with pytest.raises(RuntimeError):
        functionalize_graph(torch.fx.symbolic_trace(fn))(x, other)
    assert x.tolist() == [1, 1]


def test_placeholder_defaults_rejected_and_type_metadata_retained():
    graph = torch.fx.Graph(); x = graph.placeholder('x', type_expr=torch.Tensor)
    scale = graph.placeholder('scale', default_value=2.)
    graph.call_method('mul_', (x, scale)); graph.output(x)
    with pytest.raises(NotImplementedError, match='placeholder defaults'):
        functionalize_graph(torch.fx.GraphModule({}, graph))
    scale.meta['default_value'] = None
    transformed = functionalize_graph(torch.fx.GraphModule({}, graph))
    first = next(iter(transformed.graph.nodes))
    assert first.type is torch.Tensor and first.meta == x.meta
    original = torch.ones(2)
    output, updated = transformed(original, 3.)
    assert output.tolist() == [3., 3.] and updated[0].tolist() == [3., 3.]
    assert original.tolist() == [1., 1.]
