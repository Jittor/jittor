"""Real graph mutation lowering compared with Native functional dispatch."""
import operator
import uuid
import pytest
import torch

IS_COMPAT = hasattr(torch.Tensor, '_frontend_backend')


def lower(module, indices):
    if IS_COMPAT:
        from jittor.compat.torch.functionalization import functionalize_graph
        result = functionalize_graph(module)
        assert result.mutated_input_indices == indices
        assert all(n.op != 'call_method' or not str(n.target).endswith('_') for n in result.graph.nodes)
        return result
    from torch._subclasses.functional_tensor import dispatch_functionalize
    def function(*args):
        outputs = module(*args)
        return outputs, tuple(args[index] for index in indices)
    return dispatch_functionalize(function)


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def aliases(x, y):
    return x.data_ptr() - x.storage_offset() * x.element_size() == y.data_ptr() - y.storage_offset() * y.element_size()


@pytest.mark.parametrize('size', [2, 5, 9])
def test_root_updates_preserve_old_reads_and_output_views(size):
    def fn(x):
        old = x + 1
        view = x.view(-1)
        x.add_(2)
        view.mul_(3)
        return old, x, view
    x = torch.arange(size * 3, dtype=torch.float32).reshape(size, 3)
    before = x.clone()
    program = lower(torch.fx.symbolic_trace(fn), (0,))
    (old, output, view), (update,) = program(x)
    exact(x, before)
    exact(old, before + 1)
    exact(output, (before + 2) * 3)
    exact(update, output)
    exact(view, output.reshape(-1))
    assert aliases(output, view) and aliases(output, update)
    assert not aliases(output, x)


@pytest.mark.parametrize('transpose', [False, True])
def test_nested_view_writeback_and_siblings(transpose):
    def fn(x):
        left = x[:, :2]
        right = x[:, 1:]
        left.add_(4)
        if transpose:
            right = right.transpose(0, 1)
        right.mul_(2)
        return x, left, right
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    before = x.clone()
    expected = before.clone()
    expected[:, :2].add_(4)
    expected[:, 1:].mul_(2)
    (output, left, right), (update,) = lower(torch.fx.symbolic_trace(fn), (0,))(x)
    exact(x, before)
    exact(output, expected)
    exact(update, expected)
    exact(left, expected[:, :2])
    exact(right, expected[:, 1:].transpose(0, 1) if transpose else expected[:, 1:])
    assert aliases(output, left) and aliases(output, right)


def test_copy_and_zero_are_values_without_input_writes():
    def fn(x, y):
        before = x + 1
        x.copy_(y)
        view = x[:, 1:]
        view.zero_()
        return x, before
    x = torch.ones(2, 3)
    y = torch.arange(3, dtype=torch.float32)
    (out, before), (update,) = lower(torch.fx.symbolic_trace(fn), (0,))(x, y)
    exact(x, torch.ones(2, 3))
    exact(y, torch.arange(3, dtype=torch.float32))
    exact(out, torch.zeros(2, 3))
    exact(update, out)
    exact(before, torch.ones(2, 3) * 2)


def test_fused_mutable_custom_op_in_real_graph():
    calls = []
    lib = torch.library.Library('functional_graph_' + uuid.uuid4().hex, 'DEF')
    lib.define('f(Tensor(a!) x, Tensor weight, Tensor(b!) residual) -> ()')
    def kernel(x, weight, residual):
        calls.append(1)
        residual.add_(x)
        x.copy_(residual * weight)
    lib.impl('f', kernel, 'CPU')
    op = getattr(getattr(torch.ops, lib.ns), 'f').default
    graph = torch.fx.Graph()
    x = graph.placeholder('x'); weight = graph.placeholder('weight'); residual = graph.placeholder('residual')
    old = graph.call_function(operator.add, (x, 1))
    graph.call_function(op, (x, weight, residual))
    view = graph.call_method('view', (x, -1))
    graph.output((old, x, view, residual))
    x, weight, residual = torch.tensor([1., 2.]), torch.tensor([2., 3.]), torch.tensor([3., 4.])
    (old, out, view, res), updates = lower(torch.fx.GraphModule({}, graph), (0, 2))(x, weight, residual)
    assert calls == [1]
    exact(x, torch.tensor([1., 2.])); exact(residual, torch.tensor([3., 4.]))
    exact(old, torch.tensor([2., 3.])); exact(out, torch.tensor([8., 18.])); exact(res, torch.tensor([4., 6.]))
    exact(updates[0], out); exact(updates[1], res)
    assert aliases(out, view) and not aliases(x, out)
