"""Native inference AOT versus real CPU dispatcher/FX/HOP/mutation commit."""
import uuid
import pytest
import torch

IS_COMPAT = hasattr(torch.Tensor, '_frontend_backend')


@pytest.fixture
def register():
    owners = []
    def make(schema, kernel):
        lib = torch.library.Library('aot_inference_' + uuid.uuid4().hex, 'DEF')
        owners.append(lib); lib.define('f' + schema); lib.impl('f', kernel, 'CPU')
        op = getattr(getattr(torch.ops, lib.ns), 'f').default
        torch.library.register_fake(op, lambda *args, **kwargs: None)
        return op
    return make


def compile_op(op, examples):
    if IS_COMPAT:
        from jittor.compat.torch.aot_inference import compile_operator
        compiled = compile_operator(op, examples, dynamic=True)
        assert compiled.capture_count == 1
        return compiled, lambda: compiled.graph_module.code
    from functorch.compile import compiled_function
    graphs = []
    def compiler(graph, inputs):
        graphs.append(graph)
        return graph.forward
    compiled = compiled_function(op, compiler, compiler, dynamic=True, keep_inference_input_mutations=True)
    def code():
        assert len(graphs) == 1
        return graphs[0].code
    return compiled, code


def make_inputs(rows, hidden, dtype, with_weight, padded):
    backing = torch.arange(rows * (hidden + padded), dtype=torch.float32).reshape(rows, hidden + padded)
    x = (backing / 17 + 1).to(dtype)[:, :hidden]
    residual = (backing / 23 + 2).to(dtype)[:, :hidden]
    weight = torch.arange(1, hidden + 1, dtype=dtype) if with_weight else None
    return x, residual, weight, 1e-5


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('with_weight', [False, True])
@pytest.mark.parametrize('padded', [0, 2])
def test_dynamic_fused_norm_captures_once_commits_real_views(register, dtype, with_weight, padded):
    calls = []
    def kernel(x, residual, weight, eps):
        calls.append(1)
        residual.add_(x)
        z = residual.float()
        z = z * torch.rsqrt((z * z).mean(-1, keepdim=True) + eps)
        if weight is not None:
            z = z * weight.float()
        x.copy_(z.to(dtype=x.dtype))
    op = register('(Tensor(a!) x, Tensor(b!) residual, Tensor? weight, float eps) -> ()', kernel)
    compiled, code = compile_op(op, make_inputs(2, 4, dtype, with_weight, padded))
    if IS_COMPAT:
        assert calls == []  # capture did not execute the real kernel
    first_code = None
    for rows, hidden in ((2, 4), (5, 7), (3, 4)):
        args = make_inputs(rows, hidden, dtype, with_weight, padded)
        x, residual, weight, eps = args
        reference = tuple(value.clone() if isinstance(value, torch.Tensor) else value for value in args)
        op(*reference)
        expected, expected_residual = reference[:2]
        expected.data_ptr(); expected_residual.data_ptr()
        pointers = (x.data_ptr(), residual.data_ptr())
        before_calls = len(calls)
        assert compiled(*args) is None
        assert len(calls) == before_calls + 1
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
        torch.testing.assert_close(residual, expected_residual, rtol=0, atol=0)
        assert (x.data_ptr(), residual.data_ptr()) == pointers
        current_code = code()
        if first_code is None: first_code = current_code
        assert current_code == first_code
    assert calls == [1] * 6


def test_out_mutation_preserves_readonly_and_actual_owner(register):
    calls = []
    def kernel(out, x, weight):
        calls.append(x)
        out.copy_(x * weight)
    op = register('(Tensor(a!) out, Tensor x, Tensor weight) -> ()', kernel)
    out, x, weight = torch.zeros(2, 3), torch.ones(2, 3), torch.arange(1, 4, dtype=torch.float32)
    compiled, code = compile_op(op, (out, x, weight))
    assert compiled(out, x, weight) is None
    torch.testing.assert_close(out, x * weight, rtol=0, atol=0)
    torch.testing.assert_close(x, torch.ones(2, 3), rtol=0, atol=0)
    assert calls == [x]
    assert code()


def test_dense_mutable_norm_has_no_artificial_clone_view(register):
    # Same seeded low-precision residual consumer as a real RMSNorm caller.
    # The kernel remains opaque; lowering must not add an avoidable storage
    # view that changes native assign into write-through-view execution.
    torch.manual_seed(0)
    weight = torch.ones(768, dtype=torch.float16).normal_(mean=1.0, std=0.1)
    x = torch.randn(83, 768, dtype=torch.float16)
    x *= 1 / 1536
    residual = x.new_empty_strided(x.size(), x.stride()).normal_(std=1 / 1536)

    def kernel(x, residual, weight, eps):
        if IS_COMPAT:
            import jittor as jt
            normalized, carried = jt.nn.fused_add_rms_norm(x, residual, weight, eps)
            x.assign(normalized)
            residual.assign(carried)
        else:
            carried = x + residual
            value = carried.float()
            normalized = (value * torch.rsqrt((value * value).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight
            x.copy_(normalized)
            residual.copy_(carried)

    op = register('(Tensor(a!) x, Tensor(b!) residual, Tensor weight, float eps) -> ()', kernel)
    args = (x, residual, weight, 1e-6)
    # Use independent dense allocations, as opcheck's eager input copier does.
    # A clone that is itself a view would exercise the same erroneous path on
    # both sides and hide the lowering-induced difference.
    expected = tuple(torch.empty(tuple(value.shape), dtype=value.dtype, device=value.device).copy_(value)
                     if isinstance(value, torch.Tensor) else value for value in args)
    op(*expected)
    if IS_COMPAT:
        import jittor as jt
        # Observe the complete eager mutation together, exactly as opcheck.
        # Sequential scalar/pointer readback changes the lazy execution graph.
        jt.sync(list(expected[:3]), False, False)
    else:
        expected[0].data_ptr()
        expected[1].data_ptr()
    compiled, code = compile_op(op, args)
    assert compiled(*args) is None
    torch.testing.assert_close(x, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(residual, expected[1], rtol=0, atol=0)
    assert code()
