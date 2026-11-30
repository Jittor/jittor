"""Registration checks detect broken kernels, using the same samples on Torch.

Run under native Torch to establish the behavioral oracle; under the shim these
exercise the real CPU Var/storage implementation, not mocked tensor objects.
"""
import uuid

import pytest
import torch


@pytest.fixture
def make_op():
    libraries = []

    def create(schema, implementation, key="CPU"):
        namespace = "opcheck_contract_" + uuid.uuid4().hex
        library = torch.library.Library(namespace, "DEF")
        libraries.append(library)
        library.define(schema)
        library.impl("f", implementation, key)
        return getattr(torch.ops, namespace).f.default

    return create


def check(op, args, name="test_schema", **kwargs):
    return torch.library.opcheck(op, args, test_utils=(name,), **kwargs)


def test_schema_executes_and_preserves_caller_input(make_op):
    calls = []

    def kernel(x):
        calls.append(True)
        x.add_(2)

    op = make_op("f(Tensor(a!) x) -> ()", kernel)
    x = torch.tensor([1., 2.], device="cpu")
    assert check(op, (x,)) == {"test_schema": "SUCCESS"}
    assert calls
    torch.testing.assert_close(x, torch.tensor([1., 2.], device="cpu"))


def test_schema_detects_undeclared_mutation(make_op):
    def kernel(x):
        x.add_(1)
        return x.clone()

    op = make_op("f(Tensor x) -> Tensor", kernel)
    with pytest.raises(Exception, match="not defined as mutable"):
        check(op, (torch.tensor([1., 2.], device="cpu"),))


def test_schema_does_not_require_conservatively_declared_mutation(make_op):
    op = make_op("f(Tensor(a!) x) -> ()", lambda x: None)
    assert check(op, (torch.ones(2, device="cpu"),)) == {"test_schema": "SUCCESS"}


def test_schema_detects_input_alias(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x.detach())
    with pytest.raises(Exception, match="alias"):
        check(op, (torch.ones(3, device="cpu"),))


def test_schema_detects_output_alias(make_op):
    def kernel(x):
        result = x + 1
        return result, result.detach()

    op = make_op("f(Tensor x) -> (Tensor, Tensor)", kernel)
    with pytest.raises(Exception, match="alias"):
        check(op, (torch.ones(3, device="cpu"),))


def test_schema_allows_declared_alias(make_op):
    op = make_op("f(Tensor(a) x) -> Tensor(a)", lambda x: x.detach())
    assert check(op, (torch.ones(3, device="cpu"),)) == {"test_schema": "SUCCESS"}


def test_schema_rejects_direct_immutable_input_return(make_op):
    op = make_op("f(Tensor(a) x) -> Tensor(a)", lambda x: x)
    with pytest.raises(Exception, match="directly return"):
        check(op, (torch.ones(3, device="cpu"),))


def test_schema_preserves_strided_samples(make_op):
    seen = []

    def kernel(out, x, weight, epsilon):
        seen.append(tuple(x.stride()))
        out.copy_(x + epsilon)

    op = make_op("f(Tensor(a!) out, Tensor x, Tensor? weight, float epsilon) -> ()", kernel)
    x = torch.ones((2, 6), device="cpu")[:, :3]
    assert tuple(x.stride()) == (6, 1)
    out = torch.zeros((2, 3), device="cpu")
    assert check(op, (out, x, None, 0.5)) == {"test_schema": "SUCCESS"}
    assert seen and all(stride == (6, 1) for stride in seen)
    torch.testing.assert_close(out, torch.zeros_like(out))


def test_schema_binds_kwargs_and_defaults(make_op):
    op = make_op("f(Tensor x, *, float scale=2.) -> Tensor", lambda x, scale=2.: x * scale)
    assert torch.library.opcheck(op, (torch.ones(2, device="cpu"),), {"scale": 3.},
                                 test_utils="test_schema") == {"test_schema": "SUCCESS"}


def test_autograd_no_grad_input_is_native_inapplicable_case(make_op):
    def kernel(x):
        raise AssertionError("no-grad registration check must not execute kernel")

    op = make_op("f(Tensor x) -> Tensor", kernel)
    assert check(op, (torch.ones(2, device="cpu"),), "test_autograd_registration") == {
        "test_autograd_registration": "SUCCESS"}


def test_autograd_rejects_differentiable_backend_kernel(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x * 2)
    x = torch.ones(2, device="cpu", requires_grad=True)
    with pytest.raises(Exception, match="autograd"):
        check(op, (x,), "test_autograd_registration")


def test_autograd_accepts_explicit_registration(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x * 2)
    torch.library.register_autograd(op, lambda ctx, grad: grad * 2)
    assert check(op, (torch.ones(2, device="cpu", requires_grad=True),),
                 "test_autograd_registration") == {"test_autograd_registration": "SUCCESS"}


def test_autograd_accepts_composite_implicit_registration(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x * 2, "CompositeImplicitAutograd")
    assert check(op, (torch.ones(2, device="cpu", requires_grad=True),),
                 "test_autograd_registration") == {"test_autograd_registration": "SUCCESS"}


def test_autograd_accepts_nondifferentiable_backend_result(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x.detach().clone())
    assert check(op, (torch.ones(2, device="cpu", requires_grad=True),),
                 "test_autograd_registration") == {"test_autograd_registration": "SUCCESS"}


def test_errors_are_returned_not_forged_as_success(make_op):
    def kernel(x):
        x.add_(1)
        return x.clone()

    op = make_op("f(Tensor x) -> Tensor", kernel)
    results = check(op, (torch.ones(2, device="cpu"),), raise_exception=False)
    assert isinstance(results["test_schema"], Exception)


def test_invalid_check_name_is_an_error(make_op):
    op = make_op("f(Tensor x) -> Tensor", lambda x: x + 1)
    with pytest.raises(ValueError, match="test_utils"):
        torch.library.opcheck(op, (torch.ones(2, device="cpu"),), test_utils="invented")


def test_unsupported_aot_does_not_inherit_fake_success(make_op):
    # This bounded-implementation contract is specific to the shim.
    if not hasattr(torch, "__jittor_compat__") and not hasattr(torch.Tensor, "_storage_address"):
        pytest.skip("native Torch implements FakeTensor/AOT checks")
    op = make_op("f(Tensor x) -> Tensor", lambda x: x + 1)
    torch.library.register_fake(op, lambda x: torch.empty_like(x))
    results = torch.library.opcheck(op, (torch.ones(2, device="cpu"),),
                                  test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
                                  raise_exception=False)
    assert results["test_faketensor"] == "SUCCESS"
    assert isinstance(results["test_aot_dispatch_dynamic"], NotImplementedError)
    with pytest.raises(Exception, match="test_aot_dispatch_dynamic"):
        torch.library.opcheck(op, (torch.ones(2, device="cpu"),))


def test_schema_detects_storage_replacement_with_equal_values(make_op):
    def kernel(x):
        x.set_(torch.ones_like(x))

    op = make_op("f(Tensor x) -> ()", kernel)
    with pytest.raises(Exception, match="not defined as mutable"):
        check(op, (torch.ones(3, device="cpu"),))


@pytest.mark.parametrize("sample", ["empty", "aliased"])
def test_unimplemented_storage_samples_are_not_success(make_op, sample):
    if not hasattr(torch.Tensor, "_storage_address"):
        pytest.skip("bounded shim storage-copy contract")
    op = make_op("f(Tensor x, Tensor y) -> Tensor", lambda x, y: x + y)
    if sample == "empty":
        x, y = torch.empty(0, device="cpu"), torch.empty(0, device="cpu")
    else:
        x = torch.ones(3, device="cpu")
        y = x.detach()
    results = check(op, (x, y), raise_exception=False)
    assert isinstance(results["test_schema"], NotImplementedError)


def test_custom_op_definition_infers_executable_schema():
    namespace = "opcheck_definition_" + uuid.uuid4().hex

    @torch.library.custom_op(namespace + "::f", mutates_args=())
    def f(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    assert check(f, (torch.ones(3, device="cpu"),)) == {"test_schema": "SUCCESS"}


def test_custom_op_definition_detects_wrong_mutability():
    namespace = "opcheck_definition_" + uuid.uuid4().hex

    @torch.library.custom_op(namespace + "::f", mutates_args=())
    def f(x: torch.Tensor) -> torch.Tensor:
        x.add_(1)
        return x.clone()

    with pytest.raises(Exception, match="not defined as mutable"):
        check(f, (torch.ones(3, device="cpu"),))


def test_legacy_unannotated_custom_op_has_no_fabricated_schema():
    if not hasattr(torch.Tensor, "_storage_address"):
        pytest.skip("native Torch requires custom-op annotations")
    namespace = "opcheck_legacy_" + uuid.uuid4().hex

    @torch.library.custom_op(namespace + "::f", mutates_args=())
    def f(x):
        return x + 1

    x = torch.ones(3, device="cpu")
    torch.testing.assert_close(f(x), x + 1)
    result = check(f, (x,), raise_exception=False)
    assert isinstance(result["test_schema"], NotImplementedError)


def test_explicit_custom_op_schema_agrees_with_mutates_args():
    namespace = "opcheck_explicit_" + uuid.uuid4().hex

    @torch.library.custom_op(namespace + "::f", mutates_args=("x",),
                             schema="(Tensor(a!) x) -> ()")
    def f(x):
        x.add_(1)

    assert check(f, (torch.ones(2, device="cpu"),)) == {"test_schema": "SUCCESS"}


def test_explicit_custom_op_schema_rejects_inconsistent_mutates_args():
    namespace = "opcheck_explicit_" + uuid.uuid4().hex
    with pytest.raises(ValueError, match="mutates_args"):
        torch.library.custom_op(namespace + "::f", lambda x: None, mutates_args=(),
                                schema="(Tensor(a!) x) -> ()")


def test_nested_invalid_custom_schema_cannot_pass_unchecked(make_op):
    def invalid(x):
        x.add_(1)

    inner = make_op("f(Tensor x) -> ()", invalid)

    def outer(x):
        temporary = x.clone()
        inner(temporary)
        return temporary

    op = make_op("f(Tensor x) -> Tensor", outer)
    with pytest.raises(Exception, match="not defined as mutable"):
        check(inner, (torch.ones(2, device="cpu"),))
    if hasattr(torch.Tensor, "_storage_address"):
        # A deliberate bounded refusal, stronger than native's top-level
        # schema check. The observer must restore normal execution on error.
        with pytest.raises(Exception, match="nested custom operators"):
            check(op, (torch.ones(2, device="cpu"),))
        torch.testing.assert_close(op(torch.ones(2, device="cpu")),
                                   torch.full((2,), 2., device="cpu"))
    else:
        # Native 2.13 pops SchemaCheckMode while executing the outer kernel;
        # its real observed contract does not recursively audit this inner op.
        assert check(op, (torch.ones(2, device="cpu"),)) == {"test_schema": "SUCCESS"}


def test_autograd_rejects_real_meta_residency(make_op):
    if not hasattr(torch.Tensor, "_storage_address"):
        pytest.skip("bounded shim CPU-only contract")
    op = make_op("f(Tensor x) -> Tensor", lambda x: x + 1)
    value = torch.empty(2, device="meta", requires_grad=True)
    with pytest.raises(Exception, match="only real CPU residency"):
        check(op, (value,), "test_autograd_registration")
