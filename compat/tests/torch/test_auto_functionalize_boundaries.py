"""Honest unsupported boundaries of Jittor's eager mutation lowering leaf."""
import uuid
import pytest
import torch
from torch._higher_order_ops.auto_functionalize import auto_functionalized, can_auto_functionalize


@pytest.fixture
def op():
    calls = []
    def kernel(x, y=None):
        calls.append(1)
        x.add_(1)
    lib2 = torch.library.Library("mutation_bounds_" + uuid.uuid4().hex, "DEF")
    lib2.define("f(Tensor(a!) x, Tensor? y=None) -> ()")
    lib2.impl("f", kernel, "CPU")
    yield getattr(getattr(torch.ops, lib2.ns), "f").default, calls


@pytest.mark.parametrize("case", ["same", "view", "empty", "grad", "meta", "overlap", "reinplace"])
def test_unsupported_input_is_refused_before_kernel(op, case):
    fn, calls = op
    x = torch.ones((2, 3), device="cpu")
    kwargs = {"x": x}
    if case == "same": kwargs["y"] = x
    if case == "view": kwargs["y"] = x[:, :2]
    if case == "empty": kwargs["x"] = torch.empty(0, device="cpu")
    if case == "grad": x.requires_grad_(True)
    if case == "meta": kwargs["x"] = torch.empty(2, device="meta")
    if case == "overlap": kwargs["x"] = x[:1].expand(2, 3)
    if case == "reinplace": kwargs["_only_clone_these_tensors"] = ()
    with pytest.raises(NotImplementedError): auto_functionalized(fn, **kwargs)
    assert calls == []


def test_dispatch_mode_does_not_silently_become_eager(op):
    from torch.utils._python_dispatch import TorchDispatchMode
    fn, calls = op
    x = torch.ones(2, device="cpu")
    with TorchDispatchMode(), pytest.raises(NotImplementedError, match="dispatch modes"):
        auto_functionalized(fn, x=x)
    assert calls == []


def test_missing_and_unknown_arguments_do_not_execute(op):
    fn, calls = op
    for kwargs in ({}, {"x": torch.ones(2), "unknown": 2}):
        with pytest.raises(TypeError): auto_functionalized(fn, **kwargs)
    assert calls == []


def test_inference_aot_executes_real_graph(op):
    fn, calls = op
    x = torch.ones(2)
    result = torch.library.opcheck(fn, (x,),
        test_utils=("test_aot_dispatch_dynamic",), raise_exception=False)
    assert result["test_aot_dispatch_dynamic"] == "SUCCESS"
    assert calls == [1, 1, 1]  # real fake-check comparison, eager, compiled graph
    assert x.tolist() == [1., 1.]


def test_training_aot_check_stays_a_failure(op):
    fn, calls = op
    result = torch.library.opcheck(fn, (torch.ones(2, requires_grad=True),),
        test_utils=("test_aot_dispatch_dynamic",), raise_exception=False)
    assert isinstance(result["test_aot_dispatch_dynamic"], NotImplementedError)
    assert calls == []


def test_schema_eligibility_rejects_pure_and_alias_return():
    lib = torch.library.Library("mutation_schema_" + uuid.uuid4().hex, "DEF")
    lib.define("pure(Tensor x) -> Tensor")
    lib.define("alias(Tensor(a!) x) -> Tensor(a)")
    lib.define("tensorlist(Tensor(a!)[] x) -> ()")
    namespace = getattr(torch.ops, lib.ns)
    for name in ("pure", "alias", "tensorlist"):
        assert not can_auto_functionalize(getattr(namespace, name).default)


def test_return_alias_is_rejected_after_one_real_call():
    lib = torch.library.Library("mutation_bad_return_" + uuid.uuid4().hex, "DEF")
    lib.define("f(Tensor(a!) x) -> Tensor")
    calls = []
    def kernel(x):
        calls.append(1)
        x.add_(1)
        return x
    lib.impl("f", kernel, "CPU")
    x = torch.ones(2, device="cpu")
    with pytest.raises(RuntimeError, match="output aliases"):
        auto_functionalized(getattr(torch.ops, lib.ns).f.default, x=x)
    assert calls == [1] and x.tolist() == [1., 1.]


def test_function_transform_is_not_an_identity_success():
    calls = []
    with pytest.raises(NotImplementedError, match="functionalization"):
        torch.func.functionalize(lambda x: calls.append(x))
    assert calls == []


def test_public_leaf_has_real_owner_and_honest_fidelity():
    from jittor.compat.torch import auto_functionalize as owner
    from jittor.compat.torch.fidelity import Fidelity, fidelity_of
    assert auto_functionalized is owner.auto_functionalized
    assert can_auto_functionalize is owner.can_auto_functionalize
    assert fidelity_of("torch.func.functionalize").level is Fidelity.UNIMPLEMENTED
    assert fidelity_of("torch._higher_order_ops.auto_functionalize.auto_functionalized").level is Fidelity.APPROXIMATE
