"""The import-time API surface torchao, transformers and peft touch."""
import importlib
import inspect
import typing
from types import SimpleNamespace

import pytest
import torch


def test_optimizer_required_is_a_module_level_sentinel():
    from torch.optim.optimizer import Optimizer, required

    assert required is not None
    assert required is not Optimizer


def test_triton_ops_meta_reports_no_tuned_entry():
    from torch.sparse import _triton_ops_meta, SparseSemiStructuredTensor
    from torch.sparse._triton_ops_meta import get_meta, minimize, update

    assert torch.sparse is importlib.import_module("torch.sparse")
    assert torch.sparse._triton_ops_meta is _triton_ops_meta
    assert _triton_ops_meta is importlib.import_module("torch.sparse._triton_ops_meta")
    assert torch.sparse.SparseSemiStructuredTensor is SparseSemiStructuredTensor
    assert get_meta("bsr_dense_addmm", (1024, 1024)) is None
    assert update("bsr_dense_addmm", (1024, 1024), (0, "float32", 0.5), {}) is None
    with pytest.raises(NotImplementedError):
        minimize("bsr_dense_addmm", (1024,), (0, "float32", 0.5), [{}],
                 None, None, None, None)


def test_library_impl_accepts_the_torch_2_6_call_form():
    library = torch.library.Library("impl_form_probe", "FRAGMENT")
    library.define("double(Tensor x) -> Tensor")

    @torch.library.impl(library, "double", "CPU")
    def double(x):
        return x * 2

    result = torch.ops.impl_form_probe.double(torch.tensor([1.0, 2.0], device="cpu"))
    assert result.tolist() == [2.0, 4.0]


def test_custom_op_definition_matches_its_importable_type():
    def annotated(op: typing.Union[torch._ops.OpOverload,
                                   torch._ops.OpOverloadPacket,
                                   torch._library.custom_ops.CustomOpDef]):
        return op

    from torch._library.custom_ops import CustomOpDef

    assert importlib.import_module("torch._library.custom_ops") is torch._library.custom_ops
    assert torch._library.custom_ops.CustomOpDef is CustomOpDef
    assert CustomOpDef in typing.get_args(typing.get_type_hints(annotated)["op"])

    def increment(x: torch.Tensor) -> torch.Tensor:
        return x + 2

    op = torch.library.custom_op("definition_probe::increment", increment, mutates_args=())
    assert type(op) is CustomOpDef
    assert isinstance(op, CustomOpDef)
    assert not isinstance(increment, CustomOpDef)
    x = torch.tensor([3], device="cpu")
    assert not isinstance(x, CustomOpDef)
    assert op(x).tolist() == [5]
    assert torch.ops.definition_probe.increment(x).tolist() == [5]


def test_infer_schema_accepts_the_optional_scalar_union():
    from torch._library.infer_schema import infer_schema

    def op(x: torch.Tensor,
           qmin: typing.Union[int, float, bool, None] = None) -> torch.Tensor:
        return x

    schema = infer_schema(op, mutates_args={})
    assert isinstance(schema, str)
    assert schema.endswith("-> Tensor")
    assert "Scalar?" in schema


def test_signed_sub_byte_dtypes_exist():
    assert torch.int1 is not torch.int2
    assert torch.int7 is not torch.uint7


def test_pytree_register_constant_returns_the_class():
    class Constant:
        pass

    assert torch.utils._pytree.register_constant(Constant) is Constant


def test_prims_tensor_like_type_is_the_public_tensor_class():
    from torch._prims_common import TensorLikeType

    assert TensorLikeType is torch.Tensor
    assert typing.get_args(typing.Optional[TensorLikeType]) == (torch.Tensor, type(None))
    assert isinstance(torch.tensor([1]), TensorLikeType)
    assert issubclass(torch.nn.Parameter, TensorLikeType)
    assert not isinstance([1], TensorLikeType)
    assert not issubclass(int, TensorLikeType)


def test_prims_common_layout_helpers():
    from torch._prims_common import make_contiguous_strides_for, suggest_memory_format

    tensor = torch.zeros((2, 3, 4, 5))
    assert suggest_memory_format(tensor) == torch.contiguous_format
    assert make_contiguous_strides_for((2, 3)) == (3, 1)


def test_metadata_probes_propagate_runtime_errors():
    from torch._prims_common import suggest_memory_format

    class FailedMetadata:
        @property
        def shape(self):
            raise RuntimeError("tensor metadata read failed")

        @property
        def dtype(self):
            raise RuntimeError("tensor metadata read failed")

    invalid = SimpleNamespace()
    assert suggest_memory_format(invalid) == torch.contiguous_format
    assert not torch._has_compatible_shallow_copy_type(invalid, invalid)

    tensor = FailedMetadata()
    with pytest.raises(RuntimeError, match="tensor metadata read failed"):
        suggest_memory_format(tensor)
    with pytest.raises(RuntimeError, match="tensor metadata read failed"):
        torch._has_compatible_shallow_copy_type(tensor, tensor)


def test_functional_collectives_are_identity_in_one_process():
    from torch.distributed._functional_collectives import all_reduce, wait_tensor

    tensor = torch.tensor([1.0, 2.0])
    assert all_reduce(tensor) is tensor
    assert wait_tensor(tensor) is tensor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_functional_collectives_copy_single_rank_buffers(device):
    from torch.distributed import _functional_collectives as collectives

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    source = torch.tensor([1.0, 2.0, 3.0], device=device)
    stacked = torch.zeros((1, 3), device=device)
    reduced = torch.zeros_like(source)
    assert collectives.all_gather_into_tensor(stacked, source) is stacked
    assert collectives.reduce_scatter_tensor(reduced, stacked) is reduced
    assert reduced.tolist() == [1.0, 2.0, 3.0]
    assert collectives.wait_tensor(collectives.AsyncCollectiveTensor(reduced)) is reduced
    if device == "cuda":
        assert stacked.location() == reduced.location() == "device"


def test_functional_collectives_refuse_multi_rank_requests_without_mutation(monkeypatch):
    from jittor.compat import functional_collectives as owner
    from torch.distributed import _functional_collectives as collectives

    source = torch.tensor([1.0, 2.0, 3.0], device="cpu")
    output = torch.zeros_like(source)
    ops = torch.ops._c10d_functional
    assert ops.all_gather_into_tensor.default(source, 1, "world") is source
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        ops.all_gather_into_tensor.default(source, 2, "world")
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        ops.reduce_scatter_tensor.default(source, "sum", 2, "world")
    legacy = torch.ops.c10d_functional
    assert legacy.all_gather_into_tensor.default(source, "", [0], 1) is source
    assert legacy.wait_tensor.default(source) is source
    assert ops.wait_tensor.default(source) is source
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        legacy.all_gather_into_tensor.default(source, "", [0, 1], 2)
    with pytest.raises(NotImplementedError, match="c10d.scatter_ is not supported"):
        torch.ops.c10d.scatter_.default(output, source)
    two_rank_group = SimpleNamespace(size=lambda: 2)
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        collectives.all_gather_into_tensor(output, source, two_rank_group)
    assert output.tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="output shape"):
        collectives.all_gather_into_tensor(torch.zeros((2, 3), device="cpu"), source)
    monkeypatch.setattr(owner, "_world_size", lambda: 2)
    with pytest.raises(NotImplementedError, match="single-process.*world_size=2"):
        collectives.all_reduce(source)
    with pytest.raises(NotImplementedError, match="single-process.*world_size=2"):
        ops.all_gather_into_tensor.default(source, 1, "world")


@pytest.mark.parametrize("namespace", ["_c10d_functional", "c10d", "c10d_functional"])
def test_unknown_collective_has_no_dispatch_entry(namespace):
    with pytest.raises(AttributeError, match="not_a_registered_collective"):
        getattr(torch.ops, namespace).not_a_registered_collective


def test_onnx_and_nn_import_helpers_use_their_existing_owners():
    from jittor.compat.torch.installers import compiler
    from jittor.ops.tuples import _pair
    from torch.nn.modules.batchnorm import BatchNorm2d
    from torch.nn.modules.instancenorm import InstanceNorm2d
    from torch.nn.modules.utils import _pair as published_pair
    from torch.onnx.symbolic_helper import parse_args

    assert parse_args is compiler._api_onnx_parse_args
    assert torch.onnx.register_custom_op_symbolic is compiler._api_onnx_register_custom_op_symbolic
    assert published_pair is _pair
    assert BatchNorm2d is torch.nn.BatchNorm2d
    assert InstanceNorm2d is torch.nn.InstanceNorm2d


def test_aten_overload_falls_back_to_the_eager_function():
    tensor = torch.tensor([1.0, 2.0])
    out = torch.ops.aten.empty_like.default(tensor)
    assert tuple(out.shape) == (2,)


def test_inductor_config_holds_the_tuning_default():
    from torch._inductor.config import max_autotune_gemm_search_space

    assert max_autotune_gemm_search_space == "DEFAULT"


def test_inductor_config_has_inspectable_source_and_eager_defaults():
    config = importlib.import_module("torch._inductor.config")

    assert config is torch._inductor.config
    assert config.__name__ == "torch._inductor.config"
    assert config.__spec__.origin == inspect.getsourcefile(config)
    source = inspect.getsource(config)
    assert "max_autotune_gemm_search_space" in source
    assert "custom_should_partition_ops" in source
    assert config.custom_should_partition_ops == []
    assert config.triton.cudagraphs is False
    assert config._config == {}


def test_inductor_progress_hook_is_separate_from_hub(monkeypatch):
    async_compile = importlib.import_module("torch._inductor.async_compile")
    assert async_compile is torch._inductor.async_compile
    progress = torch.hub.tqdm
    assert async_compile.tqdm is progress
    monkeypatch.setattr(async_compile, "tqdm", iter)
    assert list(async_compile.tqdm([1, 2])) == [1, 2]
    assert torch.hub.tqdm is progress
    assert not hasattr(async_compile, "AsyncCompile")


def test_fullgraph_decorator_preserves_metadata_and_refuses_before_execution():
    calls = []

    @torch.compile(fullgraph=True, dynamic=True)
    def kernel(value):
        calls.append(value)
        return value

    assert kernel.__name__ == "kernel"
    assert list(inspect.signature(kernel).parameters) == ["value"]
    with pytest.raises(NotImplementedError, match="fullgraph"):
        kernel(3)
    assert calls == []
    with pytest.raises(NotImplementedError, match="fullgraph"):
        torch.compile(kernel.__wrapped__, fullgraph=True)


def test_tensor_base_unbound_data_ptr_tracks_the_view_offset():
    base = torch._C.TensorBase
    tensor = torch.arange(6, dtype=torch.float32, device="cpu")
    view = tensor[2:]
    assert isinstance(view, base)
    assert base.data_ptr(tensor) == tensor.data_ptr()
    assert base.data_ptr(view) == view.data_ptr()
    assert base.data_ptr(view) == tensor.data_ptr() + 2 * tensor.element_size()


def test_aten_overload_queries_do_not_dispatch_or_register_probed_names():
    packet = torch.ops.aten.mm
    assert packet.overloads() == ["default", "out"]
    assert packet.out.overloadpacket is packet
    packet.overloads().append("extra")
    assert packet.overloads() == ["default", "out"]
    assert torch.ops.aten.no_such_matrix_op.overloads() == []
    left = torch.tensor([[2.0, 3.0]], device="cpu")
    right = torch.tensor([[4.0], [5.0]], device="cpu")
    out = torch.empty((1, 1), device="cpu")
    assert packet.out(left, right, out=out) is out
    assert packet.default(left, right).item() == out.item() == 23.0


def test_aten_assert_async_message_overload_propagates_the_message():
    packet = torch.ops.aten._assert_async
    assert packet.overloads() == ["default", "msg"]
    packet.default(torch.tensor(True, device="cpu"))
    with pytest.raises(RuntimeError, match="expected scalar"):
        packet.msg(torch.tensor(False, device="cpu"), "expected scalar")


def test_custom_op_direct_and_dispatch_calls_share_setup_context():
    @torch.library.custom_op("context_check::scale", mutates_args=())
    def scale(x, factor):
        return x.detach() * factor

    def setup(ctx, inputs, output):
        ctx.factor = inputs[1]

    def backward(ctx, grad):
        return grad * ctx.factor, None

    scale.register_autograd(backward, setup_context=setup)
    for fn in (scale, torch.ops.context_check.scale):
        x = torch.tensor([2.0], requires_grad=True, device="cpu")
        y = fn(x, 3.0)
        assert y.item() == 6.0
        grad, = torch.autograd.grad(y.sum(), (x,))
        assert grad.item() == 3.0


def test_mm_out_updates_empty_buffer_and_rejects_invalid_destinations():
    left = torch.tensor([[2.0, 3.0]], device="cpu")
    right = torch.tensor([[4.0], [5.0]], device="cpu")
    out = torch.empty((0,), device="cpu")
    assert torch.mm(left, right, out=out) is out
    assert tuple(out.shape) == (1, 1)
    assert out.item() == 23.0
    wrong = torch.tensor([[9]], dtype=torch.int64, device="cpu")
    with pytest.raises(RuntimeError, match="dtype"):
        torch.ops.aten.mm.out(left, right, out=wrong)
    assert wrong.item() == 9
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.mm(left.requires_grad_(True), right, out=out)
    assert out.item() == 23.0


def test_mark_static_preserves_tensor_dimension_annotations():
    from torch._dynamo.decorators import mark_static

    assert mark_static is torch._dynamo.mark_static
    x = torch.empty(2, 3, 4)
    assert mark_static(x, [0, 2]) is None
    assert x._dynamo_static_indices == {0, 2}
    mark_static(x, (0, -1))
    assert x._dynamo_static_indices == {0, 2, -1}
    mark_static(x)
    assert x._dynamo_static_indices == {0, 1, 2, -1}
    assert not hasattr(torch.empty(3), "_dynamo_static_indices")
    with pytest.raises(AssertionError):
        mark_static(x, "1")


def test_mark_static_preserves_module_class_identity_and_rejects_instances():
    class Block(torch.nn.Module):
        pass

    assert torch._dynamo.mark_static(Block) is Block
    assert Block._dynamo_marked_static is True
    assert not getattr(torch.nn.Module, "_dynamo_marked_static", False)
    for value in (Block(), object, 1):
        with pytest.raises(TypeError):
            torch._dynamo.mark_static(value)
