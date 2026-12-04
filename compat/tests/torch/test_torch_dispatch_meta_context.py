"""Native Torch shared contract for dispatch modes and metadata-only construction."""

from concurrent.futures import ThreadPoolExecutor
import operator

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode


class MetaTensorMode(TorchDispatchMode):
    """The predicate used by vLLM's Tensorizer loader, deliberately unchanged."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func._schema.name == "aten::empty" and "device" not in kwargs:
            kwargs["device"] = "meta"
        return func(*args, **kwargs)


class RecordingMode(TorchDispatchMode):
    def __init__(self, name, events):
        super().__init__()
        self.name = name
        self.events = events

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append((self.name, func._schema.name))
        return func(*args, **(kwargs or {}))


def test_mode_lifo_redispatch_reentry_and_exception_restore():
    events = []
    outer = RecordingMode("outer", events)
    inner = RecordingMode("inner", events)
    assert _get_current_dispatch_mode() is None
    with outer:
        with inner:
            assert _get_current_dispatch_mode() is inner
            torch.empty(2)
        assert _get_current_dispatch_mode() is outer
        with pytest.raises(ValueError, match="sentinel"):
            with inner:
                raise ValueError("sentinel")
        assert _get_current_dispatch_mode() is outer
        with outer:
            torch.empty(2)
    assert _get_current_dispatch_mode() is None
    assert events == [
        ("inner", "aten::empty"),
        ("outer", "aten::empty"),
        ("outer", "aten::empty"),
        ("outer", "aten::empty"),
    ]


def test_dispatch_mode_is_thread_local():
    events = []
    with RecordingMode("main", events):
        with ThreadPoolExecutor(max_workers=1) as pool:

            def in_thread():
                assert _get_current_dispatch_mode() is None
                return torch.empty(2).device.type

            assert pool.submit(in_thread).result() == "cpu"
        torch.empty(2)
    assert events == [("main", "aten::empty")]


def test_original_meta_predicate_respects_normalized_cpu_factory():
    with MetaTensorMode():
        meta = torch.ops.aten.empty.memory_format([2, 3], dtype=torch.float32)
        ordinary = torch.empty(2, 3)
        explicit = torch.ops.aten.empty.memory_format([2, 3], device=torch.device("cpu"))
    assert meta.is_meta and meta.device.type == "meta"
    assert tuple(meta.shape) == (2, 3) and meta.dtype == torch.float32
    assert ordinary.device.type == explicit.device.type == "cpu"
    assert not torch.empty(1).is_meta


def test_meta_storage_and_data_access_refuse_materialization():
    value = torch.empty((2, 3), device="meta", dtype=torch.float32)
    assert value.is_meta and value.device.type == "meta"
    assert value.numel() == 6 and value.element_size() == 4
    assert value.data_ptr() == 0
    with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
        value.cpu()
    with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
        value.numpy()
    with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
        torch.empty((), device="meta").item()


def test_meta_parameters_register_and_materialize_by_replacement():
    module = torch.nn.Module()
    with MetaTensorMode():
        value = torch.ops.aten.empty.memory_format([2, 3], dtype=torch.float32)
        module.register_parameter("weight", torch.nn.Parameter(value))
    assert dict(module.named_parameters())["weight"].is_meta
    old = module.weight
    module.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 3)))
    assert old.is_meta and not module.weight.is_meta
    assert module.weight.device.type == "cpu"
    assert module.weight.sum().item() == 6


def test_linear_construction_on_explicit_meta():
    layer = torch.nn.Linear(3, 2, device="meta", dtype=torch.float32)
    assert layer.weight.is_meta and layer.bias.is_meta
    assert tuple(layer.weight.shape) == (2, 3)
    assert set(dict(layer.named_parameters())) == {"weight", "bias"}


def test_meta_views_arithmetic_and_parameter_metadata():
    value = torch.empty((2, 3), device="meta", dtype=torch.float32)
    for result in (value.detach(), value.reshape(3, 2), value + value):
        assert result.is_meta and result.device.type == "meta"
        assert result.numel() == 6 and result.dtype == torch.float32
        assert result.data_ptr() == 0
    parameter = torch.nn.Parameter(value)
    assert parameter.is_meta and parameter.requires_grad
    assert tuple(parameter.shape) == (2, 3)


def test_meta_device_context_preserves_existing_tensors_and_explicit_cpu():
    existing = torch.ones(2, device="cpu")
    with torch.device("meta"):
        assert existing.device.type == "cpu" and not existing.is_meta
        assert torch.empty(2).is_meta
        layer = torch.nn.Linear(3, 2)
        assert layer.weight.is_meta and layer.bias.is_meta
        assert torch.empty(2, device="cpu").device.type == "cpu"
        with torch.device("cpu"):
            assert torch.empty(2).device.type == "cpu"
        assert torch.empty(2).is_meta
    assert torch.empty(2).device.type == "cpu"
    assert existing.sum().item() == 2


def test_meta_linear_initialization_preserves_cpu_rng_state():
    before = torch.get_rng_state().clone()
    with torch.device("meta"):
        layer = torch.nn.Linear(3, 2)
    assert layer.weight.is_meta and layer.bias.is_meta
    assert torch.equal(before, torch.get_rng_state())


def test_meta_keyword_size_and_invalid_shape():
    for factory in (torch.empty, torch.zeros, torch.ones):
        value = factory(size=(2, 3), device="meta")
        assert value.is_meta and tuple(value.shape) == (2, 3)
        scalar = factory(size=(), device="meta")
        assert scalar.is_meta and tuple(scalar.shape) == ()
    with pytest.raises((RuntimeError, ValueError)):
        torch.empty(size=(2, -1), device="meta")


def test_dispatch_like_factories_inherit_input_device_unless_explicit():
    meta = torch.empty((2, 3), device="meta")
    cpu = torch.empty((2, 3), device="cpu")
    events = []
    with RecordingMode("record", events):
        for factory in (torch.empty_like, torch.zeros_like, torch.ones_like):
            inherited = factory(meta)
            assert inherited.is_meta and tuple(inherited.shape) == (2, 3)
            explicit = factory(meta, device="cpu")
            assert explicit.device.type == "cpu" and not explicit.is_meta
        with torch.device("meta"):
            assert torch.empty_like(cpu).device.type == "cpu"
    assert events


def test_meta_full_infers_fill_dtype_and_respects_explicit_dtype():
    for fill, dtype in ((True, torch.bool), (7, torch.int64), (1.5, torch.get_default_dtype())):
        inferred = torch.full(size=(2, 3), fill_value=fill, device="meta")
        assert inferred.is_meta and tuple(inferred.shape) == (2, 3)
        assert inferred.dtype == dtype
        explicit = torch.full((2, 3), fill, dtype=torch.float32, device="meta")
        assert explicit.dtype == torch.float32 and explicit.is_meta
    reference = torch.empty(2, device="meta", dtype=torch.float32)
    assert torch.full_like(reference, True).dtype == torch.float32


def test_meta_cpu_nonscalar_binary_arithmetic_rejects_mixed_devices():
    meta = torch.empty((2, 3), device="meta")
    cpu = torch.ones((2, 3), device="cpu")
    for op in (torch.add, torch.sub, torch.mul, torch.div,
               operator.add, operator.sub, operator.mul, operator.truediv):
        for left, right in ((meta, cpu), (cpu, meta)):
            with pytest.raises(RuntimeError, match="device|Device"):
                op(left, right)


def test_meta_binary_arithmetic_accepts_cpu_zero_dimensional_scalar():
    meta = torch.empty((2, 3), device="meta", dtype=torch.float32)
    scalar = torch.tensor(2.0, device="cpu", dtype=torch.float32)
    assert tuple(scalar.shape) == ()
    for op in (torch.add, torch.sub, torch.mul, torch.div,
               operator.add, operator.sub, operator.mul, operator.truediv):
        for left, right in ((meta, scalar), (scalar, meta)):
            out = op(left, right)
            assert out.is_meta and tuple(out.shape) == (2, 3)
            assert out.dtype == torch.float32 and out.data_ptr() == 0


def test_dispatch_mode_types_excludes_ordinary_tensor_class():
    seen = []

    class InspectTypes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append((func._schema.name, types))
            return func(*args, **(kwargs or {}))

    value = torch.ones(2)
    with InspectTypes():
        torch.empty(2)
        value + value
    assert seen == [("aten::empty", ()), ("aten::add", ())]


def test_module_construction_honors_real_reset_parameter_hooks():
    calls = []
    class DeferredLinear(torch.nn.Linear):
        def reset_parameters(self):
            calls.append(("linear", tuple(self.weight.shape)))
    class DeferredEmbedding(torch.nn.Embedding):
        def reset_parameters(self):
            calls.append(("embedding", tuple(self.weight.shape)))
    before = torch.get_rng_state().clone()
    linear = DeferredLinear(3, 2, device="cpu")
    embedding = DeferredEmbedding(5, 3, device="cpu")
    assert calls == [("linear", (2, 3)), ("embedding", (5, 3))]
    assert torch.equal(before, torch.get_rng_state())
    assert isinstance(linear.weight, torch.nn.Parameter)
    assert isinstance(embedding.weight, torch.nn.Parameter)
    supplied = torch.ones((5, 3))
    calls.clear()
    DeferredEmbedding(5, 3, _weight=supplied)
    assert calls == []


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_linear_initializes_live_module_views_before_reset(device):
    calls = []

    class InspectLinear(torch.nn.Linear):
        def reset_parameters(self):
            attributes = self.__dict__
            # Read __dict__ first: accessing a property can hide late creation.
            for name in ("_parameters", "_buffers", "_modules"):
                assert name in attributes
                assert attributes[name] is getattr(self, name)
            assert attributes["_parameters"]["weight"] is self.weight
            assert attributes["_parameters"]["bias"] is self.bias
            assert isinstance(self.weight, torch.nn.Parameter)
            calls.append(self.weight)
            super().reset_parameters()

    layer = InspectLinear(3, 2, device=device)
    assert len(calls) == 1 and calls[0] is layer.weight
    assert layer.weight.device.type == device
    parameters = layer.__dict__["_parameters"]
    weight = parameters.pop("weight")
    assert "weight" not in dict(layer.named_parameters())
    parameters["weight"] = weight
    assert layer.weight is weight
    assert dict(layer.named_parameters())["weight"] is weight
    if device == "meta":
        assert weight.is_meta and weight.data_ptr() == 0
    else:
        alias = weight.detach()
        before = weight.clone()
        layer.reset_parameters()
        assert layer.weight is weight
        assert alias.data_ptr() == weight.data_ptr()
        assert torch.equal(alias, weight)
        assert not torch.equal(before, weight)
