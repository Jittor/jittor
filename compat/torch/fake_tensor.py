"""Concrete-shape FakeTensor dispatch over storage-free meta tensors."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional
from weakref import WeakValueDictionary, ref

import jittor as jt
from jittor._core.dtypes import dtype_name

from . import _dispatch_mode as dispatch
from .frontend import tensor_frontend
from .tensor_layout import make_meta_tensor
from .tensor_state import compatibility_owner


class UnsupportedFakeTensorException(RuntimeError):
    """An operation cannot be represented by a storage-free tensor."""


class DataDependentOutputException(RuntimeError):
    def __init__(self, func):
        self.func = func
        super().__init__("aten." + func.__name__)


class DynamicOutputShapeException(RuntimeError):
    def __init__(self, func):
        self.func = func
        super().__init__("aten." + func.__name__)


def is_fake(tensor):
    return isinstance(tensor, compatibility_owner(jt)._subclasses.FakeTensor)


def maybe_get_fake_mode(tensor):
    return tensor.fake_mode if is_fake(tensor) else None


def active_fake_mode():
    stack = dispatch._get_current_dispatch_mode_stack()
    return next((m for m in reversed(stack) if isinstance(m, FakeTensorMode)), None)


class TracingContext:
    """Tracing state relevant to fake-mode detection."""
    _current = ContextVar("torch_tracing_context", default=None)

    def __init__(self, fake_mode):
        self.fake_mode = fake_mode

    @staticmethod
    def try_get():
        return TracingContext._current.get()

    @staticmethod
    def get():
        context = TracingContext.try_get()
        if context is None:
            raise RuntimeError("TracingContext.get() must be called within an ongoing trace.")
        return context


@contextmanager
def tracing(context):
    token = TracingContext._current.set(context)
    try:
        yield context
    finally:
        TracingContext._current.reset(token)


def detect_fake_mode(inputs=None):
    mode = active_fake_mode()
    trace = TracingContext.try_get()
    if trace is not None and trace.fake_mode is not None:
        if mode is not None and mode is not trace.fake_mode:
            raise AssertionError("fake mode mismatch between tracing context and active mode")
        mode = trace.fake_mode
    for value in compatibility_owner(jt).utils._pytree.tree_leaves(inputs):
        other = maybe_get_fake_mode(value)
        if other is not None:
            if mode is not None and mode is not other:
                raise AssertionError("fake mode mismatch between active mode and inputs")
            mode = other
    return mode


@contextmanager
def unset_fake_temporarily():
    mode = active_fake_mode()
    if mode is None:
        yield None
        return
    if dispatch._get_current_dispatch_mode() is mode:
        with dispatch._pop_mode_temporarily():
            yield mode
        return
    # Leave unrelated user modes in their original order.
    with dispatch._disable_current_modes() as modes:
        for other in reversed(modes):
            if other is not mode:
                dispatch._push_mode(other)
        try:
            yield mode
        finally:
            for other in modes:
                if other is not mode:
                    dispatch._pop_mode()


def all_same_mode(modes):
    return all(mode == modes[0] for mode in modes)


def make_fake_tensor_type(torch):
    """Bind to this installation's Tensor, including after shim reinstallation."""
    class FakeTensor(torch.Tensor):
        def __new__(cls, fake_mode, elem, device):
            if not elem._is_meta:
                raise AssertionError("FakeTensor requires a meta tensor")
            return torch.Tensor._make_subclass(cls, elem, elem.requires_grad)

        def __init__(self, fake_mode, elem, device):
            self.fake_mode = fake_mode
            self.fake_device = torch.device(device)
            self._elem = elem

        @property
        def device(self):
            return self.fake_device

        @property
        def is_meta(self):
            return self.device.type == "meta"

        @property
        def is_cpu(self):
            return self.device.type == "cpu"

        @property
        def is_cuda(self):
            return self.device.type == "cuda"

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            # Some native Tensor methods have no ATen dispatcher entry. Use
            # the same meta redispatch for these and for direct ATen calls.
            mode = detect_fake_mode((args, kwargs))
            with unset_fake_temporarily():
                return mode.__torch_dispatch__(func, types, args, kwargs)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            mode = detect_fake_mode((args, kwargs))
            return mode.__torch_dispatch__(func, types, args, kwargs)

        def to(self, *args, **kwargs):
            device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
            device = self.device if device is None else torch.device(device)
            if device == self.device and dtype in (None, self.dtype) and not kwargs.get("copy"):
                return self
            return type(self)(self.fake_mode, self._elem.to(device="meta", dtype=dtype), device)

        def item(self):
            if self.numel() != 1:
                raise RuntimeError(f"a Tensor with {self.numel()} elements cannot be converted to Scalar")
            raise DataDependentOutputException(torch.ops.aten._local_scalar_dense.default)

        __int__ = __float__ = __complex__ = __index__ = item

        def __bool__(self):
            if self.numel() != 1:
                size = "more than one value" if self.numel() else "no values"
                raise RuntimeError(f"Boolean value of Tensor with {size} is ambiguous")
            return self.item()

        def tolist(self):
            raise DataDependentOutputException(torch.ops.aten._local_scalar_dense.default)

        def numpy(self, *, force=False):
            raise RuntimeError(".numpy() is not supported for tensor subclasses.")

        def __repr__(self):
            return f"FakeTensor(..., size={tuple(self.shape)}, device='{self.device}', dtype={self.dtype})"

    from .installers.tensor.subclass_support import _collect_tensor_api, _SubclassTFMethod
    methods, _ = _collect_tensor_api(torch.Tensor, jt.Var)
    for name, spec in methods.items():
        if name not in vars(FakeTensor) and name not in ("requires_grad_", "nonzero", "unique", "equal"):
            setattr(FakeTensor, name, _SubclassTFMethod(name, *spec))
    FakeTensor.__module__ = "torch._subclasses.fake_tensor"
    FakeTensor.__qualname__ = "FakeTensor"
    return FakeTensor


class FakeTensorConverter:
    """Memoize conversions without retaining the source or the fake tensor."""
    def __init__(self):
        self._memo = WeakValueDictionary()

    def from_real_tensor(self, fake_mode, t, **kwargs):
        result = self._memo.get(id(t))
        if result is not None and result._source() is t:
            return result
        torch = compatibility_owner(jt)
        with tensor_frontend(torch.Tensor, device="meta"):
            elem = make_meta_tensor(t.shape, dtype_name(t.dtype), t.stride(), t.requires_grad)
        result = self.from_meta_and_device(fake_mode, elem, t.device)
        result._source = ref(t)
        self._memo[id(t)] = result
        return result

    def from_meta_and_device(self, fake_mode, t, device):
        return compatibility_owner(jt)._subclasses.FakeTensor(fake_mode, t, device)


class FakeTensorMode(dispatch.TorchDispatchMode):
    def __init__(self, *, allow_fallback_kernels: bool = True,
                 allow_non_fake_inputs: bool = False, shape_env: Optional[ShapeEnv] = None,
                 static_shapes: Optional[bool] = None, export: bool = False) -> None:
        super().__init__()
        self.allow_fallback_kernels = allow_fallback_kernels
        self.allow_non_fake_inputs = allow_non_fake_inputs
        self.shape_env = shape_env
        self.static_shapes = shape_env is None if static_shapes is None else static_shapes
        self._in_kernel = ContextVar("fake_tensor_kernel", default=False)
        self.fake_tensor_converter = FakeTensorConverter()

    @property
    def in_kernel_invocation(self):
        return self._in_kernel.get()

    @classmethod
    def is_infra_mode(cls):
        return True

    def is_our_fake(self, t):
        return maybe_get_fake_mode(t) is self

    def from_tensor(self, tensor, *, static_shapes=None, **kwargs):
        if self.is_our_fake(tensor):
            return tensor
        return self.fake_tensor_converter.from_real_tensor(self, tensor)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        torch = compatibility_owner(jt)
        name = getattr(func, "__name__", "").split(".", 1)[0]
        if name == "where" and len(args) == 1 and not kwargs:
            raise DynamicOutputShapeException(torch.ops.aten.nonzero.default)
        if name == "__getitem__" and any(
                isinstance(index, jt.Var) and index.dtype == torch.bool
                for index in torch.utils._pytree.tree_leaves(args[1])):
            raise DynamicOutputShapeException(torch.ops.aten.nonzero.default)
        if name in ("item", "_local_scalar_dense", "is_nonzero"):
            raise DataDependentOutputException(torch.ops.aten._local_scalar_dense.default)
        if name in ("equal", "allclose"):
            raise DataDependentOutputException(getattr(torch.ops.aten, name).default)
        if name in ("nonzero", "unique", "_unique2", "unique_consecutive", "masked_select"):
            if name == "unique":
                dim = args[4] if len(args) > 4 else (kwargs or {}).get("dim")
                func = torch.ops.aten._unique2.default if dim is None else torch.ops.aten.unique_dim.default
            raise DynamicOutputShapeException(func)
        if name == "lift_fresh":
            return self.from_tensor(args[0])

        tree_map = torch.utils._pytree.tree_map
        device = None
        originals = {}

        def unwrap(t):
            nonlocal device
            if not isinstance(t, jt.Var):
                return t
            if not is_fake(t):
                if not self.allow_non_fake_inputs:
                    raise AssertionError("Please convert all Tensors to FakeTensors first or enable allow_non_fake_inputs")
                t = self.from_tensor(t)
            if t.fake_mode is not self:
                raise AssertionError("Mixing fake modes NYI")
            if device is None:
                device = t.fake_device
            elif device != t.fake_device:
                raise RuntimeError(f"Unhandled FakeTensor Device Propagation for {func}, found {device}, {t.fake_device}")
            if t._elem.requires_grad != t.requires_grad:
                t._elem.requires_grad_(t.requires_grad)
            originals[id(t._elem)] = t
            return t._elem

        args, options = tree_map(unwrap, (args, kwargs or {}))
        if options.get("device") is not None or device is None:
            device = options.get("device")
            if device is None:
                device = torch.get_default_device()
            options["device"] = torch.device("meta")

        def wrap(t):
            if not isinstance(t, jt.Var):
                return t
            if id(t) in originals and originals[id(t)].device == device:
                return originals[id(t)]
            if not t._is_meta:
                raise UnsupportedFakeTensorException(f"{func} returned a materialized tensor")
            return self.fake_tensor_converter.from_meta_and_device(self, t, device)

        token = self._in_kernel.set(True)
        try:
            with tensor_frontend(torch.Tensor, device="meta"):
                result = func(*args, **options)
        finally:
            self._in_kernel.reset(token)
        return tree_map(wrap, result)
