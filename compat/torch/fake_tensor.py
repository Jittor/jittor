"""Static FakeTensor execution over genuine native meta storage.

Logical devices and per-mode alias identity are separate from physical storage:
no FakeTensor owns bytes or may call a real backend kernel. Symbolic shapes,
real accelerator conversion and data-dependent output sizes remain explicit errors.
Explicit npu ordinals describe metadata only; they never initialize a device.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import weakref

from .python_dispatch import TorchDispatchMode, _disable_current_modes, _get_current_dispatch_mode


_IN_META_KERNEL = ContextVar("jittor_fake_in_meta_kernel", default=False)


class UnsupportedFakeTensorException(RuntimeError):
    pass


class DataDependentOutputException(UnsupportedFakeTensorException):
    pass


def _require_native_meta(value):
    from .tensor_placement import _native_state
    state = _native_state(value)
    if not state[0] or state[3] != "meta":
        raise ValueError("FakeTensor backing must be a genuine native Meta Tensor")


def _logical_device(value):
    """Normalize metadata placement without querying a runtime/current device."""
    import torch
    result = torch.device(value)
    if result.type in ("cpu", "meta"):
        return result
    if result.type == "npu" and type(result.index) is int and result.index >= 0:
        return result
    raise UnsupportedFakeTensorException(
        "FakeTensor supports cpu/meta or an explicit nonnegative npu ordinal only")


def _map(value, function):
    if isinstance(value, tuple):
        return tuple(_map(x, function) for x in value)
    if isinstance(value, list):
        return [_map(x, function) for x in value]
    if isinstance(value, dict):
        return {key: _map(x, function) for key, x in value.items()}
    return function(value)


def _leaves(value):
    if isinstance(value, dict):
        for x in value.values():
            yield from _leaves(x)
    elif isinstance(value, (tuple, list)):
        for x in value:
            yield from _leaves(x)
    else:
        yield value


def _span(shape, strides, offset=0):
    if len(shape) != len(strides) or any(type(x) is not int or x < 0 for x in (*shape, *strides, offset)):
        raise ValueError("FakeTensor requires nonnegative static sizes, strides and offset")
    return 0 if 0 in shape else offset + 1 + sum((n - 1) * s for n, s in zip(shape, strides))


class _MetaStorage:
    """An actual metadata allocation owner; _cdata is its opaque identity.

    This object has no data buffer and its identity is never a device pointer.
    Native meta roots, one for each element interpretation, keep view graphs
    alive. The byte extent and aliases are preserved by each mode's converter.
    """
    def __init__(self, nbytes):
        self._nbytes = nbytes
        self.roots = {}
        self.real_owners = []
        self.logical_device = None

    @property
    def _cdata(self):
        return id(self)

    @property
    def device(self):
        import torch
        return torch.device("meta")

    def nbytes(self):
        return self._nbytes

    def size(self):
        return self._nbytes

    def data_ptr(self):
        return 0

    def __getitem__(self, key):
        raise DataDependentOutputException("FakeTensor storage has no data")


class FakeTensor:
    """Mixin for the installation-owned real Tensor subtype created below."""
    def __new__(cls, fake_mode, elem, device, storage):
        import torch
        _require_native_meta(elem)
        logical = _logical_device(device)
        identity = (logical.type, logical.index)
        if storage.logical_device is not None and storage.logical_device != identity:
            raise RuntimeError("FakeTensor storage aliases cannot change logical device")
        storage.logical_device = identity
        with _disable_current_modes():
            result = torch.Tensor._make_subclass(cls, elem, elem.requires_grad)
        _require_native_meta(result)
        result.fake_mode = fake_mode
        result.fake_device = logical
        result._fake_storage = storage
        return result

    def __init__(self, fake_mode, elem, device, storage):
        # __new__ creates the native holder, including the full metadata.
        pass

    @property
    def device(self):
        # Native methods can temporarily create this subtype before the mode
        # publishes its logical device. Such an intermediate stays meta.
        import torch
        return self.__dict__.get("fake_device", torch.device("meta"))

    @property
    def is_meta(self):
        return self.device.type == "meta"

    @property
    def is_cpu(self):
        return self.device.type == "cpu"

    @property
    def is_cuda(self):
        # Match the installed frontend's accelerator API classification:
        # native placement_backend=2 reports is_cuda while device stays npu.
        return self.device.type in ("cuda", "npu")

    def get_device(self):
        device = self.device
        return int(device.index) if device.type == "npu" else -1

    def untyped_storage(self):
        return self._fake_storage

    def data_ptr(self):
        return 0

    def item(self, *args):
        raise DataDependentOutputException("FakeTensor.item needs unsupported symbolic scalar semantics")

    def numpy(self, *args, **kwargs):
        raise DataDependentOutputException("FakeTensor has no data to convert to NumPy")

    def tolist(self):
        raise DataDependentOutputException("FakeTensor has no data to convert to a list")

    def __array__(self, *args, **kwargs):
        raise DataDependentOutputException("FakeTensor has no data array")

    def cpu(self, *args, **kwargs):
        if args or kwargs:
            raise UnsupportedFakeTensorException("FakeTensor.cpu memory-format options are not implemented")
        if self.device.type != "cpu":
            raise UnsupportedFakeTensorException("FakeTensor device migration is not implemented")
        return self

    def _fake_method(self, name, *args, alias=None, **kwargs):
        import torch
        method = getattr(torch.Tensor, name)
        mode = self.fake_mode
        with mode._native_meta():
            result = method(self, *args, **kwargs)
        if alias is True:
            storage = self._fake_storage
        elif alias is False:
            storage = None
        else:
            storage = self._fake_storage if result._has_view_provenance() else None
        return mode._wrap(result, self.device, storage)

    def clone(self, *args, **kwargs):
        return self._fake_method("clone", *args, alias=False, **kwargs)

    def detach(self):
        return self._fake_method("detach", alias=True)

    def view(self, *shape):
        return self._fake_method("view", *shape, alias=True)

    def view_as(self, other):
        if not isinstance(other, FakeTensor) or other.fake_mode is not self.fake_mode:
            raise RuntimeError("FakeTensor view_as requires the same FakeTensor mode")
        return self.view(tuple(other.shape))

    def reshape(self, *shape):
        return self._fake_method("reshape", *shape)

    def permute(self, *dims):
        return self._fake_method("permute", *dims, alias=True)

    def transpose(self, *dims):
        return self._fake_method("transpose", *dims, alias=True)

    def __getitem__(self, key):
        return self._fake_method("__getitem__", key)

    def as_strided(self, size, stride, storage_offset=None):
        offset = int(self.storage_offset()) if storage_offset is None else storage_offset
        return self.fake_mode._from_storage(self._fake_storage, tuple(size), tuple(stride),
                                             offset, self.dtype, self.device, self.requires_grad)

    def _unsupported_reverse(self, other):
        raise UnsupportedFakeTensorException("FakeTensor reverse arithmetic is not implemented")

    __radd__ = __rsub__ = __rmul__ = __rtruediv__ = _unsupported_reverse

    def new_empty(self, size, *, dtype=None, device=None, requires_grad=False, **kwargs):
        if kwargs:
            raise UnsupportedFakeTensorException("FakeTensor.new_empty unsupported options")
        with self.fake_mode:
            import torch
            return torch.empty(tuple(size), dtype=dtype or self.dtype,
                               device=device or self.device, requires_grad=requires_grad)

    def new_empty_strided(self, size, stride, *, dtype=None, device=None,
                          requires_grad=False, layout=None, pin_memory=False):
        # A method receiver must carry its mode even outside an active scope.
        # Passing only dtype/device to the factory would otherwise allocate bytes.
        with self.fake_mode:
            import torch
            return torch.empty_strided(size, stride,
                                       dtype=self.dtype if dtype is None else dtype,
                                       device=self.device if device is None else device,
                                       requires_grad=requires_grad, layout=layout,
                                       pin_memory=pin_memory)


_TYPE_CACHE = {}


def make_fake_tensor_type(tensor_type):
    if tensor_type not in _TYPE_CACHE:
        _TYPE_CACHE[tensor_type] = type("FakeTensor", (FakeTensor, tensor_type), {
            "__module__": "torch._subclasses.fake_tensor"})
    return _TYPE_CACHE[tensor_type]


class FakeTensorMode(TorchDispatchMode):
    """Static Meta execution with logical devices; no real accelerator claim."""
    def __init__(self, *, allow_non_fake_inputs=False, shape_env=None, static_shapes=None,
                 export=False):
        super().__init__()
        if shape_env is not None or static_shapes is False or export:
            raise UnsupportedFakeTensorException("FakeTensor symbolic/export mode is not implemented")
        self.allow_non_fake_inputs = allow_non_fake_inputs
        self.tensor_memo = {}
        self.storage_memo = {}
        self.native_memo = weakref.WeakValueDictionary()
        self._contexts = threading.local()

    def is_our_fake(self, tensor):
        return isinstance(tensor, FakeTensor) and tensor.fake_mode is self

    def __enter__(self):
        active = _get_current_dispatch_mode()
        if active is not None and active is not self:
            raise UnsupportedFakeTensorException("FakeTensor mode composition is not implemented")
        import jittor as jt
        tokens = getattr(self._contexts, "tokens", None)
        if tokens is None:
            tokens = self._contexts.tokens = []
        tokens.append(jt.core._set_meta_construction(True))
        return super().__enter__()

    def __exit__(self, *exc):
        import jittor as jt
        try:
            return super().__exit__(*exc)
        finally:
            jt.core._set_meta_construction(self._contexts.tokens.pop())

    @contextmanager
    def _native_meta(self):
        import jittor as jt
        import torch
        from .frontend import tensor_frontend
        with _disable_current_modes(), tensor_frontend(torch.Tensor, device="meta"):
            previous = jt.core._set_meta_construction(True)
            token = _IN_META_KERNEL.set(True)
            try:
                yield
            finally:
                _IN_META_KERNEL.reset(token)
                jt.core._set_meta_construction(previous)

    def _from_storage(self, storage, shape, strides, offset, dtype, device, requires_grad):
        import torch
        import jittor as jt
        _span(shape, strides, offset)
        with self._native_meta():
            # The same byte storage may have multiple valid dtype views.
            dsize = int(torch.empty((), dtype=dtype, device="meta").element_size())
            key = str(dtype)
            if storage.nbytes() % dsize:
                raise UnsupportedFakeTensorException("FakeTensor storage extent cannot be reinterpreted")
            root = storage.roots.get(key)
            if root is None:
                root = jt.core.meta_empty([storage.nbytes() // dsize], str(dtype).split(".")[-1])
                storage.roots[key] = root
            maker = getattr(jt.core, "meta_strided_view", None)
            if maker is None:
                raise UnsupportedFakeTensorException("FakeTensor strided conversion needs matching meta_strided_view Core")
            elem = maker(root, list(shape), list(strides), offset)
            elem.requires_grad_(requires_grad)
        return self._wrap(elem, device, storage)

    def from_tensor(self, tensor, *, static_shapes=True, source=None, symbolic_context=None, trace=True):
        import torch
        if not static_shapes or source is not None or symbolic_context is not None or not trace:
            raise UnsupportedFakeTensorException("FakeTensor converter supports static untraced samples only")
        if isinstance(tensor, FakeTensor):
            _require_native_meta(tensor)
            if tensor.fake_mode is not self:
                raise RuntimeError("Mixing FakeTensor modes is not allowed")
            return tensor
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("FakeTensor.from_tensor expects a Tensor")
        if any(getattr(tensor, name, lambda: False)() for name in ("is_conj", "is_neg")):
            raise UnsupportedFakeTensorException("FakeTensor conjugate/negative view bits are not implemented")
        from .tensor_placement import real_tensor_device, storage_pointer
        device_identity = real_tensor_device(tensor, torch)
        pointer = storage_pointer(tensor, torch) - tensor.storage_offset() * tensor.element_size()
        # Recheck after actual materialization, before any memo lookup.
        if real_tensor_device(tensor, torch) != device_identity:
            raise RuntimeError("FakeTensor input placement changed while materializing")
        token = int(tensor._saved_storage_version()[1])
        signature = (tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(),
                     str(tensor.dtype), tensor.requires_grad, token, pointer, device_identity)
        saved = self.tensor_memo.get(id(tensor))
        if saved is not None and saved[0]() is tensor and saved[1]() is not None:
            if saved[2] != signature:
                raise UnsupportedFakeTensorException("FakeTensor conversion after input metadata mutation is unsupported")
            return saved[1]()
        # Public data_ptr performs real materialization before taking the
        # storage identity; no fake data or host random values are introduced.
        base = tensor
        seen = set()
        nbytes = int(tensor.untyped_storage().nbytes())
        while base.id not in seen:
            seen.add(base.id)
            nbytes = max(nbytes, int(base.untyped_storage().nbytes()))
            parent = base._view_base_object()
            if parent is None:
                break
            base = parent
        # The native shared storage-version identity distinguishes allocator
        # address reuse; the address additionally distinguishes storage rebinding.
        key = (*device_identity, token, pointer)
        storage = self.storage_memo.get(key)
        if storage is None:
            storage = _MetaStorage(nbytes)
            self.storage_memo[key] = storage
            storage.real_owners.append(base)
        elif storage.nbytes() != nbytes:
            raise UnsupportedFakeTensorException("FakeTensor aliases disagree about allocation extent")
        fake = self._from_storage(storage, tuple(tensor.shape), tuple(tensor.stride()),
                                  int(tensor.storage_offset()), tensor.dtype,
                                  tensor.device, tensor.requires_grad)
        self.tensor_memo[id(tensor)] = (weakref.ref(tensor), weakref.ref(fake), signature)
        return fake

    def _wrap(self, elem, device, storage=None):
        import torch
        if not isinstance(elem, torch.Tensor):
            return elem
        device = _logical_device(device)
        _require_native_meta(elem)
        if isinstance(elem, FakeTensor) and elem.__dict__.get("fake_mode") is self:
            if elem.device != device:
                raise RuntimeError("FakeTensor aliases cannot change logical device")
            return elem
        if storage is None:
            cursor = elem
            while cursor is not None:
                known = self.native_memo.get(cursor.id)
                if known is not None:
                    storage = known._fake_storage
                    break
                cursor = cursor._view_base_object()
        if storage is None:
            extent = _span(tuple(elem.shape), tuple(elem.stride()), int(elem.storage_offset()))
            storage = _MetaStorage(extent * int(elem.element_size()))
            storage.roots[str(elem.dtype)] = elem
        cls = make_fake_tensor_type(torch.Tensor)
        result = cls(self, elem, device, storage)
        self.native_memo[elem.id] = result
        self.native_memo[result.id] = result
        return result

    def empty_strided(self, size, stride, *, dtype=None, device=None, requires_grad=False,
                      layout=None, pin_memory=False):
        import torch
        if layout not in (None, torch.strided) or pin_memory:
            raise UnsupportedFakeTensorException("FakeTensor only supports unpinned strided metadata")
        size, stride = tuple(size), tuple(stride)
        dtype = dtype or torch.get_default_dtype()
        device = _logical_device(device or "cpu")
        with self._native_meta():
            dsize = int(torch.empty((), dtype=dtype, device="meta").element_size())
        storage = _MetaStorage(_span(size, stride) * dsize)
        return self._from_storage(storage, size, stride, 0, dtype, device, requires_grad)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        import torch
        kwargs = {} if kwargs is None else kwargs
        values = [x for x in _leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        for value in values:
            if isinstance(value, FakeTensor):
                _require_native_meta(value)
                if value.fake_mode is not self:
                    raise RuntimeError("Mixing FakeTensor modes is not allowed")
            elif not self.allow_non_fake_inputs:
                raise AssertionError("Convert all Tensor inputs to FakeTensors first")
        if self.allow_non_fake_inputs:
            args, kwargs = _map((args, kwargs), lambda x: self.from_tensor(x)
                                if isinstance(x, torch.Tensor) else x)
            values = [x for x in _leaves((args, kwargs)) if isinstance(x, FakeTensor)]
        logical = _logical_device(kwargs.get("device") or (values[0].device if values else "cpu"))
        from .installers.factories import _DISPATCH_FACTORY_NAMES
        is_factory = (func.namespace == "aten" and
                      func.name.split(".")[0] in _DISPATCH_FACTORY_NAMES)
        # Only owned factories allocate a new logical placement. A custom
        # schema argument merely named device cannot waive input consistency.
        if any(x.device != logical for x in values) and not (is_factory and "device" in kwargs):
            if func.namespace != "aten":
                raise NotImplementedError("FakeTensor custom operators require a common logical device")
            raise RuntimeError("FakeTensor inputs must have a common logical device")
        if func.namespace == "aten":
            meta_kwargs = dict(kwargs, device="meta") if is_factory else kwargs
            with self._native_meta():
                result = func(*args, **meta_kwargs)
        else:
            if func.namespace in ("prim", "prims"):
                raise UnsupportedFakeTensorException("FakeTensor prim/prims dispatch is not implemented")
            if (func._backward is not None and torch.is_grad_enabled()
                    and any(value.requires_grad for value in values)):
                raise UnsupportedFakeTensorException("FakeTensor custom autograd wrapping is not implemented")
            if func._fake_impl is not None:
                function = func._fake_impl
            elif "Meta" in func._implementations:
                function = func._implementations["Meta"]
            else:
                from .opcheck import _schema
                _, specs, returns = _schema(func)
                # Native can_generate_trivial_fake_impl: mutable nonbuiltin
                # void ops have no output metadata to compute. This is not a
                # real kernel and is forbidden for immutable or returning ops.
                if any(spec[2] for spec in specs.values()) and not returns:
                    signature, _, _ = _schema(func)
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    from .opcheck import _validate_value
                    for name, value in bound.arguments.items():
                        _validate_value(value, specs[name], torch)
                    return None
                raise UnsupportedFakeTensorException("No fake implementation for " + repr(func))
            with self:
                result = function(*args, **kwargs)
            from .library_schema import _parse_schema, _validate_return_value
            _, _, returns = _parse_schema(func._schema)
            result = _validate_return_value(result, returns, torch)
        return _map(result, lambda x: self._wrap(x, logical))


@contextmanager
def unset_fake_temporarily():
    active = _get_current_dispatch_mode()
    if active is not None and not isinstance(active, FakeTensorMode):
        raise UnsupportedFakeTensorException("Cannot remove a non-fake dispatch mode")
    import jittor as jt
    previous = jt.core._set_meta_construction(False)
    try:
        with _disable_current_modes():
            yield
    finally:
        jt.core._set_meta_construction(previous)


def _fake_mode_for_arguments(args, kwargs):
    """Recover the actual owner outside a mode, except inside a meta kernel."""
    if _IN_META_KERNEL.get():
        return None
    modes = {value.fake_mode for value in _leaves((args, kwargs))
             if isinstance(value, FakeTensor)}
    if len(modes) > 1:
        raise RuntimeError("Mixing FakeTensor modes is not allowed")
    return next(iter(modes)) if modes else None
