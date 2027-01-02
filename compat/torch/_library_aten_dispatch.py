"""ATen eager fallback dispatch and proxy classes for torch.library."""
import jittor as jt

from ._aten_nn_kernels import ATEN_NN_KERNEL_NAMES
from ._aten_signatures import CPU_KERNELS, SIGNATURES
from ._aten_schema import bind_eager, select_overload
from ._library_dispatch import (
    _call_with_registered_autograd,
    _device_type_to_dispatch_key,
    _library_state,
)

_ATEN_SPECIAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "zero", "save",
    "convolution", "embedding", "slice", "select", "index", "alias",
    "_to_copy", "to", "detach", "clone", "contiguous", "copy_",
    "view", "_unsafe_view", "reshape", "t", "transpose",
    "is_pinned", "_pin_memory",
    "_convert_weight_to_int4pack", "_weight_int4pack_mm",
    "_convert_weight_to_int4pack_for_cpu", "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_EAGER_DISPATCH_KEYS = frozenset((
    "CPU", "CUDA", "PrivateUse1", "AutogradPrivateUse1",
    "CompositeExplicitAutograd", "CompositeImplicitAutograd", "Autograd",
))


def _resolve_aten_function(name):
    torch_module = _library_state()["torch_module"]
    if name not in SIGNATURES or name == "save":
        return None
    fn = getattr(torch_module, name, None)
    return fn if callable(fn) else None


_ATEN_FUNCTIONAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "embedding", "embedding_bag", "gelu", "silu", "silu_", "layer_norm", "batch_norm",
    "group_norm", "rms_norm", "dropout", "dropout_",
    "native_batch_norm", "native_layer_norm", "native_dropout",
))
_ATEN_CONV_NAMES = (
    "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
)
_ATEN_INT4_MM_OPS = frozenset((
    "_weight_int4pack_mm",
    "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_SPECIAL_METHOD_MAP = {
    "alias": "view",
    "_to_copy": "to",
    "to": "to",
    "detach": "detach",
    "clone": "clone",
    "contiguous": "contiguous",
    "copy_": "copy_",
    "view": "reshape",
    "_unsafe_view": "reshape",
    "reshape": "reshape",
    "t": "t",
    "transpose": "transpose",
    "is_pinned": "is_pinned",
    "_pin_memory": "pin_memory",
    "slice": "__getitem__",
    "index": "__getitem__",
}


def _lift_fresh(value):
    return value


def _embedding_renorm_(weight, indices, max_norm, norm_type):
    from jittor._runtime.dispatch import select_kernel
    from jittor.nn.functional.embedding import _renorm_rows

    from jittor._core.dtypes import dtype_name

    if weight.ndim != 2:
        raise RuntimeError(f"Expected 2-dimensional tensor, but got {weight.ndim}-dimensional "
                           "tensor for argument #1 'self' (while checking arguments for embedding_renorm_)")
    if dtype_name(indices.dtype) not in ("int32", "int64"):
        raise RuntimeError("Expected tensor for argument #2 'indices' to have one of the following "
                           f"scalar types: Long, Int; but got {indices.type()} instead "
                           "(while checking arguments for embedding_renorm_)")
    if not indices.numel() or not weight.shape[1]:
        weight._bump_inplace_version()
        return weight
    with jt.no_grad():
        rows = select_kernel("nn.embedding_renorm_indices", indices)(indices)
        try:
            _renorm_rows(weight, rows, max_norm, norm_type)
        except jt.JittorIndexError as error:
            # Avoid synchronizing device indices on the successful path.
            size = int(weight.shape[0])
            for index in rows.tolist():
                if not -size <= index < size:
                    raise IndexError(f"select(): index {index} out of range for tensor of size "
                                     f"{list(weight.shape)} at dimension 0") from error
            raise
    return weight


def _resolve_aten_eager_locked(torch_module, name):
    if name == "embedding_renorm_":
        return ("func", torch_module, _embedding_renorm_)
    if name == "lift_fresh":
        return ("func", torch_module, _lift_fresh)
    if name == "native_layer_norm_backward":
        return ("special", torch_module, None)
    if name not in SIGNATURES:
        return None
    if name in ATEN_NN_KERNEL_NAMES:
        return ("special", torch_module, None)
    if name in _ATEN_SPECIAL_OPS or name in _ATEN_FUNCTIONAL_OPS:
        fn = None
        if name == "select":
            fn = getattr(torch_module, "select", None)
            if not callable(fn):
                return None
        elif name in _ATEN_FUNCTIONAL_OPS:
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            target = name.removeprefix("native_").rstrip("_")
            fn = getattr(f_mod, target, None)
            if not callable(fn):
                return None
        elif name == "convolution":
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            if f_mod is None:
                return None
            fn = {k: getattr(f_mod, k, None) for k in _ATEN_CONV_NAMES}
            if not any(callable(v) for v in fn.values()):
                return None
        elif name in _ATEN_INT4_MM_OPS:
            fn = getattr(torch_module, "matmul", None)
            if not callable(fn):
                return None
        elif name in _ATEN_SPECIAL_METHOD_MAP:
            meth_name = _ATEN_SPECIAL_METHOD_MAP[name]
            tensor_cls = getattr(torch_module, "Tensor", None)
            meth = getattr(tensor_cls, meth_name, None) if tensor_cls is not None else None
            fn = (tensor_cls, meth, getattr(jt.Var, meth_name, None))
        return ("special", torch_module, fn)
    fn = getattr(torch_module, name, None)
    if callable(fn):
        return ("func", torch_module, fn)
    if not name.startswith("_"):
        tensor_cls = getattr(torch_module, "Tensor", None)
        meth = getattr(tensor_cls, name, None) if tensor_cls is not None else None
        if callable(meth):
            return ("method", torch_module, (tensor_cls, meth, getattr(jt.Var, name, None)))
    return None


def _aten_autograd_forward(aten_eager_call, eager_kind, torch_mod, op_name, fn_cap, overload="default"):
    if eager_kind == "func" and callable(fn_cap):
        return fn_cap
    if eager_kind == "special":
        if op_name in _ATEN_CONV_NAMES and callable(fn_cap):
            return fn_cap
        if op_name == "select":
            def _select(input, dim, index):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, dim, index), {})
            return _select
        if op_name == "linear":
            def _linear(input, weight, bias=None):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, weight, bias), {})
            return _linear
        if op_name == "embedding":
            def _embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (weight, indices, padding_idx, scale_grad_by_freq, sparse), {},
                )
            return _embedding
        if op_name == "convolution":
            def _convolution(input, weight, bias=None, stride=1, padding=0,
                             dilation=1, transposed=False, output_padding=0, groups=1):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (input, weight, bias, stride, padding, dilation, transposed, output_padding, groups), {},
                )
            return _convolution
        if op_name == "slice":
            def _slice(self, dim=0, start=0, end=None, step=1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim, start, end, step), {})
            return _slice
        if op_name == "transpose":
            def _transpose(self, dim0, dim1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim0, dim1), {})
            return _transpose
    return lambda *a, **kw: aten_eager_call(torch_mod, op_name, fn_cap, a, kw, overload=overload)


def _lookup_aten_registered(ns, name, overload):
    ops = object.__getattribute__(ns, "_ops")
    full = "%s.%s" % (name, overload)
    if full in ops:
        return ops[full]
    if overload == "default" and name in ops:
        return ops[name]
    return None


def _select_aten_packet_overload(base, ns, lock, args, kwargs):
    schemas = SIGNATURES.get(base, {})
    if ns is not None and lock is not None:
        from ..transaction import _call_locked
        # A custom default/out registration can exist even for a packet
        # with no corresponding built-in overload.
        candidate = "out" if kwargs.get("out") is not None else "default"
        if candidate not in schemas and _call_locked(
            lock, _lookup_aten_registered, ns, base, candidate
        ) is not None:
            return candidate
    if not schemas:
        return "default"
    return select_overload(base, args, kwargs)


def _aten_eager_overloads_locked(name):
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_locked(torch_module, name) is None:
        return []
    return list(SIGNATURES.get(name, {}))


def _is_aten_eager_overload(name, overload):
    return overload in SIGNATURES.get(name, {})


def _resolve_aten_eager_overload_locked(torch_module, name, overload):
    if not _is_aten_eager_overload(name, overload):
        return None
    return _resolve_aten_eager_locked(torch_module, name)


def _snapshot_aten_call(ns, name, overload, args, kwargs):
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return ("reg", reg, selected, reg._backward, reg._setup_context, reg._schema, None)
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            fn, bwd, setup, schema = reg._snapshot_call_locked(args, kwargs)
            return ("reg", reg, fn, bwd, setup, schema, None)
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return ("eager", None, None, None, None, None, ("none", torch_module, name, None))
    bwd = reg._backward if reg is not None else None
    setup = reg._setup_context if reg is not None else None
    schema = reg._schema if reg is not None else None
    return ("eager", reg, eager[2], bwd, setup, schema, (eager[0], torch_module, name, eager[2]))


def _select_aten_impl(ns, name, overload, args, kwargs):
    from .aten_eager import aten_eager_call
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return selected
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            return reg._select_impl_locked(args, kwargs)
        raise NotImplementedError(
            "operator aten::%s.%s has no kernel" % (name, overload)
        )
    if eager[0] == "func":
        return eager[2]
    fn_cap = eager[2]
    return _aten_autograd_forward(aten_eager_call, eager[0], torch_module, name, fn_cap, overload=overload)


def _aten_has_kernel_locked(ns, name, overload, k):
    key = _device_type_to_dispatch_key(str(k.name if hasattr(k, "name") else k))
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and key in reg._implementations:
        return True
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_overload_locked(torch_module, name, overload) is None:
        return False
    if key == "CPU":
        return overload in CPU_KERNELS[name]
    return key in _ATEN_EAGER_DISPATCH_KEYS


class _AtenOpOverloadProxy:
    """Cached overload identity for ``torch.ops.aten.<name>.<overload>``."""

    def __init__(self, name, overload, function=None, packet=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_overload", overload)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_packet", packet)
        object.__setattr__(self, "__name__", "%s.%s" % (name, overload))
        object.__setattr__(self, "__qualname__", "aten.%s.%s" % (name, overload))
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def _ns_and_lock(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is None:
            return None, None
        return (
            object.__getattribute__(packet, "_namespace_obj"),
            object.__getattribute__(packet, "_lock"),
        )

    def _registered_op(self):
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is None or lock is None:
            return None
        from ..transaction import _call_locked
        return _call_locked(
            lock,
            _lookup_aten_registered,
            ns,
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )

    @property
    def overloadpacket(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is not None:
            ns = object.__getattribute__(packet, "_namespace_obj")
            if ns is not None:
                return getattr(ns, object.__getattribute__(self, "_name"))
        return packet

    def __call__(self, /, *args, **kwargs):
        from .wrapper_subclass import dispatch_torch_dispatch
        from .aten_eager import aten_eager_call
        handled, result = dispatch_torch_dispatch(self, args, kwargs)
        if handled:
            return result
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            kind, reg, fn, backward, setup_context, schema, extra = _call_locked(
                lock, _snapshot_aten_call, ns, name, overload, args, kwargs
            )
            if kind == "reg":
                if backward is None:
                    return fn(*args, **kwargs)
                return _call_with_registered_autograd(
                    reg, fn, args, kwargs,
                    backward=backward, setup_context=setup_context, schema=schema,
                )
            eager_kind, torch_mod, op_name, fn_cap = extra
            if eager_kind == "none":
                raise AttributeError(f"torch.ops.aten.{op_name} has no eager implementation")
            if backward is None:
                args, kwargs = bind_eager(name, overload, args, kwargs)
                return aten_eager_call(torch_mod, op_name, fn_cap, args, kwargs, overload=overload)
            fwd = _aten_autograd_forward(
                aten_eager_call, eager_kind, torch_mod, op_name, fn_cap, overload=overload
            )
            return _call_with_registered_autograd(
                reg, fwd, args, kwargs,
                backward=backward, setup_context=setup_context, schema=schema,
            )
        return aten_eager_call(
            _library_state()["torch_module"],
            name,
            _resolve_aten_function(name),
            args,
            kwargs,
            overload=overload,
        )

    def select_impl(self, args=(), kwargs=None):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(
                lock, _select_aten_impl, ns, name, overload, args, kwargs
            )
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        fn = _resolve_aten_function(name)
        if fn is None:
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return fn

    @property
    def namespace(self):
        return "aten"

    @property
    def tags(self):
        reg = object.__getattribute__(self, "_registered_op")()
        return reg.tags if reg is not None else ()

    def has_kernel_for_dispatch_key(self, k):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(lock, _aten_has_kernel_locked, ns, name, overload, k)
        if not _is_aten_eager_overload(name, overload) or _resolve_aten_function(name) is None:
            return False
        key = str(k.name if hasattr(k, "name") else k)
        return _device_type_to_dispatch_key(key) in _ATEN_EAGER_DISPATCH_KEYS

    def __repr__(self):
        return "torch.ops.aten.%s.%s" % (
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )


class _AtenOpProxy:
    """A cached ``torch.ops.aten.<name>`` packet with stable overload proxies.

    Libraries reference aten overloads (``aten.linear.default``,
    ``aten.slice.Tensor``) as dictionary keys in subclass ``__torch_dispatch__``
    tables and invoke them directly on inner tensors. Caching both packets and
    per-overload proxies guarantees stable object identity, distinct hashes,
    and consistent ``__torch_dispatch__`` routing across dynamic registrations.
    """

    def __init__(self, name, function=None, namespace_obj=None, lock=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_overloads", {})
        object.__setattr__(self, "_namespace_obj", namespace_obj)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "__name__", str(name))
        object.__setattr__(self, "__qualname__", "aten.%s" % name)
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def __call__(self, /, *args, **kwargs):
        base = object.__getattribute__(self, "_name")
        ns = object.__getattribute__(self, "_namespace_obj")
        lock = object.__getattribute__(self, "_lock")
        ov = _select_aten_packet_overload(base, ns, lock, args, kwargs)
        return self.__getattr__(ov)(*args, **kwargs)

    def overloads(self):
        """Return eager and registered overload names without executing the operator.

        The proxy cache also contains names probed by dispatch tables. Such
        lookups do not register kernels or extend the operator schema.
        """
        base = object.__getattribute__(self, "_name")
        ns = object.__getattribute__(self, "_namespace_obj")
        lock = object.__getattribute__(self, "_lock")
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            def _collect():
                names = list(_aten_eager_overloads_locked(base))
                prefix = base + "."
                reg = sorted(
                    "default" if k == base else k[len(prefix):]
                    for k in object.__getattribute__(ns, "_ops")
                    if k == base or k.startswith(prefix)
                )
                for item in reg:
                    if item not in names:
                        names.append(item)
                return names
            return _call_locked(lock, _collect)
        return list(_aten_eager_overloads_locked(base))

    @property
    def op(self):
        return self.__call__

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.overloads()))

    def __getattr__(self, overload):
        if overload.startswith("__") and overload.endswith("__"):
            raise AttributeError(overload)
        overloads = object.__getattribute__(self, "_overloads")
        proxy = overloads.get(overload)
        if proxy is not None:
            return proxy
        name = object.__getattribute__(self, "_name")
        lock = object.__getattribute__(self, "_lock")
        ns = object.__getattribute__(self, "_namespace_obj")

        def resolve():
            # Already cached registrations retain their identity after rollback.
            if (name in SIGNATURES and not _is_aten_eager_overload(name, overload)
                    and (ns is None or _lookup_aten_registered(ns, name, overload) is None)):
                raise AttributeError(
                    f"The underlying op of 'aten.{name}' has no overload name '{overload}'"
                )
            return overloads.setdefault(
                overload, _AtenOpOverloadProxy(name, overload, None, self)
            )

        if lock is not None:
            from ..transaction import _call_locked
            return _call_locked(lock, resolve)
        return resolve()

    def __str__(self):
        return "aten.%s" % object.__getattribute__(self, "_name")

    def __repr__(self):
        return "torch.ops.aten.%s" % object.__getattribute__(self, "_name")


def _resolve_aten_call(name, args, kwargs):
    """Translate Python arguments only when there is a callback to receive them."""
    import jittor as jt
    from .tensor_state import compatibility_owner

    torch = compatibility_owner(jt)
    kwargs = dict(kwargs)
    name = {"multiply": "mul", "subtract": "sub", "divide": "div",
            "true_divide": "div"}.get(name, name)
    if not args and "input" in kwargs:
        args = (kwargs.pop("input"),)
    if "keepdims" in kwargs:
        keepdims_val = kwargs.pop("keepdims")
        if "keepdim" not in kwargs and keepdims_val is not None:
            kwargs["keepdim"] = bool(keepdims_val)
    if name in ("add", "sub", "mul", "div", "matmul"):
        if len(args) == 1 and "other" in kwargs:
            args += (kwargs.pop("other"),)
        if len(args) == 2 and name == "matmul":
            ranks = (args[0].ndim, args[1].ndim)
            name = {(2, 2): "mm", (1, 1): "dot", (2, 1): "mv",
                    (3, 3): "bmm"}.get(ranks, name)
        elif name in ("add", "mul") and len(args) == 2 and not isinstance(args[0], jt.Var):
            args = args[::-1]
    elif name in ("sum", "mean"):
        for alias in ("dims", "axis"):
            if alias in kwargs and "dim" not in kwargs:
                kwargs["dim"] = kwargs.pop(alias)
        if len(args) > 1 or "dim" in kwargs or "keepdim" in kwargs:
            dim = args[1] if len(args) > 1 else kwargs.pop("dim", None)
            keep = bool(args[2] if len(args) > 2 else kwargs.pop("keepdim", False))
            if isinstance(dim, int):
                dim = [dim]
            elif isinstance(dim, tuple):
                dim = list(dim)
            args = (args[0], dim, True) if keep else (args[0], dim)
    elif name in ("cat", "stack"):
        values = args[0] if args else kwargs.pop("tensors")
        dim = args[1] if len(args) > 1 else kwargs.pop("dim", kwargs.pop("axis", 0))
        args = (list(values), dim) if dim else (list(values),)
    elif name in ("view", "reshape", "permute", "expand") and len(args) > 1:
        shape = args[1] if isinstance(args[1], (tuple, list)) else args[1:]
        args = (args[0], list(shape))

    if name in ("add", "sub", "mul", "div"):
        overload = "out" if kwargs.get("out") is not None else "Tensor"
        if name == "div" and "rounding_mode" in kwargs:
            overload += "_mode"
    else:
        overload = _select_aten_packet_overload(name, None, None, args, kwargs)
    aten_op = getattr(getattr(torch.ops.aten, name), overload)
    return aten_op, args, kwargs
