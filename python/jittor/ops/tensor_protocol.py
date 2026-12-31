"""Tensor protocol tensor operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
import builtins as _builtins
from jittor_core import Var, ops as _native_ops
from .._core.var import _logical_device_spelling

def __copy__(x):
    return x.copy().detach()


def __deepcopy__(x,memo):
    result = x.copy().detach()
    memo[id(x)]=result
    return result


def __len__(x):
    if len(x.shape) == 0:
        raise TypeError("len() of a 0-d tensor")
    return x.shape[0]


def __iter__(x):
    result = []
    for i in range(x.shape[0]):
        result.append(x[i])
    return result.__iter__()


def __contains__(x, key):
    if not isinstance(key, (Var, int, float, bool, complex, np.number, np.bool_)):
        raise RuntimeError(
            f"Tensor.__contains__ only supports Tensor or scalar, but you passed in a {type(key)}."
        )
    res = x == key
    if isinstance(res, bool):
        return res
    return bool(res.any())


def new(x, *args):
    import jittor as jt
    if len(args) != 1 or isinstance(args[0], int):
        return jt.empty(args, x.dtype)
    return jt.array(args[0]).cast(x.dtype)


def __index__(x):
    if int(x.numel()) != 1 or not (x.dtype.is_int() or x.dtype.is_bool()):
        raise TypeError("only integer tensors of a single element can be converted to an index")
    if x.placement_backend in (1, 2):
        from jittor._runtime.host_cache import try_index_from_view

        index = try_index_from_view(x)
        if index is not None:
            return index
    return int(x.item())


def _cached_tolist(x):
    # Floating point lists never use the integer iteration cache. Keep
    # this common case off the lazy import and storage validation path.
    if not x.dtype.is_float() and x.ndim == 1 and x.placement_backend in (1, 2):
        from jittor._runtime.host_cache import try_small_tolist

        return try_small_tolist(x)
    return None


def tolist(x):
    cached = _cached_tolist(x)
    return cached if cached is not None else x.numpy().tolist()


def contiguous(x): return _native_ops.contiguous(x)


def clone(x):
    """Return a copy of ``x`` with storage of its own, as ``torch.Tensor.clone``.

    The native ``clone`` op is a storage view: ``detach`` and ``start_grad``
    are built on it and must stay free. A view shares its source's memory, so
    in-place kernels also rewrote "snapshots" taken with it -- the fused CUDA
    SGD writes parameters and momentum buffers through raw pointers, and a
    ``state_dict`` cloned for a checkpoint then restored the state of a later
    step. Gradients flow through the copy unchanged.
    """
    if not x._storage_is_contiguous():
        # `contiguous` already gathers the view into a new allocation.
        return _native_ops.contiguous(x)
    return _native_ops.copy(x)


def cpu(x):
    """Return ``x`` in host memory with explicit CPU placement."""
    if x.placement_backend == 0 and x.location() != "device":
        return x
    return x._copy_to_cpu()


def _device_spec(value):
    """Return ``(kind, index)`` for a torch-style device spelling."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.lower().replace("torch.", "")
        head, sep, tail = text.partition(":")
        if head not in ("cpu", "cuda", "npu"):
            return None
        if head == "cpu":
            if sep and tail not in ("", "0"):
                raise RuntimeError("CPU device does not accept index " + tail)
            return head, None
        if not sep:
            return head, None
        try:
            return head, int(tail)
        except ValueError as exc:
            raise RuntimeError("Invalid device: " + value) from exc
    kind = getattr(value, "type", None)
    if kind in ("cpu", "cuda", "npu"):
        index = getattr(value, "index", None)
        return kind, None if index is None else int(index)
    return None


def _dtype_spec(value):
    import jittor as jt
    import jittor_utils
    if value is None or isinstance(value, (bool, np.bool_, Var)):
        return None
    if isinstance(value, str):
        if _device_spec(value) is not None:
            return None
        candidate = _jittor_dtype_name(value)
    elif isinstance(value, jt.NanoString) or callable(value):
        candidate = value
    else:
        # Match torch.dtype / np.dtype objects on `.name` without importing
        # from the compatibility layer, then validate through the core dtype
        # checker so operator names (e.g. "sqrt") are rejected.
        name = getattr(value, "name", None)
        if not isinstance(name, str):
            return None
        candidate = _jittor_dtype_name(name)
    try:
        return jt.core._checked_dtype_name(candidate)
    except (RuntimeError, TypeError, jittor_utils.cc.JittorTypeError):
        return None


def _var_device_spelling(var):
    """The logical ``"cpu"``/``"cuda:N"``/``"npu:N"`` ``x.to(other)`` copies."""
    return _logical_device_spelling(var)


def _parse_to(args, kwargs):
    allowed = {"device", "dtype", "non_blocking", "copy"}
    unknown = set(kwargs) - allowed
    if unknown:
        raise TypeError("to() got unexpected keyword argument %r" % sorted(unknown)[0])

    target_device = kwargs.get("device")
    target_dtype = kwargs.get("dtype")
    device_given = "device" in kwargs and target_device is not None
    dtype_given = "dtype" in kwargs and target_dtype is not None
    copy = _builtins.bool(kwargs.get("copy", False))

    positional = list(args)
    if positional:
        first = positional.pop(0)
        if isinstance(first, Var):
            if device_given or dtype_given:
                raise TypeError("to(other) cannot be combined with device or dtype")
            target_dtype = _jittor_dtype_name(first.dtype)
            dtype_given = True
            target_device = _var_device_spelling(first)
            device_given = target_device is not None
        elif first is None:
            if device_given:
                raise TypeError("to() received device twice")
            if positional and not isinstance(positional[0], (bool, np.bool_)):
                second = positional.pop(0)
                if second is not None:
                    if dtype_given:
                        raise TypeError("to() received dtype twice")
                    target_dtype = second
                    dtype_given = True
        else:
            first_device = _device_spec(first)
            first_dtype = _dtype_spec(first) if first_device is None else None
            if first_device is not None:
                if device_given:
                    raise TypeError("to() received device twice")
                target_device = first
                device_given = True
                if positional and not isinstance(positional[0], (bool, np.bool_)):
                    second = positional.pop(0)
                    if second is not None:
                        if dtype_given:
                            raise TypeError("to() received dtype twice")
                        target_dtype = second
                        dtype_given = True
            elif first_dtype is not None:
                if dtype_given:
                    raise TypeError("to() received dtype twice")
                target_dtype = first_dtype
                dtype_given = True
                if positional and not isinstance(positional[0], (bool, np.bool_)):
                    second = positional.pop(0)
                    if second is not None:
                        if _device_spec(second) is None:
                            raise TypeError(
                                "to() expected device after dtype, got %r" % (second,))
                        if device_given:
                            raise TypeError("to() received device twice")
                        target_device = second
                        device_given = True
            else:
                if isinstance(first, str):
                    raise TypeError(
                        "to() expected a device, dtype, or Var, got %r; devices are "
                        "spelled 'cpu', 'cuda'/'cuda:N' and 'npu'/'npu:N'"
                        % (first,))
                raise TypeError("to() expected a device, dtype, or Var")

    # Remaining positional arguments are torch's non_blocking and copy flags.
    if len(positional) > 2 or _builtins.any(
            not isinstance(v, (bool, np.bool_)) for v in positional):
        raise TypeError("invalid positional arguments for to()")
    if len(positional) >= 1 and "non_blocking" in kwargs:
        raise TypeError("to() got multiple values for argument 'non_blocking'")
    if len(positional) >= 2:
        if "copy" in kwargs:
            raise TypeError("to() got multiple values for argument 'copy'")
        copy = _builtins.bool(positional[1])

    parsed_dtype = None
    if dtype_given:
        parsed_dtype = _dtype_spec(target_dtype)
        if parsed_dtype is None:
            raise TypeError(
                "to() expected dtype to be a valid dtype spelling, got %r"
                % (target_dtype,))
    if device_given and _device_spec(target_device) is None:
        raise TypeError("to() expected device to be cpu, cuda, or npu")
    return target_device if device_given else None, parsed_dtype, copy


#: `_parse_to`'s answer for a lone positional spelling, by the spelling: a
#: string or a Jittor dtype function, both of which it answers from the value
#: alone. `x.to("cuda")` and `x.to(jt.float32)` are the common calls, and
#: parsing them was most of what `to` cost. Bounded; a spelling it rejects is
#: never stored, so it raises again on every call.
_TO_SPELLINGS = {}
_BUILTIN_FUNCTION = type(len)
_MODULE = type(np)


def _cacheable_spelling(value):
    # A builtin bound to an instance (`x.numpy`) would keep that instance alive
    # in the table; the dtype functions are module-level builtins.
    cls = value.__class__
    return cls is str or (cls is _BUILTIN_FUNCTION
                          and getattr(value, "__self__", None).__class__ is _MODULE)


def to(x, *args, **kwargs):
    """Convert dtype and/or device using torch's order-independent signature."""
    if not kwargs and len(args) == 1 and _cacheable_spelling(args[0]):
        parsed = _TO_SPELLINGS.get(args[0])
        if parsed is None:
            parsed = _parse_to(args, kwargs)
            if len(_TO_SPELLINGS) < 256:
                _TO_SPELLINGS[args[0]] = parsed
        device, dtype, copy = parsed
    else:
        device, dtype, copy = _parse_to(args, kwargs)
    device_target = None
    if device is not None:
        kind, index = _device_spec(device)
        if kind in ("cuda", "npu") and index is None and int(x.device_id) >= 0:
            index = int(x.device_id)
        device_target = (kind, index)
    out = x
    if dtype is not None and _jittor_dtype_name(out.dtype) != dtype:
        out = out.cast(dtype)
    if device_target is not None:
        kind, index = device_target
        if kind == "cpu":
            out = cpu(out)
        elif kind == "cuda":
            out = cuda(out, index)
        else:
            out = npu(out, index)
    if copy and out is x:
        out = x.clone()
    return out


def from_torch(x):
    '''
    Convert torch Tensor to Jittor Var
    '''
    return Var(x.cpu().numpy())


def peek_s(x):
    import jittor as jt
    if isinstance(x, Var):
        return x.peek()
    if isinstance(x, (list, tuple)):
        res = "["
        for a in x:
            res += jt.misc.peek_s(a)
            res += ", "
        res += "]"
        return res
    if isinstance(x, dict):
        res = "{"
        for a in x:
            res += a
            res += ":"
            res += jt.misc.peek_s(x[a])
            res += ", "
        res += "}"
        return res
    if isinstance(x, str):
        return x
    return x.__class__.__name__


def peek(x):
    import jittor as jt
    print(jt.misc.peek_s(x))


def _accelerator_index(x, device, expected_kind=None):
    import jittor as jt
    if device is None:
        index = _builtins.int(getattr(x, "device_id", -1))
        if index >= 0:
            return index
        cur_fn = getattr(jt.core, "current_device", None)
        index = _builtins.int(cur_fn()) if cur_fn is not None else 0
        return index if index >= 0 else 0
    spec = _device_spec(device)
    if spec is not None:
        kind, index = spec
        if expected_kind is not None:
            if kind != expected_kind:
                raise RuntimeError(
                    "expected a %s device, got %s" % (expected_kind, device))
        elif kind not in ("cuda", "npu"):
            raise RuntimeError("expected an accelerator device, got " + str(device))
        if index is None:
            return _accelerator_index(x, None, expected_kind=expected_kind)
        if index < 0:
            raise RuntimeError("accelerator device index must be non-negative")
        return index
    if getattr(device, "type", None) is not None:
        raise RuntimeError(
            "expected a %s device, got %s" % (expected_kind or "accelerator", device))
    if isinstance(device, (int, np.integer)) and not isinstance(device, (bool, np.bool_)):
        index = _builtins.int(device)
        if index < 0:
            raise RuntimeError("accelerator device index must be non-negative")
        return index
    index = getattr(device, "index", None)
    if isinstance(index, int) and not isinstance(index, bool):
        if index < 0:
            raise RuntimeError("accelerator device index must be non-negative")
        return index
    raise RuntimeError("Invalid accelerator device: " + str(device))


def cuda(x, device=None):
    import jittor as jt
    index = _accelerator_index(x, device, expected_kind="cuda")
    if getattr(jt.compiler, "has_acl", False):
        raise RuntimeError("CUDA backend is unavailable")
    if not getattr(jt, "has_cuda", False):
        raise RuntimeError("CUDA backend is unavailable")
    count_fn = getattr(jt.core, "get_device_count", None)
    if count_fn is None or _builtins.int(count_fn()) <= 0:
        raise RuntimeError("CUDA backend is unavailable")
    return x.to_device(index)


def npu(x, device=None):
    import jittor as jt
    index = _accelerator_index(x, device, expected_kind="npu")
    if not getattr(jt.compiler, "has_acl", False):
        raise RuntimeError(
            "NPU backend is unavailable; cannot move tensor to npu:%d" % index)
    return x.to_device(index)
