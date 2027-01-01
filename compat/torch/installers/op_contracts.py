"""Lightweight public signature and dtype contracts for Torch operations."""
def _native_dtype_name(value):
    try:
        from jittor._core.dtypes import dtype_name
        return dtype_name(value.dtype)
    except (AttributeError, TypeError):
        return None


def _validate_bmm_contract(args, kwargs):
    """Apply the small, eager part of torch.bmm's signature contract."""
    if kwargs:
        values = list(args)
        for pos, name in enumerate(("input", "mat2")):
            if name in kwargs:
                if len(values) > pos:
                    raise TypeError("bmm received %s more than once" % name)
                values.append(kwargs[name])
        args = tuple(values)
    if len(args) < 2 or not all(hasattr(v, "ndim") for v in args[:2]):
        return args
    a, b = args[:2]
    if a.ndim != 3:
        raise RuntimeError("batch1 must be a 3D tensor")
    if b.ndim != 3:
        raise RuntimeError("batch2 must be a 3D tensor")
    if int(a.shape[0]) != int(b.shape[0]):
        raise RuntimeError(
            "Expected size for first two dimensions of batch2 tensor to be: "
            "[%d, %d] but got: [%d, %d]." %
            (int(a.shape[0]), int(a.shape[2]), int(b.shape[0]), int(b.shape[1])))
    da, db = _native_dtype_name(a), _native_dtype_name(b)
    if da == "bool" or db == "bool":
        device = getattr(getattr(a, "device", None), "type", "cpu")
        if device == "cuda":
            raise NotImplementedError('"baddbmm_cuda" not implemented for \'Bool\'')
        raise NotImplementedError('"bmm" not implemented for \'Bool\'')
    if da in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        if da != db:
            raise RuntimeError("expected mat1 and mat2 to have the same dtype")
        if getattr(getattr(a, "device", None), "type", "cpu") == "cuda":
            labels = {"int32": "Int", "uint8": "Byte", "int8": "Char"}
            raise NotImplementedError(
                '"baddbmm_cuda" not implemented for \'%s\'' % labels.get(da, da))
    return args


def _validate_index_add_contract(args, kwargs):
    values = list(args)
    if kwargs:
        for pos, name in enumerate(("input", "dim", "index", "source")):
            if name in kwargs:
                if len(values) > pos:
                    raise TypeError("index_add received %s more than once" % name)
                values.append(kwargs[name])
    if len(values) < 4 or not hasattr(values[0], "ndim"):
        return None
    target, dim, index, source = values[:4]
    if isinstance(dim, bool) or type(dim) is not int:
        raise TypeError("index_add_(): dim must be an integer")
    rank = target.ndim
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank:
        raise IndexError("Dimension out of range")
    if not hasattr(index, "ndim") or index.ndim != 1:
        raise RuntimeError("index_add_(): index must be a 1-D tensor")
    idx_dtype = _native_dtype_name(index)
    if idx_dtype not in ("int32", "int64"):
        _labels = {
            "float32": "Float", "float64": "Double", "float16": "Half",
            "bfloat16": "BFloat16", "bool": "Bool", "int8": "Char",
            "uint8": "Byte", "int16": "Short", "int32": "Int", "int64": "Long",
        }
        raise RuntimeError(
            "index_add_(): Expected dtype int32/int64 for index but got: %s"
            % _labels.get(idx_dtype, str(getattr(index, "dtype", idx_dtype)))
        )
    if source.ndim != rank:
        raise RuntimeError("index_add_(): source and destination must have the same rank")
    if int(index.shape[0]) != int(source.shape[axis]):
        raise RuntimeError("index_add_(): Number of indices (%d) should be equal to source.size(dim): (%d), for dim: %d" % (int(index.shape[0]), int(source.shape[axis]), axis))
    if any(int(source.shape[i]) != int(target.shape[i]) for i in range(rank) if i != axis):
        raise RuntimeError("index_add_(): source and destination must have the same slice shape")
    return axis


def _validate_index_fill_contract(args, kwargs):
    values = list(args)
    if kwargs:
        for pos, name in enumerate(("input", "dim", "index", "value")):
            if name in kwargs:
                if len(values) > pos:
                    raise TypeError("index_fill received %s more than once" % name)
                values.append(kwargs[name])
    if len(values) >= 3 and hasattr(values[2], "dtype"):
        if _native_dtype_name(values[2]) != "int64":
            raise IndexError("index_fill_(): Expected dtype int64 for index.")


def _validate_gather_contract(args, kwargs):
    values = list(args)
    if kwargs:
        for pos, name in enumerate(("input", "dim", "index")):
            if name in kwargs:
                if len(values) > pos:
                    raise TypeError("gather received %s more than once" % name)
                values.append(kwargs[name])
    if len(values) < 3 or not hasattr(values[0], "ndim"):
        return args
    x, dim, index = values[:3]
    if type(dim) is not int:
        input_name = "Tensor" if hasattr(x, "dtype") else type(x).__name__
        index_name = "Tensor" if hasattr(index, "dtype") else type(index).__name__
        raise TypeError("gather() received an invalid combination of arguments - got (%s, %s, %s)" % (input_name, type(dim).__name__, index_name))
    if not hasattr(index, "dtype"):
        return args
    dtype = _native_dtype_name(index)
    if dtype not in ("int32", "int64"):
        raise RuntimeError("gather(): Expected dtype int32/int64 for index")
    if x.ndim == 0:
        if dim != 0 or index.ndim != 0:
            raise IndexError("Dimension out of range")
        if not getattr(index, "_is_meta", False) and int(index.item()) != 0:
            raise RuntimeError("index 0 is out of bounds for dimension 0 with size 1")
        return args
    ndim = x.ndim
    if dim < -ndim or dim >= ndim:
        raise IndexError("Dimension out of range (expected to be in range of [%d, %d], but got %d)" % (-ndim, ndim - 1, dim))
    d = dim + ndim if dim < 0 else dim
    x_dev = getattr(getattr(x, "device", None), "type", "cpu")
    idx_dev = getattr(getattr(index, "device", None), "type", "cpu")
    # CPU gather validates bounds directly against host memory without building
    # reduction graphs; accelerator tensors rely on device-side guards with zero
    # host synchronization on valid paths.
    if (x_dev == "cpu" and idx_dev == "cpu"
            and index.numel() and not getattr(index, "_is_meta", False)):
        arr = index.numpy()
        size = int(x.shape[d])
        lo = int(arr.min())
        hi = int(arr.max())
        if lo < 0 or hi >= size:
            bad = lo if lo < 0 else hi
            raise RuntimeError(
                "index %d is out of bounds for dimension %d with size %d"
                % (bad, d, size)
            )
    return args



def _cast_bmm_integer_result(result, args):
    if args and hasattr(args[0], "dtype"):
        dtype_name = _native_dtype_name(args[0])
        if dtype_name in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
            return result.cast(dtype_name)
    return result


def _validate_native_contract(op, args, kwargs):
    if op == "bmm":
        _validate_bmm_contract(args, kwargs)
    elif op == "gather":
        _validate_gather_contract(args, kwargs)
        if len(args) >= 3 and hasattr(args[0], "ndim") and args[0].ndim == 0:
            return args[0].clone()
    elif op == "index_fill":
        _validate_index_fill_contract(args, kwargs)
    elif op == "index_add":
        _validate_index_add_contract(args, kwargs)
    return None


def _normalize_sigmoid_kwargs(kwargs):
    values = dict(kwargs)
    out = values.pop("out", None)
    if values:
        raise TypeError("sigmoid() got an unexpected keyword argument '%s'" % next(iter(values)))
    return out, values
