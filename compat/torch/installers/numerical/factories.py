"""Torch numerical factories operations."""

def randint_like(input, low=None, high=None, dtype=None, device=None,
                 requires_grad=False, **kwargs):
    """Sample integer values with the shape, dtype and **device** of ``input``.

    It used to build the sample with a bare ``jt.randint(low, high, shape)``,
    which allocates on the *ambient* device and ignores ``device=`` entirely:
    ``torch.randint_like(x_on_cuda2, 0, 4).device`` was ``cuda:0``. Every
    other member of the ``*_like`` family preserves the reference tensor's
    device (``jt.randint_like`` does it natively with ``device_scope_like``,
    and ``_invoke_factory`` passes ``like=`` to the placement resolver); this
    one was the hole, and on a rank whose ambient device is not the tensor's
    it is a sample on one card indexed against another.

    The dtype rule is torch's: the result carries ``input``'s dtype unless
    ``dtype=`` names another. ``requires_grad`` is honoured rather than
    accepted and dropped.
    """
    from . import (
        _dtype_to_str,
        jt,
    )
    from ...context import get_install_context
    from ...frontend import tensor_frontend
    from ...nested import _torch_register_leaf
    from ...tensor_layout import memory_format as _MemoryFormat
    context = get_install_context(jt)
    owner = context.target_namespace
    memory_format = kwargs.get("memory_format")
    if memory_format is not None and type(memory_format) is not _MemoryFormat:
        from ..compat_final_batch45 import validate_factory_memory_format
        pos_args = [input]
        if low is not None:
            pos_args.append(low)
        if high is not None:
            pos_args.append(high)
        err_kw = dict(kwargs)
        if dtype is not None:
            err_kw["dtype"] = dtype
        if device is not None:
            err_kw["device"] = device
        if requires_grad:
            err_kw["requires_grad"] = requires_grad
        validate_factory_memory_format("randint_like", memory_format, args=pos_args, kwargs=err_kw)
    if low is None:
        if high is None:
            raise TypeError("randint_like() missing required argument 'high'")
        low = 0
    elif high is None:
        low, high = 0, low
    if type(low) is not int or type(high) is not int:
        raise TypeError("randint_like(): low and high must be int")
    if low >= high:
        raise RuntimeError(
            "random_ expects 'from' to be less than 'to', but got from=%d >= to=%d"
            % (low, high))
    if type(dtype) is type:
        dtype = {
            bool: owner.bool, int: owner.int64, float: owner.float64,
            complex: owner.complex128,
        }.get(dtype, dtype)
    if dtype is not None and not isinstance(dtype, owner.dtype):
        raise TypeError("randint_like(): dtype must be torch.dtype")
    target_dtype = dtype if dtype is not None else input.dtype
    target_name = _dtype_to_str(target_dtype, require_compute=False)
    bounds = {
        "int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767),
        "uint16": (0, 65535), "int32": (-(1 << 31), (1 << 31) - 1),
        "uint32": (0, (1 << 32) - 1), "int64": (-(1 << 63), (1 << 63) - 1),
        "uint64": (0, (1 << 64) - 1), "bool": (0, 1),
    }
    if target_name.startswith("complex"):
        raise RuntimeError("check_random_bounds handles only integral, floating-point and boolean types")
    if target_name in bounds:
        lo, hi = bounds[target_name]
        if low < lo:
            raise RuntimeError("from is out of bounds for %s" % target_name)
        if high - 1 > hi:
            raise RuntimeError("to - 1 is out of bounds for %s" % target_name)
    dev_type = (
        getattr(device, "type", str(device).split(":", 1)[0])
        if device is not None else None
    )
    target_meta = (dev_type == "meta") or (
        device is None and getattr(input, "_is_meta", False)
    )
    if target_meta:
        layout = kwargs.pop("layout", None)
        pin_memory = kwargs.pop("pin_memory", False)
        memory_format = kwargs.pop("memory_format", None)
        if kwargs:
            raise TypeError(
                "randint_like() got an unexpected keyword argument %r"
                % (sorted(kwargs)[0],)
            )
        if layout not in (None, getattr(owner, "strided", None)):
            raise NotImplementedError("meta construction currently supports strided tensors")
        if pin_memory:
            raise RuntimeError("meta tensors cannot use pinned host memory")
        low_i, high_i = int(low), int(high)
        if low_i >= high_i:
            raise RuntimeError(
                "random_ expects 'from' to be less than 'to', but got from=%d >= to=%d"
                % (low_i, high_i)
            )
        from ...tensor_layout import make_meta_tensor, resolve_meta_strides
        shape = tuple(int(d) for d in input.shape)
        src_strides = (
            tuple(int(s) for s in input._storage_strides())
            if isinstance(input, jt.Var) else None
        )
        target_ds = _dtype_to_str(dtype if dtype is not None else input.dtype)
        strides = resolve_meta_strides(
            shape, src_strides=src_strides, memory_format=memory_format,
        )
        with tensor_frontend(owner.Var, device="meta", like=input):
            result = make_meta_tensor(
                shape, target_ds, strides=strides, requires_grad=bool(requires_grad),
            )
        if requires_grad:
            _torch_register_leaf(result)
        return result
    with tensor_frontend(owner.Var, device=device,
                         like=None if device is not None else input):
        result = jt.randint(low, high, input.shape, target_name)
        from ..factories import _format_constant_like
        result = _format_constant_like(result, input, memory_format)
    if not requires_grad:
        result = result.detach()
    if requires_grad:
        result.requires_grad_(True)
        _torch_register_leaf(result)
    return result
