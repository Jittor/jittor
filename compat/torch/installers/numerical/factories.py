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
    if low is None:
        if high is None:
            raise TypeError("randint_like() missing required argument 'high'")
        low = 0
    elif high is None:
        low, high = 0, low
    context = get_install_context(jt)
    owner = context.target_namespace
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
        # jt.randint_like takes the reference's device and dtype; the
        # frontend scope above applies an explicit `device=` over the top.
        result = jt.randint_like(input, int(low), int(high))
    if dtype is not None:
        result = result.cast(_dtype_to_str(dtype))
    if requires_grad:
        result.requires_grad_(True)
        _torch_register_leaf(result)
    return result
