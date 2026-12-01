"""Eager execution helpers for unregistered ``torch.ops.aten.<name>`` proxies."""


def aten_eager_call(torch_mod, name, function, args, kwargs):
    """Execute a standard unregistered ``torch.ops.aten.<name>`` on plain tensors."""
    if name == "linear":
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        return torch_mod.nn.functional.linear(args[0], args[1], bias)
    if name == "embedding":
        weight, indices = args[0], args[1]
        padding_idx = args[2] if len(args) > 2 else kwargs.get("padding_idx", -1)
        scale_grad = args[3] if len(args) > 3 else kwargs.get("scale_grad_by_freq", False)
        sparse = args[4] if len(args) > 4 else kwargs.get("sparse", False)
        if padding_idx is not None and int(padding_idx) < 0:
            padding_idx = None
        return torch_mod.nn.functional.embedding(
            indices, weight, padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad, sparse=sparse,
        )
    if name == "slice":
        x = args[0]
        dim = int(args[1]) if len(args) > 1 else int(kwargs.get("dim", 0))
        start = args[2] if len(args) > 2 else kwargs.get("start", 0)
        end = args[3] if len(args) > 3 else kwargs.get("end", None)
        step = int(args[4]) if len(args) > 4 else int(kwargs.get("step", 1))
        if dim < 0:
            dim += x.ndim
        if start is None:
            start = 0
        if end is not None and int(end) >= 9223372036854775807:
            end = None
        sl = [slice(None)] * x.ndim
        sl[dim] = slice(int(start), None if end is None else int(end), step)
        return x[tuple(sl)]
    if name == "select":
        return torch_mod.select(args[0], int(args[1]), int(args[2]))
    if name == "index":
        x, indices = args[0], args[1]
        idx_tuple = tuple(slice(None) if idx is None else idx for idx in indices)
        return x[idx_tuple]
    if name == "alias":
        return args[0].view(tuple(args[0].shape))
    if name in ("_to_copy", "to"):
        clean_kw = {k: v for k, v in kwargs.items()
                    if k not in ("layout", "memory_format", "pin_memory")}
        return args[0].to(*args[1:], **clean_kw)
    if name == "detach":
        return args[0].detach()
    if name == "clone":
        return args[0].clone(**kwargs)
    if name == "contiguous":
        return args[0].contiguous()
    if name == "copy_":
        return args[0].copy_(*args[1:], **kwargs)
    if name in ("view", "_unsafe_view", "reshape"):
        return args[0].reshape(tuple(args[1]))
    if name == "t":
        return args[0].t()
    if name == "transpose":
        return args[0].transpose(int(args[1]), int(args[2]))
    if name == "is_pinned":
        return args[0].is_pinned()
    if name == "_pin_memory":
        return args[0].pin_memory()
    if function is not None:
        return function(*args, **kwargs)
    if not args or not hasattr(args[0], name):
        raise AttributeError(
            "torch.ops.aten.%s has no eager function and no method on its "
            "first argument" % name)
    return getattr(args[0], name)(*args[1:], **kwargs)
