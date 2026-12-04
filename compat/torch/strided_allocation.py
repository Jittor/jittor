"""Exact allocation layouts built from owned storage and native basic views.

No gather or copied tensor stands in for strided storage. Real allocation is
bounded to nonoverlapping divisible layouts; Meta uses the native metadata view.
"""
import operator


def _dimensions(values, name):
    values = tuple(values)
    if any(isinstance(value, bool) for value in values):
        raise TypeError(name + " must contain integers, not bool")
    return tuple(operator.index(value) for value in values)


def empty_strided(torch, size, stride, *, dtype=None, layout=None, device=None,
                  requires_grad=False, pin_memory=False):
    sizes, strides = _dimensions(size, "size"), _dimensions(stride, "stride")
    if len(sizes) != len(strides):
        raise RuntimeError("dimensionality of sizes must match dimensionality of strides")
    if any(value < 0 for value in sizes + strides):
        raise RuntimeError("empty_strided requires nonnegative sizes and strides")
    if layout is not None and layout != torch.strided:
        raise NotImplementedError("empty_strided only supports strided layout")
    if type(requires_grad) is not bool or type(pin_memory) is not bool:
        raise TypeError("requires_grad and pin_memory must be bool")
    span = 0 if 0 in sizes else 1 + sum((size - 1) * step for size, step in zip(sizes, strides))
    if span > (1 << 63) - 1:
        raise RuntimeError("empty_strided storage span overflows int64")
    if pin_memory:
        raise NotImplementedError("empty_strided pinned allocation is not supported")
    logical = torch.device(torch.get_default_device() if device is None else device)
    if logical.type == "meta":
        import jittor as jt
        backing = torch.empty((span,), dtype=dtype, device=logical)
        from .frontend import tensor_frontend
        with tensor_frontend(torch.Tensor, device="meta"):
            result = jt.core.meta_strided_view(backing, list(sizes), list(strides), 0)
    elif not sizes or 0 in sizes:
        result = torch.empty(sizes, dtype=dtype, device=device, pin_memory=pin_memory)
    else:
        extent = 1
        for step, size in sorted(zip(strides, sizes)):
            if size > 1:
                if step < extent:
                    raise NotImplementedError("empty_strided overlapping real layouts are unsupported")
                extent += (size - 1) * step
        order = sorted(range(len(sizes)), key=lambda axis: -strides[axis])
        steps = [strides[axis] for axis in order]
        if steps[-1] <= 0 or any(left % right for left, right in zip(steps, steps[1:])):
            raise NotImplementedError("empty_strided layout needs a general strided allocator")
        physical = [sizes[order[0]]] + [left // right for left, right in zip(steps, steps[1:])]
        # A trailing physical dimension also expresses positive inner strides.
        physical.append(steps[-1])
        if any(sizes[axis] > physical[index] for index, axis in enumerate(order)):
            raise NotImplementedError("empty_strided layout cannot be represented by basic views")
        backing = torch.empty(tuple(physical), dtype=dtype, device=device, pin_memory=pin_memory)
        result = backing[tuple(slice(0, sizes[axis]) for axis in order) + (0,)]
        if order != list(range(len(sizes))):
            result = result.permute(*(order.index(axis) for axis in range(len(sizes))))
    if tuple(result.shape) != sizes or tuple(result.stride()) != strides or result.storage_offset() != 0:
        raise NotImplementedError("empty_strided could not preserve the exact requested layout")
    result = result.detach()
    if requires_grad:
        result.requires_grad_(True)
    return result
