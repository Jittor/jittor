"""Eager execution helpers for unregistered ``torch.ops.aten.<name>`` proxies."""
import jittor as jt


def _convert_weight_to_int4pack(w_u8, inner_k_tiles):
    """Pack ``(N, K // 2)`` uint8 nibbles into ``(N/8, K/(16*ikt), 32, ikt/2)`` int32 tiles."""
    ikt = int(inner_k_tiles)
    if w_u8.ndim != 2:
        raise ValueError("_convert_weight_to_int4pack expects a 2D uint8 tensor")
    n, k_half = int(w_u8.shape[0]), int(w_u8.shape[1])
    k = k_half * 2
    if n % 8 != 0 or k % (ikt * 16) != 0 or ikt % 2 != 0:
        raise ValueError(
            "Incompatible shape (%d, %d) for inner_k_tiles=%d" % (n, k, ikt)
        )
    n8 = n // 8
    kt = k // (ikt * 16)
    half_ikt = ikt // 2
    tiled = (
        w_u8.reshape(n8, 8, kt, ikt * 8)
        .permute(0, 2, 1, 3)
        .reshape(n8, kt, 32, half_ikt, 4)
        .int64()
    )
    u32 = (
        tiled[..., 0]
        + tiled[..., 1] * 256
        + tiled[..., 2] * 65536
        + tiled[..., 3] * 16777216
    )
    return jt.ternary(u32 >= 2147483648, u32 - 4294967296, u32).int32()


def _unpack_int4pack_tiles(qdata):
    """Unpack ``(N/8, K/(16*ikt), 32, ikt/2)`` int32 tiles to ``(N, K)`` uint4 int32."""
    n8, kt, _, half_ikt = (int(d) for d in qdata.shape)
    ikt = half_ikt * 2
    n = n8 * 8
    k_half = kt * ikt * 8
    q64 = qdata.int64()
    u32 = jt.ternary(q64 < 0, q64 + 4294967296, q64)
    b0 = u32 % 256
    b1 = (u32 // 256) % 256
    b2 = (u32 // 65536) % 256
    b3 = (u32 // 16777216) % 256
    bytes_u8 = (
        jt.stack([b0, b1, b2, b3], dim=-1)
        .reshape(n8, kt, 8, ikt * 8)
        .permute(0, 2, 1, 3)
        .reshape(n, k_half)
    )
    hi = bytes_u8 // 16
    lo = bytes_u8 % 16
    return jt.stack([hi, lo], dim=-1).reshape(n, k_half * 2)


def _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros):
    """TinyGEMM dequantize ``(w_int - 8) * scale + zero`` and multiply ``act @ w^T``."""
    n, k = int(w_int.shape[0]), int(w_int.shape[1])
    gs = int(groupsize)
    n_groups = k // gs
    target_dtype = act.dtype
    s = scales.cast(target_dtype).reshape(n, n_groups, 1)
    z = zeros.cast(target_dtype).reshape(n, n_groups, 1)
    w_deq = ((w_int.cast(target_dtype).reshape(n, n_groups, gs) - 8.0) * s + z).reshape(n, k)
    return torch_mod.matmul(act, w_deq.transpose(0, 1)).cast(target_dtype)


def _weight_int4pack_mm(torch_mod, act, qdata, groupsize, scale_and_zero):
    w_int = _unpack_int4pack_tiles(qdata)
    scales = scale_and_zero[:, :, 0].transpose(0, 1)
    zeros = scale_and_zero[:, :, 1].transpose(0, 1)
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros)


def _convert_weight_to_int4pack_for_cpu(w_i32, inner_k_tiles):
    del inner_k_tiles
    w64 = w_i32.int64()
    return ((w64[:, ::2] * 16) + (w64[:, 1::2] % 16)).uint8()


def _weight_int4pack_mm_for_cpu(torch_mod, act, qdata_u8, groupsize, scale_and_zero):
    b = qdata_u8.int64()
    hi = b // 16
    lo = b % 16
    n, k_half = int(b.shape[0]), int(b.shape[1])
    w_int = jt.stack([hi, lo], dim=-1).reshape(n, k_half * 2)
    scales = scale_and_zero[:, :, 0].transpose(0, 1)
    zeros = scale_and_zero[:, :, 1].transpose(0, 1)
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros)


def _weight_int4pack_mm_with_scales_and_zeros(torch_mod, act, qdata, groupsize, scales, zeros):
    w_int = _unpack_int4pack_tiles(qdata) if qdata.ndim == 4 else qdata
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros)


def aten_eager_call(torch_mod, name, function, args, kwargs):
    """Execute a standard unregistered ``torch.ops.aten.<name>`` on plain tensors."""
    if name == "linear":
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        return torch_mod.nn.functional.linear(args[0], args[1], bias)
    if name in ("conv1d", "conv2d", "conv3d",
                "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        return getattr(torch_mod.nn.functional, name)(*args, **kwargs)
    if name == "convolution":
        inp, weight = args[0], args[1]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
        padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
        dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
        transposed = bool(args[6]) if len(args) > 6 else bool(kwargs.get("transposed", False))
        output_padding = args[7] if len(args) > 7 else kwargs.get("output_padding", 0)
        groups = args[8] if len(args) > 8 else kwargs.get("groups", 1)
        spatial_ndim = int(weight.ndim) - 2
        if transposed:
            return getattr(torch_mod.nn.functional, f"conv_transpose{spatial_ndim}d")(
                inp, weight, bias, stride, padding, output_padding, groups, dilation
            )
        return getattr(torch_mod.nn.functional, f"conv{spatial_ndim}d")(
            inp, weight, bias, stride, padding, dilation, groups
        )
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
    if name == "_convert_weight_to_int4pack":
        return _convert_weight_to_int4pack(args[0], args[1])
    if name == "_weight_int4pack_mm":
        return _weight_int4pack_mm(torch_mod, args[0], args[1], args[2], args[3])
    if name == "_convert_weight_to_int4pack_for_cpu":
        return _convert_weight_to_int4pack_for_cpu(args[0], args[1])
    if name == "_weight_int4pack_mm_for_cpu":
        return _weight_int4pack_mm_for_cpu(torch_mod, args[0], args[1], args[2], args[3])
    if name == "_weight_int4pack_mm_with_scales_and_zeros":
        return _weight_int4pack_mm_with_scales_and_zeros(
            torch_mod, args[0], args[1], args[2], args[3], args[4],
        )
    if function is not None:
        return function(*args, **kwargs)
    if not args or not hasattr(args[0], name):
        raise AttributeError(
            "torch.ops.aten.%s has no eager function and no method on its "
            "first argument" % name)
    return getattr(args[0], name)(*args[1:], **kwargs)
