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


def _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros, matmul_fn=None):
    """TinyGEMM dequantize ``(w_int - 8) * scale + zero`` and multiply ``act @ w^T``."""
    n, k = int(w_int.shape[0]), int(w_int.shape[1])
    gs = int(groupsize)
    n_groups = k // gs
    target_dtype = act.dtype
    s = scales.cast(target_dtype).reshape(n, n_groups, 1)
    z = zeros.cast(target_dtype).reshape(n, n_groups, 1)
    w_deq = ((w_int.cast(target_dtype).reshape(n, n_groups, gs) - 8.0) * s + z).reshape(n, k)
    mm = matmul_fn if callable(matmul_fn) else torch_mod.matmul
    return mm(act, w_deq.transpose(0, 1)).cast(target_dtype)


def _weight_int4pack_mm(torch_mod, act, qdata, groupsize, scale_and_zero, matmul_fn=None):
    w_int = _unpack_int4pack_tiles(qdata)
    scales = scale_and_zero[:, :, 0].transpose(0, 1)
    zeros = scale_and_zero[:, :, 1].transpose(0, 1)
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros, matmul_fn=matmul_fn)


def _convert_weight_to_int4pack_for_cpu(w_i32, inner_k_tiles):
    del inner_k_tiles
    w64 = w_i32.int64()
    return ((w64[:, ::2] * 16) + (w64[:, 1::2] % 16)).uint8()


def _weight_int4pack_mm_for_cpu(torch_mod, act, qdata_u8, groupsize, scale_and_zero, matmul_fn=None):
    b = qdata_u8.int64()
    hi = b // 16
    lo = b % 16
    n, k_half = int(b.shape[0]), int(b.shape[1])
    w_int = jt.stack([hi, lo], dim=-1).reshape(n, k_half * 2)
    scales = scale_and_zero[:, :, 0].transpose(0, 1)
    zeros = scale_and_zero[:, :, 1].transpose(0, 1)
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros, matmul_fn=matmul_fn)


def _weight_int4pack_mm_with_scales_and_zeros(torch_mod, act, qdata, groupsize, scales, zeros, matmul_fn=None):
    w_int = _unpack_int4pack_tiles(qdata) if qdata.ndim == 4 else qdata
    return _dequant_int4_mm(torch_mod, act, w_int, groupsize, scales, zeros, matmul_fn=matmul_fn)


def _invoke_captured_method(first, meth_name, captured, *call_args, **call_kwargs):
    if isinstance(captured, tuple) and len(captured) == 3:
        tensor_cls, meth_cap, var_meth_cap = captured
        if type(first) is jt.Var and callable(var_meth_cap):
            return var_meth_cap(first, *call_args, **call_kwargs)
        if type(first) is tensor_cls and callable(meth_cap):
            return meth_cap(first, *call_args, **call_kwargs)
    return getattr(first, meth_name)(*call_args, **call_kwargs)


_SPECIAL_OUT_WRITEBACK_OPS = frozenset((
    "linear", "convolution", "embedding", "index",
    "_to_copy", "clone", "_unsafe_view", "_pin_memory",
))


def aten_eager_call(torch_mod, name, function, args, kwargs):
    """Execute a standard unregistered ``torch.ops.aten.<name>`` on plain tensors."""
    if kwargs and kwargs.get("out") is not None and name in _SPECIAL_OUT_WRITEBACK_OPS:
        out_dest = kwargs["out"]
        inner_kw = {k: v for k, v in kwargs.items() if k != "out"}
        res = aten_eager_call(torch_mod, name, function, args, inner_kw)
        from .installers.core import _write_tensor_out
        return _write_tensor_out(out_dest, res, name, inputs=args)
    if name == "linear":
        inp = args[0] if len(args) > 0 else kwargs["input"]
        weight = args[1] if len(args) > 1 else kwargs["weight"]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        fn = function if callable(function) else torch_mod.nn.functional.linear
        return fn(inp, weight, bias)
    if name in ("conv1d", "conv2d", "conv3d",
                "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        fn = function if callable(function) else getattr(torch_mod.nn.functional, name)
        return fn(*args, **kwargs)
    if name == "convolution":
        inp = args[0] if len(args) > 0 else kwargs["input"]
        weight = args[1] if len(args) > 1 else kwargs["weight"]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")
        stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
        padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
        dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
        transposed = bool(args[6]) if len(args) > 6 else bool(kwargs.get("transposed", False))
        output_padding = args[7] if len(args) > 7 else kwargs.get("output_padding", 0)
        groups = args[8] if len(args) > 8 else kwargs.get("groups", 1)
        spatial_ndim = int(weight.ndim) - 2
        conv_name = (
            f"conv_transpose{spatial_ndim}d" if transposed
            else f"conv{spatial_ndim}d"
        )
        if isinstance(function, dict):
            fn = function.get(conv_name)
            if not callable(fn):
                raise AttributeError(
                    "torch.ops.aten.convolution has no eager kernel %s" % conv_name
                )
        else:
            fn = getattr(torch_mod.nn.functional, conv_name)
        if transposed:
            return fn(inp, weight, bias, stride, padding, output_padding, groups, dilation)
        return fn(inp, weight, bias, stride, padding, dilation, groups)
    if name == "embedding":
        weight = args[0] if len(args) > 0 else kwargs["weight"]
        indices = args[1] if len(args) > 1 else kwargs["indices"]
        padding_idx = args[2] if len(args) > 2 else kwargs.get("padding_idx", -1)
        scale_grad = args[3] if len(args) > 3 else kwargs.get("scale_grad_by_freq", False)
        sparse = args[4] if len(args) > 4 else kwargs.get("sparse", False)
        if padding_idx is not None and int(padding_idx) < 0:
            padding_idx = None
        fn = function if callable(function) else torch_mod.nn.functional.embedding
        return fn(
            indices, weight, padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad, sparse=sparse,
        )
    if name == "slice":
        x = args[0] if len(args) > 0 else kwargs["self"]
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
        return _invoke_captured_method(x, "__getitem__", function, tuple(sl))
    if name == "select":
        inp = args[0] if len(args) > 0 else kwargs["input"]
        dim = int(args[1]) if len(args) > 1 else int(kwargs["dim"])
        index = int(args[2]) if len(args) > 2 else int(kwargs["index"])
        fn = function if callable(function) else torch_mod.select
        return fn(inp, dim, index)
    if name == "index":
        x, indices = args[0], args[1]
        idx_tuple = tuple(slice(None) if idx is None else idx for idx in indices)
        return _invoke_captured_method(x, "__getitem__", function, idx_tuple)
    if name == "alias":
        return _invoke_captured_method(args[0], "view", function, tuple(args[0].shape))
    if name in ("_to_copy", "to"):
        clean_kw = {k: v for k, v in kwargs.items()
                    if k not in ("layout", "memory_format", "pin_memory")}
        return _invoke_captured_method(args[0], "to", function, *args[1:], **clean_kw)
    if name == "detach":
        return _invoke_captured_method(args[0], "detach", function)
    if name == "clone":
        return _invoke_captured_method(args[0], "clone", function, **kwargs)
    if name == "contiguous":
        return _invoke_captured_method(args[0], "contiguous", function)
    if name == "copy_":
        return _invoke_captured_method(args[0], "copy_", function, *args[1:], **kwargs)
    if name in ("view", "_unsafe_view", "reshape"):
        return _invoke_captured_method(args[0], "reshape", function, tuple(args[1]))
    if name == "t":
        return _invoke_captured_method(args[0], "t", function)
    if name == "transpose":
        inp = args[0] if len(args) > 0 else kwargs["self"]
        dim0 = int(args[1]) if len(args) > 1 else int(kwargs["dim0"])
        dim1 = int(args[2]) if len(args) > 2 else int(kwargs["dim1"])
        return _invoke_captured_method(inp, "transpose", function, dim0, dim1)
    if name == "is_pinned":
        return _invoke_captured_method(args[0], "is_pinned", function)
    if name == "_pin_memory":
        return _invoke_captured_method(args[0], "pin_memory", function)
    if name == "_convert_weight_to_int4pack":
        return _convert_weight_to_int4pack(args[0], args[1])
    if name == "_weight_int4pack_mm":
        return _weight_int4pack_mm(torch_mod, args[0], args[1], args[2], args[3], matmul_fn=function)
    if name == "_convert_weight_to_int4pack_for_cpu":
        return _convert_weight_to_int4pack_for_cpu(args[0], args[1])
    if name == "_weight_int4pack_mm_for_cpu":
        return _weight_int4pack_mm_for_cpu(torch_mod, args[0], args[1], args[2], args[3], matmul_fn=function)
    if name == "_weight_int4pack_mm_with_scales_and_zeros":
        return _weight_int4pack_mm_with_scales_and_zeros(
            torch_mod, args[0], args[1], args[2], args[3], args[4], matmul_fn=function,
        )
    if name == "where":
        cond = args[0] if len(args) > 0 else kwargs["condition"]
        has_x = len(args) > 1 or "self" in kwargs or "input" in kwargs
        has_y = len(args) > 2 or "other" in kwargs
        fn = function if callable(function) else torch_mod.where
        if not has_x and not has_y:
            return fn(cond)
        x = args[1] if len(args) > 1 else (kwargs["self"] if "self" in kwargs else kwargs["input"])
        y = args[2] if len(args) > 2 else kwargs["other"]
        res = fn(cond, x, y)
        out_dest = kwargs.get("out") if kwargs else None
        if out_dest is not None:
            from jittor._core.dtypes import dtype_name as _dtype_name
            from .installers.core import _write_tensor_out
            if not isinstance(out_dest, jt.Var):
                raise TypeError(f"where(): argument 'out' must be Tensor, not {type(out_dest).__name__}")
            if _dtype_name(out_dest.dtype) != _dtype_name(res.dtype):
                raise RuntimeError(
                    f"where(): expected out dtype {res.dtype}, got {out_dest.dtype}"
                )
            return _write_tensor_out(out_dest, res, "where", inputs=(cond, x, y))
        return res
    if kwargs and "self" in kwargs:
        args = (kwargs["self"],) + tuple(args)
        kwargs = {k: v for k, v in kwargs.items() if k != "self"}
    if kwargs and name in ("sort", "topk", "max", "min"):
        pair_keys = (
            ("max", "max_values") if name == "max"
            else ("min", "min_indices") if name == "min"
            else ("values", "indices")
        )
        has_v = pair_keys[0] in kwargs and kwargs[pair_keys[0]] is not None
        has_i = pair_keys[1] in kwargs and kwargs[pair_keys[1]] is not None
        if has_v or has_i:
            if not (has_v and has_i):
                raise TypeError(
                    f"{name}(): named output overload requires both '{pair_keys[0]}' and '{pair_keys[1]}'"
                )
            v_dest, i_dest = kwargs[pair_keys[0]], kwargs[pair_keys[1]]
            if not isinstance(v_dest, jt.Var) or not isinstance(i_dest, jt.Var):
                raise TypeError(
                    f"{name}(): output buffers '{pair_keys[0]}' and '{pair_keys[1]}' must be Tensors"
                )
            inner_kw = {k: v for k, v in kwargs.items() if k not in pair_keys}
            fn = function if callable(function) else getattr(torch_mod, name)
            vals, idxs = fn(*args, **inner_kw)
            if not jt.flags.no_grad and any(
                bool(getattr(t, "requires_grad", False)) for t in (v_dest, i_dest, vals, idxs, *args)
            ):
                raise RuntimeError(
                    f"{name}(): functions with out=... arguments don't support "
                    "automatic differentiation, but one of the arguments requires grad."
                )
            for dest in (v_dest, i_dest):
                check_inplace = getattr(dest, "_check_inplace_autograd", None)
                if callable(check_inplace):
                    check_inplace()
            from .installers.tensor.ordering import _write_ordering_out
            return _write_ordering_out((v_dest, i_dest), vals, idxs, lambda v, i: (v, i), name)
    if isinstance(function, tuple) and len(function) == 3:
        tensor_cls, meth_cap, var_meth_cap = function
        if not args:
            raise AttributeError(
                "torch.ops.aten.%s has no eager function and no method on its "
                "first argument" % name)
        first = args[0]
        if type(first) is jt.Var and callable(var_meth_cap):
            return var_meth_cap(first, *args[1:], **kwargs)
        if type(first) is tensor_cls and callable(meth_cap):
            return meth_cap(first, *args[1:], **kwargs)
        if hasattr(first, name):
            return getattr(first, name)(*args[1:], **kwargs)
        raise AttributeError(
            "torch.ops.aten.%s has no eager function and no method on its "
            "first argument" % name)
    if function is not None:
        return function(*args, **kwargs)
    if not args or not hasattr(args[0], name):
        raise AttributeError(
            "torch.ops.aten.%s has no eager function and no method on its "
            "first argument" % name)
    return getattr(args[0], name)(*args[1:], **kwargs)
