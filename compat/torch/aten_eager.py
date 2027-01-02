"""Eager execution helpers for unregistered ``torch.ops.aten.<name>`` proxies."""
import operator
from numbers import Number

import jittor as jt


_INTEGRAL_TENSOR_DTYPES = frozenset((
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
))


def _resolve_aten_shape(dims, numel):
    """Validate and resolve target shape dims matching PyTorch aten::reshape/view."""
    infer = -1
    known = 1
    for idx, d in enumerate(dims):
        if d < -1:
            raise RuntimeError(
                "invalid shape dimension %d at index %d of shape %r"
                % (d, idx, dims)
            )
        if d == -1:
            if infer >= 0:
                raise RuntimeError("only one dimension can be inferred")
            infer = idx
        else:
            known *= d
    if numel < 0:
        return tuple(dims)
    if infer >= 0:
        if known == 0:
            raise RuntimeError(
                "cannot reshape tensor of %d elements into shape %r "
                "because the unspecified dimension size -1 can be any value and is ambiguous"
                % (numel, dims)
            )
        if numel % known != 0:
            raise RuntimeError(
                "shape %r is invalid for input of size %d" % (dims, numel)
            )
        resolved = list(dims)
        resolved[infer] = numel // known
        return tuple(resolved)
    if known != numel:
        raise RuntimeError(
            "shape %r is invalid for input of size %d" % (dims, numel)
        )
    return tuple(dims)


def _capture_active():
    return (
        bool(getattr(jt.flags, "keep_graph", 0))
        or jt.core.graph_capture_active()
        or jt.core._state_capture_active()
    )


class _UnsafeViewAlias(jt.Function):
    """Share reshaped storage with an independent version token and ReshapeOp backward."""

    def execute(self, x, target_shape):
        self._in_shape = tuple(int(s) for s in x.shape)
        reshaped = jt.ops.reshape(x, target_shape)
        if not getattr(x, "_is_meta", False) and not _capture_active():
            x.sync(False, False)
            reshaped.sync(False, False)
        out = reshaped._storage_data_alias()
        if not jt.flags.no_grad and x.requires_grad:
            out.start_grad()
        return out

    def grad(self, grad_output):
        if grad_output is None:
            return None
        return jt.ops.reshape(jt.contiguous(grad_output), self._in_shape)


def _aten_view_or_reshape(name, args, kwargs):
    """Execute ``aten.view``, ``aten._unsafe_view``, or ``aten.reshape`` eagerly."""
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from .frontend import tensor_frontend
    from .tensor_state import compatibility_owner

    shape_kw = "shape" if name == "reshape" else "size"
    if len(args) + len(kwargs) > 2:
        raise RuntimeError(
            "aten::%s() expected at most 2 argument(s) but received %d argument(s)."
            % (name, len(args) + len(kwargs))
        )
    allowed = ("self", shape_kw)
    for key in kwargs:
        if key not in allowed:
            raise RuntimeError(
                "aten::%s() got an unexpected keyword argument %r" % (name, key)
            )
    if len(args) >= 1:
        if "self" in kwargs:
            raise RuntimeError(
                "aten::%s() got multiple values for argument 'self'" % name
            )
        tensor = args[0]
    elif "self" in kwargs:
        tensor = kwargs["self"]
    else:
        raise RuntimeError(
            "aten::%s() is missing value for argument 'self'." % name
        )
    if not isinstance(tensor, jt.Var):
        raise RuntimeError(
            "aten::%s() Expected a value of type 'Tensor' for argument 'self' "
            "but instead found type %r." % (name, type(tensor).__name__)
        )
    if len(args) == 2:
        if shape_kw in kwargs:
            raise RuntimeError(
                "aten::%s() got multiple values for argument %r" % (name, shape_kw)
            )
        raw_shape = args[1]
    elif shape_kw in kwargs:
        raw_shape = kwargs[shape_kw]
    else:
        raise RuntimeError(
            "aten::%s() is missing value for argument %r." % (name, shape_kw)
        )
    if isinstance(raw_shape, str):
        raise RuntimeError(
            "aten::%s() Expected a value of type 'List[int]' for argument %r "
            "but instead found type %r." % (name, shape_kw, type(raw_shape).__name__)
        )
    if isinstance(raw_shape, jt.Var) and (raw_shape.ndim == 0 or getattr(raw_shape, "_torch_0d", False)):
        raise RuntimeError(
            "aten::%s() Expected a value of type 'List[int]' for argument %r."
            % (name, shape_kw)
        )
    try:
        raw_items = list(raw_shape)
    except TypeError:
        raise RuntimeError(
            "aten::%s() Expected a value of type 'List[int]' for argument %r "
            "but instead found type %r." % (name, shape_kw, type(raw_shape).__name__)
        )
    dims = []
    for dim in raw_items:
        if isinstance(dim, jt.Var):
            dt_name = _jittor_dtype_name(dim.dtype)
            if int(dim.numel()) != 1 or dt_name not in _INTEGRAL_TENSOR_DTYPES:
                raise RuntimeError(
                    "aten::%s() Expected a single-element integral tensor or int for argument %r, "
                    "got tensor with shape %r and dtype %r."
                    % (name, shape_kw, tuple(int(s) for s in dim.shape), dt_name)
                )
            dims.append(int(dim.item()))
        else:
            try:
                dims.append(operator.index(dim))
            except TypeError:
                raise RuntimeError(
                    "aten::%s() Expected a value of type 'List[int]' for argument %r "
                    "but found element of type %r."
                    % (name, shape_kw, type(dim).__name__)
                )
    target_shape = _resolve_aten_shape(dims, int(tensor.numel()))
    if name == "reshape":
        return tensor.reshape(target_shape)
    if name == "_unsafe_view":
        if _capture_active():
            raise RuntimeError(
                "aten::_unsafe_view is unsupported during graph/step capture"
            )
        from jittor._core.var import device_scope_like
        owner = compatibility_owner(jt)
        with device_scope_like(tensor, prefer_reference=True), tensor_frontend(
            owner.Var, device=getattr(tensor, "device", None)
        ):
            if not jt.flags.no_grad and tensor.requires_grad:
                out = _UnsafeViewAlias()(tensor, target_shape)
            else:
                reshaped = jt.ops.reshape(tensor, target_shape)
                if not getattr(tensor, "_is_meta", False):
                    tensor.sync(False, False)
                    reshaped.sync(False, False)
                out = reshaped._storage_data_alias()
        root = getattr(tensor, "_torch_unsafe_view_owner", None)
        if root is None:
            root = getattr(tensor, "_torch_data_owner", None)
        if root is None:
            root = getattr(tensor, "_base", None)
        if root is None:
            root = tensor
        out._torch_unsafe_view_owner = root
        return out
    if hasattr(tensor, "view"):
        return tensor.view(target_shape)
    return tensor.reshape(target_shape)


def _aten_view_dtype(args, kwargs):
    """Execute ``aten.view.dtype`` eagerly."""
    if len(args) + len(kwargs) > 2:
        raise RuntimeError(
            "aten::view.dtype() expected at most 2 argument(s) but received %d argument(s)."
            % (len(args) + len(kwargs))
        )
    for key in kwargs:
        if key not in ("self", "dtype"):
            raise RuntimeError(
                "aten::view.dtype() got an unexpected keyword argument %r" % (key,)
            )
    if len(args) >= 1:
        if "self" in kwargs:
            raise RuntimeError(
                "aten::view.dtype() got multiple values for argument 'self'"
            )
        tensor = args[0]
    elif "self" in kwargs:
        tensor = kwargs["self"]
    else:
        raise RuntimeError("aten::view.dtype() is missing value for argument 'self'.")
    if not isinstance(tensor, jt.Var):
        raise RuntimeError(
            "aten::view.dtype() Expected a value of type 'Tensor' for argument 'self' "
            "but instead found type %r." % (type(tensor).__name__,)
        )
    if len(args) == 2:
        if "dtype" in kwargs:
            raise RuntimeError(
                "aten::view.dtype() got multiple values for argument 'dtype'"
            )
        dtype = args[1]
    elif "dtype" in kwargs:
        dtype = kwargs["dtype"]
    else:
        raise RuntimeError("aten::view.dtype() is missing value for argument 'dtype'.")
    if isinstance(dtype, (list, tuple, int, bool, float, str, jt.Var)):
        raise RuntimeError(
            "aten::view.dtype() Expected a dtype for argument 'dtype', got %r."
            % (type(dtype).__name__,)
        )
    return tensor.view(dtype)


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


_EXACT_OUT_DTYPE = frozenset((
    "relu", "gelu", "silu", "softmax", "log_softmax", "norm", "where",
    "amax", "amin", "argmax", "argmin", "index_select", "gather", "fill",
    "masked_fill", "clamp", "scatter", "addmm", "lerp",
))
# These generated out kernels use ATen's autograd fallback. A trainable
# destination is invalid, but a trainable input fails only on backward.
_DEFERRED_OUT_GRAD = frozenset((
    "relu", "softmax", "log_softmax", "fill", "masked_fill", "_to_copy", "clone", "zero",
))
_NATIVE_OUTPUTS = {
    "native_layer_norm": ("out0", "out1", "out2"),
    "native_layer_norm_backward": ("out0", "out1", "out2"),
    "native_batch_norm": ("out", "save_mean", "save_invstd"),
    "native_dropout": ("out0", "out1"),
    "max_pool2d_with_indices": ("out", "indices"),
}
_SCALAR_OPS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul,
    "div": operator.truediv, "remainder": operator.mod, "pow": operator.pow,
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
    "gt": operator.gt, "ge": operator.ge,
}


def _saved_stats(x, dims, eps, keepdim):
    # Saved normalization statistics are auxiliary outputs, outside autograd.
    x = x.detach()
    mean = x.mean(dim=dims, keepdim=True)
    deviation = x - mean
    rstd = jt.rsqrt((deviation * deviation).mean(dim=dims, keepdim=True) + eps)
    if keepdim:
        return mean, rstd
    return mean.reshape(-1), rstd.reshape(-1)


def _embedding_bag(torch, fn, weight, indices, offsets, scale_grad_by_freq=False,
                   mode=0, sparse=False, per_sample_weights=None,
                   include_last_offset=False, padding_idx=None):
    if mode not in (0, 1, 2):
        raise RuntimeError("embedding_bag: expected mode 0, 1 or 2")
    output = fn(indices, weight, offsets, mode=("sum", "mean", "max")[mode],
                scale_grad_by_freq=scale_grad_by_freq, sparse=sparse,
                per_sample_weights=per_sample_weights, include_last_offset=include_last_offset,
                padding_idx=padding_idx)
    bags = output.shape[0]
    options = dict(dtype=indices.dtype, device=indices.device)
    if mode == 0 and padding_idx is None:
        return output, torch.empty(0, **options), torch.zeros(bags, **options), torch.zeros(bags, **options)
    # Keep the auxiliary tensors on the input device, including empty bags.
    positions = torch.arange(indices.numel(), **options)
    mapping = torch.searchsorted(offsets[:bags], positions, right=True) - 1
    valid = torch.ones_like(indices)
    if padding_idx is not None:
        valid = (indices != padding_idx % weight.shape[0]).to(indices.dtype)
    sizes = torch.zeros(bags, **options).scatter_add_(0, mapping, valid)
    if mode == 0:
        sizes.zero_()
    if mode != 2:
        return output, mapping, sizes, sizes.clone()
    # The max reduction saves the first winning row index for every feature.
    if not indices.numel():
        return output, mapping, sizes, torch.zeros(output.shape, **options)
    rows = weight.detach()[indices]
    winners = (rows == output.detach()[mapping]) & valid.bool().unsqueeze(1)
    candidates = torch.where(winners, positions.unsqueeze(1), indices.numel())
    first = torch.full(output.shape, indices.numel(), **options)
    first = torch.scatter_reduce(first, 0, mapping.unsqueeze(1).expand_as(rows), candidates, "amin")
    maxima = torch.where(first < indices.numel(), indices[first.clamp_max(indices.numel() - 1)], 0)
    return output, mapping, sizes, maxima


def _aten_to(torch, name, function, x, kwargs):
    options = dict(kwargs)
    options.pop("layout", None)
    options.pop("pin_memory", None)
    other = options.pop("other", None)
    if name == "_to_copy":
        options["copy"] = True
    if isinstance(options.get("dtype"), int):
        # prim_dtype and prim_Device accept c10 ScalarType numbers.
        types = {0: "uint8", 1: "int8", 2: "int16", 3: "int32", 4: "int64",
                 5: "float16", 6: "float32", 7: "float64", 9: "complex64",
                 10: "complex128", 11: "bool", 15: "bfloat16"}
        code = options["dtype"]
        if code not in types:
            raise RuntimeError(f"unsupported ScalarType {code}")
        options["dtype"] = getattr(torch, types[code])
    if isinstance(other, Number):
        other = torch.tensor(other)
    args = () if other is None else (other,)
    return _invoke_captured_method(x, "to", function, *args, **options)


def _out_without_derivative(torch_mod, name, result, inputs):
    class UnsupportedDerivative(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, value, *sources):
            return value

        @staticmethod
        def backward(ctx, grad):
            raise RuntimeError(f"derivative for aten::{name} is not implemented")

    return UnsupportedDerivative.apply(result, *inputs)


def aten_eager_call(torch_mod, name, function, args, kwargs, overload="default"):
    """Execute an eager ATen overload, writing to its caller-owned destinations."""
    if overload == "out" and name in _NATIVE_OUTPUTS:
        from .installers.core import _write_tensor_out
        inner_kw = dict(kwargs)
        buffers = tuple(inner_kw.pop(key) for key in _NATIVE_OUTPUTS[name])
        results = _aten_result(torch_mod, name, function, args, inner_kw, overload)
        return tuple(_write_tensor_out(dest, value, name, inputs=args, exact_dtype=True)
                     for dest, value in zip(buffers, results))
    if kwargs.get("out") is not None:
        from .installers.core import _write_tensor_out
        inner_kw = dict(kwargs)
        out = inner_kw.pop("out")
        if name in ("ones", "zeros", "full", "empty", "arange",
                    "ones_like", "zeros_like", "full_like", "empty_like", "_to_copy"):
            inner_kw.update(dtype=out.dtype, device=out.device)
        # Native scalar temporaries can require grad even when their sources
        # do not. Validate the actual caller inputs outside the no-grad scope.
        with torch_mod.no_grad():
            result = _aten_result(torch_mod, name, function, args, inner_kw, overload)
        inputs = tuple(t for arg in (*args, *inner_kw.values())
                       for t in (arg if isinstance(arg, (list, tuple)) else (arg,)))
        if name in ("ones_like", "zeros_like", "empty_like", "full_like", "argmax", "argmin"):
            inputs = ()
        if name in _DEFERRED_OUT_GRAD and not jt.flags.no_grad and not out.requires_grad:
            sources = [v for v in inputs if isinstance(v, jt.Var) and v.requires_grad]
            if sources and out.dtype == result.dtype and out.device == result.device:
                if tuple(out.shape) != tuple(result.shape):
                    out.resize_(result.shape)
                return out.copy_(_out_without_derivative(torch_mod, name, result, sources))
        return _write_tensor_out(out, result, name, inputs=inputs,
                                 exact_dtype=name in _EXACT_OUT_DTYPE)
    return _aten_result(torch_mod, name, function, args, kwargs, overload)


def _aten_result(torch_mod, name, function, args, kwargs, overload):
    from ._aten_nn_kernels import ATEN_NN_KERNEL_NAMES, call_aten_nn_kernel
    if name in ATEN_NN_KERNEL_NAMES:
        return call_aten_nn_kernel(torch_mod, name, args, kwargs, overload=overload)
    if name == "save":
        raise RuntimeError("aten::save() cannot convert a Python value to type 't'")
    if name == "tensor":
        cast = {"int": int, "float": float, "bool": bool, "complex": complex}[overload]
        return function(cast(args[0]), **kwargs)
    if name in ("add", "sub", "mul", "div") and overload in ("Tensor", "Scalar", "out", "Scalar_out"):
        if isinstance(args[0], Number):
            args = (torch_mod.tensor(args[0]), *args[1:])
    if name in _SCALAR_OPS and not any(isinstance(arg, jt.Var) for arg in args):
        result = _SCALAR_OPS[name](*args)
        if name == "pow" and overload != "int_to_int" and not isinstance(result, complex):
            return float(result)
        return result
    if name in ("any", "all", "sum") and overload in ("int", "float", "bool", "complex", "str"):
        return {"any": any, "all": all, "sum": sum}[name](args[0])
    if name == "split":
        if overload == "str":
            return args[0].split(*args[1:], **kwargs)
        return list(function(*args, **kwargs))
    if name == "unbind":
        if overload == "Dimname":
            dim_name = args[1] if len(args) > 1 else kwargs.get("dim")
            if not isinstance(dim_name, str):
                raise RuntimeError(
                    "aten::unbind() Expected a value of type 'str' for argument 'dim' "
                    "but instead found type %r." % (type(dim_name).__name__,)
                )
            names = getattr(args[0], "names", None)
            if names is not None and dim_name in names:
                if names.count(dim_name) > 1:
                    raise RuntimeError(
                        "Name %r is ambiguous in Tensor%s." % (dim_name, list(names))
                    )
                return list(function(args[0], names.index(dim_name)))
            actual_names = list(names) if names is not None else [None] * args[0].ndim
            raise RuntimeError(
                "Name %r not found in Tensor%s." % (dim_name, actual_names)
            )
        return list(function(*args, **kwargs))
    if name == "zero":
        return torch_mod.zeros_like(args[0])
    if name == "embedding_bag":
        return _embedding_bag(torch_mod, function, *args, **kwargs)
    if name in ("layer_norm", "group_norm"):
        options = {k: v for k, v in kwargs.items() if k not in ("cudnn_enable", "cudnn_enabled")}
        return function(*args[:5], **options)
    if name == "native_layer_norm_backward":
        from ._dispatch_backward import native_layer_norm_backward_eager
        return native_layer_norm_backward_eager(torch_mod, *args)
    if name == "native_layer_norm":
        x, shape, weight, bias, eps = args
        result = function(x, shape, weight, bias, eps)
        dims = tuple(range(x.ndim - len(shape), x.ndim))
        return result, *_saved_stats(x, dims, eps, True)
    if name in ("batch_norm", "native_batch_norm"):
        x, weight, bias, mean, var, training, momentum, eps = args[:8]
        result = function(x, mean, var, weight, bias, training, momentum, eps)
        if name == "batch_norm":
            return result
        if not training:
            return result, x.new_empty((0,)), x.new_empty((0,))
        return result, *_saved_stats(x, (0, *range(2, x.ndim)), eps, False)
    if name == "native_dropout":
        x, p, train = args
        if train is False or p == 0:
            return x.clone(), torch_mod.ones_like(x, dtype=torch_mod.bool)
        mask = torch_mod.rand_like(x) >= p
        return x * mask * (0 if p == 1 else 1 / (1 - p)), mask
    if name in ("dropout_", "silu_"):
        return function(*args, inplace=True)
    if name in ("add", "sub", "add_", "sub_") and len(args) == 3:
        kwargs = dict(kwargs, alpha=args[2])
        args = args[:2]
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
        return _aten_to(torch_mod, name, function, args[0], kwargs)
    if name == "detach":
        return _invoke_captured_method(args[0], "detach", function)
    if name == "clone":
        return _invoke_captured_method(args[0], "clone", function, **kwargs)
    if name == "contiguous":
        return _invoke_captured_method(args[0], "contiguous", function)
    if name == "copy_" and isinstance(args[1], Number):
        return args[0].fill_(args[1])
    if name == "copy_":
        return _invoke_captured_method(args[0], "copy_", function, *args[1:], **kwargs)
    if name == "view" and overload == "dtype":
        return _aten_view_dtype(args, kwargs)
    if name in ("view", "_unsafe_view", "reshape"):
        return _aten_view_or_reshape(name, args, kwargs)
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
        return fn(cond, x, y)
    if kwargs and "self" in kwargs:
        args = (kwargs["self"],) + tuple(args)
        kwargs = {k: v for k, v in kwargs.items() if k != "self"}
    if kwargs and name in ("sort", "topk", "median", "nanmedian", "max", "min"):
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
            return _write_ordering_out((v_dest, i_dest), vals, idxs, tuple, name)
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
