from functools import wraps
from numbers import Integral
import math
import operator
import warnings

from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ... import _tf_fast
from ...context import get_install_context
from ...dtype_metadata import _torch_cpp_type_name

from jittor.nn.functional.activation import sigmoid as _native_f_sigmoid
from jittor.nn.functional.interpolation import _interpolate_antialiased
from jittor.nn.functional.loss import (
    _ce_cast_candidate, _ce_cast_input, _checked_class_target, _check_reduction,
    _legacy_reduction, _reduce,
    binary_cross_entropy_with_logits as _native_bce_logits,
    l1_loss as _native_l1,
    mse_loss as _native_mse,
    nll_loss as _native_nll,
    smooth_l1_loss as _native_smooth_l1,
)
from ...fidelity import Fidelity, register_api_bindings
from ...frontend import tensor_frontend
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
from jittor import nn
from ...types import _dtype_to_str

from jittor._runtime import dispatch as _JT_DISPATCH
from jittor._runtime.dispatch import backend_op, try_dispatch

_BACKEND_RMS_NORM = backend_op("rms_norm")
_BACKEND_UNARY_EXT = backend_op("unary_ext")
_BACKEND_SOFTMAX = backend_op("softmax")
_CANONICAL_RMS_NORM_IMPLS = None


def _get_canonical_rms_norm_impls():
    global _CANONICAL_RMS_NORM_IMPLS
    if _CANONICAL_RMS_NORM_IMPLS is None:
        try:
            from jittor.backends.cuda.kernels.nn import rms_norm_cuda as _rc
            def _raw(attr):
                fn = getattr(_rc, attr, None)
                return getattr(fn, "__wrapped__", fn)
            _CANONICAL_RMS_NORM_IMPLS = (
                _raw("_rms_norm_single_round_cuda"),
                _raw("_rms_norm_cuda"),
                _raw("_rms_norm_weightless_cuda"),
            )
        except ImportError as exc:
            from ....diagnostics import swallowed
            swallowed("torch/installers/nn/functional.py _get_canonical_rms_norm_impls", exc)
            _CANONICAL_RMS_NORM_IMPLS = (None, None, None)
    return _CANONICAL_RMS_NORM_IMPLS


_RMS_OVERRIDE_EPOCH = -1
_RMS_OVERRIDE_CACHE = (False, False)


def _rms_norm_inference_overridden(has_weight):
    global _RMS_OVERRIDE_EPOCH, _RMS_OVERRIDE_CACHE
    epoch_fn = getattr(jt.core, "_kernel_registry_epoch", None)
    cur_epoch = epoch_fn() if epoch_fn is not None else -2
    if cur_epoch >= 0 and cur_epoch == _RMS_OVERRIDE_EPOCH:
        return _RMS_OVERRIDE_CACHE[1 if has_weight else 0]
    from jittor._runtime import dispatch as _jt_dispatch
    canonical = _get_canonical_rms_norm_impls()
    def _check(with_w):
        ops = (("nn.rms_norm.single_round.inference", 0), ("nn.rms_norm.inference", 1))
        if not with_w:
            ops = ops + (("nn.rms_norm.weightless.inference", 2),)
        for op_name, idx in ops:
            entries = _jt_dispatch._kernels.get((op_name, "cuda"))
            if not entries:
                continue
            expected = canonical[idx]
            if len(entries) != 1 or getattr(entries[0], "implementation", None) is not expected:
                return True
        return False
    res_no_w = _check(False)
    res_w = _check(True)
    if cur_epoch >= 0:
        _RMS_OVERRIDE_EPOCH = cur_epoch
        _RMS_OVERRIDE_CACHE = (res_no_w, res_w)
    return res_w if has_weight else res_no_w

def _normalize_padding_idx(padding_idx, rows):
    # F.embedding performs comparisons before the integer binding check.
    if padding_idx > 0:
        if padding_idx >= rows:
            raise AssertionError("Padding_idx must be within num_embeddings")
    elif padding_idx < 0:
        if padding_idx < -rows:
            raise AssertionError("Padding_idx must be within num_embeddings")
        return rows + padding_idx
    return padding_idx


def _embedding_index(value):
    if type(value) is int:
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, jt.Var) and value.ndim == 0 and _jittor_dtype_name(value.dtype) in (
            "uint8", "int8", "int16", "int32", "int64"):
        return int(value)
    raise TypeError("embedding(): argument 'padding_idx' (position 3) must be int, "
                    f"not {type(value).__name__}")


def _embedding_args(weight, indices, padding_idx, scale_grad_by_freq, sparse):
    args = (weight, indices, padding_idx, scale_grad_by_freq, sparse)
    return args[:5 if sparse else 4 if scale_grad_by_freq else 3 if padding_idx != -1 else 2]


def _public_embedding_op(fn):
    """The two top-level builtins expose the user's call before ATen binding."""
    @wraps(fn)
    def public(*args, **kwargs):
        from ...wrapper_subclass import dispatch_torch_function
        handled, result = dispatch_torch_function(public, args, kwargs)
        return result if handled else fn(*args, **kwargs)
    return public


@_public_embedding_op
def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    if _jittor_dtype_name(weight.dtype) not in ("float16", "bfloat16", "float32", "float64") or weight.ndim != 2:
        raise RuntimeError("'weight' must be 2-D")
    if _jittor_dtype_name(indices.dtype) not in ("int32", "int64"):
        raise RuntimeError("Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int")
    _normalize_padding_idx(_embedding_index(padding_idx), int(weight.shape[0]))
    target = get_install_context(jt).target_namespace
    args = _embedding_args(weight, indices, _embedding_index(padding_idx),
                           scale_grad_by_freq, sparse)
    return target.ops.aten.embedding.default(*args)


@_public_embedding_op
def embedding_renorm_(input, indices, max_norm, norm_type):
    target = get_install_context(jt).target_namespace
    return target.ops.aten.embedding_renorm_.default(input, indices, max_norm, norm_type)


def _embedding_compat(input, weight, padding_idx=None, max_norm=None,
                      norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    ctx = get_install_context(jt)
    target = ctx.target_namespace
    tensor_type = ctx.state["Var"]
    param_type = ctx.state.get("Parameter")
    dispatch = ((_active_threads and any_torch_dispatch_mode_on_stack())
                or type(weight) not in (jt.Var, tensor_type, param_type)
                or type(input) not in (jt.Var, tensor_type, param_type))
    if dispatch:
        from ...wrapper_subclass import dispatch_torch_function, dispatch_torch_dispatch
        kw = dict(padding_idx=padding_idx, max_norm=max_norm, norm_type=norm_type,
                  scale_grad_by_freq=scale_grad_by_freq, sparse=sparse)
        handled, res = dispatch_torch_function(
            target.nn.functional.embedding, (input, weight), kw,
            relevant_objects=(input, weight), include_tensor=True,
        )
        if handled:
            return res
    if weight.ndim != 2:
        raise RuntimeError("'weight' must be 2-D")
    if _jittor_dtype_name(input.dtype) not in ("int32", "int64"):
        raise RuntimeError("Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int")
    if padding_idx is not None:
        padding_idx = _embedding_index(_normalize_padding_idx(padding_idx, int(weight.shape[0])))
    if dispatch:
        if max_norm is not None:
            # ATen embedding itself has no norm arguments. Renormalize the
            # detached alias first so writes share the weight's version.
            if not input.is_contiguous():
                input = input.contiguous()
            aten = target.ops.aten
            aten.embedding_renorm_.default(
                aten.detach.default(weight), input, float(max_norm), float(norm_type))
            max_norm = None
        aten_pad = -1 if padding_idx is None else padding_idx
        handled, res = dispatch_torch_dispatch(
            target.ops.aten.embedding.default,
            _embedding_args(weight, input, aten_pad, bool(scale_grad_by_freq), bool(sparse)),
            {},
        )
        if handled:
            return res
    if sparse and not jt.flags.no_grad and isinstance(weight, jt.Var) and weight.requires_grad and weight.ndim == 2:
        return _run_sparse_grad_embedding(
            weight, input, padding_idx,
            lambda w_proxy: nn.embedding(
                input, w_proxy, padding_idx=padding_idx, max_norm=None,
                norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
                sparse=True,
            ),
            max_norm=max_norm, norm_type=norm_type,
        )
    return nn.embedding(input, weight, padding_idx=padding_idx, max_norm=max_norm,
                        norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
                        sparse=sparse)


def _run_sparse_grad_embedding(weight, input, padding_idx, forward_fn, *, max_norm=None, norm_type=2.0):
    import numpy as _np
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor._core.hooks import grad_hooker
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    from ..numerical.sparse import _SparseCOO

    inp_var = input if isinstance(input, jt.Var) else jt.array(input)
    num_emb = int(weight.shape[0])
    emb_dim = int(weight.shape[1])
    pad_i = None
    if padding_idx is not None:
        pad_i = int(padding_idx)
        if pad_i < 0:
            pad_i += num_emb
    if max_norm is not None and int(inp_var.numel()) > 0 and emb_dim > 0:
        from jittor.nn.functional.embedding import _renorm_rows
        with jt.no_grad():
            _renorm_rows(weight, inp_var.reshape((-1,)), max_norm, norm_type)
    saved_inp = inp_var.detach()

    def _capture_sparse_grad(grad_inputs):
        g_w = grad_inputs[0]
        if g_w is None:
            return None
        owner = compatibility_owner(jt)
        dev = weight.device
        w_dt = _jittor_dtype_name(weight.dtype)
        with jt.no_grad(), device_scope_like(weight, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            if int(saved_inp.numel()) == 0:
                uniq_np = _np.empty((0,), dtype=_np.int64)
            else:
                idx_np = _np.asarray(saved_inp._jt_host_numpy(), dtype=_np.int64).reshape(-1)
                valid = (idx_np >= 0) & (idx_np < num_emb)
                if pad_i is not None:
                    valid &= (idx_np != pad_i)
                uniq_np = _np.unique(idx_np[valid])
            nnz = int(uniq_np.shape[0])
            if nnz == 0:
                coo_idx = jt.empty((1, 0), dtype="int64")
                coo_vals = jt.empty((0, emb_dim), dtype=w_dt)
            else:
                uniq_v = jt.array(uniq_np).int64()
                coo_idx = uniq_v.reshape((1, nnz))
                coo_vals = g_w.detach().cast(w_dt)[uniq_v]
            sp_grad = _SparseCOO(
                None,
                coalesced=False,
                raw_indices=coo_idx,
                raw_values=coo_vals,
                raw_size=(num_emb, emb_dim),
            )
            weight.__dict__.setdefault("_torch_pending_sparse_grads", []).append(sp_grad)
        return None

    (w_proxy,) = grad_hooker((weight,), _capture_sparse_grad)
    return forward_fn(w_proxy)


def _embedding_bag_compat(
    input, weight, offsets=None, max_norm=None, norm_type=2,
    scale_grad_by_freq=False, mode="mean", sparse=False,
    per_sample_weights=None, include_last_offset=False, padding_idx=None,
):
    ctx = get_install_context(jt)
    target = ctx.target_namespace
    tensor_type = ctx.state["Var"]
    param_type = ctx.state.get("Parameter")
    plain = (jt.Var, tensor_type, param_type, type(None))
    if ((_active_threads and any_torch_dispatch_mode_on_stack())
            or type(input) not in plain
            or type(weight) not in plain
            or type(offsets) not in plain
            or type(per_sample_weights) not in plain):
        from ...wrapper_subclass import dispatch_torch_function
        kw = dict(
            offsets=offsets,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            mode=mode,
            sparse=sparse,
            per_sample_weights=per_sample_weights,
            include_last_offset=include_last_offset,
            padding_idx=padding_idx,
        )
        rel = [input, weight]
        if offsets is not None:
            rel.append(offsets)
        if per_sample_weights is not None:
            rel.append(per_sample_weights)
        handled, res = dispatch_torch_function(
            target.nn.functional.embedding_bag,
            (input, weight),
            kw,
            relevant_objects=tuple(rel),
            include_tensor=True,
        )
        if handled:
            return res
    if input.ndim == 2:
        if offsets is not None:
            raise ValueError(
                "if input is 2D, then offsets has to be None, as input is treated is a "
                "mini-batch of fixed length sequences. However, found offsets of type %s"
                % (type(offsets),)
            )
    elif input.ndim == 1:
        if offsets is None:
            raise ValueError("offsets has to be a 1D Tensor but got None")
        if not isinstance(offsets, jt.Var) or offsets.ndim != 1:
            raise ValueError("offsets has to be a 1D Tensor")
    else:
        raise ValueError(
            "input has to be 1D or 2D Tensor, but got Tensor of dimension %d" % input.ndim
        )
    if weight.ndim != 2 or _jittor_dtype_name(input.dtype) not in ("int32", "int64"):
        raise RuntimeError("embedding_bag expects a 2-D weight and integer indices")
    if offsets is not None:
        if getattr(input, "is_cuda", False) is False and (offsets.numel() == 0 or int(offsets[0].item()) != 0):
            raise RuntimeError("offsets[0] has to be 0")
        limit = int(input.shape[0])
        if getattr(input, "is_cuda", False) is False and int(offsets[-1].item()) > limit:
            raise RuntimeError(f"offsets[-1] can not be greater than input's length {limit} but got offsets[-1] of {int(offsets[-1].item())}")
    if (sparse and mode != "max" and not jt.flags.no_grad
            and isinstance(weight, jt.Var) and weight.requires_grad and weight.ndim == 2):
        with tensor_frontend(tensor_type, like=weight, default_placement=False):
            return _run_sparse_grad_embedding(
                weight, input, padding_idx,
                lambda w_proxy: nn.embedding_bag(
                    input, w_proxy, offsets=offsets, mode=mode,
                    per_sample_weights=per_sample_weights,
                    include_last_offset=include_last_offset,
                    padding_idx=padding_idx, max_norm=None,
                    norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
                    sparse=True,
                ),
                max_norm=max_norm, norm_type=norm_type,
            )
    with tensor_frontend(tensor_type, like=weight, default_placement=False):
        return nn.embedding_bag(
            input, weight, offsets=offsets, mode=mode,
            per_sample_weights=per_sample_weights,
            include_last_offset=include_last_offset,
            padding_idx=padding_idx, max_norm=max_norm,
            norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )


_embedding_bag_compat.__name__ = "embedding_bag"
_embedding_bag_compat.__qualname__ = "embedding_bag"
_embedding_bag_compat.__module__ = "torch.nn.functional"


def _pixel_shuffle(input, upscale_factor):
    if isinstance(upscale_factor, bool):
        raise TypeError("pixel_shuffle(): argument 'upscale_factor' (position 2) must be int, not bool")
    try:
        r = operator.index(upscale_factor)
    except TypeError:
        raise TypeError("pixel_shuffle(): argument 'upscale_factor' (position 2) must be int") from None
    if input.ndim < 3:
        raise RuntimeError(
            "pixel_shuffle expects input to have at least 3 dimensions, but got %d" % input.ndim)
    lead = tuple(int(d) for d in input.shape[:-3])
    Cr2, H, W = (int(d) for d in input.shape[-3:])
    if r <= 0:
        raise RuntimeError("pixel_shuffle expects a positive upscale_factor, but got %s" % r)
    if Cr2 % (r * r) != 0:
        raise RuntimeError(
            "pixel_shuffle expects channel dim (%d) divisible by upscale_factor^2 (%d)" % (Cr2, r * r))
    C = Cr2 // (r * r)
    n_lead = len(lead)
    lead_axes = tuple(range(n_lead))
    perm = lead_axes + (n_lead, n_lead + 3, n_lead + 1, n_lead + 4, n_lead + 2)
    return input.reshape(lead + (C, r, r, H, W)).permute(*perm).reshape(lead + (C, H * r, W * r))

def _pixel_unshuffle(input, downscale_factor):
    if isinstance(downscale_factor, bool):
        raise TypeError("pixel_unshuffle(): argument 'downscale_factor' (position 2) must be int, not bool")
    try:
        r = operator.index(downscale_factor)
    except TypeError:
        raise TypeError("pixel_unshuffle(): argument 'downscale_factor' (position 2) must be int") from None
    if input.ndim < 3:
        raise RuntimeError(
            "pixel_unshuffle expects input to have at least 3 dimensions, but got %d" % input.ndim)
    lead = tuple(int(d) for d in input.shape[:-3])
    C, H, W = (int(d) for d in input.shape[-3:])
    if r <= 0 or H % r != 0 or W % r != 0:
        raise RuntimeError(
            "pixel_unshuffle expects height (%d) and width (%d) divisible by downscale_factor (%d)"
            % (H, W, r))
    n_lead = len(lead)
    lead_axes = tuple(range(n_lead))
    perm = lead_axes + (n_lead, n_lead + 2, n_lead + 4, n_lead + 1, n_lead + 3)
    return input.reshape(lead + (C, H // r, r, W // r, r)).permute(*perm).reshape(
        lead + (C * r * r, H // r, W // r))

def _gumbel_softmax(logits, tau=1.0, hard=False, eps=1e-10, dim=-1):
    from jittor._core.var import device_scope_like
    with device_scope_like(logits, prefer_reference=True):
        u = jt.rand(logits.shape)
        if logits.placement_backend == 0 and getattr(u, "placement_backend", -1) != 0:
            u = u.cpu()
        g = -jt.log(-jt.log(u + eps) + eps)             # Gumbel(0,1) noise
        y = nn.softmax((logits + g) / tau, dim=dim)
        if hard:
            axis = dim if dim >= 0 else dim + y.ndim
            raw_arg = y.argmax(axis)
            idx = raw_arg[0] if isinstance(raw_arg, tuple) else raw_arg
            classes = int(y.shape[axis])
            ar = jt.arange(classes, dtype=idx.dtype)
            if logits.placement_backend == 0 and getattr(ar, "placement_backend", -1) != 0:
                ar = ar.cpu()
            view_shape = [1] * y.ndim
            view_shape[axis] = classes
            y_hard = (idx.unsqueeze(axis) == ar.reshape(view_shape)).cast(y.dtype)
            y = (y_hard - y).stop_grad() + y            # straight-through estimator
    return y


_MISSING_BIAS = object()


def _bilinear(input1, input2, weight, *args, bias=_MISSING_BIAS):
    if args:
        if len(args) > 1:
            raise TypeError(f"bilinear() takes 4 positional arguments but {3 + len(args)} were given")
        if bias is not _MISSING_BIAS:
            raise TypeError("bilinear() got multiple values for argument 'bias'")
        bias = args[0]
    elif bias is _MISSING_BIAS:
        bias = None
    if bias is not None and not isinstance(bias, jt.Var):
        position = " (position 4)" if args else ""
        raise TypeError(f"bilinear(): argument 'bias'{position} must be Tensor, not {type(bias).__name__}")
    if not (input1.dtype == input2.dtype == weight.dtype and (bias is None or bias.dtype == weight.dtype)):
        tensors = (("input1", input1), ("input2", input2), ("weight", weight), ("bias", bias))
        types = []
        for name, tensor in tensors:
            if tensor is not None:
                dtype = _dtype_to_str(tensor.dtype)
                types.append(f"{name}: {_torch_cpp_type_name(dtype)}")
        raise RuntimeError("All tensors must have the same dtype, got " + ", ".join(types))
    if bias is not None:
        if bias.ndim == 0:
            raise IndexError("Dimension specified as 0 but tensor has no dimensions")
        if bias.shape[0] != weight.shape[0]:
            raise RuntimeError(
                f"bilinear(): bias size does not match weight size: got {bias.shape[0]} "
                f"but expected {weight.shape[0]}"
            )
        if bias.ndim != 1:
            raise RuntimeError("bilinear(): bias must be a 1-D tensor")
    return jt.nn.bilinear(input1, input2, weight, bias)


def _normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    if "int" in _jittor_dtype_name(input.dtype) or _jittor_dtype_name(input.dtype) == "bool":
        raise RuntimeError("linalg.vector_norm: Expected a floating point or complex tensor as input")
    result = jt.nn.normalize(input, p, dim, eps)
    if out is None:
        return result

    from ..core import _write_tensor_out
    old_shape = None
    if isinstance(out, jt.Var) and tuple(out.shape) != tuple(result.shape) and out.numel():
        old_shape = tuple(out.shape)
    buffer = _write_tensor_out(out, result, "div", inputs=(input,), check_dense_overlap=True)
    if old_shape is not None:
        warnings.warn(
            f"An output with one or more elements was resized since it had shape {old_shape}, "
            f"which does not match the required output shape {tuple(result.shape)}.",
            UserWarning, stacklevel=2,
        )
    return buffer


def _rms_norm(input, normalized_shape, weight=None, eps=None):
    if isinstance(normalized_shape, int):
        raise TypeError("rms_norm(): argument 'normalized_shape' (position 2) must be tuple of ints, not int")
    name = _dtype_to_str(input.dtype)
    if eps is None:
        eps = 2.220446049250313e-16 if name == "float64" else 1.1920929e-07
    normalized = ((int(normalized_shape),) if isinstance(normalized_shape, int)
                  else tuple(int(s) for s in normalized_shape))
    ndn = len(normalized)
    if ndn == 0 or ndn > input.ndim or tuple(int(s) for s in input.shape[-ndn:]) != normalized:
        raise RuntimeError(
            "Given normalized_shape=%s, expected input with shape [*, %s], but got input of size %s"
            % (list(normalized), ", ".join(str(s) for s in normalized), list(input.shape)))
    if weight is not None and tuple(int(s) for s in weight.shape) != normalized:
        raise RuntimeError(
            "Expected weight to be a tensor of shape %s, but got %s"
            % (list(normalized), list(weight.shape)))
    dims = list(range(input.ndim - ndn, input.ndim))
    # ATen accumulates the statistic in float32 for half and bfloat16, then
    # casts the result back: bfloat16 in, bfloat16 out. Computing at whatever
    # dtype the reduction promotes to instead (`mean` hands back float32)
    # silently widened every model whose norms are RMSNorm -- MiniMax-H3's
    # block stack is bfloat16 throughout -- to float32, which takes the matmuls
    # off the tensor cores and the attention off the flash backend.
    if (_BACKEND_RMS_NORM is not None and not jt.flags.amp_reg
            and name in ("float32", "float16", "bfloat16")
            and len(normalized) == 1
            and tuple(input.shape[-1:]) == normalized
            and input._storage_is_contiguous()
            and input.numel() > 0
            and (weight is None or (
                _dtype_to_str(weight.dtype) == name
                and tuple(weight.shape) == normalized
                and weight._storage_is_contiguous()))
            and not _rms_norm_inference_overridden(weight is not None)):
        fast_rms = _BACKEND_RMS_NORM(input, weight, float(eps), False)
        if fast_rms is not None:
            return fast_rms
    fast = _try_single_round_rms_norm(input, normalized, weight, eps)
    if fast is not None:
        return fast
    fast = _try_acl_rms_norm(input, normalized, weight, eps)
    if fast is not None:
        return fast
    if (name == "float32" and weight is not None
            and _dtype_to_str(weight.dtype) == "float32"
            and len(normalized) == 1
            and tuple(input.shape[-1:]) == normalized
            and tuple(weight.shape) == normalized
            and not jt.flags.amp_reg):
        # The public native primitive owns backend selection and its gradient
        # fallback. Restrict this route to FP32: low-precision RMS contracts
        # differ in whether normalization is rounded before multiplying weight.
        return nn.rms_norm(input, weight, eps)
    return _rms_norm_portable_fp32(input, normalized, weight, eps)


def instance_norm(
    input,
    running_mean=None,
    running_var=None,
    weight=None,
    bias=None,
    use_input_stats=True,
    momentum=0.1,
    eps=1e-5,
):
    from ..cuda.api import _has_torch_function_variadic, _handle_torch_function
    if _has_torch_function_variadic(input, running_mean, running_var, weight, bias):
        return _handle_torch_function(
            instance_norm,
            (input, running_mean, running_var, weight, bias),
            input,
            running_mean=running_mean,
            running_var=running_var,
            weight=weight,
            bias=bias,
            use_input_stats=use_input_stats,
            momentum=momentum,
            eps=eps,
        )
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.normalization import (
        _affine,
        _ln_normalize,
        _restore_half_dtype,
    )
    if use_input_stats:
        if input.ndim < 3:
            raise ValueError(
                f"Expected more than 1 spatial element when training, got input size torch.Size({list(input.shape)})"
            )
        spatial_numel = 1
        for dim_size in input.shape[2:]:
            spatial_numel *= int(dim_size)
        if spatial_numel <= 1:
            raise ValueError(
                f"Expected more than 1 spatial element when training, got input size torch.Size({list(input.shape)})"
            )
    if (running_mean is None) != (running_var is None):
        if use_input_stats:
            raise ValueError(
                "running_mean and running_var must either both be None or neither be None"
            )
        raise RuntimeError(
            "Expected running_mean and running_var to be defined when use_input_stats is false"
        )
    if not use_input_stats and (running_mean is None or running_var is None):
        raise RuntimeError(
            "Expected running_mean and running_var to be defined when use_input_stats is false"
        )
    if input.ndim < 2:
        raise ValueError(f"Expected at least 2D input (got {input.ndim}D input)")
    c = int(input.shape[1])
    for stat_name, stat in (
        ("running_mean", running_mean),
        ("running_var", running_var),
        ("weight", weight),
        ("bias", bias),
    ):
        if stat is not None and (stat.ndim != 1 or int(stat.shape[0]) != c):
            raise RuntimeError(
                f"{stat_name} should contain {c} elements not {stat.numel()}"
            )
    spatial_dims = tuple(range(2, input.ndim))
    bcast_shape = (1, c) + (1,) * len(spatial_dims)
    w = 1.0 if weight is None else weight
    b = 0.0 if bias is None else bias
    with device_scope_like(input):
        if use_input_stats:
            if running_mean is None and running_var is None:
                return nn.instance_norm(input, weight=weight, bias=bias, eps=eps)
            xhat = _ln_normalize(input, list(spatial_dims), eps)
            if running_mean is not None and running_var is not None:
                with jt.no_grad():
                    x_stat = (
                        input.float32()
                        if _jittor_dtype_name(input.dtype) in ("float16", "bfloat16")
                        else input
                    )
                    mean = x_stat.mean(dims=spatial_dims, keepdims=True)
                    diff = x_stat - mean
                    var = (diff * diff).mean(dims=spatial_dims, keepdims=True)
                    var_unbiased = var * (float(spatial_numel) / float(spatial_numel - 1))
                    stat_mean = mean.mean(dims=(0,)).reshape((c,))
                    stat_var = var_unbiased.mean(dims=(0,)).reshape((c,))
                    factor = 0.0 if momentum is None else float(momentum)
                    rm_new = (1.0 - factor) * running_mean + factor * stat_mean.cast(running_mean.dtype)
                    rv_new = (1.0 - factor) * running_var + factor * stat_var.cast(running_var.dtype)
                    running_mean.assign(rm_new)
                    running_var.assign(rv_new)
            return _restore_half_dtype(_affine(xhat, w, b, c, input.ndim), input)
        x_in = (
            input.float32()
            if _jittor_dtype_name(input.dtype) in ("float16", "bfloat16")
            else input
        )
        r_mean = running_mean.reshape(bcast_shape).cast(x_in.dtype)
        r_var = running_var.reshape(bcast_shape).cast(x_in.dtype)
        out = (x_in - r_mean) * jt.rsqrt(r_var + eps)
        return _restore_half_dtype(_affine(out, w, b, c, input.ndim), input)

# Bit 2 of FastUnaryExtOp flags_arg (matches kFastUnaryUseOutputGrad in
# backends/cuda/ops/elementwise/fast_unary_ext_op.cc). Passed ONLY for
# trainable in-place LeakyRelu / Elu / Celu / Selu so out-of-place calls stay
# input-based with full FP32-opmath precision and output-mutation safety.
_FAST_UNARY_USE_OUTPUT_GRAD = 1 << 2


def _check_inplace_trainable(input):
    if not jt.flags.no_grad and input.requires_grad:
        input._check_inplace_autograd()
        if input._view_base_is_trainable_leaf():
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )


class _ZeroGradTap(jt.Function):
    """Carry a differentiable zero-gradient edge from `x` without reading `x` in backward."""

    def execute(self, x):
        self._shape = tuple(int(d) for d in x.shape)
        self._dtype = x.dtype
        self._device = x.device
        from ...tensor_state import compatibility_owner
        with tensor_frontend(compatibility_owner(jt).Var, device=self._device):
            out = jt.zeros((), dtype=self._dtype)
        out.start_grad()
        return out

    def grad(self, grad_out):
        from ...tensor_state import compatibility_owner
        with tensor_frontend(compatibility_owner(jt).Var, device=self._device):
            return jt.zeros(self._shape, dtype=self._dtype)


class _RejectInplaceBackward(jt.Function):
    """Allow forward to succeed (matching PyTorch) and raise RuntimeError if backward runs."""

    def __init__(self, message, value):
        super().__init__()
        self._message = message
        self._value = value

    def execute(self, x):
        out = self._value.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        raise RuntimeError(self._message)


class _MaskedHardtanh(jt.Function):
    """Hardtanh saving only a pre-mutation 1-byte boolean mask.

    Avoids saving either `x` (so in-place mutation of `x` succeeds) or `y` (so
    subsequent `y.add_(1)` succeeds matching PyTorch), handles exact and
    non-exact FP16/BF16 bounds and NaN bounds in FP32 opmath, and preserves
    default `create_graph=True` double backward via `_ZeroGradTap`.
    """

    def __init__(self, tap, min_val, max_val):
        super().__init__()
        self._tap = tap
        self._min_val = float(min_val)
        self._max_val = float(max_val)

    def execute(self, x):
        dtype = _dtype_to_str(x.dtype)
        compare = x.float32() if dtype in ("float16", "bfloat16") else x
        self._saturated = ((compare <= self._min_val) | (compare >= self._max_val)).detach()
        if math.isnan(self._min_val) or math.isnan(self._max_val):
            res = jt.full_like(x, float("nan")).detach()
        else:
            xd = x.detach()
            res = _BACKEND_UNARY_EXT(xd, 30, self._min_val, self._max_val, 0)
            if res is None:
                res = jt.nn.hardtanh(xd, self._min_val, self._max_val)
        res.start_grad()
        return res

    def grad(self, grad_out):
        from ...autograd import _backward_create_graph
        dx = jt.ternary(self._saturated, jt.zeros_like(grad_out), grad_out)
        if _backward_create_graph.get():
            dx = dx + self._tap
        return dx


class _InplaceLeakyReluCPU(jt.Function):
    """CPU trainable in-place LeakyReLU with zero-slope double-backward edge."""

    def __init__(self, tap, slope):
        super().__init__()
        self._tap = tap
        self._slope = float(slope)

    def execute(self, x):
        self._pos = (x > 0).detach()
        xd = x.detach()
        res = jt.ternary(self._pos, xd, xd * self._slope)
        res.start_grad()
        return res

    def grad(self, grad_out):
        from ...autograd import _backward_create_graph
        dx = jt.ternary(self._pos, grad_out, grad_out * self._slope)
        if _backward_create_graph.get():
            dx = dx + self._tap
        return dx


def _inplace_view_src(tensor, inplace):
    if not inplace:
        return tensor
    recv = tensor._inplace_view_receiver()
    return tensor if recv is None else recv


def _selu(input, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import _SELU_ALPHA, _SELU_SCALE, dispatch_nn_aten
        handled, result = dispatch_nn_aten(
            "elu_" if inplace else "elu",
            (input, _SELU_ALPHA, _SELU_SCALE),
            inplace_target=input if inplace else None,
        )
        if handled:
            return result
    _check_activation_input(input, "selu")
    trainable_ip = inplace and not jt.flags.no_grad and input.requires_grad
    if trainable_ip:
        _check_inplace_trainable(input)
    src = _inplace_view_src(input, trainable_ip)
    flags = _FAST_UNARY_USE_OUTPUT_GRAD if trainable_ip else 0
    res = _BACKEND_UNARY_EXT(src, 33, 0.0, 0.0, flags)
    if res is not None:
        return _activation_result(input, res, inplace)
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("nn.selu", src)
    if fast is not None:
        return _activation_result(input, fast, inplace)
    a = 1.6732632423543772848170429916717
    s = 1.0507009873554804934193349852946
    le_zero = src <= 0
    negative_input = jt.ternary(le_zero, src, 0.0)
    negative = a * jt.expm1(negative_input)
    output = jt.ternary(le_zero, s * negative, s * src)
    return _activation_result(input, output, inplace)


def _hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten(
            "hardtanh_" if inplace else "hardtanh",
            (input, min_val, max_val),
            inplace_target=input if inplace else None,
        )
        if handled:
            return result
    _check_activation_input(input, "hardtanh")
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    dtype = _dtype_to_str(input.dtype)
    grad_off = jt.flags.no_grad or input.is_stop_grad() or not input.requires_grad
    if not inplace or grad_off:
        res = _BACKEND_UNARY_EXT(input, 30, float(min_val), float(max_val), 0)
        if res is not None:
            return _activation_result(input, res, inplace)
        from jittor._runtime.dispatch import try_dispatch
        fast = try_dispatch("nn.hardtanh", input, min_val=min_val, max_val=max_val)
        if fast is not None:
            return _activation_result(input, fast, inplace)
    if "int" in dtype:
        info = jt.iinfo(dtype)
        min_val, max_val = int(min_val), int(max_val)
        if min_val > info.max or max_val < info.min:
            raise RuntimeError(f"hardtanh bounds are outside the representable range of {dtype}")
        output = jt.nn.hardtanh(input, max(min_val, info.min), min(max_val, info.max))
    elif grad_off:
        if math.isnan(float(min_val)) or math.isnan(float(max_val)):
            output = jt.full_like(input, float("nan"))
        else:
            output = jt.nn.hardtanh(input, min_val, max_val)
    else:
        if inplace:
            _check_inplace_trainable(input)
        src = _inplace_view_src(input, inplace)
        tap = _ZeroGradTap.apply(src)
        output = _MaskedHardtanh(tap, min_val, max_val)(src)
    return _activation_result(input, output, inplace)


class _DispatchedSiLU(jt.Function):
    """Use the dispatched forward value and differentiate the pre-write input."""

    def execute(self, original, value):
        self.original = original
        return value.detach().start_grad()

    def grad(self, grad_out):
        x = self.original
        if _dtype_to_str(x.dtype) in ("float16", "bfloat16"):
            x = x.float32()
        sigmoid = jt.sigmoid(x)
        dx = grad_out * sigmoid * (1 + x * (1 - sigmoid))
        return dx.cast(grad_out.dtype), None


def _dispatch_trainable_activation(input, name, op):
    from ..._dispatch_mode import _disable_current_modes
    from ...wrapper_subclass import dispatch_torch_dispatch

    # Run the handler below autograd. Its in-place redispatch may write or
    # skip the kernel, but only the final writeback owns the public version.
    with _disable_current_modes():
        src = _inplace_view_src(input, True)
        value = src.detach().clone()
        if name == "silu":
            original = src.clone()
    # An in-place operator exposes the destination even if a mode returns
    # another Tensor. Its contents, not the handler's return, define ReLU's mask.
    handled, result = dispatch_torch_dispatch(op, (value,), {})
    if not handled:
        return False, result
    with _disable_current_modes():
        if name == "silu":
            output = _DispatchedSiLU.apply(original, value)
            return True, _activation_result(input, output, True)
        return True, _inplace_relu(input, src, value)


def _dispatch_activation(input, name, inplace):
    from ...wrapper_subclass import dispatch_torch_dispatch
    aten = get_install_context(jt).target_namespace.ops.aten
    packet = getattr(aten, name + "_" if inplace else name)
    if inplace:
        input._check_inplace_autograd()
        if not jt.flags.no_grad and input.requires_grad:
            return _dispatch_trainable_activation(input, name, packet.default)
        # Establish the shared counter even on a fresh, unaliased result.
        version = input.inplace_version
    handled, result = dispatch_torch_dispatch(packet.default, (input,), {})
    if handled and inplace and input.inplace_version == version:
        # Transparent redispatch already recorded the store. A replacement
        # must invalidate both the shared counter and saved storage readers.
        input._record_inplace_write()
    return handled, result


def _check_activation_input(input, name):
    if not isinstance(input, jt.Var):
        raise TypeError("{}(): argument 'input' must be Tensor".format(name))
    dtype = _dtype_to_str(input.dtype)
    if dtype in ("float16", "bfloat16", "float32", "float64"):
        return dtype
    name = name.rstrip("_")
    if "int" in dtype and name in ("relu", "hardtanh", "threshold"):
        return dtype
    if name in ("relu", "hardtanh"):
        if dtype == "bool":
            kind = "Boolean" if name == "relu" else "Bool"
            raise RuntimeError(f"{kind} inputs not supported for {name}")
        raise NotImplementedError("clamp is not supported for complex types")
    if name == "silu" and dtype.startswith("complex"):
        return dtype
    kernel = {"celu": "elu", "selu": "elu", "rrelu": "leaky_relu"}.get(name, name)
    kind = {"bool": "Bool", "complex64": "ComplexFloat", "complex128": "ComplexDouble",
            "uint8": "Byte", "int8": "Char", "int16": "Short", "int32": "Int", "int64": "Long"}
    raise NotImplementedError(f'"{kernel}_{input.device.type}" not implemented for {kind.get(dtype, dtype)!r}')


def _activation_result(input, output, inplace):
    if inplace:
        from ..tensor.method_api import _ip
        # Scalar factors in decomposed ELU variants promote half intermediates.
        # Restore the destination dtype before the alias-preserving store.
        if output.dtype != input.dtype:
            output = output.cast(input.dtype)
        return _ip(input, output, preserve_storage=True)
    return output


def _pool1d_scalar(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError("pool1d expects a 1-element tuple or int, got %r" % (value,))
        return value[0]
    return value


def _max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1,
                ceil_mode=False, return_indices=False):
    from jittor.nn.functional.pooling.pooling_1d import (
        _max_pool1d as _native_max_pool1d,
        _max_pool1d_parameters,
    )
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    params = _max_pool1d_parameters(
        _pool1d_scalar(kernel_size),
        None if stride is None else _pool1d_scalar(stride),
        _pool1d_scalar(padding),
        _pool1d_scalar(dilation),
        return_indices,
        ceil_mode,
    )
    with tensor_frontend(compatibility_owner(jt).Var, device=input.device):
        return _native_max_pool1d(input, **params)


def _avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
                count_include_pad=True):
    from jittor.nn.functional.pooling.pooling_1d import (
        _avg_pool1d as _native_avg_pool1d,
        _avg_pool1d_parameters,
    )
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    params = _avg_pool1d_parameters(
        _pool1d_scalar(kernel_size),
        None if stride is None else _pool1d_scalar(stride),
        _pool1d_scalar(padding),
        ceil_mode,
        count_include_pad,
    )
    with tensor_frontend(compatibility_owner(jt).Var, device=input.device):
        return _native_avg_pool1d(input, **params)


def _norm_pool_tuple(value, ndim, name):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) != ndim:
            raise ValueError(f"{name} expects {ndim} elements, got {value!r}")
        return tuple(int(v) for v in value)
    v = int(value)
    return (v,) * ndim


def _max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1,
                ceil_mode=False, return_indices=False):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import build_max_pool2d_args, dispatch_nn_aten
        args = build_max_pool2d_args(input, kernel_size, stride, padding, dilation, ceil_mode)
        handled, result = dispatch_nn_aten("max_pool2d_with_indices", args)
        if handled:
            if return_indices:
                return result
            return result[0] if isinstance(result, (tuple, list)) else result
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.entrypoints import max_pool2d as _native_max_pool2d
    unbatched = (input.ndim == 3)
    x = input.unsqueeze(0) if unbatched else input
    ks = _norm_pool_tuple(kernel_size, 2, "kernel_size")
    st = _norm_pool_tuple(stride, 2, "stride") if stride is not None else None
    pd = _norm_pool_tuple(padding, 2, "padding")
    dl = _norm_pool_tuple(dilation, 2, "dilation") if dilation is not None else 1
    with device_scope_like(input):
        out = _native_max_pool2d(
            x, ks, stride=st, padding=pd, dilation=dl,
            return_indices=bool(return_indices), ceil_mode=bool(ceil_mode),
        )
    if unbatched:
        if return_indices:
            return out[0].squeeze(0), out[1].squeeze(0)
        return out.squeeze(0)
    return out


def _max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1,
                ceil_mode=False, return_indices=False):
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.entrypoints import max_pool3d as _native_max_pool3d
    unbatched = (input.ndim == 4)
    x = input.unsqueeze(0) if unbatched else input
    ks = _norm_pool_tuple(kernel_size, 3, "kernel_size")
    st = _norm_pool_tuple(stride, 3, "stride") if stride is not None else None
    pd = _norm_pool_tuple(padding, 3, "padding")
    dl = _norm_pool_tuple(dilation, 3, "dilation") if dilation is not None else 1
    with device_scope_like(input):
        out = _native_max_pool3d(
            x, ks, stride=st, padding=pd, dilation=dl,
            return_indices=bool(return_indices), ceil_mode=bool(ceil_mode),
        )
    if unbatched:
        if return_indices:
            return out[0].squeeze(0), out[1].squeeze(0)
        return out.squeeze(0)
    return out


def _max_unpool2d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.unpool import (
        _max_unpool2d as _native_max_unpool2d,
        _max_unpool2d_parameters,
    )
    unbatched = (input.ndim == 3)
    x = input.unsqueeze(0) if unbatched else input
    idx = indices.unsqueeze(0) if unbatched else indices
    ks = _norm_pool_tuple(kernel_size, 2, "kernel_size")
    st = _norm_pool_tuple(stride, 2, "stride") if stride is not None else ks
    pd = _norm_pool_tuple(padding, 2, "padding")
    params = _max_unpool2d_parameters(ks, st)
    if _jittor_dtype_name(idx.dtype) != "int64":
        raise RuntimeError("elements in indices should be type int64 but got: %s" % _jittor_dtype_name(idx.dtype).title())
    b, c, ph, pw = (int(d) for d in x.shape)
    default_h = (ph - 1) * st[0] - 2 * pd[0] + ks[0]
    default_w = (pw - 1) * st[1] - 2 * pd[1] + ks[1]
    if output_size is not None:
        out_h, out_w = int(output_size[-2]), int(output_size[-1])
    else:
        out_h, out_w = default_h, default_w
    lower_h, lower_w = default_h - st[0], default_w - st[1]
    max_h, max_w = default_h + st[0], default_w + st[1]
    if output_size is not None and not (lower_h <= out_h <= max_h and lower_w <= out_w <= max_w):
        raise ValueError(f'invalid output_size "{tuple(output_size[-2:])}"')
    total = out_h * out_w
    if getattr(input, "is_cuda", False) is False and (bool((idx < 0).any()) or bool((idx >= total).any())):
        raise RuntimeError(f"Found an invalid max index (output volumes are of size {out_h}x{out_w})")
    with device_scope_like(input):
        out = x.reindex_reduce(
                op="add",
                shape=[b, c, out_h, out_w],
                indexes=[
                    "i0", "i1",
                    "@e0(i0,i1,i2,i3)/xshape3",
                    "@e0(i0,i1,i2,i3)%xshape3",
                ],
                extras=[idx],
            )
    return out.squeeze(0) if unbatched else out


def _max_unpool3d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.unpool import (
        _max_unpool3d as _native_max_unpool3d,
        _max_unpool3d_parameters,
    )
    unbatched = (input.ndim == 4)
    x = input.unsqueeze(0) if unbatched else input
    idx = indices.unsqueeze(0) if unbatched else indices
    ks = _norm_pool_tuple(kernel_size, 3, "kernel_size")
    st = _norm_pool_tuple(stride, 3, "stride") if stride is not None else ks
    pd = _norm_pool_tuple(padding, 3, "padding")
    params = _max_unpool3d_parameters(ks, st)
    if _jittor_dtype_name(idx.dtype) != "int64":
        raise RuntimeError("elements in indices should be type int64 but got: %s" % _jittor_dtype_name(idx.dtype).title())
    b, c, pd_in, ph, pw = (int(d) for d in x.shape)
    default = ((pd_in - 1) * st[0] - 2 * pd[0] + ks[0],
               (ph - 1) * st[1] - 2 * pd[1] + ks[1],
               (pw - 1) * st[2] - 2 * pd[2] + ks[2])
    if output_size is not None:
        out_d, out_h, out_w = int(output_size[-3]), int(output_size[-2]), int(output_size[-1])
    else:
        out_d, out_h, out_w = default
    lower = tuple(default[i] - st[i] for i in range(3))
    upper = tuple(default[i] + st[i] for i in range(3))
    if output_size is not None and not all(lower[i] <= (out_d, out_h, out_w)[i] <= upper[i] for i in range(3)):
        raise ValueError(f'invalid output_size "{tuple(output_size[-3:])}"')
    total = out_d * out_h * out_w
    if getattr(input, "is_cuda", False) is False and (bool((idx < 0).any()) or bool((idx >= total).any())):
        raise RuntimeError(f"Found an invalid max index (output volumes are of size {out_d}x{out_h}x{out_w})")
    with device_scope_like(input):
        out = x.reindex_reduce(
                op="add",
                shape=[b, c, out_d, out_h, out_w],
                indexes=[
                    "i0", "i1",
                    "@e0(i0,i1,i2,i3,i4)/(xshape4*xshape3)",
                    "@e0(i0,i1,i2,i3,i4)/xshape4%xshape3",
                    "@e0(i0,i1,i2,i3,i4)%xshape4",
                ],
                extras=[idx],
            )
    return out.squeeze(0) if unbatched else out


def _adaptive_max_pool3d(input, output_size, return_indices=False):
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.adaptive import _adaptive_max_pool3d as native
    with device_scope_like(input):
        return native(input, output_size=output_size, return_indices=return_indices)


def _adaptive_avg_pool3d(input, output_size):
    from jittor._core.var import device_scope_like
    from jittor.nn.functional.pooling.adaptive import (
        _adaptive_avg_pool3d as _native_adaptive_avg_pool3d,
    )
    if input.ndim not in (4, 5):
        raise RuntimeError(f"adaptive_avg_pool3d expects 4D or 5D input, got {input.ndim}D")
    unbatched = (input.ndim == 4)
    x = input.unsqueeze(0) if unbatched else input
    spatial = tuple(int(s) for s in x.shape[2:])
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 3:
            raise ValueError(f"adaptive_avg_pool3d expects 3 output sizes, got {output_size!r}")
        out_sz = tuple(spatial[i] if v is None else int(v) for i, v in enumerate(output_size))
    elif output_size is None:
        out_sz = spatial
    else:
        v = int(output_size)
        out_sz = (v, v, v)
    with device_scope_like(input):
        out = _native_adaptive_avg_pool3d(x, output_size=out_sz)
    return out.squeeze(0) if unbatched else out


def _selu_(input):
    return _selu(input, inplace=True)


def _hardtanh_(input, min_val=-1.0, max_val=1.0):
    return _hardtanh(input, min_val=min_val, max_val=max_val, inplace=True)


def _celu_(input, alpha=1.0):
    return _api_F_celu(input, alpha=alpha, inplace=True)


def _leaky_relu_(input, negative_slope=0.01):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        args = (input,) if negative_slope == 0.01 else (input, negative_slope)
        handled, result = dispatch_nn_aten("leaky_relu_", args, inplace_target=input)
        if handled:
            return result
    _check_activation_input(input, "leaky_relu_")
    trainable_ip = not jt.flags.no_grad and input.requires_grad
    if trainable_ip:
        _check_inplace_trainable(input)
        src = _inplace_view_src(input, True)
        res = _BACKEND_UNARY_EXT(src, 39, float(negative_slope), 0.0, _FAST_UNARY_USE_OUTPUT_GRAD)
        if res is not None:
            return _activation_result(input, res, True)
        if math.isnan(float(negative_slope)) or negative_slope < 0:
            out = jt.nn.leaky_relu(src, scale=negative_slope)
            out = _RejectInplaceBackward(
                "In-place leakyReLu backward calculation is triggered with a negative slope which is not supported.",
                out,
            )(src)
        else:
            tap = _ZeroGradTap.apply(src)
            out = _InplaceLeakyReluCPU(tap, negative_slope)(src)
        return _activation_result(input, out, True)
    out = jt.nn.leaky_relu(input, scale=negative_slope)
    return _activation_result(input, out, True)


def _elu_(input, alpha=1.0):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        handled, result = dispatch_nn_aten("elu_", (input, alpha), inplace_target=input)
        if handled:
            return result
    _check_activation_input(input, "elu_")
    trainable_ip = not jt.flags.no_grad and input.requires_grad
    if trainable_ip:
        _check_inplace_trainable(input)
        src = _inplace_view_src(input, True)
        res = _BACKEND_UNARY_EXT(src, 31, float(alpha), 0.0, _FAST_UNARY_USE_OUTPUT_GRAD)
        if res is not None:
            return _activation_result(input, res, True)
        le_zero = src <= 0
        negative_x = jt.ternary(le_zero, src, 0.0)
        out = jt.ternary(le_zero, alpha * jt.expm1(negative_x), src)
        if math.isnan(float(alpha)) or alpha < 0:
            out = _RejectInplaceBackward(
                "In-place elu backward calculation is triggered with a negative slope which is not supported.",
                out,
            )(src)
        return _activation_result(input, out, True)
    out = jt.nn.elu(input, alpha=alpha)
    return _activation_result(input, out, True)


def _rrelu(input, lower=1.0 / 8, upper=1.0 / 3, training=False, inplace=False):
    if inplace:
        return _rrelu_(input, lower, upper, training)
    _check_activation_input(input, "rrelu_with_noise_out" if training else "rrelu")
    return jt.nn.rrelu(input, lower, upper, training)


def _rrelu_(input, lower=1.0 / 8, upper=1.0 / 3, training=False):
    _check_activation_input(input, "rrelu_with_noise_out" if training else "rrelu_")
    _check_inplace_trainable(input)
    src = _inplace_view_src(input, True)
    out = jt.nn.rrelu(src, lower=lower, upper=upper, training=training)
    return _activation_result(input, out, True)


def _threshold(input, threshold, value, inplace=False):
    _check_activation_input(input, "threshold")
    if inplace:
        _check_inplace_trainable(input)
    src = _inplace_view_src(input, inplace)
    out = jt.ternary(src > threshold, src, jt.full_like(src, value))
    return _activation_result(input, out, inplace)


class _ZeroNorm(jt.Function):
    """The zero norm participates in backward but has no input derivative."""

    def execute(self, diff):
        return (diff != 0).cast(diff.dtype).sum(-1)

    def grad(self, grad_output):
        return None


def _binary_cross_entropy_with_logits(input, target, weight=None, size_average=None,
                                      reduce=None, reduction="mean", pos_weight=None):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    return _native_bce_logits(input, target, weight=weight, pos_weight=pos_weight,
                              reduction=reduction)


def _nll_loss(input, target, weight=None, size_average=None, ignore_index=-100,
              reduce=None, reduction="mean"):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    if weight is not None and input.ndim >= 1:
        c = int(input.shape[1]) if input.ndim >= 2 else int(input.shape[0])
        if weight.ndim != 1 or int(weight.shape[0]) != c:
            raise RuntimeError(f"weight tensor should be defined either for all {c} classes or no classes but got weight tensor of shape: {list(weight.shape)}")
    return _native_nll(input, target, weight=weight, ignore_index=ignore_index, reduction=reduction)


def _regression_loss(fn, input, target, size_average, reduce, reduction, weight):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    if weight is None:
        return fn(input, target, reduction=reduction)
    if weight.shape != input.shape:
        raise ValueError("Weights and input must have the same size.")
    weighted = fn(input, target, reduction="none") * weight
    if reduction == "mean":
        return weighted.sum() / weight.sum()
    return _reduce(weighted, reduction)


def _mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    return _regression_loss(_native_mse, input, target, size_average, reduce, reduction, weight)


def _l1_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    return _regression_loss(_native_l1, input, target, size_average, reduce, reduction, weight)


def _triplet(anchor, positive, negative, margin=1.0, p=2.0, eps=1e-6,
             swap=False, size_average=None, reduce=None, reduction="mean"):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    if margin <= 0:
        raise ValueError(f"margin must be greater than 0, got {margin}")

    def _d(a, b):
        diff = a - b + eps
        if p == 0:
            return _ZeroNorm()(diff)
        return jt.linalg.vector_norm(diff, ord=p, dim=-1)

    dp, dn = _d(anchor, positive), _d(anchor, negative)
    if swap:
        # Reduce both distances together to split the derivative at ties.
        dn = jt.amin(jt.stack([dn, _d(positive, negative)]), dim=0)
    raw = margin + dp - dn
    loss = jt.ternary(raw < 0, jt.zeros_like(raw), raw)
    return _reduce(loss, reduction)


def _poisson_nll(input, target, log_input=True, full=False, size_average=None,
                 eps=1e-8, reduce=None, reduction="mean"):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    loss = (jt.exp(input) - target * input) if log_input else (input - target * jt.log(input + eps))
    if full:
        import math as _mp
        stir = target * jt.log(jt.maximum(target, eps)) - target + 0.5 * jt.log(2 * _mp.pi * jt.maximum(target, eps))
        loss = loss + jt.ternary(target > 1, stir, jt.zeros_like(target))
    return _reduce(loss, reduction)

from types import MappingProxyType
from ..compat_final_batch45 import multilabel_margin_loss as _multilabel_margin_loss
from .loss_modules import (LOSS_CLASSES, OVERRIDE_LOSS_CLASSES, PixelShuffle, PixelUnshuffle, UpsamplingNearest2d, UpsamplingBilinear2d)
from .extra_api import _adapt_extra, _rms_norm_portable_fp32, _try_acl_rms_norm, _try_single_round_rms_norm

_JT_SOFTMAX = None
_JT_LOG_SOFTMAX = None

def _rocm_eager_functionals(tensor_type, parameter_type, dtypes, gelu, layer_norm, softmax):
    """Bypass Python provider selection for settled ROCm inference operands.

    The existing native launchers own storage, placement, capture, allocator
    and execution admission. Cache only the registry decision, not eligibility
    of a tensor. The softmax log provider is disjoint from ordinary softmax.
    """
    from jittor._runtime import dispatch, step_capture
    from jittor.backends.rocm.kernels import gelu as gelu_provider
    from jittor.backends.rocm.kernels import normalization, fused_softmax_rocm, loss_rows
    from jittor.backends.rocm.kernels import softmax as softmax_provider

    core = jt.core
    dispatch_dict = vars(dispatch)

    def registry_guard(specs):
        # Capture the stock registration objects, not just their names: a
        # scoped override can reuse the provider but change its predicate.
        originals = tuple(dispatch._candidates(op, 'rocm') for op, _, _ in specs)
        for entries, (_, names, allowed_dtypes) in zip(originals, specs):
            owners = tuple((getattr(e.implementation, '__name__', None),
                            getattr(e.supports, '__name__', None)) for e in entries)
            if (owners != names or any(e.runtime_modes is not None or e.priority != 100
                    or e.dtypes is None or not allowed_dtypes.issubset(e.dtypes)
                    or getattr(e.implementation, '__module__', None) != 'jittor.backends.rocm.kernels'
                    or getattr(e.supports, '__module__', None) != 'jittor.backends.rocm.kernels'
                    for e in entries)):
                return lambda: False
        epoch = -1
        eligible = False

        def admitted():
            nonlocal epoch, eligible
            generation = dispatch.generation
            if epoch != generation:
                eligible = True
                for (op, _, _), expected in zip(specs, originals):
                    actual = dispatch._candidates(op, 'rocm')
                    if len(actual) != len(expected) or any(a is not b for a, b in zip(actual, expected)):
                        eligible = False
                        break
                epoch = generation
            flags = jt.flags
            return (eligible and epoch == dispatch.generation
                    and flags.no_grad and not flags.amp_reg and not flags.keep_graph
                    and jt.code is jt._native_code
                    and dispatch_dict['select_kernel'] is dispatch_dict['_NATIVE_SELECT_OWNER']
                    and dispatch_dict['dispatch_context'] is dispatch_dict['_NATIVE_DISPATCH_CONTEXT']
                    and dispatch_dict['_NATIVE_SELECT'] is core._kernel_select
                    and not step_capture.tracing())
        return admitted

    low_precision = frozenset(('float16', 'bfloat16'))
    floating = low_precision | {'float32'}
    gelu_admitted = registry_guard((
        ('nn.gelu.training', (('_gelu_gelu_training', '_gelu_supports_training'),), floating),
        ('nn.gelu.inference', (('_gelu_gelu', '_gelu_supported'),), low_precision),
    ))
    ln_admitted = registry_guard((
        ('nn.layer_norm.inference', (('_layer_norm', '_supports_layer_norm'),), floating),
    ))
    sm_admitted = registry_guard((
        ('nn.softmax', (('_fused_softmax_rocm_softmax', '_softmax_supported'),
                        ('_loss_rows_log_softmax', '_loss_rows_supports_log_softmax')), floating),
    ))
    kinds = (tensor_type, parameter_type, jt.Var, int, float)
    narrow = (dtypes['float16'], dtypes['bfloat16'])
    # Lazy registry wrappers resolve these attributes on every call. Respect
    # replacements of the Python owners as well as registry overrides.
    gelu_impl, gelu_support, gelu_training_support = (
        gelu_provider.gelu, gelu_provider.supported, gelu_provider.supports_training)
    ln_impl, ln_support = normalization.layer_norm, normalization.supports_layer_norm
    sm_impl, sm_support, sm_ordinary, sm_ordinary_support, sm_log_support = (
        fused_softmax_rocm.softmax, fused_softmax_rocm.supported,
        fused_softmax_rocm._ordinary_softmax, softmax_provider.supported,
        loss_rows.supports_log_softmax)
    # Capture launchers once, but continue to honor replacement of the core
    # entry points themselves by checking their identity before calling.
    launch_gelu = core._rocm_eager_gelu
    launch_ln = core._rocm_eager_layer_norm
    launch_sm = core._rocm_eager_softmax

    @wraps(gelu)
    def direct_gelu(input, approximate='none'):
        if (type(input) is tensor_type and type(approximate) is str and approximate == 'tanh'
                and input.placement_backend == 3 and input.is_finished and input.dtype in narrow
                and gelu_admitted()
                and gelu_provider.gelu is gelu_impl and gelu_provider.supported is gelu_support
                and gelu_provider.supports_training is gelu_training_support
                and core._rocm_eager_gelu is launch_gelu):
            result = launch_gelu(input, True)
            if result is not None:
                return result
        return gelu(input, approximate=approximate)

    @wraps(layer_norm)
    def direct_layer_norm(input, normalized_shape, weight=1, bias=0, eps=1e-5, elementwise_affine=True):
        if (elementwise_affine is True and type(input) is tensor_type
                and input.placement_backend == 3 and input.is_finished
                and type(normalized_shape) in (tuple, list)
                and (len(normalized_shape) == 1 and type(normalized_shape[0]) is int
                     and 0 < normalized_shape[0] <= 4096
                     or len(normalized_shape) > 1
                     and all(type(d) is int and 0 < d <= 4096 for d in normalized_shape))
                and type(eps) in (int, float) and math.isfinite(eps)
                and (weight is None or type(weight) in kinds)
                and (bias is None or type(bias) in kinds)
                and ln_admitted()
                and normalization.layer_norm is ln_impl
                and normalization.supports_layer_norm is ln_support
                and core._rocm_eager_layer_norm is launch_ln):
            result = launch_ln(input, normalized_shape, weight, bias, eps)
            if result is not None:
                # The provider publishes this offer for a subsequent modulated
                # normalization. Keep the same provenance for scalar affine.
                if (len(normalized_shape) == 1 and input.ndim in (2, 3)
                        and (weight is None or type(weight) in (int, float) and weight == 1)
                        and (bias is None or type(bias) in (int, float) and bias == 0)):
                    result._jt_plain_ln = (input, float(eps))
                return result
        return layer_norm(input, normalized_shape, weight, bias, eps, elementwise_affine)

    @wraps(softmax)
    def direct_softmax(input, dim=None, _stacklevel=3, dtype=None):
        if (dtype is None and type(input) is tensor_type and type(dim) is int
                and -(1 << 63) <= dim < (1 << 63) and input.placement_backend == 3
                and input.is_finished and sm_admitted()
                and fused_softmax_rocm.softmax is sm_impl
                and fused_softmax_rocm.supported is sm_support
                and fused_softmax_rocm._ordinary_softmax is sm_ordinary
                and softmax_provider.supported is sm_ordinary_support
                and loss_rows.supports_log_softmax is sm_log_support
                and core._rocm_eager_softmax is launch_sm):
            result = launch_sm(input, dim, False)
            if result is not None:
                return result
        return softmax(input, dim, _stacklevel, dtype)

    return direct_gelu, direct_layer_norm, direct_softmax


_CANONICAL_SOFTMAX_IMPLS = None
_RECORD_PENDING_SOFTMAX = None
_RECORD_PENDING_LOG_SOFTMAX = None
_SOFTMAX_OVERRIDE_GEN = -1
_SOFTMAX_OVERRIDE_CACHE = True
_JT_FLAGS = jt.flags
_FAST_SM_DTYPES_OBJ = None
_FAST_SM_FP32_DTYPES = None


def _get_canonical_softmax_impls():
    global _CANONICAL_SOFTMAX_IMPLS, _RECORD_PENDING_SOFTMAX, _RECORD_PENDING_LOG_SOFTMAX
    if _CANONICAL_SOFTMAX_IMPLS is None:
        try:
            from jittor.backends.cuda.kernels.nn import softmax_cuda as _sc
            fn = getattr(_sc, "_softmax_v1", None)
            raw = getattr(fn, "__wrapped__", fn)
            _CANONICAL_SOFTMAX_IMPLS = (raw,) if raw is not None else ()
            _RECORD_PENDING_SOFTMAX = getattr(_sc, "_record_pending_softmax", None)
            _RECORD_PENDING_LOG_SOFTMAX = getattr(_sc, "_record_pending_log_softmax", None)
        except ImportError as exc:
            from ....diagnostics import swallowed
            swallowed("torch/installers/nn/functional.py _get_canonical_softmax_impls", exc)
            _CANONICAL_SOFTMAX_IMPLS = ()
    return _CANONICAL_SOFTMAX_IMPLS


def _refresh_softmax_override(cur_gen):
    global _SOFTMAX_OVERRIDE_GEN, _SOFTMAX_OVERRIDE_CACHE
    canonical = _get_canonical_softmax_impls()
    entries = _JT_DISPATCH._kernels.get(("nn.softmax", "cuda"))
    overridden = (
        not canonical
        or not entries
        or len(entries) != len(canonical)
        or any(getattr(e, "implementation", None) not in canonical for e in entries)
    )
    _SOFTMAX_OVERRIDE_GEN = _JT_DISPATCH.generation
    _SOFTMAX_OVERRIDE_CACHE = overridden
    return overridden


def _ensure_fast_sm_dtypes():
    global _FAST_SM_DTYPES_OBJ, _FAST_SM_FP32_DTYPES
    if _FAST_SM_DTYPES_OBJ is None:
        _t_ns = get_install_context(jt).target_namespace
        _t_dtypes = tuple(
            getattr(_t_ns, k) for k in ("float32", "float16", "bfloat16") if hasattr(_t_ns, k)
        )
        _t_fp32 = (getattr(_t_ns, "float32"),) if hasattr(_t_ns, "float32") else ()
        _FAST_SM_DTYPES_OBJ = frozenset(_t_dtypes + (jt.float32, jt.float16, jt.bfloat16))
        _FAST_SM_FP32_DTYPES = frozenset(_t_fp32 + (jt.float32,))


def _implicit_softmax_dim(input, name, stacklevel):
    ndim = int(input.ndim)
    dim = 0 if ndim in (0, 1, 3) else 1
    warnings.warn(
        "Implicit dimension choice for %s has been deprecated. "
        "Change the call to include dim=%d as an argument." % (name, dim),
        UserWarning, stacklevel=max(1, int(stacklevel) - 1))
    return dim


def _softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dtype is not None:
        input = input.cast(_dtype_to_str(dtype))
    if dim is None:
        dim = _implicit_softmax_dim(input, "softmax", _stacklevel)
    if (type(dim) is int and isinstance(input, jt.Var)
            and input.placement_backend == 1 and not _JT_FLAGS.amp_reg):
        if _FAST_SM_DTYPES_OBJ is None:
            _ensure_fast_sm_dtypes()
        cur_gen = _JT_DISPATCH.generation
        overridden = (
            _SOFTMAX_OVERRIDE_CACHE
            if cur_gen == _SOFTMAX_OVERRIDE_GEN
            else _refresh_softmax_override(cur_gen)
        )
        if not overridden:
            shape = input.shape
            nd = len(shape)
            norm_dim = dim + nd if dim < 0 else dim
            if nd > 0 and norm_dim == nd - 1:
                sm_len = shape[-1]
                dt = input.dtype
                if (sm_len > 0 and input.numel() > 0 and dt in _FAST_SM_DTYPES_OBJ
                        and (sm_len <= 65536 or dt not in _FAST_SM_FP32_DTYPES)):
                    is_fin = input.is_finished
                    if is_fin or (
                        not (nd == 4 and 16 <= sm_len <= 2048 and dt in _FAST_SM_FP32_DTYPES
                             and input._producer_op() == "ternary")
                        and not (_JT_FLAGS.no_grad and nd in (3, 4)
                                 and ((nd == 4 and 16 <= sm_len <= 64
                                       and (input.numel() // sm_len) >= 1024)
                                      or sm_len >= 128))
                    ):
                        res = _BACKEND_SOFTMAX(input, norm_dim, False)
                        if res is not None:
                            if sm_len > 4096 and not res.is_finished and _RECORD_PENDING_SOFTMAX is not None:
                                _RECORD_PENDING_SOFTMAX(res, input)
                            return res
    fn = _JT_SOFTMAX
    if fn is not None:
        return fn(input, dim=dim)
    _context = get_install_context(jt)
    _jt_softmax = _context.state["nn_functional_native"]['_jt_softmax']
    return _jt_softmax(input, dim=dim)


def _log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    # torch: F.log_softmax(input, dim=None, _stacklevel=3, dtype=None); dtype
    # casts the input first (losses ask for float32 log-probabilities of half
    # logits). The native function takes no dtype, as with softmax above.
    if dtype is not None:
        input = input.cast(_dtype_to_str(dtype))
    if dim is None:
        dim = _implicit_softmax_dim(input, "log_softmax", _stacklevel)
    if (type(dim) is int and isinstance(input, jt.Var)
            and input.placement_backend == 1 and not _JT_FLAGS.amp_reg):
        if _FAST_SM_DTYPES_OBJ is None:
            _ensure_fast_sm_dtypes()
        cur_gen = _JT_DISPATCH.generation
        overridden = (
            _SOFTMAX_OVERRIDE_CACHE
            if cur_gen == _SOFTMAX_OVERRIDE_GEN
            else _refresh_softmax_override(cur_gen)
        )
        if not overridden:
            shape = input.shape
            nd = len(shape)
            norm_dim = dim + nd if dim < 0 else dim
            if nd > 0 and norm_dim == nd - 1:
                sm_len = shape[-1]
                dt = input.dtype
                if (sm_len > 0 and input.numel() > 0 and dt in _FAST_SM_DTYPES_OBJ
                        and (sm_len <= 65536 or dt not in _FAST_SM_FP32_DTYPES)):
                    res = _BACKEND_SOFTMAX(input, norm_dim, True)
                    if res is not None:
                        if (not res.is_finished and input._storage_is_contiguous()
                                and _RECORD_PENDING_LOG_SOFTMAX is not None):
                            _RECORD_PENDING_LOG_SOFTMAX(res, input)
                        return res
    fn = _JT_LOG_SOFTMAX
    if fn is not None:
        return fn(input, dim=dim)
    _context = get_install_context(jt)
    _jt_log_softmax = _context.state["nn_functional_native"]['_jt_log_softmax']
    return _jt_log_softmax(input, dim=dim)


def _linear_interpolate_1d(input, size, scale_factor, align_corners, recompute_scale_factor):
    if input.ndim != 3:
        raise NotImplementedError("linear interpolation requires input shaped (N, C, L)")
    if not input.is_floating_point():
        raise RuntimeError("linear interpolation requires floating-point input")
    if (size is None) == (scale_factor is None):
        raise ValueError("specify exactly one of size and scale_factor")

    length = int(input.shape[-1])
    scale = None
    if size is not None:
        if recompute_scale_factor:
            raise ValueError("recompute_scale_factor is only applicable to scale_factor")
        if isinstance(size, (tuple, list)):
            if len(size) != 1:
                raise ValueError("size must specify one spatial dimension")
            size = size[0]
        output_length = operator.index(size)
    else:
        if isinstance(scale_factor, (tuple, list)):
            if len(scale_factor) != 1:
                raise ValueError("scale_factor must specify one spatial dimension")
            scale_factor = scale_factor[0]
        factor = float(scale_factor)
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("scale_factor must be finite and positive")
        output_length = math.floor(length * factor)
        if not recompute_scale_factor:
            scale = 1.0 / factor
    if length <= 0 or output_length <= 0:
        raise RuntimeError("input and output lengths must be positive")
    if length == output_length:
        return input.clone()

    dtype = _dtype_to_str(input.dtype)
    compute_dtype = "float64" if dtype == "float64" else "float32"
    positions = jt.arange(output_length, dtype=compute_dtype)
    if align_corners:
        ratio = (length - 1) / (output_length - 1) if output_length > 1 else 0.0
        positions = positions * ratio
    else:
        ratio = length / output_length if scale is None else scale
        positions = (positions + 0.5) * ratio - 0.5
    positions = positions.clamp(0.0, length - 1)
    left = positions.cast("int64")
    right = (left + 1).clamp(0, length - 1)
    weight = positions - left.cast(compute_dtype)
    first = jt.index_select(input, 2, left).cast(compute_dtype)
    second = jt.index_select(input, 2, right).cast(compute_dtype)
    return (first * (1 - weight) + second * weight).cast(dtype)


def _interpolate_2d_scale_factor(input, scale_factor, mode, align_corners,
                                 recompute_scale_factor, _jt_interpolate):
    if isinstance(scale_factor, (tuple, list)):
        if len(scale_factor) != 2:
            raise ValueError(f"{mode} scale_factor must have two spatial factors")
        sf_h, sf_w = float(scale_factor[0]), float(scale_factor[1])
    else:
        sf_h = sf_w = float(scale_factor)
    if not (math.isfinite(sf_h) and math.isfinite(sf_w)) or sf_h <= 0 or sf_w <= 0:
        raise ValueError("scale_factor must be finite and positive")
    n, c, h, w = (int(d) for d in input.shape)
    out_h = math.floor(h * sf_h)
    out_w = math.floor(w * sf_w)
    if out_h <= 0 or out_w <= 0:
        raise RuntimeError(f"Output size ({out_h}, {out_w}) must be positive")
    exact_size = (h * sf_h == float(out_h) and w * sf_w == float(out_w))
    if mode in ("bilinear", "bicubic") and out_h == h and out_w == w:
        # PyTorch CPU keeps bicubic scale-factor sampling when the rounded
        # output happens to equal the input. CUDA has an identity fast path.
        if not (mode == "bicubic" and getattr(input, "is_cuda", False) is False):
            return input.clone()
    if align_corners or recompute_scale_factor or exact_size:
        return _jt_interpolate(input, size=(out_h, out_w), scale_factor=None,
                               mode=mode, align_corners=align_corners)
    if mode == "nearest-exact":
        # A fractional scale must survive rounding of the output size.
        return _nearest_spatial(input, None, (sf_h, sf_w), False, exact=True)
    from jittor.nn.functional.interpolation import _interpolate as _interp_coords
    nid, cid, hid, wid = jt.index((n, c, out_h, out_w))
    in_dtype = _jittor_dtype_name(input.dtype)
    if in_dtype == "float64":
        hid, wid = hid.float64(), wid.float64()
    cpu_input = getattr(input, "is_cuda", False) is False
    scale_h = 1.0 if (mode == "nearest" and out_h == h) or (cpu_input and mode == "bilinear" and out_h == h) else (1.0 / sf_h)
    scale_w = 1.0 if (mode == "nearest" and out_w == w) or (cpu_input and mode == "bilinear" and out_w == w) else (1.0 / sf_w)
    if mode == "nearest":
        x = jt.floor(hid * scale_h).clamp(0, h - 1)
        y = jt.floor(wid * scale_w).clamp(0, w - 1)
    elif mode == "bicubic":
        x = (hid + 0.5) * scale_h - 0.5
        y = (wid + 0.5) * scale_w - 0.5
    else:
        x = ((hid + 0.5) * scale_h - 0.5).clamp(0, h - 1)
        y = ((wid + 0.5) * scale_w - 0.5).clamp(0, w - 1)
    res = _interp_coords(input, x, y, (nid, cid), mode)
    if mode in ("bilinear", "bicubic") and _jittor_dtype_name(res.dtype) != in_dtype:
        res = res.cast(input.dtype)
    return res


def _trilinear_interpolate_3d(input, size, scale_factor, align_corners, recompute_scale_factor):
    if input.ndim != 5:
        raise NotImplementedError(
            f"Got {input.ndim}D input, but trilinear mode needs 5D input"
        )
    if not input.is_floating_point():
        raise RuntimeError("trilinear interpolation requires floating-point input")
    if (size is None) == (scale_factor is None):
        raise ValueError("either size or scale_factor should be defined")
    in_spatial = tuple(int(d) for d in input.shape[2:])
    if size is not None:
        if isinstance(size, (tuple, list)):
            if len(size) != 3:
                raise ValueError(
                    f"Input and output must have the same number of spatial dimensions, "
                    f"but got input with spatial dimensions of {list(in_spatial)} "
                    f"and output size of {list(size)}."
                )
            targets = tuple(operator.index(s) for s in size)
        else:
            targets = (operator.index(size),) * 3
        factors = (None, None, None)
    else:
        if isinstance(scale_factor, (tuple, list)):
            if len(scale_factor) != 3:
                raise ValueError("trilinear scale_factor must have three spatial factors")
            raw_factors = scale_factor
        else:
            raw_factors = (scale_factor,) * 3
        factors = []
        targets = []
        for length, sf in zip(in_spatial, raw_factors):
            f = float(sf)
            if not math.isfinite(f) or f <= 0:
                raise ValueError("scale_factor must be finite and positive")
            factors.append(f)
            targets.append(math.floor(length * f))
        factors = tuple(factors)
        targets = tuple(targets)

    if any(d <= 0 for d in in_spatial):
        raise RuntimeError(
            f"Input and output sizes should be greater than 0, but got input spatial {in_spatial}"
        )
    if any(t < 0 for t in targets):
        raise RuntimeError(f"Output sizes must be non-negative, got {targets}")
    if any(t == 0 for t in targets):
        raise RuntimeError(
            f"Input and output sizes should be greater than 0, but got input {in_spatial} output {targets}"
        )
    if targets == in_spatial:
        return input.clone()

    in_dtype = _jittor_dtype_name(input.dtype)
    compute_dtype = "float64" if in_dtype == "float64" else "float32"
    result = input.cast(compute_dtype) if in_dtype != compute_dtype else input
    for axis, length, target, factor in zip((2, 3, 4), in_spatial, targets, factors):
        if align_corners:
            if length == target:
                continue
            ratio = (length - 1) / (target - 1) if target > 1 else 0.0
            positions = jt.arange(target, dtype=compute_dtype) * ratio
        else:
            scale = None if (size is not None or recompute_scale_factor) else (1.0 / factor)
            cpu_input = getattr(input, "is_cuda", False) is False
            if length == target and (scale is None or scale == 1.0 or (cpu_input and size is None)):
                continue
            ratio = (length / target) if scale is None else scale
            positions = (jt.arange(target, dtype=compute_dtype) + 0.5) * ratio - 0.5
        positions = positions.clamp(0.0, length - 1)
        left = positions.cast("int64")
        right = (left + 1).clamp(0, length - 1)
        weight = positions - left.cast(compute_dtype)
        w_shape = [1, 1, 1, 1, 1]
        w_shape[axis] = target
        weight = weight.reshape(w_shape)
        first = jt.index_select(result, axis, left)
        second = jt.index_select(result, axis, right)
        result = first * (1.0 - weight) + second * weight
    if in_dtype != compute_dtype:
        result = result.cast(input.dtype)
    return result


def _nearest_spatial(input, size, scale_factor, recompute, *, exact=False):
    if (size is None) == (scale_factor is None):
        raise ValueError("Specify either size or scale_factor for interpolation")
    args = size if size is not None else scale_factor
    if not isinstance(args, (tuple, list)):
        args = (args,) * (input.ndim - 2)
    if len(args) != input.ndim - 2:
        raise ValueError("Input and output must have the same number of spatial dimensions")

    # Separate axis gathers keep the index tensors one-dimensional. Backward
    # accumulates repeated samples through the existing index_select rule.
    result = input
    for axis, arg in enumerate(args, 2):
        length = input.shape[axis]
        if size is not None:
            target = operator.index(arg)
        else:
            factor = float(arg)
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError("scale_factor must be finite and positive")
            target = math.floor(length * factor)
        if min(length, target) <= 0:
            raise RuntimeError("Input and output spatial sizes must be positive")
        # An explicit fractional scale need not equal the rounded size ratio.
        scale = length / target if size is not None or recompute else 1.0 / factor
        if length == target and scale == 1.0:
            continue
        dst = jt.arange(target, dtype="float32")
        positions = ((dst + 0.5 if exact else dst) * scale).int64()
        result = jt.index_select(result, axis, positions.minimum(length - 1))
    return result.clone() if result is input else result


def _interpolate(input=None, size=None, scale_factor=None,
                 mode="nearest", align_corners=None,
                 recompute_scale_factor=None, antialias=False,
                 **_kw):
    if input is None:
        input = _kw.pop("X")
    # Tensor.shape slices carry concrete dimensions in a native NanoVector.
    # Give interpolation the same spatial tuple as Tensor.size()[2:].
    if isinstance(size, jt.NanoVector):
        size = tuple(size)
    if size is not None and scale_factor is not None:
        raise ValueError("only one of size or scale_factor should be defined")
    if size is not None and recompute_scale_factor:
        raise ValueError(
            "recompute_scale_factor is not meaningful with an explicit size."
        )
    if align_corners is not None and mode in ("nearest", "nearest-exact", "area"):
        raise ValueError(
            "align_corners option can only be set with the interpolating modes: "
            "linear | bilinear | bicubic | trilinear"
        )
    if mode == "nearest-exact" and (size is None) == (scale_factor is None):
        raise ValueError("Specify either size or scale_factor for interpolation")
    if mode != "area" and input.ndim in (3, 4, 5) and input.shape[1] == 0:
        raise RuntimeError(
            f"Non-empty {input.ndim}D data tensor expected but got a tensor with sizes {list(input.shape)}"
        )
    ac = False if align_corners is None else align_corners
    if (_active_threads and any_torch_dispatch_mode_on_stack()
            and not antialias and input.ndim == 4 and mode in ("nearest", "bilinear")):
        from ..._aten_nn_kernels import dispatch_nn_aten
        in_h, in_w = int(input.shape[2]), int(input.shape[3])
        aten_args = None
        if size is not None:
            if isinstance(size, (tuple, list)):
                if len(size) != 2:
                    raise ValueError(
                        f"Input and output must have the same number of spatial dimensions, "
                        f"but got input with spatial dimensions of {[in_h, in_w]} "
                        f"and output size of {list(size)}."
                    )
                out_size = [operator.index(size[0]), operator.index(size[1])]
            else:
                s = operator.index(size)
                out_size = [s, s]
            aten_args = (input, out_size) if mode == "nearest" else (input, out_size, bool(ac))
        elif scale_factor is not None:
            if isinstance(scale_factor, (tuple, list)):
                if len(scale_factor) != 2:
                    raise ValueError(f"{mode} scale_factor must have two spatial factors")
                sh, sw = float(scale_factor[0]), float(scale_factor[1])
            else:
                sh = sw = float(scale_factor)
            if not (math.isfinite(sh) and math.isfinite(sw)) or sh <= 0 or sw <= 0:
                raise ValueError("scale_factor must be finite and positive")
            out_h, out_w = int(math.floor(in_h * sh)), int(math.floor(in_w * sw))
            if out_h <= 0 or out_w <= 0:
                raise RuntimeError(f"Output size ({out_h}, {out_w}) must be positive")
            out_size = [out_h, out_w]
            if recompute_scale_factor:
                aten_args = (input, out_size) if mode == "nearest" else (input, out_size, bool(ac))
            else:
                aten_args = (
                    (input, out_size, sh, sw) if mode == "nearest"
                    else (input, out_size, bool(ac), sh, sw)
                )
        if aten_args is not None:
            op_name = "upsample_nearest2d" if mode == "nearest" else "upsample_bilinear2d"
            handled, result = dispatch_nn_aten(op_name, aten_args)
            if handled:
                return result
    if antialias:
        return _interpolate_antialiased(input, size, scale_factor, mode, ac, recompute_scale_factor)
    _context = get_install_context(jt)
    _jt_interpolate = _context.state["nn_functional_native"]['_jt_interpolate']
    # Resize creates coordinate tensors internally. Allocate them on the
    # input device even when the process is currently using an accelerator.
    with tensor_frontend(_context.target_namespace.Var, device=input.device):
        if input.ndim == 5 and mode == "nearest":
            return _nearest_spatial(input, size, scale_factor, recompute_scale_factor)
        if mode == "linear":
            return _linear_interpolate_1d(input, size, scale_factor, ac, recompute_scale_factor)
        if mode == "trilinear":
            return _trilinear_interpolate_3d(input, size, scale_factor, ac, recompute_scale_factor)
        # The optional dense inference provider can carry Torch's explicit
        # scale and round once to the input dtype, before entering the legacy
        # native resize graph (whose bilinear arithmetic promotes to float32).
        if not _kw:
            from jittor._runtime.dispatch import try_dispatch
            result = try_dispatch('nn.interpolate.inference', input, size, scale_factor,
                                  mode, ac, recompute_scale_factor)
            if result is not None:
                return result
        if mode == "nearest-exact" and input.ndim in (3, 5):
            return _nearest_spatial(input, size, scale_factor, recompute_scale_factor, exact=True)
        if (scale_factor is not None and size is None
                and input.ndim == 4 and mode in ("nearest", "nearest-exact", "bilinear", "bicubic")):
            return _interpolate_2d_scale_factor(
                input, scale_factor, mode, ac, recompute_scale_factor, _jt_interpolate,
            )
        if mode == "area" and input.ndim in (3, 4, 5):
            spatial = input.ndim - 2
            if (size is None) == (scale_factor is None):
                raise ValueError("either size or scale_factor should be defined")
            if size is None:
                sfs = (tuple(scale_factor) if isinstance(scale_factor, (tuple, list))
                       else (scale_factor,) * spatial)
                if len(sfs) != spatial:
                    raise ValueError(f"area scale_factor must have {spatial} spatial factor(s)")
                out_sizes = []
                for d, sf in zip(input.shape[2:], sfs):
                    f = float(sf)
                    if not math.isfinite(f) or f < 0:
                        raise ValueError("scale_factor must be finite and non-negative")
                    out_sizes.append(math.floor(int(d) * f))
                size = tuple(out_sizes)
                scale_factor = None
            elif isinstance(size, (tuple, list)):
                if len(size) != spatial:
                    raise ValueError(
                        f"Input and output must have the same number of spatial dimensions, "
                        f"but got input with spatial dimensions of {list(input.shape[2:])} "
                        f"and output size of {list(size)}."
                    )
                size = tuple(operator.index(s) for s in size)
            else:
                size = (operator.index(size),) * spatial
            if any(int(d) <= 0 for d in input.shape[2:]):
                raise RuntimeError(
                    f"Input sizes should be greater than 0, but got input spatial {tuple(int(d) for d in input.shape[2:])}"
                )
            if any(s < 0 for s in size):
                raise RuntimeError(f"Output sizes must be non-negative, got {size}")
            if any(s == 0 for s in size):
                out_shape = tuple(int(d) for d in input.shape[:2]) + size
                empty = jt.zeros(out_shape, dtype=input.dtype)
                if input.requires_grad:
                    empty = empty + (input.sum() * 0).cast(input.dtype)
                return empty
            if input.ndim == 3:
                from jittor.nn.functional.pooling.pooling_1d import _adaptive_avg_pool1d
                return _adaptive_avg_pool1d(input, output_size=size[0])
            if input.ndim == 5:
                return _adaptive_avg_pool3d(input, size)
        if input.ndim == 3 and mode == "nearest":
            from jittor.nn.functional.interpolation import _nearest_interpolate_1d
            return _nearest_interpolate_1d(input, size, scale_factor, recompute_scale_factor=recompute_scale_factor)
        return _jt_interpolate(input, size=size,
                               scale_factor=scale_factor, mode=mode,
                               align_corners=ac)


def _cross_entropy(input, target, weight=None, size_average=None,
                   ignore_index=-100, reduce=None, reduction="mean",
                   label_smoothing=0.0):
    from jittor._runtime.amp_context import torch_autocast_active
    from jittor.nn.functional._amp import prefers_half
    if ignore_index is None:
        raise TypeError("cross_entropy_loss(): argument 'ignore_index' must be int, not NoneType")
    if label_smoothing < 0:
        label_smoothing = 0.0
    if label_smoothing > 1:
        raise RuntimeError(f"label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}")
    if "int" in _jittor_dtype_name(input.dtype):
        raise NotImplementedError("log_softmax_lastdim_kernel_impl not implemented for integer input")
    if _jittor_dtype_name(target.dtype) not in ("int64",) and target.ndim != input.ndim:
        raise RuntimeError("expected scalar type Long but found %s" % _jittor_dtype_name(target.dtype).title())
    # Cross entropy is a float32 autocast operation, including its reduction
    # and log-softmax. Merely casting the input leaves the AMP register able
    # to lower the intermediates again.
    if (torch_autocast_active() and prefers_half()
            and _jittor_dtype_name(input.dtype) in ("float32", "float16", "bfloat16")):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return _cross_entropy(input.float32(), target,
                None if weight is None else weight.float32(), size_average,
                ignore_index, reduce, reduction, label_smoothing)
    # torch: a floating-point target with the SAME shape as input is a
    # class-probability ("soft label") target (mixup / distillation / soft
    # label-smoothing). jittor's cross_entropy_loss only understands integer
    # class-index targets, so handle the soft case here.
    _context = get_install_context(jt)
    nn = _context.target_namespace.nn
    _jt_ce = _context.state["nn_functional_native"]['_jt_ce']
    reduction = _legacy_reduction(reduction, size_average, reduce)
    _check_reduction(reduction)
    if weight is not None and input.ndim >= 1:
        c_chk = int(input.shape[1]) if input.ndim >= 2 else int(input.shape[-1])
        if weight.ndim != 1 or int(weight.shape[0]) != c_chk:
            raise RuntimeError(f"weight tensor should be defined either for all {c_chk} classes or no classes but got weight tensor of shape: {list(weight.shape)}")
    if (isinstance(target, jt.Var) and target.ndim == input.ndim
            and "int" not in _jittor_dtype_name(target.dtype)):
        if tuple(int(s) for s in target.shape) != tuple(int(s) for s in input.shape):
            raise RuntimeError(
                "Expected target shape %s to match input shape %s for floating-point target"
                % (tuple(target.shape), tuple(input.shape)))
        if ignore_index is not None and int(ignore_index) >= 0:
            raise RuntimeError(
                "ignore_index is not supported for floating-point targets")
        Cc = int(input.shape[1]) if input.ndim >= 2 else int(input.shape[-1])
        cdim = 1 if input.ndim >= 2 else -1
        in_dt = _jittor_dtype_name(input.dtype)
        upcast = in_dt in ("float16", "bfloat16")
        x_soft = input.float32() if upcast else input
        logp = nn.log_softmax(x_soft, dim=cdim)
        tgt = target.float32() if upcast else target
        if label_smoothing:
            tgt = (1.0 - label_smoothing) * tgt + label_smoothing / Cc
        if weight is not None:
            wsh = [1] * input.ndim; wsh[cdim] = Cc
            w_cast = (weight.float32() if upcast else weight).reshape(wsh)
            prod = jt.ternary(w_cast != 0, tgt * logp * w_cast, jt.zeros_like(logp))
            wloss = -prod.sum(dim=cdim)
        else:
            wloss = -(tgt * logp).sum(dim=cdim)
        if reduction == "sum":
            res = wloss.sum()
        elif reduction == "none":
            res = wloss
        else:
            res = wloss.mean()        # torch divides the soft-target loss by N
        return res.cast(in_dt) if upcast else res
    C = int(input.shape[1]) if input.ndim >= 2 else int(input.shape[-1])
    if not label_smoothing:
        # Check ownership before flattening or forwarding the original
        # operand. Keep the public dtype, including autocast's FP32.
        in_dt = _jittor_dtype_name(input.dtype)
        preserve_half = in_dt in ("float16", "bfloat16")
        if not input.is_finished and _ce_cast_candidate(input, target, weight, _context.target_namespace.Var):
            input = (input,)
            input = _ce_cast_input(input)
        if input.ndim == 1:
            target = _checked_class_target(target, C, ignore_index)
            out = _jt_ce(input.reshape((1, C)), target.reshape((1,)),
                         weight=weight, ignore_index=ignore_index, reduction=reduction,
                         _preserve_half_dtype=preserve_half)
            res = out.reshape(()) if reduction == "none" else out
        elif input.ndim > 2:
            perm = [0] + list(range(2, input.ndim)) + [1]
            x_flat = input.transpose(perm).reshape((-1, C))
            t_flat = target.reshape((-1,))
            res = None
            if (getattr(jt.compiler, "has_acl", False)
                    and (input.placement_backend == 2
                         or (input.placement_backend < 0 and jt.flags.use_cuda))):
                res = try_dispatch(
                    "nn.torch_cross_entropy", x_flat, t_flat,
                    weight=weight, ignore_index=ignore_index, reduction=reduction,
                )
            if res is None:
                res = _jt_ce(x_flat, t_flat, weight=weight, ignore_index=ignore_index,
                             reduction=reduction, _preserve_half_dtype=preserve_half)
            if reduction == "none":
                res = res.reshape(target.shape)
        else:
            res = None
            if (getattr(jt.compiler, "has_acl", False)
                    and (input.placement_backend == 2
                         or (input.placement_backend < 0 and jt.flags.use_cuda))):
                res = try_dispatch(
                    "nn.torch_cross_entropy", input, target,
                    weight=weight, ignore_index=ignore_index, reduction=reduction,
                )
            if res is None:
                res = _jt_ce(input, target, weight=weight, ignore_index=ignore_index,
                             reduction=reduction, _preserve_half_dtype=preserve_half)
        if in_dt in ("float16", "bfloat16") and _jittor_dtype_name(res.dtype) != in_dt:
            res = res.cast(in_dt)
        return res
    target = _checked_class_target(target, C, ignore_index)
    if input.ndim == 1:
        x = input.reshape((1, C))
    elif input.ndim > 2:                # (N,C,d...) -> (M,C)
        perm = [0] + list(range(2, input.ndim)) + [1]
        x = input.transpose(perm).reshape((-1, C))
    else:
        x = input
    t = target.reshape((-1,))
    in_dt = _jittor_dtype_name(input.dtype)
    upcast = in_dt in ("float16", "bfloat16")
    x_comp = x.float32() if upcast else x
    ig = None if ignore_index is None else ignore_index
    keep_mask = (t != ig) if ig is not None else None
    if keep_mask is not None:
        # Zero ignored rows before log_softmax so -inf logits on ignored
        # padding rows cannot poison forward or backward with NaN.
        x_comp = jt.ternary(
            keep_mask.reshape((-1, 1)).broadcast_var(x_comp),
            x_comp,
            jt.zeros_like(x_comp),
        )
    logp = nn.log_softmax(x_comp, dim=-1)
    t_safe = t if ig is None else jt.ternary(keep_mask, t, jt.zeros_like(t))
    nll = -logp.gather(1, t_safe.reshape((-1, 1))).reshape((-1,))
    if weight is not None:
        w_comp = weight.float32() if upcast else weight
        wt = w_comp[t_safe]
        nll = jt.ternary(wt != 0, nll * wt, jt.zeros_like(nll))
        w_row = w_comp.reshape((1, -1))
        smooth = -jt.ternary(w_row != 0, logp * w_row, jt.zeros_like(logp)).sum(dim=-1)
    else:
        wt = None
        smooth = -logp.sum(dim=-1)
    loss = (1.0 - label_smoothing) * nll + (label_smoothing / C) * smooth
    if keep_mask is not None:
        keep = keep_mask.cast(loss.dtype)
        loss = jt.ternary(keep_mask, loss, jt.zeros_like(loss))
        norm = (wt * keep).sum() if wt is not None else keep.sum()
    else:
        norm = wt.sum() if wt is not None else jt.array(float(t.shape[0]), dtype=loss.dtype)
    if reduction == "sum":
        res = loss.sum()
    elif reduction == "none":
        if input.ndim == 1:
            res = loss.reshape(())
        else:
            res = loss.reshape(target.shape) if input.ndim > 2 else loss
    else:
        res = loss.sum() / norm
    return res.cast(in_dt) if upcast else res


def _pdist(input, p=2.0):
    """Computes the p-norm distance between every pair of row vectors in ``input`` (2D)."""
    from ..numerical.distance import _pdist_impl
    return _pdist_impl(input, p=p)


def _wrap_conv_input_kw(fn):
    def _conv_wrapper(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if isinstance(stride, list):
            stride = tuple(stride)
        if isinstance(padding, list):
            padding = tuple(padding)
        if isinstance(dilation, list):
            dilation = tuple(dilation)
        return fn(input, weight, bias=bias, stride=stride, padding=padding,
                  dilation=dilation, groups=groups)
    _conv_wrapper.__name__ = getattr(fn, "__name__", "conv")
    _conv_wrapper._torch_input_kw_wrapped = True
    return _conv_wrapper


def _ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0,
              reduction="mean", zero_infinity=False):
    import numpy as _np_ctc
    from jittor._core.var import device_scope_like
    lp_dtype = _dtype_to_str(log_probs.dtype)
    _check_reduction(reduction)
    if log_probs.ndim not in (2, 3) or not log_probs.numel():
        raise RuntimeError("log_probs must be a non-empty 2D or 3D tensor")
    if lp_dtype not in ("float32", "float64"):
        raise NotImplementedError(f"ctc_loss not implemented for {lp_dtype}")
    if not 0 <= blank < log_probs.shape[-1]:
        raise RuntimeError("blank must be in label range")
    unbatched = log_probs.ndim == 2
    if unbatched:
        log_probs = log_probs.unsqueeze(1)
    T, N, _ = log_probs.shape

    if isinstance(input_lengths, jt.Var) != isinstance(target_lengths, jt.Var):
        raise TypeError("input_lengths and target_lengths must both be tensors or sequences of ints")

    def _lengths(name, values):
        if isinstance(values, jt.Var):
            if "int" not in _jittor_dtype_name(values.dtype):
                raise RuntimeError(f"{name} must be integral")
            values = values._jt_host_numpy().reshape(-1)
        elif any(isinstance(v, bool) for v in values):
            raise TypeError(f"{name} must be a sequence of ints")
        lengths = [operator.index(v) for v in values]
        if len(lengths) != N:
            raise RuntimeError(f"{name} must be of size batch_size")
        if min(lengths) < 0:
            raise RuntimeError(f"Expected {name} to have value at least 0")
        return lengths

    in_lens = _lengths("input_lengths", input_lengths)
    tgt_lens = _lengths("target_lengths", target_lengths)
    if max(in_lens) > T:
        raise RuntimeError(f"Expected input_lengths to have value at most {T}")
    flat = targets.ndim == 1
    if flat:
        if targets.shape[0] != sum(tgt_lens):
            raise RuntimeError("1D targets must have size sum(target_lengths)")
    elif targets.ndim != 2 or targets.shape[0] != N:
        raise RuntimeError("Expected targets to have shape (batch_size, S)")
    elif targets.shape[1] < max(tgt_lens):
        raise RuntimeError(f"Expected tensor to have size at least {max(tgt_lens)} at dimension 1 for targets")
    tnp = targets._jt_host_numpy()

    def _shift(v, k):
        if k <= 0:
            return v
        if k >= v.shape[0]:  # empty target: the only state is blank
            return jt.full_like(v, float("-inf")).stop_grad()
        pad = jt.full((k,), float("-inf"), dtype=lp_dtype).stop_grad()
        return jt.concat([pad, v[:int(v.shape[0]) - k]])

    def _lse(mats):
        m = mats[0]
        for x in mats[1:]:
            m = jt.maximum(m, x)
        all_neg_inf = jt.isinf(m) & (m < 0)
        safe_m = jt.ternary(all_neg_inf, jt.zeros_like(m), m)
        terms = []
        for x in mats:
            x_neg_inf = jt.isinf(x) & (x < 0)
            safe_x = jt.ternary(x_neg_inf, safe_m, x)
            terms.append(jt.ternary(x_neg_inf, jt.zeros_like(x), jt.exp(safe_x - safe_m)))
        total = sum(terms)
        safe_total = jt.ternary(all_neg_inf, jt.ones_like(total), total)
        neg_inf = jt.full_like(m, float("-inf")).stop_grad()
        return jt.ternary(all_neg_inf, neg_inf, safe_m + jt.log(safe_total))

    losses, offset = [], 0
    with device_scope_like(log_probs, prefer_reference=True):
        for n in range(N):
            Tn, Sn = in_lens[n], tgt_lens[n]
            if flat:
                seq = [int(x) for x in tnp[offset:offset + Sn]]; offset += Sn
            else:
                seq = [int(x) for x in tnp[n, :Sn]]
            if Tn == 0:
                zero_grad_anchor = (log_probs[:0, n, :].sum() * 0.0).reshape(())
                if Sn == 0:
                    losses.append(zero_grad_anchor)
                else:
                    losses.append(
                        jt.full((), float("inf"), dtype=lp_dtype).stop_grad() + zero_grad_anchor
                    )
                continue
            ext = [blank]
            for lab in seq:
                ext += [lab, blank]
            L = len(ext)
            ext_idx = jt.array(_np_ctc.array(ext, dtype="int64"))
            skip = _np_ctc.zeros(L, dtype="bool")
            for s in range(2, L):
                if ext[s] != blank and ext[s] != ext[s - 2]:
                    skip[s] = True
            skip_mask = jt.array(skip)
            neg_inf_vec = jt.full((L,), float("-inf"), dtype=lp_dtype).stop_grad()
            reachable0 = _np_ctc.zeros(L, dtype="bool")
            reachable0[0] = True
            if L > 1:
                reachable0[1] = True
            reachable0_v = jt.array(reachable0)
            lp_n = log_probs[:Tn, n, :]
            alpha = jt.ternary(reachable0_v, lp_n[0][ext_idx], neg_inf_vec)
            for t in range(1, Tn):
                a2 = jt.ternary(skip_mask, _shift(alpha, 2), neg_inf_vec)
                alpha = lp_n[t][ext_idx] + _lse([alpha, _shift(alpha, 1), a2])
            nll = -(_lse([alpha[L - 1], alpha[L - 2]]) if L > 1 else alpha[L - 1])
            # Match PyTorch LossCTC backward without modifying forward nll:
            # finite samples get grad_out * (exp(lp) - posterior); unreachable
            # (+inf) samples get 0 when zero_infinity=True else NaN.
            class _CTCNormCorr(jt.Function):
                def execute(self, lp_sample, nll_sample):
                    self.lp = lp_sample
                    self.nll = nll_sample
                    return nll_sample

                def grad(self, grad_out):
                    is_pos_inf = jt.isinf(self.nll) & (self.nll > 0)
                    exp_lp = jt.exp(self.lp)
                    if zero_infinity:
                        g_lp = jt.ternary(is_pos_inf, jt.zeros_like(exp_lp), grad_out * exp_lp)
                    else:
                        nan_lp = jt.full_like(exp_lp, float("nan"))
                        g_lp = jt.ternary(is_pos_inf, nan_lp, grad_out * exp_lp)
                    g_nll = jt.ternary(is_pos_inf, jt.zeros_like(grad_out), grad_out)
                    return g_lp, g_nll

            losses.append(_CTCNormCorr()(lp_n, nll))
        out = jt.stack(losses).reshape((N,))
        if zero_infinity:
            out = jt.ternary(out == float("inf"), jt.zeros_like(out), out)
        if reduction == "none":
            return out.reshape(()) if unbatched else out
        if reduction == "sum":
            return out.sum()
        tl = jt.array([max(s, 1) for s in tgt_lens], dtype=lp_dtype)
        return (out / tl).mean()


class _TorchReLU(jt.Function):
    """PyTorch-faithful ReLU with cycle-free saved-output version checks and double backward."""

    def __init__(self, tap, version_box):
        super().__init__()
        self._tap = tap
        # Shared mutable box survives jt.Function.__call__'s tape copy and holds
        # ONLY lightweight StorageMutationVersion handles (never Var/VarHolder
        # refs), so discarded trainable forward outputs never leak via cycles.
        # Layout: [out_version_handle, pre_version_handle_or_None]
        self._version_box = version_box
        self._res_val = None
        self._packed_res = None

    def execute(self, x, value=None):
        from ... import _autograd_graph
        if value is None:
            value = nn.relu(x.detach(), inplace=False)
        res = value.detach()
        res.start_grad()
        if _autograd_graph.has_active_saved_tensors_hooks():
            is_packed, payload = _autograd_graph.pack_single_tensor(res)
            if is_packed:
                self._packed_res = payload
            else:
                self._res_val = res.detach()
        else:
            self._res_val = res.detach()
        self._version_box[0] = res._storage_version_handle()
        return res

    def grad(self, grad_out):
        from ... import _autograd_graph
        from ...autograd import _backward_create_graph
        out_handle, pre_handle = self._version_box
        unchanged = jt.core._storage_version_unchanged
        if ((out_handle is not None and not unchanged(out_handle))
                or (pre_handle is not None and not unchanged(pre_handle))):
            raise RuntimeError(
                "one of the variables needed for gradient computation "
                "has been modified by an inplace operation"
            )
        # After verifying neither output nor pre-commit alias storage was mutated,
        # read the detached forward value (no cycle and no false-positive tape read).
        res_val = (
            _autograd_graph.unpack_single_tensor(self._packed_res)
            if self._packed_res is not None else self._res_val
        )
        dx = jt.ternary(res_val <= 0, jt.zeros_like(grad_out), grad_out)
        if _backward_create_graph.get() and self._tap is not None:
            dx = dx + self._tap
        return dx


def _bind_relu_saved_output(version_box, target, pre_alias=None):
    out_handle = target._storage_version_handle()
    version_box[0] = out_handle
    if pre_alias is not None:
        # Capture pre-commit storage token AFTER in-place commit so only
        # subsequent writes via pre-existing detached aliases invalidate backward.
        pre_handle = pre_alias._storage_version_handle()
        if pre_handle[1] != out_handle[1]:
            version_box[1] = pre_handle


def _inplace_relu(input, src, dispatched_value=None):
    pre_alias = input._alias()
    version_box = [None, None]
    relu = _TorchReLU(_ZeroGradTap.apply(src), version_box)
    res = relu(src) if dispatched_value is None else relu(src, dispatched_value)
    out = _activation_result(input, res, True)
    _bind_relu_saved_output(version_box, out, pre_alias=pre_alias)
    return out


def _api_F_relu(input, inplace=False):
    is_inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        handled, result = _dispatch_activation(input, "relu", is_inplace)
        if handled:
            return result
    _check_activation_input(input, "relu")
    if not is_inplace:
        if jt.flags.no_grad or not input.requires_grad:
            return nn.relu(input, inplace=False)
        tap = _ZeroGradTap.apply(input)
        version_box = [None, None]
        out = _TorchReLU(tap, version_box)(input)
        _bind_relu_saved_output(version_box, out)
        return out
    fast = jt.core._try_inplace_activation(input, True)
    if fast is not None:
        return fast
    if not jt.flags.no_grad and input.requires_grad:
        _check_inplace_trainable(input)
        return _inplace_relu(input, _inplace_view_src(input, True))
    return _activation_result(input, nn.relu(input, inplace=False), True)


_api_F_relu.__name__ = "relu"


def _api_F_tanh(input):
    """Applies the Hyperbolic Tangent (Tanh) function element-wise."""
    plain = _tf_fast._PLAIN_ARG_TYPES or _tf_fast.get_plain_arg_types()
    if type(input) in plain:
        if _active_threads and any_torch_dispatch_mode_on_stack():
            from ..._aten_nn_kernels import dispatch_nn_aten
            handled, result = dispatch_nn_aten("tanh", (input,))
            if handled:
                return result
        return input.tanh()
    from ...tensor_state import compatibility_owner
    from ...wrapper_subclass import dispatch_torch_dispatch, dispatch_torch_function
    tensor_meth = getattr(compatibility_owner(jt).Tensor, "tanh")
    handled, res = dispatch_torch_function(tensor_meth, (input,), {})
    if handled:
        return res
    handled, res = dispatch_torch_dispatch("tanh", (input,), {})
    if handled:
        return res
    return input.tanh()


_api_F_tanh.__name__ = "tanh"
_api_F_tanh.__qualname__ = "tanh"
_api_F_tanh.__module__ = "torch.nn.functional"


def _api_F_sigmoid(input):
    """Applies the element-wise function Sigmoid(x) = 1 / (1 + exp(-x))."""
    plain = _tf_fast._PLAIN_ARG_TYPES or _tf_fast.get_plain_arg_types()
    if type(input) in plain:
        if _active_threads and any_torch_dispatch_mode_on_stack():
            from ..._aten_nn_kernels import dispatch_nn_aten
            handled, result = dispatch_nn_aten("sigmoid", (input,))
            if handled:
                return result
        return _native_f_sigmoid(input)
    from ...tensor_state import compatibility_owner
    from ...wrapper_subclass import dispatch_torch_dispatch, dispatch_torch_function
    tensor_meth = getattr(compatibility_owner(jt).Tensor, "sigmoid")
    handled, res = dispatch_torch_function(tensor_meth, (input,), {})
    if handled:
        return res
    handled, res = dispatch_torch_dispatch("sigmoid", (input,), {})
    if handled:
        return res
    return input.sigmoid()


_api_F_sigmoid.__name__ = "sigmoid"
_api_F_sigmoid.__qualname__ = "sigmoid"
_api_F_sigmoid.__module__ = "torch.nn.functional"


def _api_F_logsigmoid(input):
    # The piecewise min/abs form has a zero subgradient at x=0. Preference
    # losses start at exactly zero log-ratio and require d/dx logsigmoid(0)=1/2.
    res = _BACKEND_UNARY_EXT(input, 36, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("nn.logsigmoid", input)
    if fast is not None:
        return fast
    return -jt.nn.softplus(-input)


def _api_F_softmin(input, dim=None, _stacklevel=3, dtype=None):
    if dim is None:
        # Native softmax picks the axis by rank. Warn here, one frame closer
        # to the caller than PyTorch's dimension helper.
        warnings.warn(
            "Implicit dimension choice for softmin has been deprecated. "
            "Change the call to include dim=X as an argument.",
            stacklevel=_stacklevel - 1,
        )
    compute_dtype = _dtype_to_str(input.dtype if dtype is None else dtype)
    if compute_dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise NotImplementedError(f"softmin not implemented for '{compute_dtype}'")
    return _softmax(-input, dim=dim, dtype=dtype)


def _api_F_tanhshrink(input):
    res = _BACKEND_UNARY_EXT(input, 50, 0.0, 0.0, 0)
    if res is not None:
        return res
    return input - jt.tanh(input)


def _api_F_celu(input, alpha=1.0, inplace=False):
    inplace = bool(inplace)
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import dispatch_nn_aten
        args = (input,) if alpha == 1.0 else (input, alpha)
        handled, result = dispatch_nn_aten(
            "celu_" if inplace else "celu", args, inplace_target=input if inplace else None,
        )
        if handled:
            return result
    _check_activation_input(input, "celu")
    if alpha == 0:
        raise RuntimeError("ZeroDivisionError: alpha cannot be 0 for CELU")
    trainable_ip = inplace and not jt.flags.no_grad and input.requires_grad
    if trainable_ip:
        _check_inplace_trainable(input)
    src = _inplace_view_src(input, trainable_ip)
    flags = _FAST_UNARY_USE_OUTPUT_GRAD if trainable_ip else 0
    res = _BACKEND_UNARY_EXT(src, 32, float(alpha), 0.0, flags)
    if res is not None:
        return _activation_result(input, res, inplace)
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("nn.celu", src, alpha=alpha)
    if fast is not None:
        output = fast
    else:
        le_zero = src <= 0
        negative_input = jt.ternary(le_zero, src, 0.0)
        negative = alpha * jt.expm1(negative_input / alpha)
        output = jt.ternary(le_zero, negative, src)
    if trainable_ip and (math.isnan(float(alpha)) or alpha < 0):
        output = _RejectInplaceBackward(
            "In-place elu backward calculation is triggered with a negative slope which is not supported.",
            output,
        )(src)
    return _activation_result(input, output, inplace)


def _smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):
    reduction = _legacy_reduction(reduction, size_average, reduce)
    return _native_smooth_l1(input, target, reduction=reduction, beta=beta)


def _install_functional(ctx):
    nn = ctx.target_namespace.nn
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    Var = ctx.state["Var"]
    _DTYPE_OBJS = ctx.state["dtypes"]
    if not hasattr(nn, "functional"):
        import types as _types
        F = _types.ModuleType("jittor.nn.functional")
        for fname in dir(nn):
            fobj = getattr(nn, fname)
            if callable(fobj) and not isinstance(fobj, type):
                setattr(F, fname, fobj)
    else:
        F = nn.functional
    if hasattr(F, "batch_norm"):
        from ...fx.proxy import wrap
        F.batch_norm = wrap(F.batch_norm)
    if hasattr(nn, "dropout"):
        def _dropout(input, p=0.5, training=True, inplace=False):
            if p < 0.0 or p > 1.0:
                raise ValueError(
                    "dropout probability has to be between 0 and 1, but got %s" % (p,)
                )
            inplace = bool(inplace)
            if not isinstance(training, bool):
                raise TypeError(
                    "dropout(): argument 'train' (position 3) must be bool, not %s"
                    % (type(training).__name__,)
                )
            p_val = float(p)
            if math.isnan(p_val):
                raise RuntimeError(
                    "dropout probability has to be between 0 and 1, but got %s" % (p,)
                )
            if not training or p_val == 0.0 or input.numel() == 0:
                return input
            dtype_name = _dtype_to_str(input.dtype)
            is_float = dtype_name in ("float16", "bfloat16", "float32", "float64")
            if p_val < 1.0 and not is_float:
                if getattr(getattr(input, "device", None), "type", None) == "cuda" and not inplace:
                    raise NotImplementedError(
                        '"dropout" not implemented for \'%s\'' % (dtype_name,)
                    )
                raise RuntimeError(
                    "result type Float can't be cast to the desired output type %s"
                    % (dtype_name,)
                )
            if inplace:
                _check_inplace_trainable(input)
            src = _inplace_view_src(input, inplace)
            if not input.requires_grad and not jt.flags.no_grad:
                with jt.no_grad():
                    out = nn.dropout(src, p=p_val, is_train=True)
            else:
                out = nn.dropout(src, p=p_val, is_train=True)
            if inplace:
                input.copy_(out)
                return input
            return out
        F.dropout = _dropout
    if hasattr(nn, "relu"): F.relu = _api_F_relu
    if hasattr(nn, "gelu"): F.gelu = nn.gelu
    if hasattr(nn, "softmax"):
        # torch: F.softmax(input, dim=None, _stacklevel=3, dtype=None).
        # When dtype is given, input is cast to it before softmax (used by
        # transformers' eager attention: F.softmax(scores, dim=-1, dtype=fp32)).
        global _JT_SOFTMAX
        _jt_softmax = nn.softmax
        _JT_SOFTMAX = _jt_softmax
        F.softmax = _softmax
    if hasattr(nn, "log_softmax"):
        global _JT_LOG_SOFTMAX
        _jt_log_softmax = nn.log_softmax
        _JT_LOG_SOFTMAX = _jt_log_softmax
        F.log_softmax = _log_softmax
    if hasattr(nn, "linear"): F.linear = nn.linear
    if hasattr(nn, "interpolate"):
        # Shim F.interpolate uses torch's mode='nearest' default without mutating native jittor.nn.interpolate.
        _jt_interpolate = nn.interpolate
        F.interpolate = _interpolate
    if hasattr(nn, "cross_entropy_loss"):
        _jt_ce = nn.cross_entropy_loss
        F.cross_entropy = _cross_entropy
    # These losses are native functional implementations.  Torch mode only
    # publishes the canonical objects; keeping a second fallback body here
    # would make signatures and fixes diverge between the two entry points.
    from jittor.nn.functional.loss import (
        binary_cross_entropy as _native_bce,
        cosine_embedding_loss as _native_cosine_embedding,
        gaussian_nll_loss as _native_gaussian_nll,
        huber_loss as _native_huber,
        kl_div as _native_kl_div,
        margin_ranking_loss as _native_margin_ranking,
    )
    for _name, _fn in (
        ("binary_cross_entropy", _native_bce),
        ("cosine_embedding_loss", _native_cosine_embedding),
        ("gaussian_nll_loss", _native_gaussian_nll),
        ("huber_loss", _native_huber),
        ("kl_div", _native_kl_div),
        ("margin_ranking_loss", _native_margin_ranking),
    ):
        setattr(F, _name, _fn)
    F.binary_cross_entropy_with_logits = _binary_cross_entropy_with_logits
    F.nll_loss = _nll_loss
    F.mse_loss = _mse_loss
    F.l1_loss = _l1_loss
    F.smooth_l1_loss = _smooth_l1_loss
    F.ctc_loss = _ctc_loss
    if not hasattr(F, "poisson_nll_loss"):
        F.poisson_nll_loss = _poisson_nll
    for template in OVERRIDE_LOSS_CLASSES:
        adapted_loss = _adapt_extra(template, ctx.registry)
        setattr(nn, template.__name__, adapted_loss)
        setattr(nn.modules, template.__name__, adapted_loss)
        setattr(nn.modules.loss, template.__name__, adapted_loss)
    ctx.registry.module_map["torch.nn.modules.loss"] = nn.modules.loss
    F.multilabel_margin_loss = _multilabel_margin_loss
    _loss_functions = {}
    for template in LOSS_CLASSES:
        _loss_functions[template.functional_name] = getattr(F, template.functional_name)
        if not hasattr(nn, template.__name__):
            setattr(nn, template.__name__, _adapt_extra(template, ctx.registry))
        setattr(nn.modules.loss, template.__name__, getattr(nn, template.__name__))
    # pixel_shuffle / pixel_unshuffle (super-resolution, some VAE decoders): jittor's
    # functional lacks them. (N, C*r^2, H, W) <-> (N, C, H*r, W*r). Verified vs torch.
    if not hasattr(F, "pixel_shuffle"):
        F.pixel_shuffle = _pixel_shuffle
        g.pixel_shuffle = _pixel_shuffle
    if not hasattr(F, "pixel_unshuffle"):
        F.pixel_unshuffle = _pixel_unshuffle
        g.pixel_unshuffle = _pixel_unshuffle
    for template in (PixelShuffle, PixelUnshuffle, UpsamplingNearest2d, UpsamplingBilinear2d):
        setattr(nn, template.__name__, _adapt_extra(template, ctx.registry))
    # F.logsigmoid (DPO/preference losses), F.gumbel_softmax (discrete/MoE sampling).
    F.tanh = _api_F_tanh
    F.sigmoid = _api_F_sigmoid
    if not hasattr(F, "logsigmoid"):
        # stable: log(sigmoid(x)) = min(x,0) - log(1+exp(-|x|))
        F.logsigmoid = _api_F_logsigmoid
    if not hasattr(F, "gumbel_softmax"):
        F.gumbel_softmax = _gumbel_softmax
    if not hasattr(F, "rms_norm"):
        # F.rms_norm (torch 2.4+): x / sqrt(mean(x^2, over last len(normalized_shape)
        # dims) + eps) * weight. The norm modern LLMs (Llama/Qwen/Gemma) use.
        F.rms_norm = _rms_norm
    F.instance_norm = instance_norm
    # Activations / losses jittor's functional lacked (verified vs real torch 2.12).
    if not hasattr(F, "softmin"):
        F.softmin = _api_F_softmin
    if not hasattr(F, "tanhshrink"):
        F.tanhshrink = _api_F_tanhshrink
    if not hasattr(F, "celu"):
        F.celu = _api_F_celu
    if not hasattr(F, "celu_"):
        F.celu_ = _celu_
    if not hasattr(F, "selu"):
        F.selu = _selu
    if not hasattr(F, "selu_"):
        F.selu_ = _selu_
    F.hardtanh = _hardtanh
    F.hardtanh_ = _hardtanh_
    if not hasattr(F, "leaky_relu_"):
        F.leaky_relu_ = _leaky_relu_
    if not hasattr(F, "elu_"):
        F.elu_ = _elu_
    from . import activation
    F.relu6 = activation.relu6
    F.elu = activation.elu
    F.leaky_relu = activation.leaky_relu
    F.silu = activation.silu
    F.mish = activation.mish
    F.hardsigmoid = activation.hardsigmoid
    F.hardswish = activation.hardswish
    F.rrelu = _rrelu
    F.normalize = _normalize
    F.bilinear = _bilinear
    if not hasattr(F, "rrelu_"):
        F.rrelu_ = _rrelu_
    if not hasattr(F, "threshold"):
        F.threshold = _threshold
    if not hasattr(F, "max_pool1d"):
        F.max_pool1d = _max_pool1d
    F.max_pool2d = _max_pool2d
    F.max_pool3d = _max_pool3d
    if hasattr(F, "avg_pool2d") and not getattr(F.avg_pool2d, "_torch_dispatch_wrapped", False):
        _orig_avg_pool2d = F.avg_pool2d
        def _torch_avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
                              count_include_pad=True, divisor_override=None):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                from ..._aten_nn_kernels import build_avg_pool2d_args, dispatch_nn_aten
                args = build_avg_pool2d_args(
                    input, kernel_size, stride, padding, ceil_mode,
                    count_include_pad, divisor_override,
                )
                handled, result = dispatch_nn_aten("avg_pool2d", args)
                if handled:
                    return result
            return _orig_avg_pool2d(
                input, kernel_size, stride, padding, ceil_mode,
                count_include_pad, divisor_override=divisor_override,
            )
        _torch_avg_pool2d._torch_dispatch_wrapped = True
        F.avg_pool2d = _torch_avg_pool2d
    if hasattr(F, "adaptive_avg_pool2d") and not getattr(F.adaptive_avg_pool2d, "_torch_dispatch_wrapped", False):
        _orig_adaptive_avg_pool2d = F.adaptive_avg_pool2d
        def _torch_adaptive_avg_pool2d(input, output_size):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                if isinstance(output_size, int):
                    oh = ow = int(output_size)
                else:
                    oh = int(input.shape[-2]) if output_size[0] is None else int(output_size[0])
                    ow = int(input.shape[-1]) if output_size[1] is None else int(output_size[1])
                if oh == 1 and ow == 1 and input.ndim >= 3:
                    return input.mean((-1, -2), keepdim=True)
                from ..._aten_nn_kernels import dispatch_nn_aten
                handled, result = dispatch_nn_aten("_adaptive_avg_pool2d", (input, [oh, ow]))
                if handled:
                    return result
            return _orig_adaptive_avg_pool2d(input, output_size)
        _torch_adaptive_avg_pool2d._torch_dispatch_wrapped = True
        F.adaptive_avg_pool2d = _torch_adaptive_avg_pool2d
    if hasattr(F, "pad") and not getattr(F.pad, "_torch_dispatch_wrapped", False):
        _orig_pad = F.pad
        def _torch_pad(input, pad, mode="constant", value=None):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                from ..._aten_nn_kernels import dispatch_nn_aten
                pad_list = [int(p) for p in pad]
                if mode == "constant":
                    val = 0.0 if value is None else value
                    handled, result = dispatch_nn_aten("constant_pad_nd", (input, pad_list, val))
                    if handled:
                        return result
                elif mode == "reflect" and len(pad_list) == 4:
                    handled, result = dispatch_nn_aten("reflection_pad2d", (input, pad_list))
                    if handled:
                        return result
                elif mode == "replicate" and len(pad_list) == 4:
                    handled, result = dispatch_nn_aten("replication_pad2d", (input, pad_list))
                    if handled:
                        return result
            return _orig_pad(input, pad, mode=mode, value=value)
        _torch_pad._torch_dispatch_wrapped = True
        F.pad = _torch_pad
    if not hasattr(F, "max_unpool2d"):
        F.max_unpool2d = _max_unpool2d
    if not hasattr(F, "max_unpool3d"):
        F.max_unpool3d = _max_unpool3d
    if not hasattr(F, "avg_pool1d"):
        F.avg_pool1d = _avg_pool1d
    if not hasattr(g, "avg_pool1d"):
        g.avg_pool1d = F.avg_pool1d
    if not hasattr(F, "adaptive_max_pool1d"):
        from .extra_api import _adaptive_max_pool1d_fn
        F.adaptive_max_pool1d = _adaptive_max_pool1d_fn
    if not hasattr(F, "adaptive_avg_pool1d"):
        from .extra_api import _adaptive_avg_pool1d_fn
        F.adaptive_avg_pool1d = _adaptive_avg_pool1d_fn
    if not hasattr(g, "adaptive_avg_pool1d"):
        g.adaptive_avg_pool1d = F.adaptive_avg_pool1d
    if not hasattr(F, "adaptive_max_pool3d"):
        F.adaptive_max_pool3d = _adaptive_max_pool3d
    if not hasattr(F, "adaptive_avg_pool3d"):
        F.adaptive_avg_pool3d = _adaptive_avg_pool3d
    if not hasattr(F, "channel_shuffle"):
        from .extra_api import _channel_shuffle_fn
        F.channel_shuffle = _channel_shuffle_fn
    from .extra_api import _alpha_dropout_fn, _dropout1d_fn, _dropout2d_fn, _dropout3d_fn
    F.alpha_dropout = _alpha_dropout_fn
    F.dropout1d = _dropout1d_fn
    F.dropout2d = _dropout2d_fn
    F.dropout3d = _dropout3d_fn
    if not hasattr(F, "pdist"):
        F.pdist = _pdist
    for _conv_name in ("conv1d", "conv2d", "conv3d"):
        _native_conv = getattr(F, _conv_name, None)
        if _native_conv is not None and not getattr(_native_conv, "_torch_input_kw_wrapped", False):
            setattr(F, _conv_name, _wrap_conv_input_kw(_native_conv))
    if hasattr(nn, "grad") and not hasattr(F, "grad"):
        F.grad = nn.grad
    if not hasattr(F, "triplet_margin_loss"): F.triplet_margin_loss = _triplet
    if hasattr(nn, "layer_norm"): F.layer_norm = nn.layer_norm
    if (getattr(jt.compiler, "has_rocm", False)
            and hasattr(jt.core, "_rocm_eager_gelu")):
        F.gelu, F.layer_norm, F.softmax = _rocm_eager_functionals(
            Var, ctx.state["Parameter"], _DTYPE_OBJS, F.gelu, F.layer_norm, F.softmax)
    else:
        if hasattr(F, "layer_norm"):
            _orig_ln = F.layer_norm
            def _torch_layer_norm(input, normalized_shape, weight=1, bias=0, eps=1e-5, elementwise_affine=True):
                return _orig_ln(input, normalized_shape, weight, bias, eps, elementwise_affine)
            F.layer_norm = _torch_layer_norm
    if hasattr(F, "gelu") and not getattr(F.gelu, "_torch_dispatch_wrapped", False):
        _orig_gelu = F.gelu
        def _torch_gelu(input, approximate="none"):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                from ..._aten_nn_kernels import dispatch_nn_aten
                kw = {"approximate": approximate} if approximate != "none" else {}
                handled, result = dispatch_nn_aten("gelu", (input,), kw)
                if handled:
                    return result
            return _orig_gelu(input, approximate=approximate)
        _torch_gelu._torch_dispatch_wrapped = True
        F.gelu = _torch_gelu
    if hasattr(nn, "embedding"):
        F.embedding = _embedding_compat
        g.embedding = embedding
        g.embedding_renorm_ = embedding_renorm_
    if hasattr(nn, "embedding_bag"): F.embedding_bag = _embedding_bag_compat
    if getattr(jt.compiler, "has_rocm", False):
        from .pooling import install as install_pooling
        install_pooling(nn, F)
    if hasattr(nn, "MaxPool2d") and not getattr(nn.MaxPool2d.execute, "_torch_dispatch_wrapped", False):
        _orig_mp2d_execute = nn.MaxPool2d.execute
        def _mp2d_exec_dispatch(self, x):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                return F.max_pool2d(
                    x, self.kernel_size, self.stride, self.padding,
                    self.dilation, self.ceil_mode, self.return_indices,
                )
            return _orig_mp2d_execute(self, x)
        _mp2d_exec_dispatch._torch_dispatch_wrapped = True
        nn.MaxPool2d.execute = _mp2d_exec_dispatch
    if hasattr(nn, "AvgPool2d") and not getattr(nn.AvgPool2d.execute, "_torch_dispatch_wrapped", False):
        _orig_ap2d_execute = nn.AvgPool2d.execute
        def _ap2d_exec_dispatch(self, x):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                return F.avg_pool2d(
                    x, self.kernel_size, self.stride, self.padding,
                    self.ceil_mode, self.count_include_pad, self.divisor_override,
                )
            return _orig_ap2d_execute(self, x)
        _ap2d_exec_dispatch._torch_dispatch_wrapped = True
        nn.AvgPool2d.execute = _ap2d_exec_dispatch
    if hasattr(nn, "AdaptiveAvgPool2d") and not getattr(nn.AdaptiveAvgPool2d.execute, "_torch_dispatch_wrapped", False):
        _orig_aap2d_execute = nn.AdaptiveAvgPool2d.execute
        def _aap2d_exec_dispatch(self, x):
            if _active_threads and any_torch_dispatch_mode_on_stack():
                return F.adaptive_avg_pool2d(x, self.output_size)
            return _orig_aap2d_execute(self, x)
        _aap2d_exec_dispatch._torch_dispatch_wrapped = True
        nn.AdaptiveAvgPool2d.execute = _aap2d_exec_dispatch
    # Re-publish the compatibility implementations after backend installers so
    # CUDA/ROCm eager wrappers cannot restore the native last-dimension default.
    F.softmax = _softmax
    F.log_softmax = _log_softmax
    nn.functional = F
    g.nn.functional = nn.functional
    _top_functional = ctx.registry.get("torch.functional")
    if _top_functional is not None: _top_functional.F = nn.functional
    from ..numerical import elementwise as _num_ew; from ..tensor import arithmetic as _ten_arith
    _num_ew._EXP_PLAIN_TYPES = _ten_arith._ARITH_PLAIN_TYPES = (Var, ctx.state["Parameter"])
    from ..numerical.linalg import cosine_similarity
    F.cosine_similarity = cosine_similarity
    if not hasattr(nn.functional, "pairwise_distance") and hasattr(nn, "pairwise_distance"):
        nn.functional.pairwise_distance = nn.pairwise_distance

    ctx.state["nn_functional_native"] = MappingProxyType({
        "loss_functions": MappingProxyType(_loss_functions),
        "_jt_softmax": locals().get("_jt_softmax"),
        "_jt_log_softmax": locals().get("_jt_log_softmax"),
        "_jt_interpolate": locals().get("_jt_interpolate"),
        "_jt_ce": locals().get("_jt_ce"),
    })

    register_api_bindings(F, 'torch.nn.functional',
        ('adaptive_avg_pool1d', 'adaptive_avg_pool3d', 'adaptive_max_pool3d', 'avg_pool1d', 'celu', 'celu_', 'cross_entropy', 'ctc_loss', 'dropout1d', 'elu_', 'embedding', 'embedding_bag', 'gelu', 'gumbel_softmax', 'hardtanh', 'hardtanh_', 'instance_norm', 'interpolate', 'layer_norm', 'leaky_relu_', 'linear', 'log_softmax', 'logsigmoid', 'max_pool1d', 'max_pool2d', 'max_pool3d', 'max_unpool2d', 'max_unpool3d', 'pixel_shuffle', 'pixel_unshuffle', 'poisson_nll_loss', 'relu', 'rms_norm', 'rrelu_', 'selu', 'selu_', 'softmax', 'softmin', 'tanhshrink', 'threshold', 'triplet_margin_loss') + tuple(()),
        Fidelity.APPROXIMATE, 'Native neural-network mathematics with Torch argument adaptation; dtype, backend, and optional parameter restrictions apply')
    register_api_bindings(F, "torch.nn.functional",
        ("binary_cross_entropy", "binary_cross_entropy_with_logits", "nll_loss", "mse_loss",
         "l1_loss", "cosine_embedding_loss", "gaussian_nll_loss",
         "huber_loss", "kl_div", "margin_ranking_loss", "multilabel_margin_loss"), Fidelity.APPROXIMATE,
        "Reuses the canonical native loss implementation and supported argument subset")
    register_api_bindings(nn, "torch.nn",
        tuple(template.__name__ for template in LOSS_CLASSES) + ("CrossEntropyLoss", "CTCLoss", "PixelShuffle", "PixelUnshuffle"),
        Fidelity.APPROXIMATE, "Module-owned layer implementations reuse native functionals; "
        "installation adapters preserve Tensor and parameter ownership")
