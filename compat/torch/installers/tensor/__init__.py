"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from ...fidelity import Fidelity, register_api_bindings
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.dtypes import var_dtype_name as _var_dtype_name

import builtins as _builtins

import jittor as jt

from jittor import nn

import numbers

import numpy as _numpy

from ...functional import _diff, _torch_norm_impl, _torch_where_select, _trapz
from ...generator import Generator
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ...context import get_install_context

from ...grad import enable_grad, inference_mode, no_grad

from ...nested import _NestedTensor, _NestedTensorBase, _StridedNestedTensor, _bind_nested_layouts, _rebuild_var_from_numpy, _TorchSize, _torch_prune_leaf_registry, _torch_register_leaf

from ...tensor_state import get_tensor_state, loaded_module as _loaded_module
from ...tensor_layout import (
    CHANNELS_LAST,
    CHANNELS_LAST_3D,
    CONTIGUOUS_FORMAT,
    PRESERVE_FORMAT,
    memory_format,
)

from ..factories import _install_random_and_linspace, _is_meta_device_request, _set_use_cuda, _wrap_constructors

from ..numerical import log_softmax as _numerical_log_softmax, masked_select as _numerical_masked_select, softmax as _numerical_softmax

from ...types import _argument_type_name, _device_is_cpu, _device_is_cuda, _dtype_to_str, _make_cpu_resident, _make_cuda_resident, _mark_cpu_like, _var_has_cpu_residency_hint, _var_is_cpu_resident, current_accelerator_index, device, dtype, in_meta_device_context, _cuda_index_of, _is_index, _move_to_cuda_index

from ...fidelity import Fidelity, register_fidelity

import collections as _collections

from ....diagnostics import EXPECTED, swallowed

from .... import fsdp_hooks as _fsdp_hooks

from .... import collectives as _collectives

from .reductions import corrcoef

# Shared shape helpers import this module's NumPy binding.
np = _numpy

register_fidelity(
    "torch.corrcoef", corrcoef, Fidelity.APPROXIMATE,
    "matches Torch correlation values for CPU tensors through NumPy; device, "
    "dtype, gradient, and keyword semantics are not implemented",
)

from .reductions import broadcast_shapes
import math as _math
from jittor._runtime import step_capture as _step_capture
from jittor._runtime.graph_replay import _capture_state as _GRAPH_REPLAY_STATE

_CUDA_FAST_EMPTY_TENSOR = (
    None if jt.compiler.has_rocm else getattr(jt.core, "_cuda_fast_empty", None)
)
_CUDA_FAST_ZEROS_TENSOR = (
    None if jt.compiler.has_rocm else getattr(jt.core, "_cuda_fast_zeros", None)
)
_CUDA_SCALAR_FAST_DTYPES = frozenset((
    "float32", "float16", "bfloat16", "int32", "int64", "bool",
))


def _resolve_cuda_fast_dev_id(dev):
    if dev is None:
        return None
    if isinstance(dev, device):
        if dev.type == "cuda":
            return -1 if dev.index is None else int(dev.index)
        return None
    if type(dev) is str:
        if dev == "cuda":
            return -1
        if dev.startswith("cuda:"):
            idx_s = dev[5:]
            if idx_s.isdigit():
                return int(idx_s)
    return None


def _try_cuda_fast_scalar_tensor(scalar, shape, ds, dev_id, var_cls):
    if (ds not in _CUDA_SCALAR_FAST_DTYPES
            or _CUDA_FAST_EMPTY_TENSOR is None
            or _CUDA_FAST_ZEROS_TENSOR is None
            or jt.flags.keep_graph
            or jt.core.graph_capture_active()
            or _step_capture.active()
            or getattr(_GRAPH_REPLAY_STATE, "stack", ())):
        return None
    stype = type(scalar)
    is_pos_zero = False
    if stype is bool:
        is_pos_zero = (scalar is False)
    elif stype is int:
        if ds == "int32":
            if scalar < -(1 << 31) or scalar >= (1 << 31):
                return None
        elif ds == "int64":
            if scalar < -(1 << 53) or scalar > (1 << 53):
                return None
        elif ds in ("float16", "bfloat16", "float32"):
            if scalar < -(1 << 53) or scalar > (1 << 53):
                return None
        is_pos_zero = (scalar == 0)
    elif stype is float:
        if ds in ("int32", "int64", "bool"):
            return None
        is_pos_zero = (scalar == 0.0 and _math.copysign(1.0, scalar) > 0.0)
    else:
        return None
    if is_pos_zero:
        return _CUDA_FAST_ZEROS_TENSOR(shape, ds, var_cls, dev_id)
    out = _CUDA_FAST_EMPTY_TENSOR(shape, ds, var_cls, dev_id)
    if out is None:
        return None
    out[...] = True if ds == "bool" else scalar
    return out

register_fidelity(
    "torch.broadcast_shapes", broadcast_shapes, Fidelity.APPROXIMATE,
    "matches Torch broadcasted shape tuples through NumPy; symbolic, named "
    "dimensions, and device semantics are not implemented",
)

_NATIVE_AMAX = jt.amax

_NATIVE_AMIN = jt.amin

_NATIVE_COUNT_NONZERO = jt.count_nonzero

_REDUCTION_EXTRAS_FIDELITY_DETAIL = (
    "re-exports Jittor's native values-only reduction owner, which matches "
    "Torch values and keepdim shape for int/tuple dims on supported real "
    "tensors; device, layout, dtype, and out keyword semantics are not "
    "implemented"
)

from .reductions import amax

from .reductions import amin

from .reductions import count_nonzero
from .order_statistics import mode

for _reduction_extra in (amax, amin, count_nonzero):
    # ``install_methods`` retrofits an axis->dim adapter onto the Var reduction
    # methods; the stable objects take ``axis`` themselves, so the adapter has to
    # leave them alone or the module-level object and the method stop being one.
    _reduction_extra._torch_accepts_axis = True
    register_fidelity(
        "torch." + _reduction_extra.__name__,
        _reduction_extra,
        Fidelity.APPROXIMATE,
        _REDUCTION_EXTRAS_FIDELITY_DETAIL,
    )

del _reduction_extra

_FLOAT32_MAX = 3.4028234663852886e38

_NAN_TO_NUM_FIDELITY_DETAIL = (
    "matches Torch NaN and +-inf replacement for real and complex floating "
    "tensors without clamping finite values; device, layout, dtype, and out "
    "keyword semantics are not implemented"
)

_LOGADDEXP_FIDELITY_DETAIL = (
    "matches Torch log(exp(a) + exp(b)) through the max-shifted stable form, "
    "so inputs that would overflow exp() individually still resolve; device, "
    "layout, dtype, and out keyword semantics are not implemented"
)

from .arithmetic import foreach_zero_, nan_to_num

register_fidelity(
    "torch._foreach_zero_", foreach_zero_, Fidelity.APPROXIMATE,
    "Existing Tensor.zero_ clears contiguous detached or no-grad lists in place, including physical storage views. "
    "Differentiable non-leaf, materialized logical views and non-contiguous lists are explicitly unsupported; fused batching is not provided.",
)

from .arithmetic import logaddexp

register_fidelity(
    "torch.nan_to_num", nan_to_num, Fidelity.APPROXIMATE,
    _NAN_TO_NUM_FIDELITY_DETAIL)

register_fidelity(
    "torch.logaddexp", logaddexp, Fidelity.APPROXIMATE,
    _LOGADDEXP_FIDELITY_DETAIL)

_NATIVE_ARGSORT = jt.argsort

_NATIVE_GATHER = jt.gather

_NATIVE_MEDIAN = jt.median

from ...return_types import (
    max as _MaxReturn,
    max_out as _MaxOutReturn,
    median as _Median,
    median_out as _MedianOut,
    min as _MinReturn,
    min_out as _MinOutReturn,
    nanmedian as _NanMedian,
    nanmedian_out as _NanMedianOut,
    sort as _Sort,
    sort_out as _SortOut,
    topk as _TopK,
    topk_out as _TopKOut,
)

_ORDERING_FIDELITY_DETAIL = (
    "matches Torch sorted values, the lower-median position, and the int64 "
    "index dtype for supported real tensors, and CPU and CUDA agree exactly on "
    "the values; the underlying sort is not stable, so with duplicate keys the "
    "returned indices are whichever the backend picked and are measurably "
    "different on CPU and CUDA, while stable, out, device, layout, and "
    "named-dimension semantics are not implemented"
)

from .ordering import sort

from .ordering import argsort

from .ordering import topk

from .ordering import median, nanmedian

for _ordering_impl in (sort, argsort, topk, median, nanmedian):
    register_fidelity(
        "torch." + _ordering_impl.__name__,
        _ordering_impl,
        Fidelity.APPROXIMATE,
        _ORDERING_FIDELITY_DETAIL,
    )

del _ordering_impl

_NATIVE_CUMSUM = jt.cumsum

_NATIVE_CUMPROD = getattr(jt, "cumprod", None)

_CUMULATIVE_FIDELITY_DETAIL = (
    "matches Torch cumulative values, the bool/uint8 -> int64 promotion, the "
    "dtype cast, and out identity for supported tensors on CPU and CUDA; the "
    "summation order is the backend's, so a float32 scan is reproducible per "
    "device but CPU and CUDA agree only to float32 rounding (~1e-6 relative "
    "over a few thousand elements, with the parallel scan the more accurate "
    "of the two), while device, layout, and named-dimension semantics are not "
    "implemented"
)

from .scans import _assign_out

from .scans import _cumulative

from .scans import cumsum

from .scans import cumprod

for _cumulative_name in (cumsum, cumprod):
    _cumulative_name._torch_accepts_axis = True
    register_fidelity(
        "torch." + _cumulative_name.__name__,
        _cumulative_name,
        Fidelity.APPROXIMATE,
        _CUMULATIVE_FIDELITY_DETAIL,
    )

del _cumulative_name

from .distributed import _ddp_all_reduce_grads

_MinMax = _MaxReturn

_NATIVE_ARGMAX = jt.argmax

_NATIVE_ARGMIN = jt.argmin

_NATIVE_MAXIMUM = jt.maximum

_NATIVE_MINIMUM = jt.minimum

_NATIVE_MAX = jt.max

_NATIVE_MIN = jt.min

_NATIVE_MAX_METHOD = jt.Var.max

_NATIVE_MIN_METHOD = jt.Var.min

_NATIVE_VAR_METHOD = jt.Var.var

_ARG_REDUCTION_FIDELITY_DETAIL = (
    "matches Torch index values, the int64 index dtype, the axis alias, and "
    "the keepdim shape for supported real tensors, and CPU and CUDA agree bit "
    "for bit even on rows with duplicate keys (measured on 8x512 float32 with "
    "about five duplicates per key); Jittor's native argmax returns an "
    "(index, value) pair whose value half is dropped here, while out, device, "
    "layout, and named-dimension semantics are not implemented"
)

from .reductions import _reduce_index

from .reductions import argmax

from .reductions import argmin

_MINMAX_FIDELITY_DETAIL = (
    "matches Torch's values-only full reduction, the (values, indices) pair "
    "for a dim, the elementwise two-tensor form, the int64 index dtype, and "
    "the axis alias for supported real tensors, and CPU and CUDA agree bit for "
    "bit on both halves; the keepdims spelling is reserved for Jittor's own "
    "values-only callers, while out, device, layout, and named-dimension "
    "semantics are not implemented"
)

from .reductions import _maxmin

from .reductions import max

from .reductions import min

_VARIANCE_FIDELITY_DETAIL = (
    "matches Torch's unbiased default (correction=1), the correction, "
    "unbiased, keepdim and axis keywords, and a tuple of dims for supported "
    "real tensors, with no variance floor for std. The summation order is "
    "the backend's, so CPU and CUDA agree "
    "only to float32 rounding (about 1.3e-07 relative over 512 elements, with "
    "the parallel reduction the more accurate of the two), while out, device, "
    "layout, and named-dimension semantics are not implemented"
)

from .reductions import var

from .reductions import std

_MASKED_SCATTER_FIDELITY_DETAIL = (
    "matches Torch's row-major consumption of the source, mask broadcasting, "
    "the destination's dtype, and the in-place spelling's return identity for "
    "supported real tensors, stays differentiable through both operands, and "
    "CPU and CUDA agree bit for bit; out, device, and layout semantics are not "
    "implemented"
)

_UNFOLD_FIDELITY_DETAIL = (
    "validates dimension, size and step and returns a shared stride view on "
    "CPU and CUDA. The ACL device path gathers the windows into a copy."
)

_ADDC_FIDELITY_DETAIL = (
    "matches Torch's input + value * (tensor1 op tensor2) values for supported "
    "broadcastable real tensors but omits out, device, layout, and dtype "
    "keyword semantics"
)

_BROADCAST_TO_FIDELITY_DETAIL = (
    "matches Torch's expansion shape and values through Jittor's native "
    "broadcast for supported tensors but omits out, device, layout, and dtype "
    "keyword semantics"
)

from .indexing import masked_scatter

from .indexing import masked_scatter_

from .indexing import unfold

from .indexing import addcmul

from .indexing import addcdiv

from .indexing import broadcast_to, tensor_broadcast_to

from .indexing import diagonal

_DIAGONAL_FIDELITY_DETAIL = (
    "returns a shared-storage diagonal view for supported non-negative "
    "strides, including negative offsets and dimensions; out, device, layout, "
    "and dtype keyword semantics are not implemented"
)

for _reduction_impl, _reduction_api, _reduction_detail in (
        (argmax, "torch.argmax", _ARG_REDUCTION_FIDELITY_DETAIL),
        (argmin, "torch.argmin", _ARG_REDUCTION_FIDELITY_DETAIL),
        (max, "torch.max", _MINMAX_FIDELITY_DETAIL),
        (min, "torch.min", _MINMAX_FIDELITY_DETAIL),
        (mode, "torch.mode", "Modal values and representative indices on the input device"),
        (mode, "torch.Tensor.mode", "Modal values and representative indices on the input device"),
        (var, "torch.var", _VARIANCE_FIDELITY_DETAIL),
        (std, "torch.std", _VARIANCE_FIDELITY_DETAIL),
        (masked_scatter, "torch.Tensor.masked_scatter",
         _MASKED_SCATTER_FIDELITY_DETAIL),
        (masked_scatter_, "torch.Tensor.masked_scatter_",
         _MASKED_SCATTER_FIDELITY_DETAIL),
        (unfold, "torch.Tensor.unfold", _UNFOLD_FIDELITY_DETAIL),
        (addcmul, "torch.Tensor.addcmul", _ADDC_FIDELITY_DETAIL),
        (addcdiv, "torch.Tensor.addcdiv", _ADDC_FIDELITY_DETAIL),
        (addcmul, "torch.addcmul", _ADDC_FIDELITY_DETAIL),
        (addcdiv, "torch.addcdiv", _ADDC_FIDELITY_DETAIL),
        (broadcast_to, "torch.broadcast_to", _BROADCAST_TO_FIDELITY_DETAIL),
        (tensor_broadcast_to, "torch.Tensor.broadcast_to", _BROADCAST_TO_FIDELITY_DETAIL),
        (diagonal, "torch.diagonal", _DIAGONAL_FIDELITY_DETAIL),
        (diagonal, "torch.Tensor.diagonal", _DIAGONAL_FIDELITY_DETAIL)):
    register_fidelity(
        _reduction_api, _reduction_impl, Fidelity.APPROXIMATE,
        _reduction_detail)

for _reduction_impl in (argmax, argmin, max, min, var, std):
    _reduction_impl._torch_accepts_axis = True

del _reduction_impl, _reduction_api, _reduction_detail

def _install_reductions(g):
    """Bind the reduction/mask/view family; every object here is module level.

    ``g`` IS the jittor module, so each name below is one stable object bound to
    both the module and the ``Var`` spelling. Binding the *same* object to both
    is the point: the two used to be built from separate closures and had
    measurably different behaviour (``torch.var(x, axis=0)`` reduced over
    everything while ``x.var(axis=0)`` reduced over axis 0).
    """
    Var = g.Var

    # jittor's own argmax returns (index, value) and its max(dim) returns
    # values only, so torch's contract needs the compat objects on both sides.
    g.argmax = Var.argmax = argmax
    g.argmin = Var.argmin = argmin
    g.max = Var.max = max
    g.min = Var.min = min
    g.var = Var.var = var
    g.std = Var.std = std

    # The ordering and cumulative families live at module level too; install
    # only binds them. jittor-core uses none of these as Var methods (only the
    # python list.sort builtin), so torch semantics here are safe; .max/.min ARE
    # used internally, which is why _maxmin keeps the native keepdims path.
    g.topk = Var.topk = topk
    g.sort = Var.sort = sort
    g.argsort = Var.argsort = argsort
    g.median = Var.median = median
    g.nanmedian = Var.nanmedian = nanmedian
    g.mode = Var.mode = mode

    # Owned elsewhere: bind the one existing owner rather than a second copy.
    # ``softmax``/``log_softmax`` accept torch's ``dtype=`` (cast before the op),
    # which jittor's native method rejects -- vLLM's sampler spells it
    # ``logits.softmax(dim=-1, dtype=torch.float32)``.
    g.diagonal = Var.diagonal = diagonal
    # torch.matrix_exp / Tensor.matrix_exp share linalg's native owner.
    import jittor.linalg as _native_linalg
    g.matrix_exp = Var.matrix_exp = _native_linalg.matrix_exp
    g.masked_select = Var.masked_select = _numerical_masked_select
    g.softmax = Var.softmax = _numerical_softmax
    g.log_softmax = Var.log_softmax = _numerical_log_softmax
    from ...native_api import tensor_rsqrt
    from ...return_types import tensor_cummax, tensor_cummin, tensor_kthvalue
    Var.rsqrt = tensor_rsqrt
    Var.kthvalue = tensor_kthvalue
    Var.cummax = tensor_cummax
    Var.cummin = tensor_cummin

    # Methods with no module-level torch spelling to widen.
    g.masked_scatter = Var.masked_scatter = masked_scatter
    Var.masked_scatter_ = masked_scatter_
    Var.unfold = unfold
    # Functional callers use the same arithmetic owner as Tensor methods.
    g.addcmul = Var.addcmul = addcmul
    g.addcdiv = Var.addcdiv = addcdiv
    g.broadcast_to = broadcast_to
    Var.broadcast_to = tensor_broadcast_to

    # --- elementwise / reduction ops missing as torch methods (all additive) ---
    # sign/trunc/frac used to be installed here too, guarded by hasattr, while
    # core.install_misc -- which runs later -- owns torch.sign/torch.trunc and
    # overwrites Var.trunc unconditionally. The two copies did not agree, so the
    # family now has exactly one owner in installers/core.py.
    if not hasattr(Var, "nan_to_num"):
        Var.nan_to_num = nan_to_num
        g.nan_to_num = nan_to_num
    # amax/amin/count_nonzero already have a native owner (jittor.misc.reductions)
    # whose contract is the Torch one; bind the stable compat objects that wrap it
    # rather than carrying a second copy of the reduction here.
    if not hasattr(Var, "amax"):
        Var.amax = amax
        Var.amin = amin
        g.amax = amax
        g.amin = amin
    if not hasattr(Var, "count_nonzero"):
        Var.count_nonzero = count_nonzero
        g.count_nonzero = count_nonzero
    if not hasattr(g, "logaddexp"):
        g.logaddexp = logaddexp
        Var.logaddexp = logaddexp

from ...tensor_state import compatibility_owner
from ...frontend import _placement_request, default_device as _default_device, tensor_frontend

_native_grad = jt.grad
_native_index_select = jt.index_select
_jt_concat = jt.concat
_jt_stack = jt.stack


# Tensor writers use the grad decorators at definition time.
from .methods import _install_tensor_methods


def _grad_compat(loss, targets, *a, **k):
    # A lone Var target must return a lone grad (native jt.grad unwraps it via
    # core.grad(...)[0]). Wrapping it into [targets] here made jt.grad(loss, var)
    # return a 1-element LIST instead of a Var, breaking single-target callers
    # (e.g. softmax/ctc backward in test_misc_op). Remember the single-Var case and
    # unwrap the result to restore native behavior; list/iterable targets pass through.
    single = isinstance(targets, jt.Var)
    if type(targets) is not list:
        if single:
            targets = [targets]
        else:
            try:
                targets = list(targets)
            except EXPECTED as exc:
                swallowed("torch/installers/tensor.py _grad_compat: targets = list(targets)", exc)
    res = _native_grad(loss, targets, *a, **k)
    if single and isinstance(res, (list, tuple)) and len(res) == 1:
        return res[0]
    return res


def _index_select(input, dim, index, *, out=None):
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("index_select", out, inputs=(input, index))
    src = input
    d = int(dim)
    scalar_input = src.ndim == 0
    if scalar_input and d in (0, -1):
        src = src.reshape((1,))
        d = 0
    elif d < 0:
        d += src.ndim
    idx = index
    if isinstance(idx, jt.Var) and idx.ndim == 0:
        idx = idx.reshape((1,))
    if scalar_input:
        n_idx = int(idx.numel()) if isinstance(idx, jt.Var) else len(idx)
        if n_idx != 1:
            raise RuntimeError(f"index_select(): Index to scalar can have only 1 value, got {n_idx} value(s)")
    result = _native_index_select(src, d, idx)
    if scalar_input and int(result.numel()) == 1:
        result = result.reshape(())
    if out is not None:
        return _write_tensor_out(out, result, "index_select", inputs=(input, index))
    return result


def _tensor_index_select(self, dim, index):
    return _index_select(self, dim, index)


def _as_tensor_fullprec(t):
    """Convert scalar/sequence to full-precision Tensor (float64/int64/complex128)."""
    target = compatibility_owner(jt)
    if isinstance(t, jt.Var):
        return t
    if isinstance(t, bool):
        return target.tensor(t, dtype=target.bool)
    if isinstance(t, int):
        return target.tensor(t, dtype=target.int64)
    if isinstance(t, float):
        return target.tensor(t, dtype=target.float64)
    if isinstance(t, complex):
        return target.tensor(t, dtype=target.complex128)
    arr = np.asarray(t)
    return target.as_tensor(arr)


def _select(input, dim, index):
    ndim = len(input.shape)
    if ndim == 0:
        raise IndexError("select() cannot be applied to a 0-dim tensor.")
    d = int(dim)
    if d < 0:
        d += ndim
    if d < 0 or d >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
        )
    idx = int(index)
    size = int(input.shape[d])
    if idx < 0:
        idx += size
    if idx < 0 or idx >= size:
        raise IndexError(
            f"select(): index {index} out of range for tensor of size {tuple(input.shape)} at dimension {d}"
        )
    slices = [slice(None)] * ndim
    slices[d] = idx
    return input[tuple(slices)]


def _byte_tensor_constructor_data(data, *, nested=False):
    """Match torch.ByteTensor for bytes nested in sequence inputs."""
    if isinstance(data, bytes):
        if not nested:
            raise TypeError("new(): invalid data type 'bytes'")
        return list(data)
    if isinstance(data, bytearray):
        return list(data)
    if isinstance(data, (list, tuple)):
        return [_byte_tensor_constructor_data(item, nested=True) for item in data]
    return data


class _TypedTensorMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, compatibility_owner(jt).Var) and _jittor_dtype_name(obj.dtype) == cls._jdtype
    def __call__(cls, *args, **kw):
        with tensor_frontend(compatibility_owner(jt).Var):
            tensor_input = len(args) == 1 and isinstance(args[0], compatibility_owner(jt).Var)
            if tensor_input:
                v = args[0]
            elif len(args) == 1 and not isinstance(args[0], int):
                data = args[0]
                if cls._jdtype == "uint8":
                    data = _byte_tensor_constructor_data(data)
                v = jt.array(data, dtype=cls._jdtype)
            elif len(args) == 0:
                v = jt.zeros((0,), dtype=cls._jdtype)
            else:
                v = jt.zeros(tuple(int(a) for a in args), dtype=cls._jdtype)
            result = v.cast(cls._jdtype)
            # torch.FloatTensor()/IntTensor()/... return a leaf with
            # requires_grad=False. Jittor's cast result is a non-leaf that
            # reports requires_grad=True, so the leaf-only public setter raises;
            # stop_grad() is the native way to clear the flag on a fresh result.
            if not tensor_input:
                result = result.stop_grad()
            return result


def _array_keep_dtype(data):
    # jittor's jt.array downcasts numpy int64 -> int32; torch keeps int64.
    # Preserve the source dtype for (u)int64/float64 so dtypes match torch.
    import numpy as _np
    # jt.array rejects ndarray SUBCLASSES (e.g. the adapter's numpy-backed
    # buffer tensors) -> coerce to a base ndarray (same data, no copy).
    if isinstance(data, _np.ndarray) and type(data) is not _np.ndarray:
        data = _np.asarray(data)
    # Only wide types need an explicit dtype. NumPy constructs dtype.name
    # in Python, even for the common native int64 and float32 arrays.
    if isinstance(data, (_np.ndarray, _np.generic)) and data.dtype.itemsize >= 8:
        dn = "int64" if data.dtype == _np.int64 else data.dtype.name
        # jt.array(numpy_int64) silently downcasts to int32, OVERFLOWING values
        # that don't fit in 32 bits (e.g. byte counts ~1e10) BEFORE any later
        # .int64() cast can recover them. Build the wide-dtype Var directly.
        if dn in ("int64", "uint64", "float64", "complex128"):
            return jt.array(data, dtype=dn)
    return jt.array(data)


def _wrap_unsigned_nep50_ints(_np, obj):
    if isinstance(obj, (bool, _np.bool_)):
        return int(obj)
    if isinstance(obj, (int, _np.integer)):
        iv = int(obj)
        if iv < -(1 << 63) or iv >= (1 << 64):
            raise OverflowError(f"Python integer {iv} out of bounds for uint64")
        return iv & 0xFFFFFFFFFFFFFFFF
    if isinstance(obj, list):
        return [_wrap_unsigned_nep50_ints(_np, item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_wrap_unsigned_nep50_ints(_np, item) for item in obj)
    return obj


def _asarray_compat(_np, data, dtype):
    if dtype is None:
        return _np.asarray(data)
    try:
        return _np.asarray(data, dtype=dtype)
    except OverflowError:
        target = _np.dtype(dtype)
        if target.kind not in ("i", "u"):
            raise
        # Under NumPy 2.0 (NEP 50), converting out-of-range Python ints
        # directly to a narrower or unsigned integer dtype raises OverflowError
        # instead of two's-complement wrapping as in PyTorch and NumPy 1.x.
        try:
            return _np.asarray(data, dtype=_np.int64).astype(target)
        except OverflowError:
            if target.kind == "u":
                try:
                    return _np.asarray(data, dtype=_np.uint64).astype(target)
                except OverflowError:
                    return _np.asarray(_wrap_unsigned_nep50_ints(_np, data), dtype=_np.uint64).astype(target)
            raise


_BUILTIN_SCALARS = frozenset((bool, int, float, complex))


def _detached_values(data, Var, dtypes):
    """Plain values for ``np.asarray``, recording the dtypes of contained Vars.

    torch reads a one-element tensor in a sequence as a scalar of its own dtype
    (``[t(1,), t(1,)]`` has shape (2,), float64 elements give float64) and
    copies everything else detached.
    """
    if isinstance(data, (list, tuple)):
        # Tokenizer batches contain long rows of builtin scalars. map/set do
        # this exact-type scan in C, avoiding a Python generator and tensor
        # instance check per token. Mixed objects retain the full detached
        # tensor conversion below, including subclasses and NumPy scalars.
        if set(map(type, data)).issubset(_BUILTIN_SCALARS):
            return data
        if not any(isinstance(d, (Var, list, tuple)) for d in data):
            return data
        return [_detached_values(d, Var, dtypes) for d in data]
    if isinstance(data, Var):
        value = data._jt_host_numpy()
        dtypes.append(value.dtype)
        return value.reshape(()) if value.size == 1 else value
    return data


def _cuda_scalar_sequence(data, Var, device):
    if type(data) not in (list, tuple) or not data or not isinstance(data[0], Var):
        return False
    first = data[0]
    source_device = first.device
    if not _device_is_cuda(device) or source_device.type not in ("cpu", "cuda"):
        return False
    source_dtype = first.dtype
    return all(isinstance(item, Var) and item.numel() == 1
               and item.device == source_device and item.dtype == source_dtype for item in data)


def _default_float_dtype_name(g):
    getter = getattr(g, "get_default_dtype", None)
    return _dtype_to_str(getter()) if getter is not None else "float32"


def _infer_meta_data_spec(data, np_mod, default_float_ds, need_dtype=True):
    """Infer ``(shape, dtype_name, src_strides)`` in O(1) memory without host copies."""
    import array as _array
    import collections as _collections
    from collections.abc import Sequence as _Sequence
    from ..core import _promote_pair

    default_complex_ds = "complex128" if default_float_ds == "float64" else "complex64"

    def _mv_strides(mv):
        itemsize = int(mv.itemsize)
        if itemsize > 0 and all(b % itemsize == 0 for b in mv.strides):
            return tuple(int(b) // itemsize for b in mv.strides)
        return None

    def _buffer_default_ds(fmt):
        kind = np_mod.dtype(fmt).kind
        if kind == "b":
            return "bool"
        if kind == "f":
            return default_float_ds
        if kind == "c":
            return default_complex_ds
        return "int64"

    def _walk(obj):
        tp = type(obj)
        if tp is int:
            return (), ("int64" if need_dtype else None), ()
        if tp is float:
            return (), (default_float_ds if need_dtype else None), ()
        if tp is bool:
            return (), ("bool" if need_dtype else None), ()
        if tp is complex:
            return (), (default_complex_ds if need_dtype else None), ()
        if tp is range:
            return (len(obj),), ("int64" if need_dtype else None), None
        if tp is bytes:
            raise TypeError("new(): invalid data type 'bytes'")
        if tp is str:
            return None
        if isinstance(obj, jt.Var):
            return (
                tuple(int(d) for d in obj.shape),
                (_jittor_dtype_name(obj.dtype) if need_dtype else None),
                tuple(int(s) for s in obj._storage_strides()),
            )
        if isinstance(obj, np_mod.ndarray):
            itemsize = int(obj.itemsize)
            strides = (
                tuple(int(b) // itemsize for b in obj.strides)
                if itemsize > 0 and all(b % itemsize == 0 for b in obj.strides)
                else None
            )
            return (
                tuple(int(d) for d in obj.shape),
                (obj.dtype.name if need_dtype else None),
                strides,
            )
        if isinstance(obj, np_mod.generic):
            return (), (obj.dtype.name if need_dtype else None), ()
        if tp is bytearray or isinstance(obj, _array.array):
            mv = memoryview(obj)
            try:
                return (
                    tuple(int(d) for d in mv.shape),
                    (_buffer_default_ds(mv.format) if need_dtype else None),
                    _mv_strides(mv),
                )
            finally:
                mv.release()
        if tp is memoryview:
            return (
                tuple(int(d) for d in obj.shape),
                (_buffer_default_ds(obj.format) if need_dtype else None),
                _mv_strides(obj),
            )
        if tp is list or tp is tuple or tp is _collections.deque or isinstance(obj, _Sequence):
            n = len(obj)
            if n == 0:
                return (0,), (default_float_ds if need_dtype else None), None
            child_shape = None
            cur_ds = None
            for item in obj:
                itp = type(item)
                if itp is int:
                    s = ()
                    ids = "int64" if need_dtype else None
                elif itp is float:
                    s = ()
                    ids = default_float_ds if need_dtype else None
                elif itp is bool:
                    s = ()
                    ids = "bool" if need_dtype else None
                elif itp is complex:
                    s = ()
                    ids = default_complex_ds if need_dtype else None
                elif isinstance(item, np_mod.generic):
                    s = ()
                    ids = item.dtype.name if need_dtype else None
                elif isinstance(item, np_mod.ndarray):
                    s = tuple(int(d) for d in item.shape)
                    ids = item.dtype.name if need_dtype else None
                elif isinstance(item, jt.Var):
                    s = () if item.numel() == 1 and item.ndim <= 1 else tuple(int(d) for d in item.shape)
                    ids = _jittor_dtype_name(item.dtype) if need_dtype else None
                else:
                    sub = _walk(item)
                    if sub is None:
                        return None
                    s, ids, _ = sub
                if child_shape is None:
                    child_shape = s
                elif s != child_shape:
                    raise ValueError(
                        "expected sequence of consistent shape %r, got %r" % (child_shape, s)
                    )
                if need_dtype and ids is not None:
                    if cur_ds is None:
                        cur_ds = ids
                    elif cur_ds != ids:
                        cur_ds = _promote_pair(cur_ds, ids)
            return (n,) + child_shape, (cur_ds or default_float_ds if need_dtype else None), None
        # Generic PEP-3118 buffer provider (without materializing a host copy).
        try:
            mv = memoryview(obj)
        except TypeError:
            return None
        try:
            return (
                tuple(int(d) for d in mv.shape),
                (_buffer_default_ds(mv.format) if need_dtype else None),
                _mv_strides(mv),
            )
        finally:
            mv.release()

    return _walk(data)


def _validate_tensor_constructor(data, dtype, Var):
    if data is None:
        raise RuntimeError("Could not infer dtype of NoneType")
    if isinstance(data, jt.Var):
        return
    dtype_name = _jittor_dtype_name(dtype) if dtype is not None else None
    if dtype_name and dtype_name.startswith(("int", "uint")):
        if isinstance(data, float) and (not _numpy.isfinite(data) or data > 2**63 - 1 or data < -(2**63)):
            raise RuntimeError("value cannot be converted to type %s without overflow" % dtype_name)
    def walk(value, dim=0):
        if isinstance(value, Var):
            if int(value.numel()) != 1:
                v_dt = _jittor_dtype_name(value.dtype)
                if v_dt in ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
                    raise TypeError("only integer tensors of a single element can be converted to an index")
                raise ValueError("only one element tensors can be converted to Python scalars")
            return ()
        if isinstance(value, (list, tuple)):
            if not value:
                return (0,)
            child = [walk(item, dim + 1) for item in value]
            seq_flags = [isinstance(item, (list, tuple, Var)) and not (isinstance(item, Var) and int(item.numel()) == 1)
                         for item in value]
            if any(seq_flags) and not all(seq_flags):
                raise TypeError("not a sequence")
            if all(seq_flags):
                lengths = [shape[0] if shape else 0 for shape in child]
                if len(set(lengths)) > 1:
                    expected = lengths[0]
                    # PyTorch treats a leading empty row as an empty tensor.
                    if expected == 0:
                        return (len(value), 0)
                    raise ValueError("expected sequence of length %d at dim %d (got %d)" %
                                     (expected, dim + 1, lengths[1]))
                return (len(value),) + (child[0] if child else ())
            return (len(value),)
        if value is None:
            raise RuntimeError("Could not infer dtype of NoneType")
        if dtype_name and dtype_name.startswith(("int", "uint")) and isinstance(value, float):
            if not _numpy.isfinite(value):
                raise RuntimeError("value cannot be converted to type %s without overflow" % dtype_name)
        if isinstance(value, int) and abs(value) >= (1 << 63):
            raise ValueError("Overflow when unpacking long long")
        return ()
    walk(data)


def tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False, **kw):
    if kw:
        raise TypeError(f"tensor() got an unexpected keyword argument '{next(iter(kw))}'")
    g = compatibility_owner(jt)
    scalar_dtypes = {
        bool: g.bool, int: g.int64, float: g.float64, complex: g.complex128,
    }
    if type(dtype) is type and dtype in scalar_dtypes:
        dtype = scalar_dtypes[dtype]
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._dispatch_mode import _disable_current_modes
        from ...fake_tensor import active_fake_mode
        # Only lift_fresh is visible to modes. Infer literal metadata without
        # staging real storage, including for simulated accelerator devices.
        mode = active_fake_mode()
        with _disable_current_modes():
            if mode is None:
                value = tensor(data, dtype=dtype, device=device, pin_memory=pin_memory)
            else:
                owner = compatibility_owner(jt)
                logical = owner.get_default_device() if device is None else owner.device(device)
                elem = tensor(data, dtype=dtype, device="meta")
                value = mode.fake_tensor_converter.from_meta_and_device(mode, elem, logical)
        result = compatibility_owner(jt).ops.aten.lift_fresh.default(value)
        return result.requires_grad_(True) if requires_grad else result
    _src_np_elem_strides = None
    if isinstance(data, _numpy.ndarray):
        _validate_numpy_array_for_torch(data, caller="tensor")
        if (not data.flags.c_contiguous and data.ndim >= 2 and data.size > 0
                and all(st % data.dtype.itemsize == 0 for st in data.strides)):
            _src_np_elem_strides = tuple(int(st // data.dtype.itemsize) for st in data.strides)
    Var = g.Var
    if dtype is not None and not isinstance(dtype, getattr(g, "dtype")):
        raise TypeError("tensor(): argument 'dtype' must be torch.dtype, not %s" % type(dtype).__name__)
    _validate_tensor_constructor(data, dtype, Var)
    if (isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple))
            and len(data[0]) == 0 and any(isinstance(item, (list, tuple)) and item for item in data[1:])):
        data = [list() for _ in data]
    if (not requires_grad and not pin_memory and device is not None
            and jt.flags.use_cuda):
        _dt_raw0 = type(data)
        _sval0 = None
        _sshp0 = None
        if _dt_raw0 in (int, float, bool):
            _sval0 = data
            _sshp0 = ()
        elif _dt_raw0 in (list, tuple) and len(data) == 1 and type(data[0]) in (int, float, bool):
            _sval0 = data[0]
            _sshp0 = (1,)
        if _sval0 is not None:
            _fdev0 = _resolve_cuda_fast_dev_id(device)
            if _fdev0 is not None:
                _svt0 = type(_sval0)
                if dtype is None:
                    if _svt0 is bool:
                        _ds0 = "bool"
                    elif _svt0 is int:
                        _ds0 = "int64"
                    else:
                        _getter0 = getattr(g, "get_default_dtype", None)
                        _ds0 = _dtype_to_str(_getter0()) if _getter0 is not None else "float32"
                else:
                    _ds0 = _dtype_to_str(dtype)
                if (_ds0 is not None
                        and not (_ds0 in ("int64", "float64")
                                 and getattr(jt.flags, "auto_convert_64_to_32", 0))):
                    _fast0 = _try_cuda_fast_scalar_tensor(_sval0, _sshp0, _ds0, _fdev0, Var)
                    if _fast0 is not None:
                        return _fast0
    from ...types import _DEFAULT_DEVICE_CONTEXT
    _all_stk = getattr(_DEFAULT_DEVICE_CONTEXT, "all_stack", None)
    meta = _is_meta_device_request(device) or (
        device is None and (
            getattr(_all_stk[-1], "type", None) == "meta" if _all_stk
            else _is_meta_device_request(_default_device())
        )
    )
    source_device = "meta" if meta else (data.device if isinstance(data, jt.Var) else device)
    with tensor_frontend(Var, device=source_device, like=data):
        if (not requires_grad and not meta and not pin_memory):
            _scalar_val = None
            _scalar_shape = None
            _dt_raw = type(data)
            if _dt_raw in (int, float, bool):
                _scalar_val = data
                _scalar_shape = ()
            elif _dt_raw in (list, tuple) and len(data) == 1 and type(data[0]) in (int, float, bool):
                _scalar_val = data[0]
                _scalar_shape = (1,)
            if _scalar_val is not None:
                _sv_type = type(_scalar_val)
                if dtype is None:
                    if _sv_type is bool:
                        ds = "bool"
                    elif _sv_type is int:
                        ds = "int64"
                    else:
                        getter = getattr(g, "get_default_dtype", None)
                        ds = _dtype_to_str(getter()) if getter is not None else "float32"
                else:
                    ds = _dtype_to_str(dtype)
                if (ds is not None
                        and not (ds in ("int64", "float64") and getattr(jt.flags, "auto_convert_64_to_32", 0))):
                    _fast_dev = _resolve_cuda_fast_dev_id(device)
                    if _fast_dev is not None and jt.flags.use_cuda:
                        _fast_v = _try_cuda_fast_scalar_tensor(
                            _scalar_val, _scalar_shape, ds, _fast_dev, Var
                        )
                        if _fast_v is not None:
                            return _fast_v
                    if (_scalar_shape == ()
                            and ((_sv_type is bool and ds in ("bool", "int32", "int64", "float16", "bfloat16", "float32", "float64"))
                                 or (_sv_type is int and -(1 << 62) <= _scalar_val <= (1 << 62)
                                     and (ds in ("int64", "float16", "bfloat16", "float32", "float64")
                                          or (ds == "int32" and -(1 << 31) <= _scalar_val < (1 << 31))))
                                 or (_sv_type is float and ds in ("float16", "bfloat16", "float32", "float64")))):
                        if ds == "bfloat16":
                            v = jt.array(float(_scalar_val), dtype="float32").cast("bfloat16")
                        elif ds in ("float16", "float32", "float64"):
                            v = jt.array(float(_scalar_val), dtype=ds)
                        elif ds == "bool":
                            v = jt.array(bool(_scalar_val), dtype="bool")
                        else:
                            v = jt.array(int(_scalar_val), dtype=ds)
                        if _device_is_cpu(device):
                            v = _make_cpu_resident(v)
                        elif _device_is_cuda(device):
                            v = _make_cuda_resident(v, force=True, device=device)
                            v = _move_to_cuda_index(v, g.device(device))
                        v = v.detach()
                        v.requires_grad_(False)
                        return v
        if type(data) in (list, tuple) and not data:
            # There are no host bytes to convert or migrate. Construct fresh
            # storage metadata directly in the requested frontend/device scope.
            # A fresh input-free native allocation is already a leaf; it has
            # no view or autograd history to detach.
            ds = _dtype_to_str(dtype if dtype is not None else g.get_default_dtype())
            if requires_grad and ds not in (
                    "float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
                raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
            v = jt.ops.empty((0,), ds)
            if not requires_grad:
                return v.stop_grad()
            v.requires_grad_(True)
            _torch_register_leaf(v)
            return v
        _np = _numpy
        ds = _dtype_to_str(dtype)
        numpy_dtypes = {"bool", "uint8", "int8", "int16", "int32", "int64",
                        "uint16", "uint32", "uint64", "float16", "float32", "float64",
                        "complex64", "complex128"}
        storage_dtype = ds if ds in numpy_dtypes else "float32" if ds == "bfloat16" else None
        if meta:
            if pin_memory:
                raise RuntimeError("meta tensors cannot use pinned host memory")
            from ...tensor_layout import make_meta_tensor, resolve_meta_strides
            spec = _infer_meta_data_spec(
                data, _np, _default_float_dtype_name(g), need_dtype=(ds is None),
            )
            if spec is not None:
                shape, inferred_ds, src_strides = spec
                target_ds = ds or inferred_ds
                strides = resolve_meta_strides(
                    shape, src_strides, memory_format=PRESERVE_FORMAT,
                )
                v = make_meta_tensor(shape, target_ds, strides=strides,
                                     requires_grad=bool(requires_grad))
                if requires_grad:
                    _torch_register_leaf(v)
                return v
        if isinstance(data, jt.Var):
            if pin_memory:
                raise RuntimeError("Can't pin tensor constructed from a variable")
            v = jt.Var.copy(data).detach()
        elif _cuda_scalar_sequence(data, Var, device):
            # Concatenate one-element tensors without observing their device
            # values on the host. The final constructor still detaches.
            with jt.no_grad(), tensor_frontend(Var, device=data[0].device, like=data[0]):
                parts = [item.reshape((1,)) for item in data]
                v = parts[0].clone() if len(parts) == 1 else cat(parts)
        elif isinstance(data, (_np.ndarray, _np.generic)):
            # NumPy input carries its own dtype; explicit conversion happens
            # before the native array constructor can narrow it.
            data = _asarray_compat(_np, data, _jittor_dtype_name(storage_dtype))
            v = _array_keep_dtype(data)          # explicit numpy: preserve dtype (torch does too)
        else:
            # torch's tensor/as_tensor([t1, t2, ...]) flattens SCALAR tensors into a
            # 1-D tensor; jittor has no 0-d scalars (a "scalar" Var is shape (1,)), so
            # numpy.asarray of a list-of-Vars adds a spurious dim ((1,)->(1,1)). Coerce
            # contained scalar Vars to Python numbers first (e.g. tapas builds shapes
            # via torch.as_tensor([index.num_segments])).
            # Nested sequences too: torch copies the values (detached) from
            # ``torch.tensor([[0, -t.cos()], ...])``; a grad-requiring Var must
            # not reach the NumPy protocol, which refuses it as torch does.
            element_dtypes = []
            if isinstance(data, (list, tuple)):
                data = _detached_values(data, Var, element_dtypes)
            if ds is None and element_dtypes:
                # The contained tensors decide the dtype, not the Python default.
                ds = storage_dtype = str(_np.result_type(*element_dtypes))
            # Resolve Python defaults before constructing native storage. An
            # explicit float64 value must never pass through float32 first.
            arr = _asarray_compat(_np, data, _jittor_dtype_name(storage_dtype))
            if ds is None and arr.dtype.kind in ("f", "c"):
                getter = getattr(g, "get_default_dtype", None)
                default_dtype = _dtype_to_str(getter()) if getter is not None else "float32"
                if arr.dtype.kind == "c":
                    complex_dtype = {"float32": "complex64", "float64": "complex128"}.get(default_dtype)
                    if complex_dtype is None:
                        raise NotImplementedError("complex construction for default dtype %s" % _jittor_dtype_name(default_dtype))
                    ds = complex_dtype
                else:
                    ds = default_dtype
                arr = arr.astype("float32" if ds == "bfloat16" else ds)
            elif (arr.dtype == _np.int64 and ds in (None, "int64")
                  and type(data) in (list, tuple) and not element_dtypes
                  and not meta and not pin_memory and not requires_grad):
                # Decide *after* NumPy promotion and overflow handling. A sequence
                # gives us private storage, so ArrayOp can consume it directly
                # without jt.array's second NumPy copy or a same-dtype cast.
                with jt.flag_scope(auto_convert_64_to_32=0):
                    v = jt.ops.array(arr)
                # This input-free op is already a leaf. tensor_frontend selected
                # its placement (including the ordinal) at allocation time.
                return v.stop_grad()
            v = _array_keep_dtype(arr)
        if ds is not None:
            v = v.cast(ds)
        # torch.tensor(..., device='cpu') must land in host memory so native
        # extensions' tensor.is_cpu() checks pass.
        if _device_is_cpu(device):
            v = _make_cpu_resident(v)
        elif _device_is_cuda(device):
            v = _make_cuda_resident(v, force=True, device=device)
            v = _move_to_cuda_index(v, g.device(device))
        # torch.tensor always creates a leaf, including dtype conversion from
        # the float32 host representation needed for bfloat16 construction.
        v = v.detach()
        if (pin_memory and not meta and v.numel() > 0
                and (v.placement_backend == 0 or (v.placement_backend < 0 and not jt.flags.use_cuda))):
            if jt.flags.use_cuda:
                _pin_fn = getattr(jt.core, "_pin_host_tensor", None)
                if _pin_fn is not None:
                    pinned = _pin_fn(v, Var)
                    if pinned is not None and pinned._mem_ptr_now:
                        pinned._jittor_torch_ext_mutable = True
                        if getattr(v, "_torch_0d", False):
                            pinned._torch_0d = True
                        v = pinned
            else:
                try:
                    setattr(v, "_jittor_torch_pinned", True)
                except (AttributeError, TypeError) as exc:
                    swallowed(
                        "torch/installers/tensor/__init__.py tensor: "
                        "setattr(v, '_jittor_torch_pinned', True)", exc,
                        "is_pinned() will report False for a tensor created with pin_memory=True")
        if _src_np_elem_strides is not None and not meta and not pin_memory:
            _shp = tuple(int(d) for d in v.shape)
            if _is_non_overlapping_and_dense(_shp, _src_np_elem_strides):
                _max_elem = sum((d - 1) * st for d, st in zip(_shp, _src_np_elem_strides) if d > 1)
                _buf = g.empty((_max_elem + 1,), dtype=v.dtype, device=v.device)
                _sv = _buf.as_strided(_shp, _src_np_elem_strides, 0)
                _sv.copy_(v)
                v = _sv.detach()
        if requires_grad and not (v.is_floating_point() or v.is_complex()):
            raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
        v.requires_grad_(bool(requires_grad))
        if requires_grad:
            v.requires_grad_(True)
            if pin_memory and not meta and jt.flags.use_cuda and v.numel() > 0:
                v.sync(False, False)
            _torch_register_leaf(v)
        return v


def as_tensor(data, dtype=None, device=None):
    g = compatibility_owner(jt)
    Var = g.Var
    scalar_dtypes = {
        bool: g.bool, int: g.int64, float: g.float64, complex: g.complex128,
    }
    if type(dtype) is type and dtype in scalar_dtypes:
        dtype = scalar_dtypes[dtype]
    if dtype is not None and not isinstance(dtype, g.dtype):
        raise TypeError("as_tensor(): argument 'dtype' must be torch.dtype, not %s" % type(dtype).__name__)
    from ...types import _DEFAULT_DEVICE_CONTEXT
    _all_stk = getattr(_DEFAULT_DEVICE_CONTEXT, "all_stack", None)
    meta = _is_meta_device_request(device) or (
        device is None and (
            getattr(_all_stk[-1], "type", None) == "meta" if _all_stk
            else _is_meta_device_request(_default_device())
        )
    )
    source_device = "meta" if meta else (data.device if isinstance(data, jt.Var) else device)
    with tensor_frontend(Var, device=source_device, like=data):
        if isinstance(data, jt.Var):
            r = data if isinstance(data, Var) else g.Tensor(data)
            if meta:
                target_ds = _dtype_to_str(dtype) if dtype is not None else _jittor_dtype_name(r.dtype)
                if getattr(r, "_is_meta", False) and _jittor_dtype_name(r.dtype) == target_ds:
                    return r
                return r.to(device="meta", dtype=g.dtype._registry[target_ds])
            if dtype is not None and _jittor_dtype_name(r.dtype) != _dtype_to_str(dtype):
                r = r.cast(_dtype_to_str(dtype))
            if _device_is_cpu(device):
                return _make_cpu_resident(r)
            if _device_is_cuda(device):
                return _move_to_cuda_index(_make_cuda_resident(r, force=True, device=device), g.device(device))
            return r
        if isinstance(data, _numpy.ndarray) and not meta:
            _validate_numpy_array_for_torch(data, caller="as_tensor")
            arr_ds = _NUMPY_TO_JT_DTYPE.get(data.dtype)
            want_ds = _dtype_to_str(dtype) if dtype is not None else arr_ds
            eff_dev = _default_device() if device is None else device
            if arr_ds is not None and want_ds == arr_ds and (eff_dev is None or _device_is_cpu(eff_dev)):
                return from_numpy(data)
        return tensor(data, dtype=dtype, device=device)


def asarray(obj, *, dtype=None, device=None, copy=None, requires_grad=False):
    """Convert ``obj`` to a tensor with NumPy/PyTorch ``asarray`` copy semantics."""
    g = compatibility_owner(jt)
    Var = g.Var
    target_dtype = _dtype_to_str(dtype) if dtype is not None else None
    if copy is True:
        if isinstance(obj, jt.Var):
            with tensor_frontend(Var, device=obj.device, like=obj):
                r = obj.clone()
                if target_dtype is not None and _jittor_dtype_name(r.dtype) != target_dtype:
                    r = r.cast(target_dtype)
                if device is not None:
                    r = r.to(device=device)
                if not requires_grad:
                    return r.detach()
                if not r.requires_grad:
                    r = r.detach().requires_grad_(True)
                    _torch_register_leaf(r)
                return r
        return tensor(obj, dtype=dtype, device=device, requires_grad=requires_grad)
    if copy is False:
        if isinstance(obj, jt.Var):
            if target_dtype is not None and _jittor_dtype_name(obj.dtype) != target_dtype:
                raise ValueError("Unable to avoid copy while creating an array as requested")
            r = obj if isinstance(obj, Var) else g.Tensor(obj)
            if device is not None and (_placement_request(jt, device) != _placement_request(jt, r.device)
                                       or _is_meta_device_request(device) != _is_meta_device_request(r.device)):
                raise ValueError("Unable to avoid copy while creating an array as requested")
            if requires_grad:
                r.requires_grad_(True)
                _torch_register_leaf(r)
            elif r.requires_grad:
                r = r.detach()
            return r
        if isinstance(obj, _numpy.ndarray):
            arr_dtype = _jittor_dtype_name(obj.dtype)
            if target_dtype is not None and arr_dtype != target_dtype:
                raise ValueError("Unable to avoid copy while creating an array as requested")
            if device is not None and not _device_is_cpu(device):
                raise ValueError("Unable to avoid copy while creating an array as requested")
            r = from_numpy(obj)
            if requires_grad:
                r.requires_grad_(True)
                _torch_register_leaf(r)
            return r
        raise ValueError("Unable to avoid copy while creating an array as requested")
    r = as_tensor(obj, dtype=dtype, device=device)
    if requires_grad:
        if not r.requires_grad:
            r = r.clone().detach()
            r.requires_grad_(True)
            _torch_register_leaf(r)
    elif r.requires_grad:
        r = r.detach()
    return r


_NUMPY_TO_JT_DTYPE = {
    _numpy.dtype("bool"): "bool",
    _numpy.dtype("uint8"): "uint8",
    _numpy.dtype("int8"): "int8",
    _numpy.dtype("uint16"): "uint16",
    _numpy.dtype("int16"): "int16",
    _numpy.dtype("uint32"): "uint32",
    _numpy.dtype("int32"): "int32",
    _numpy.dtype("uint64"): "uint64",
    _numpy.dtype("int64"): "int64",
    _numpy.dtype("float16"): "float16",
    _numpy.dtype("float32"): "float32",
    _numpy.dtype("float64"): "float64",
    _numpy.dtype("complex64"): "complex64",
    _numpy.dtype("complex128"): "complex128",
}


def _validate_numpy_array_for_torch(arr, *, caller="from_numpy"):
    del caller
    if not isinstance(arr, _numpy.ndarray):
        raise TypeError(f"expected np.ndarray (got {_argument_type_name(arr)})")
    if arr.dtype.itemsize > 1 and not arr.dtype.isnative:
        raise ValueError(
            "given numpy array has byte order different from the native byte order. "
            "Conversion between byte orders is currently not supported."
        )
    if arr.dtype not in _NUMPY_TO_JT_DTYPE:
        raise TypeError(
            f"can't convert np.ndarray of type numpy.{arr.dtype.type.__name__}. The only supported types are: "
            "float64, float32, float16, complex64, complex128, int64, int32, int16, int8, uint64, uint32, uint16, uint8, and bool."
        )
    if any(s < 0 for s in arr.strides):
        raise ValueError(
            "At least one stride in the given numpy array is negative, and tensors with negative "
            "strides are not currently supported. (You can probably work around this by making a "
            "copy of your array  with array.copy().)"
        )


def _is_non_overlapping_and_dense(sizes, strides):
    if len(sizes) <= 1:
        return len(sizes) == 0 or sizes[0] <= 1 or strides[0] == 1
    extent = 1
    for axis in sorted(range(len(sizes)), key=lambda i: strides[i]):
        if sizes[axis] > 1:
            if strides[axis] != extent:
                return False
            extent *= sizes[axis]
    return True


def _import_numpy_zero_copy(arr, *, warn_readonly=True):
    import ctypes as _ctypes
    import warnings as _warnings

    g = compatibility_owner(jt)
    Var = g.Var
    base_arr = _numpy.asarray(arr) if type(arr) is not _numpy.ndarray else arr
    if not base_arr.flags.writeable and warn_readonly:
        _warnings.warn(
            "The given NumPy array is not writable, and PyTorch does not support non-writable "
            "tensors. This means writing to this tensor will result in undefined behavior. "
            "You may want to copy the array to protect its data or make it writable before "
            "converting it to a tensor.",
            UserWarning,
            stacklevel=3,
        )
    with tensor_frontend(Var, device="cpu"):
        if (base_arr.flags.writeable and base_arr.flags.c_contiguous
                and base_arr.dtype.kind in "fiuc" and base_arr.dtype.itemsize <= 8
                and hasattr(base_arr, "__dlpack__")):
            v = jt.core.from_dlpack_capsule(base_arr.__dlpack__()).stop_grad()
            v.requires_grad_(False)
            v.__dict__["_numpy_base_ref"] = arr
            if base_arr.ndim == 0:
                v._torch_0d = True
            return _make_cpu_resident(v)

        shape = tuple(int(d) for d in base_arr.shape)
        itemsize = int(base_arr.dtype.itemsize)
        ptr = int(base_arr.__array_interface__["data"][0])
        if base_arr.size == 0 or ptr == 0:
            v = g.empty(shape, dtype=getattr(g, _NUMPY_TO_JT_DTYPE[base_arr.dtype]), device="cpu")
            v.requires_grad_(False)
            return _make_cpu_resident(v)
        elem_strides = tuple(int(st // itemsize) for st in base_arr.strides)
        max_elem = sum((d - 1) * st for d, st in zip(shape, elem_strides) if d > 1)
        span_elems = max_elem + 1
        raw_buf = (_ctypes.c_char * (span_elems * itemsize)).from_address(ptr)
        dl_np_dt = _numpy.dtype(_numpy.uint8) if base_arr.dtype == _numpy.bool_ else base_arr.dtype
        flat_rw = _numpy.ndarray(shape=(span_elems,), dtype=dl_np_dt, buffer=raw_buf)
        if dl_np_dt.itemsize <= 8 and dl_np_dt.kind in "fiuc" and hasattr(flat_rw, "__dlpack__"):
            v_flat = jt.core.from_dlpack_capsule(flat_rw.__dlpack__()).stop_grad()
        else:
            # complex128 (16 bytes): import as 2*span_elems float64 zero-copy then reinterpret_view
            f64_rw = _numpy.ndarray(shape=(span_elems, 2), dtype=_numpy.float64, buffer=raw_buf)
            v_f64 = jt.core.from_dlpack_capsule(f64_rw.__dlpack__()).stop_grad()
            v_flat = jt.reinterpret_view(v_f64, (span_elems,), "complex128")
            flat_rw = (flat_rw, f64_rw, v_f64)
        if base_arr.dtype == _numpy.bool_:
            v_flat = jt.reinterpret_view(v_flat, (span_elems,), "bool")
        if base_arr.ndim == 0:
            v = v_flat.reshape(())
            v._torch_0d = True
        else:
            v = v_flat.as_strided(shape, elem_strides, 0)
        v.requires_grad_(False)
        v.__dict__["_numpy_base_ref"] = (arr, base_arr, raw_buf, flat_rw, v_flat)
        return _make_cpu_resident(v)


def from_numpy(ndarray):
    _validate_numpy_array_for_torch(ndarray, caller="from_numpy")
    return _import_numpy_zero_copy(ndarray, warn_readonly=True)


def frombuffer(buffer, *, dtype, count=-1, offset=0, requires_grad=False):
    g = compatibility_owner(jt)
    Var = g.Var
    with tensor_frontend(Var):
        import numpy as _np
        ds = _dtype_to_str(dtype)
        np_dtype = {
            "bool": _np.bool_, "uint8": _np.uint8, "int8": _np.int8,
            "uint16": _np.uint16, "int16": _np.int16,
            "uint32": _np.uint32, "int32": _np.int32,
            "uint64": _np.uint64, "int64": _np.int64,
            "float16": _np.float16, "float32": _np.float32,
            "float64": _np.float64, "complex64": _np.complex64,
            "complex128": _np.complex128,
        }.get(ds)
        if ds == "bfloat16":
            raw = _np.frombuffer(buffer, dtype=_np.uint16, count=count, offset=offset)
            v = jt.reinterpret_view(_import_numpy_zero_copy(raw, warn_readonly=not isinstance(buffer, memoryview)), raw.shape, "bfloat16")
            v.__dict__["_numpy_base_ref"] = raw
        else:
            if np_dtype is None:
                raise TypeError(f"torch.frombuffer unsupported dtype: {_jittor_dtype_name(dtype)}")
            arr = _np.frombuffer(buffer, dtype=np_dtype, count=count, offset=offset)
            v = _import_numpy_zero_copy(arr, warn_readonly=not isinstance(buffer, memoryview))
        if requires_grad:
            v.requires_grad_(True)
            _torch_register_leaf(v)
        return v


def from_file(filename, shared=False, size=0, *, dtype=None, layout=None,
              device=None, pin_memory=False):
    """Create a 1-D tensor backed by (or loaded from) a file, matching ``torch.from_file``."""
    import os as _os
    import numpy as _np

    g = compatibility_owner(jt)
    Var = g.Var
    target_dtype = g.get_default_dtype() if dtype is None else dtype
    ds = _dtype_to_str(target_dtype)
    np_dtype = {
        "bool": _np.bool_,
        "uint8": _np.uint8,
        "int8": _np.int8,
        "uint16": _np.uint16,
        "int16": _np.int16,
        "uint32": _np.uint32,
        "int32": _np.int32,
        "uint64": _np.uint64,
        "int64": _np.int64,
        "float16": _np.float16,
        "float32": _np.float32,
        "float64": _np.float64,
        "complex64": _np.complex64,
        "complex128": _np.complex128,
        "bfloat16": _np.uint16,
    }.get(ds)
    if np_dtype is None:
        raise TypeError(f"torch.from_file unsupported dtype: {_jittor_dtype_name(target_dtype)}")
    path = _os.fspath(filename)
    itemsize = _np.dtype(np_dtype).itemsize
    size = int(size)
    if size < 0:
        raise RuntimeError(f"from_file: size must be non-negative, got {size}")
    if device is not None and not _device_is_cpu(device):
        raise RuntimeError("from_file only supports CPU storage")
    if pin_memory:
        raise RuntimeError("from_file does not support pinned memory")
    if size == 0:
        return g.empty((0,), dtype=target_dtype, device="cpu")
    needed_bytes = size * itemsize
    try:
        # Opening with O_CREAT avoids truncating an existing shared mapping.
        flags = (_os.O_RDWR | _os.O_CREAT) if shared else _os.O_RDONLY
        with _os.fdopen(_os.open(path, flags, 0o666), "r+b" if shared else "rb") as fh:
            file_bytes = _os.fstat(fh.fileno()).st_size
            if file_bytes < needed_bytes:
                if not shared:
                    raise RuntimeError(f"file {path} size {file_bytes} is smaller than the required mapping size {needed_bytes}")
                fh.truncate(needed_bytes)
            arr = _np.memmap(fh, dtype=np_dtype, mode="r+" if shared else "c", shape=(size,))
    except OSError as error:
        raise RuntimeError(f"unable to map file {path}: {error}") from error
    if ds == "bfloat16":
        f32 = (arr.astype(_np.uint32) << 16).view(_np.float32)
        with tensor_frontend(Var, device=device if device is not None else "cpu"):
            v = from_numpy(_np.ascontiguousarray(f32)).to(dtype=target_dtype)
    else:
        v = from_numpy(_np.asarray(arr))
        if shared and _device_is_cpu(device if device is not None else "cpu"):
            object.__setattr__(v, "_torch_from_file_memmap", arr)
    return v


class layout:
    """Tensor memory layout descriptor matching ``torch.layout``."""
    __slots__ = ("_name",)

    def __init__(self, name="strided"):
        self._name = str(name)

    def __repr__(self):
        return "torch." + self._name

    def __str__(self):
        return "torch." + self._name

    def __eq__(self, other):
        if isinstance(other, layout):
            return self._name == other._name
        if isinstance(other, str):
            return other == self._name or other == ("torch." + self._name)
        return NotImplemented

    def __hash__(self):
        return hash(("torch.layout", self._name))

    def __reduce__(self):
        return (layout, (self._name,))


_STRIDED_LAYOUT = layout("strided")
_SPARSE_COO_LAYOUT = layout("sparse_coo")
_SPARSE_CSR_LAYOUT = layout("sparse_csr")
_SPARSE_CSC_LAYOUT = layout("sparse_csc")
_SPARSE_BSR_LAYOUT = layout("sparse_bsr")
_SPARSE_BSC_LAYOUT = layout("sparse_bsc")
_SPARSE_LAYOUTS = {
    "sparse_coo": _SPARSE_COO_LAYOUT,
    "sparse_csr": _SPARSE_CSR_LAYOUT,
    "sparse_csc": _SPARSE_CSC_LAYOUT,
    "sparse_bsr": _SPARSE_BSR_LAYOUT,
    "sparse_bsc": _SPARSE_BSC_LAYOUT,
}
_JAGGED_LAYOUT = layout("jagged")
_bind_nested_layouts(_STRIDED_LAYOUT, _JAGGED_LAYOUT, layout)


def _resolve_nested_layout(req_layout):
    if req_layout is None:
        return _STRIDED_LAYOUT
    if isinstance(req_layout, layout) and req_layout == _STRIDED_LAYOUT:
        return _STRIDED_LAYOUT
    if isinstance(req_layout, layout) and req_layout == _JAGGED_LAYOUT:
        return _JAGGED_LAYOUT
    raise RuntimeError(f"Specified layout is unsupported for nested tensors: {req_layout}")


def _nested_from_tensors(tensors, *, dtype, device, req_layout, ragged_idx=1):
    eff_layout = _resolve_nested_layout(req_layout)
    if eff_layout == _STRIDED_LAYOUT:
        return _StridedNestedTensor.from_tensors(tensors, dtype=dtype, device=device)
    return _NestedTensor.from_tensors(
        tensors, ragged_idx=ragged_idx, dtype=dtype, device=device)


def as_nested_tensor(ts, dtype=None, device=None, layout=None):
    if isinstance(ts, _NestedTensorBase):
        if layout == _JAGGED_LAYOUT and ts.layout == _JAGGED_LAYOUT:
            if dtype is not None or device is not None:
                return ts.to(dtype=dtype, device=device)
            return ts
        raise RuntimeError(
            "as_nested_tensor(): Converting between nested tensor layouts is not supported"
        )
    return _nested_from_tensors(ts, dtype=dtype, device=device, req_layout=layout)


def nested_tensor(tensor_list, *, dtype=None, layout=None, device=None, pin_memory=False):
    del pin_memory
    return _nested_from_tensors(
        tensor_list, dtype=dtype, device=device, req_layout=layout)


def nested_tensor_from_jagged(
    values,
    offsets=None,
    lengths=None,
    jagged_dim=None,
    min_seqlen=None,
    max_seqlen=None,
):
    return _NestedTensor.from_jagged(
        values,
        offsets=offsets,
        lengths=lengths,
        jagged_dim=jagged_dim,
        min_seqlen=min_seqlen,
        max_seqlen=max_seqlen,
    )


def _check_to_pybool(cond):
    if hasattr(cond, "all") and not isinstance(cond, (bool, int, float)):
        try:
            return bool(cond.all().item())
        except EXPECTED as exc:
            swallowed("torch/installers/tensor.py _check_to_pybool: return bool(cond.all().item())", exc)
            return bool(cond)
    return bool(cond)


#: The native `cat` fast path (`src/bindings/pyjt/py_compat_fast.h`), bound
#: on first use: a KV-cache update or a RoPE half swap, a hundred a decode
#: token, built without the eight Python frames between here and the ops.
_FAST_CAT = None
if jt.compiler.has_rocm:
    from jittor.backends.rocm.decode_fast import cat2 as _ROCM_CAT2
else:
    _ROCM_CAT2 = None


def _bind_fast_cat():
    global _FAST_CAT
    from .methods import _bind_native_fast_paths
    _bind_native_fast_paths(jt)
    _FAST_CAT = jt.core._fast_cat
    return _FAST_CAT


_EFFECTIVE_AUTOCAST_DEVICE = None
from jittor._runtime import dispatch as _cat_dispatch
_CAT_TRY_DISPATCH = _cat_dispatch.try_dispatch


def cat(tensors, dim=0, out=None, axis=None):
    global _EFFECTIVE_AUTOCAST_DEVICE
    if _EFFECTIVE_AUTOCAST_DEVICE is None:
        from ...amp import _effective_autocast_device
        _EFFECTIVE_AUTOCAST_DEVICE = _effective_autocast_device
    if _EFFECTIVE_AUTOCAST_DEVICE() is not None:
        with jt.flag_scope(amp_reg=0):
            return _cat_impl(tensors, dim, out, axis)
    return _cat_impl(tensors, dim, out, axis)


def _check_cat_meta_placement(tensors):
    has_meta = False
    has_non_meta = False
    for t in tensors:
        if isinstance(t, jt.Var):
            if (getattr(t, "_is_meta", False)
                    or getattr(t, "_jittor_torch_meta", False)
                    or getattr(t, "is_meta", False)):
                has_meta = True
            else:
                has_non_meta = True
            if has_meta and has_non_meta:
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but found at least two devices, meta and non-meta"
                )


def _order_torch_function_types(types):
    ordered = []
    for tp in types:
        if tp in ordered:
            continue
        insert_at = len(ordered)
        for idx, existing in enumerate(ordered):
            if issubclass(tp, existing):
                insert_at = idx
                break
        ordered.insert(insert_at, tp)
    return tuple(ordered)


def _cat_impl(tensors, dim=0, out=None, axis=None):
    # Check placement before any fused provider can construct the result.
    # An active __torch_function__ owns the call even for Var subclasses
    # and may accept combinations that the dense implementation rejects.
    from ..cuda.api import _torch_function_override
    g = compatibility_owner(jt)
    tensor_type = g.Var
    fast_inputs = (not _active_threads and out is None and axis is None and type(dim) is int
                   and type(tensors) in (list, tuple)
                   and all(type(t) is tensor_type or type(t) is jt.Var for t in tensors))
    if fast_inputs:
        if tensors:
            _check_cat_meta_placement(tensors)
            jt.core.dispatch_context(tensors)
        if (dim in (2, -2) and jt.flags.keep_graph == 2 and jt.flags.no_grad
                and not jt.flags.amp_reg and type(tensors) in (list, tuple) and len(tensors) == 2
                and isinstance(tensors[1], jt.Var) and tensors[1].ndim == 4
                and hasattr(tensors[1], "_jt_pending_neox_rope") and isinstance(tensors[0], jt.Var)):
            from jittor._runtime.dispatch import try_dispatch

            fused = try_dispatch("nn.neox_rope_concat.inference", *tensors)
            if fused is not None:
                return fused
        if ((_cat_dispatch.try_dispatch is not _CAT_TRY_DISPATCH
                or _cat_dispatch._is_registered("tensor.cat_exclusive_cumprod"))
                and jt.flags.use_cuda and type(tensors) in (list, tuple) and len(tensors) == 2
                and isinstance(tensors[0], jt.Var) and isinstance(tensors[1], jt.Var)
                and tensors[0].ndim > 0 and -tensors[0].ndim <= dim < tensors[0].ndim
                and tensors[0].shape[dim] == 1 and tensors[0].is_stop_grad()):
            from jittor._runtime.dispatch import try_dispatch

            fused = try_dispatch("tensor.cat_exclusive_cumprod", tensors[0], tensors[1], dim)
            if fused is not None:
                return fused
        native_cat = _FAST_CAT or _bind_fast_cat()
        if (_ROCM_CAT2 is not None and type(tensors) in (list, tuple)
                and len(tensors) == 2):
            direct = _ROCM_CAT2(tensors, dim)
            if direct is not None:
                return _maybe_tag_rotate_half(direct, tensors, dim)
        fast = native_cat(tensors, dim)
        if fast is not NotImplemented:
            if jt.flags.no_grad and fast.is_stop_grad():
                return _maybe_tag_rotate_half(fast, tensors, dim)
            return _maybe_tag_rotate_half(_cat_grad_result(fast, tensors), tensors, dim)
        # The native fast path above declines whenever a backend registers its
        # own concat kernel (ACL does), so on ACL every `cat` falls through the
        # whole frontend below -- the `__torch_function__` scan, the `None`
        # filter, the scalar-ndim squeeze and the uint8-restore setcomp -- only
        # to reach that kernel. For plain Vars of one signed dtype and one rank,
        # none empty, every one of those steps is a no-op and `jittor.concat`
        # (which dispatches to the kernel) is exactly what the frontend ends up
        # calling. A Qwen3 decode step pays this ~100 us a hundred times.
        seq = tensors if tensors.__class__ in (list, tuple) else None
        if seq is not None and len(seq) >= 2 and isinstance(seq[0], jt.Var):
            ndim0 = seq[0].ndim
            name0 = _var_dtype_name(seq[0])
            # 'u' is every unsigned name (`uint8`..); jittor's concat downcasts a
            # uniform uint8 input, which the slow path restores and this does not.
            uniform = ndim0 >= 1 and name0[0] != 'u'
            if uniform:
                for t in seq:
                    if (not isinstance(t, jt.Var) or t.ndim != ndim0
                            or t.numel() <= 0 or _var_dtype_name(t) != name0):
                        uniform = False
                        break
            if uniform:
                result = _jt_concat(list(seq), dim)
                # torch.cat is dtype-preserving; autocast does not cast it.
                # jittor.concat may compute in the reduced dtype under AMP,
                # so restore the common input dtype the frontend promises.
                if _jittor_dtype_name(result.dtype) != name0:
                    result = result.cast(name0)
                return _maybe_tag_rotate_half(_cat_grad_result(result, seq), seq, dim)
    if axis is not None: dim = axis      # torch accepts axis= (mmrotate PSC head)
    # Honor the __torch_function__ protocol: tensordict (and other tensor-likes)
    # override torch.cat to handle their own structure -- e.g. cat a list of
    # TensorDicts field-by-field. Without this, jittor's concat treats each
    # TensorDict as a Var (dtype None) and aborts. Delegate to the first arg
    # whose type overrides __torch_function__ (Vars are handled normally below).
    if isinstance(tensors, (list, tuple)):
        _seq = list(tensors)
    else:
        _seq = None
    if _seq is not None:
        if any(isinstance(_t, _NestedTensorBase) for _t in _seq):
            assert all(isinstance(_t, _NestedTensorBase) for _t in _seq), "cannot cat nested and dense tensors together"
            is_strided_cat = isinstance(_seq[0], _StridedNestedTensor)
            if dim == 0:
                parts = []
                for _t in _seq:
                    parts.extend(list(_t.unbind(0)))
                if is_strided_cat:
                    return _StridedNestedTensor.from_tensors(parts)
                return _NestedTensor.from_tensors(
                    parts,
                    ragged_idx=getattr(_seq[0], "_ragged_idx", _seq[0].dim() - 1),
                )
            assert all(len(_t) == len(_seq[0]) for _t in _seq), "nested cat with dim!=0 requires same batch size"
            joined = [_jt_concat([_t.unbind(0)[i] for _t in _seq], dim=dim - 1) for i in range(len(_seq[0]))]
            if is_strided_cat:
                return _StridedNestedTensor.from_tensors(joined)
            return _NestedTensor.from_tensors(
                joined,
                ragged_idx=getattr(_seq[0], "_ragged_idx", _seq[0].dim() - 1),
            )
        overrides = {}
        for _t in _seq if out is None else [*_seq, out]:
            _tp = type(_t)
            if _tp is jt.Var or _tp is g.Var or _tp in overrides:
                continue
            _tf = _torch_function_override(_tp)
            if _tf is not None:
                overrides[_tp] = _tf
        if overrides:
            _kw = {}
            if dim != 0: _kw["dim"] = dim
            if out is not None: _kw["out"] = out
            ordered_types = _order_torch_function_types(overrides)
            values = tensors if isinstance(tensors, (list, tuple)) else _seq
            tried = set()
            for _tp in ordered_types:
                _tf = overrides[_tp]
                if _tf in tried:
                    continue
                tried.add(_tf)
                res = _tf(g.cat, ordered_types, (values,), _kw)
                if res is not NotImplemented:
                    return res
            raise TypeError(
                f"no implementation found for 'torch.cat' on types that implement __torch_function__: {list(ordered_types)}"
            )
        if not fast_inputs:
            from ...wrapper_subclass import dispatch_public_op
            kw = {} if out is None else {"out": out}
            handled, result = dispatch_public_op("cat", (_seq, dim), kw)
            if handled:
                return result
    else:
        raise TypeError(
            f"cat() received an invalid combination of arguments - got "
            f"({type(tensors).__name__}, {type(dim).__name__}), but expected one of:\n"
            f" * (tuple of Tensors tensors, int dim = 0, *, Tensor out = None)"
        )
    if dim is None:
        raise RuntimeError("Please look up dimensions by name, got: name = None.")
    if isinstance(dim, str):
        raise RuntimeError(
            "Invalid name: a valid identifier contains only digits, alphabetical "
            f"characters, and/or underscore and starts with a non-digit. got: {dim!r}."
        )
    if isinstance(dim, bool) or not hasattr(type(dim), "__index__"):
        raise TypeError(
            f"cat() received an invalid combination of arguments - got "
            f"({type(tensors).__name__}, {type(dim).__name__}), but expected one of:\n"
            f" * (tuple of Tensors tensors, int dim = 0, *, Tensor out = None)"
        )
    import operator as _operator
    dim = _operator.index(dim)
    tensors = _seq
    if not tensors:
        raise ValueError("torch.cat(): expected a non-empty list of Tensors")
    for idx, t in enumerate(tensors):
        if not isinstance(t, jt.Var):
            raise TypeError(
                f"expected Tensor as element {idx} in argument 0, but got {type(t).__name__}"
            )
    if out is not None and not isinstance(out, jt.Var):
        raise TypeError(
            f"cat(): argument 'out' must be Tensor, not {type(out).__name__}"
        )
    if not fast_inputs:
        # Even skipped empty inputs and a write-through out= must agree.
        check_tensors = tensors if out is None else [*tensors, out]
        _check_cat_meta_placement(check_tensors)
        jt.core.dispatch_context(check_tensors)
    for idx, t in enumerate(tensors):
        if t.ndim == 0:
            raise RuntimeError(
                f"zero-dimensional tensor (at position {idx}) cannot be concatenated"
            )
    active = [t for t in tensors if not (t.ndim == 1 and int(t.shape[0]) == 0)]
    norm_dim = dim
    if active:
        ref = active[0]
        ref_ndim = ref.ndim
        norm_dim = dim + ref_ndim if dim < 0 else dim
        if norm_dim < 0 or norm_dim >= ref_ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ref_ndim}, {ref_ndim - 1}], but got {dim})"
            )
        ref_shape = tuple(int(s) for s in ref.shape)
        for idx, t in enumerate(tensors):
            if t.ndim == 1 and int(t.shape[0]) == 0:
                continue
            if t.ndim != ref_ndim:
                raise RuntimeError(
                    f"Tensors must have same number of dimensions: got {ref_ndim} and {t.ndim}"
                )
            for ax in range(ref_ndim):
                if ax != norm_dim and int(t.shape[ax]) != ref_shape[ax]:
                    raise RuntimeError(
                        f"Sizes of tensors must match except in dimension {norm_dim}. "
                        f"Expected size {ref_shape[ax]} but got size {int(t.shape[ax])} "
                        f"for tensor number {idx} in the list."
                    )
    nonempty = [t for t in tensors if t.numel() > 0]
    out_dtype = tensors[0].dtype
    for t in tensors[1:]:
        if t.dtype != out_dtype:
            out_dtype = g.promote_types(out_dtype, t.dtype)
    target_dtype_name = _dtype_to_str(out_dtype)
    if len(nonempty) == 0:
        ref = active[0] if active else tensors[0]
        out_shape = list(ref.shape)
        if active:
            out_shape[norm_dim] = _builtins.sum(int(t.shape[norm_dim]) for t in active)
        else:
            out_shape = [0]
        with tensor_frontend(g.Var, like=ref):
            res = g.empty(tuple(out_shape), dtype=out_dtype, device=ref.device)
        return _cat_result(_cat_grad_result(res, tensors), out, tensors)
    if len(nonempty) == 1:
        single = nonempty[0]
        if _jittor_dtype_name(single.dtype) != target_dtype_name:
            res = single.cast(target_dtype_name)
        else:
            res = single.clone()
        return _cat_result(_cat_grad_result(res, tensors), out, tensors)
    fixed = [
        t.cast(target_dtype_name) if _jittor_dtype_name(t.dtype) != target_dtype_name else t
        for t in nonempty
    ]
    out_var = _jt_concat(fixed, norm_dim)
    if _jittor_dtype_name(out_var.dtype) != target_dtype_name:
        out_var = out_var.cast(target_dtype_name)
    return _cat_result(_cat_grad_result(out_var, tensors), out, tensors)


def _cat_grad_result(value, tensors):
    # Native concat may mark a new destination trainable for frozen inputs.
    if isinstance(value, jt.Var) and not value.is_stop_grad() and (
            jt.flags.no_grad or not any(
                isinstance(t, jt.Var) and t.requires_grad for t in tensors)):
        return value.detach()
    return value


def _canonical_concat_unoverridden(tensors):
    from jittor._runtime import dispatch as _d
    if (_d.dispatch_context is not _d._NATIVE_DISPATCH_CONTEXT
            or _d.select_kernel is not _d._NATIVE_SELECT_OWNER
            or _d.try_dispatch is not _d._NATIVE_TRY_DISPATCH_OWNER
            or _d._NATIVE_SELECT is False
            or (_d._NATIVE_SELECT is not None and _d._NATIVE_SELECT is not _d._NATIVE_SELECT_FN)):
        return False
    backend = _d.dispatch_context(tensors).backend
    cands = _d._candidates("tensor.concat", backend)
    cum_cands = _d._candidates("tensor.cat_exclusive_cumprod", backend)
    if cum_cands and (backend == "acl" or any(getattr(t, "ndim", 0) >= 4 and int(t.shape[3]) == 1 for t in tensors)):
        return False
    if backend == "cpu":
        return not cands
    if backend == "cuda":
        if cands:
            return False
        scands = _d._candidates("tensor.concat.strided_inference", "cuda")
        if not scands:
            return True
        if len(scands) != 1:
            return False
        sc = scands[0]
        sfn = sc.implementation
        smod = _loaded_module("jittor.backends.cuda.kernels.misc.concat_cuda")
        orig_strided = getattr(smod, "concat_strided_inference", None) if smod is not None else None
        orig_strided_impl = getattr(orig_strided, "__wrapped__", orig_strided)
        return (
            orig_strided_impl is not None
            and sfn is orig_strided_impl
            and not hasattr(sfn, "__wrapped__")
        )
    if backend == "acl":
        if len(cands) != 1:
            return False
        c = cands[0]
        fn = c.implementation
        acl_mod = _loaded_module("jittor.backends.acl.kernels.tensor")
        orig_concat = getattr(acl_mod, "_ORIG_CONCAT", None) if acl_mod is not None else None
        return (
            orig_concat is not None
            and fn is orig_concat
            and not hasattr(fn, "__wrapped__")
            and c.supports is None
            and c.dtypes is None
            and c.runtime_modes is None
        )
    if backend == "rocm":
        if not cands:
            return True
        if len(cands) != 1:
            return False
        c = cands[0]
        fn = c.implementation
        rocm_mod = _loaded_module("jittor.backends.rocm.kernels")
        orig_rocm = getattr(rocm_mod, "_concat", None) if rocm_mod is not None else None
        return (
            orig_rocm is not None
            and fn is orig_rocm
            and not hasattr(fn, "__wrapped__")
        )
    return False


def _maybe_tag_rotate_half(result, tensors, dim):
    if (
        (dim == -1 or dim == 3)
        and isinstance(tensors, (list, tuple))
        and len(tensors) == 2
        and _canonical_concat_unoverridden(tensors)
    ):
        jt.core._try_tag_rotate_half(result, tensors[0], tensors[1], dim)
    return result


def _cat_result(value, out, tensors=()):
    # ``out=`` may be a view (``flat.narrow(...)``) or require resizing.
    if out is None:
        return value
    if getattr(out, "_is_meta", False) and tuple(out.shape) != tuple(value.shape):
        out.assign(value.cast(out.dtype) if value.dtype != out.dtype else value)
        return out
    from ..core import _write_tensor_out
    return _write_tensor_out(out, value, "cat", inputs=tensors)


def stack(tensors, dim=0, *, axis=None, out=None):
    if axis is not None: dim = axis
    from .interleaved_rope import tag_stack

    if not isinstance(tensors, (list, tuple)):
        raise TypeError(
            f"stack(): argument 'tensors' (position 1) must be tuple of Tensors, "
            f"not {type(tensors).__name__}"
        )
    if isinstance(dim, bool) or not hasattr(type(dim), "__index__"):
        raise TypeError(f"stack(): argument 'dim' must be int, not {type(dim).__name__}")
    import operator as _operator
    dim = _operator.index(dim)
    values = list(tensors)
    if not values:
        raise RuntimeError("stack expects a non-empty TensorList")
    _check_cat_meta_placement(values if out is None else [*values, out])
    is_meta_stack = bool(values) and isinstance(values[0], jt.Var) and getattr(values[0], "_is_meta", False)
    n = len(values)
    if n > 0:
        g = compatibility_owner(jt)
        tensor_type = g.Var
        for _t in values:
            _tp = type(_t)
            if _tp is tensor_type or _tp is jt.Var:
                continue
            from ..cuda.api import _torch_function_override
            _tf = _torch_function_override(_tp)
            if _tf is not None:
                _kw = {}
                if dim != 0:
                    _kw["dim"] = dim
                if out is not None:
                    _kw["out"] = out
                _types = tuple(dict.fromkeys(type(_x) for _x in values))
                return _tf(g.stack, _types, (values,), _kw)
        for idx, _t in enumerate(values):
            if not isinstance(_t, jt.Var):
                raise TypeError(
                    f"expected Tensor as element {idx} in argument 0, but got {type(_t).__name__}"
                )
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("stack", out, inputs=values)
    if (not is_meta_stack and n >= 4 and type(dim) is int and jt.flags.use_cuda and jt.flags.no_grad
            and not jt.flags.amp_reg and isinstance(values[-1], jt.Var)
            and not values[-1].is_finished and values[-1].ndim == 2):
        from jittor.backends.cuda.kernels.nn.ssm_scan_cuda import try_linear_scan_stack
        fused_scan = try_linear_scan_stack(values, dim)
        if fused_scan is not None:
            if out is not None:
                return _write_tensor_out(out, fused_scan, "stack", inputs=values)
            return tag_stack(values, dim, fused_scan)
    if not is_meta_stack and n >= 2:
        first = values[0]
        if isinstance(first, jt.Var) and (
            first.placement_backend == 1
            or (first.placement_backend < 0 and jt.flags.use_cuda)
        ):
            sh = tuple(first.shape)
            dt = first.dtype
            nd = len(sh)
            d = dim + nd + 1 if dim < 0 else dim
            if (0 <= d <= nd and first.numel() > 0
                    and all(isinstance(t, jt.Var) and t.dtype == dt and tuple(t.shape) == sh
                            for t in values)):
                from jittor._runtime.dispatch import backend_op
                res = None
                if (n > 32
                        or all(t._storage_is_contiguous() for t in values)
                        or (n >= 3 and nd == 1 and d == 1)):
                    res = backend_op("cat_n")(values, d, True)
                elif n == 2 and nd <= 3:
                    res = backend_op("cat2")(values[0].unsqueeze(d), values[1].unsqueeze(d), d, False)
                if res is not None:
                    res = _cat_grad_result(res, values)
                    if out is not None:
                        return _write_tensor_out(out, res, "stack", inputs=values)
                    return tag_stack(values, dim, res)
    if 2 <= n <= 64 and type(dim) is int:
        first = values[0]
        if isinstance(first, jt.Var):
            sh = tuple(first.shape)
            dt = first.dtype
            nd = len(sh)
            d = dim + nd + 1 if dim < 0 else dim
            pb = first.placement_backend
            dev_id = first.device_id
            if (0 <= d <= nd and first.numel() > 0
                    and all(isinstance(t, jt.Var) and t.dtype == dt
                            and tuple(t.shape) == sh
                            and t.placement_backend == pb
                            and t.device_id == dev_id
                            for t in values)):
                res = _cat_grad_result(_jt_concat([t.unsqueeze(d) for t in values], d), values)
                if out is not None:
                    return _write_tensor_out(out, res, "stack", inputs=values)
                return tag_stack(values, dim, res)
    res = _jt_stack(values, dim)
    if out is not None:
        return _write_tensor_out(out, res, "stack", inputs=values)
    return tag_stack(values, dim, res)


class FloatTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'float32'


class DoubleTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'float64'


class HalfTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'float16'


class BFloat16Tensor(metaclass=_TypedTensorMeta):
    _jdtype = 'bfloat16'


class LongTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'int64'


class IntTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'int32'


class ShortTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'int16'


class CharTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'int8'


class ByteTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'uint8'


class BoolTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'bool'


class ComplexFloatTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'complex64'


class ComplexDoubleTensor(metaclass=_TypedTensorMeta):
    _jdtype = 'complex128'


_TYPED_TENSOR_CLASSES = {
    'FloatTensor': FloatTensor,
    'DoubleTensor': DoubleTensor,
    'HalfTensor': HalfTensor,
    'BFloat16Tensor': BFloat16Tensor,
    'LongTensor': LongTensor,
    'IntTensor': IntTensor,
    'ShortTensor': ShortTensor,
    'CharTensor': CharTensor,
    'ByteTensor': ByteTensor,
    'BoolTensor': BoolTensor,
    'ComplexFloatTensor': ComplexFloatTensor,
    'ComplexDoubleTensor': ComplexDoubleTensor,
}

def _check_condition(condition, message, exception):
    if isinstance(condition, jt.Var):
        from jittor._runtime import graph_replay, step_capture
        if (step_capture.tracing() or bool(graph_replay._TRACING[0])) and _is_constant_shape_graph(condition):
            # The preceding eager warm-up with the exact same shape signature
            # already evaluated and passed this static shape assertion; skipping
            # the redundant host readback preserves single-graph CUDA capture.
            return
    if not _check_to_pybool(condition):
        text = message() if callable(message) else message
        raise exception(text if text is not None else "Expected cond to be True, but got False")

def _check(condition, message=None):
    return _check_condition(condition, message, RuntimeError)


def _check_index(condition, message=None):
    return _check_condition(condition, message, IndexError)


def _check_value(condition, message=None):
    return _check_condition(condition, message, ValueError)


def _check_type(condition, message=None):
    return _check_condition(condition, message, TypeError)


def _check_not_implemented(condition, message=None):
    return _check_condition(condition, message, NotImplementedError)


def _check_tensor_all(condition, message=None):
    return _check_condition(condition, message, RuntimeError)


def _check_with(error_type, condition, message=None):
    # torch._check_with(error_type, cond, msg_callable): raise the selected
    # exception type when cond is false. transformers' torch_compilable_check
    # uses it for model-level shape assertions (e.g. Mask2Former).
    return _check_condition(condition, message, error_type)


def _is_constant_shape_graph(var):
    """True iff `var` is built purely from constant/index ops with no dependency
    on external runtime tensor values (e.g. static shape checks)."""
    seen = set()
    stack = [var]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        if len(seen) > 32:
            return False
        if cur.is_finished:
            return False
        prod = cur._producer_name()
        if prod in ("array", "index"):
            continue
        if prod not in ("unary", "binary", "reduce", "broadcast_to",
                        "getitem", "reshape", "contiguous"):
            return False
        for inp in cur._inputs():
            stack.append(inp)
    return True


def _check_tensor_all_with(error_type, condition, message=None):
    return _check_condition(condition, message, error_type)


def _check_is_size(i, message=None, **kwargs):
    return _check(int(i) >= 0, message)


def _assert_async(t, *args, **kwargs):
    return _check(_check_to_pybool(t), "torch._assert_async failed")


_ASSERT_FAST = None


def _init_assert_fast(overrides):
    global _ASSERT_FAST
    from ..cuda import api as _cuda_api
    if overrides.has_torch_function is _cuda_api._has_torch_function:
        _ASSERT_FAST = (
            overrides,
            _cuda_api._has_torch_function,
            _cuda_api,
            _cuda_api._torch_function_override,
        )


def _assert(condition, message):
    if condition is True or condition is False:
        fast = _ASSERT_FAST
        if (fast is not None
                and fast[0].has_torch_function is fast[1]
                and fast[2]._torch_function_override is fast[3]):
            if not condition:
                raise AssertionError(message)
            return
    target = get_install_context(jt).target_namespace
    overrides = target.overrides
    if _ASSERT_FAST is None:
        _init_assert_fast(overrides)
    if type(condition) is not target.Tensor and overrides.has_torch_function((condition,)):
        return overrides.handle_torch_function(_assert, (condition,), condition, message)
    if not condition:
        raise AssertionError(message)


def install(ctx):
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    _DTYPE_OBJS = ctx.state["dtypes"]
    # jt.grad's C-binding only accepts a *plain* list of targets, so passing the
    # torch-style parameters() iterator/_ParamList (a list subclass) or a single
    # Var raises a cryptic "Wrong inputs arguments". Coerce to a plain list (and
    # accept a lone Var, like torch.autograd.grad). Internal jittor callers pass a
    # plain list -> passthrough, so this never changes their behavior.
    g.grad = _grad_compat

    # torch.no_grad / enable_grad work as bare decorator (@torch.no_grad),
    # called decorator (@torch.no_grad()), and context manager.
    g.no_grad = no_grad
    g.enable_grad = enable_grad
    g.inference_mode = inference_mode

    Var = ctx.state["Var"]
    from ...frontend import frontend_factory
    g.index_select = _index_select
    Var.index_select = _tensor_index_select
    g.select = _select
    Var.select = _select
    g._as_tensor_fullprec = _as_tensor_fullprec
    # torch.Tensor is both (a) the isinstance target and (b) a legacy constructor:
    # torch.Tensor(d0, d1, ...) makes an UNINITIALISED tensor of that shape (DETR's
    # _init_layers: torch.Tensor(num_levels, embed_dims)), while torch.Tensor(data)
    # builds from data. A metaclass gives us both without breaking isinstance(x, Var).
    g.Tensor = Var
    # torch's typed tensor classes (FloatTensor/LongTensor/...). jittor is dtype-typed
    # at the data level (no tensor subclasses), but we must NOT just alias them all to
    # Var: that makes isinstance(any_var, torch.LongTensor) always True, so libraries
    # that detect integer tensors via isinstance break with silent-wrong results
    # (e.g. diffusers EulerDiscreteScheduler.step rejects every float timestep with
    # "Passing integer indices ... is not supported"). Instead give each a metaclass
    # whose isinstance check matches the Var's actual dtype, and whose construction
    # casts to that dtype (torch.FloatTensor(2,3) / torch.LongTensor([1,2])).
    for name, tensor_class in _TYPED_TENSOR_CLASSES.items():
        setattr(g, name, tensor_class)


    g.tensor = tensor

    g._foreach_zero_ = foreach_zero_
    from ...foreach import FOREACH_OPS
    for _fe_name, _fe_fn in FOREACH_OPS.items():
        setattr(g, _fe_name, _fe_fn)
    register_api_bindings(
        g, "torch", tuple(FOREACH_OPS.keys()), Fidelity.APPROXIMATE,
        "Batched Python loop over tensor list matching Torch _foreach_* semantics; "
        "fused multi-tensor launch kernels are not provided.",
    )

    g.as_tensor = as_tensor
    g.asarray = asarray

    g.from_numpy = from_numpy

    g.frombuffer = frombuffer
    g.from_file = from_file

    Size = _TorchSize
    g.Size = Size

    g.broadcast_shapes = broadcast_shapes

    g.corrcoef = corrcoef

    # Keep the Torch spelling over the native independent generator owner.
    g.Generator = Generator

    # numeric / misc top-level constants and small types
    import math as _math
    g.inf = _math.inf
    g.nan = _math.nan
    g.pi = _math.pi
    g.e = _math.e
    g.strided = _STRIDED_LAYOUT
    g.sparse_coo = _SPARSE_COO_LAYOUT
    g.sparse_csr = _SPARSE_CSR_LAYOUT
    g.sparse_csc = _SPARSE_CSC_LAYOUT
    g.sparse_bsr = _SPARSE_BSR_LAYOUT
    g.sparse_bsc = _SPARSE_BSC_LAYOUT
    g.jagged = _JAGGED_LAYOUT
    g.contiguous_format = g.legacy_contiguous_format = CONTIGUOUS_FORMAT
    g.preserve_format = PRESERVE_FORMAT
    g.channels_last = CHANNELS_LAST
    g.channels_last_3d = CHANNELS_LAST_3D
    g.layout = layout
    g.memory_format = memory_format

    import types as _types_nested
    nested_mod = _types_nested.ModuleType("torch.nested")
    nested_mod.__path__ = []
    nested_mod.as_nested_tensor = as_nested_tensor
    nested_mod.nested_tensor = nested_tensor
    nested_mod.nested_tensor_from_jagged = nested_tensor_from_jagged
    g.nested = nested_mod
    _modules["torch.nested"] = nested_mod
    nested_internal_mod = _types_nested.ModuleType("torch.nested._internal")
    nested_internal_mod.__path__ = []
    nested_tensor_mod = _types_nested.ModuleType("torch.nested._internal.nested_tensor")
    nested_tensor_mod.NestedTensor = _NestedTensor
    nested_internal_mod.nested_tensor = nested_tensor_mod
    nested_mod._internal = nested_internal_mod
    _modules["torch.nested._internal"] = nested_internal_mod
    _modules["torch.nested._internal.nested_tensor"] = nested_tensor_mod

    # torch._check family: assertion helpers used by dynamo / TorchScript-friendly
    # code (e.g. vLLM's sampler does `torch._check(x.shape[0] >= 1)`). The message
    # may be a zero-arg callable that torch invokes lazily only on failure. The
    # condition is usually a python bool but can be a bool tensor (_check_tensor_all).
    g._check = _check
    g._check_is_size = _check_is_size
    g._check_index = _check_index
    g._check_value = _check_value
    g._check_type = _check_type
    g._check_not_implemented = _check_not_implemented
    g._check_tensor_all = _check_tensor_all
    g._check_with = _check_with
    g._check_tensor_all_with = _check_tensor_all_with
    global _ASSERT_FAST
    _ASSERT_FAST = None
    g._assert = _assert
    from ...fx.node import _side_effectful_functions
    _side_effectful_functions.update((_assert, _assert_async))
    g._assert_async = _assert_async
    register_api_bindings(g, "torch", ("_assert",), Fidelity.APPROXIMATE,
                          "Eager scalar assertions and TorchFunction dispatch")

    # torch.cat: tolerate empty tensors (skip zero-numel inputs) like torch,
    # accept `dim=`/`out=`. jittor's concat trips on an empty leading tensor.
    g.cat = cat
    g.concat = cat
    g.concatenate = cat

    # torch.stack accepts a numpy-style `axis=` alias for `dim=` (and `out=`); jittor's
    # jt.stack is `stack(x, dim=0)` only, so trl's PPO advantage stacking
    # `torch.stack(advantages_reversed[::-1], axis=1)` dies on the unexpected kwarg.
    g.stack = stack

    # Wrap tensor constructors to tolerate torch's device=/requires_grad=/
    # layout=/pin_memory= kwargs and torch dtype objects. jittor's versions
    # don't accept device=, which torch code passes everywhere.
    _wrap_constructors(g)
    _install_random_and_linspace(g)

    _install_reductions(g)

    register_api_bindings(g, 'torch',
        ('Generator', 'Size', 'Tensor', 'as_tensor', 'broadcast_shapes', 'cat', 'channels_last', 'channels_last_3d', 'concat', 'concatenate', 'contiguous_format', 'corrcoef', 'e', 'enable_grad', 'from_numpy', 'frombuffer', 'grad', 'index_select', 'inf', 'inference_mode', 'jagged', 'layout', 'legacy_contiguous_format', 'memory_format', 'nan', 'nested', 'no_grad', 'pi', 'preserve_format', 'select', 'sparse_bsc', 'sparse_bsr', 'sparse_coo', 'sparse_csc', 'sparse_csr', 'stack', 'strided', 'tensor') + tuple(_TYPED_TENSOR_CLASSES.keys()),
        Fidelity.APPROXIMATE, 'Native tensor allocation and conversion with Torch dtype, device, and frontend policies; supported argument and backend subsets apply')

from .shape_api import (
    _SHAPE_REDUCTION_APIS,
    _shape_relu,
    _shape_relu_,
    _shape_absolute,
    _shape_absolute_,
    _shape_resize_,
    _shape_dim_order,
    _shape_eq,
    _shape_ne,
    _shape_gt,
    _shape_ge,
    _shape_lt,
    _shape_le,
    _shape_neg,
    _shape_reciprocal,
    _shape_expm1,
    _shape_log1p,
    _shape_square,
    _shape_square_,
    _shape_clamp_min,
    _shape_clamp_max,
    _shape_bmm,
    _shape_mm,
    _shape_mv,
    _shape_fliplr,
    _shape_flipud,
    _shape_diff,
    _shape_trapz,
    _shape_trapezoid,
    _shape_fmod,
    _shape_remainder,
    _shape_softplus,

    _bitcast,
    _dtype_itemsize_name,
    _index_add_inplace,
    _index_fill_inplace,
    _scatter_inplace,
    _scatter_add_inplace,
    _scatter_reduce_inplace,
    _norm_reduce_kw,
    reshape as _torch_func_reshape,
    _torch_reshape,
    _torch_permute,
    _torch_transpose,
    _torch_transpose_,
    _unbind_bindings,
    _torch_t,
    _torch_t_,
    _torch_squeeze_,
    _torch_unsqueeze_,
    _torch_view,
    _torch_view_base,
    _torch_size,
    _torch_sum,
    _torch_mean,
    _torch_var_sum,
)
from types import MappingProxyType

_DENSE_TYPE = None


def install_methods(ctx):
    global _DENSE_TYPE
    _DENSE_TYPE = ctx.state["Var"]
    g = ctx.jittor_module
    Var = ctx.state["Var"]
    _DTYPE_OBJS = ctx.state["dtypes"]
    _install_tensor_methods(g, Var, _DTYPE_OBJS)
    from ...amp import _autocast_state
    from .method_api import _BINARY_APIS, _FAST_BINARY_OPERATORS
    if jt.compiler.has_rocm:
        from jittor.backends.rocm.kernels.rope import bind_eager
        bind_eager(Var)
    g.cat = g.concat = g.concatenate = jt.core._compat_eager_arithmetic(
        Var, tuple(_BINARY_APIS[name] for name in _FAST_BINARY_OPERATORS[:6]),
        _autocast_state.order, cat)
    from ..numerical.batch43 import install_bool_operator_guards; install_bool_operator_guards(Var)
    # torch's Tensor.size() returns a torch.Size (tuple subclass) when called with
    # no arg, and an int for size(dim); jittor's native size() returns a NanoVector,
    # which breaks torch idioms like `(n,) + data.size()[1:]` (mmdet's unmap()).
    _Size = getattr(g, "Size", tuple)
    Var.size = _torch_size
    Var.permute = g.permute = _torch_permute
    Var.transpose = g.transpose = _torch_transpose
    Var.transpose_ = _torch_transpose_
    Var.t = g.t = _torch_t
    Var.t_ = _torch_t_
    Var.squeeze_ = _torch_squeeze_
    Var.unsqueeze_ = _torch_unsqueeze_
    from .subclass_support import _NamedTensorProperty
    Var._base = _NamedTensorProperty(_torch_view_base, name="_base")
    g.unbind, Var.unbind = _unbind_bindings(g, Var)
    ctx.state["default_tensor_unbind"] = Var.unbind
    register_api_bindings(g, "torch", ("unbind",), Fidelity.APPROXIMATE,
                          "Return indexed storage views with a removed axis.")
    register_api_bindings(Var, "torch.Tensor", ("unbind",), Fidelity.APPROXIMATE,
                          "Return indexed storage views with a removed axis.")

    # jittor's core reshape/view reject a torch.Size (a tuple SUBCLASS) -> normalize
    # a single Size/tuple-subclass arg to a plain tuple so `x.reshape(other.size())`
    # / `x.view(t.size())` works (mmdet queryinst). Only intervene for that case to
    # keep the (very hot) reshape path otherwise untouched.
    _orig_reshape = Var.reshape
    _np_view_of = None
    g.reshape = _torch_func_reshape
    Var.reshape = _torch_reshape
    Var.view = _torch_view
    register_api_bindings(
        g, "torch", ("reshape",), Fidelity.APPROXIMATE,
        "Reshape tensor with Torch keyword validation and view-or-copy semantics.",
    )
    # The native view builds what jittor's own reshape does, so only while
    # that is what `_torch_reshape` would delegate to.
    from . import shape_api as _shape_api
    from jittor._core import var as _native_var
    _shape_api._TENSOR_TYPE = Var
    _shape_api._SIZE_CLS = _Size
    _shape_api._FAST_VIEW = (getattr(jt.core, "_fast_view", None)
                             if _orig_reshape is _native_var.reshape else None)
    _shape_api._FAST_STORAGE_TRANSPOSE = getattr(jt.core, "_fast_storage_transpose", None)
    _shape_api._FAST_STORAGE_PERMUTE = getattr(jt.core, "_fast_storage_permute", None)
    if _orig_reshape is _native_var.reshape:
        # Torch first tries a genuine strided view; the wrapper below copies
        # only when the native view explicitly rejects this target shape.
        _orig_reshape = _native_var.view

    # Keep the existing Torch-facing promotion for narrow integer sums
    # (yolox/rtmdet SimOTA assigners do mask.sum() on a uint8 match matrix).
    # Native CUDA reductions now support these dtypes directly, but exposing the
    # narrow native output here would change the compatibility-layer dtype policy.
    # torch reductions accept a *tuple* of dims (e.g. loss.mean(dim=(1, 2)) in
    # yolact_head, x.sum(dim=(2, 3))). jittor splits these into a scalar overload
    # (kwarg `dim`, single int) and a tuple overload (kwarg `dims`); passing a tuple
    # under `dim` raises "Not a valid keyword: dim". Normalize: route a tuple/list of
    # dims to `dims`, a scalar to `dim`, accepting it via `axis`, `dim`, or as the
    # first positional arg (torch also allows axis as a dim alias).


    _orig_var_sum = _shape_api._NATIVE_SUM = Var.sum
    _native_reductions = {}
    _orig_module_sum = getattr(g, "sum", None)
    Var.sum = _torch_var_sum
    if _orig_module_sum is not None:
        g.sum = _torch_sum
    # The plain-reduction normalization below covers the Tensor methods; the
    # module-level mean kept the native function, so torch.mean(x, dim=[...])
    # (torchmetrics SCC) failed on the list spelling.
    _orig_module_mean = getattr(g, "mean", None)
    if _orig_module_mean is not None:
        g.mean = _torch_mean
    # Full dim/dims/keepdim normalization for the plain reductions that map onto
    # jittor's scalar-`dim` / tuple-`dims` overload pair (mean/prod/any/all). mmdet
    # exercises tuple dims here, e.g. yolact_head's loss.mean(dim=(1, 2)).
    for _rn in ("mean", "prod"):
        _ro = getattr(Var, _rn, None)
        if _ro is not None:
            _native_reductions[_rn] = _ro
            setattr(Var, _rn, _SHAPE_REDUCTION_APIS[_rn])
    # any/all share the module-level Torch argument contract. The native owner
    # accepts tuple dimensions and keepdims directly; the adapter also preserves
    # Torch's empty-axis and uint8-result conventions.
    for _rn in ("any", "all"):
        _ro = getattr(Var, _rn, None)
        if _ro is not None:
            _native_reductions[_rn] = _ro
            setattr(Var, _rn, _SHAPE_REDUCTION_APIS[_rn])
    # max/min/argmax/argmin/amax/amin/cumsum/norm/std/var are already wrapped above
    # with custom torch-return semantics (value+index tuples, etc.); only translate
    # torch's `axis` alias for them so we don't disturb that handling.
    for _rn in ("max", "min", "argmax", "argmin", "amax", "amin", "cumsum",
                "norm", "std", "var"):
        _ro = getattr(Var, _rn, None)
        if _ro is not None:
            _native_reductions[_rn] = _ro
            if not getattr(_ro, "_torch_accepts_axis", False):
                setattr(Var, _rn, _SHAPE_REDUCTION_APIS[_rn])

    # ---- Tensor methods used by mmdetection + cheap torch-standard completeness ----
    # (.relu 86x, .eq 11x, .gt 12x, .diff, .fliplr are exercised by mmdet; the rest
    #  are one-line torch standards added to reduce downstream surprises.)
    if not hasattr(Var, "relu"):        Var.relu = _shape_relu
    Var.relu_ = _shape_relu_
    if not hasattr(Var, "absolute"):    Var.absolute = _shape_absolute
    if not hasattr(Var, "absolute_"):   Var.absolute_ = _shape_absolute_
    if not hasattr(Var, "resize_"):     Var.resize_ = _shape_resize_
    if not hasattr(Var, "dim_order"):   Var.dim_order = _shape_dim_order
    if not hasattr(Var, "eq"):          Var.eq = _shape_eq
    if not hasattr(Var, "ne"):          Var.ne = _shape_ne
    if not hasattr(Var, "gt"):          Var.gt = _shape_gt
    if not hasattr(Var, "ge"):          Var.ge = _shape_ge
    if not hasattr(Var, "lt"):          Var.lt = _shape_lt
    if not hasattr(Var, "le"):          Var.le = _shape_le
    if not hasattr(Var, "neg"):         Var.neg = _shape_neg
    if not hasattr(Var, "reciprocal"):  Var.reciprocal = _shape_reciprocal
    if not hasattr(Var, "expm1"):       Var.expm1 = _shape_expm1
    # Keep Torch integer promotion on the frontend Tensor only.
    Var.log1p = _shape_log1p
    if not hasattr(Var, "square"):      Var.square = _shape_square
    if not hasattr(Var, "square_"):     Var.square_ = _shape_square_
    if not hasattr(Var, "clamp_min"):   Var.clamp_min = _shape_clamp_min
    if not hasattr(Var, "clamp_max"):   Var.clamp_max = _shape_clamp_max
    _orig_index_add_inplace = getattr(Var, "index_add_", None)
    if _orig_index_add_inplace is not None and not getattr(_orig_index_add_inplace, "_torch_returns_self", False):
        _index_add_inplace._torch_returns_self = True
        Var.index_add_ = _index_add_inplace
    _orig_index_fill_inplace = getattr(Var, "index_fill_", None)
    if _orig_index_fill_inplace is not None and not getattr(_orig_index_fill_inplace, "_torch_returns_self", False):
        _index_fill_inplace._torch_returns_self = True
        Var.index_fill_ = _index_fill_inplace
    _orig_scatter_inplace = getattr(Var, "scatter_", None)
    if _orig_scatter_inplace is not None and not getattr(_orig_scatter_inplace, "_torch_returns_self", False):
        _scatter_inplace._torch_returns_self = True
        Var.scatter_ = _scatter_inplace
    _orig_scatter_add_inplace = getattr(Var, "scatter_add_", None)
    if _orig_scatter_add_inplace is not None and not getattr(_orig_scatter_add_inplace, "_torch_returns_self", False):
        _scatter_add_inplace._torch_returns_self = True
        Var.scatter_add_ = _scatter_add_inplace
    _orig_scatter_reduce_inplace = getattr(Var, "scatter_reduce_", None)
    if _orig_scatter_reduce_inplace is not None and not getattr(_orig_scatter_reduce_inplace, "_torch_returns_self", False):
        _scatter_reduce_inplace._torch_returns_self = True
        Var.scatter_reduce_ = _scatter_reduce_inplace
    if not hasattr(Var, "bmm"):         Var.bmm = _shape_bmm
    if not hasattr(Var, "mm"):          Var.mm = _shape_mm
    if not hasattr(Var, "mv"):          Var.mv = _shape_mv
    if not hasattr(Var, "fliplr"):      Var.fliplr = _shape_fliplr
    if not hasattr(Var, "flipud"):      Var.flipud = _shape_flipud
    if not hasattr(Var, "diff"):
        Var.diff = _shape_diff
    if not hasattr(Var, "trapz"):
        Var.trapz = _shape_trapz
    if not hasattr(Var, "trapezoid"):
        Var.trapezoid = _shape_trapezoid
    if not hasattr(Var, "fmod"):        # truncated remainder, sign of dividend
        Var.fmod = _shape_fmod
    if not hasattr(Var, "remainder"):   # floored remainder, sign of divisor
        Var.remainder = _shape_remainder
    if not hasattr(Var, "softplus"):    Var.softplus = _shape_softplus

    ctx.state["tensor_shape_api"] = MappingProxyType({
        "reductions": MappingProxyType(_native_reductions),
        '_Size': locals().get('_Size'),
        '_orig_index_add_inplace': locals().get('_orig_index_add_inplace'),
        '_orig_module_sum': locals().get('_orig_module_sum'),
        '_orig_module_mean': locals().get('_orig_module_mean'),
        '_orig_reshape': locals().get('_orig_reshape'),
        '_orig_var_sum': locals().get('_orig_var_sum'),
    })

    register_api_bindings(Var, 'torch.Tensor',
        ('absolute', 'absolute_', 'bmm', 'clamp_max', 'clamp_min', 'diff', 'dim_order', 'eq', 'expm1', 'fliplr', 'flipud', 'fmod', 'ge', 'gt', 'index_add_', 'index_fill_', 'le', 'log1p', 'lt', 'mm', 'mv', 'ne', 'neg', 'reciprocal', 'relu', 'relu_', 'remainder', 'reshape', 'resize_', 'scatter_', 'scatter_add_', 'scatter_reduce_', 'size', 'softplus', 'square', 'square_', 'sum', 'trapezoid', 'trapz', 'view') + tuple(_SHAPE_REDUCTION_APIS.keys()),
        Fidelity.APPROXIMATE, 'Tensor operations share the native Var/Op graph and explicit frontend state; unsupported layouts, device capabilities, and retained compatibility approximations remain restricted')
