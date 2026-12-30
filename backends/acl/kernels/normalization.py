"""ACL normalization and grouped serving implementations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections import OrderedDict
import math
import threading
from numbers import Real
import jittor as jt
from .ops.norms_op import (
    BatchNormACL,
    GroupNormACL,
    RmsNormACL,
    LayerNormACL,
    GroupedAddRmsNormACL,
    GroupedBFloat16RmsNormACL,
    GroupedDualBFloat16RmsNormACL,
    AddRmsNormTrainingACL,
    AddLayerNormACL,
)
from .ops.rope_op import ExpandRotaryCacheACL, GroupedQKRmsNormRotaryACL
from .tensor import embedding_acl
from ._soc import soc_name, supports_bfloat16
from .ops.vector_norm_op import VectorNormACL


def vector_norm_supported(x, ord=2, dim=None, keepdim=False):
    # The SDK avoids half intermediate square overflow/underflow. Keep the
    # measured last-axis scope; production timing did not establish a speedup,
    # and the multi-axis GRN candidate slowed the full model.
    from numbers import Integral
    if isinstance(dim, (tuple, list)):
        if len(dim) != 1:
            return False
        dim = dim[0]
    return (bool(jt.flags.no_grad) and soc_name().startswith("Ascend310P")
            and isinstance(x, jt.Var) and x.ndim > 0
            and all(int(size) > 0 for size in x.shape)
            and ord == 2 and isinstance(keepdim, bool)
            and isinstance(dim, Integral) and not isinstance(dim, bool)
            and dim in (-1, x.ndim - 1)
            and _jittor_dtype_name(x.dtype) in ("float16", "float32"))


def vector_norm_acl(x, ord=2, dim=None, keepdim=False):
    return VectorNormACL()(x.contiguous(), keepdim)


_ORIG_LAYER_NORM_ACL = (
    LayerNormACL
    if isinstance(LayerNormACL, type)
    and getattr(LayerNormACL, "__module__", "").endswith(".norms_op")
    else None
)
_LAYER_NORM_FAST = getattr(_ORIG_LAYER_NORM_ACL, "_fast_call", None)

_ORIG_RMS_NORM_ACL = (
    RmsNormACL
    if isinstance(RmsNormACL, type)
    and getattr(RmsNormACL, "__module__", "").endswith(".norms_op")
    else None
)
_RMS_NORM_FAST = getattr(_ORIG_RMS_NORM_ACL, "_fast_call", None)


_AFFINE_UNIT_CACHE = {}


def _cached_affine_unit(x, norm_shape):
    dt = _jittor_dtype_name(x.dtype)
    pb = int(getattr(x, "placement_backend", 0))
    dev_id = int(getattr(x, "device_id", -1))
    from jittor._core.var import device_scope_like
    if dev_id < 0 or getattr(jt.flags, "keep_graph", 0) == 2:
        with device_scope_like(x), jt.no_grad():
            ones = jt.ones(norm_shape, dtype=dt).stop_grad()
            zeros = jt.zeros(norm_shape, dtype=dt).stop_grad()
        return ones, zeros
    key = (norm_shape, dt, pb, dev_id)
    pair = _AFFINE_UNIT_CACHE.get(key)
    if pair is not None:
        return pair
    with jt.runtime.scope(device_id=dev_id, keep_graph=0), jt.no_grad():
        ones = jt.ones(norm_shape, dtype=dt).stop_grad()
        zeros = jt.zeros(norm_shape, dtype=dt).stop_grad()
    if len(_AFFINE_UNIT_CACHE) >= 32:
        _AFFINE_UNIT_CACHE.clear()
    _AFFINE_UNIT_CACHE[key] = (ones, zeros)
    return ones, zeros


def layer_norm_acl(x, normalized_shape, weight, bias, eps, *, allow_bfloat16=False):
    w_is_var = isinstance(weight, jt.Var)
    b_is_var = isinstance(bias, jt.Var)
    if not w_is_var or not b_is_var:
        w_default = (not w_is_var) and type(weight) in (type(None), int, float) and (weight is None or weight == 1)
        b_default = (not b_is_var) and type(bias) in (type(None), int, float) and (bias is None or bias == 0)
        if (
            isinstance(x, jt.Var)
            and isinstance(getattr(x, "placement_backend", None), int)
            and (w_is_var or w_default)
            and (b_is_var or b_default)
            and x.numel() > 0
        ):
            dt = _jittor_dtype_name(x.dtype)
            ok_dts = ("float32", "float16", "bfloat16") if supports_bfloat16() else ("float32", "float16")
            if dt not in ok_dts:
                return None
            norm_shape = (normalized_shape,) if type(normalized_shape) is int else tuple(int(d) for d in normalized_shape)
            if (
                not norm_shape
                or any(d <= 0 for d in norm_shape)
                or len(norm_shape) > x.ndim
                or tuple(int(s) for s in x.shape[-len(norm_shape):]) != norm_shape
            ):
                return None
            if w_is_var and (_jittor_dtype_name(weight.dtype) != dt or tuple(weight.shape) != norm_shape):
                return None
            if b_is_var and (_jittor_dtype_name(bias.dtype) != dt or tuple(bias.shape) != norm_shape):
                return None
            ones, zeros = _cached_affine_unit(x, norm_shape)
            if not w_is_var:
                weight = ones
            if not b_is_var:
                bias = zeros
        else:
            return None
    # AMP can promote the activation before the affine tensors. The mapped
    # ACL operator requires a common dtype. Cast operands without changing
    # the stored parameters or detaching their gradient paths.
    if _jittor_dtype_name(x.dtype) == "float32":
        if _jittor_dtype_name(weight.dtype) in ("float16", "bfloat16"):
            weight = weight.float32()
        if _jittor_dtype_name(bias.dtype) in ("float16", "bfloat16"):
            bias = bias.float32()
    if LayerNormACL is _ORIG_LAYER_NORM_ACL:
        fused = _try_fused_add_layer_norm_acl(x, normalized_shape, weight, bias, eps)
        if fused is not None:
            return fused
    if LayerNormACL is _ORIG_LAYER_NORM_ACL and _LAYER_NORM_FAST is not None:
        return _LAYER_NORM_FAST(x, normalized_shape, weight, bias, eps)
    return LayerNormACL(normalized_shape, eps, True)(x, weight, bias)


def _unit_weight(weight):
    unit = weight.__dict__.get("_torch_acl_rms_norm_unit_weight")
    if unit is None or tuple(unit.shape) != tuple(weight.shape):
        unit = jt.ones(weight.shape, dtype="bfloat16")
        unit.stop_grad()
        weight.__dict__["_torch_acl_rms_norm_unit_weight"] = unit
    return unit


def _batch_norm_eval_cuda_acl(x, weight, bias, running_mean, running_var, eps):
    # aclnnBatchNorm forwards x/weight/bias's own dtype (BatchNormACL passes
    # [x.dtype] * 3 through, unconditionally); float16 was verified correct
    # against a CPU reference, both with the running stats also float16 (a
    # plain module.to(dtype=float16) casts everything, including buffers --
    # ResNet-50 inference in this project's own fp16 benchmark does exactly
    # that) and with them left float32 (the mixed-precision convention some
    # training setups use instead). Restricting to float32-only forced every
    # float16 inference call through the generic decomposition instead of
    # this fused kernel.
    values = (x, weight, bias, running_mean, running_var)
    norm_dtypes = ("float32", "float16", "bfloat16") if supports_bfloat16() else ("float32", "float16")
    if (
        all((isinstance(value, jt.Var) for value in values))
        and (_jittor_dtype_name(x.dtype) in norm_dtypes)
        and (_jittor_dtype_name(weight.dtype) == _jittor_dtype_name(x.dtype))
        and (_jittor_dtype_name(bias.dtype) == _jittor_dtype_name(x.dtype))
        and (_jittor_dtype_name(running_mean.dtype) in ("float32", _jittor_dtype_name(x.dtype)))
        and (_jittor_dtype_name(running_var.dtype) in ("float32", _jittor_dtype_name(x.dtype)))
        and isinstance(eps, Real)
    ):
        shape = tuple((int(size) for size in x.shape))
        epsilon = float(eps)
        if (
            len(shape) == 4
            and all((size > 0 for size in shape))
            and all((tuple(value.shape) == (shape[1],) for value in values[1:]))
            and math.isfinite(epsilon)
            and (epsilon > 0.0)
        ):
            return BatchNormACL(epsilon)(x, weight, bias, running_mean, running_var)
    return None


_BN_DUMMY_STATS_CACHE = {}
_BN_DUMMY_STATS_CACHE_LIMIT = 256


def _constant_device(x):
    """A constant created inside a capture must stay in that capture."""
    from jittor._runtime import step_capture
    device = int(getattr(x, "device_id", -1))
    if (device < 0 or getattr(jt.flags, "keep_graph", 0) == 2
            or step_capture.active() or getattr(getattr(jt, "core", None), "graph_capture_active", lambda: False)()):
        return None
    return device


def _cached_bn_dummy_stats(x, channels, stat_dt):
    from jittor._core.var import device_scope_like
    dev_id = _constant_device(x)
    if dev_id is None:
        with device_scope_like(x), jt.no_grad():
            return (
                jt.zeros((channels,), dtype=stat_dt).stop_grad(),
                jt.ones((channels,), dtype=stat_dt).stop_grad(),
            )
    key = (dev_id, int(channels), stat_dt)
    cached = _BN_DUMMY_STATS_CACHE.get(key)
    if cached is not None:
        z, o = cached
        if (z.location() == "device" and int(z.device_id) == dev_id
                and o.location() == "device" and int(o.device_id) == dev_id):
            return z, o
    if len(_BN_DUMMY_STATS_CACHE) >= _BN_DUMMY_STATS_CACHE_LIMIT:
        _BN_DUMMY_STATS_CACHE.clear()
    with jt.runtime.scope(device_id=dev_id, keep_graph=0), jt.no_grad():
        zeros = jt.zeros((channels,), dtype=stat_dt).stop_grad()
        ones = jt.ones((channels,), dtype=stat_dt).stop_grad()
        zeros.sync(False, False)
        ones.sync(False, False)
    _BN_DUMMY_STATS_CACHE[key] = (zeros, ones)
    return zeros, ones


def _batch_norm_training_statistics_acl(x, weight, bias, eps):
    """Native ``aclnnBatchNorm`` training path returning ``(y, mean, biased_var)``."""
    if not (isinstance(x, jt.Var) and isinstance(eps, Real)):
        return None
    norm_dtypes = ("float32", "float16", "bfloat16") if supports_bfloat16() else ("float32", "float16")
    x_dt = _jittor_dtype_name(x.dtype)
    if x_dt not in norm_dtypes:
        return None
    epsilon = float(eps)
    if not (math.isfinite(epsilon) and epsilon > 0.0):
        return None
    shape = tuple(int(size) for size in x.shape)
    ndim = len(shape)
    if ndim not in (2, 3, 4, 5) or any(size <= 0 for size in shape):
        return None
    channels = shape[1]
    batch_spatial = shape[0]
    for size in shape[2:]:
        batch_spatial *= size
    if batch_spatial <= 1:
        return None
    allowed_stat_dtypes = ("float32", x_dt)
    if isinstance(weight, jt.Var):
        if tuple(weight.shape) != (channels,):
            return None
        w_dt = _jittor_dtype_name(weight.dtype)
        if w_dt not in allowed_stat_dtypes:
            return None
    elif isinstance(weight, Real):
        w_dt = None
    else:
        return None
    if isinstance(bias, jt.Var):
        if tuple(bias.shape) != (channels,):
            return None
        b_dt = _jittor_dtype_name(bias.dtype)
        if b_dt not in allowed_stat_dtypes:
            return None
    elif isinstance(bias, Real):
        b_dt = None
    else:
        return None
    if w_dt is not None and b_dt is not None and w_dt != b_dt:
        return None
    stat_dt = w_dt or b_dt or x_dt
    if not isinstance(weight, jt.Var) or not isinstance(bias, jt.Var):
        from jittor._core.var import device_scope_like
        with device_scope_like(x), jt.no_grad():
            w_var = weight if isinstance(weight, jt.Var) else jt.full((channels,), float(weight), dtype=stat_dt).stop_grad()
            b_var = bias if isinstance(bias, jt.Var) else jt.full((channels,), float(bias), dtype=stat_dt).stop_grad()
    else:
        w_var, b_var = weight, bias
    running_mean, running_var = _cached_bn_dummy_stats(x, channels, stat_dt)
    if ndim == 2:
        x_in = x.reshape((shape[0], channels, 1, 1))
    elif ndim == 3:
        x_in = x.reshape((shape[0], channels, shape[2], 1))
    else:
        x_in = x
    y, save_mean, save_var = BatchNormACL(
        epsilon, momentum=0.0, is_train=True, return_stats=True
    )(x_in, w_var, b_var, running_mean, running_var)
    if ndim in (2, 3):
        y = y.reshape(shape)
    return y, save_mean, save_var


def _batch_norm_training_acl(x, weight, bias, eps):
    out = _batch_norm_training_statistics_acl(x, weight, bias, eps)
    return None if out is None else out[0]


_batch_norm_training_acl._statistics_kernel = _batch_norm_training_statistics_acl


def _group_norm_cuda_acl(x, num_groups, weight, bias, eps):
    # aclnnGroupNorm takes the input dtype as-is (GroupNormOpRunner forwards
    # whatever dtype the Vars already have); float16 was verified correct
    # against a CPU reference (max abs diff ~0.007, well inside fp16 noise).
    # Restricting to float32 only forced every float16 call -- e.g. SD1.5's
    # VAE decoder, which runs its norms in fp16 -- through the generic
    # Sub/ReduceMean/Sqrt/RealDiv/Mul/Add decomposition instead of this one
    # fused kernel (>45% of that workload's device time in an aclprof
    # capture).
    norm_dtypes = ("float32", "float16", "bfloat16") if supports_bfloat16() else ("float32", "float16")
    if (
        isinstance(x, jt.Var)
        and isinstance(eps, Real)
        and (_jittor_dtype_name(x.dtype) in norm_dtypes)
    ):
        x_dt = _jittor_dtype_name(x.dtype)
        w_is_var = isinstance(weight, jt.Var) and _jittor_dtype_name(weight.dtype) == x_dt
        b_is_var = isinstance(bias, jt.Var) and _jittor_dtype_name(bias.dtype) == x_dt
        w_is_none = (weight is None) or (isinstance(weight, Real) and not isinstance(weight, bool) and float(weight) == 1.0)
        b_is_none = (bias is None) or (isinstance(bias, Real) and not isinstance(bias, bool) and float(bias) == 0.0)
        if (w_is_var or w_is_none) and (b_is_var or b_is_none):
            shape = tuple((int(size) for size in x.shape))
            groups = int(num_groups)
            epsilon = float(eps)
            spatial = 1
            for size in shape[2:]:
                spatial *= size
            # aclnnGroupNorm has a severe (~45x, measured 9ms vs 0.2ms on a
            # 910B3) performance cliff for a per-sample spatial extent (product
            # of every dim past the channel axis) from 2 to 7 elements inclusive
            # -- bisected directly against this exact kernel at fixed channel
            # and group counts: 1x1 and 3x3 are fast, 1x2/1x4/1x5/1x7/2x2/2x3 are
            # all ~45x slower, 2x4 and everything larger is fast again. Looks
            # like a hardcoded tile size of 8 with a catastrophic remainder
            # path, not anything this wrapper controls -- ddpm_unet_train hits
            # exactly this (its bottleneck block is 2x2), so route that narrow
            # band to the decomposed fallback instead of eating the cliff.
            pathological_spatial = 2 <= spatial <= 7
            if (
                len(shape) >= 2
                and all((size > 0 for size in shape))
                and (groups > 0)
                and (shape[1] % groups == 0)
                and ((not w_is_var) or tuple(weight.shape) == (shape[1],))
                and ((not b_is_var) or tuple(bias.shape) == (shape[1],))
                and math.isfinite(epsilon)
                and (epsilon > 0.0)
                and (not pathological_spatial)
            ):
                if w_is_var and b_is_var:
                    return GroupNormACL(groups, epsilon)(x, weight, bias)
    return None


def _rms_norm_acl_supported(x, gamma, epsilon, x_dtype):
    """The existing subset, checked on a fallback or native rejection only."""
    x_shape = tuple((int(size) for size in x.shape))
    gamma_shape = tuple((int(size) for size in gamma.shape))
    gamma_dtype = _jittor_dtype_name(gamma.dtype)
    supported_gamma_dtypes = {
        "float32": ("float32",),
        "float16": ("float16", "float32"),
        "bfloat16": ("bfloat16", "float32"),
    }
    return (
        x_shape
        and all((size > 0 for size in x_shape))
        and (gamma_shape == (x_shape[-1],))
        and (gamma_dtype in supported_gamma_dtypes.get(x_dtype, ()))
        and (
            getattr(jt.flags, "no_grad", 0)
            or x_dtype in ("float32", "bfloat16")
            or (x_dtype == "float16" and gamma_dtype == "float16"
                and not soc_name().startswith("Ascend310P"))
        )
        and math.isfinite(epsilon)
        and (epsilon > 0)
    )


_IS_310P = None


def _is_310p():
    global _IS_310P
    if _IS_310P is None:
        _IS_310P = soc_name().startswith("Ascend310P")
    return _IS_310P


# A unit vector is reusable across callers with the same placement and
# row contract. Retain only a bounded number of dynamically observed widths.
_RMS_UNITS = OrderedDict()
_RMS_UNITS_LOCK = threading.Lock()


def _rms_unit(x, width, dtype):
    device = _constant_device(x)
    key = (device, width, dtype)
    if device is not None:
        with _RMS_UNITS_LOCK:
            unit = _RMS_UNITS.get(key)
            if unit is not None and unit.location() == "device" and int(unit.device_id) == device:
                _RMS_UNITS.move_to_end(key)
                return unit

    from jittor._core.var import device_scope_like
    with device_scope_like(x, prefer_reference=True), jt.no_grad():
        unit = jt.ones((width,), dtype=dtype).stop_grad()
    if device is not None:
        with _RMS_UNITS_LOCK:
            existing = _RMS_UNITS.get(key)
            if existing is not None and existing.location() == "device" and int(existing.device_id) == device:
                _RMS_UNITS.move_to_end(key)
                return existing
            _RMS_UNITS[key] = unit
            _RMS_UNITS.move_to_end(key)
            while len(_RMS_UNITS) > 32:
                _RMS_UNITS.popitem(last=False)
    return unit


def _rms_norm_weightless_acl(x, epsilon=1e-6):
    if not (isinstance(x, jt.Var) and x.ndim and x.numel() > 0
            and isinstance(epsilon, Real) and math.isfinite(epsilon) and epsilon > 0):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("float16", "bfloat16", "float32"):
        return None
    unit = _rms_unit(x, int(x.shape[-1]), dtype)

    # Preserve any registered overrides of the ordinary weighted kernel.
    from jittor._runtime.dispatch import try_dispatch
    op = "nn.rms_norm.inference" if jt.flags.no_grad else "nn.rms_norm.training"
    return try_dispatch(op, x, unit, float(epsilon))


def _rms_norm_cuda_acl(x, gamma, epsilon=1e-06):
    if isinstance(x, jt.Var) and isinstance(gamma, jt.Var) and isinstance(epsilon, Real):
        x_dtype = _jittor_dtype_name(x.dtype)
        epsilon_value = float(epsilon)
        is_310p = _is_310p()
        if is_310p and x_dtype == "float16" and x.ndim and x.shape[-1] < 16:
            return None
        gamma_dtype = _jittor_dtype_name(gamma.dtype)
        if (jt.flags.no_grad and x_dtype in ("float16", "bfloat16", "float32")
                and gamma_dtype == x_dtype):
            try:
                return jt.core.ops.mapped_rms_norm(x, gamma, epsilon_value)
            except RuntimeError:
                if not _rms_norm_acl_supported(x, gamma, epsilon_value, x_dtype):
                    return None
                raise
        # Fast inline check for common 910B training case (1D gamma matching x.shape[-1], matching dtype)
        if (
            not is_310p
            and RmsNormACL is _ORIG_RMS_NORM_ACL
            and _RMS_NORM_FAST is not None
            and gamma_dtype == x_dtype
            and x_dtype in ("float32", "bfloat16", "float16")
            and gamma.ndim == 1
            and x.ndim > 0
            and x.shape[-1] == gamma.shape[0]
            and x.numel() > 0
            and math.isfinite(epsilon_value)
            and epsilon_value > 0
        ):
            return _RMS_NORM_FAST(x, gamma, epsilon_value)
        if _rms_norm_acl_supported(x, gamma, epsilon_value, x_dtype):
            if (RmsNormACL is _ORIG_RMS_NORM_ACL
                    and _RMS_NORM_FAST is not None
                    and gamma_dtype == x_dtype
                    and not is_310p):
                return _RMS_NORM_FAST(x, gamma, epsilon_value)
            return RmsNormACL()(x, gamma, epsilon_value)
    return None


def _rms_norm_training_cuda_acl(x, gamma, epsilon=1e-06):
    if getattr(jt.flags, "no_grad", 0):
        return None
    return _rms_norm_cuda_acl(x, gamma, epsilon)


def _grouped_add_rms_norm_acl(x, residual, weight, eps):
    if not (
        getattr(jt.flags, "no_grad", 0)
        and isinstance(x, jt.Var)
        and isinstance(residual, jt.Var)
        and isinstance(weight, jt.Var)
        and isinstance(eps, Real)
    ):
        return None
    shape = tuple((int(size) for size in x.shape))
    epsilon = float(eps)
    if (
        not shape
        or any((size <= 0 for size in shape))
        or tuple(residual.shape) != shape
        or (tuple(weight.shape) != (shape[-1],))
        or (len({_jittor_dtype_name(x.dtype), _jittor_dtype_name(residual.dtype), _jittor_dtype_name(weight.dtype)}) != 1)
        or (_jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32"))
        or (not math.isfinite(epsilon))
        or (epsilon <= 0.0)
    ):
        return None
    return GroupedAddRmsNormACL()(x, residual, weight, epsilon)


def _grouped_bfloat16_rms_norm_acl(x, unit_weight, weight, eps):
    values = (x, unit_weight, weight)
    if not (
        getattr(jt.flags, "no_grad", 0)
        and all((isinstance(value, jt.Var) for value in values))
        and all((_jittor_dtype_name(value.dtype) == "bfloat16" for value in values))
        and isinstance(eps, Real)
    ):
        return None
    shape = tuple((int(size) for size in x.shape))
    epsilon = float(eps)
    if (
        not shape
        or any((size <= 0 for size in shape))
        or tuple(unit_weight.shape) != (shape[-1],)
        or (tuple(weight.shape) != (shape[-1],))
        or (not math.isfinite(epsilon))
        or (epsilon <= 0.0)
    ):
        return None
    return GroupedBFloat16RmsNormACL()(x, unit_weight, weight, epsilon)


def _grouped_dual_bfloat16_rms_norm_acl(first, second, first_weight, second_weight, eps):
    values = (first, second, first_weight, second_weight)
    if not (
        getattr(jt.flags, "no_grad", 0)
        and all((isinstance(value, jt.Var) for value in values))
        and all((_jittor_dtype_name(value.dtype) == "bfloat16" for value in values))
        and isinstance(eps, Real)
    ):
        return None
    first_shape = tuple((int(size) for size in first.shape))
    second_shape = tuple((int(size) for size in second.shape))
    epsilon = float(eps)
    if (
        not first_shape
        or not second_shape
        or any((size <= 0 for size in first_shape + second_shape))
        or (first_shape[-1] != second_shape[-1])
        or (tuple(first_weight.shape) != (first_shape[-1],))
        or (tuple(second_weight.shape) != (second_shape[-1],))
        or (not math.isfinite(epsilon))
        or (epsilon <= 0.0)
    ):
        return None

    return GroupedDualBFloat16RmsNormACL()(
        first,
        second,
        _unit_weight(first_weight),
        _unit_weight(second_weight),
        first_weight,
        second_weight,
        epsilon,
    )


def _expand_rotary_cache_acl(cache, rotary_dim):
    if (
        getattr(jt.flags, "no_grad", 0)
        and isinstance(cache, jt.Var)
        and (cache.ndim == 2)
        and (int(cache.shape[-1]) == int(rotary_dim))
        and (int(rotary_dim) > 0)
        and (int(rotary_dim) % 2 == 0)
        and (_jittor_dtype_name(cache.dtype) in ("float16", "bfloat16", "float32"))
    ):
        return ExpandRotaryCacheACL()(cache)
    return None


_GROUPED_QK_CS_CACHE = [None]


def _grouped_qk_rms_norm_rotary_acl(
    positions,
    query,
    key,
    query_weight,
    key_weight,
    cos_sin_cache,
    head_size,
    rotary_dim,
    is_neox,
    eps,
):
    values = (query, key, query_weight, key_weight, cos_sin_cache)
    toks = int(positions.numel()) if isinstance(positions, jt.Var) else 0
    if not (
        getattr(jt.flags, "no_grad", 0)
        and all((isinstance(value, jt.Var) for value in values))
        and isinstance(positions, jt.Var)
        and all((_jittor_dtype_name(value.dtype) == "bfloat16" for value in values))
        and (_jittor_dtype_name(positions.dtype) in ("int32", "int64"))
        and (toks >= 1)
        and (toks == 1 or not soc_name().startswith("Ascend310P"))
        and is_neox
        and (int(head_size) == int(rotary_dim))
        and (int(head_size) > 0)
        and (int(head_size) % 64 == 0)
        and (cos_sin_cache.ndim == 2)
        and (int(cos_sin_cache.shape[-1]) == int(rotary_dim))
        and isinstance(eps, Real)
    ):
        return None
    query_shape = tuple((int(size) for size in query.shape))
    key_shape = tuple((int(size) for size in key.shape))
    head_size = int(head_size)
    epsilon = float(eps)
    if (
        len(query_shape) != 2
        or len(key_shape) != 2
        or query_shape[0] != toks
        or (key_shape[0] != toks)
        or (query_shape[-1] % head_size != 0)
        or (key_shape[-1] % head_size != 0)
        or (tuple(query_weight.shape) != (head_size,))
        or (tuple(key_weight.shape) != (head_size,))
        or (not math.isfinite(epsilon))
        or (epsilon <= 0.0)
    ):
        return None

    pos_ver = positions._autograd_version() if hasattr(positions, "_autograd_version") else -1
    csc_ver = cos_sin_cache._autograd_version() if hasattr(cos_sin_cache, "_autograd_version") else -1
    hit = _GROUPED_QK_CS_CACHE[0]
    if (hit is not None and hit[0] is positions and hit[1] is cos_sin_cache
            and hit[2] == pos_ver and hit[3] == csc_ver and hit[4] == (toks, head_size)):
        cos, sin = hit[5], hit[6]
    else:
        selected = embedding_acl(positions.reshape((toks,)), cos_sin_cache)
        cos, sin = ExpandRotaryCacheACL()(selected)
        cos = cos.reshape((1, toks, 1, head_size))
        sin = sin.reshape((1, toks, 1, head_size))
        _GROUPED_QK_CS_CACHE[0] = (positions, cos_sin_cache, pos_ver, csc_ver, (toks, head_size), cos, sin)
    query_4d = query.reshape((1, toks, query_shape[-1] // head_size, head_size))
    key_4d = key.reshape((1, toks, key_shape[-1] // head_size, head_size))
    query_out, key_out = GroupedQKRmsNormRotaryACL()(
        query_4d,
        key_4d,
        query_weight,
        key_weight,
        query_weight,
        key_weight,
        cos,
        sin,
        epsilon,
    )
    return (query_out.reshape(query_shape), key_out.reshape(key_shape))


def _try_fused_add_layer_norm_acl(x, normalized_shape, weight, bias, eps):
    # Keep training on C++ MappedLayerNormOp (zero Python Function overhead);
    # auto-fuse Add+LayerNorm under no_grad where aclnnAddLayerNorm beats unfused.
    if not getattr(jt.flags, "no_grad", 0) or _is_310p() or getattr(jt.flags, "amp_reg", 0):
        return None
    prod_fn = getattr(x, "_producer_op", None)
    if prod_fn is None or prod_fn() != "binary.add":
        return None
    if getattr(x, "_backward_hooks", None):
        return None
    can_rep = getattr(jt.core, "_can_replace_pending_var_training", None)
    rep_fn = getattr(jt.core, "_replace_pending_var_training", None)
    if can_rep is None or rep_fn is None or not can_rep(x):
        return None
    norm_shape = (normalized_shape,) if type(normalized_shape) is int else tuple(int(d) for d in normalized_shape)
    if len(norm_shape) != 1 or x.ndim < 2 or int(x.shape[-1]) != norm_shape[0]:
        return None
    ins = x._inputs()
    if len(ins) != 2:
        return None
    a, b = ins
    shape = tuple(int(d) for d in x.shape)
    if (
        tuple(int(d) for d in a.shape) != shape
        or tuple(int(d) for d in b.shape) != shape
        or not a._storage_is_contiguous()
        or not b._storage_is_contiguous()
        or not weight._storage_is_contiguous()
        or not bias._storage_is_contiguous()
    ):
        return None
    dt = _jittor_dtype_name(x.dtype)
    if dt not in ("float16", "bfloat16", "float32"):
        return None
    if dt == "bfloat16" and not supports_bfloat16():
        return None
    if (
        _jittor_dtype_name(a.dtype) != dt
        or _jittor_dtype_name(b.dtype) != dt
        or _jittor_dtype_name(weight.dtype) != dt
        or _jittor_dtype_name(bias.dtype) != dt
    ):
        return None
    eps_f = float(eps)
    if not (math.isfinite(eps_f) and eps_f > 0.0):
        return None
    if getattr(jt.flags, "no_grad", 0):
        y, s_new = AddLayerNormACL._fast_inference(a, b, weight, bias, eps_f)
    else:
        y, s_new = AddLayerNormACL()(a, b, weight, bias, eps_f)
    if rep_fn(x, s_new):
        return y
    return None


def fused_add_layer_norm_acl(x1, x2, weight, bias, eps=1e-5):
    """Explicit fused residual-add + LayerNorm returning ``(y, x1 + x2)``."""
    eps_f = float(eps)
    if getattr(jt.flags, "no_grad", 0):
        return AddLayerNormACL._fast_inference(x1, x2, weight, bias, eps_f)
    return AddLayerNormACL()(x1, x2, weight, bias, eps_f)


def _add_rms_norm_training_acl(x, residual, weight, eps=1e-6):
    if (
        getattr(jt.flags, "no_grad", 0)
        or _is_310p()
        or not isinstance(x, jt.Var)
        or not isinstance(residual, jt.Var)
        or not isinstance(weight, jt.Var)
        or not isinstance(eps, Real)
    ):
        return None
    shape = tuple(int(size) for size in x.shape)
    epsilon = float(eps)
    dt = _jittor_dtype_name(x.dtype)
    if (
        not shape
        or any(size <= 0 for size in shape)
        or tuple(int(size) for size in residual.shape) != shape
        or tuple(int(size) for size in weight.shape) != (shape[-1],)
        or dt not in ("float16", "bfloat16", "float32")
        or (dt == "bfloat16" and not supports_bfloat16())
        or _jittor_dtype_name(residual.dtype) != dt
        or _jittor_dtype_name(weight.dtype) != dt
        or not math.isfinite(epsilon)
        or epsilon <= 0.0
    ):
        return None
    return AddRmsNormTrainingACL()(x, residual, weight, epsilon)
