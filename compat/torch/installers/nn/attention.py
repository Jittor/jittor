from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from enum import IntEnum as _IntEnum
import math as _math
import jittor as jt
from jittor._runtime import dispatch as _dispatch_module
from jittor.nn.backends import hooks as _backend_hooks
from jittor.nn.functional._layout import peel_attention_qkv_views as _peel_attention_qkv_views
from jittor.nn.functional.attention import (
    _repeated_heads,
    causal_mask_rewrite,
    padded_causal_mask_rewrite,
    scaled_dot_product_attention as _native_scaled_dot_product_attention,
    _scaled_dot_product_attention as _native_attention_dispatch,
    LAST_FUSED_KERNEL as _NATIVE_LAST_FUSED,
    LAST_GROUPED_KERNEL as _NATIVE_LAST_GROUPED,
)
from ....diagnostics import EXPECTED, swallowed, sdpa_flash_stats, _sdpa_service
from ..cuda.api import (
    _SDP_BACKEND_FLAGS,
    _api_cuda_backend_flash_sdp_enabled as _DEF_FLASH_SDP,
    _api_cuda_backend_mem_efficient_sdp_enabled as _DEF_MEM_EFF_SDP,
    _api_cuda_backend_math_sdp_enabled as _DEF_MATH_SDP,
    _api_cuda_backend_cudnn_sdp_enabled as _DEF_CUDNN_SDP,
)

from ...context import get_install_context
from ...fidelity import Fidelity, register_fidelity

from jittor._runtime.environment import getenv as _getenv, _STATE as _ENV_STATE


def _sdpa_static_backend_cache_enabled():
    return (_getenv("JITTOR_TORCH_INFERENCE") or "").strip().lower() \
        in ("1", "true", "yes", "on")


def _sdpa_flash_stats():
    return sdpa_flash_stats(jt)


_SDPA_SERVICE_CACHE = [None, None]
_DTYPE_STR_CACHE = {}
_SDPA_ENV_CACHE = [-1, False, None]  # [env_epoch, static_cache_enabled, f32_cast_target]
_IS_PURE_CUDA_BUILD = (not jt.compiler.has_rocm) and (not jt.compiler.has_acl)
_NATIVE_DISPATCH_CONTEXT = _dispatch_module._NATIVE_DISPATCH_CONTEXT


_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


def _fast_dt_str(dt):
    if type(dt) is _NANO_STRING_TYPE:
        return str(dt)
    try:
        s = _DTYPE_STR_CACHE.get(dt)
    except TypeError:
        return _jittor_dtype_name(dt)
    if s is None:
        s = _jittor_dtype_name(dt)
        if len(_DTYPE_STR_CACHE) < 64:
            _DTYPE_STR_CACHE[dt] = s
    return s


def _sdpa_env_flags():
    if _ENV_STATE["watching"]:
        ep = _ENV_STATE["epoch"]
        if _SDPA_ENV_CACHE[0] == ep:
            return _SDPA_ENV_CACHE[1], _SDPA_ENV_CACHE[2]
        st = _sdpa_static_backend_cache_enabled()
        f32 = _sdpa_flash_float32_cast_target()
        _SDPA_ENV_CACHE[0] = ep
        _SDPA_ENV_CACHE[1] = st
        _SDPA_ENV_CACHE[2] = f32
        return st, f32
    return _sdpa_static_backend_cache_enabled(), _sdpa_flash_float32_cast_target()


def _sdpa_flash_miss(reason):
    rt = jt.runtime
    if _SDPA_SERVICE_CACHE[0] is rt:
        svc = _SDPA_SERVICE_CACHE[1]
    else:
        svc = _sdpa_service(jt)
        _SDPA_SERVICE_CACHE[0] = rt
        _SDPA_SERVICE_CACHE[1] = svc
    misses = svc["stats"]["misses"]
    misses[reason] = misses.get(reason, 0) + 1
    _LAST_MISS[0] = reason


_LAST_MISS = [None]


def _sdpa_flash_cast(reason):
    casts = _sdpa_flash_stats()["casts"]
    casts[reason] = casts.get(reason, 0) + 1


def _sdpa_flash_hit(backend_name):
    stats = _sdpa_flash_stats()
    stats["hits"] += 1
    stats["backend"] = backend_name


def _sdpa_flash_template_dim(dim):
    dim = int(dim)
    if dim <= 0 or dim > 256 or dim % 8 != 0:
        return None
    if dim <= 32:
        return 32
    if dim <= 64:
        return 64
    if dim <= 96:
        return 96
    if dim <= 128:
        return 128
    if dim <= 192:
        return 192
    return 256


def _sdpa_flash_float32_cast_target():
    raw = (_getenv("JITTOR_FLASH_ATTN_CAST_FLOAT32") or "").strip().lower()
    if raw in ("1", "true", "yes", "on", "fp16", "float16", "half"):
        return "float16"
    if raw in ("bf16", "bfloat16"):
        return "bfloat16"
    return None


def _bottom_right_causal_mask(query, query_length, key_length):
    """Bool keep-mask ``[query_length, key_length]`` aligned at bottom right."""
    q_len = int(query_length)
    k_len = int(key_length)
    offset = k_len - q_len
    on_cpu = _dispatch_module.dispatch_context(query).backend == "cpu"
    if on_cpu and getattr(jt.flags, "use_cuda", 0):
        with jt.flag_scope(use_cuda=0):
            positions = jt.arange(k_len, dtype="int64").reshape((1, k_len))
            queries = jt.arange(q_len, dtype="int64").reshape((q_len, 1)) + offset
            mask = positions <= queries
        return mask.cpu()
    positions = jt.arange(k_len, dtype="int64").reshape((1, k_len))
    queries = jt.arange(q_len, dtype="int64").reshape((q_len, 1)) + offset
    mask = positions <= queries
    if on_cpu and query.placement_backend == 0:
        return mask.cpu()
    if not on_cpu and query.placement_backend > 0 and query.device_id >= 0:
        return mask.to_device(query.device_id)
    return mask


def _try_flash_scaled_dot_product_attention(query, key, value, attn_mask,
                                            dropout_p, is_causal, sf,
                                            enable_gqa=False, *,
                                            allow_math_fallback=True,
                                            causal_alignment="top_left"):
    acl_attention = _backend_hooks.acl_scaled_dot_product_attention
    # The hook answers with whatever kernel the backend registered. On CUDA
    # that is the native flash kernel, which loads the same flash library the
    # path below does but without its gates -- the capability-checked backend
    # cache, compact GQA heads, the statistics -- so the path below takes it.
    # Rectangular bottom-right causality (used by context parallelism) is
    # native to FlashAttention2; non-CUDA hooks assume top-left causality.
    rect_bottom_right = (
        bool(is_causal) and causal_alignment == "bottom_right"
        and int(query.shape[-2]) != int(key.shape[-2])
    )
    if callable(acl_attention) and not rect_bottom_right and \
            not getattr(acl_attention, "torch_frontend_loads_directly", False):
        acl_output = acl_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=sf,
            enable_gqa=enable_gqa,
        )
        if acl_output is not None:
            _sdpa_flash_hit(getattr(
                acl_attention, "backend_name",
                "acl_flash_attention_score_v2"))
            return acl_output
    if attn_mask is not None:
        _sdpa_flash_miss("mask")
        return None
    dropout = float(dropout_p or 0.0)
    if dropout < 0.0 or dropout >= 1.0:
        _sdpa_flash_miss("dropout_range")
        return None
    if not jt.flags.use_cuda:
        _sdpa_flash_miss("not_cuda")
        return None
    training_requested = not getattr(jt.flags, "no_grad", 0) or dropout != 0.0
    q_shape, k_shape, v_shape = tuple(query.shape), tuple(key.shape), tuple(value.shape)
    if len(q_shape) < 3 or len(q_shape) != len(k_shape) or len(q_shape) != len(v_shape):
        _sdpa_flash_miss("rank")
        return None
    if q_shape[:-3] != k_shape[:-3] or q_shape[:-3] != v_shape[:-3]:
        _sdpa_flash_miss("batch")
        return None
    query_heads = int(q_shape[-3])
    key_heads = int(k_shape[-3])
    value_heads = int(v_shape[-3])
    gqa_heads_ok = (key_heads > 0 and enable_gqa
                    and query_heads % key_heads == 0)
    if key_heads != value_heads or not (
            query_heads == key_heads or gqa_heads_ok):
        _sdpa_flash_miss("heads")
        return None
    if q_shape[-1] != k_shape[-1] or q_shape[-1] != v_shape[-1]:
        _sdpa_flash_miss("head_dim_mismatch")
        return None
    if is_causal and 0 < int(q_shape[-2]) != int(k_shape[-2]) > 0:
        queries, keys = int(q_shape[-2]), int(k_shape[-2])
        if causal_alignment == "bottom_right" and queries < keys:
            # Context parallelism slices keys to the rank's visible prefix,
            # whose causal triangle aligns at bottom right -- the exact layout
            # FlashAttention's rectangular ``causal=True`` kernel computes.
            pass
        elif queries < keys:
            # Torch SDPA aligns causality at top left; the public FlashAttention
            # API aligns rectangular matrices at bottom right. Trim keys that no
            # query can use, or split off the fully visible query suffix. Both
            # pieces still run the official kernel and retain their slice grads.
            return _try_flash_scaled_dot_product_attention(
                query, key[..., :queries, :], value[..., :queries, :],
                None, dropout, True, sf, enable_gqa,
                allow_math_fallback=allow_math_fallback)
        else:
            prefix = _try_flash_scaled_dot_product_attention(
                query[..., :keys, :], key, value, None, dropout, True, sf, enable_gqa,
                allow_math_fallback=allow_math_fallback)
            if prefix is None:
                return None
            suffix = _try_flash_scaled_dot_product_attention(
                query[..., keys:, :], key, value, None, dropout, False, sf, enable_gqa,
                allow_math_fallback=allow_math_fallback)
            if suffix is None:
                return None
            return get_install_context(jt).target_namespace.cat((prefix, suffix), dim=-2)
    # For CLIP-style short self-attention, the two cuBLAS matmuls plus the
    # fused softmax are faster than materializing the three layout copies
    # required by the separate-QKV FlashAttention wrapper. Keep this
    # inference-only and narrowly shaped so decoding, GQA and training keep
    # their existing backend choice.
    # The environment last: every other test is cheaper, and almost no call
    # passes them.
    short_square_math = (
        not enable_gqa and not is_causal
        and len(q_shape) == 4 and 0 < int(q_shape[0]) <= 8
        and query_heads == key_heads == value_heads == 12
        and int(q_shape[-1]) == 64
        and int(q_shape[-2]) == int(k_shape[-2]) == int(v_shape[-2])
        and int(q_shape[-2]) <= 64
        and _jittor_dtype_name(query.dtype) == _jittor_dtype_name(key.dtype) == _jittor_dtype_name(value.dtype)
        and _jittor_dtype_name(query.dtype) == "float16"
        and _sdpa_static_backend_cache_enabled())
    if allow_math_fallback and short_square_math:
        _sdpa_flash_miss("short_square_math")
        return None
    template_dim = _sdpa_flash_template_dim(q_shape[-1])
    if template_dim is None:
        _sdpa_flash_miss("head_dim")
        return None
    q_dtype, k_dtype, v_dtype = _jittor_dtype_name(query.dtype), _jittor_dtype_name(key.dtype), _jittor_dtype_name(value.dtype)
    original_dtype = q_dtype
    cast_back = False
    if not (q_dtype == k_dtype == v_dtype and q_dtype in ("float16", "bfloat16")):
        cast_target = _sdpa_flash_float32_cast_target()
        if cast_target is None or not (q_dtype == k_dtype == v_dtype == "float32"):
            _sdpa_flash_miss("dtype")
            return None
        query = query.to(cast_target)
        key = key.to(cast_target)
        value = value.to(cast_target)
        q_dtype = k_dtype = v_dtype = cast_target
        cast_back = True
        _sdpa_flash_cast("float32_to_%s" % cast_target)
    if not training_requested and dropout == 0.0:
        from jittor.compat.shim.backends.flash_attention import hopper_fa3 as _hopper_fa3
        fa3_out = _hopper_fa3.sdpa_fwd_graph(
            query, key, value, float(sf), bool(is_causal))
        if fa3_out is not None:
            _sdpa_flash_hit("hopper_fa3")
            if cast_back and _jittor_dtype_name(fa3_out.dtype) != original_dtype:
                fa3_out = fa3_out.to(original_dtype)
            return fa3_out
    try:
        from jittor.compat.shim.backends import flash_attention as _fa_jittor
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _try_flash_scaled_dot_product_attention: from jittor.compat.shim.backends import flash_attention...", exc)
        _sdpa_flash_miss("no_loader")
        return None
    # Nothing to load: the miss everything below would end in, without the
    # environment reads on the way. A training call keeps the full walk, which
    # can decline it for the score count first, and so does the static
    # backend cache, which keeps its own per-token answers.
    if (not training_requested and not _sdpa_static_backend_cache_enabled()
            and _fa_jittor.known_unavailable(template_dim, q_dtype)
            and not _fa_jittor.required()):
        _sdpa_flash_miss("no_backend")
        return None
    if (allow_math_fallback and training_requested and dropout == 0.0
            and not _fa_jittor.required()):
        min_scores = _fa_jittor.training_min_scores()
        score_elements = query_heads * int(q_shape[-2]) * int(k_shape[-2])
        for size in q_shape[:-3]:
            score_elements *= int(size)
        if min_scores and score_elements < min_scores:
            _sdpa_flash_miss("short_training_math")
            return None
    cache_key = (template_dim, q_dtype)
    static_cache = _sdpa_static_backend_cache_enabled() or training_requested
    token_fn = getattr(_fa_jittor, "backend_cache_token", None)
    backend_token = (token_fn() if static_cache and callable(token_fn)
                     else None)
    backend_cache = get_install_context(jt).state["sdpa_backend_cache"] if static_cache else None
    cached = backend_cache.get(cache_key) if backend_token is not None else None
    if cached is not None and cached[0] == backend_token:
        backend, capability_miss = cached[1], None
    else:
        backend, capability_miss = _fa_jittor.load_backend_for(
            template_dim, q_dtype)
        publication_fn = getattr(
            _fa_jittor, "backend_publication_token", None)
        publication_token = (
            publication_fn(backend) if callable(publication_fn) else None)
        backend_token = (token_fn() if static_cache and callable(token_fn)
                         else None)
        if (static_cache and backend_token is not None
                and publication_token == backend_token
                and backend is not None and capability_miss is None):
            backend_cache[cache_key] = (
                backend_token,
                backend,
            )
    if backend is None:
        if _fa_jittor.required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but native "
                "flash-attn backend is unavailable: %s"
                % (_fa_jittor.last_error() or "unknown error")
            )
        _sdpa_flash_miss("no_backend")
        return None
    if capability_miss is not None:
        if _fa_jittor.required():
            raise RuntimeError(
                "native flash-attn backend could not expand for %s: %s"
                % (capability_miss, _fa_jittor.last_error() or "unsupported capability")
            )
        _sdpa_flash_miss(capability_miss)
        return None
    if (training_requested
            and not getattr(backend, "_flashattn_jittor_training", False)):
        if _fa_jittor.required():
            raise RuntimeError(
                "native flash-attn backend does not advertise backward/dropout support")
        _sdpa_flash_miss("no_training_backend")
        return None
    # load_backend_for() already returned the capability-checked backend.
    # Calling through the public flash_attn stub would invoke the loader a
    # second time for every layer and rescan all backend environment keys.
    fn = getattr(backend, "flash_attn_func", None)
    if not callable(fn):
        if _fa_jittor.required():
            raise RuntimeError("flash_attn shim has no flash_attn_func")
        _sdpa_flash_miss("no_func")
        return None
    prefix = q_shape[:-3]
    p = len(prefix)
    batch = 1
    for size in prefix:
        batch *= int(size)
    heads, lq, head_dim = query_heads, int(q_shape[-2]), int(q_shape[-1])
    lk = int(k_shape[-2])
    q_axes = tuple(list(range(p)) + [p + 1, p, p + 2])
    # Native flash-attn is an external C++/CUDA extension. Crossing that
    # boundary with a lazy permute/reshape expression can leave the bridge
    # holding transient metadata; clone materializes a stable row-major
    # tensor while keeping the kernel path fused.
    q_dense = query.permute(*q_axes).reshape((batch, lq, heads, head_dim)).clone()
    k_dense = key.permute(*q_axes).reshape((batch, lk, key_heads, head_dim)).clone()
    v_dense = value.permute(*q_axes).reshape((batch, lk, value_heads, head_dim)).clone()
    try:
        out = fn(
            q_dense, k_dense, v_dense, dropout, float(sf), bool(is_causal))
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _try_flash_scaled_dot_product_attention: out = fn(", exc)
        if _fa_jittor.required():
            raise
        _sdpa_flash_miss("call_failed")
        return None
    if out is None:
        if _fa_jittor.required():
            raise RuntimeError(
                "native flash-attn backend returned no output while "
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set"
            )
        _sdpa_flash_miss("returned_none")
        return None
    out = out.reshape(tuple(prefix) + (lq, heads, head_dim))
    out_axes = tuple(list(range(p)) + [p + 1, p, p + 2])
    _sdpa_flash_hit(_fa_jittor.backend_name())
    out = out.permute(*out_axes)
    if cast_back and _jittor_dtype_name(out.dtype) != original_dtype:
        out = out.to(original_dtype)
    # Materialize the fused inference graph before unrelated lazy graphs run.
    # Otherwise repeated branched workloads can observe corrupted output.
    if not training_requested:
        out.sync()
    return out


#: Inference calls already walked: their signature -> (the flash miss, the
#: fused kernel that answered). See `_route_key`.
_ROUTES = {}


def _route_key(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
    """What decides where a CUDA SDPA call goes, or None if it is not one
    to remember.

    Shared across both training and inference: the key carries whether any Q/K/V
    input requires gradients (`training`), shapes, dtypes, mask shape/dtype,
    switches, placement, dispatch generation, and flash loader token.
    """
    if not jt.flags.use_cuda or jt.flags.amp_reg \
            or dropout_p or not isinstance(query, jt.Var) \
            or not isinstance(key, jt.Var) or not isinstance(value, jt.Var):
        return None
    if scale is not None and type(scale) not in (int, float):
        return None
    if not enable_gqa and (key._producer_name() == "reshape"
                           or value._producer_name() == "reshape"):
        return None
    if attn_mask is None:
        mask = None
    elif isinstance(attn_mask, jt.Var):
        if _output_requires_grad(attn_mask):
            return None
        mask = (tuple(attn_mask.shape), str(attn_mask.dtype))
    else:
        return None
    # The static backend cache keeps its own answers per token; leave its
    # calls to it.
    if _sdpa_static_backend_cache_enabled():
        return None
    loader = _flash_loader[0]
    if loader is None:
        from jittor.compat.shim.backends import flash_attention as _fa_jittor
        loader = _flash_loader[0] = _fa_jittor
    token = loader.backend_cache_token()
    if token is None:
        return None
    training = bool(_output_requires_grad(query, key, value))
    # Whether flash may take float32 as half precision, which decides a
    # "dtype" miss as much as the dtypes do.
    # Where the query lives, too: a route found for device tensors is a device
    # kernel, and the same shapes on the host took it and failed.
    q_raw_dt = query.dtype
    q_dt = _fast_dt_str(q_raw_dt)
    k_dt = q_dt if (key.dtype is q_raw_dt or key.dtype == q_raw_dt) else _fast_dt_str(key.dtype)
    v_dt = q_dt if (value.dtype is q_raw_dt or value.dtype == q_raw_dt) else _fast_dt_str(value.dtype)
    min_scores = loader.training_min_scores() if training else 0
    return (training, tuple(query.shape), tuple(key.shape), tuple(value.shape),
            q_dt, k_dt, v_dt, mask, bool(is_causal),
            None if scale is None else float(scale), jt.flags.device_id,
            query.placement_backend, query.device_id,
            bool(enable_gqa), _dispatch_state[0].generation, token,
            _sdpa_flash_float32_cast_target(), min_scores)


_flash_loader = [None]
_dispatch_state = [_dispatch_module]


_autocast_dtype_fn = None
_autocast_state_ref = None
_cuda_backends_cache = (None, None, None)
_VAR_TYPE_CACHE = [None]
_FAST_SDPA_DECODE = getattr(jt.core, "_fast_sdpa_decode", None)
if jt.compiler.has_rocm:
    from jittor.backends.rocm.decode_fast import sdpa_decode as _ROCM_SDPA_DECODE
else:
    _ROCM_SDPA_DECODE = None
_DEFAULT_SDPA_DECODE_IMPL = None


def _get_default_sdpa_decode_impl():
    global _DEFAULT_SDPA_DECODE_IMPL
    impl = _DEFAULT_SDPA_DECODE_IMPL
    if impl is None:
        from jittor.backends.cuda.kernels.nn.sdpa_decode_cuda import _sdpa_decode_cuda as impl
        _DEFAULT_SDPA_DECODE_IMPL = impl
    return impl


def _get_cuda_backends():
    global _cuda_backends_cache
    rt = jt.runtime
    if _cuda_backends_cache[2] is rt:
        return _cuda_backends_cache[1]
    ctx = get_install_context(jt)
    cuda = ctx.target_namespace.backends.cuda
    _cuda_backends_cache = (ctx, cuda, rt)
    return cuda


def _requested_attention(query, key, value, mask, dropout, causal, scale, gqa, precision,
                         causal_alignment="top_left"):
    """Honor explicit backend policies before consulting cached automatic routes."""
    cuda = _get_cuda_backends()
    flash = cuda.flash_sdp_enabled()
    efficient = cuda.mem_efficient_sdp_enabled()
    math = cuda.math_sdp_enabled()
    cudnn = cuda.cudnn_sdp_enabled()
    if flash and efficient and math and cudnn:
        return None
    sf = 1./_math.sqrt(int(query.shape[-1])) if scale is None else scale
    if flash:
        output = _try_flash_scaled_dot_product_attention(
            query, key, value, mask, dropout, causal, sf, enable_gqa=gqa,
            allow_math_fallback=math, causal_alignment=causal_alignment)
        if output is not None:
            return output
    if causal_alignment == "bottom_right" and causal and mask is None \
            and int(query.shape[-2]) > 0 and int(query.shape[-2]) != int(key.shape[-2]):
        mask = _bottom_right_causal_mask(query, query.shape[-2], key.shape[-2])
        causal = False
    for enabled, operation in ((efficient, 'nn.memory_efficient_attention'),
                               (cudnn, 'nn.cudnn_attention')):
        if enabled:
            output = _dispatch_module.try_dispatch(
                operation, query, key, value, attn_mask=mask, dropout_p=dropout,
                is_causal=causal, scale=scale, enable_gqa=gqa, **precision)
            if output is not None:
                return output
    if math:
        return _native_attention_dispatch(
            query, key, value, mask, dropout, causal, scale, gqa,
            use_fused=False, **precision)
    raise RuntimeError('No available kernel for the requested SDPA backends')


def _hopper_fa3_available():
    from jittor.compat.shim.backends.flash_attention import hopper_fa3 as _hopper_fa3
    return _hopper_fa3.ensure_loaded()


def _scaled_dot_product_attention_body(query, key, value, attn_mask,
                                       dropout_p, is_causal, scale,
                                       enable_gqa, causal_alignment, backend):
    if attn_mask is not None:
        if causal_mask_rewrite(query, key, attn_mask, is_causal):
            # The mask states exactly what `is_causal` states, and every backend
            # runs the latter more cheaply: cuDNN one engine call instead of a
            # score-sized bias. Decided here, before the flash hook and the native
            # call, because either can answer first. `causal_mask_rewrite` keeps
            # Ascend out of it: the verdict's host read defeats that backend's
            # graph replay (35.5 -> 84 ms a qwen3 prefill, device 4.5 ms better).
            attn_mask, is_causal = None, True
        elif causal_alignment == "top_left" and padded_causal_mask_rewrite(
                query, key, attn_mask, is_causal):
            # Static KV-cache prefill: keys at index >= Lq are masked out and
            # [:Lq] is strictly lower-triangular. Unwrap any repeat_kv before
            # slicing so GQA kernels read the compact KV prefix directly.
            if not enable_gqa:
                rk, rv = _repeated_heads(key), _repeated_heads(value)
                if (rk is not None and rv is not None and rk[1] == rv[1]
                        and int(rk[0].shape[1]) == int(rv[0].shape[1])
                        and int(rk[0].shape[1]) > 0
                        and int(query.shape[1]) % int(rk[0].shape[1]) == 0):
                    key, value, enable_gqa = rk[0], rv[0], True
            q_len = int(query.shape[-2])
            key = key[:, :, :q_len, :]
            value = value[:, :, :q_len, :]
            attn_mask, is_causal = None, True
    q_shape = query.shape
    if causal_alignment == "top_left" and len(q_shape) == 4 and q_shape[2] == 1:
        k_shape = key.shape
    else:
        k_shape = ()
    if len(k_shape) == 4 and (k_shape[2] > 1 or backend == 'rocm'):
        # Fast-path single-token decode when all default SDPA backends are enabled.
        cuda = _get_cuda_backends()
        if (cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()
                and cuda.math_sdp_enabled() and cuda.cudnn_sdp_enabled()):
            if _FAST_SDPA_DECODE is not None and not dropout_p and backend != 'rocm':
                decoded = _FAST_SDPA_DECODE(
                    query, key, value, attn_mask,
                    0.0, bool(is_causal), scale, bool(enable_gqa),
                    _get_default_sdpa_decode_impl(),
                )
                if decoded is not None:
                    return decoded
            decoded = _dispatch_module.try_dispatch(
                "nn.sdpa_decode",
                query, key, value,
                attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            )
            if decoded is not None:
                return decoded
            if _ROCM_SDPA_DECODE is not None and backend == 'rocm' and not dropout_p:
                decoded = _ROCM_SDPA_DECODE(query, key, value, attn_mask, bool(is_causal),
                                            scale, bool(enable_gqa), k_shape[2])
                if decoded is not None:
                    return decoded
    # Torch's default fused attention rounds probability products in BF16.
    # Ask the native owner for its admitted backend-precision path; its math
    # fallback and the native public default keep FP32 intermediates.
    rocm_backend = (backend == "rocm")
    q_dt_name = _fast_dt_str(query.dtype)
    precision_options = (
        {"allow_reduced_precision": True}
        if (q_dt_name == "bfloat16" or (q_dt_name == "float16" and rocm_backend)) else {}
    )
    selected = _requested_attention(query, key, value, attn_mask, dropout_p,
                                     is_causal, scale, enable_gqa, precision_options,
                                     causal_alignment=causal_alignment)
    if selected is not None:
        return selected
    route_key = (
        None if causal_alignment != "top_left"
        else _route_key(query, key, value, attn_mask, dropout_p, is_causal,
                        scale, enable_gqa)
    )
    if route_key is not None:
        route = _ROUTES.get(route_key)
        if route is not None:
            miss, kernel = route
            # The ROCm grouped route was selected on the original compact
            # operands before the ordinary fused path's QKV peeling. Keep
            # the cached call on the same inputs as its first call.
            if route_key[0] or (rocm_backend and enable_gqa):
                pq, pk, pv, pscale = query, key, value, scale
            else:
                pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
            out = kernel(pq, pk, pv, attn_mask=attn_mask, dropout_p=0.0,
                         is_causal=is_causal, scale=pscale, enable_gqa=enable_gqa,
                         **({} if (enable_gqa and not rocm_backend) else precision_options))
            if out is not None:
                _sdpa_flash_miss(miss)
                return out
            del _ROUTES[route_key]
    dimension = int(query.shape[-1])
    scale_factor = (
        (1.0 / _math.sqrt(dimension) if dimension > 0 else 1.0)
        if scale is None else scale
    )
    # On Hopper (SM90+) during inference with default auto-backend selection,
    # cuDNN 9.20 SDPA runs native WGMMA+TMA FlashAttention-3 directly on strided
    # BSHD/BHSD views inside Jittor's lazy graph (no 3x .clone(), no out.sync(),
    # CUDA-Graph capturable), beating the external Ampere FA2 extension.
    _archs = getattr(jt.flags, "cuda_archs", None)
    _q_dt = _jittor_dtype_name(query.dtype)
    if (backend == "cuda" and causal_alignment == "top_left"
            and float(dropout_p or 0.0) == 0.0
            and _archs and min(int(a) for a in _archs) >= 90
            and not _output_requires_grad(query, key, value)
            and _q_dt in ("float16", "bfloat16")
            and _jittor_dtype_name(key.dtype) == _q_dt
            and _jittor_dtype_name(value.dtype) == _q_dt
            and _get_cuda_backends().cudnn_sdp_enabled()
            and not _hopper_fa3_available()):
        cudnn_kernel = _dispatch_module.select_kernel(
            "nn.cudnn_attention", query, key, value,
            attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal,
            scale=scale, enable_gqa=enable_gqa, **precision_options)
        if cudnn_kernel is not None:
            cudnn_out = cudnn_kernel(
                query, key, value,
                attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal,
                scale=scale, enable_gqa=enable_gqa, **precision_options)
            if cudnn_out is not None:
                if route_key is not None and len(_ROUTES) < 256:
                    _ROUTES[route_key] = ("hopper_cudnn", cudnn_kernel)
                return cudnn_out
    _LAST_MISS[0] = None
    flash = _try_flash_scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal,
        scale_factor, enable_gqa=enable_gqa,
        causal_alignment=causal_alignment)
    if flash is not None:
        return flash
    if causal_alignment == "bottom_right" and is_causal and attn_mask is None \
            and int(query.shape[-2]) > 0 and int(query.shape[-2]) != int(key.shape[-2]):
        attn_mask = _bottom_right_causal_mask(query, query.shape[-2], key.shape[-2])
        is_causal = False
    miss = _LAST_MISS[0]
    _NATIVE_LAST_FUSED[0] = None
    _NATIVE_LAST_GROUPED[0] = None
    out = _native_scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        **precision_options,
    )
    # Remember the walk only where it ended in a fused kernel and flash had
    # declined for a reason the key holds: a mask, nothing to load, a dtype
    # it does not take (float32, with no cast asked for: BERT-base in its
    # bench precision walked all of it 12 times a step) or a head size it
    # has no kernel for.
    kernel = (_NATIVE_LAST_GROUPED if enable_gqa else _NATIVE_LAST_FUSED)[0]
    if route_key is not None and kernel is not None \
            and miss in ("mask", "no_backend", "dtype", "head_dim", "no_training_backend", "short_training_math") and len(_ROUTES) < 256:
        _ROUTES[route_key] = (miss, kernel)
    return out


def _all_sdp_backends_default_enabled():
    cuda = _get_cuda_backends()
    if (cuda.flash_sdp_enabled is _DEF_FLASH_SDP
            and cuda.mem_efficient_sdp_enabled is _DEF_MEM_EFF_SDP
            and cuda.math_sdp_enabled is _DEF_MATH_SDP
            and cuda.cudnn_sdp_enabled is _DEF_CUDNN_SDP):
        return (_SDP_BACKEND_FLAGS["flash"]
                and _SDP_BACKEND_FLAGS["mem_efficient"]
                and _SDP_BACKEND_FLAGS["math"]
                and _SDP_BACKEND_FLAGS["cudnn"])
    return (cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()
            and cuda.math_sdp_enabled() and cuda.cudnn_sdp_enabled())


def scaled_dot_product_attention(query, key, value, attn_mask=None,
                                 dropout_p=0.0, is_causal=False,
                                 scale=None, enable_gqa=False, **kw):
    global _autocast_dtype_fn, _autocast_state_ref
    if not kw and attn_mask is None and not dropout_p and _ROUTES:
        ac_state = _autocast_state_ref
        if ac_state is None:
            from ...amp import autocast_dtype as _ac_dt, _autocast_state as ac_state
            _autocast_dtype_fn = _ac_dt
            _autocast_state_ref = ac_state
        vtype = _VAR_TYPE_CACHE[0]
        if vtype is None:
            vtype = _VAR_TYPE_CACHE[0] = get_install_context(jt).state.get("Var")
        if (not ac_state.order
                and type(query) is vtype and type(key) is vtype and type(value) is vtype
                and jt.flags.use_cuda and not jt.flags.amp_reg
                and _dispatch_module.dispatch_context is _NATIVE_DISPATCH_CONTEXT
                and (scale is None or type(scale) in (int, float))):
            pb = query.placement_backend
            dev = query.device_id
            if ((pb == 1 or (pb == -1 and _IS_PURE_CUDA_BUILD))
                    and key.placement_backend == pb and value.placement_backend == pb
                    and key.device_id == dev and value.device_id == dev):
                q_shape = tuple(query.shape)
                if (len(q_shape) != 4 or q_shape[2] != 1) and _all_sdp_backends_default_enabled():
                    static_cache, f32_cast = _sdpa_env_flags()
                    if not static_cache:
                        if enable_gqa or (key._producer_name() != "reshape"
                                          and value._producer_name() != "reshape"):
                            loader = _flash_loader[0]
                            if loader is not None:
                                ep_state = getattr(loader, "_BACKEND_ENV_EPOCH_STATE", None)
                                if ep_state is not None and ep_state.get("reliable"):
                                    token = (loader._BACKEND_MODULE_INCARNATION,
                                             loader._BACKEND_LOAD_GENERATION,
                                             ep_state["epoch"])
                                else:
                                    token = loader.backend_cache_token()
                            else:
                                token = None
                            if token is not None:
                                training = (
                                    (not jt.flags.no_grad)
                                    and (query.requires_grad or key.requires_grad or value.requires_grad)
                                )
                                q_raw_dt = query.dtype
                                q_dt = _fast_dt_str(q_raw_dt)
                                k_dt = q_dt if (key.dtype is q_raw_dt or key.dtype == q_raw_dt) else _fast_dt_str(key.dtype)
                                v_dt = q_dt if (value.dtype is q_raw_dt or value.dtype == q_raw_dt) else _fast_dt_str(value.dtype)
                                min_scores = loader.training_min_scores() if training else 0
                                route_key = (
                                    training, q_shape, tuple(key.shape), tuple(value.shape),
                                    q_dt, k_dt, v_dt, None, bool(is_causal),
                                    None if scale is None else float(scale),
                                    jt.flags.device_id, pb, dev,
                                    bool(enable_gqa), _dispatch_state[0].generation, token,
                                    f32_cast, min_scores,
                                )
                                route = _ROUTES.get(route_key)
                                if route is not None:
                                    miss, kernel = route
                                    if training or (query.is_finished and key.is_finished and value.is_finished):
                                        pq, pk, pv, pscale = query, key, value, scale
                                    else:
                                        pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
                                    fast_kernel = getattr(kernel, "_jt_fast_verified", None)
                                    if fast_kernel is not None and pq is query and pk is key and pv is value:
                                        out = fast_kernel(pq, pk, pv, is_causal=is_causal,
                                                          scale=pscale, enable_gqa=enable_gqa)
                                    elif enable_gqa:
                                        out = kernel(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                                                     is_causal=is_causal, scale=pscale,
                                                     enable_gqa=True)
                                    elif q_dt == "bfloat16":
                                        out = kernel(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                                                     is_causal=is_causal, scale=pscale,
                                                     enable_gqa=False, allow_reduced_precision=True)
                                    else:
                                        out = kernel(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                                                     is_causal=is_causal, scale=pscale,
                                                     enable_gqa=False)
                                    if out is not None:
                                        _sdpa_flash_miss(miss)
                                        return out
                                    del _ROUTES[route_key]
    causal_alignment = kw.pop("_causal_alignment", "top_left")
    if kw:
        unexpected = ", ".join(repr(key) for key in sorted(kw))
        raise TypeError(
            "scaled_dot_product_attention() got unexpected keyword argument(s): %s"
            % unexpected)
    if is_causal and attn_mask is not None:
        raise RuntimeError(
            "Explicit attn_mask should not be set when is_causal=True")
    ac_dtype = _autocast_dtype_fn
    if ac_dtype is None:
        from ...amp import autocast_dtype as ac_dtype, _autocast_state as _ac_st
        _autocast_dtype_fn = ac_dtype
        _autocast_state_ref = _ac_st
    backend = _dispatch_module._query_backend(
        _dispatch_module.dispatch_context, query, key, value)
    ac_backend = 'cuda' if backend in ('cuda', 'rocm') else ('cpu' if backend == 'cpu' else None)
    target = ac_dtype(ac_backend) if ac_backend is not None else None
    if target is not None:
        eligible = ('float32', 'float16', 'bfloat16')
        def _cast_sdpa_input(tensor):
            dt = _jittor_dtype_name(tensor.dtype)
            if dt == target or dt not in eligible:
                return tensor
            if (not _output_requires_grad(tensor) and len(tensor.shape) == 4
                    and tuple(tensor._transpose_view_axes()) == (0, 2, 1, 3)):
                src_v = tensor._transpose_view_source()
                if src_v is not None and len(src_v.shape) == 4 and src_v._storage_is_contiguous():
                    return src_v.to(target).permute(0, 2, 1, 3)
            return tensor.to(target)
        query, key, value = [_cast_sdpa_input(tensor) for tensor in (query, key, value)]
        if attn_mask is not None and _jittor_dtype_name(attn_mask.dtype) in eligible:
            attn_mask = attn_mask.to(target)
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            return _scaled_dot_product_attention_body(
                query, key, value, attn_mask, dropout_p, is_causal,
                scale, enable_gqa, causal_alignment, backend)
    return _scaled_dot_product_attention_body(
        query, key, value, attn_mask, dropout_p, is_causal,
        scale, enable_gqa, causal_alignment, backend)


scaled_dot_product_attention._supports_causal_alignment = True

register_fidelity("torch.nn.functional.scaled_dot_product_attention", scaled_dot_product_attention, Fidelity.APPROXIMATE, "native attention mathematics with backend selection and GQA expansion; backend capability and precision restrictions apply")

class ScalingType(_IntEnum):
    TensorWise = 0
    RowWise = 1
    BlockWise1x16 = 2
    BlockWise1x32 = 3
    BlockWise1x128 = 4
    BlockWise2D = 5
    DYNAMIC = 6


class SwizzleType(_IntEnum):
    NO_SWIZZLE = 0
    SWIZZLE_32_4_4 = 1
    SWIZZLE_128B = 2

def _scaled_grouped_mm(*args, **kwargs):
    raise NotImplementedError(
        "torch.nn.functional.scaled_grouped_mm: grouped scaled matmul "
        "is not implemented in jittor-compat")

def install_attention(ctx):
    nn = ctx.target_namespace.nn
    g = ctx.jittor_module
    ctx.state["sdpa_backend_cache"] = {}
    if _ROCM_SDPA_DECODE is not None:
        # NN extras replace the initial linear alias with this stock wrapper
        # after attention is installed. Any subsequent replacement is live.
        from .extra_api import _linear
        jt.core._bind_rocm_decode_linear(nn.functional, nn.functional.linear, _linear, nn.Linear)
        from jittor.backends.rocm.decode_fast import bind_pending_types
        bind_pending_types(ctx.state['Var'])

    nn.functional.scaled_dot_product_attention = scaled_dot_product_attention
    g.scaled_dot_product_attention = scaled_dot_product_attention
    if not hasattr(nn.functional, "ScalingType"):
        nn.functional.ScalingType = ScalingType
    if not hasattr(nn.functional, "SwizzleType"):
        nn.functional.SwizzleType = SwizzleType
    if not hasattr(nn.functional, "scaled_grouped_mm"):
        nn.functional.scaled_grouped_mm = _scaled_grouped_mm
    g._torch_sdpa_flash_backend_cache = ctx.state["sdpa_backend_cache"]
