from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from enum import IntEnum as _IntEnum
from functools import lru_cache as _lru_cache
import math as _math
import jittor as jt
from jittor._runtime import dispatch as _dispatch_module
from jittor.nn.backends import hooks as _backend_hooks
from jittor.nn.functional._layout import peel_attention_qkv_views as _peel_attention_qkv_views
from jittor.nn.functional.attention import (
    causal_mask_rewrite,
    scaled_dot_product_attention as _native_scaled_dot_product_attention,
    _scaled_dot_product_attention as _native_attention_dispatch,
    LAST_FUSED_KERNEL as _NATIVE_LAST_FUSED,
    LAST_GROUPED_KERNEL as _NATIVE_LAST_GROUPED,
)
from ....diagnostics import EXPECTED, swallowed, sdpa_flash_stats

from ...context import get_install_context
from ...fidelity import Fidelity, register_fidelity

from jittor._runtime.environment import _STATE as _env_state, getenv as _getenv


def _sdpa_static_backend_cache_enabled():
    return (_getenv("JITTOR_TORCH_INFERENCE") or "").strip().lower() \
        in ("1", "true", "yes", "on")


def _sdpa_flash_stats():
    return sdpa_flash_stats(jt)


def _sdpa_flash_miss(reason):
    misses = _sdpa_flash_stats()["misses"]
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


_REGISTRY_HOOKS = _backend_hooks


@_lru_cache(maxsize=1)
def _cuda_attention_hook(generation, ambient_backend):
    # hooks.py resolves its proxy against ambient placement, which can
    # differ from the backend of explicitly placed CUDA operands.
    return _REGISTRY_HOOKS.acl_scaled_dot_product_attention


@_lru_cache(maxsize=1)
def _flash_loader():
    from jittor.compat.shim.backends import flash_attention
    return flash_attention


@_lru_cache(maxsize=1)
def _hopper_fa3():
    from jittor.compat.shim.backends.flash_attention import hopper_fa3
    return hopper_fa3


@_lru_cache(maxsize=16)
def _architecture(archs):
    # cuDNN's Hopper preference includes newer devices. The external FA3
    # extension is compiled for SM90 only, including in multi-arch builds.
    if not archs:
        return False, False
    codes = tuple(map(int, archs))
    lowest = min(codes)
    return lowest >= 90, lowest == max(codes) == 90


def _try_flash_scaled_dot_product_attention(query, key, value, attn_mask,
                                            dropout_p, is_causal, sf,
                                            enable_gqa=False, *,
                                            allow_math_fallback=True,
                                            causal_alignment="top_left",
                                            metadata=None, backend_token=None):
    if metadata is None:
        acl_attention = _backend_hooks.acl_scaled_dot_product_attention
    else:
        signature, sm90, acl_attention = metadata
        q_shape, k_shape, v_shape, q_dtype, k_dtype, v_dtype = signature
    # The hook answers with whatever kernel the backend registered. On CUDA
    # that is the native flash kernel, which loads the same flash library the
    # path below does but without its gates -- the capability-checked backend
    # cache, compact GQA heads, the statistics -- so the path below takes it.
    # Rectangular bottom-right causality (used by context parallelism) is
    # native to FlashAttention2; non-CUDA hooks assume top-left causality.
    rect_bottom_right = (
        bool(is_causal) and causal_alignment == "bottom_right"
        and (int(query.shape[-2]) != int(key.shape[-2]) if metadata is None
             else q_shape[-2] != k_shape[-2])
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
    if metadata is None:
        q_shape, k_shape, v_shape = tuple(query.shape), tuple(key.shape), tuple(value.shape)
        q_dtype, k_dtype, v_dtype = (_jittor_dtype_name(x.dtype) for x in (query, key, value))
        _, sm90 = _architecture(tuple(getattr(jt.flags, "cuda_archs", None) or ()))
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
        and q_dtype == k_dtype == v_dtype == "float16"
        and _sdpa_static_backend_cache_enabled())
    if allow_math_fallback and short_square_math:
        _sdpa_flash_miss("short_square_math")
        return None
    template_dim = _sdpa_flash_template_dim(q_shape[-1])
    if template_dim is None:
        _sdpa_flash_miss("head_dim")
        return None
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
    if sm90 and not training_requested:
        fa3_out = _hopper_fa3().sdpa_fwd_graph(
            query, key, value, float(sf), bool(is_causal))
        if fa3_out is not None:
            _sdpa_flash_hit("hopper_fa3")
            if cast_back and _jittor_dtype_name(fa3_out.dtype) != original_dtype:
                fa3_out = fa3_out.to(original_dtype)
            return fa3_out
    try:
        _fa_jittor = _flash_loader()
    except EXPECTED as exc:
        swallowed("torch/installers/nn.py _try_flash_scaled_dot_product_attention: from jittor.compat.shim.backends import flash_attention...", exc)
        _sdpa_flash_miss("no_loader")
        return None
    # Nothing to load: the miss everything below would end in, without the
    # environment reads on the way. A training call keeps the full walk, which
    # can decline it for the score count first, and so does the static
    # backend cache, which keeps its own per-token answers.
    static_cache = training_requested or _sdpa_static_backend_cache_enabled()
    if (not static_cache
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
    token_fn = getattr(_fa_jittor, "backend_cache_token", None)
    cached = None
    if static_cache:
        if backend_token is None and callable(token_fn):
            backend_token = token_fn()
        backend_cache = get_install_context(jt).state["sdpa_backend_cache"]
        if backend_token is not None:
            cached = backend_cache.get(cache_key)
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


# Cache entries store `(miss, cast, fp32)` to replay stable flash rejections.
# `fp32` is only set for the metadata-determined stock unmasked CUDA FP32 route;
# all other fused providers run once through native SDPA so dynamic declines
# are never invoked twice.
_ROUTES = {}
# Native _repeated_heads can unwrap pending clones and contiguous views.
_POSSIBLE_REPEAT = ("reshape", "clone", "contiguous")
_STABLE_MISSES = frozenset((
    "mask", "no_backend", "dtype", "head_dim", "no_training_backend",
    "short_square_math", "short_training_math",
))


def _stock_fp32_route(kernel, q_shape):
    """Can the built-in FP32 provider be tried without scanning its predecessors?

    Called only for unmasked CUDA FP32. cuDNN and BF16 MMA reject that dtype,
    CUTLASS needs its source setting, and the encoder's FP32 decision depends
    only on the guarded shapes, scale sign, causal flag, grad mode and arch.
    Query peeling folds only positive finite factors into the scale. Any other
    predicate ahead of this provider requires full native selection.
    """
    # Only this branch of fused_attention_f32_cuda._supports is independent
    # of capture state. The route already guards all three FP32 dtypes.
    if (len(q_shape) != 4 or not 32 <= q_shape[-1] <= 64 or q_shape[-1] % 4
            or _getenv("JITTOR_EFFICIENT_ATTN_SRC")):
        return None
    from jittor.backends.cuda.kernels.nn import (
        cudnn_attention_cuda, efficient_attention_cuda, flash_attention_cuda,
        fused_attention_f32_cuda as f32,
    )
    if kernel is not f32._fused_attention_f32:
        return None
    for entry in _dispatch_module._candidates("nn.fused_attention", "cuda"):
        if entry.implementation is kernel:
            if (entry.supports is f32._supports and entry.dtypes is None
                    and entry.runtime_modes is None):
                return kernel
            return None
        if not (entry.supports is cudnn_attention_cuda._supports
                or entry.supports is efficient_attention_cuda._supports
                or entry.supports is flash_attention_cuda._bf16_mma_fa2_supports
                or entry.supports is flash_attention_cuda._lazy_fast_encoder_attention_supports):
            return None
    return None


def _route_key(query, key, value, attn_mask, dropout_p, is_causal, scale,
               enable_gqa, backend, metadata, archs):
    signature, _, hook = metadata
    q_shape, k_shape = signature[:2]
    flags = jt.flags
    if (backend not in ("cuda", "rocm") or not flags.use_cuda or flags.amp_reg
            or dropout_p or not _env_state["watching"]
            or not isinstance(query, jt.Var) or not isinstance(key, jt.Var)
            or not isinstance(value, jt.Var)
            or (scale is not None and type(scale) not in (int, float))):
        return None
    # Rectangular causal calls may recursively record multiple hits and casts.
    if is_causal and q_shape[-2:-1] != k_shape[-2:-1]:
        return None
    if attn_mask is None:
        mask = None
    elif isinstance(attn_mask, jt.Var) and not _output_requires_grad(attn_mask):
        mask = (tuple(attn_mask.shape), str(attn_mask.dtype),
                attn_mask.placement_backend, attn_mask.device_id)
    else:
        return None
    token = _flash_loader().backend_cache_token()
    if token is None:
        return None
    # The loader token covers provider publication and its watched variables.
    # The runtime epoch additionally covers inference, FP32 cast, FA3 and
    # training threshold changes, without parsing those settings on a hit.
    return (signature, mask, bool(is_causal), scale, bool(enable_gqa),
            backend, archs, flags.device_id, query.placement_backend, query.device_id,
            key.placement_backend, key.device_id, value.placement_backend, value.device_id,
            flags.no_grad, _output_requires_grad(query, key, value),
            id(hook), _dispatch_module.generation, _env_state["epoch"], token)


_autocast_dtype_fn = None
_cuda_backends_cache = (None, None)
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
    ctx = get_install_context(jt)
    if _cuda_backends_cache[0] is ctx:
        return _cuda_backends_cache[1]
    _ROUTES.clear()
    cuda = ctx.target_namespace.backends.cuda
    _cuda_backends_cache = (ctx, cuda)
    return cuda


def _requested_attention(query, key, value, mask, dropout, causal, scale, gqa, precision,
                         policy, q_shape, causal_alignment="top_left"):
    """Honor explicit backend policies before consulting cached automatic routes."""
    flash, efficient, math, cudnn = policy
    sf = 1./_math.sqrt(int(q_shape[-1])) if scale is None else scale
    if flash:
        output = _try_flash_scaled_dot_product_attention(
            query, key, value, mask, dropout, causal, sf, enable_gqa=gqa,
            allow_math_fallback=math, causal_alignment=causal_alignment)
        if output is not None:
            return output
    if causal_alignment == "bottom_right" and causal and mask is None \
            and int(q_shape[-2]) > 0 and int(q_shape[-2]) != int(key.shape[-2]):
        mask = _bottom_right_causal_mask(query, q_shape[-2], key.shape[-2])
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
    return _hopper_fa3().ensure_loaded()


def _scaled_dot_product_attention_body(query, key, value, attn_mask,
                                       dropout_p, is_causal, scale,
                                       enable_gqa, causal_alignment, backend):
    if attn_mask is not None and causal_mask_rewrite(query, key, attn_mask, is_causal):
        # The mask states exactly what `is_causal` states, and every backend
        # runs the latter more cheaply: cuDNN one engine call instead of a
        # score-sized bias. Decided here, before the flash hook and the native
        # call, because either can answer first. `causal_mask_rewrite` keeps
        # Ascend out of it: the verdict's host read defeats that backend's
        # graph replay (35.5 -> 84 ms a qwen3 prefill, device 4.5 ms better).
        attn_mask, is_causal = None, True
    cuda = _get_cuda_backends()
    flash_enabled = cuda.flash_sdp_enabled()
    efficient = cuda.mem_efficient_sdp_enabled()
    math = cuda.math_sdp_enabled()
    cudnn = cuda.cudnn_sdp_enabled()
    default_policy = flash_enabled and efficient and math and cudnn
    q_shape = query.shape
    k_shape = None
    if (causal_alignment == "top_left" and len(q_shape) == 4
            and q_shape[2] == 1 and default_policy):
        k_shape = key.shape
        if len(k_shape) == 4 and (k_shape[2] > 1 or backend == 'rocm'):
            if _FAST_SDPA_DECODE is not None and not dropout_p and backend == "cuda":
                impl = _get_default_sdpa_decode_impl()
                if _dispatch_module._sole_default("nn.sdpa_decode", impl):
                    decoded = _FAST_SDPA_DECODE(
                        query, key, value, attn_mask, 0.0, bool(is_causal), scale,
                        bool(enable_gqa), impl)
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
    rocm_backend = backend == "rocm"
    q_dtype = _jittor_dtype_name(query.dtype)
    precision_options = (
        {"allow_reduced_precision": True}
        if q_dtype == "bfloat16" or (q_dtype == "float16" and rocm_backend) else {}
    )
    if not default_policy:
        return _requested_attention(query, key, value, attn_mask, dropout_p,
                                    is_causal, scale, enable_gqa, precision_options,
                                    (flash_enabled, efficient, math, cudnn),
                                    q_shape, causal_alignment)
    q_shape = tuple(q_shape)
    k_shape = tuple(key.shape if k_shape is None else k_shape)
    v_shape = tuple(value.shape)
    k_dtype, v_dtype = _jittor_dtype_name(key.dtype), _jittor_dtype_name(value.dtype)
    archs = tuple(getattr(jt.flags, "cuda_archs", None) or ())
    hopper, sm90 = _architecture(archs)
    ambient = backend
    if backend == "cuda" and jt.flags.use_cuda and _backend_hooks is _REGISTRY_HOOKS:
        # Empty operands ask only for the ambient backend. Preserve the
        # published dispatch-context override used by non-native frontends.
        context = _REGISTRY_HOOKS.dispatch_context
        ambient = (jt.core.dispatch_context(())[0]
                   if context is _dispatch_module._NATIVE_DISPATCH_CONTEXT
                   else context().backend)
        hook = _cuda_attention_hook(_dispatch_module.generation, ambient)
    else:
        hook = _backend_hooks.acl_scaled_dot_product_attention
    signature = (q_shape, k_shape, v_shape, q_dtype, k_dtype, v_dtype)
    metadata = (signature, sm90, hook)
    route_key = None
    # Hopper inference must reconsider FA3 and direct cuDNN selection on
    # every call. Neither a cuDNN success nor a declined plan is a flash miss.
    hopper_inference = hopper and not _output_requires_grad(query, key, value)
    if causal_alignment == "top_left" and not hopper_inference and ambient == backend:
        route_key = _route_key(query, key, value, attn_mask, dropout_p,
                               is_causal, scale, enable_gqa, backend, metadata, archs)
    route = _ROUTES.get(route_key) if route_key is not None else None
    if route is not None:
        miss, cast, fp32 = route
        if cast:
            _sdpa_flash_cast(cast)
        _sdpa_flash_miss(miss)
        # Decode precedes fused selection in native SDPA. The C++ shortcut
        # checks identity but cannot enforce custom dtype/support constraints.
        if len(q_shape) == 4 and q_shape[2] == 1:
            if (backend == "cuda" and _FAST_SDPA_DECODE is not None
                    and len(k_shape) == 4 and k_shape[2] == 1):
                impl = _get_default_sdpa_decode_impl()
                if _dispatch_module._sole_default("nn.sdpa_decode", impl):
                    decoded = _FAST_SDPA_DECODE(
                        query, key, value, attn_mask, 0.0, bool(is_causal), scale,
                        bool(enable_gqa), impl)
                    if decoded is not None:
                        return decoded
        elif fp32 is not None and (
                key._producer_name() not in _POSSIBLE_REPEAT
                and value._producer_name() not in _POSSIBLE_REPEAT):
            if jt.flags.no_grad:
                pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
            else:
                pq, pk, pv, pscale = query, key, value, scale
            out = fp32(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                       is_causal=is_causal, scale=pscale)
            if out is not None:
                return out
        return _native_scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            **precision_options)
    dimension = int(q_shape[-1])
    scale_factor = (
        (1.0 / _math.sqrt(dimension) if dimension > 0 else 1.0)
        if scale is None else scale
    )
    # On Hopper (SM90+) during inference with default auto-backend selection,
    # cuDNN 9.20 SDPA runs native WGMMA+TMA FlashAttention-3 directly on strided
    # BSHD/BHSD views inside Jittor's lazy graph (no 3x .clone(), no out.sync(),
    # CUDA-Graph capturable), beating the external Ampere FA2 extension.
    if (hopper_inference and backend == "cuda" and causal_alignment == "top_left"
            and float(dropout_p or 0.0) == 0.0
            and q_dtype == k_dtype == v_dtype and q_dtype in ("float16", "bfloat16")
            and not (sm90 and _hopper_fa3_available())):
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
                return cudnn_out
    _LAST_MISS[0] = None
    flash = _try_flash_scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal,
        scale_factor, enable_gqa=enable_gqa, causal_alignment=causal_alignment,
        metadata=metadata, backend_token=route_key[-1] if route_key else None)
    if flash is not None:
        return flash
    if causal_alignment == "bottom_right" and is_causal and attn_mask is None \
            and int(q_shape[-2]) > 0 and int(q_shape[-2]) != int(k_shape[-2]):
        attn_mask = _bottom_right_causal_mask(query, q_shape[-2], k_shape[-2])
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
    # An arbitrary hook may return a different answer on identical metadata.
    # Only the direct CUDA frontend (or no hook) admits a stable rejection.
    if (route_key is not None and miss in _STABLE_MISSES and len(_ROUTES) < 256
            and (not callable(hook) or getattr(hook, "torch_frontend_loads_directly", False))):
        fp32 = None
        if (not enable_gqa and _NATIVE_LAST_FUSED[0] is not None
                and backend == "cuda" and q_dtype == "float32" and attn_mask is None):
            fp32 = _stock_fp32_route(_NATIVE_LAST_FUSED[0], q_shape)
        cast = None
        if q_dtype == "float32" and miss in (
                "no_backend", "no_training_backend", "short_training_math"):
            cast = "float32_to_%s" % _sdpa_flash_float32_cast_target()
        _ROUTES[route_key] = (miss, cast, fp32)
    return out


def scaled_dot_product_attention(query, key, value, attn_mask=None,
                                 dropout_p=0.0, is_causal=False,
                                 scale=None, enable_gqa=False, **kw):
    global _autocast_dtype_fn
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
        from ...amp import autocast_dtype as ac_dtype
        _autocast_dtype_fn = ac_dtype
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
    global _cuda_backends_cache
    _cuda_backends_cache = (None, None)
    _ROUTES.clear()
    _cuda_attention_hook.cache_clear()
    _flash_loader.cache_clear()
    _hopper_fa3.cache_clear()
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
