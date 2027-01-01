from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from enum import IntEnum as _IntEnum
from functools import lru_cache as _lru_cache
import math as _math
import threading as _threading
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
    _DEFAULT_SDP_PRIORITY_ORDER,
    _SDP_BACKEND_FLAGS,
    _SDP_PRIORITY_ORDER,
    _api_cuda_backend_flash_sdp_enabled as _DEF_FLASH_SDP,
    _api_cuda_backend_mem_efficient_sdp_enabled as _DEF_MEM_EFF_SDP,
    _api_cuda_backend_math_sdp_enabled as _DEF_MATH_SDP,
    _api_cuda_backend_cudnn_sdp_enabled as _DEF_CUDNN_SDP,
)

from ...context import get_install_context
from ...fidelity import Fidelity, register_fidelity

from jittor._runtime.environment import _STATE as _env_state, getenv as _getenv


def _sdpa_static_backend_cache_enabled():
    return (_getenv("JITTOR_TORCH_INFERENCE") or "").strip().lower() \
        in ("1", "true", "yes", "on")


def _sdpa_flash_stats():
    return sdpa_flash_stats(jt)


_SDPA_SERVICE_CACHE = [None, None]
_IS_PURE_CUDA_BUILD = (not jt.compiler.has_rocm) and (not jt.compiler.has_acl)
_IS_ACL_BUILD = bool(getattr(jt.compiler, "has_acl", False))
_NATIVE_DISPATCH_CONTEXT = _dispatch_module._NATIVE_DISPATCH_CONTEXT
_NATIVE_SELECT_KERNEL = _dispatch_module.select_kernel
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))
_DTYPE_STR_CACHE = {}
_ARCH_CACHE = [None, (False, False)]
_DECODE_SOLE_CACHE = [-1, None, False]  # [gen, impl, sole_ok]


def _fast_dt_str(dt):
    t = type(dt)
    if t is _NANO_STRING_TYPE:
        return str(dt)
    if t is str:
        cached = _DTYPE_STR_CACHE.get(dt)
        if cached is None:
            cached = _jittor_dtype_name(dt)
            if len(_DTYPE_STR_CACHE) < 64:
                _DTYPE_STR_CACHE[dt] = cached
        return cached
    return _jittor_dtype_name(dt)


def _record_flash_miss(reason):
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


def _sdpa_flash_miss(reason):
    _record_flash_miss(reason)
    _ROUTE_TLS.miss = reason


_LAST_MISS = [None]
_ROUTE_TLS = _threading.local()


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


_DEF_ARCHITECTURE = _architecture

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


# Cache entries store `(miss, cast, direct)` to replay stable flash rejections.
# `direct` is set only for metadata-determined stock unmasked CUDA fused
# providers whose predecessors cannot dynamically take over; custom or
# dynamically-gated providers run once through native SDPA.
_ROUTES = {}
_ROUTES_LOCK = _threading.Lock()
_FAST_LAST_SDPA = None
_FAST_BF16_MMA_REF = [False, None, None]  # [loaded, _bf16_mma_fa2_cuda, flash_attention_cuda module]


def _remember_route(route_key, entry):
    with _ROUTES_LOCK:
        if (route_key[-3] != _dispatch_module.generation
                or route_key[-2] != _env_state["epoch"]
                or route_key[-1] != _flash_loader().backend_cache_token()):
            return False
        if len(_ROUTES) >= 256:
            state = route_key[-3:]
            for stale in [k for k in _ROUTES if k[-3:] != state]:
                _ROUTES.pop(stale, None)
        if route_key in _ROUTES or len(_ROUTES) < 256:
            _ROUTES[route_key] = entry
            return True
        return False


def _demote_direct_route(route_key, route, training):
    det_fn = getattr(getattr(jt, "core", None),
                     "backend_deterministic_algorithms_enabled", None)
    if training and det_fn is not None and det_fn():
        return
    miss, cast, _ = route
    global _FAST_LAST_SDPA
    with _ROUTES_LOCK:
        if _ROUTES.get(route_key) is route:
            _ROUTES[route_key] = (miss, cast, None)
        _FAST_LAST_SDPA = None
# Native _repeated_heads can unwrap pending clones and contiguous views.
_POSSIBLE_REPEAT = ("reshape", "clone", "contiguous")
_STABLE_MISSES = frozenset((
    "mask", "no_backend", "dtype", "head_dim", "no_training_backend",
    "short_square_math", "short_training_math",
))


def _stock_fused_policy(q_shape, k_shape, v_shape, q_dtype, training, archs, *,
                        grouped=False, dev_id=None):
    """Build stock CUDA fused-attention policy tables using already-loaded
    modules and object identity only (zero optional imports, zero custom
    predicate evaluation, zero hashing/``__eq__`` on arbitrary callables).
    """
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return None
    b, h, lq, d = q_shape
    lk = k_shape[2]
    if b <= 0 or h <= 0 or lq <= 0 or lk <= 0 or d <= 0:
        return None
    if k_shape != v_shape or q_shape[0] != k_shape[0] or q_shape[3] != k_shape[3]:
        return None
    kh = k_shape[1]
    if kh <= 0 or (kh != h if not grouped else h % kh != 0):
        return None
    cuda_nn = getattr(
        getattr(getattr(getattr(jt, "backends", None), "cuda", None),
                "kernels", None),
        "nn", None)
    flash_mod = getattr(cuda_nn, "flash_attention_cuda", None)
    cudnn_mod = getattr(cuda_nn, "cudnn_attention_cuda", None)
    f32_mod = getattr(cuda_nn, "fused_attention_f32_cuda", None)
    eff_mod = getattr(cuda_nn, "efficient_attention_cuda", None)
    det_fn = getattr(getattr(jt, "core", None),
                     "backend_deterministic_algorithms_enabled", None)
    deterministic = bool(training and det_fn is not None and det_fn())
    f32_stable = not training or (32 <= d <= 64 and d % 4 == 0)
    f32_admitted = (
        f32_mod is not None and q_dtype == "float32" and f32_stable
        and d <= getattr(f32_mod, "_MAX_HEAD_DIM", 256) and not deterministic
    )
    cudnn_admitted = (
        cudnn_mod is not None and q_dtype in ("float16", "bfloat16")
        and not deterministic
        and (not training or d >= 32)
        and (getattr(cudnn_mod, "_state", {}).get("library", True) is not None
             or (training and q_dtype == "bfloat16"
                 and ((d == 64 and cudnn_mod._fa2_sm80_available(dev_id))
                      or (d == 128 and cudnn_mod._fa2_ampere_ada_available(dev_id)))))
    )

    if grouped:
        allowed = []
        known = []
        if flash_mod is not None:
            pair = (flash_mod._bf16_mma_fa2_gqa_cuda,
                    flash_mod._bf16_mma_fa2_gqa_supports)
            known.append(pair)
            allowed.append((*pair, not training and q_dtype == "bfloat16"))
        if cudnn_mod is not None:
            pair = (cudnn_mod._cudnn_fused_attention_gqa, cudnn_mod._supports)
            known.append(pair)
            allowed.append((*pair, cudnn_admitted))
        if f32_mod is not None:
            pair = (f32_mod._fused_attention_f32_gqa, f32_mod._supports)
            known.append(pair)
            allowed.append((*pair, f32_admitted))
        return ("nn.fused_attention_gqa", allowed, known, flash_mod, f32_mod,
                False, f32_stable)

    if _getenv("JITTOR_EFFICIENT_ATTN_SRC"):
        return None
    sdpa_entries = _dispatch_module._candidates("nn.scaled_dot_product_attention", "cuda")
    if len(sdpa_entries) > 1:
        return None
    if sdpa_entries:
        sdpa_entry = sdpa_entries[0]
        if (flash_mod is None
                or sdpa_entry.implementation is not flash_mod._flash_scaled_dot_product_attention
                or sdpa_entry.supports is not None
                or sdpa_entry.runtime_modes is not None):
            return None
        fa_dtype = flash_mod._DTYPES.get(q_dtype)
        fa_template = flash_mod._template_dim(d)
        if fa_dtype is not None and fa_template is not None:
            # Frontend-only rejections (e.g. short_square_math, short_training_math,
            # no_training_backend, or template mismatches) leave the native bridge
            # able to invoke an external flash_attn_func that may decline dynamically.
            # Only bypass when the bridge itself is disabled or proved unavailable
            # under the guarded loader token.
            loader = flash_mod._bridge()
            if loader.enabled() and (
                    loader.required()
                    or not loader.known_unavailable(fa_template, fa_dtype)):
                return None
    min_arch = min(map(int, archs)) if archs else 0
    # In this FP16 d=64 window, short_attention_cuda inspects pending RoPE
    # producers dynamically, so neither it nor lower-priority providers can
    # bypass predicate evaluation.
    fp16_rope_dynamic = (
        q_dtype == "float16" and not training and d == 64
        and lq >= 64 and lk >= 64
        and b * h * ((lq + 63) // 64) >= 32
        and (lq < 256 or lk < 256 or min_arch >= 90)
    )
    allowed = []
    known = []
    if eff_mod is not None:
        known.append((eff_mod._efficient_attention, eff_mod._supports))
    if flash_mod is not None:
        bf16_pair = (flash_mod._bf16_mma_fa2_cuda, flash_mod._bf16_mma_fa2_supports)
        enc_pair = (flash_mod._lazy_fast_encoder_attention_cuda,
                    flash_mod._lazy_fast_encoder_attention_supports)
        known.extend((bf16_pair, enc_pair))
        allowed.append((*bf16_pair, not training and q_dtype == "bfloat16"))
        allowed.append((*enc_pair,
                        not training and q_dtype in ("float32", "float16")
                        and not fp16_rope_dynamic))
    if cudnn_mod is not None:
        pair = (cudnn_mod._cudnn_fused_attention_auto, cudnn_mod._supports)
        known.append(pair)
        allowed.append((*pair, cudnn_admitted and not fp16_rope_dynamic))
    if f32_mod is not None:
        pair = (f32_mod._fused_attention_f32, f32_mod._supports)
        known.append(pair)
        allowed.append((*pair, f32_admitted))
    return ("nn.fused_attention", allowed, known, flash_mod, f32_mod,
            fp16_rope_dynamic, f32_stable)


def _select_stock_fused_route(query, key, value, q_shape, k_shape, v_shape,
                              q_dtype, is_causal, scale, enable_gqa,
                              precision_options, training, archs, flags,
                              *, grouped=False):
    """Invocation-locally select a stock unmasked CUDA fused provider by
    inspecting candidate identities before evaluating any predicate, so custom
    or dynamically-gated predicates are never invoked a second time.
    """
    if (len(q_shape) != 4 or q_shape[2] == 1
            or q_dtype not in ("float32", "float16", "bfloat16")):
        return None
    policy = _stock_fused_policy(
        q_shape, k_shape, v_shape, q_dtype, training, archs, grouped=grouped,
        dev_id=getattr(query, "device_id", -1))
    if policy is None:
        return None
    op, allowed, known, flash_mod, f32_mod, fp16_rope_dynamic, f32_stable = policy
    if grouped:
        args = (query, key, value)
        kwargs = {"attn_mask": None, "dropout_p": 0.0,
                  "is_causal": is_causal, "scale": scale}
    else:
        if flags.no_grad and not (
                query.is_finished and key.is_finished and value.is_finished):
            pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
        else:
            pq, pk, pv, pscale = query, key, value, scale
        args = (pq, pk, pv)
        kwargs = {"attn_mask": None, "dropout_p": 0.0,
                  "is_causal": is_causal, "scale": pscale}
        if not enable_gqa and precision_options:
            kwargs.update(precision_options)
    for entry in _dispatch_module._candidates(op, "cuda"):
        if entry.dtypes is not None or entry.runtime_modes is not None:
            return None
        if not any(entry.implementation is impl and entry.supports is sup
                   for impl, sup in known):
            return None
        if (flash_mod is not None
                and entry.supports is flash_mod._lazy_fast_encoder_attention_supports
                and fp16_rope_dynamic):
            return None
        if f32_mod is not None and entry.supports is f32_mod._supports and not f32_stable:
            return None
        if entry.supports(*args, **kwargs):
            for stock_impl, stock_supports, eligible in allowed:
                if (entry.implementation is stock_impl
                        and entry.supports is stock_supports):
                    return stock_impl if eligible else None
            return None
    return None

def _sdpa_capture_active(flags=None):
    from jittor._runtime import step_capture as _sc
    fl = jt.flags if flags is None else flags
    return bool(fl.keep_graph == 2 or _sc.tracing() or jt.core.graph_capture_active())


def _route_key(query, key, value, attn_mask, dropout_p, is_causal, scale,
               enable_gqa, backend, metadata, archs, training):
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
            flags.no_grad, training, _sdpa_capture_active(flags),
            id(hook), _dispatch_module.generation, _env_state["epoch"], token)


_autocast_dtype_fn = None
_autocast_state_ref = None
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
    global _FAST_LAST_SDPA
    with _ROUTES_LOCK:
        _ROUTES.clear()
        _FAST_LAST_SDPA = None
    cuda = ctx.target_namespace.backends.cuda
    _cuda_backends_cache = (ctx, cuda)
    return cuda


_NO_VIABLE_SDPA = (
    "No viable backend for scaled_dot_product_attention was found. This is likely "
    "due to turning off both the math kernel and the fused kernels."
)


def _cpu_flash_eligible(q, k, v, mask, dropout, gqa):
    if dropout or any(t.dim() != 4 or not t.shape[2] or t.stride(-1) != 1 for t in (q, k, v)):
        return False
    if not (q.shape[0] == k.shape[0] == v.shape[0] and q.shape[-1] == k.shape[-1] == v.shape[-1]):
        return False
    hq, hk, hv = q.shape[1], k.shape[1], v.shape[1]
    if hk != hv or (hq != hk and not (gqa and hk and hq % hk == 0)):
        return False
    return mask is None or (mask.dim() in (2, 4) and not mask.requires_grad)


def _requested_attention(query, key, value, mask, dropout, causal, scale, gqa, precision,
                         policy, q_shape, backend, causal_alignment="top_left"):
    """Honor explicit backend policies before consulting cached automatic routes."""
    flash, efficient, math, cudnn = policy
    if not any(policy):
        raise RuntimeError(_NO_VIABLE_SDPA)
    if backend == "cpu":
        # CPU Flash and math share Jittor's native CPU implementation. Only
        # enforce Flash limitations when the caller has disabled math.
        if not math:
            if not flash:
                raise RuntimeError(_NO_VIABLE_SDPA)
            if not _cpu_flash_eligible(query, key, value, mask, dropout, gqa):
                raise RuntimeError("No available kernel.  Aborting execution.")
        if causal_alignment == "bottom_right" and causal and mask is None and q_shape[-2] != key.shape[-2]:
            mask = _bottom_right_causal_mask(query, q_shape[-2], key.shape[-2])
            causal = False
        return _native_attention_dispatch(
            query, key, value, mask, dropout, causal, scale, gqa, use_fused=False, **precision)
    sf = 1./_math.sqrt(int(q_shape[-1])) if scale is None else scale
    if _SDP_PRIORITY_ORDER != _DEFAULT_SDP_PRIORITY_ORDER:
        eff_mask = mask
        eff_causal = causal
        if causal_alignment == "bottom_right" and causal and mask is None \
                and int(q_shape[-2]) > 0 and int(q_shape[-2]) != int(key.shape[-2]):
            eff_mask = _bottom_right_causal_mask(query, q_shape[-2], key.shape[-2])
            eff_causal = False
        for backend_id in _SDP_PRIORITY_ORDER:
            if backend_id == 1 and flash:
                prev_miss = getattr(_ROUTE_TLS, "miss", None)
                try:
                    output = _try_flash_scaled_dot_product_attention(
                        query, key, value, mask, dropout, causal, sf, enable_gqa=gqa,
                        allow_math_fallback=False, causal_alignment=causal_alignment)
                finally:
                    _ROUTE_TLS.miss = prev_miss
                if output is not None:
                    return output
            elif backend_id == 2 and efficient:
                output = _dispatch_module.try_dispatch(
                    'nn.memory_efficient_attention', query, key, value,
                    attn_mask=eff_mask, dropout_p=dropout, is_causal=eff_causal,
                    scale=scale, enable_gqa=gqa, **precision)
                if output is not None:
                    return output
            elif backend_id == 3 and cudnn:
                output = _dispatch_module.try_dispatch(
                    'nn.cudnn_attention', query, key, value,
                    attn_mask=eff_mask, dropout_p=dropout, is_causal=eff_causal,
                    scale=scale, enable_gqa=gqa, **precision)
                if output is not None:
                    return output
            elif backend_id == 0 and math:
                return _native_attention_dispatch(
                    query, key, value, eff_mask, dropout, eff_causal, scale, gqa,
                    use_fused=False, **precision)
        raise RuntimeError('No available kernel for the requested SDPA backends')
    if flash:
        prev_miss = getattr(_ROUTE_TLS, "miss", None)
        try:
            output = _try_flash_scaled_dot_product_attention(
                query, key, value, mask, dropout, causal, sf, enable_gqa=gqa,
                allow_math_fallback=math, causal_alignment=causal_alignment)
        finally:
            _ROUTE_TLS.miss = prev_miss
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
                                       enable_gqa, causal_alignment, backend,
                                       _decode_attempted=False):
    if attn_mask is not None:
        if causal_mask_rewrite(query, key, attn_mask, is_causal):
            # The mask states exactly what `is_causal` states, and every backend
            # runs the latter more cheaply: cuDNN one engine call instead of a
            # score-sized bias. Decided here, before the flash hook and the native
            # call, because either can answer first. `causal_mask_rewrite` keeps
            # Ascend out of it: the verdict's host read defeats that backend's
            # graph replay (35.5 -> 84 ms a qwen3 prefill, device 4.5 ms better).
            attn_mask, is_causal = None, True
        elif (causal_alignment == "top_left"
              and padded_causal_mask_rewrite(
                  query, key, attn_mask, is_causal, value=value)):
            # Static KV-cache prefill: keys at index >= Lq are masked out and
            # [:Lq] is strictly lower-triangular. Unwrap any repeat_kv before
            # slicing so GQA kernels read the compact KV prefix directly.
            k_len = int(key.shape[-2])
            if not enable_gqa:
                rk, rv = _repeated_heads(key), _repeated_heads(value)
                if (rk is not None and rv is not None and rk[1] == rv[1]
                        and len(rk[0].shape) == 4 and len(rv[0].shape) == 4
                        and int(rk[0].shape[-2]) == k_len
                        and int(rv[0].shape[-2]) == k_len
                        and int(rk[0].shape[1]) == int(rv[0].shape[1])
                        and int(rk[0].shape[1]) > 0
                        and int(query.shape[1]) % int(rk[0].shape[1]) == 0):
                    key, value, enable_gqa = rk[0], rv[0], True
            q_len = int(query.shape[-2])
            key = key[:, :, :q_len, :]
            value = value[:, :, :q_len, :]
            attn_mask, is_causal = None, True
    cuda = _get_cuda_backends()
    flash_enabled = cuda.flash_sdp_enabled()
    efficient = cuda.mem_efficient_sdp_enabled()
    math = cuda.math_sdp_enabled()
    cudnn = cuda.cudnn_sdp_enabled()
    default_policy = flash_enabled and efficient and math and cudnn and (_SDP_PRIORITY_ORDER == _DEFAULT_SDP_PRIORITY_ORDER)
    q_shape = query.shape
    k_shape = None
    if (causal_alignment == "top_left" and len(q_shape) == 4
            and q_shape[2] == 1 and default_policy):
        k_shape = key.shape
        if len(k_shape) == 4 and (k_shape[2] > 1 or backend == 'rocm'):
            if not _decode_attempted and _FAST_SDPA_DECODE is not None and not dropout_p and backend == "cuda":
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
    q_dt_raw = query.dtype
    q_dtype = _jittor_dtype_name(q_dt_raw)
    precision_options = (
        {"allow_reduced_precision": True}
        if q_dtype == "bfloat16" or (q_dtype == "float16" and rocm_backend) else {}
    )
    if not default_policy:
        return _requested_attention(query, key, value, attn_mask, dropout_p,
                                    is_causal, scale, enable_gqa, precision_options,
                                    (flash_enabled, efficient, math, cudnn),
                                    q_shape, backend, causal_alignment)
    q_shape = tuple(q_shape)
    k_shape = tuple(key.shape if k_shape is None else k_shape)
    v_shape = tuple(value.shape)
    k_dtype = q_dtype if key.dtype == q_dt_raw else _jittor_dtype_name(key.dtype)
    v_dtype = q_dtype if value.dtype == q_dt_raw else _jittor_dtype_name(value.dtype)
    flags = jt.flags
    archs = tuple(getattr(flags, "cuda_archs", None) or ())
    hopper, sm90 = _architecture(archs)
    ambient = backend
    if backend == "cuda" and flags.use_cuda and _backend_hooks is _REGISTRY_HOOKS:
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
    training = False if flags.no_grad else _output_requires_grad(query, key, value)
    hopper_inference = hopper and not training
    if causal_alignment == "top_left" and not hopper_inference and ambient == backend:
        route_key = _route_key(query, key, value, attn_mask, dropout_p,
                               is_causal, scale, enable_gqa, backend, metadata,
                               archs, training)
    route = _ROUTES.get(route_key) if route_key is not None else None
    if route is not None:
        miss, cast, direct = route
        if cast:
            _sdpa_flash_cast(cast)
        _record_flash_miss(miss)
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
        elif direct is not None:
            if enable_gqa and (k_shape[-3] != q_shape[-3] or v_shape[-3] != q_shape[-3]):
                out = direct(query, key, value, attn_mask=None, dropout_p=0.0,
                             is_causal=is_causal, scale=scale)
                if out is not None:
                    return out
                _demote_direct_route(route_key, route, training)
            elif enable_gqa or (
                    (key.is_finished or key._producer_name() not in _POSSIBLE_REPEAT)
                    and (value.is_finished or value._producer_name() not in _POSSIBLE_REPEAT)):
                if flags.no_grad and not (
                        query.is_finished and key.is_finished and value.is_finished):
                    pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
                else:
                    pq, pk, pv, pscale = query, key, value, scale
                out = direct(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                             is_causal=is_causal, scale=pscale,
                             **({} if enable_gqa else precision_options))
                if out is not None:
                    return out
                _demote_direct_route(route_key, route, training)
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
    prev_miss = getattr(_ROUTE_TLS, "miss", None)
    _ROUTE_TLS.miss = None
    try:
        flash = _try_flash_scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal,
            scale_factor, enable_gqa=enable_gqa, causal_alignment=causal_alignment,
            metadata=metadata, backend_token=route_key[-1] if route_key else None)
        miss = getattr(_ROUTE_TLS, "miss", None)
    finally:
        _ROUTE_TLS.miss = prev_miss
    if flash is not None:
        return flash
    if causal_alignment == "bottom_right" and is_causal and attn_mask is None \
            and int(q_shape[-2]) > 0 and int(q_shape[-2]) != int(k_shape[-2]):
        attn_mask = _bottom_right_causal_mask(query, q_shape[-2], k_shape[-2])
        is_causal = False
    grouped = bool(
        enable_gqa and len(q_shape) >= 3 and len(k_shape) >= 3 and len(v_shape) >= 3
        and (k_shape[-3] != q_shape[-3] or v_shape[-3] != q_shape[-3])
    )
    can_try_direct = (
        route_key is not None and miss in _STABLE_MISSES
        and backend == "cuda" and attn_mask is None and not dropout_p
        and len(q_shape) == 4 and q_shape[2] != 1
        and (not callable(hook) or getattr(hook, "torch_frontend_loads_directly", False))
    )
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
    # Direct fused selection is computed invocation-locally by inspecting stock
    # CUDA candidates rather than reading shared native slots, and only
    # committed while generation, environment epoch and loader token hold.
    if (route_key is not None and miss in _STABLE_MISSES
            and (not callable(hook) or getattr(hook, "torch_frontend_loads_directly", False))
            and _dispatch_module.generation == route_key[-3]
            and _env_state["epoch"] == route_key[-2]):
        direct = None
        if can_try_direct:
            direct = _select_stock_fused_route(
                query, key, value, q_shape, k_shape, v_shape, q_dtype,
                is_causal, scale, enable_gqa, precision_options, training,
                archs, flags, grouped=grouped)
        if (_dispatch_module.generation == route_key[-3]
                and _env_state["epoch"] == route_key[-2]):
            cast = None
            if q_dtype == "float32" and miss in (
                    "no_backend", "no_training_backend", "short_training_math"):
                cast = "float32_to_%s" % _sdpa_flash_float32_cast_target()
            _remember_route(route_key, (miss, cast, direct))
    return out


def scaled_dot_product_attention(query, key, value, attn_mask=None,
                                 dropout_p=0.0, is_causal=False,
                                 scale=None, enable_gqa=False, **kw):
    global _autocast_dtype_fn, _autocast_state_ref
    ac_st = _autocast_state_ref
    if ac_st is None:
        from ...amp import autocast_dtype as _ac_fn, _autocast_state as ac_st
        _autocast_dtype_fn = _ac_fn
        _autocast_state_ref = ac_st
    decode_attempted = False
    if (not kw and attn_mask is None and not dropout_p
            and _IS_ACL_BUILD and not ac_st.order):
        acl_sdpa = getattr(jt.core, "_acl_eager_sdpa", None)
        if acl_sdpa is not None:
            flags = jt.flags
            if (flags.use_cuda and flags.no_grad and not flags.amp_reg
                    and _dispatch_module.dispatch_context is _NATIVE_DISPATCH_CONTEXT
                    and _dispatch_module.select_kernel is _NATIVE_SELECT_KERNEL
                    and _REGISTRY_HOOKS.dispatch_context is _NATIVE_DISPATCH_CONTEXT
                    and _backend_hooks is _REGISTRY_HOOKS
                    and _backend_hooks.__dict__.get("acl_scaled_dot_product_attention") is None
                    and (scale is None or type(scale) in (int, float))):
                cuda = _get_cuda_backends()
                if (cuda.flash_sdp_enabled is _DEF_FLASH_SDP
                        and cuda.mem_efficient_sdp_enabled is _DEF_MEM_EFF_SDP
                        and cuda.math_sdp_enabled is _DEF_MATH_SDP
                        and cuda.cudnn_sdp_enabled is _DEF_CUDNN_SDP
                        and _SDP_BACKEND_FLAGS["flash"]
                        and _SDP_BACKEND_FLAGS["mem_efficient"]
                        and _SDP_BACKEND_FLAGS["math"]
                        and _SDP_BACKEND_FLAGS["cudnn"]
                        and _SDP_PRIORITY_ORDER == _DEFAULT_SDP_PRIORITY_ORDER):
                    _Var = jt.Var
                    if (isinstance(query, _Var) and isinstance(key, _Var) and isinstance(value, _Var)
                            and len(query.shape) == 4 and len(key.shape) == 4 and len(value.shape) == 4
                            and (enable_gqa or (query.shape[1] == key.shape[1] == value.shape[1]))):
                        head_dim = int(query.shape[-1])
                        if 16 <= head_dim <= 256 and (head_dim % 16) == 0:
                            scale_f = float(scale) if scale is not None else (head_dim ** -0.5)
                            acl_out = acl_sdpa(query, key, value, scale_f, bool(is_causal))
                            if acl_out is not None:
                                _sdpa_flash_hit("acl_flash_attention_score_v1")
                                return acl_out
    global _FAST_LAST_SDPA
    if (not kw and attn_mask is None and not dropout_p
            and _IS_PURE_CUDA_BUILD and not ac_st.order):
        flags = jt.flags
        if flags.use_cuda and not flags.amp_reg:
            _Var = jt.Var
            if (isinstance(query, _Var) and isinstance(key, _Var) and isinstance(value, _Var)
                    and query.placement_backend == 1 and key.placement_backend == 1
                    and value.placement_backend == 1):
                cuda = _get_cuda_backends()
                if (cuda.flash_sdp_enabled is _DEF_FLASH_SDP
                        and cuda.mem_efficient_sdp_enabled is _DEF_MEM_EFF_SDP
                        and cuda.math_sdp_enabled is _DEF_MATH_SDP
                        and cuda.cudnn_sdp_enabled is _DEF_CUDNN_SDP
                        and _SDP_BACKEND_FLAGS["flash"]
                        and _SDP_BACKEND_FLAGS["mem_efficient"]
                        and _SDP_BACKEND_FLAGS["math"]
                        and _SDP_BACKEND_FLAGS["cudnn"]
                        and _SDP_PRIORITY_ORDER == _DEFAULT_SDP_PRIORITY_ORDER
                        and _dispatch_module.dispatch_context is _NATIVE_DISPATCH_CONTEXT
                        and _REGISTRY_HOOKS.dispatch_context is _NATIVE_DISPATCH_CONTEXT):
                    q_shape = query.shape
                    # 1-slot hot hit for repeated no-grad non-decode CUDA fused attention
                    # (avoids rebuilding the 21-tuple route key and re-checking supports()).
                    fast_last = _FAST_LAST_SDPA
                    if (fast_last is not None and _ROUTES and flags.no_grad and not enable_gqa
                            and (scale is None or type(scale) in (int, float))
                            and _env_state["watching"]
                            and _backend_hooks is _REGISTRY_HOOKS
                            and _architecture is _DEF_ARCHITECTURE
                            and query.is_finished and key.is_finished and value.is_finished
                            and not _sdpa_capture_active(flags)):
                        (e_route_key, e_route, e_qshape, e_kshape, e_vshape, e_qdt_raw,
                         e_causal, e_scale, e_fdev, e_qdev, e_kdev, e_vdev, e_gen, e_epoch,
                         e_token, e_archs, e_math, e_miss, e_direct, e_fa_mod,
                         e_seq_major, e_prec) = fast_last
                        if (_ROUTES.get(e_route_key) is e_route
                                and bool(is_causal) == e_causal and scale == e_scale
                                and _dispatch_module.generation == e_gen
                                and _env_state["epoch"] == e_epoch
                                and flags.device_id == e_fdev
                                and flags.cuda_kernel_math == e_math
                                and query.device_id == e_qdev
                                and key.device_id == e_kdev
                                and value.device_id == e_vdev
                                and (query.dtype is e_qdt_raw or query.dtype == e_qdt_raw)
                                and (key.dtype is e_qdt_raw or key.dtype == e_qdt_raw)
                                and (value.dtype is e_qdt_raw or value.dtype == e_qdt_raw)
                                and len(q_shape) == 4
                                and q_shape[0] == e_qshape[0] and q_shape[1] == e_qshape[1]
                                and q_shape[2] == e_qshape[2] and q_shape[3] == e_qshape[3]
                                and key.shape == e_kshape and value.shape == e_vshape
                                and tuple(getattr(flags, "cuda_archs", None) or ()) == e_archs
                                and jt.core.dispatch_context(())[0] == "cuda"
                                and _flash_loader().backend_cache_token() == e_token):
                            _record_flash_miss(e_miss)
                            out = None
                            if e_fa_mod is not None:
                                live_sdpa = getattr(e_fa_mod, "_BACKEND_SDPA", None)
                                if live_sdpa is not None:
                                    out = live_sdpa(query, key, value, e_causal, e_seq_major, scale)
                            if out is None:
                                out = e_direct(query, key, value, attn_mask=None, dropout_p=0.0,
                                               is_causal=is_causal, scale=scale, **e_prec)
                            if out is not None:
                                return out
                            _FAST_LAST_SDPA = None
                    if len(q_shape) == 4:
                        q_len = q_shape[2]
                        k_shape = key.shape
                        v_shape = value.shape
                        # Ultra-fast decode entry (q_len == 1, k_len > 1)
                        if (q_len == 1 and len(k_shape) == 4 and len(v_shape) == 4
                                and k_shape[2] > 1 and _FAST_SDPA_DECODE is not None):
                            gen = _dispatch_module.generation
                            impl = _DEFAULT_SDPA_DECODE_IMPL
                            if impl is None:
                                impl = _get_default_sdpa_decode_impl()
                            if _DECODE_SOLE_CACHE[0] == gen and _DECODE_SOLE_CACHE[1] is impl:
                                sole_ok = _DECODE_SOLE_CACHE[2]
                            else:
                                sole_ok = _dispatch_module._sole_default("nn.sdpa_decode", impl)
                                _DECODE_SOLE_CACHE[0] = gen
                                _DECODE_SOLE_CACHE[1] = impl
                                _DECODE_SOLE_CACHE[2] = sole_ok
                            if sole_ok:
                                decode_attempted = True
                                decoded = _FAST_SDPA_DECODE(
                                    query, key, value, None, 0.0, bool(is_causal), scale,
                                    bool(enable_gqa), impl)
                                if decoded is not None:
                                    return decoded
                        # Ultra-fast cached non-decode route hit (pre-Hopper / watched env)
                        elif (q_len > 1 and len(k_shape) == 4 and len(v_shape) == 4
                                and _env_state["watching"]
                                and _backend_hooks is _REGISTRY_HOOKS
                                and _architecture is _DEF_ARCHITECTURE
                                and (scale is None or type(scale) in (int, float))
                                and (not is_causal or q_len == k_shape[2])
                                and jt.core.dispatch_context(())[0] == "cuda"):
                            raw_archs = getattr(flags, "cuda_archs", None) or ()
                            archs = tuple(raw_archs)
                            if _ARCH_CACHE[0] == archs:
                                hopper = _ARCH_CACHE[1][0]
                            else:
                                arch_pair = _DEF_ARCHITECTURE(archs)
                                _ARCH_CACHE[0] = archs
                                _ARCH_CACHE[1] = arch_pair
                                hopper = arch_pair[0]
                            no_grad = flags.no_grad
                            training = False if no_grad else _output_requires_grad(query, key, value)
                            if not (hopper and not training):
                                token = _flash_loader().backend_cache_token()
                                if token is not None:
                                    q_dt_raw = query.dtype
                                    q_dt = _fast_dt_str(q_dt_raw)
                                    k_dt = q_dt if (key.dtype is q_dt_raw or key.dtype == q_dt_raw) else _fast_dt_str(key.dtype)
                                    v_dt = q_dt if (value.dtype is q_dt_raw or value.dtype == q_dt_raw) else _fast_dt_str(value.dtype)
                                    q_shape_t = tuple(q_shape)
                                    k_shape_t = tuple(k_shape)
                                    v_shape_t = tuple(v_shape)
                                    gen = _dispatch_module.generation
                                    hook = _cuda_attention_hook(gen, "cuda")
                                    sig = (q_shape_t, k_shape_t, v_shape_t, q_dt, k_dt, v_dt)
                                    _capturing = _sdpa_capture_active(flags)
                                    env_epoch = _env_state["epoch"]
                                    cur_fdev = flags.device_id
                                    cur_math = flags.cuda_kernel_math
                                    route_key = (
                                        sig, None, bool(is_causal), scale, bool(enable_gqa),
                                        "cuda", archs, cur_fdev,
                                        1, query.device_id, 1, key.device_id, 1, value.device_id,
                                        no_grad, training, _capturing,
                                        id(hook), gen, env_epoch, token,
                                    )
                                    route = _ROUTES.get(route_key)
                                    if route is not None:
                                        miss, cast, direct = route
                                        if cast:
                                            _sdpa_flash_cast(cast)
                                        _record_flash_miss(miss)
                                        if direct is not None:
                                            if enable_gqa and (k_shape_t[-3] != q_shape_t[-3] or v_shape_t[-3] != q_shape_t[-3]):
                                                out = None
                                                if training:
                                                    fast_verified = getattr(direct, "_jt_fast_verified", None)
                                                    if fast_verified is not None:
                                                        out = fast_verified(
                                                            query, key, value, is_causal, scale, True,
                                                            q_shape_t, k_shape_t, False, q_dt_raw, 1, query.device_id)
                                                if out is None:
                                                    out = direct(query, key, value, attn_mask=None, dropout_p=0.0,
                                                                 is_causal=is_causal, scale=scale)
                                                if out is not None:
                                                    return out
                                                _demote_direct_route(route_key, route, training)
                                            elif enable_gqa or (
                                                    (key.is_finished or key._producer_name() not in _POSSIBLE_REPEAT)
                                                    and (value.is_finished or value._producer_name() not in _POSSIBLE_REPEAT)):
                                                if no_grad and not (
                                                        query.is_finished and key.is_finished and value.is_finished):
                                                    pq, pk, pv, pscale = _peel_attention_qkv_views(query, key, value, scale)
                                                else:
                                                    pq, pk, pv, pscale = query, key, value, scale
                                                out = None
                                                if training:
                                                    fast_verified = getattr(direct, "_jt_fast_verified", None)
                                                    if fast_verified is not None:
                                                        out = fast_verified(
                                                            pq, pk, pv, is_causal, pscale, bool(enable_gqa),
                                                            q_shape_t, k_shape_t, False, q_dt_raw, 1, query.device_id)
                                                if out is None:
                                                    precision_options = {"allow_reduced_precision": True} if q_dt == "bfloat16" else {}
                                                    out = direct(pq, pk, pv, attn_mask=None, dropout_p=0.0,
                                                                 is_causal=is_causal, scale=pscale,
                                                                 **({} if enable_gqa else precision_options))
                                                if out is not None:
                                                    if (no_grad and not training and not enable_gqa
                                                            and not _capturing and not cast
                                                            and q_dt == k_dt == v_dt
                                                            and query.is_finished and key.is_finished and value.is_finished):
                                                        if not _FAST_BF16_MMA_REF[0]:
                                                            _FAST_BF16_MMA_REF[0] = True
                                                            _cnn = getattr(
                                                                getattr(getattr(getattr(jt, "backends", None), "cuda", None),
                                                                        "kernels", None),
                                                                "nn", None)
                                                            _fa_c = getattr(_cnn, "flash_attention_cuda", None)
                                                            if _fa_c is not None:
                                                                _FAST_BF16_MMA_REF[1] = getattr(_fa_c, "_bf16_mma_fa2_cuda", None)
                                                                _FAST_BF16_MMA_REF[2] = _fa_c
                                                        e_fa_mod = None
                                                        e_seq_major = (q_shape_t[1] > 1 and q_shape_t[2] > 1)
                                                        if (direct is _FAST_BF16_MMA_REF[1]
                                                                and _FAST_BF16_MMA_REF[2] is not None
                                                                and q_dt == "bfloat16"
                                                                and q_shape_t[3] in (64, 128)
                                                                and k_shape_t[1] == v_shape_t[1]
                                                                and k_shape_t[2] == v_shape_t[2]
                                                                and k_shape_t[3] == q_shape_t[3]
                                                                and v_shape_t[3] == q_shape_t[3]):
                                                            b0, h0, lq0, d0 = q_shape_t
                                                            lk0 = k_shape_t[2]
                                                            if d0 == 128:
                                                                q_blocks_128 = (lq0 + 31) // 32
                                                                if not (b0 * h0 * q_blocks_128 < 96 and lk0 >= 256):
                                                                    e_fa_mod = _FAST_BF16_MMA_REF[2]
                                                            elif d0 == 64:
                                                                q_blocks_64 = (lq0 + 63) // 64
                                                                tot64 = b0 * h0 * q_blocks_64
                                                                nt64 = (lk0 + 63) // 64
                                                                split64 = (not is_causal and lk0 >= 512 and (
                                                                    (tot64 <= 192 and nt64 >= 6)
                                                                    or (tot64 <= 512 and (tot64 % 128) != 0
                                                                        and (tot64 % 128) <= 64 and nt64 >= 4)))
                                                                if not split64:
                                                                    e_fa_mod = _FAST_BF16_MMA_REF[2]
                                                        if (_dispatch_module.generation == gen
                                                                and _env_state["epoch"] == env_epoch
                                                                and _env_state["watching"]
                                                                and _backend_hooks is _REGISTRY_HOOKS
                                                                and _architecture is _DEF_ARCHITECTURE
                                                                and _ROUTES.get(route_key) is route
                                                                and flags.device_id == cur_fdev
                                                                and flags.cuda_kernel_math == cur_math
                                                                and tuple(getattr(flags, "cuda_archs", None) or ()) == archs
                                                                and _flash_loader().backend_cache_token() == token):
                                                            _prec = {"allow_reduced_precision": True} if q_dt == "bfloat16" else {}
                                                            _FAST_LAST_SDPA = (
                                                                route_key, route, q_shape_t, k_shape_t, v_shape_t, q_dt_raw,
                                                                bool(is_causal), scale, cur_fdev,
                                                                query.device_id, key.device_id, value.device_id,
                                                                gen, env_epoch, token, archs, cur_math,
                                                                miss, direct, e_fa_mod, e_seq_major, _prec,
                                                            )
                                                    return out
                                                _demote_direct_route(route_key, route, training)
                                        precision_options = {"allow_reduced_precision": True} if q_dt == "bfloat16" else {}
                                        return _native_scaled_dot_product_attention(
                                            query, key, value, attn_mask=None, dropout_p=0.0,
                                            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                                            **precision_options)
    causal_alignment = kw.pop("_causal_alignment", "top_left")
    if kw:
        unexpected = ", ".join(repr(key) for key in sorted(kw))
        raise TypeError(
            "scaled_dot_product_attention() got unexpected keyword argument(s): %s"
            % unexpected)
    if attn_mask is not None and getattr(attn_mask, "_is_torch_causal_bias", False):
        if is_causal:
            raise ValueError("CausalBias should not be used with causal=True")
        cb_variant = int(attn_mask.variant)
        if attn_mask.seq_len_q == attn_mask.seq_len_kv or cb_variant == 1:
            attn_mask = None
            is_causal = True
        elif cb_variant == 2:
            attn_mask = attn_mask._materialize(query.device)
            is_causal = False
        else:
            raise ValueError(
                f"CausalBias.variant must be a CausalVariant type, but found: {attn_mask.variant}"
            )
    if is_causal and attn_mask is not None:
        raise RuntimeError(
            "Explicit attn_mask should not be set when is_causal=True")
    ac_dtype = _autocast_dtype_fn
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
        scale, enable_gqa, causal_alignment, backend,
        _decode_attempted=decode_attempted)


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
    global _cuda_backends_cache, _FAST_LAST_SDPA
    _cuda_backends_cache = (None, None)
    with _ROUTES_LOCK:
        _ROUTES.clear()
        _FAST_LAST_SDPA = None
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
