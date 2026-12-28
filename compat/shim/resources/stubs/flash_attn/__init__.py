"""A jittor-backed `flash_attn` so `import flash_attn` works on the torch-shim.

If a project provides a native ``flashattn_jittor`` implementation, this package
will discover/compile it through Jittor's torch-extension shim and dispatch the
standard flash-attn API to that module.  The fused implementation stays outside
the Jittor repository.  Without such a module, this shim provides the public
entry points TRELLIS.2 (and most torch libraries) call, computed by splitting the
packed (var-len) tensors per segment via the `cu_seqlens` prefix-sums and running
jittor's `torch.nn.functional.scaled_dot_product_attention` on each segment, then
re-packing. Block-diagonal attention with NO cross-segment leakage, i.e.
numerically equivalent to the real flash-attn var-len kernels (standard,
un-fused SDPA math).

Layouts (matching the real flash_attn API):
  * var-len q/k/v : [total_tokens, H, C]      (tokens packed across the batch)
    - packed qkv  : [total_tokens, 3, H, C]
    - packed  kv  : [total_tokens, 2, H, C]
    - cu_seqlens  : [B+1] int32 prefix-sums; segment i is [cu[i], cu[i+1])
    output        : [total_tokens, H, Cv]
  * dense q/k/v   : [B, L, H, C]              (fixed length L)
    - packed qkv  : [B, L, 3, H, C]
    - packed  kv  : [B, L, 2, H, C]
    output        : [B, L, H, Cv]

Deployed by `jittor-torch-shim` like the torchvision/torchaudio stubs,
and also registered into `sys.modules['flash_attn']` by the torch shim package
body so the `PYTHONPATH=.../python` (no-deploy) dev flow works too.
"""
import os
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from jittor.compat.shim.backends import flash_attention as _flashattn_jittor
except Exception:  # pragma: no cover - fallback must remain import-safe
    _flashattn_jittor = None

__version__ = "2.7.4.post1"
_jittor_flash_attn_stub = True
_jittor_flash_attn_backend = "math"
_NATIVE_FUNCTION_CACHE = {}
_NATIVE_MISSING = object()
_TRUTHY = {"1", "true", "yes", "on"}

__all__ = [
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flashattn_jittor_backend",
    "flashattn_jittor_last_error",
    "is_flashattn_jittor_available",
]


def _native_function(name):
    """Return a flashattn_jittor entry point, or None for math fallback."""
    global _jittor_flash_attn_backend
    if _flashattn_jittor is None:
        if _native_required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but "
                "jittor.compat.shim.backends.flash_attention could not be imported"
            )
        _NATIVE_FUNCTION_CACHE[name] = (None, None)
        return None
    backend = _flashattn_jittor.load_backend()
    cached = _NATIVE_FUNCTION_CACHE.get(name, _NATIVE_MISSING)
    if cached is not _NATIVE_MISSING and cached[0] is backend:
        if backend is None and _flashattn_jittor.required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but native "
                "flashattn_jittor is unavailable: %s"
                % (_flashattn_jittor.last_error() or "unknown error")
            )
        current = getattr(backend, name, None) if backend is not None else None
        if cached[1] is current:
            return cached[1]
    if backend is None:
        _jittor_flash_attn_backend = _flashattn_jittor.backend_name()
        if _flashattn_jittor.required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but native "
                "flashattn_jittor is unavailable: %s"
                % (_flashattn_jittor.last_error() or "unknown error")
            )
        _NATIVE_FUNCTION_CACHE[name] = (None, None)
        return None
    _jittor_flash_attn_backend = _flashattn_jittor.backend_name()
    fn = getattr(backend, name, None)
    if callable(fn):
        _NATIVE_FUNCTION_CACHE[name] = (backend, fn)
        return fn
    if _flashattn_jittor.required():
        raise RuntimeError(
            "native flashattn_jittor backend %s does not provide %s"
            % (_jittor_flash_attn_backend, name)
        )
    _NATIVE_FUNCTION_CACHE[name] = (backend, None)
    return None


def _native_required():
    if _flashattn_jittor is not None:
        return bool(_flashattn_jittor.required())
    return any(
        str(os.environ.get(name) or "").strip().lower() in _TRUTHY
        for name in (
            "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
            "JITTOR_FLASHATTN_JITTOR_REQUIRED",
            "JITTOR_FLASH_ATTN_REQUIRED",
        )
    )


_DEFAULT_NATIVE_FUNCTION = _native_function


def _infer_native_capability(args):
    if not args:
        return None, None
    first = args[0]
    shape = getattr(first, "shape", None)
    if not shape:
        return None, None
    try:
        head_dim = int(shape[-1])
    except (TypeError, ValueError):
        return None, None
    if head_dim <= 0 or head_dim > 256:
        return None, None
    raw_dtype = getattr(first, "dtype", None)
    if raw_dtype is None:
        return None, None
    dtype_text = str(raw_dtype).lower()
    if "bfloat16" in dtype_text or dtype_text == "bf16":
        return head_dim, "bfloat16"
    if "float16" in dtype_text or dtype_text in ("fp16", "half"):
        return head_dim, "float16"
    if "float32" in dtype_text or dtype_text in ("fp32", "float"):
        cast_helper = getattr(_flashattn_jittor, "_float32_cast_target", None)
        if callable(cast_helper):
            target = cast_helper()
            if target in ("float16", "bfloat16"):
                return head_dim, target
    return None, None


def _native_function_for(name, head_dim, dtype):
    global _jittor_flash_attn_backend
    if _flashattn_jittor is None:
        return _native_function(name)
    loader = getattr(_flashattn_jittor, "load_backend_for", None)
    if head_dim is None or dtype is None or not callable(loader):
        return _native_function(name)
    backend, miss = loader(head_dim, dtype)
    if backend is None:
        _jittor_flash_attn_backend = _flashattn_jittor.backend_name()
        if _flashattn_jittor.required():
            raise RuntimeError(
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED is set, but native "
                "flashattn_jittor is unavailable: %s"
                % (_flashattn_jittor.last_error() or "unknown error")
            )
        return None
    _jittor_flash_attn_backend = _flashattn_jittor.backend_name()
    if miss in ("backend_head_dim", "backend_dtype") and _flashattn_jittor.required():
        raise RuntimeError(
            "native flashattn_jittor backend %s does not include capability "
            "(head_dim=%s, dtype=%s): %s"
            % (_jittor_flash_attn_backend, head_dim, dtype, miss)
        )
    fn = getattr(backend, name, None)
    if callable(fn):
        return fn
    if _flashattn_jittor.required():
        raise RuntimeError(
            "native flashattn_jittor backend %s does not provide %s"
            % (_jittor_flash_attn_backend, name)
        )
    return None


_FAST_NATIVE_CACHE = {}
_TENSOR_FRONTEND = None


def _call_native(name, *args, **kwargs):
    global _TENSOR_FRONTEND
    if _native_function is _DEFAULT_NATIVE_FUNCTION:
        fn = None
        if _flashattn_jittor is not None and args:
            first = args[0]
            shape = getattr(first, "shape", None)
            if shape:
                tok_fn = getattr(_flashattn_jittor, "backend_cache_token", None)
                tok = tok_fn() if tok_fn is not None else None
                if tok is not None:
                    ckey = (name, int(shape[-1]), getattr(first, "dtype", None))
                    entry = _FAST_NATIVE_CACHE.get(ckey)
                    if entry is not None and entry[0] == tok:
                        fn = entry[1]
                    else:
                        head_dim, dtype = _infer_native_capability(args)
                        fn = _native_function_for(name, head_dim, dtype)
                        tok2 = tok_fn()
                        if tok2 is not None:
                            if len(_FAST_NATIVE_CACHE) > 64:
                                _FAST_NATIVE_CACHE.clear()
                            _FAST_NATIVE_CACHE[ckey] = (tok2, fn)
                else:
                    head_dim, dtype = _infer_native_capability(args)
                    fn = _native_function_for(name, head_dim, dtype)
            else:
                fn = _native_function(name)
        else:
            head_dim, dtype = _infer_native_capability(args)
            fn = _native_function_for(name, head_dim, dtype)
    else:
        fn = _native_function(name)
    if fn is None:
        return None
    if args and isinstance(args[0], torch.Tensor):
        tf = _TENSOR_FRONTEND
        if tf is None:
            from jittor.compat.torch.frontend import tensor_frontend as tf
            _TENSOR_FRONTEND = tf
        # Extension factories must publish Torch tensors at this public API
        # boundary, including calls made outside a Module.forward scope.
        with tf(torch.Tensor, like=args[0], default_placement=False):
            out = fn(*args, **kwargs)
    else:
        out = fn(*args, **kwargs)
    if out is None and _native_required():
        raise RuntimeError(
            "native flashattn_jittor backend %s returned no output for %s"
            % (flashattn_jittor_backend(), name)
        )
    return out


def flashattn_jittor_backend():
    if _flashattn_jittor is None:
        return "math"
    return _flashattn_jittor.backend_name()


def flashattn_jittor_last_error():
    if _flashattn_jittor is None:
        return "jittor.compat.shim.backends.flash_attention could not be imported"
    return _flashattn_jittor.last_error()


def is_flashattn_jittor_available():
    return _flashattn_jittor is not None and _flashattn_jittor.is_available()


def _sdpa_segment(q, k, v, causal, softmax_scale, dropout_p):
    """q [Lq,H,Cq], k [Lk,H,C], v [Lk,H,Cv] -> [Lq,H,Cv] via one SDPA call.

    Treats the single segment as a batch of 1; SDPA wants [B,H,L,E]."""
    if q.shape[0] == 0:
        return torch.zeros((0, q.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
    # flash-attn accepts grouped-query attention: q may have more heads than
    # k/v, with each KV head shared by an integral group of query heads.
    import jittor as jt
    is_acl = bool(getattr(getattr(jt, "compiler", None), "has_acl", False))
    if (is_acl and not causal and (dropout_p is None or float(dropout_p) == 0.0)
            and str(q.dtype) in ("bfloat16", "float16", "torch.bfloat16", "torch.float16")
            and k.dtype == q.dtype and v.dtype == q.dtype
            and int(q.shape[2]) == int(k.shape[2]) == int(v.shape[2])
            and int(q.shape[2]) <= 512):
        h_q = int(q.shape[1])
        h_kv = int(k.shape[1])
        if h_kv == 0 or h_q % h_kv:
            raise ValueError("query heads must be an integer multiple of key/value heads")
        scale = float(softmax_scale) if softmax_scale is not None else (int(q.shape[2]) ** -0.5)
        from jittor.backends.acl.kernels.ops.flashattention_op import FusedInferAttentionACL
        q4 = q.unsqueeze(0).contiguous()
        k4 = k.unsqueeze(0).contiguous()
        v4 = v.unsqueeze(0).contiguous()
        return FusedInferAttentionACL(
            h_q, h_kv, scale, layout="BSND", sparse_mode=0,
        )(q4, k4, v4).squeeze(0)
    lq = int(q.shape[0])
    lk = int(k.shape[0])
    if lq == 0 or lk == 0:
        return _zero_with_grad_deps(
            (lq, int(q.shape[1]), int(v.shape[2])), q.dtype, q.device, q, k, v)
    use_gqa = False
    if q.shape[1] != k.shape[1]:
        if k.shape[1] == 0 or q.shape[1] % k.shape[1]:
            raise ValueError("query heads must be an integer multiple of key/value heads")
        if is_acl:
            use_gqa = True
        else:
            repeats = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
    # FlashAttention 2.x aligns causal masks to the bottom-right corner:
    # row i attends to col j <= i + (Lk - Lq). For Lq > Lk, leading (Lq - Lk)
    # rows have no valid keys and output exact zeros.
    if bool(causal) and lq != lk:
        if lq > lk:
            pad = lq - lk
            tail = _sdpa_segment(q[pad:], k, v, True, softmax_scale, dropout_p)
            zeros = _zero_with_grad_deps(
                (pad, int(q.shape[1]), int(v.shape[2])), q.dtype, q.device, q[:pad])
            return torch.cat([zeros, tail], dim=0)
        q_idx = torch.arange(lq, device=q.device).unsqueeze(1)
        k_idx = torch.arange(lk, device=q.device).unsqueeze(0)
        br_mask = (k_idx <= (q_idx + (lk - lq))).unsqueeze(0).unsqueeze(0)
        qh = q.permute(1, 0, 2).unsqueeze(0)
        kh = k.permute(1, 0, 2).unsqueeze(0)
        vh = v.permute(1, 0, 2).unsqueeze(0)
        oh = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=br_mask, dropout_p=dropout_p,
            is_causal=False, scale=softmax_scale, enable_gqa=use_gqa)
        return oh.squeeze(0).permute(1, 0, 2)
    qh = q.permute(1, 0, 2).unsqueeze(0)   # [1,H,Lq,Cq]
    kh = k.permute(1, 0, 2).unsqueeze(0)   # [1,H,Lk,C]
    vh = v.permute(1, 0, 2).unsqueeze(0)   # [1,H,Lk,Cv]
    oh = F.scaled_dot_product_attention(
        qh, kh, vh, dropout_p=dropout_p,
        is_causal=bool(causal), scale=softmax_scale, enable_gqa=use_gqa)
    return oh.squeeze(0).permute(1, 0, 2)  # [Lq,H,Cv]


def _zero_with_grad_deps(shape, dtype, device, *deps):
    """Return an exact zero tensor that preserves zero-grad edges without FP16 overflow."""
    out = torch.zeros(shape, dtype=dtype, device=device)
    if torch.is_grad_enabled():
        zero_dep = None
        for dep in deps:
            if isinstance(dep, torch.Tensor) and dep.requires_grad:
                # Summing a 0-element float32 slice is mathematically 0 regardless of
                # input magnitude (never overflows FP16/BF16) while preserving autograd.
                z = dep.reshape(-1)[:0].float().sum()
                zero_dep = z if zero_dep is None else (zero_dep + z)
        if zero_dep is not None:
            out = out + zero_dep.to(dtype=dtype)
    return out


def _read_cu_seqlens_prefix(cu_seqlens, total_tokens, max_seqlen, name):
    """Read and validate a 1D cumulative sequence-length prefix array."""
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.ndim != 1:
            raise ValueError(f"{name} must be 1D, got ndim={cu_seqlens.ndim}")
        source = cu_seqlens
        try:
            if not bool(source.is_cpu):
                source = source.clone()
        except BaseException:  # noqa: BLE001
            pass
        vals = [int(x) for x in source.reshape(-1).tolist()]
    else:
        vals = [int(x) for x in cu_seqlens]
    if len(vals) < 1:
        raise ValueError(f"{name} must have length >= 1")
    if vals[0] != 0:
        raise ValueError(f"{name} must start at 0, got {vals[0]}")
    if max_seqlen is not None and int(max_seqlen) < 0:
        raise ValueError(f"{name} max_seqlen must be non-negative, got {max_seqlen}")
    seqlens = []
    max_s = int(max_seqlen) if max_seqlen is not None else None
    for i in range(len(vals) - 1):
        start, end = vals[i], vals[i + 1]
        if end < start:
            raise ValueError(f"{name} must be monotonically non-decreasing: {start} > {end}")
        if end > total_tokens:
            raise ValueError(f"{name} offset {end} exceeds total tokens {total_tokens}")
        seg = end - start
        if max_s is not None and seg > max_s:
            raise ValueError(f"{name} segment length {seg} exceeds max_seqlen {max_s}")
        seqlens.append(seg)
    return vals[-1], seqlens


def _varlen_core(q, k, v, cu_seqlens_q, cu_seqlens_k, causal, softmax_scale,
                 dropout_p, max_seqlen_q=None, max_seqlen_k=None):
    """Packed [total,H,C] var-len attention -> [total,H,Cv].

    Validates ``cu_seqlens`` prefixes and unused-tail semantics consistently
    with the compiled FlashAttention bridges before routing to native cuDNN
    varlen or per-segment SDPA fallback.
    """
    total_q = int(q.shape[0])
    total_k = int(k.shape[0])
    if int(v.shape[0]) != total_k:
        raise ValueError(f"k/v total length mismatch: {total_k} vs {int(v.shape[0])}")
    used_q, q_seqlen = _read_cu_seqlens_prefix(cu_seqlens_q, total_q, max_seqlen_q, "cu_seqlens_q")
    if cu_seqlens_k is cu_seqlens_q and total_k == total_q and max_seqlen_k == max_seqlen_q:
        used_k, kv_seqlen = used_q, q_seqlen
    else:
        used_k, kv_seqlen = _read_cu_seqlens_prefix(cu_seqlens_k, total_k, max_seqlen_k, "cu_seqlens_k")
    if len(q_seqlen) != len(kv_seqlen):
        raise ValueError(f"cu_seqlens batch mismatch: {len(q_seqlen)} vs {len(kv_seqlen)}")
    if (len(q_seqlen) == 0 or total_q == 0 or total_k == 0
            or int(q.shape[1]) == 0 or used_q == 0 or used_k == 0
            or (max_seqlen_q is not None and int(max_seqlen_q) == 0)
            or (max_seqlen_k is not None and int(max_seqlen_k) == 0)):
        return _zero_with_grad_deps(
            (total_q, int(q.shape[1]), int(v.shape[2])), q.dtype, q.device, q, k, v)
    # cuDNN varlen uses top-left causal alignment whereas FlashAttention uses
    # bottom-right alignment; only route causal calls when segments are
    # guaranteed symmetric (Lq == Lk per segment) and there is no unused tail.
    causal_symmetric = (
        not bool(causal)
        or (q_seqlen == kv_seqlen and max_seqlen_q is not None
            and max_seqlen_k is not None and int(max_seqlen_q) == int(max_seqlen_k))
    )
    if (causal_symmetric
            and used_q == total_q and used_k == total_k
            and max_seqlen_q is not None and max_seqlen_k is not None
            and int(max_seqlen_q) > 0 and int(max_seqlen_k) > 0
            and (dropout_p is None or float(dropout_p) == 0.0)
            and isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor)
            and isinstance(cu_seqlens_q, torch.Tensor)
            and isinstance(cu_seqlens_k, torch.Tensor)
            and q.ndim == 3 and k.ndim == 3 and v.ndim == 3
            and not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))):
        import jittor as jt
        if (getattr(jt.flags, "use_cuda", 0)
                and not bool(getattr(getattr(jt, "compiler", None), "has_acl", False))
                and str(q.dtype) in ("bfloat16", "float16", "torch.bfloat16", "torch.float16")
                and k.dtype == q.dtype and v.dtype == q.dtype):
            try:
                from jittor.nn.attention import varlen_scaled_dot_product_attention as _jt_varlen_sdpa
                out = _jt_varlen_sdpa(
                    q, k, v,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_kv=cu_seqlens_k,
                    max_seqlen_q=int(max_seqlen_q),
                    max_seqlen_kv=int(max_seqlen_k),
                    scale=softmax_scale,
                    is_causal=bool(causal),
                )
                if out is not None:
                    return out
            except (NotImplementedError, RuntimeError):
                pass
    outs = []
    qs = ks = 0
    for ql, kl in zip(q_seqlen, kv_seqlen):
        outs.append(_sdpa_segment(
            q[qs:qs + ql], k[ks:ks + kl], v[ks:ks + kl], causal,
            softmax_scale, dropout_p))
        qs += ql
        ks += kl
    if used_q < total_q:
        outs.append(_zero_with_grad_deps(
            (total_q - used_q, int(q.shape[1]), int(v.shape[2])),
            q.dtype, q.device, q[used_q:], k[used_k:], v[used_k:]))
    if len(outs) == 1:
        return outs[0]
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------- var-len API

def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
                           max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False,
                           *args, **kwargs):
    """q,k,v: [total, H, C]; cu_seqlens_*: [B+1] int32. -> [total, H, Cv]."""
    out = _call_native(
        "flash_attn_varlen_func", q, k, v, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        *args, **kwargs)
    if out is not None:
        return out
    return _varlen_core(
        q, k, v, cu_seqlens_q, cu_seqlens_k, causal, softmax_scale, dropout_p,
        max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen,
                                     dropout_p=0.0, softmax_scale=None,
                                     causal=False, *args, **kwargs):
    """qkv: [total, 3, H, C]; cu_seqlens: [B+1] int32. -> [total, H, C]."""
    out = _call_native(
        "flash_attn_varlen_qkvpacked_func", qkv, cu_seqlens, max_seqlen,
        dropout_p, softmax_scale, causal, *args, **kwargs)
    if out is not None:
        return out
    q = qkv[:, 0]
    k = qkv[:, 1]
    v = qkv[:, 2]
    return _varlen_core(
        q, k, v, cu_seqlens, cu_seqlens, causal, softmax_scale, dropout_p,
        max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k,
                                    max_seqlen_q, max_seqlen_k,
                                    dropout_p=0.0, softmax_scale=None,
                                    causal=False, *args, **kwargs):
    """q: [total_q, H, C]; kv: [total_kv, 2, H, C]. -> [total_q, H, Cv]."""
    out = _call_native(
        "flash_attn_varlen_kvpacked_func", q, kv, cu_seqlens_q,
        cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p,
        softmax_scale, causal, *args, **kwargs)
    if out is not None:
        return out
    k = kv[:, 0]
    v = kv[:, 1]
    return _varlen_core(
        q, k, v, cu_seqlens_q, cu_seqlens_k, causal, softmax_scale, dropout_p,
        max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k)


# ------------------------------------------------------------------ dense API

def _dense_core(q, k, v, causal, softmax_scale, dropout_p):
    """q,k,v: [B, L*, H, C] -> [B, Lq, H, Cv] via batched SDPA."""
    qh = q.permute(0, 2, 1, 3)             # [B,H,Lq,Cq]
    kh = k.permute(0, 2, 1, 3)             # [B,H,Lk,C]
    vh = v.permute(0, 2, 1, 3)             # [B,H,Lk,Cv]
    oh = F.scaled_dot_product_attention(
        qh, kh, vh, dropout_p=dropout_p,
        is_causal=bool(causal), scale=softmax_scale)
    return oh.permute(0, 2, 1, 3)          # [B,Lq,H,Cv]


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                    *args, **kwargs):
    """q,k,v: [B, L, H, C]. -> [B, L, H, Cv]."""
    out = _call_native(
        "flash_attn_func", q, k, v, dropout_p, softmax_scale, causal,
        *args, **kwargs)
    if out is not None:
        return out
    return _dense_core(q, k, v, causal, softmax_scale, dropout_p)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None,
                              causal=False, *args, **kwargs):
    """qkv: [B, L, 3, H, C]. -> [B, L, H, C]."""
    out = _call_native(
        "flash_attn_qkvpacked_func", qkv, dropout_p, softmax_scale,
        causal, *args, **kwargs)
    if out is not None:
        return out
    q = qkv[:, :, 0]
    k = qkv[:, :, 1]
    v = qkv[:, :, 2]
    return _dense_core(q, k, v, causal, softmax_scale, dropout_p)


def flash_attn_kvpacked_func(q, kv, dropout_p=0.0, softmax_scale=None,
                             causal=False, *args, **kwargs):
    """q: [B, Lq, H, C]; kv: [B, Lkv, 2, H, C]. -> [B, Lq, H, Cv]."""
    out = _call_native(
        "flash_attn_kvpacked_func", q, kv, dropout_p, softmax_scale,
        causal, *args, **kwargs)
    if out is not None:
        return out
    k = kv[:, :, 0]
    v = kv[:, :, 1]
    return _dense_core(q, k, v, causal, softmax_scale, dropout_p)
