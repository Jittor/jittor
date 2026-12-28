"""FlashAttention adapter implementation."""
from __future__ import annotations
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import pathlib
from types import ModuleType
from typing import Optional, Tuple

def _window_size_pair(window_size, window_size_left=-1, window_size_right=-1) -> Tuple[int, int]:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    if window_size is not None:
        try:
            return int(window_size[0]), int(window_size[1])
        except _facade.EXPECTED as exc:
            _facade.swallowed("shim/backends/flash_attention.py _window_size_pair: return int(window_size[0]), int(window_size[1])", exc)
    return int(window_size_left), int(window_size_right)


def _flashattn_result(result, return_attn_probs: bool = False):
    if return_attn_probs:
        return result[0], result[1], result[2]
    return result[0]


def _dtype_name(x) -> str:
    return _jittor_dtype_name(getattr(x, "dtype", ""))


def _native_supported_dtype(x) -> bool:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    return _facade._dtype_name(x) in ("float16", "bfloat16")


def _float32_cast_target():
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    raw = (_facade.os.environ.get("JITTOR_FLASH_ATTN_CAST_FLOAT32") or "").strip().lower()
    if raw in ("1", "true", "yes", "on", "bf16", "bfloat16"):
        return "bfloat16"
    if raw in ("fp16", "float16", "half"):
        return "float16"
    return None


def _maybe_cast_float32_tensor(x, target: Optional[str]):
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    if target and _facade._dtype_name(x) == "float32":
        return x.to(target)
    return x


def _storage_aligned16(x) -> bool:
    off_fn = getattr(x, "_storage_offset", None)
    if not callable(off_fn):
        return True
    off = int(off_fn())
    if off == 0:
        return True
    numel_fn = getattr(x, "numel", None)
    if callable(numel_fn) and int(numel_fn()) == 0:
        return True
    elem_fn = getattr(x, "element_size", None)
    elem_bytes = int(elem_fn()) if callable(elem_fn) else 2
    return (off * elem_bytes) % 16 == 0


def _ensure_contiguous(x):
    sc = getattr(x, "_storage_is_contiguous", None)
    if sc is not None:
        if sc():
            return x if _storage_aligned16(x) else x.clone()
        return x.contiguous()
    check = getattr(x, "is_contiguous", None)
    if callable(check):
        if check():
            return x if _storage_aligned16(x) else x.clone()
        return x.contiguous()
    contig = getattr(x, "contiguous", None)
    return contig() if callable(contig) else x


def _mark_readonly_borrow(*tensors):
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    if _facade._torch_ext_borrow_inputs_enabled():
        return []
    saved = []
    for tensor in tensors:
        if tensor is None:
            continue
        try:
            old_value = getattr(tensor, _facade._READONLY_BORROW_ATTR)
        except AttributeError:
            old_value = _facade._MISSING_ATTR
        except (AttributeError, TypeError) as exc:
            _facade.swallowed("shim/backends/flash_attention.py _mark_readonly_borrow: old_value = getattr(tensor, _READONLY_BORROW_ATTR)", exc)
            continue
        try:
            setattr(tensor, _facade._READONLY_BORROW_ATTR, True)
        except (AttributeError, TypeError) as exc:
            _facade.swallowed("shim/backends/flash_attention.py _mark_readonly_borrow: setattr(tensor, _READONLY_BORROW_ATTR, True)", exc)
            continue
        saved.append((tensor, old_value))
    return saved


def _restore_readonly_borrow(saved) -> None:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    for tensor, old_value in reversed(saved):
        try:
            if old_value is _facade._MISSING_ATTR:
                delattr(tensor, _facade._READONLY_BORROW_ATTR)
            else:
                setattr(tensor, _facade._READONLY_BORROW_ATTR, old_value)
        except (AttributeError, TypeError) as exc:
            _facade.swallowed("shim/backends/flash_attention.py _restore_readonly_borrow: if old_value is _MISSING_ATTR:", exc)


def _make_official_backend(low_level: ModuleType, root: pathlib.Path,
                           packed_low_level: Optional[ModuleType] = None) -> ModuleType:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    import jittor as jt
    from jittor._runtime import step_capture as _step_capture
    from . import hopper_fa3 as _hopper_fa3

    _jt_flags = jt.flags
    _f16_nano = jt.core.NanoString("float16")
    _bf16_nano = jt.core.NanoString("bfloat16")
    _nano_type = type(_f16_nano)

    _cuda_archs = tuple(getattr(_jt_flags, "cuda_archs", ()))
    _has_sm90 = bool(_cuda_archs) and all(int(a) == 90 for a in _cuda_archs)
    _packed_fwd = getattr(packed_low_level, "fwd", None) if packed_low_level is not None else None
    _packed_varlen_fwd = getattr(packed_low_level, "varlen_fwd", None) if packed_low_level is not None else None
    _packed_fwd_train = getattr(packed_low_level, "fwd_train", None) if packed_low_level is not None else None
    _packed_varlen_fwd_train = getattr(packed_low_level, "varlen_fwd_train", None) if packed_low_level is not None else None
    _packed_bwd_fast = getattr(packed_low_level, "bwd_fast", None) if packed_low_level is not None else None
    _packed_varlen_bwd_fast = getattr(packed_low_level, "varlen_bwd_fast", None) if packed_low_level is not None else None

    _native_dtype_cache = {}


    def _is_native_dtype(tensor):
        if (_facade._native_supported_dtype is not _native_supported_dtype
                or _facade._dtype_name is not _dtype_name):
            return _facade._native_supported_dtype(tensor)
        dt = getattr(tensor, "dtype", None)
        if type(dt) is _nano_type:
            return dt == _f16_nano or dt == _bf16_nano
        try:
            ok = _native_dtype_cache.get(dt)
        except TypeError:
            return _jittor_dtype_name(dt or "") in ("float16", "bfloat16")
        if ok is None:
            ok = _jittor_dtype_name(dt or "") in ("float16", "bfloat16")
            if len(_native_dtype_cache) < 32:
                _native_dtype_cache[dt] = ok
        return ok

    mod = _facade.ModuleType("flashattn_jittor_official")
    mod.__file__ = _facade.os.fspath(root)
    mod._flashattn_jittor_official = True
    mod._flashattn_jittor_low_level = low_level
    mod._flashattn_jittor_packed_low_level = packed_low_level
    mod._flashattn_jittor_head_dims = tuple(_facade._official_head_dims(root))
    mod._flashattn_jittor_dtypes = tuple(_facade._official_dtypes())
    mod._flashattn_jittor_training = True
    mod._flashattn_jittor_packed_split_stats = _facade._PACKED_SPLIT_STATS
    low_fwd = low_level.fwd
    low_varlen_fwd = low_level.varlen_fwd
    low_bwd = low_level.bwd
    low_varlen_bwd = low_level.varlen_bwd
    packed_split_enabled = _facade._packed_split_enabled()

    def _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs):
        dropout = float(dropout_p or 0.0)
        if dropout < 0.0 or dropout >= 1.0:
            raise RuntimeError(
                "flashattn_jittor official backend requires 0 <= dropout_p < 1")
        if softcap not in (0, 0.0, None) and float(softcap) > 0.0:
            raise RuntimeError("flashattn_jittor official backend does not support softcap")
        if alibi_slopes is not None:
            raise RuntimeError("flashattn_jittor official backend does not support alibi_slopes")
        if return_attn_probs and dropout == 0.0:
            raise RuntimeError(
                "flashattn_jittor official backend requires dropout_p > 0 "
                "when return_attn_probs is enabled")

    def _grad_enabled(*tensors):
        return not getattr(jt.flags, "no_grad", 0) and any(
            bool(getattr(tensor, "requires_grad", False)) for tensor in tensors)

    def _check_dropout_backward(q, dropout, needs_grad):
        head_dim = int(q.shape[-1])
        cuda_archs = tuple(getattr(jt.flags, "cuda_archs", ()))
        if (needs_grad and dropout > 0.0
                and not _facade._official_dropout_backward_supported(head_dim, cuda_archs)):
            arch_label = ",".join("sm%s" % arch for arch in cuda_archs) or "unknown"
            raise RuntimeError(
                "flashattn_jittor official backend does not support dropout "
                "backward for head dimension %s on CUDA architecture %s; "
                "upstream supports head dimensions above 192 with dropout "
                "only on sm80 or sm90" % (head_dim, arch_label))

    def _cast_result(result, dtype, return_attn_probs):
        if not return_attn_probs:
            return result.to(dtype)
        return result[0].to(dtype), result[1], result[2]

    def _opaque_capture_boundary():
        from jittor._runtime import step_capture
        if step_capture.active():
            step_capture.refuse('this FlashAttention call requires its Python extension boundary')

    def _graph_dense_forward(q, k, v, scale, causal, wl, wr):
        address = int(packed_low_level._raw_dense_fwd_address())
        b, m, h, d = map(int, q.shape)
        n, hk = int(k.shape[1]), int(k.shape[2])
        if (len(k.shape) != 4 or tuple(k.shape) != tuple(v.shape)
                or int(k.shape[0]) != b or int(k.shape[3]) != d
                or hk <= 0 or h % hk or not 0 < d <= 256 or d % 8):
            raise RuntimeError('unsupported dense FlashAttention graph shape')
        inputs = [value.contiguous() for value in (q, k, v)]
        header = '''
#include "stream_compat.h"
using FlashDenseLaunch = void (*)(void*, void*, void*, void*, float*,
    int, int, int, int, int, int, float, bool, int, int, bool, cudaStream_t);
'''
        source = (
            'int device; CHECK(cudaGetDevice(&device) == cudaSuccess);\n'
            'auto launch = reinterpret_cast<FlashDenseLaunch>(uintptr_t(%dULL));\n' % address
            + 'launch(in0_p, in1_p, in2_p, out0_p, out1_p, '
            + ', '.join(map(str, (b, m, n, h, hk, d)))
            + ', %sf, %s, %d, %d, %s, jittor::cuda_compute_stream(device));\n' % (
                repr(float(scale)), str(bool(causal)).lower(), wl, wr,
                str(_facade._dtype_name(q) == 'bfloat16').lower())
            + 'CHECK(cudaGetLastError() == cudaSuccess);')
        out, _lse = jt.code([(b, m, h, d), (b, h, m)], [q.dtype, 'float32'], inputs,
                            cuda_header=header, cuda_src=source)
        return out

    def _can_graph_dense(q, k, v):
        from jittor._runtime.dispatch import dispatch_context
        return (all(len(value.shape) == 4 and all(int(size) > 0 for size in value.shape)
                    and isinstance(value, jt.Var) for value in (q, k, v))
                and dispatch_context(q, k, v).backend == 'cuda'
                and _facade._dtype_name(q) == _facade._dtype_name(k) == _facade._dtype_name(v)
                and tuple(k.shape) == tuple(v.shape) and q.shape[0] == k.shape[0]
                and q.shape[3] == k.shape[3] and 0 < int(q.shape[3]) <= 256
                and int(q.shape[3]) % 8 == 0 and int(q.shape[2]) % int(k.shape[2]) == 0)

    def _can_fast_train_head_size(q):
        if len(q.shape) < 1:
            return False
        head_size = int(q.shape[-1])
        return 0 < head_size <= 256 and head_size % 8 == 0

    def _can_fast_train_inputs(tensors, cu_tensors=()):
        for t in tensors:
            if not t._storage_is_contiguous() or (int(t._storage_offset()) % 8 != 0):
                return False
        for c in cu_tensors:
            if not c._storage_is_contiguous():
                return False
        return True

    class _DenseNativeAttention(jt.Function):
        def __init__(self, dropout, scale, causal, wl, wr, deterministic,
                     return_attn_probs):
            self.config = (
                float(dropout), float(scale), bool(causal), int(wl), int(wr),
                bool(deterministic), bool(return_attn_probs),
            )

        def execute(self, q, k, v):
            dropout, scale, causal, wl, wr, _, return_attn_probs = self.config
            if (_packed_fwd_train is not None and dropout == 0.0 and not return_attn_probs
                    and _can_fast_train_head_size(q) and _can_fast_train_inputs((q, k, v))):
                out, softmax_lse = _packed_fwd_train(q, k, v, scale, causal, wl, wr)
                out.start_grad()
                self.saved = (q, k, v, out, softmax_lse, None)
                return out
            saved = _facade._mark_readonly_borrow(q, k, v)
            try:
                result = low_fwd(
                    q, k, v, None, None, dropout, scale, causal, wl, wr,
                    0.0, return_attn_probs, None)
            finally:
                _facade._restore_readonly_borrow(saved)
            out, softmax_lse, probability, rng_state = result
            # The C++ extension returns a frozen factory allocation. This
            # Function supplies its backward, so the output must be eligible
            # before Function tapes it under the explicit-grad policy.
            out.start_grad()
            self.saved = (q, k, v, out, softmax_lse, rng_state)
            if return_attn_probs:
                return out, softmax_lse, probability
            return out

        def grad(self, grad_out, *unused):
            q, k, v, out, softmax_lse, rng_state = self.saved
            dropout, scale, causal, wl, wr, deterministic, _ = self.config
            grad_out = _ensure_contiguous(grad_out)
            if (_packed_bwd_fast is not None and dropout == 0.0 and rng_state is None
                    and _can_fast_train_head_size(q) and _can_fast_train_inputs((grad_out, q, k, v, out), (softmax_lse,))):
                dq, dk, dv = _packed_bwd_fast(
                    grad_out, q, k, v, out, softmax_lse,
                    scale, causal, wl, wr, deterministic)
                dq._set_first_order_only()
                dk._set_first_order_only()
                dv._set_first_order_only()
                return dq, dk, dv
            saved = _facade._mark_readonly_borrow(
                grad_out, q, k, v, out, softmax_lse, rng_state)
            try:
                result = low_bwd(
                    grad_out, q, k, v, out, softmax_lse,
                    None, None, None, None, dropout, scale, causal, wl, wr,
                    0.0, deterministic, None, rng_state)
            finally:
                _facade._restore_readonly_borrow(saved)
            for gradient in result[:3]:
                gradient._set_first_order_only()
            return result[0], result[1], result[2]

    def _validate_varlen_prefix_host(cu, total_tokens, max_seqlen, name,
                                     check_max_seqlen=True):
        if cu is None:
            raise ValueError(f"{name} must not be None")
        if cu.ndim != 1:
            raise ValueError(f"{name} must be 1D, got ndim={cu.ndim}")
        if max_seqlen < 0:
            raise ValueError(f"{name} max_seqlen must be non-negative, got {max_seqlen}")
        if _facade._dtype_name(cu) not in ("int32", "int64"):
            raise ValueError(f"{name} must be int32/int64, got {_facade._dtype_name(cu)}")
        src = cu if bool(getattr(cu, "is_cpu", False)) else cu.clone()
        vals = [int(x) for x in src.reshape(-1).tolist()]
        if len(vals) < 1:
            raise ValueError(f"{name} must have length >= 1")
        if vals[0] != 0:
            raise ValueError(f"{name} must start at 0, got {vals[0]}")
        has_empty_seg = False
        for i in range(len(vals) - 1):
            start, end = vals[i], vals[i + 1]
            if end < start:
                raise ValueError(f"{name} must be monotonically non-decreasing: {start} > {end}")
            if end > total_tokens:
                raise ValueError(f"{name} offset {end} exceeds total tokens {total_tokens}")
            if check_max_seqlen and end - start > max_seqlen:
                raise ValueError(f"{name} segment length {end - start} exceeds max_seqlen {max_seqlen}")
            if end == start:
                has_empty_seg = True
        return vals[-1], len(vals) - 1, has_empty_seg, vals

    def _read_host_int_1d(t, expected_len, name):
        if t.ndim != 1:
            raise ValueError(f"{name} must be 1D, got ndim={t.ndim}")
        if _facade._dtype_name(t) not in ("int32", "int64"):
            raise ValueError(f"{name} must be int32/int64, got {_facade._dtype_name(t)}")
        src = t if bool(getattr(t, "is_cpu", False)) else t.clone()
        vals = [int(x) for x in src.reshape(-1).tolist()]
        if len(vals) != expected_len:
            raise ValueError(f"{name} length {len(vals)} != batch size {expected_len}")
        return vals

    def _validate_varlen_k_lengths(cu_k_vals, b_q, max_k, seqused_k, leftpad_k):
        su_vals = _read_host_int_1d(seqused_k, b_q, "seqused_k") if seqused_k is not None else None
        lp_vals = _read_host_int_1d(leftpad_k, b_q, "leftpad_k") if leftpad_k is not None else None
        total_eff_k = 0
        for i in range(b_q):
            seg_len = cu_k_vals[i + 1] - cu_k_vals[i]
            lp = lp_vals[i] if lp_vals is not None else 0
            su = su_vals[i] if su_vals is not None else seg_len
            if lp < 0 or lp > seg_len:
                raise ValueError(f"leftpad_k[{i}]={lp} out of range [0, {seg_len}]")
            if su < 0 or su > seg_len:
                raise ValueError(f"seqused_k[{i}]={su} out of range [0, {seg_len}]")
            if lp > su:
                raise ValueError(f"leftpad_k[{i}]={lp} exceeds seqused_k[{i}]={su}")
            eff_len = su - lp
            if eff_len > max_k:
                raise ValueError(f"effective k segment length {eff_len} exceeds max_seqlen_k {max_k}")
            total_eff_k += eff_len
        return total_eff_k

    def _inspect_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k,
                                 seqused_k=None, leftpad_k=None):
        if len(q.shape) != 3 or len(k.shape) != 3 or len(v.shape) != 3:
            raise ValueError("varlen q/k/v must be 3D [total, heads, dim]")
        total_q = int(q.shape[0])
        total_k = int(k.shape[0])
        if int(v.shape[0]) != total_k:
            raise ValueError(f"k/v total length mismatch: {total_k} vs {int(v.shape[0])}")
        check_k_max = (seqused_k is None and leftpad_k is None)
        used_q, b_q, empty_q, vals_q = _validate_varlen_prefix_host(cu_q, total_q, max_q, "cu_seqlens_q")
        if cu_k is cu_q and total_k == total_q and max_k == max_q and check_k_max:
            used_k, b_k, empty_k, vals_k = used_q, b_q, empty_q, vals_q
        else:
            used_k, b_k, empty_k, vals_k = _validate_varlen_prefix_host(
                cu_k, total_k, max_k, "cu_seqlens_k",
                check_max_seqlen=check_k_max)
        if b_q != b_k:
            raise ValueError(f"cu_seqlens batch mismatch: {b_q} vs {b_k}")
        eff_k = used_k
        if not check_k_max:
            eff_k = _validate_varlen_k_lengths(vals_k, b_q, max_k, seqused_k, leftpad_k)
        return b_q, used_q, eff_k, (empty_q or empty_k), empty_q

    def _inspect_paged_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k,
                                       block_table, seqused_k=None, leftpad_k=None):
        if len(q.shape) != 3:
            raise ValueError("paged varlen q must be 3D [total_q, heads, dim]")
        if len(k.shape) != 4 or len(v.shape) != 4:
            raise ValueError("paged varlen k/v must be 4D [num_blocks, page_size, heads_k, dim]")
        if tuple(int(d) for d in k.shape) != tuple(int(d) for d in v.shape):
            raise ValueError(f"paged k/v shape mismatch: {tuple(int(d) for d in k.shape)} vs {tuple(int(d) for d in v.shape)}")
        if max_k < 0:
            raise ValueError(f"cu_seqlens_k max_seqlen must be non-negative, got {max_k}")
        num_blocks = int(k.shape[0])
        page_size = int(k.shape[1])
        if page_size <= 0:
            raise ValueError(f"paged page_size must be positive, got {page_size}")
        used_q, b_q, empty_q, _ = _validate_varlen_prefix_host(cu_q, int(q.shape[0]), max_q, "cu_seqlens_q")
        if block_table.ndim != 2:
            raise ValueError(f"block_table must be 2D, got ndim={block_table.ndim}")
        if _facade._dtype_name(block_table) not in ("int32", "int64"):
            raise ValueError(f"block_table must be int32/int64, got {_facade._dtype_name(block_table)}")
        if int(block_table.shape[0]) != b_q:
            raise ValueError(f"block_table batch size {int(block_table.shape[0])} != {b_q}")
        max_blocks_per_seq = int(block_table.shape[1])
        paged_cap = max_blocks_per_seq * page_size
        vals_k = None
        if cu_k is not None:
            if cu_k.ndim != 1:
                raise ValueError(f"cu_seqlens_k must be 1D, got ndim={cu_k.ndim}")
            if _facade._dtype_name(cu_k) not in ("int32", "int64"):
                raise ValueError(f"cu_seqlens_k must be int32/int64, got {_facade._dtype_name(cu_k)}")
            src_k = cu_k if bool(getattr(cu_k, "is_cpu", False)) else cu_k.clone()
            vals_k = [int(x) for x in src_k.reshape(-1).tolist()]
            if len(vals_k) != b_q + 1:
                raise ValueError(f"cu_seqlens_k length {len(vals_k)} != {b_q + 1}")
            if vals_k[0] != 0:
                raise ValueError(f"cu_seqlens_k must start at 0, got {vals_k[0]}")
            for i in range(b_q):
                if vals_k[i + 1] < vals_k[i]:
                    raise ValueError(f"cu_seqlens_k must be monotonically non-decreasing: {vals_k[i]} > {vals_k[i + 1]}")
        elif seqused_k is None:
            raise ValueError("paged varlen attention requires cu_seqlens_k or seqused_k")
        su_vals = _read_host_int_1d(seqused_k, b_q, "seqused_k") if seqused_k is not None else None
        lp_vals = _read_host_int_1d(leftpad_k, b_q, "leftpad_k") if leftpad_k is not None else None
        bt_src = block_table if bool(getattr(block_table, "is_cpu", False)) else block_table.clone()
        bt_rows = [[int(x) for x in row] for row in bt_src.tolist()] if b_q > 0 else []
        total_eff_k = 0
        for i in range(b_q):
            seg_len = (vals_k[i + 1] - vals_k[i]) if vals_k is not None else None
            if seg_len is not None and su_vals is None and seg_len > paged_cap:
                raise ValueError(f"cu_seqlens_k segment length {seg_len} exceeds paged capacity {paged_cap}")
            used_end = su_vals[i] if su_vals is not None else seg_len
            if used_end < 0 or used_end > paged_cap:
                raise ValueError(f"paged k length {used_end} out of range [0, {paged_cap}]")
            if seg_len is not None and su_vals is not None and vals_k[-1] > 0 and used_end > seg_len:
                raise ValueError(f"seqused_k[{i}]={used_end} exceeds cu_seqlens_k segment length {seg_len}")
            lp = lp_vals[i] if lp_vals is not None else 0
            if lp < 0 or lp > used_end:
                raise ValueError(f"leftpad_k[{i}]={lp} out of range [0, {used_end}]")
            eff_len = used_end - lp
            if eff_len > max_k:
                raise ValueError(f"effective paged k length {eff_len} exceeds max_seqlen_k {max_k}")
            total_eff_k += eff_len
            n_pages = (used_end + page_size - 1) // page_size
            for p_idx in range(n_pages):
                page_id = bt_rows[i][p_idx]
                if page_id < 0 or page_id >= num_blocks:
                    raise ValueError(f"block_table[{i}, {p_idx}]={page_id} out of range [0, {num_blocks - 1}]")
        return b_q, used_q, total_eff_k, empty_q

    def _safe_fa2_varlen_max_q(max_q, q, k, is_paged, used_q, empty_q):
        # Upstream FA2 flash_api.cpp:535-548 reshapes Q by batch and drops cu_seqlens_q
        # when max_seqlen_q == 1 with GQA (hq > hk). When cu_seqlens_q has empty Q
        # segments or unused trailing Q capacity, bump call max_seqlen_q to 2 so FA2
        # keeps prefix-preserving varlen indexing (grid.x = ceil(2/64) == ceil(1/64)).
        hq = int(q.shape[1])
        hk = int(k.shape[2] if is_paged else k.shape[1])
        if max_q == 1 and hq > hk and (empty_q or used_q < int(q.shape[0])):
            return 2
        return max_q

    def _empty_varlen_zero_grads(q, k, v):
        import torch
        dq = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
        dk = torch.zeros(tuple(int(d) for d in k.shape), dtype=k.dtype, device=k.device)
        dv = torch.zeros(tuple(int(d) for d in v.shape), dtype=v.dtype, device=v.device)
        dq._set_first_order_only()
        dk._set_first_order_only()
        dv._set_first_order_only()
        return dq, dk, dv

    def _is_empty_varlen(q, k, max_q, max_k, b_q, used_q, used_k):
        return (b_q == 0 or int(q.shape[1]) == 0 or int(q.shape[0]) == 0
                or int(k.shape[0]) == 0 or max_q == 0 or max_k == 0
                or used_q == 0 or used_k == 0)

    def _empty_varlen_zero_outputs(q, return_probs):
        import torch
        out = torch.zeros(tuple(int(d) for d in q.shape), dtype=q.dtype, device=q.device)
        softmax_lse = torch.full(
            (int(q.shape[1]), int(q.shape[0])), float("inf"),
            dtype=torch.float32, device=q.device,
        )
        if return_probs:
            return out, softmax_lse, None
        return out, softmax_lse

    # Keep metadata only. A guarded version includes the Var, storage identity
    # and write counter, and is empty for pending or externally writable inputs.
    validated_prefixes = {}

    def _can_use_fa3_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k):
        if len(q.shape) != 3 or len(k.shape) != 3 or len(v.shape) != 3:
            return False, None
        if _facade._dtype_name(cu_q) not in ("int32", "int64") or _facade._dtype_name(cu_k) not in ("int32", "int64"):
            return False, None
        capturing = jt.core.graph_capture_active() or _step_capture._ACTIVE is not None
        bounds = (int(q.shape[0]), int(k.shape[0]), int(v.shape[0]), max_q, max_k)
        q_ver = cu_q._step_guarded_storage_version()
        k_ver = cu_k._step_guarded_storage_version()
        if capturing:
            info = validated_prefixes.get((tuple(q_ver), tuple(k_ver), bounds))
            if info is None:
                return False, None
            # Step replay bypasses this Python gate. Recheck both constants
            # before each replay using the same guards as folded graph leaves.
            if _step_capture._ACTIVE is not None:
                _step_capture._remember_folded_leaves((
                    (cu_q, cu_q.var_ptr, q_ver), (cu_k, cu_k.var_ptr, k_ver)))
        else:
            info = _inspect_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k)
            q_now = cu_q._step_guarded_storage_version()
            k_now = cu_k._step_guarded_storage_version()
            if (q_now and k_now and (not q_ver or q_ver == q_now)
                    and (not k_ver or k_ver == k_now)):
                if len(validated_prefixes) >= 128:
                    validated_prefixes.pop(next(iter(validated_prefixes)))
                validated_prefixes[tuple(q_now), tuple(k_now), bounds] = info
        b_q, used_q, used_k, has_empty_seg, _ = info
        total_q = int(q.shape[0])
        total_k = int(k.shape[0])
        # Decline FA3 when empty, containing empty segments, leaving unused trailing capacity,
        # or passing unaligned (<16B) storage offsets; FA2 handles alignment/empty/tail explicitly.
        ok = (not _is_empty_varlen(q, k, max_q, max_k, b_q, used_q, used_k)
              and not has_empty_seg
              and used_q == total_q and used_k == total_k
              and _storage_aligned16(q) and _storage_aligned16(k) and _storage_aligned16(v))
        return ok, info

    class _VarlenNativeAttention(jt.Function):
        def __init__(self, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                     max_seqlen_k, dropout, scale, causal, wl, wr,
                     deterministic, return_attn_probs):
            self.cu_seqlens = (cu_seqlens_q, cu_seqlens_k)
            self.config = (
                int(max_seqlen_q), int(max_seqlen_k), float(dropout),
                float(scale), bool(causal), int(wl), int(wr),
                bool(deterministic), bool(return_attn_probs),
            )
            self._prefix_checked = False
            self._empty_varlen = False
            self._zero_tensors = False
            self._call_max_q = int(max_seqlen_q)

        def execute(self, q, k, v):
            cu_q, cu_k = self.cu_seqlens
            max_q, max_k, dropout, scale, causal, wl, wr, _, return_probs = self.config
            if (_packed_varlen_fwd_train is not None and dropout == 0.0 and not return_probs
                    and _can_fast_train_head_size(q) and _can_fast_train_inputs((q, k, v), (cu_q, cu_k))):
                out, softmax_lse = _packed_varlen_fwd_train(
                    q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, wl, wr)
                out.start_grad()
                self.saved = (q, k, v, out, softmax_lse, None)
                return out
            b_q, used_q, used_k, _, empty_q = _inspect_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k)
            self._prefix_checked = True
            if _is_empty_varlen(q, k, max_q, max_k, b_q, used_q, used_k):
                self._empty_varlen = True
                if return_probs:
                    out, softmax_lse, probability = _empty_varlen_zero_outputs(q, True)
                else:
                    out, softmax_lse = _empty_varlen_zero_outputs(q, False)
                    probability = None
                out.start_grad()
                self.saved = (q, k, v, out, softmax_lse, None)
                if return_probs:
                    return out, softmax_lse, probability
                return out
            zero_tensors = (used_q < int(q.shape[0]) or used_k < int(k.shape[0]))
            self._zero_tensors = zero_tensors
            call_max_q = _safe_fa2_varlen_max_q(max_q, q, k, False, used_q, empty_q)
            self._call_max_q = call_max_q
            saved = _facade._mark_readonly_borrow(q, k, v, cu_q, cu_k)
            try:
                result = low_varlen_fwd(
                    q, k, v, None, cu_q, cu_k, None, None, None, None,
                    call_max_q, max_k, dropout, scale, zero_tensors, causal, wl, wr,
                    0.0, return_probs, None)
            finally:
                _facade._restore_readonly_borrow(saved)
            out, softmax_lse, probability, rng_state = result
            out.start_grad()
            self.saved = (q, k, v, out, softmax_lse, rng_state)
            if return_probs:
                return out, softmax_lse, probability
            return out

        def grad(self, grad_out, *unused):
            q, k, v, out, softmax_lse, rng_state = self.saved
            cu_q, cu_k = self.cu_seqlens
            max_q, max_k, dropout, scale, causal, wl, wr, deterministic, _ = self.config
            if self._empty_varlen:
                return _empty_varlen_zero_grads(q, k, v)
            grad_out = _ensure_contiguous(grad_out)
            if (_packed_varlen_bwd_fast is not None and dropout == 0.0 and rng_state is None
                    and _can_fast_train_head_size(q) and _can_fast_train_inputs((grad_out, q, k, v, out), (softmax_lse, cu_q, cu_k))):
                dq, dk, dv = _packed_varlen_bwd_fast(
                    grad_out, q, k, v, out, softmax_lse,
                    cu_q, cu_k, max_q, max_k,
                    scale, causal, wl, wr, deterministic)
                dq._set_first_order_only()
                dk._set_first_order_only()
                dv._set_first_order_only()
                return dq, dk, dv
            # Packed forward followed by fallback backward (e.g. unaligned grad_out from
            # a hook or absent _packed_varlen_bwd_fast) must still honor empty/tail guards.
            if not self._prefix_checked:
                b_q, used_q, used_k, _, empty_q = _inspect_varlen_prefixes(q, k, v, cu_q, cu_k, max_q, max_k)
                self._prefix_checked = True
                self._empty_varlen = _is_empty_varlen(q, k, max_q, max_k, b_q, used_q, used_k)
                self._zero_tensors = (used_q < int(q.shape[0]) or used_k < int(k.shape[0]))
                self._call_max_q = _safe_fa2_varlen_max_q(max_q, q, k, False, used_q, empty_q)
                if self._empty_varlen:
                    return _empty_varlen_zero_grads(q, k, v)
            saved = _facade._mark_readonly_borrow(
                grad_out, q, k, v, out, softmax_lse, rng_state, cu_q, cu_k)
            try:
                result = low_varlen_bwd(
                    grad_out, q, k, v, out, softmax_lse,
                    None, None, None, cu_q, cu_k, None, self._call_max_q, max_k,
                    dropout, scale, self._zero_tensors, causal, wl, wr, 0.0,
                    deterministic, None, rng_state)
            finally:
                _facade._restore_readonly_borrow(saved)
            for gradient in result[:3]:
                gradient._set_first_order_only()
            return result[0], result[1], result[2]

    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                        window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                        deterministic=False, return_attn_probs=False, *args, **kwargs):
        if dropout_p or softcap or alibi_slopes is not None or return_attn_probs:
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
        if not (_is_native_dtype(q) and _is_native_dtype(k) and _is_native_dtype(v)):
            target = _facade._float32_cast_target()
            if target and _facade._dtype_name(q) == _facade._dtype_name(k) == _facade._dtype_name(v) == "float32":
                q0 = q
                q = _facade._maybe_cast_float32_tensor(q, target)
                k = _facade._maybe_cast_float32_tensor(k, target)
                v = _facade._maybe_cast_float32_tensor(v, target)
                result = flash_attn_func(
                    q, k, v, dropout_p, softmax_scale, causal, window_size,
                    softcap, alibi_slopes, deterministic, return_attn_probs,
                    *args, **kwargs)
                return _cast_result(result, q0.dtype, return_attn_probs)
            return None
        ws = kwargs.get("window_size", window_size) if kwargs else window_size
        if ws == (-1, -1):
            wl = wr = -1
        else:
            wl, wr = _facade._window_size_pair(ws)
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        needs_grad = (not _jt_flags.no_grad) and (q.requires_grad or k.requires_grad or v.requires_grad)
        dropout = float(dropout_p) if dropout_p else 0.0
        if needs_grad and dropout > 0.0:
            _check_dropout_backward(q, dropout, needs_grad)
        if (_has_sm90 and not needs_grad and dropout == 0.0 and not return_attn_probs
                and alibi_slopes is None and not softcap
                and _storage_aligned16(q) and _storage_aligned16(k) and _storage_aligned16(v)):
            fa3_out = _hopper_fa3.dense_fwd_graph(
                q, k, v, float(softmax_scale), bool(causal), wl, wr, root=root)
            if fa3_out is not None:
                return fa3_out
        q = _ensure_contiguous(q)
        k = _ensure_contiguous(k)
        v = _ensure_contiguous(v)
        if _step_capture._ACTIVE is not None:
            if (not needs_grad and dropout == 0.0 and not return_attn_probs
                    and packed_low_level is not None
                    and hasattr(packed_low_level, '_raw_dense_fwd_address')
                    and _can_graph_dense(q, k, v)):
                return _graph_dense_forward(q, k, v, float(softmax_scale), causal, wl, wr)
            _step_capture.refuse('this FlashAttention call requires its Python extension boundary')
        if _packed_fwd is not None and not needs_grad and dropout == 0.0 and not return_attn_probs:
            return _packed_fwd(q, k, v, float(softmax_scale), bool(causal), wl, wr)
        if needs_grad:
            return _DenseNativeAttention(
                dropout, softmax_scale, causal, wl, wr, deterministic,
                return_attn_probs)(q, k, v)
        saved = _facade._mark_readonly_borrow(q, k, v, alibi_slopes)
        try:
            result = low_fwd(q, k, v, None, alibi_slopes, dropout,
                             float(softmax_scale), bool(causal), wl, wr,
                             0.0, bool(return_attn_probs), None)
        finally:
            _facade._restore_readonly_borrow(saved)
        return _facade._flashattn_result(result, return_attn_probs)

    def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None,
                                  causal=False, window_size=(-1, -1), softcap=0.0,
                                  alibi_slopes=None, deterministic=False,
                                  return_attn_probs=False, *args, **kwargs):
        _opaque_capture_boundary()
        if (packed_low_level is not None and _facade._native_supported_dtype(qkv)
                and not _grad_enabled(qkv) and float(dropout_p or 0.0) == 0.0
                and not return_attn_probs):
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
            wl, wr = _facade._window_size_pair(kwargs.get("window_size", window_size))
            scale = qkv.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
            return packed_low_level.qkvpacked_fwd(_ensure_contiguous(qkv), scale, bool(causal), wl, wr)
        if packed_split_enabled:
            split = _facade._split_qkvpacked_cuda(qkv)
            if split is not None:
                return flash_attn_func(split[0], split[1], split[2], dropout_p,
                                       softmax_scale, causal, window_size,
                                       softcap, alibi_slopes, deterministic,
                                       return_attn_probs, *args, **kwargs)
        return flash_attn_func(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
                               dropout_p, softmax_scale, causal, window_size,
                               softcap, alibi_slopes, deterministic,
                               return_attn_probs, *args, **kwargs)

    def flash_attn_kvpacked_func(q, kv, dropout_p=0.0, softmax_scale=None,
                                 causal=False, window_size=(-1, -1), softcap=0.0,
                                 alibi_slopes=None, deterministic=False,
                                 return_attn_probs=False, *args, **kwargs):
        _opaque_capture_boundary()
        if (packed_low_level is not None and _facade._native_supported_dtype(q)
                and _facade._native_supported_dtype(kv) and not _grad_enabled(q, kv)
                and float(dropout_p or 0.0) == 0.0 and not return_attn_probs):
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
            wl, wr = _facade._window_size_pair(kwargs.get("window_size", window_size))
            scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
            return packed_low_level.kvpacked_fwd(_ensure_contiguous(q), _ensure_contiguous(kv), scale, bool(causal), wl, wr)
        if packed_split_enabled:
            split = _facade._split_kvpacked_cuda(kv)
            if split is not None:
                return flash_attn_func(q, split[0], split[1],
                                       dropout_p, softmax_scale, causal,
                                       window_size, softcap, alibi_slopes,
                                       deterministic, return_attn_probs,
                                       *args, **kwargs)
        return flash_attn_func(q, kv[:, :, 0], kv[:, :, 1],
                               dropout_p, softmax_scale, causal, window_size,
                               softcap, alibi_slopes, deterministic,
                               return_attn_probs, *args, **kwargs)

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
                               max_seqlen_q, max_seqlen_k,
                               dropout_p=0.0, softmax_scale=None, causal=False,
                               window_size=(-1, -1), softcap=0.0,
                               alibi_slopes=None, deterministic=False,
                               return_attn_probs=False, block_table=None,
                               *args, **kwargs):
        if dropout_p or softcap or alibi_slopes is not None or return_attn_probs:
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
        if not (_is_native_dtype(q) and _is_native_dtype(k) and _is_native_dtype(v)):
            target = _facade._float32_cast_target()
            if target and _facade._dtype_name(q) == _facade._dtype_name(k) == _facade._dtype_name(v) == "float32":
                q0 = q
                q = _facade._maybe_cast_float32_tensor(q, target)
                k = _facade._maybe_cast_float32_tensor(k, target)
                v = _facade._maybe_cast_float32_tensor(v, target)
                result = flash_attn_varlen_func(
                    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                    dropout_p, softmax_scale, causal, window_size, softcap,
                    alibi_slopes, deterministic, return_attn_probs, block_table,
                    *args, **kwargs)
                return _cast_result(result, q0.dtype, return_attn_probs)
            return None
        ws = kwargs.get("window_size", window_size) if kwargs else window_size
        if ws == (-1, -1):
            wl = wr = -1
        else:
            wl, wr = _facade._window_size_pair(ws)
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        seqused_k = kwargs.get("seqused_k", None) if kwargs else None
        leftpad_k = kwargs.get("leftpad_k", None) if kwargs else None
        needs_grad = (not _jt_flags.no_grad) and (q.requires_grad or k.requires_grad or v.requires_grad)
        dropout = float(dropout_p) if dropout_p else 0.0
        if needs_grad and dropout > 0.0:
            _check_dropout_backward(q, dropout, needs_grad)
        simple_varlen = (seqused_k is None and leftpad_k is None
                         and block_table is None and alibi_slopes is None)
        prefix_info = None
        if (_has_sm90 and simple_varlen and not needs_grad
                and dropout == 0.0 and not return_attn_probs and not softcap):
            can_fa3, prefix_info = _can_use_fa3_varlen_prefixes(
                q, k, v, cu_seqlens_q, cu_seqlens_k,
                int(max_seqlen_q), int(max_seqlen_k))
            if can_fa3:
                fa3_out = _hopper_fa3.varlen_fwd_graph(
                    q, k, v, cu_seqlens_q, cu_seqlens_k,
                    int(max_seqlen_q), int(max_seqlen_k),
                    float(softmax_scale), bool(causal), wl, wr, root=root)
                if fa3_out is not None:
                    return fa3_out
        q = _ensure_contiguous(q)
        k = _ensure_contiguous(k)
        v = _ensure_contiguous(v)
        cu_seqlens_q = _ensure_contiguous(cu_seqlens_q)
        cu_seqlens_k = _ensure_contiguous(cu_seqlens_k)
        if seqused_k is not None:
            seqused_k = _ensure_contiguous(seqused_k)
        if leftpad_k is not None:
            leftpad_k = _ensure_contiguous(leftpad_k)
        if block_table is not None:
            block_table = _ensure_contiguous(block_table)
        if _step_capture._ACTIVE is not None:
            _step_capture.refuse('this FlashAttention call requires its Python extension boundary')
        if _packed_varlen_fwd is not None and simple_varlen and not needs_grad and dropout == 0.0 and not return_attn_probs:
            return _packed_varlen_fwd(
                q, k, v, cu_seqlens_q, cu_seqlens_k,
                int(max_seqlen_q), int(max_seqlen_k),
                float(softmax_scale), bool(causal), wl, wr)
        if needs_grad:
            if not simple_varlen:
                raise RuntimeError(
                    "flashattn_jittor native varlen backward does not support "
                    "seqused_k, leftpad_k, block_table, or alibi_slopes")
            return _VarlenNativeAttention(
                cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                dropout, softmax_scale, causal, wl, wr, deterministic,
                return_attn_probs)(q, k, v)
        zero_tensors = False
        req_max_q = int(max_seqlen_q)
        req_max_k = int(max_seqlen_k)
        call_max_q = req_max_q
        if block_table is None:
            if prefix_info is None:
                prefix_info = _inspect_varlen_prefixes(
                    q, k, v, cu_seqlens_q, cu_seqlens_k,
                    req_max_q, req_max_k,
                    seqused_k=seqused_k, leftpad_k=leftpad_k)
            b_q, used_q, eff_k, _, empty_q = prefix_info
            if _is_empty_varlen(q, k, req_max_q, req_max_k, b_q, used_q, eff_k):
                if return_attn_probs:
                    return _empty_varlen_zero_outputs(q, True)
                return _empty_varlen_zero_outputs(q, False)[0]
            zero_tensors = (used_q < int(q.shape[0]) or eff_k < int(k.shape[0]))
            call_max_q = _safe_fa2_varlen_max_q(req_max_q, q, k, False, used_q, empty_q)
        else:
            b_q, used_q, eff_k, empty_q = _inspect_paged_varlen_prefixes(
                q, k, v, cu_seqlens_q, cu_seqlens_k,
                req_max_q, req_max_k, block_table,
                seqused_k=seqused_k, leftpad_k=leftpad_k)
            if (b_q == 0 or int(q.shape[1]) == 0 or int(q.shape[0]) == 0
                    or req_max_q == 0 or req_max_k == 0 or used_q == 0 or eff_k == 0):
                if return_attn_probs:
                    return _empty_varlen_zero_outputs(q, True)
                return _empty_varlen_zero_outputs(q, False)[0]
            zero_tensors = (used_q < int(q.shape[0]))
            call_max_q = _safe_fa2_varlen_max_q(req_max_q, q, k, True, used_q, empty_q)
        saved = _facade._mark_readonly_borrow(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            seqused_k, leftpad_k, block_table, alibi_slopes,
        )
        try:
            result = low_varlen_fwd(
                q, k, v, None, cu_seqlens_q, cu_seqlens_k,
                seqused_k, leftpad_k,
                block_table, alibi_slopes, call_max_q, req_max_k,
                dropout, float(softmax_scale), zero_tensors, bool(causal),
                wl, wr, 0.0, bool(return_attn_probs), None)
        finally:
            _facade._restore_readonly_borrow(saved)
        if return_attn_probs and call_max_q != req_max_q and len(result) >= 2:
            lse = result[1]
            if lse is not None and getattr(lse, "ndim", 0) == 3 and int(lse.shape[-1]) == call_max_q:
                result = (result[0], lse[..., :req_max_q]) + tuple(result[2:])
        return _facade._flashattn_result(result, return_attn_probs)

    def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen,
                                         dropout_p=0.0, softmax_scale=None,
                                         causal=False, window_size=(-1, -1),
                                         softcap=0.0, alibi_slopes=None,
                                         deterministic=False,
                                         return_attn_probs=False, *args, **kwargs):
        _opaque_capture_boundary()
        if (packed_low_level is not None and _facade._native_supported_dtype(qkv)
                and not _grad_enabled(qkv) and float(dropout_p or 0.0) == 0.0
                and not return_attn_probs):
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
            wl, wr = _facade._window_size_pair(kwargs.get("window_size", window_size))
            head_dim = int(qkv.shape[-1])
            scale = head_dim ** -0.5 if softmax_scale is None else float(softmax_scale)
            padding = (-head_dim) % 8
            if padding:
                # Match upstream FlashAttention: pad Q/K/V but retain the
                # original scale, then discard padded output channels.
                import torch.nn.functional as F
                qkv = F.pad(qkv, (0, padding))
            # The pointer bridge requires physical packed storage, even when
            # an already aligned head did not need padding.
            qkv = _ensure_contiguous(qkv)
            cu_seqlens = _ensure_contiguous(cu_seqlens)
            out = packed_low_level.varlen_qkvpacked_fwd(
                qkv, cu_seqlens, int(max_seqlen), scale, bool(causal), wl, wr)
            return out[..., :head_dim] if padding else out
        head_dim = int(qkv.shape[-1])
        padding = (-head_dim) % 8
        if padding and _grad_enabled(qkv):
            # The native training kernel also requires aligned heads. Pad as
            # ordinary differentiable Torch operations, retaining the scale
            # of the original head and slicing the output back afterward.
            import torch.nn.functional as F
            scale = head_dim ** -0.5 if softmax_scale is None else float(softmax_scale)
            padded = F.pad(qkv, (0, padding))
            q, k, v = (_ensure_contiguous(padded[:, i]) for i in range(3))
            result = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                dropout_p, scale, causal, window_size, softcap, alibi_slopes,
                deterministic, return_attn_probs, *args, **kwargs)
            if return_attn_probs:
                return (result[0][..., :head_dim],) + tuple(result[1:])
            return result[..., :head_dim]
        if packed_split_enabled:
            split = _facade._split_qkvpacked_cuda(qkv)
            if split is not None:
                return flash_attn_varlen_func(
                    split[0], split[1], split[2], cu_seqlens, cu_seqlens,
                    max_seqlen, max_seqlen, dropout_p, softmax_scale, causal,
                    window_size, softcap, alibi_slopes, deterministic,
                    return_attn_probs, *args, **kwargs)
        return flash_attn_varlen_func(qkv[:, 0], qkv[:, 1], qkv[:, 2],
                                      cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                                      dropout_p, softmax_scale, causal, window_size,
                                      softcap, alibi_slopes, deterministic,
                                      return_attn_probs, *args, **kwargs)

    def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k,
                                        max_seqlen_q, max_seqlen_k,
                                        dropout_p=0.0, softmax_scale=None,
                                        causal=False, window_size=(-1, -1),
                                        softcap=0.0, alibi_slopes=None,
                                        deterministic=False,
                                        return_attn_probs=False, *args, **kwargs):
        _opaque_capture_boundary()
        if (packed_low_level is not None and _facade._native_supported_dtype(q)
                and _facade._native_supported_dtype(kv) and not _grad_enabled(q, kv)
                and float(dropout_p or 0.0) == 0.0 and not return_attn_probs):
            _check_args(dropout_p, softcap, alibi_slopes, return_attn_probs)
            wl, wr = _facade._window_size_pair(kwargs.get("window_size", window_size))
            scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
            return packed_low_level.varlen_kvpacked_fwd(
                _ensure_contiguous(q), _ensure_contiguous(kv),
                _ensure_contiguous(cu_seqlens_q), _ensure_contiguous(cu_seqlens_k),
                int(max_seqlen_q), int(max_seqlen_k), scale,
                bool(causal), wl, wr)
        if packed_split_enabled:
            split = _facade._split_kvpacked_cuda(kv)
            if split is not None:
                return flash_attn_varlen_func(
                    q, split[0], split[1], cu_seqlens_q, cu_seqlens_k,
                    max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale,
                    causal, window_size, softcap, alibi_slopes, deterministic,
                    return_attn_probs, *args, **kwargs)
        return flash_attn_varlen_func(q, kv[:, 0], kv[:, 1], cu_seqlens_q,
                                      cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                      dropout_p, softmax_scale, causal, window_size,
                                      softcap, alibi_slopes, deterministic,
                                      return_attn_probs, *args, **kwargs)

    mod.flash_attn_func = flash_attn_func
    mod.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
    mod.flash_attn_kvpacked_func = flash_attn_kvpacked_func
    mod.flash_attn_varlen_func = flash_attn_varlen_func
    mod.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    mod.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    return mod
