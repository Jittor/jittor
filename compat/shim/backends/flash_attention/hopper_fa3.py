"""Native Hopper (SM90) FlashAttention-3 lazy-graph backend for Jittor.

Compiles the upstream ``hopper/instantiations/flash_fwd_hdim{64,128}_{bf16,fp16}_sm90.cu``
kernels from ``JITTOR_FLASH_ATTN_JITTOR_SRC`` together with a tiny libtorch-free
``extern "C"`` bridge into a cached shared library loaded with ``RTLD_GLOBAL``.
Inference calls execute directly as lazy ``jt.code`` graph nodes on the Jittor
compute stream (zero host syncs, zero redundant contiguous copies on BHSD/BSHD
views, and CUDA-Graph capturable).
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import functools
import hashlib
import os
import pathlib
import subprocess
import threading
from typing import Optional

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import dispatch_context
from jittor.compat.diagnostics import EXPECTED, swallowed

_LOCK = threading.Lock()
_STATE: dict = {}

_BRIDGE_SOURCE = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <cutlass/numeric_types.h>
#include "flash.h"

namespace {

inline int jt_fa3_num_sm(int dev) {
    static int cache[64] = {0};
    if (dev >= 0 && dev < 64 && cache[dev] > 0) {
        return cache[dev];
    }
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
            && dev >= 0 && dev < 64 && count > 0) {
        cache[dev] = count;
    }
    return count > 0 ? count : 132;
}

inline int jt_fa3_round_multiple(int x, int m) {
    return (x + m - 1) / m * m;
}

inline int jt_fa3_round_headdim(int d) {
    return d <= 64 ? 64 : 128;
}

inline void jt_fa3_dispatch(Flash_fwd_params &params, cudaStream_t stream) {
    if (params.is_bf16) {
        if (params.d <= 64) {
            run_mha_fwd_<90, cutlass::bfloat16_t, 64, false, false, false, false>(params, stream);
        } else {
            run_mha_fwd_<90, cutlass::bfloat16_t, 128, false, false, false, false>(params, stream);
        }
    } else {
        if (params.d <= 64) {
            run_mha_fwd_<90, cutlass::half_t, 64, false, false, false, false>(params, stream);
        } else {
            run_mha_fwd_<90, cutlass::half_t, 128, false, false, false, false>(params, stream);
        }
    }
}

inline void jt_fa3_configure_window(
    Flash_fwd_params &params, int sq, int sk, int is_causal_flag, int wl, int wr
) {
    if (wl >= sk - 1) wl = -1;
    if (wr >= sq - 1) wr = -1;
    if (is_causal_flag) wr = 0;
    bool is_causal = (wl < 0 && wr == 0);
    bool is_local = (wl >= 0 || wr >= 0) && !is_causal;
    if (wl < 0 && wr >= 0) wl = sk - 1;
    if (wl >= 0 && wr < 0) wr = sq - 1;
    params.is_causal = is_causal;
    params.is_local = is_local;
    params.window_size_left = wl;
    params.window_size_right = wr;
}

}  // namespace

extern "C" void jt_fa3_sm90_dense_fwd(
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr, void* lse_ptr, int* sem_ptr,
    int b, int sq, int sk, int h, int hk, int d,
    int64_t q_bs, int64_t q_rs, int64_t q_hs,
    int64_t k_bs, int64_t k_rs, int64_t k_hs,
    int64_t v_bs, int64_t v_rs, int64_t v_hs,
    int64_t o_bs, int64_t o_rs, int64_t o_hs,
    float softmax_scale, int is_causal_flag, int wl, int wr, int is_bf16,
    cudaStream_t stream
) {
    if (b <= 0 || sq <= 0 || sk <= 0 || h <= 0 || hk <= 0 || d <= 0) return;
    int dev = 0;
    cudaGetDevice(&dev);

    Flash_fwd_params params = {};
    params.is_bf16 = (is_bf16 != 0);
    params.is_e4m3 = false;
    params.is_fp32 = false;
    params.q_ptr = q_ptr;
    params.k_ptr = k_ptr;
    params.v_ptr = v_ptr;
    params.o_ptr = o_ptr;
    params.softmax_lse_ptr = lse_ptr;
    params.q_batch_stride = q_bs; params.q_row_stride = q_rs; params.q_head_stride = q_hs;
    params.k_batch_stride = k_bs; params.k_row_stride = k_rs; params.k_head_stride = k_hs;
    params.v_batch_stride = v_bs; params.v_row_stride = v_rs; params.v_head_stride = v_hs;
    params.v_dim_stride = 1;
    params.o_batch_stride = o_bs; params.o_row_stride = o_rs; params.o_head_stride = o_hs;
    params.b = b;
    params.b_k = b;
    params.h = h;
    params.h_k = hk;
    params.seqlen_q = sq;
    params.seqlen_k = sk;
    params.seqlen_q_rounded = jt_fa3_round_multiple(sq, 128);
    params.seqlen_k_rounded = jt_fa3_round_multiple(sk, 128);
    params.d = d;
    params.d_rounded = jt_fa3_round_headdim(d);
    params.total_q = b * sq;
    params.total_k = b * sk;
    params.scale_softmax = softmax_scale;
    params.softcap = 0.0f;
    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    jt_fa3_configure_window(params, sq, sk, is_causal_flag, wl, wr);
    params.num_splits = 1;
    params.pack_gqa = false;
    params.arch = 90;
    params.num_sm = jt_fa3_num_sm(dev);
    bool persistent = (params.is_causal || params.is_local);
    if (persistent && sem_ptr != nullptr) {
        cudaMemsetAsync(sem_ptr, 0, sizeof(int), stream);
        params.tile_count_semaphore = sem_ptr;
    } else {
        params.tile_count_semaphore = nullptr;
    }
    jt_fa3_dispatch(params, stream);
}

extern "C" void jt_fa3_sm90_varlen_fwd(
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr, void* lse_ptr, int* sem_ptr,
    int* cu_q_ptr, int* cu_k_ptr,
    int total_q, int total_k, int b, int max_sq, int max_sk, int h, int hk, int d,
    int64_t q_rs, int64_t q_hs,
    int64_t k_rs, int64_t k_hs,
    int64_t v_rs, int64_t v_hs,
    int64_t o_rs, int64_t o_hs,
    float softmax_scale, int is_causal_flag, int wl, int wr, int is_bf16,
    cudaStream_t stream
) {
    if (b <= 0 || total_q <= 0 || max_sq <= 0 || max_sk <= 0 || h <= 0 || hk <= 0 || d <= 0) return;
    int dev = 0;
    cudaGetDevice(&dev);

    Flash_fwd_params params = {};
    params.is_bf16 = (is_bf16 != 0);
    params.is_e4m3 = false;
    params.is_fp32 = false;
    params.q_ptr = q_ptr;
    params.k_ptr = k_ptr;
    params.v_ptr = v_ptr;
    params.o_ptr = o_ptr;
    params.softmax_lse_ptr = lse_ptr;
    params.cu_seqlens_q = cu_q_ptr;
    params.cu_seqlens_k = cu_k_ptr;
    params.q_batch_stride = 0; params.q_row_stride = q_rs; params.q_head_stride = q_hs;
    params.k_batch_stride = 0; params.k_row_stride = k_rs; params.k_head_stride = k_hs;
    params.v_batch_stride = 0; params.v_row_stride = v_rs; params.v_head_stride = v_hs;
    params.v_dim_stride = 1;
    params.o_batch_stride = 0; params.o_row_stride = o_rs; params.o_head_stride = o_hs;
    params.b = b;
    params.b_k = b;
    params.h = h;
    params.h_k = hk;
    params.seqlen_q = max_sq;
    params.seqlen_k = max_sk;
    params.seqlen_q_rounded = jt_fa3_round_multiple(max_sq, 128);
    params.seqlen_k_rounded = jt_fa3_round_multiple(max_sk, 128);
    params.d = d;
    params.d_rounded = jt_fa3_round_headdim(d);
    params.total_q = total_q;
    params.total_k = total_k;
    params.scale_softmax = softmax_scale;
    params.softcap = 0.0f;
    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    jt_fa3_configure_window(params, max_sq, max_sk, is_causal_flag, wl, wr);
    params.num_splits = 1;
    params.pack_gqa = false;
    params.arch = 90;
    params.num_sm = jt_fa3_num_sm(dev);
    cudaMemsetAsync(sem_ptr, 0, sizeof(int), stream);
    params.tile_count_semaphore = sem_ptr;
    jt_fa3_dispatch(params, stream);
}
"""

_JT_HEADER = r"""
#include <stdint.h>
#include "stream_compat.h"

extern "C" void jt_fa3_sm90_dense_fwd(
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr, void* lse_ptr, int* sem_ptr,
    int b, int sq, int sk, int h, int hk, int d,
    int64_t q_bs, int64_t q_rs, int64_t q_hs,
    int64_t k_bs, int64_t k_rs, int64_t k_hs,
    int64_t v_bs, int64_t v_rs, int64_t v_hs,
    int64_t o_bs, int64_t o_rs, int64_t o_hs,
    float softmax_scale, int is_causal_flag, int wl, int wr, int is_bf16,
    cudaStream_t stream);

extern "C" void jt_fa3_sm90_varlen_fwd(
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr, void* lse_ptr, int* sem_ptr,
    int* cu_q_ptr, int* cu_k_ptr,
    int total_q, int total_k, int b, int max_sq, int max_sk, int h, int hk, int d,
    int64_t q_rs, int64_t q_hs,
    int64_t k_rs, int64_t k_hs,
    int64_t v_rs, int64_t v_hs,
    int64_t o_rs, int64_t o_hs,
    float softmax_scale, int is_causal_flag, int wl, int wr, int is_bf16,
    cudaStream_t stream);
"""

_INSTANTIATIONS = (
    "flash_fwd_hdim64_bf16_sm90.cu",
    "flash_fwd_hdim64_fp16_sm90.cu",
    "flash_fwd_hdim128_bf16_sm90.cu",
    "flash_fwd_hdim128_fp16_sm90.cu",
)

_FEATURE_FLAGS = (
    "-DFLASHATTENTION_DISABLE_BACKWARD",
    "-DFLASHATTENTION_DISABLE_PAGEDKV",
    "-DFLASHATTENTION_DISABLE_SPLIT",
    "-DFLASHATTENTION_DISABLE_APPENDKV",
    "-DFLASHATTENTION_DISABLE_SOFTCAP",
    "-DFLASHATTENTION_DISABLE_PACKGQA",
    "-DFLASHATTENTION_DISABLE_FP8",
    "-DFLASHATTENTION_DISABLE_SM8x",
    "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-DNDEBUG",
)


@functools.lru_cache(maxsize=8)
def _fa3_disabled(raw) -> bool:
    return os.fsdecode(raw).strip().lower() in ("0", "false", "no", "off")


def _raw_env(key: bytes):
    # On POSIX CPython the live bytes mapping avoids re-encoding the key
    # and handling a KeyError on every unset probe. Also support plain dicts.
    data = getattr(os.environ, "_data", None) if os.supports_bytes_environ else None
    return data.get(key) if data is not None else os.environ.get(key.decode("ascii"))


def _disabled_by_env() -> bool:
    raw = _raw_env(b"JITTOR_FLASH_ATTN_FA3")
    return bool(raw) and _fa3_disabled(raw)


_SM90_PROBE = None


def _is_sm90_only() -> bool:
    global _SM90_PROBE
    flags = jt.flags
    if not getattr(flags, "use_cuda", 0):
        return False
    archs = getattr(flags, "cuda_archs", None)
    if not archs:
        return False
    cached = _SM90_PROBE
    if cached is not None and cached[0] is flags and cached[1] == archs:
        return cached[2]
    # Keep a snapshot, since callers may update a list in place. Publish
    # key and result together and leave the library/root state independent.
    snapshot = list(archs) if isinstance(archs, list) else tuple(archs)
    normalized = tuple(map(int, snapshot))
    result = bool(normalized) and all(a == 90 for a in normalized)
    _SM90_PROBE = (flags, snapshot, result)
    return result


def _find_source_root(root: Optional[pathlib.Path] = None) -> Optional[pathlib.Path]:
    # A missing source is transient: re-read the key, but avoid path work
    # on the common unconfigured SM90 probe.
    source = _raw_env(b"JITTOR_FLASH_ATTN_JITTOR_SRC")
    if root is None and not source:
        return None
    candidates = []
    if root is not None:
        candidates.append(pathlib.Path(root))
    env_src = os.fsdecode(source).strip() if source else ""
    if env_src:
        candidates.append(pathlib.Path(env_src))
    for cand in candidates:
        hopper = cand / "hopper"
        cutlass_h = cand / "csrc" / "cutlass" / "include" / "cutlass" / "cutlass.h"
        if (hopper / "flash.h").is_file() and cutlass_h.is_file():
            if all((hopper / "instantiations" / name).is_file() for name in _INSTANTIATIONS):
                return cand.resolve()
    return None


def _cache_dir() -> pathlib.Path:
    root = (os.environ.get("JITTOR_TORCH_CACHE_ROOT") or "").strip()
    if root:
        return pathlib.Path(root) / "fa3_sm90"
    return pathlib.Path(jt.flags.cache_path) / "fa3_sm90"


def _build_or_load(root: pathlib.Path) -> Optional[ctypes.CDLL]:
    from jittor.build import compiler

    nvcc = getattr(compiler, "nvcc_path", None)
    cc = getattr(compiler, "cc_path", None)
    if not nvcc or not cc:
        return None
    hopper_dir = root / "hopper"
    cutlass_inc = root / "csrc" / "cutlass" / "include"

    digest = hashlib.sha256()
    digest.update(_BRIDGE_SOURCE.encode("utf-8"))
    digest.update(str(nvcc).encode("utf-8"))
    digest.update(str(cc).encode("utf-8"))
    for rel in ("flash.h", "flash_fwd_launch_template.h"):
        p = hopper_dir / rel
        if p.is_file():
            digest.update(p.read_bytes())
    tag = digest.hexdigest()[:16]

    out_dir = _cache_dir() / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "libjt_fa3_sm90.so"

    if not so_path.is_file():
        bridge_cu = out_dir / "jt_fa3_sm90_bridge.cu"
        if not bridge_cu.is_file() or bridge_cu.read_text(encoding="utf-8") != _BRIDGE_SOURCE:
            bridge_cu.write_text(_BRIDGE_SOURCE, encoding="utf-8")

        cuda_incs = list(getattr(compiler, "cuda_include_dirs", ()) or ())
        inc_flags = [
            f"-I{hopper_dir}",
            f"-I{cutlass_inc}",
            *(f"-I{d}" for d in cuda_incs if d and os.path.isdir(d)),
        ]
        nvcc_common = [
            nvcc,
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-Xcompiler=-fPIC",
            f"-ccbin={cc}",
            "-gencode",
            "arch=compute_90a,code=sm_90a",
            *_FEATURE_FLAGS,
            *inc_flags,
        ]
        units = [
            (bridge_cu, out_dir / "jt_fa3_sm90_bridge.o"),
            *(
                (hopper_dir / "instantiations" / name, out_dir / (name[:-3] + ".o"))
                for name in _INSTANTIATIONS
            ),
        ]

        def _compile_one(item):
            src_file, obj_file = item
            if obj_file.is_file() and obj_file.stat().st_size > 0:
                return obj_file
            tmp_obj = obj_file.with_suffix(f".{os.getpid()}.o")
            cmd = [*nvcc_common, "-c", str(src_file), "-o", str(tmp_obj)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                try:
                    tmp_obj.unlink(missing_ok=True)
                except OSError as exc:
                    swallowed("hopper_fa3._build_or_load: tmp_obj.unlink", exc)
                raise RuntimeError(
                    f"nvcc failed for {src_file.name}:\n{res.stderr[-4000:]}"
                )
            os.replace(tmp_obj, obj_file)
            return obj_file

        jobs = max(1, min(len(units), int(os.environ.get("JITTOR_CPP_EXTENSION_JOBS", "5"))))
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            objs = list(pool.map(_compile_one, units))

        tmp_so = out_dir / f"libjt_fa3_sm90.{os.getpid()}.so"
        link_cmd = [
            cc,
            "-shared",
            "-fPIC",
            *(str(o) for o in objs),
            "-o",
            str(tmp_so),
        ]
        res = subprocess.run(link_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            try:
                tmp_so.unlink(missing_ok=True)
            except OSError as exc:
                swallowed("hopper_fa3._build_or_load: tmp_so.unlink", exc)
            raise RuntimeError(f"link failed for libjt_fa3_sm90.so:\n{res.stderr[-4000:]}")
        os.replace(tmp_so, so_path)

    return ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)


def ensure_loaded(root: Optional[pathlib.Path] = None) -> bool:
    if _disabled_by_env() or not _is_sm90_only():
        return False
    if _STATE.get("lib") is not None:
        return True
    src_root = _find_source_root(root)
    if src_root is None:
        return False
    root_key = ("root_build", str(src_root))
    if root_key in _STATE:
        return _STATE[root_key] is not None
    with _LOCK:
        if _STATE.get("lib") is not None:
            return True
        if root_key in _STATE:
            return _STATE[root_key] is not None
        try:
            lib = _build_or_load(src_root)
        except EXPECTED as exc:
            swallowed("hopper_fa3.ensure_loaded: _build_or_load", exc)
            jt.LOG.w(f"Hopper FA3 sm_90a build/load failed, falling back to FA2: {exc}")
            lib = None
        _STATE[root_key] = lib
        if lib is not None:
            _STATE["lib"] = lib
        return lib is not None


def _all_cuda_operands(*tensors) -> bool:
    dev_id = None
    for t in tensors:
        ctx = dispatch_context(t)
        if ctx.backend != "cuda":
            return False
        if dev_id is None:
            dev_id = ctx.device_id
        elif ctx.device_id != dev_id:
            return False
    return True


def can_run_inference(dtype_name: str, head_dim: int, h: int, hk: int,
                      dropout_p: float = 0.0, softcap: float = 0.0,
                      alibi_slopes=None, return_attn_probs: bool = False) -> bool:
    if dtype_name not in ("float16", "bfloat16"):
        return False
    if float(dropout_p or 0.0) != 0.0 or float(softcap or 0.0) != 0.0:
        return False
    if alibi_slopes is not None or return_attn_probs:
        return False
    d = int(head_dim)
    if d <= 0 or d > 128 or (d % 8) != 0:
        return False
    if int(h) <= 0 or int(hk) <= 0 or (int(h) % int(hk)) != 0:
        return False
    return True


# In Jittor, zero-copy storage views (as_strided / split / slice / view) carry
# producer "clone" with _storage_view_is_physical() == True, whereas materializing
# .clone() copies carry producer "copy" / "" with no view base.
_PURE_VIEW_PRODUCERS = frozenset(("", "getitem", "reshape", "transpose", "permute", "clone"))


def _walk_contiguous_base(t: jt.Var):
    """Follow physical view links up to a zero-offset contiguous storage base of matching dtype."""
    dt = _jittor_dtype_name(t.dtype)
    cur = t
    for _ in range(6):
        if cur._producer_name() not in _PURE_VIEW_PRODUCERS:
            return None
        if not cur._storage_view_is_physical():
            return None
        base = cur._view_base_object()
        if not isinstance(base, jt.Var):
            return None
        if _jittor_dtype_name(base.dtype) != dt:
            return None
        if cur._saved_storage_version()[1] != base._saved_storage_version()[1]:
            return None
        if base._storage_is_contiguous() and int(base._storage_offset()) == 0:
            return base
        cur = base
    return None


def _peel_4d_qkv_view(t: jt.Var, is_bshd: bool):
    """Peel a 4D [B, H, S, D] (is_bshd=False) or [B, S, H, D] (is_bshd=True) tensor.

    Returns `(phys_var, mode)` where mode is:
      0: contiguous BHSD [B, H, S, D]
      1: contiguous BSHD [B, S, H, D]
      2: contiguous [B, S, C_tot] slice at offset 0 (Q slice of fused QKV)
      3: contiguous [B, S, C_tot] slice at offset C_tot - 2*H*D (K slice of fused QKV)
      4: contiguous [B, S, C_tot] slice at offset C_tot - H*D (V slice of fused QKV)
    Falls back to contiguous materialization (mode 1 if is_bshd else 0) otherwise.
    """
    if is_bshd:
        b, s_len, h, d = (int(x) for x in t.shape)
    else:
        b, h, s_len, d = (int(x) for x in t.shape)

    if t._storage_is_contiguous() and int(t._storage_offset()) == 0:
        return t, (1 if is_bshd else 0)

    dt = _jittor_dtype_name(t.dtype)
    if not is_bshd:
        if tuple(t._transpose_view_axes()) == (0, 2, 1, 3):
            src = t._transpose_view_source()
            if (src is not None and isinstance(src, jt.Var)
                    and _jittor_dtype_name(src.dtype) == dt
                    and tuple(int(x) for x in src.shape) == (b, s_len, h, d)
                    and src._storage_is_contiguous() and int(src._storage_offset()) == 0):
                return src, 1
        if int(t._storage_offset()) == 0:
            st4 = tuple(int(x) for x in t._storage_strides())
            expected = (s_len * h * d, d, h * d, 1)
            if (len(st4) == 4 and all(s >= 0 for s in st4)
                    and not any(sz > 1 and st != exp for sz, st, exp in zip(t.shape, st4, expected))):
                restored = t._storage_permute((0, 2, 1, 3))
                if (tuple(int(x) for x in restored.shape) == (b, s_len, h, d)
                        and restored._storage_is_contiguous() and int(restored._storage_offset()) == 0):
                    return restored, 1

    # Check zero-copy strided slice of a zero-offset contiguous [B, S, C_tot] fused QKV base.
    base = _walk_contiguous_base(t)
    if base is not None and b > 0 and s_len > 0 and h > 0 and d > 0:
        st = tuple(int(x) for x in t._storage_strides())
        off = int(t._storage_offset())
        if len(st) == 4 and st[0] >= 0 and st[1] >= 0 and st[2] >= 0 and st[3] == 1 and off >= 0 and (off % 8) == 0:
            bs = st[0]
            rs = st[1] if is_bshd else st[2]
            hs = st[2] if is_bshd else st[1]
            c_tot = rs
            if (c_tot >= h * d and (c_tot % 8) == 0
                    and (h <= 1 or hs == d)
                    and (b <= 1 or bs == s_len * c_tot)
                    and int(base.numel()) == b * s_len * c_tot):
                hd = h * d
                mode = None
                if off == 0:
                    mode = 2
                elif off == c_tot - hd:
                    mode = 4
                elif off == c_tot - 2 * hd:
                    mode = 3
                if mode is not None and off + hd <= c_tot:
                    phys = base if tuple(int(x) for x in base.shape) == (b, s_len, c_tot) else base.reshape((b, s_len, c_tot))
                    if phys._storage_is_contiguous() and int(phys._storage_offset()) == 0:
                        return phys, mode

    return t.contiguous(), (1 if is_bshd else 0)


def _peel_varlen_view(t: jt.Var):
    """Peel a 3D varlen [T, H, D] tensor.

    Returns `(phys_var, mode)` where mode is:
      0: contiguous [T, H, D]
      1: contiguous [T, C_tot] slice at offset 0 (Q slice of fused QKV)
      2: contiguous [T, C_tot] slice at offset C_tot - 2*H*D (K slice of fused QKV)
      3: contiguous [T, C_tot] slice at offset C_tot - H*D (V slice of fused QKV)
    """
    total, h, d = (int(x) for x in t.shape)
    if t._storage_is_contiguous() and int(t._storage_offset()) == 0:
        return t, 0

    base = _walk_contiguous_base(t)
    if base is not None and total > 0 and h > 0 and d > 0:
        st = tuple(int(x) for x in t._storage_strides())
        off = int(t._storage_offset())
        if len(st) == 3 and st[0] >= 0 and st[1] >= 0 and st[2] == 1 and off >= 0 and (off % 8) == 0:
            c_tot = st[0]
            hs = st[1]
            hd = h * d
            if (c_tot >= hd and (c_tot % 8) == 0
                    and (h <= 1 or hs == d)
                    and int(base.numel()) == total * c_tot):
                mode = None
                if off == 0:
                    mode = 1
                elif off == c_tot - hd:
                    mode = 3
                elif off == c_tot - 2 * hd:
                    mode = 2
                if mode is not None and off + hd <= c_tot:
                    phys = base if tuple(int(x) for x in base.shape) == (total, c_tot) else base.reshape((total, c_tot))
                    if phys._storage_is_contiguous() and int(phys._storage_offset()) == 0:
                        return phys, mode

    return t.contiguous(), 0


def _dense_operand_exprs(in_idx: int, mode: int, s_var: str, h_var: str):
    p = f"in{in_idx}_p"
    if mode == 0:
        return (f"(void*){p}", f"(int64_t){s_var} * {h_var} * d", "(int64_t)d", f"(int64_t){s_var} * d")
    if mode == 1:
        return (f"(void*){p}", f"(int64_t){s_var} * {h_var} * d", f"(int64_t){h_var} * d", "(int64_t)d")
    c_expr = f"(int64_t)in{in_idx}_shape2"
    if mode == 2:
        ptr = f"(void*){p}"
    elif mode == 3:
        ptr = f"(void*)((const uint16_t*){p} + ({c_expr} - 2 * (int64_t){h_var} * d))"
    else:
        ptr = f"(void*)((const uint16_t*){p} + ({c_expr} - (int64_t){h_var} * d))"
    return (ptr, f"(int64_t){s_var} * {c_expr}", c_expr, "(int64_t)d")


@functools.lru_cache(maxsize=256)
def _dense_cuda_src(q_mode: int, k_mode: int, v_mode: int, o_bshd: int,
                    h_const: int, hk_const: int, d_const: int,
                    scale: float, is_causal: int, wl: int, wr: int, is_bf16: int) -> str:
    sq_expr = "in0_shape2" if q_mode == 0 else "in0_shape1"
    sk_expr = "in1_shape2" if k_mode == 0 else "in1_shape1"
    h_expr = str(int(h_const)) if q_mode >= 2 else ("in0_shape1" if q_mode == 0 else "in0_shape2")
    hk_expr = str(int(hk_const)) if k_mode >= 2 else ("in1_shape1" if k_mode == 0 else "in1_shape2")
    d_expr = str(int(d_const)) if q_mode >= 2 else "in0_shape3"
    q_ptr, q_bs, q_rs, q_hs = _dense_operand_exprs(0, q_mode, "sq", "h")
    k_ptr, k_bs, k_rs, k_hs = _dense_operand_exprs(1, k_mode, "sk", "hk")
    v_ptr, v_bs, v_rs, v_hs = _dense_operand_exprs(2, v_mode, "sk", "hk")
    o_rs = "(int64_t)h * d" if o_bshd else "(int64_t)d"
    o_hs = "(int64_t)d" if o_bshd else "(int64_t)sq * d"
    return f"""
int dev = 0;
CHECK(cudaGetDevice(&dev) == cudaSuccess);
int b = (int)in0_shape0;
int sq = (int){sq_expr};
int sk = (int){sk_expr};
int h = (int){h_expr};
int hk = (int){hk_expr};
int d = (int){d_expr};
int64_t o_bs = (int64_t)sq * h * d;
jt_fa3_sm90_dense_fwd(
    {q_ptr}, {k_ptr}, {v_ptr}, (void*)out0_p, (void*)out1_p, (int*)out2_p,
    b, sq, sk, h, hk, d,
    {q_bs}, {q_rs}, {q_hs},
    {k_bs}, {k_rs}, {k_hs},
    {v_bs}, {v_rs}, {v_hs},
    o_bs, {o_rs}, {o_hs},
    {float(scale)!r}f, {int(is_causal)}, {int(wl)}, {int(wr)}, {int(is_bf16)},
    jittor::cuda_compute_stream(dev));
"""


def dense_fwd_graph(q: jt.Var, k: jt.Var, v: jt.Var, scale: float,
                    causal: bool = False, wl: int = -1, wr: int = -1,
                    root: Optional[pathlib.Path] = None) -> Optional[jt.Var]:
    """Dense BSHD [B, S, H, D] Hopper FA3 forward as a lazy jt.code graph node."""
    if not ensure_loaded(root):
        return None
    if not _all_cuda_operands(q, k, v):
        return None
    if len(q.shape) != 4 or len(k.shape) != 4 or len(v.shape) != 4:
        return None
    dtype = _jittor_dtype_name(q.dtype)
    if _jittor_dtype_name(k.dtype) != dtype or _jittor_dtype_name(v.dtype) != dtype:
        return None
    b, sq, h, d = (int(x) for x in q.shape)
    kb, sk, hk, kd = (int(x) for x in k.shape)
    if kb != b or kd != d or tuple(int(x) for x in v.shape) != (b, sk, hk, d):
        return None
    if b <= 0 or sq <= 0 or sk <= 0 or not can_run_inference(dtype, d, h, hk):
        return None
    q_phys, q_mode = _peel_4d_qkv_view(q, is_bshd=True)
    k_phys, k_mode = _peel_4d_qkv_view(k, is_bshd=True)
    v_phys, v_mode = _peel_4d_qkv_view(v, is_bshd=True)
    is_bf16 = 1 if dtype == "bfloat16" else 0
    src = _dense_cuda_src(
        q_mode, k_mode, v_mode, 1,
        h if q_mode >= 2 else 0,
        hk if k_mode >= 2 else 0,
        d if q_mode >= 2 else 0,
        float(scale), int(bool(causal)), int(wl), int(wr), is_bf16,
    )
    out, _lse, _sem = jt.code(
        [(b, sq, h, d), (b, h, sq), (1,)],
        [q_phys.dtype, "float32", "int32"],
        [q_phys, k_phys, v_phys],
        cuda_header=_JT_HEADER,
        cuda_src=src,
    )
    return out


def sdpa_fwd_graph(query: jt.Var, key: jt.Var, value: jt.Var, scale: float,
                   is_causal: bool = False,
                   root: Optional[pathlib.Path] = None) -> Optional[jt.Var]:
    """SDPA BHSD [..., H, S, D] Hopper FA3 forward with zero-copy BSHD/BHSD/QKV support."""
    if not ensure_loaded(root):
        return None
    if not _all_cuda_operands(query, key, value):
        return None
    if len(query.shape) < 4 or len(key.shape) != len(query.shape) or len(value.shape) != len(query.shape):
        return None
    dtype = _jittor_dtype_name(query.dtype)
    if _jittor_dtype_name(key.dtype) != dtype or _jittor_dtype_name(value.dtype) != dtype:
        return None
    prefix = tuple(int(x) for x in query.shape[:-3])
    if tuple(int(x) for x in key.shape[:-3]) != prefix or tuple(int(x) for x in value.shape[:-3]) != prefix:
        return None
    batch = 1
    for sz in prefix:
        batch *= sz
    h, sq, d = int(query.shape[-3]), int(query.shape[-2]), int(query.shape[-1])
    hk, sk, kd = int(key.shape[-3]), int(key.shape[-2]), int(key.shape[-1])
    if kd != d or tuple(int(x) for x in value.shape[-3:]) != (hk, sk, d):
        return None
    if batch <= 0 or sq <= 0 or sk <= 0 or not can_run_inference(dtype, d, h, hk):
        return None

    if len(prefix) == 1:
        q4, k4, v4 = query, key, value
    else:
        q4 = query.reshape((batch, h, sq, d))
        k4 = key.reshape((batch, hk, sk, d))
        v4 = value.reshape((batch, hk, sk, d))

    q_phys, q_mode = _peel_4d_qkv_view(q4, is_bshd=False)
    k_phys, k_mode = _peel_4d_qkv_view(k4, is_bshd=False)
    v_phys, v_mode = _peel_4d_qkv_view(v4, is_bshd=False)
    # Match PyTorch flash_sdp output layout: write BSHD when query arrived in BSHD layout.
    o_bshd = 1 if q_mode != 0 else 0
    out_shape = (batch, sq, h, d) if o_bshd else (batch, h, sq, d)
    is_bf16 = 1 if dtype == "bfloat16" else 0
    src = _dense_cuda_src(
        q_mode, k_mode, v_mode, o_bshd,
        h if q_mode >= 2 else 0,
        hk if k_mode >= 2 else 0,
        d if q_mode >= 2 else 0,
        float(scale), int(bool(is_causal)), -1, 0 if is_causal else -1, is_bf16,
    )
    out, _lse, _sem = jt.code(
        [out_shape, (batch, h, sq), (1,)],
        [q_phys.dtype, "float32", "int32"],
        [q_phys, k_phys, v_phys],
        cuda_header=_JT_HEADER,
        cuda_src=src,
    )
    if o_bshd:
        out = out.permute(0, 2, 1, 3)
    if len(prefix) != 1:
        out = out.reshape(prefix + (h, sq, d))
    return out


def _varlen_operand_exprs(in_idx: int, mode: int, h_var: str):
    p = f"in{in_idx}_p"
    if mode == 0:
        return (f"(void*){p}", f"(int64_t){h_var} * d")
    c_expr = f"(int64_t)in{in_idx}_shape1"
    if mode == 1:
        ptr = f"(void*){p}"
    elif mode == 2:
        ptr = f"(void*)((const uint16_t*){p} + ({c_expr} - 2 * (int64_t){h_var} * d))"
    else:
        ptr = f"(void*)((const uint16_t*){p} + ({c_expr} - (int64_t){h_var} * d))"
    return (ptr, c_expr)


@functools.lru_cache(maxsize=256)
def _varlen_cuda_src(q_mode: int, k_mode: int, v_mode: int,
                     h_const: int, hk_const: int, d_const: int,
                     single_seq: bool, max_sq: int, max_sk: int, scale: float,
                     is_causal: int, wl: int, wr: int, is_bf16: int) -> str:
    msq_expr = "(int)in0_shape0" if single_seq else str(int(max_sq))
    msk_expr = "(int)in1_shape0" if single_seq else str(int(max_sk))
    h_expr = str(int(h_const)) if q_mode != 0 else "in0_shape1"
    hk_expr = str(int(hk_const)) if k_mode != 0 else "in1_shape1"
    d_expr = str(int(d_const)) if q_mode != 0 else "in0_shape2"
    q_ptr, q_rs = _varlen_operand_exprs(0, q_mode, "h")
    k_ptr, k_rs = _varlen_operand_exprs(1, k_mode, "hk")
    v_ptr, v_rs = _varlen_operand_exprs(2, v_mode, "hk")
    return f"""
int dev = 0;
CHECK(cudaGetDevice(&dev) == cudaSuccess);
int total_q = (int)in0_shape0;
int total_k = (int)in1_shape0;
int h = (int){h_expr};
int hk = (int){hk_expr};
int d = (int){d_expr};
int b = (int)in3_shape0 - 1;
int max_sq = {msq_expr};
int max_sk = {msk_expr};
int64_t o_rs = (int64_t)h * d;
jt_fa3_sm90_varlen_fwd(
    {q_ptr}, {k_ptr}, {v_ptr}, (void*)out0_p, (void*)out1_p, (int*)out2_p,
    (int*)in3_p, (int*)in4_p,
    total_q, total_k, b, max_sq, max_sk, h, hk, d,
    {q_rs}, (int64_t)d,
    {k_rs}, (int64_t)d,
    {v_rs}, (int64_t)d,
    o_rs, (int64_t)d,
    {float(scale)!r}f, {int(is_causal)}, {int(wl)}, {int(wr)}, {int(is_bf16)},
    jittor::cuda_compute_stream(dev));
"""


def varlen_fwd_graph(q: jt.Var, k: jt.Var, v: jt.Var,
                     cu_seqlens_q: jt.Var, cu_seqlens_k: jt.Var,
                     max_seqlen_q: int, max_seqlen_k: int,
                     scale: float, causal: bool = False,
                     wl: int = -1, wr: int = -1,
                     root: Optional[pathlib.Path] = None) -> Optional[jt.Var]:
    """Varlen [total_q, H, D] Hopper FA3 forward as a lazy jt.code graph node."""
    if not ensure_loaded(root):
        return None
    if not _all_cuda_operands(q, k, v, cu_seqlens_q, cu_seqlens_k):
        return None
    if len(q.shape) != 3 or len(k.shape) != 3 or len(v.shape) != 3:
        return None
    if len(cu_seqlens_q.shape) != 1 or len(cu_seqlens_k.shape) != 1:
        return None
    dtype = _jittor_dtype_name(q.dtype)
    if _jittor_dtype_name(k.dtype) != dtype or _jittor_dtype_name(v.dtype) != dtype:
        return None
    total_q, h, d = (int(x) for x in q.shape)
    total_k, hk, kd = (int(x) for x in k.shape)
    if kd != d or tuple(int(x) for x in v.shape) != (total_k, hk, d):
        return None
    b = int(cu_seqlens_q.shape[0]) - 1
    if (b <= 0 or int(cu_seqlens_k.shape[0]) != b + 1
            or total_q <= 0 or total_k <= 0
            or int(max_seqlen_q) <= 0 or int(max_seqlen_k) <= 0
            or not can_run_inference(dtype, d, h, hk)):
        return None
    q_phys, q_mode = _peel_varlen_view(q)
    k_phys, k_mode = _peel_varlen_view(k)
    v_phys, v_mode = _peel_varlen_view(v)
    cu_q = cu_seqlens_q.int32() if _jittor_dtype_name(cu_seqlens_q.dtype) != "int32" else cu_seqlens_q
    cu_k = cu_seqlens_k.int32() if _jittor_dtype_name(cu_seqlens_k.dtype) != "int32" else cu_seqlens_k
    cu_q = cu_q if cu_q._storage_is_contiguous() else cu_q.contiguous()
    cu_k = cu_k if cu_k._storage_is_contiguous() else cu_k.contiguous()
    is_bf16 = 1 if dtype == "bfloat16" else 0
    single_seq = (b == 1 and int(max_seqlen_q) == total_q and int(max_seqlen_k) == total_k)
    src = _varlen_cuda_src(
        q_mode, k_mode, v_mode,
        h if q_mode != 0 else 0,
        hk if k_mode != 0 else 0,
        d if q_mode != 0 else 0,
        single_seq,
        0 if single_seq else int(max_seqlen_q),
        0 if single_seq else int(max_seqlen_k),
        float(scale),
        int(bool(causal)),
        int(wl),
        int(wr),
        is_bf16,
    )
    out, _lse, _sem = jt.code(
        [(total_q, h, d), (h, total_q), (1,)],
        [q_phys.dtype, "float32", "int32"],
        [q_phys, k_phys, v_phys, cu_q, cu_k],
        cuda_header=_JT_HEADER,
        cuda_src=src,
    )
    return out
