"""Regression tests ensuring ROCm Triton FlashAttention training kernels use int64 pointer offsets.

Issue #19043: 4D pointer offsets in ``triton_flash_training_kernel.py`` previously used
default ``int32`` arithmetic, wrapping to negative offsets once element counts reach ``2**31``.
"""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import sys
import types

import numpy as np
import pytest

KERNEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "backends"
    / "rocm"
    / "kernels"
    / "triton_flash_training_kernel.py"
)
PROVIDER_PATH = (
    Path(__file__).resolve().parents[4]
    / "backends"
    / "rocm"
    / "kernels"
    / "triton_flash_training.py"
)


class _StrictInt:
    """NumPy-backed scalar/tensor wrapper matching Triton int32/int64 wraparound rules."""

    def __init__(self, value, dtype=None):
        if isinstance(value, _StrictInt):
            arr = value.arr
        else:
            arr = np.asarray(value)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        elif arr.dtype == np.int64 and not isinstance(value, np.ndarray):
            arr = arr.astype(np.int32)
        self.arr = arr

    @property
    def dtype(self):
        return self.arr.dtype

    def to(self, dtype):
        return _StrictInt(self.arr.astype(dtype))

    def __getitem__(self, item):
        return _StrictInt(self.arr[item], dtype=self.arr.dtype)

    @staticmethod
    def _as_array(x):
        if isinstance(x, _StrictInt):
            return x.arr
        if isinstance(x, int):
            dt = np.int32 if -(1 << 31) <= x < (1 << 31) else np.int64
            return np.asarray(x, dtype=dt)
        return np.asarray(x)

    @classmethod
    def _coerce(cls, a, b):
        aa = cls._as_array(a)
        bb = cls._as_array(b)
        if aa.dtype == np.int64 or bb.dtype == np.int64:
            dt = np.int64
        elif np.issubdtype(aa.dtype, np.floating) or np.issubdtype(bb.dtype, np.floating):
            dt = np.float32
        elif aa.dtype == np.bool_ and bb.dtype == np.bool_:
            dt = np.bool_
        else:
            dt = np.int32
        return aa.astype(dt, copy=False), bb.astype(dt, copy=False)

    def _bin(self, other, fn):
        with np.errstate(over="ignore"):
            aa, bb = self._coerce(self, other)
            res = fn(aa, bb)
        return _StrictInt(res, dtype=res.dtype)

    def __add__(self, o): return self._bin(o, np.add)
    def __radd__(self, o): return _StrictInt(o)._bin(self, np.add)
    def __sub__(self, o): return self._bin(o, np.subtract)
    def __rsub__(self, o): return _StrictInt(o)._bin(self, np.subtract)
    def __mul__(self, o): return self._bin(o, np.multiply)
    def __rmul__(self, o): return _StrictInt(o)._bin(self, np.multiply)
    def __floordiv__(self, o): return self._bin(o, np.floor_divide)
    def __mod__(self, o): return self._bin(o, np.remainder)
    def __truediv__(self, o): return _StrictInt(self.arr.astype(np.float32) / np.asarray(o.arr if isinstance(o, _StrictInt) else o, dtype=np.float32), dtype=np.float32)
    def __rtruediv__(self, o): return _StrictInt(np.asarray(o.arr if isinstance(o, _StrictInt) else o, dtype=np.float32) / self.arr.astype(np.float32), dtype=np.float32)
    def __lt__(self, o): return self._bin(o, np.less)
    def __le__(self, o): return self._bin(o, np.less_equal)
    def __ge__(self, o): return self._bin(o, np.greater_equal)
    def __ne__(self, o): return self._bin(o, np.not_equal)
    def __eq__(self, o): return self._bin(o, np.equal)
    def __and__(self, o): return self._bin(o, np.bitwise_and)
    def __rand__(self, o): return _StrictInt(o, dtype=np.bool_ if isinstance(o, bool) else None)._bin(self, np.bitwise_and)
    def __int__(self): return int(self.arr)
    def __index__(self): return int(self.arr)


class _SymbolicPtr:
    """Base pointer capturing exact signed offset arrays produced by pointer arithmetic."""

    def __init__(self, name, offset=None):
        self.name = name
        self.offset = offset

    def __add__(self, off):
        arr = off.arr if isinstance(off, _StrictInt) else np.asarray(off)
        if self.offset is None:
            return _SymbolicPtr(self.name, arr)
        return _SymbolicPtr(self.name, self.offset + arr)


def _load_kernel_with_shim(pids):
    records = []

    fake_triton = types.ModuleType("triton")
    fake_triton.jit = lambda fn: fn

    fake_tl = types.ModuleType("triton.language")
    fake_tl.constexpr = int
    fake_tl.int32 = np.int32
    fake_tl.int64 = np.int64
    fake_tl.float32 = np.float32

    fake_math = types.SimpleNamespace(
        exp2=lambda x: _StrictInt(np.exp2(np.asarray(x.arr if isinstance(x, _StrictInt) else x, dtype=np.float32)), dtype=np.float32),
        log2=lambda x: _StrictInt(np.log2(np.maximum(np.asarray(x.arr if isinstance(x, _StrictInt) else x, dtype=np.float32), 1e-30)), dtype=np.float32),
    )
    fake_tl.math = fake_math
    fake_tl.program_id = lambda axis: _StrictInt(np.int32(pids[axis]), dtype=np.int32)
    fake_tl.arange = lambda start, end: _StrictInt(np.arange(start, end, dtype=np.int32), dtype=np.int32)
    fake_tl.full = lambda shape, val, dtype: _StrictInt(np.full(shape, val, dtype=dtype), dtype=dtype)
    fake_tl.minimum = lambda a, b: _StrictInt(np.minimum(a.arr if isinstance(a, _StrictInt) else a, b.arr if isinstance(b, _StrictInt) else b))
    fake_tl.maximum = lambda a, b: _StrictInt(np.maximum(a.arr if isinstance(a, _StrictInt) else a, b.arr if isinstance(b, _StrictInt) else b))
    fake_tl.cdiv = lambda a, b: _StrictInt((int(a) + int(b) - 1) // int(b), dtype=np.int32)
    fake_tl.abs = lambda x: _StrictInt(np.abs(x.arr if isinstance(x, _StrictInt) else x), dtype=np.float32)
    fake_tl.trans = lambda x: _StrictInt(np.swapaxes(x.arr, -1, -2), dtype=x.dtype)
    fake_tl.dot = lambda a, b: _StrictInt(a.arr.astype(np.float32) @ b.arr.astype(np.float32), dtype=np.float32)
    fake_tl.sum = lambda x, axis: _StrictInt(np.sum(x.arr, axis=axis), dtype=np.float32)
    fake_tl.max = lambda x, axis: _StrictInt(np.max(x.arr, axis=axis), dtype=x.dtype)
    fake_tl.where = lambda cond, a, b: _StrictInt(
        np.where(
            cond.arr if isinstance(cond, _StrictInt) else cond,
            a.arr if isinstance(a, _StrictInt) else a,
            b.arr if isinstance(b, _StrictInt) else b,
        ),
        dtype=np.float32,
    )

    def _load(ptr, mask=None, other=0):
        assert isinstance(ptr, _SymbolicPtr) and ptr.offset is not None
        records.append(("load", ptr.name, ptr.offset.dtype, ptr.offset.copy()))
        return _StrictInt(np.ones(ptr.offset.shape, dtype=np.float32), dtype=np.float32)

    def _store(ptr, val, mask=None):
        assert isinstance(ptr, _SymbolicPtr) and ptr.offset is not None
        records.append(("store", ptr.name, ptr.offset.dtype, ptr.offset.copy()))

    fake_tl.load = _load
    fake_tl.store = _store
    fake_triton.language = fake_tl

    saved = {k: sys.modules.get(k) for k in ("triton", "triton.language")}
    try:
        sys.modules["triton"] = fake_triton
        sys.modules["triton.language"] = fake_tl
        spec = importlib.util.spec_from_file_location("_test_triton_flash_training_kernel", KERNEL_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, records
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_pointer_offsets_do_not_overflow_int32_in_interpreter():
    """All 4 kernels and `_rows` must emit positive int64 offsets at >= 2**31."""
    # Exact geometry from #19043: B=1, H=17, M=1048576, D=128 at bh=16 -> offset = 2**31.
    M = 1048576
    N = 16
    H = 17
    D = 128
    BM = 16
    BN = 16
    bh = 16
    mod, records = _load_kernel_with_shim((0, bh))

    # 1. _rows with bh=16 -> h*hs = 16 * 1048576 * 128 = 2**31
    records.clear()
    mod._rows(
        _SymbolicPtr("X"),
        _StrictInt(0),
        _StrictInt(16),
        _StrictInt(np.arange(BM, dtype=np.int32)),
        _StrictInt(np.arange(D, dtype=np.int32)),
        H * M * D,
        M * D,
        D,
        M,
    )
    _, name, dt, off = records[-1]
    assert name == "X" and dt == np.int64
    assert int(off[0, 0]) == (1 << 31)

    # 1b. _rows with b=2, bs=2**30, h=0, r=0 -> b*bs = 2**31 (stride fits i32 ABI)
    records.clear()
    mod._rows(
        _SymbolicPtr("X_batch"),
        _StrictInt(2),
        _StrictInt(0),
        _StrictInt(np.arange(BM, dtype=np.int32)),
        _StrictInt(np.arange(D, dtype=np.int32)),
        1 << 30,
        0,
        0,
        M,
    )
    _, name, dt, off = records[-1]
    assert name == "X_batch" and dt == np.int64
    assert int(off[0, 0]) == (1 << 31)

    # 2. _rows with b=0, h=0, large row index * row stride >= 2**31
    records.clear()
    mod._rows(
        _SymbolicPtr("X_row"),
        _StrictInt(0),
        _StrictInt(0),
        _StrictInt(np.arange(1048576, 1048576 + BM, dtype=np.int32)),
        _StrictInt(np.arange(D, dtype=np.int32)),
        0,
        0,
        2048,
        1048576 + BM,
    )
    _, name, dt, off = records[-1]
    assert name == "X_row" and dt == np.int64
    assert int(off[0, 0]) == (1 << 31)

    # 3. flash_attn_fwd_train: O offset at bh=16 (h=16, b=0) and L offset
    records.clear()
    mod.flash_attn_fwd_train(
        _SymbolicPtr("Q"), _SymbolicPtr("K"), _SymbolicPtr("V"),
        _SymbolicPtr("O"), _SymbolicPtr("L"),
        M, N, H, 1,
        H * M * D, M * D, D,
        H * N * D, N * D, D,
        H * N * D, N * D, D,
        0.125,
        D=D, BM=BM, BN=BN, CAUSAL=False,
    )
    stores = {name: (dt, off) for op, name, dt, off in records if op == "store"}
    assert stores["O"][0] == np.int64
    assert int(stores["O"][1][0, 0]) == 16 * D
    assert stores["L"][0] == np.int64
    assert int(stores["L"][1][0]) == 16 * M

    # Also test flash_attn_fwd_train with b=1 so O offset exceeds 2**31:
    # B=2, H=17, M=1048576, D=128 at bh=17 (b=1, h=0) -> b*M*H*D = 17 * 2**27 > 2**31.
    mod_b1, records_b1 = _load_kernel_with_shim((0, 17))
    mod_b1.flash_attn_fwd_train(
        _SymbolicPtr("Q"), _SymbolicPtr("K"), _SymbolicPtr("V"),
        _SymbolicPtr("O"), _SymbolicPtr("L"),
        M, N, H, 1,
        H * M * D, M * D, D,
        H * N * D, N * D, D,
        H * N * D, N * D, D,
        0.125,
        D=D, BM=BM, BN=BN, CAUSAL=False,
    )
    stores_b1 = {name: (dt, off) for op, name, dt, off in records_b1 if op == "store"}
    assert stores_b1["O"][0] == np.int64
    assert int(stores_b1["O"][1][0, 0]) == 1 * M * H * D
    assert int(stores_b1["O"][1][0, 0]) > (1 << 31)

    # 4. flash_attn_bwd_preprocess with bh*M >= 2**31 (bh=2048, M=1048576)
    mod_pre, records_pre = _load_kernel_with_shim((0, 2048))
    mod_pre.flash_attn_bwd_preprocess(
        _SymbolicPtr("O"), _SymbolicPtr("DO"), _SymbolicPtr("DELTA"),
        M, 2049,
        0, M * D, D,
        0, M * D, D,
        D=D, BM=BM,
    )
    pre_stores = {name: (dt, off) for op, name, dt, off in records_pre if op == "store"}
    assert pre_stores["DELTA"][0] == np.int64
    assert int(pre_stores["DELTA"][1][0]) == (1 << 31)

    # 5. flash_attn_bwd_dq: exact #19043 reproducer (DQ offset == 2**31 at bh=16)
    records.clear()
    mod.flash_attn_bwd_dq(
        _SymbolicPtr("Q"), _SymbolicPtr("K"), _SymbolicPtr("V"),
        _SymbolicPtr("DO"), _SymbolicPtr("L"), _SymbolicPtr("DELTA"),
        _SymbolicPtr("DQ"),
        M, N, H, 1,
        H * M * D, M * D, D,
        H * N * D, N * D, D,
        H * N * D, N * D, D,
        H * M * D, M * D, D,
        0.125,
        D=D, BM=BM, BN=BN, CAUSAL=False,
    )
    dq_stores = {name: (dt, off) for op, name, dt, off in records if op == "store"}
    dq_loads = {name: (dt, off) for op, name, dt, off in records if op == "load"}
    assert dq_stores["DQ"][0] == np.int64
    assert int(dq_stores["DQ"][1][0, 0]) == (1 << 31)
    assert dq_loads["L"][0] == np.int64 and int(dq_loads["L"][1][0]) == 16 * M
    assert dq_loads["DELTA"][0] == np.int64 and int(dq_loads["DELTA"][1][0]) == 16 * M

    # 5b. flash_attn_bwd_dq with bh*M == 2**31 (bh=2048, M=1048576) -> L/DELTA loads >= 2**31
    mod_dq_row, records_dq_row = _load_kernel_with_shim((0, 2048))
    mod_dq_row.flash_attn_bwd_dq(
        _SymbolicPtr("Q"), _SymbolicPtr("K"), _SymbolicPtr("V"),
        _SymbolicPtr("DO"), _SymbolicPtr("L"), _SymbolicPtr("DELTA"),
        _SymbolicPtr("DQ"),
        M, N, 2049, 1,
        0, M * D, D,
        0, N * D, D,
        0, N * D, D,
        0, M * D, D,
        0.125,
        D=D, BM=BM, BN=BN, CAUSAL=False,
    )
    dq_row_loads = {name: (dt, off) for op, name, dt, off in records_dq_row if op == "load"}
    assert dq_row_loads["L"][0] == np.int64 and int(dq_row_loads["L"][1][0]) == (1 << 31)
    assert dq_row_loads["DELTA"][0] == np.int64 and int(dq_row_loads["DELTA"][1][0]) == (1 << 31)

    # 6. flash_attn_bwd_dkdv: DK/DV offset == 2**31 at bkh=16, N=1048576, D=128 (with GQA G=2)
    records.clear()
    mod.flash_attn_bwd_dkdv(
        _SymbolicPtr("Q"), _SymbolicPtr("K"), _SymbolicPtr("V"),
        _SymbolicPtr("DO"), _SymbolicPtr("L"), _SymbolicPtr("DELTA"),
        _SymbolicPtr("DK"), _SymbolicPtr("DV"),
        16, 1048576, 34, 2,
        34 * 16 * D, 16 * D, D,
        17 * 1048576 * D, 1048576 * D, D,
        17 * 1048576 * D, 1048576 * D, D,
        34 * 16 * D, 16 * D, D,
        0.125,
        D=D, BM=BM, BN=BN, CAUSAL=False,
    )
    kv_stores = {name: (dt, off) for op, name, dt, off in records if op == "store"}
    kv_loads = {name: (dt, off) for op, name, dt, off in records if op == "load"}
    assert kv_stores["DK"][0] == np.int64
    assert kv_stores["DV"][0] == np.int64
    assert int(kv_stores["DK"][1][0, 0]) == (1 << 31)
    assert int(kv_stores["DV"][1][0, 0]) == (1 << 31)
    assert kv_loads["L"][0] == np.int64 and int(kv_loads["L"][1][0]) == 33 * 16
    assert kv_loads["DELTA"][0] == np.int64 and int(kv_loads["DELTA"][1][0]) == 33 * 16


def _has_rocm_bitcode():
    candidates = []
    if devlib := os.environ.get("HIP_DEVICE_LIB_PATH"):
        candidates.append(Path(devlib))
    if rocm := os.environ.get("ROCM_PATH"):
        candidates.append(Path(rocm) / "amdgcn" / "bitcode")
    return any(p.is_dir() for p in candidates)


def _has_executable_ptxas(triton_backends):
    nv = triton_backends.get("nvidia")
    if nv is None:
        return False
    ptxas_env = os.environ.get("TRITON_PTXAS_PATH")
    if ptxas_env:
        return os.access(ptxas_env, os.X_OK)
    if shutil.which("ptxas"):
        return True
    nv_mod = sys.modules.get("triton.backends.nvidia.compiler")
    if nv_mod is None:
        import triton.backends.nvidia.compiler as nv_mod
    bundled = Path(nv_mod.__file__).parent / "bin" / "ptxas"
    return bundled.is_file() and os.access(bundled, os.X_OK)


def _select_ttir_target(triton, GPUTarget):
    """Select an actually usable Triton backend target without hardcoding CUDA."""
    import triton.backends as triton_backends_mod

    registered = triton_backends_mod.backends
    if ("hcu" in registered or "amd" in registered) and _has_rocm_bitcode():
        return GPUTarget("hip", "gfx928", 64)
    if _has_executable_ptxas(registered):
        return GPUTarget("cuda", 89, 32)
    pytest.skip("no usable Triton HIP (with ROCM_PATH/HIP_DEVICE_LIB_PATH bitcode) or CUDA (executable ptxas) backend")


def test_pointer_range_32_byte_bound_contract():
    """While `tt.pointer_range=32` is attached, provider guards must stay within 4 GiB - 8 B."""
    src = PROVIDER_PATH.read_text()
    if "tt.pointer_range" not in src:
        return
    assert "_MAX_BUFFER_BYTES = (1 << 32) - 8" in src
    assert "b*h*(m+127)*4>_MAX_BUFFER_BYTES" in src
    assert "max(b*h*(m+127)*d, b*hk*(n+127)*d)>2147483647//2" in src
    assert "sum((n-1)*s for n,s in zip(extents,strides)) <= 2147483647 // 2" in src


def test_ttir_pointer_offsets_are_i64_and_masks_stay_i32():
    """Compile all 4 training kernels with i32 ABI and assert every tt.addptr uses i64."""
    triton = pytest.importorskip("triton")
    compiler_mod = pytest.importorskip("triton.backends.compiler")
    ast_mod = pytest.importorskip("triton.compiler")
    GPUTarget = compiler_mod.GPUTarget
    ASTSource = ast_mod.ASTSource

    spec = importlib.util.spec_from_file_location("_ttir_triton_flash_training_kernel", KERNEL_PATH)
    kernels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels)

    target = _select_ttir_target(triton, GPUTarget)
    for causal in (False, True):
        for fn, bm, bn in (
            (kernels.flash_attn_fwd_train, 64, 32),
            (kernels.flash_attn_bwd_preprocess, 64, 0),
            (kernels.flash_attn_bwd_dq, 64, 32),
            (kernels.flash_attn_bwd_dkdv, 32, 32),
        ):
            consts = {"D": 128, "BM": bm}
            if bn:
                consts.update(BN=bn, CAUSAL=causal)
            sig = {}
            for name in fn.arg_names:
                if name in consts:
                    sig[name] = "constexpr"
                elif name in ("Q", "K", "V", "O", "DO", "DQ", "DK", "DV"):
                    sig[name] = "*bf16"
                elif name in ("L", "DELTA"):
                    sig[name] = "*fp32"
                elif name == "SCALE":
                    sig[name] = "fp32"
                else:
                    sig[name] = "i32"
            compiled = triton.compile(
                ASTSource(fn, sig, constexprs=consts),
                target=target,
                options={"num_warps": 4, "num_stages": 1},
            )
            ttir = compiled.asm["ttir"]
            addptrs = re.findall(r"tt\.addptr[^\n]+", ttir)
            assert addptrs, f"Expected tt.addptr in {fn.__name__}"
            non_i64_ptrs = [line for line in addptrs if "i64" not in line or "i32" in line]
            assert not non_i64_ptrs, f"Found non-i64 pointer offset in {fn.__name__}: {non_i64_ptrs}"
            i64_cmps = re.findall(r"arith\.cmpi[^\n]+i64", ttir)
            assert not i64_cmps, f"Unexpected i64 comparison in {fn.__name__}: {i64_cmps}"
