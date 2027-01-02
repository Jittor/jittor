"""Regression tests for precompiled eager_misc_f32.cu and FastCublasEager guards."""

import ctypes
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

import jittor as jt
from _helpers.child_process import run_python_child


pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


def _core_cdll():
    import jittor_core
    return ctypes.CDLL(jittor_core.__file__)


def _find_symbol(lib, prefix):
    import jittor_core
    out = subprocess.check_output(
        ["nm", "-D", "--defined-only", jittor_core.__file__], text=True
    )
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and prefix in parts[2]:
            return getattr(lib, parts[2])
    raise AttributeError(f"symbol containing {prefix} not found")


def test_cublas_eager_unbound_thread_does_not_activate_device0():
    """P1 #1: unbound worker thread must return False without activating Device 0."""
    with jt.flag_scope(use_cuda=1):
        _ = jt.ones((4,), dtype="float32").sync()
        lib = _core_cdll()
        can_launch = _find_symbol(lib, "cuda_fast_cublas_eager_can_launch")
        can_launch.argtypes = [ctypes.c_int]
        can_launch.restype = ctypes.c_bool

        cu = ctypes.CDLL("libcuda.so.1")
        cu_ctx_get_current = cu.cuCtxGetCurrent
        cu_ctx_get_current.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cu_ctx_get_current.restype = ctypes.c_int

        out = {}

        def worker():
            ctx_before = ctypes.c_void_p(0)
            cu_ctx_get_current(ctypes.byref(ctx_before))
            ok0 = can_launch(0)
            ok1 = can_launch(1)
            ctx_after = ctypes.c_void_p(0)
            cu_ctx_get_current(ctypes.byref(ctx_after))
            out["before"] = ctx_before.value
            out["after"] = ctx_after.value
            out["ok0"] = ok0
            out["ok1"] = ok1

        t = threading.Thread(target=worker)
        t.start()
        t.join()

        assert out["before"] is None
        assert out["ok0"] is False
        assert out["ok1"] is False
        assert out["after"] is None, "can_launch_in_current_ctx implicitly bound a CUDA context"


def test_cublas_eager_rejects_mismatched_device_and_runs_on_bound_device():
    """P1 #1: reject Device-0 launch on Device-1 pointers; succeed when bound to Device 1."""
    if jt.get_device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")

    with jt.flag_scope(use_cuda=1):
        lib = _core_cdll()
        can_launch = _find_symbol(lib, "cuda_fast_cublas_eager_can_launch")
        can_launch.argtypes = [ctypes.c_int]
        can_launch.restype = ctypes.c_bool

        sgemm = _find_symbol(lib, "cuda_fast_cublas_eager_sgemm_nt")
        sgemm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        sgemm.restype = ctypes.c_bool

        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((8, 64)).astype(np.float32)
        w_np = rng.standard_normal((32, 64)).astype(np.float32)

        try:
            jt.core.set_device(1)
            x1 = jt.array(x_np).sync()
            w1 = jt.array(w_np).sync()
            y1 = jt.zeros((8, 32), dtype="float32").sync()

            # Switch current thread to Device 0: launching on dev_id=1 must fail closed.
            jt.core.set_device(0)
            _ = jt.ones((4,), dtype="float32").sync()
            assert can_launch(0) is True
            assert can_launch(1) is False
            assert sgemm(x1.raw_ptr, w1.raw_ptr, y1.raw_ptr, 8, 32, 64, 1) is False

            # Switch to Device 1: launching on dev_id=1 must succeed cleanly with exact output.
            jt.core.set_device(1)
            assert can_launch(1) is True
            assert sgemm(x1.raw_ptr, w1.raw_ptr, y1.raw_ptr, 8, 32, 64, 1) is True
            jt.sync_all(True)
            np.testing.assert_allclose(y1.numpy(), x_np @ w_np.T, rtol=1e-4, atol=1e-4)
        finally:
            jt.core.set_device(0)


def test_eager_misc_f32_dim_validation_fail_closed():
    """P2 #3: negative dims and E>0 with N==0 (or K==0) fail closed; E==0 / C==0 no-op."""
    with jt.flag_scope(use_cuda=1):
        _ = jt.ones((4,), dtype="float32").sync()
        lib = _core_cdll()

        gather_rows = _find_symbol(lib, "cuda_fast_eager_gather_rows_2d_f32")
        gather_rows.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ]
        gather_rows.restype = ctypes.c_bool

        gather_pairs = _find_symbol(lib, "cuda_fast_eager_gather_pairs_2d_f32")
        gather_pairs.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        gather_pairs.restype = ctypes.c_bool

        index_add = _find_symbol(lib, "cuda_fast_eager_index_add_dim0_f32")
        index_add.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        index_add.restype = ctypes.c_bool

        # gather_rows_2d: negative dims -> False, E==0 -> True, E>0 & N==0 -> False, C==0 & N>0 -> True
        assert gather_rows(0, 0, 0, -1, 1, 4, 0, 0) is False
        assert gather_rows(0, 0, 0, 4, -1, 4, 0, 0) is False
        assert gather_rows(0, 0, 0, 4, 1, -1, 0, 0) is False
        assert gather_rows(0, 0, 0, 0, 0, 4, 0, 0) is True
        assert gather_rows(0, 0, 0, 0, 2, 4, 0, 0) is False
        assert gather_rows(0, 0, 0, 4, 2, 0, 0, 0) is True

        # gather_pairs_2d: negative dims -> False, E==0 -> True, E>0 & (N==0 or K==0) -> False
        assert gather_pairs(0, 0, 0, 0, -1, 4, 1, 0, 0, 0) is False
        assert gather_pairs(0, 0, 0, 0, 4, -1, 1, 0, 0, 0) is False
        assert gather_pairs(0, 0, 0, 0, 4, 4, -1, 0, 0, 0) is False
        assert gather_pairs(0, 0, 0, 0, 0, 0, 0, 0, 0, 0) is True
        assert gather_pairs(0, 0, 0, 0, 0, 4, 2, 0, 0, 0) is False
        assert gather_pairs(0, 0, 0, 0, 4, 0, 2, 0, 0, 0) is False

        # index_add_dim0: negative dims -> False, E==0 -> True, E>0 & N==0 -> False, C==0 & N>0 -> True
        assert index_add(0, 0, 0, 0, -1, 4, 4, 1.0, 0, 0, 0, 0) is False
        assert index_add(0, 0, 0, 0, 1, -1, 4, 1.0, 0, 0, 0, 0) is False
        assert index_add(0, 0, 0, 0, 1, 4, -1, 1.0, 0, 0, 0, 0) is False
        assert index_add(0, 0, 0, 0, 0, 0, 4, 1.0, 0, 0, 0, 0) is True
        assert index_add(0, 0, 0, 0, 2, 0, 4, 1.0, 0, 0, 0, 0) is False
        assert index_add(0, 0, 0, 0, 2, 4, 0, 1.0, 0, 0, 0, 0) is True


def test_cublas_eager_precedence_and_explicit_slot0_with_dummy_wheel():
    """P1 #2: dummy nvidia.cublas on PYTHONPATH must not break toolkit or explicit slot-0 cublas."""
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "nvidia" / "cublas" / "lib"
        pkg.mkdir(parents=True)
        (Path(tmp) / "nvidia" / "__init__.py").write_text("", encoding="utf-8")
        (Path(tmp) / "nvidia" / "cublas" / "__init__.py").write_text("", encoding="utf-8")
        dummy_c = Path(tmp) / "dummy.c"
        dummy_c.write_text("int jt_dummy_cublas_marker(void) { return 42; }\n", encoding="utf-8")
        for so_name in ("libcublas.so.12", "libcublasLt.so.12"):
            subprocess.check_call(
                ["gcc", "-shared", "-fPIC", str(dummy_c), "-o", str(pkg / so_name)]
            )

        child_code = """
import ctypes, os, subprocess, sys
import numpy as np
import jittor as jt
import jittor_core

jt.flags.use_cuda = 1
_ = jt.ones((4,), dtype="float32").sync()

mode = sys.argv[1]
if mode == "slot0":
    nvcc = jt.flags.nvcc_path
    root = os.path.dirname(os.path.dirname(nvcc))
    cand = None
    for sub in ("lib64/libcublas.so.12", "lib/libcublas.so.12", "lib64/libcublas.so"):
        p = os.path.join(root, sub)
        if os.path.isfile(p):
            cand = p
            break
    assert cand is not None, f"could not locate toolkit libcublas under {root}"
    jt.core._cuda_eager_set_lib_path(0, cand)

lib = ctypes.CDLL(jittor_core.__file__)
out = subprocess.check_output(["nm", "-D", "--defined-only", jittor_core.__file__], text=True)
syms = {}
for name in ("cuda_fast_cublas_eager_available", "cuda_fast_cublas_eager_can_launch", "cuda_fast_cublas_eager_sgemm_nt"):
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and name in parts[2]:
            syms[name] = getattr(lib, parts[2])
            break

avail = syms["cuda_fast_cublas_eager_available"]
avail.restype = ctypes.c_bool
assert avail() is True, f"FastCublasEager unavailable in mode={mode}"

sgemm = syms["cuda_fast_cublas_eager_sgemm_nt"]
sgemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
sgemm.restype = ctypes.c_bool

x = jt.ones((4, 32), dtype="float32").sync()
w = jt.ones((16, 32), dtype="float32").sync()
y = jt.zeros((4, 16), dtype="float32").sync()
assert sgemm(x.raw_ptr, w.raw_ptr, y.raw_ptr, 4, 16, 32, 0) is True
jt.sync_all(True)
np.testing.assert_allclose(y.numpy(), np.full((4, 16), 32.0, dtype=np.float32), rtol=1e-5)
print(f"CHILD_OK:{mode}")
"""
        shim_child = """
import os, sys
import numpy as np
import jittor as jt
import torch
import torch.nn as nn

jt.flags.use_cuda = 1
mode = sys.argv[1]
if mode == "slot0":
    nvcc = jt.flags.nvcc_path
    root = os.path.dirname(os.path.dirname(nvcc))
    cand = None
    for sub in ("lib64/libcublas.so.12", "lib/libcublas.so.12", "lib64/libcublas.so"):
        p = os.path.join(root, sub)
        if os.path.isfile(p):
            cand = p
            break
    assert cand is not None, f"could not locate toolkit libcublas under {root}"
    jt.core._cuda_eager_set_lib_path(0, cand)

with torch.no_grad():
    lin = nn.Linear(64, 32, bias=False).cuda()
    x = torch.randn((8, 64), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    _ = lin(x)
    jt.sync_all(True)
    y = lin(x)
    jt.sync_all(True)
    np.testing.assert_allclose(y.cpu().numpy(), x.cpu().numpy() @ lin.weight.cpu().numpy().T, rtol=1e-4, atol=1e-4)
    assert jt.core._fast_cublas_eager_cached_handle_count() >= 1, f"eager cublas handle not created in mode={mode}"
print(f"SHIM_OK:{mode}")
"""
        extra_py = f"{tmp}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        for mode in ("toolkit", "slot0"):
            res = run_python_child(
                ["-c", child_code, mode],
                env={"PYTHONPATH": extra_py},
                without_torch_mode=True,
            )
            assert res.returncode == 0, f"mode={mode} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            assert f"CHILD_OK:{mode}" in res.stdout

            res2 = run_python_child(
                ["-c", shim_child, mode],
                env={"PYTHONPATH": extra_py, "JITTOR_TORCH_SHIM": "1"},
            )
            assert res2.returncode == 0, f"shim mode={mode} failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
            assert f"SHIM_OK:{mode}" in res2.stdout
