"""Tests for multi-warp 16-bit CUDA GEMV, eager/capture parity, and persistent short_gemm cache."""
import ctypes
import glob
import os
import struct
import subprocess
import tempfile
from _helpers.child_process import PYTHON, child_env, run_python_child
import unittest
import numpy as np
import jittor as jt
from jittor import nn


@unittest.skipUnless(jt.has_cuda, "CUDA is required")
class TestCudaGemv16fMultiWarp(unittest.TestCase):
    def setUp(self):
        self.rs = np.random.RandomState(123)

    def test_gemv_mw_accuracy_bf16_and_fp16_including_boundaries(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            shapes = (
                (2560, 4096),
                (2560, 9728),
                (2049, 2560),
                (1536, 1024),
                # Threshold neighbors around N=1024 and K=1024/2048 plus non-vectorizable K
                (1023, 2048),
                (1024, 1016),
                (1024, 1024),
                (1024, 2040),
                (1024, 2048),
                (1025, 1032),
                (1025, 2056),
                (1024, 1028),
            )
            for dtype in ("bfloat16", "float16"):
                for rows in (1, 2, 3, 4):
                    for cout, cin in shapes:
                        a_np = (self.rs.randn(rows, cin) * 0.1).astype("float32")
                        b_np = (self.rs.randn(cout, cin) * 0.1).astype("float32")
                        bias_np = (self.rs.randn(cout) * 0.05).astype("float32")
                        a = jt.array(a_np).cast(dtype)
                        b = jt.array(b_np).cast(dtype)
                        bias = jt.array(bias_np).cast(dtype)
                        ref = (a.float32() @ b.float32().transpose(0, 1)).numpy()
                        out = jt.nn.matmul_transpose(a, b).float32().numpy()
                        tol = 4e-2 if dtype == "bfloat16" else 1.5e-2
                        np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)
                        if rows in (1, 3) and (cout, cin) in ((1025, 1032), (1025, 2056), (2560, 4096), (1536, 1024)):
                            out_b = nn.linear(a, b, bias).float32().numpy()
                            np.testing.assert_allclose(out_b, ref + bias.float32().numpy(), rtol=tol, atol=tol)

            # Unaligned 1-element offset inputs must also succeed accurately.
            a_buf = jt.array((self.rs.randn(3 * 2048 + 1) * 0.1).astype("float32")).cast("bfloat16")
            b_buf = jt.array((self.rs.randn(1024 * 2048 + 1) * 0.1).astype("float32")).cast("bfloat16")
            a_u = a_buf[1:].reshape(3, 2048)
            b_u = b_buf[1:].reshape(1024, 2048)
            ref_u = (a_u.float32() @ b_u.float32().transpose(0, 1)).numpy()
            out_u = jt.nn.matmul_transpose(a_u, b_u).float32().numpy()
            np.testing.assert_allclose(out_u, ref_u, rtol=4e-2, atol=4e-2)

    def test_bf16_linear_eager_vs_capture_bitwise_parity(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for rows, cout, cin in (
                (1, 2560, 4096),
                (4, 9728, 2560),
                (8, 2560, 2560),
                (15, 2560, 2560),
                (16, 2560, 2560),
                (128, 2560, 4096),
            ):
                w = jt.array((self.rs.randn(cout, cin) * 0.1).astype("float32")).cast("bfloat16")
                x = jt.array((self.rs.randn(rows, cin) * 0.1).astype("float32")).cast("bfloat16")
                eager = nn.linear(x, w).float32().numpy()

                def step(inp):
                    return nn.linear(inp, w)

                runner = jt.capture_step(step, record=True)
                for _ in range(5):
                    got = runner(x).float32().numpy()
                    np.testing.assert_array_equal(
                        got, eager,
                        err_msg=f"eager vs capture diverged for M={rows} N={cout} K={cin}",
                    )
                self.assertGreaterEqual(runner.stats["graph"], 1)

    def _short_gemm_target(self):
        def _load_sym(lib_names, sym):
            for name in lib_names:
                try:
                    lib = ctypes.CDLL(name)
                    fn = getattr(lib, sym, None)
                    if fn is not None:
                        return fn
                except OSError:
                    continue
            raise RuntimeError(f"Unable to locate CUDA symbol {sym}")

        cuda_get_device = _load_sym((None, "libcudart.so"), "cudaGetDevice")
        cuda_get_attr = _load_sym((None, "libcudart.so"), "cudaDeviceGetAttribute")
        lt_get_ver = _load_sym((None, "libcublasLt.so"), "cublasLtGetVersion")
        lt_get_ver.restype = ctypes.c_size_t
        dev = ctypes.c_int()
        maj, min_, sms = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.assertEqual(cuda_get_device(ctypes.byref(dev)), 0)
        self.assertEqual(cuda_get_attr(ctypes.byref(maj), 75, dev.value), 0)
        self.assertEqual(cuda_get_attr(ctypes.byref(min_), 76, dev.value), 0)
        self.assertEqual(cuda_get_attr(ctypes.byref(sms), 16, dev.value), 0)
        lt_ver = int(lt_get_ver())
        return lt_ver, maj, min_, sms

    def test_short_gemm_cache_policy_at_row_boundary(self):
        cache_dir = jt.flags.cache_path
        cout, cin = 1024, 512
        with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad():
            wn = self.rs.randint(-7, 8, size=(cout, cin)).astype("float32") / 32
            weight = jt.array(wn).bfloat16()
            for rows, policy in ((64, 2), (65, 1)):
                with self.subTest(rows=rows, policy=policy):
                    xn = self.rs.randint(-7, 8, size=(rows, cin)).astype("float32") / 32
                    out = jt.nn.matmul_transpose(jt.array(xn).bfloat16(), weight)
                    expected = jt.array(xn @ wn.T).bfloat16()
                    np.testing.assert_array_equal(out.float32().numpy(), expected.float32().numpy())
                    lt_ver, maj, min_, sms = self._short_gemm_target()
                    filename = (
                        f"short_gemm_v2_p{policy}_{lt_ver}_ws{32 << 20}_sm{maj.value}{min_.value}"
                        f"_{sms.value}_{cout}_{rows}_{cin}_14_10.bin"
                    )
                    with open(os.path.join(cache_dir, filename), "rb") as handle:
                        header = struct.unpack("=4I", handle.read(16))
                    self.assertEqual(header, (0x53474D50, 2, policy, 0))

    def test_short_gemm_persistent_cache_reload_and_rebuild(self):
        cache_dir = jt.flags.cache_path
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # Trigger tuning & disk persistence for a large BF16 short_gemm shape.
            rows, cout, cin = 128, 2560, 2560
            x_np = (self.rs.randn(rows, cin) * 0.1).astype("float32")
            w_np = (self.rs.randn(cout, cin) * 0.1).astype("float32")
            x = jt.array(x_np).cast("bfloat16")
            w = jt.array(w_np).cast("bfloat16")
            expected = jt.nn.matmul_transpose(x, w).float32().numpy()

        lt_ver, maj, min_, sms = self._short_gemm_target()
        cfile = os.path.join(
            cache_dir,
            f"short_gemm_v2_p1_{lt_ver}_ws{32 << 20}_sm{maj.value}{min_.value}_{sms.value}_{cout}_{rows}_{cin}_14_10.bin",
        )
        self.assertTrue(os.path.isfile(cfile), f"Expected exact persistent short_gemm cache file {cfile}")
        mtime_before = os.stat(cfile).st_mtime_ns
        orig_bytes = open(cfile, "rb").read()

        # 1) Fresh process reloads existing cache without rewriting it and matches bitwise.
        with tempfile.TemporaryDirectory() as td:
            np.save(os.path.join(td, "x.npy"), x_np)
            np.save(os.path.join(td, "w.npy"), w_np)
            np.save(os.path.join(td, "exp.npy"), expected)
            def _probe(exact):
                check = (
                    "    np.testing.assert_array_equal(out, exp)\n"
                    if exact else
                    "    np.testing.assert_allclose(out, exp, rtol=4e-2, atol=4e-2)\n"
                )
                return (
                    "import numpy as np, jittor as jt\n"
                    "with jt.flag_scope(use_cuda=1), jt.no_grad():\n"
                    f"    x = jt.array(np.load({os.path.join(td, 'x.npy')!r})).cast('bfloat16')\n"
                    f"    w = jt.array(np.load({os.path.join(td, 'w.npy')!r})).cast('bfloat16')\n"
                    f"    exp = np.load({os.path.join(td, 'exp.npy')!r})\n"
                    "    out = jt.nn.matmul_transpose(x, w).float32().numpy()\n"
                    + check
                )

            res = run_python_child(["-c", _probe(exact=True)], text=True, without_torch_mode=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(os.stat(cfile).st_mtime_ns, mtime_before)

            def _fnv1a64(buf: bytes) -> int:
                h = 14695981039346656037
                for b in buf:
                    h ^= b
                    h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
                return h

            self.assertEqual(struct.unpack("=Q", orig_bytes[-8:])[0], _fnv1a64(orig_bytes[:-8]))

            # 2) Invalid cache records (short, mismatched checksum, trailing byte) are rebuilt
            #    with a valid FNV-1a checksum that passes reload without rewriting.
            for label, bad_data in (
                ("short_record", orig_bytes[:16]),
                ("mismatched_checksum", orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF])),
                ("trailing_byte", orig_bytes + b"X"),
            ):
                with open(cfile, "wb") as f:
                    f.write(bad_data)
                res = run_python_child(["-c", _probe(exact=False)], text=True, without_torch_mode=True)
                self.assertEqual(res.returncode, 0, f"{label} recovery failed: {res.stderr}")
                rebuilt = open(cfile, "rb").read()
                self.assertEqual(len(rebuilt), len(orig_bytes), f"{label} did not rewrite valid record")
                self.assertNotEqual(rebuilt, bad_data, f"{label} did not replace invalid bytes")
                self.assertEqual(
                    struct.unpack("=Q", rebuilt[-8:])[0],
                    _fnv1a64(rebuilt[:-8]),
                    f"{label} rebuilt record has invalid FNV-1a checksum",
                )
                mtime_rebuilt = os.stat(cfile).st_mtime_ns
                res_reload = run_python_child(["-c", _probe(exact=False)], text=True, without_torch_mode=True)
                self.assertEqual(res_reload.returncode, 0, f"{label} reload failed: {res_reload.stderr}")
                self.assertEqual(os.stat(cfile).st_mtime_ns, mtime_rebuilt, f"{label} reload rewrote valid cache")

            # 3) Parallel multi-process cache writes publish a valid complete record,
            #    and subsequent fresh loads from the published record are bitwise identical.
            os.remove(cfile)
            procs = [subprocess.Popen([PYTHON, "-c", _probe(exact=False)],
                                      env=child_env(without_torch_mode=True),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for _ in range(3)]
            for proc in procs:
                out_s, err_s = proc.communicate(timeout=180)
                self.assertEqual(proc.returncode, 0, f"parallel writer failed: {err_s}")
            self.assertEqual(len(open(cfile, "rb").read()), len(orig_bytes))
            self.assertEqual(glob.glob(cfile + ".tmp.*"), [])
            mtime_pub = os.stat(cfile).st_mtime_ns
            save_out = (
                "import numpy as np, jittor as jt\n"
                "with jt.flag_scope(use_cuda=1), jt.no_grad():\n"
                f"    x = jt.array(np.load({os.path.join(td, 'x.npy')!r})).cast('bfloat16')\n"
                f"    w = jt.array(np.load({os.path.join(td, 'w.npy')!r})).cast('bfloat16')\n"
                f"    np.save({os.path.join(td, 'exp.npy')!r}, jt.nn.matmul_transpose(x, w).float32().numpy())\n"
            )
            res_r1 = run_python_child(["-c", save_out], text=True, without_torch_mode=True)
            self.assertEqual(res_r1.returncode, 0, res_r1.stderr)
            res_r2 = run_python_child(["-c", _probe(exact=True)], text=True, without_torch_mode=True)
            self.assertEqual(res_r2.returncode, 0, res_r2.stderr)
            self.assertEqual(os.stat(cfile).st_mtime_ns, mtime_pub)


if __name__ == "__main__":
    unittest.main()
