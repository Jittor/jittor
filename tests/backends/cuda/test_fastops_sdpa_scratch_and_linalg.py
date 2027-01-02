# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""CUDA regression tests for fast_ops VRAM reclamation, SDPA scratch RAII,
graph-capture safety, and cuSOLVER batched linalg fallback stream/status consistency.
"""

import gc
import threading
import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


def _cuda_free_mib():
    res = jt.code([2], "int64", [], cuda_header="#include <cuda_runtime.h>", cuda_src="""
        size_t free_b = 0, total_b = 0;
        cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
        CHECK(err == cudaSuccess) << cudaGetErrorString(err);
        int64_t host[2] = {(int64_t)free_b, (int64_t)total_b};
        err = cudaMemcpy(out0_p, host, sizeof(host), cudaMemcpyHostToDevice);
        CHECK(err == cudaSuccess) << cudaGetErrorString(err);
    """).numpy()
    return float(res[0]) / (1024.0 * 1024.0)


@unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
class TestFastOpsSdpaScratchAndLinalg(unittest.TestCase):
    def setUp(self):
        jt.set_global_seed(123)

    def test_sdpa_split_scratch_reclaimed_on_thread_exit(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # Warm up measurement helper & inputs so live tensor set is identical
            # across `before` and `after` measurements.
            _ = _cuda_free_mib()
            q = jt.randn((1, 16, 1, 128), dtype="float16").sync()
            k = jt.randn((1, 4, 128, 128), dtype="float16").sync()
            v = jt.randn((1, 4, 128, 128), dtype="float16").sync()
            ref = jt.ops.sdpa_decode(q, k, v, 0.0).float32().numpy()
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core._empty_device_cache()
            before = _cuda_free_mib()

            errs = []

            def worker():
                try:
                    with jt.flag_scope(use_cuda=1), jt.no_grad():
                        out = jt.ops.sdpa_decode(q, k, v, 0.0)
                        got = out.float32().numpy()
                        if not np.allclose(got, ref, rtol=1e-2, atol=1e-2):
                            errs.append(f"mismatch max={np.max(np.abs(got - ref))}")
                        del out
                except Exception as exc:
                    errs.append(repr(exc))

            # 32 sequential exiting threads leaked 64 MiB before RAII teardown.
            for _ in range(32):
                th = threading.Thread(target=worker)
                th.start()
                th.join(timeout=30.0)
                self.assertFalse(th.is_alive(), "SDPA worker thread hung")

            self.assertEqual(errs, [], f"SDPA worker thread errors: {errs}")
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core._empty_device_cache()
            after = _cuda_free_mib()
            del q, k, v
            leaked = before - after
            self.assertLess(
                leaked,
                8.0,
                f"SdpaSplitScratch leaked {leaked:.2f} MiB across 32 exiting threads",
            )

    def test_sdpa_decode_graph_capture_survives_thread_exit_without_leak(self):
        rng = np.random.default_rng(77)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            _ = _cuda_free_mib()
            q = jt.randn((1, 16, 1, 128), dtype="float16").sync()
            k = jt.randn((1, 4, 128, 128), dtype="float16").sync()
            v = jt.randn((1, 4, 128, 128), dtype="float16").sync()
            q_new_np = rng.standard_normal((1, 16, 1, 128)).astype(np.float16)
            ref_new = jt.ops.sdpa_decode(jt.array(q_new_np, dtype="float16").sync(), k, v, 0.0).float32().numpy()
            observed = jt.empty((1, 16, 1, 128), "float16").sync()
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core._empty_device_cache()
            before = _cuda_free_mib()

            # Repeat 8 times (16 MiB total if a captured slot ever leaked > 8 MiB limit).
            for it in range(8):
                captured = {}
                errs = []

                def capture_worker():
                    try:
                        # First allocate thread-local split scratch eagerly outside keep_graph,
                        # then capture a graph on the same thread.
                        with jt.flag_scope(use_cuda=1), jt.no_grad():
                            warm = jt.ops.sdpa_decode(q, k, v, 0.0).sync()
                            del warm
                        with jt.flag_scope(use_cuda=1, keep_graph=1), jt.no_grad():
                            out = jt.ops.sdpa_decode(q, k, v, 0.0)
                            jt.sync([out], True, False)
                            ok = jt.core.graph_capture_begin()
                            self.assertTrue(ok)
                            try:
                                jt.sync([out], False, False)
                            finally:
                                handle = jt.core.graph_capture_end()
                            self.assertGreater(handle, 0)
                            captured["handle"] = handle
                            captured["out"] = out
                    except Exception as exc:
                        errs.append(repr(exc))

                th = threading.Thread(target=capture_worker)
                th.start()
                th.join(timeout=30.0)
                self.assertFalse(th.is_alive())
                self.assertEqual(errs, [], f"capture worker failed on iter {it}: {errs}")
                try:
                    if it == 0:
                        # Mutate q in place AFTER capture & thread exit, replay the graph,
                        # and read raw output bytes via _copy_into(..., False) so the kept
                        # eager producer cannot silently re-run and mask a broken replay.
                        q._write_inplace(q_new_np)
                        jt.core.graph_launch(captured["handle"])
                        jt.core.graph_wait()
                        observed._copy_into(captured["out"], False)
                        got = observed.float32().numpy()
                        np.testing.assert_allclose(got, ref_new, rtol=1e-2, atol=1e-2)
                finally:
                    jt.core.graph_release(captured["handle"])
                    captured["out"]._release_kept()
                    captured.clear()

            # Also test deferred teardown: an eagerly warmed worker exits while
            # the main thread holds an active capture, then GC drains it cleanly.
            started = threading.Event()
            release_worker = threading.Event()
            worker_errs = []

            def deferred_exit_worker():
                try:
                    with jt.flag_scope(use_cuda=1), jt.no_grad():
                        w = jt.ops.sdpa_decode(q, k, v, 0.0).sync()
                        del w
                except Exception as exc:
                    worker_errs.append(repr(exc))
                finally:
                    started.set()
                    if not release_worker.wait(timeout=30.0):
                        worker_errs.append("release_worker wait timed out")

            dw = threading.Thread(target=deferred_exit_worker)
            dw.start()
            self.assertTrue(started.wait(timeout=30.0))
            with jt.flag_scope(use_cuda=1, keep_graph=1), jt.no_grad():
                x_cap = jt.ones((64,), "float32").sync()
                y_cap = x_cap + 1.0
                jt.sync([y_cap], True, False)
                h_cap = 0
                try:
                    self.assertTrue(jt.core.graph_capture_begin())
                    try:
                        # Let worker exit while capture_hold_active is true.
                        release_worker.set()
                        dw.join(timeout=30.0)
                        self.assertFalse(dw.is_alive())
                        jt.sync([y_cap], False, False)
                    finally:
                        h_cap = jt.core.graph_capture_end()
                    self.assertGreater(
                        h_cap,
                        0,
                        "Active graph capture must remain valid across exiting SDPA worker thread",
                    )
                finally:
                    release_worker.set()
                    if h_cap:
                        jt.core.graph_release(h_cap)
                    y_cap._release_kept()
                    del x_cap, y_cap
            self.assertEqual(worker_errs, [])

            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core._empty_device_cache()
            after = _cuda_free_mib()
            del q, k, v, observed
            self.assertLess(before - after, 8.0)

    def test_fast_ops_scratch_reclaimed_on_empty_cache(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            _ = _cuda_free_mib()
            # Warm up scratch and allocator state before baseline measurement.
            warm = jt.nonzero(jt.ones((16, 16), "float32").sync()).sync()
            del warm
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core._empty_device_cache()
            before = _cuda_free_mib()

            # 16M elements forces g_scratch[dev].buf to grow past ~136 MiB.
            big = jt.ones((4000, 4000), "float32").sync()
            nz = jt.nonzero(big)
            self.assertEqual(tuple(nz.shape), (16000000, 2))
            del big, nz
            jt.sync_all(True)
            gc.collect()
            jt.core._empty_device_cache()
            after = _cuda_free_mib()
            pinned = before - after
            self.assertLess(
                pinned,
                16.0,
                f"g_scratch retained {pinned:.2f} MiB after empty_device_cache()",
            )

            # Verify scratch re-allocates cleanly after reclamation.
            small = jt.array([[0.0, 2.0], [3.0, 0.0]], "float32").sync()
            got = jt.nonzero(small).numpy()
            np.testing.assert_array_equal(got, np.array([[0, 1], [1, 0]], dtype=np.int64))

    def test_cusolver_batched_linalg_fallback_parity_stream_and_singular_index(self):
        rng = np.random.default_rng(2026)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # N=96 exceeds shared-memory threshold for inv (N<=76) and qr (N<=76);
            # N=112 exceeds shared-memory threshold for cholesky/det/slogdet (N<=108)
            # and solve (N*(N+1)+N*K > 12000 floats -> N=112, K=4).
            batch = 16
            n_inv = 96
            a_inv = rng.standard_normal((batch, n_inv, n_inv)).astype(np.float32) * 0.05
            a_inv += np.eye(n_inv, dtype=np.float32) * 4.0
            got_inv = jt.linalg.inv(jt.array(a_inv).sync()).numpy()
            ref_inv = np.linalg.inv(a_inv)
            np.testing.assert_allclose(got_inv, ref_inv, rtol=1e-3, atol=1e-3)

            # Singular batch detection reports the exact first singular index,
            # and subsequent valid calls succeed cleanly.
            for bad_idx in (0, 9, batch - 1):
                a_bad = a_inv.copy()
                a_bad[bad_idx] = 0.0
                if bad_idx + 2 < batch:
                    a_bad[bad_idx + 2] = 0.0
                with self.assertRaisesRegex(np.linalg.LinAlgError, f"matrix {bad_idx} of the batch"):
                    jt.linalg.inv(jt.array(a_bad).sync()).sync()
            np.testing.assert_allclose(
                jt.linalg.inv(jt.array(a_inv[:2]).sync()).numpy(),
                ref_inv[:2],
                rtol=1e-3,
                atol=1e-3,
            )

            n_big = 112
            a_big = rng.standard_normal((batch, n_big, n_big)).astype(np.float32) * 0.05
            a_big += np.eye(n_big, dtype=np.float32) * 5.0
            b_mat = rng.standard_normal((batch, n_big, 4)).astype(np.float32)
            got_sol = jt.linalg.solve(jt.array(a_big).sync(), jt.array(b_mat).sync()).numpy()
            ref_sol = np.linalg.solve(a_big, b_mat)
            np.testing.assert_allclose(got_sol, ref_sol, rtol=1e-3, atol=1e-3)

            b_vec = rng.standard_normal((batch, n_big)).astype(np.float32)
            got_sol_v = jt.linalg.solve(jt.array(a_big).sync(), jt.array(b_vec).sync()).numpy()
            ref_sol_v = np.linalg.solve(a_big, b_vec[..., None])[..., 0]
            np.testing.assert_allclose(got_sol_v, ref_sol_v, rtol=1e-3, atol=1e-3)

            a_sol_bad = a_big.copy()
            a_sol_bad[11] = 0.0
            with self.assertRaisesRegex(np.linalg.LinAlgError, "matrix 11 of the batch"):
                jt.linalg.solve(jt.array(a_sol_bad).sync(), jt.array(b_mat).sync()).sync()

            # Cholesky fallback (N=112 > 108)
            spd = np.matmul(a_big, np.swapaxes(a_big, -1, -2)) + np.eye(n_big, dtype=np.float32) * 2.0
            got_chol = jt.linalg.cholesky(jt.array(spd).sync()).numpy()
            ref_chol = np.linalg.cholesky(spd)
            np.testing.assert_allclose(got_chol, ref_chol, rtol=1e-3, atol=1e-3)

            spd_bad = spd.copy()
            spd_bad[7] = -np.eye(n_big, dtype=np.float32)
            with self.assertRaisesRegex(np.linalg.LinAlgError, "matrix 7 of the batch"):
                jt.linalg.cholesky(jt.array(spd_bad).sync()).sync()

            # Det / slogdet fallback (N=112 > 108)
            got_sign, got_log = jt.linalg.slogdet(jt.array(a_big).sync())
            ref_sign, ref_log = np.linalg.slogdet(a_big)
            np.testing.assert_allclose(got_sign.numpy(), ref_sign, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(got_log.numpy(), ref_log, rtol=1e-3, atol=1e-3)

            # QR fallback (M=96, N=80 > 76)
            a_qr = rng.standard_normal((8, 96, 80)).astype(np.float32)
            q_jt, r_jt = jt.linalg.qr(jt.array(a_qr).sync(), mode="reduced")
            q_np, r_np = q_jt.numpy(), r_jt.numpy()
            np.testing.assert_allclose(np.matmul(q_np, r_np), a_qr, rtol=1e-3, atol=1e-3)

            # Deterministic exact sgesvd fallback (M > 1024 or N > 1024 bypasses sgesvdaStridedBatched)
            # in both M >= N and M < N orientations.
            for m, n in ((1025, 32), (32, 1025)):
                a_svd = rng.standard_normal((3, m, n)).astype(np.float32)
                u, s, vh = jt.linalg.svd(jt.array(a_svd).sync(), full_matrices=False)
                u_np, s_np, vh_np = u.numpy(), s.numpy(), vh.numpy()
                ref_s = np.linalg.svd(a_svd, compute_uv=False)
                np.testing.assert_allclose(s_np, ref_s, rtol=2e-3, atol=2e-3)
                rebuilt = np.matmul(u_np * s_np[:, None, :], vh_np)
                np.testing.assert_allclose(rebuilt, a_svd, rtol=2e-3, atol=2e-3)
                k_dim = min(m, n)
                eye_k = np.broadcast_to(np.eye(k_dim, dtype=np.float32), (3, k_dim, k_dim))
                np.testing.assert_allclose(
                    np.matmul(np.swapaxes(u_np, -1, -2), u_np), eye_k, rtol=2e-3, atol=2e-3
                )
                np.testing.assert_allclose(
                    np.matmul(vh_np, np.swapaxes(vh_np, -1, -2)), eye_k, rtol=2e-3, atol=2e-3
                )

            # Non-default CUDA user stream execution of cuSOLVER fallbacks.
            a_us = jt.array(a_inv[:4]).sync()
            spd_us = jt.array(spd[:4]).sync()
            b_us = jt.array(b_mat[:4]).sync()
            a_big_us = jt.array(a_big[:4]).sync()
            dev = int(a_us.device_id)
            s_handle = int(jt.core._cuda_user_stream_create(dev))
            try:
                prev = int(jt.core._cuda_user_stream_get_current(dev))
                jt.core._cuda_user_stream_wait_stream(dev, s_handle, dev, prev)
                jt.core._cuda_user_stream_set_current(dev, s_handle)
                try:
                    inv_us = jt.linalg.inv(a_us)
                    sol_us = jt.linalg.solve(a_big_us, b_us)
                    chol_us = jt.linalg.cholesky(spd_us)
                finally:
                    jt.core._cuda_user_stream_set_current(dev, prev)
                jt.core._cuda_user_stream_synchronize(dev, s_handle)
                np.testing.assert_allclose(inv_us.numpy(), ref_inv[:4], rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(sol_us.numpy(), ref_sol[:4], rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(chol_us.numpy(), ref_chol[:4], rtol=1e-3, atol=1e-3)
            finally:
                jt.core._cuda_user_stream_destroy(dev, s_handle)


    def test_native_reversible_freeze_linalg_preserves_grad(self):
        """P0-1b: Under native autograd policy, reversible requires_grad=False must neither
        pre-sync unfinished producers nor drop backward gradients or mark outputs stop_grad."""
        eye2 = np.eye(3, dtype=np.float32) * 2.0
        eye_inv = np.eye(3, dtype=np.float32) * 0.25
        with jt.flag_scope(use_cuda=1):
            # Case 1: freeze w after a = w * 2, invoke linalg.inv(a), then unfreeze w -> exact grad.
            w1 = jt.array(eye2)
            w1.sync()
            a1 = w1 * 2.0
            w1.requires_grad = False
            y1 = jt.linalg.inv(a1)
            self.assertFalse(y1.is_stop_grad())
            w1.requires_grad = True
            g1 = jt.grad(y1.sum(), w1)
            np.testing.assert_allclose(
                np.diag(g1.numpy()),
                np.array([-0.125, -0.125, -0.125], dtype=np.float32),
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(y1.numpy(), eye_inv, rtol=1e-4, atol=1e-4)

            # Case 2: freeze intermediate a before linalg.inv(a) -> a stays unfinished and
            # upstream producer w -> a remains differentiable after unfreezing a.
            w2 = jt.array(eye2)
            w2.sync()
            a2 = w2 * 2.0
            a2.requires_grad = False
            self.assertFalse(a2.is_finished)
            y2 = jt.linalg.inv(a2)
            self.assertFalse(a2.is_finished)
            self.assertFalse(y2.is_stop_grad())
            a2.requires_grad = True
            g2 = jt.grad((a2 + 1.0).sum(), w2)
            np.testing.assert_allclose(
                g2.numpy(), np.full((3, 3), 2.0, dtype=np.float32), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_allclose(y2.numpy(), eye_inv, rtol=1e-4, atol=1e-4)

            # Case 3: freeze w before a = w * 2 -> linalg.inv(a) must not pre-sync a or stop-grad y.
            w3 = jt.array(eye2)
            w3.sync()
            w3.requires_grad = False
            a3 = w3 * 2.0
            self.assertFalse(a3.is_finished)
            y3 = jt.linalg.inv(a3)
            self.assertFalse(a3.is_finished)
            self.assertFalse(y3.is_stop_grad())
            np.testing.assert_allclose(y3.numpy(), eye_inv, rtol=1e-4, atol=1e-4)

if __name__ == "__main__":
    unittest.main()
