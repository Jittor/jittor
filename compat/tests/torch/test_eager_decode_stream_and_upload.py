"""Regression tests for py_fast_cuda_eager_decode upload validation, RAII streams, and backend parity."""

import ctypes
from pathlib import Path
import threading
import unittest

import jittor as jt
import numpy as np
import torch
import torch.nn.functional as F

_HAS_CUDA = torch.cuda.is_available() and bool(getattr(jt.compiler, "is_cuda", False))
_REPO_ROOT = Path(__file__).resolve().parents[3]
_PYJT_ROOT = _REPO_ROOT / "src" / "bindings" / "pyjt"
_DECODE_SRCS = (
    _PYJT_ROOT / "fast" / "py_fast_cuda_eager_decode.cc",
    _PYJT_ROOT / "py_fast_factories.cc",
    _PYJT_ROOT / "py_fast_copy_spans.cc",
    _PYJT_ROOT / "py_fast_copy_host.cc",
    _PYJT_ROOT / "py_fast_acl_eager.cc",
    _PYJT_ROOT / "py_fast_native_ops.cc",
    _PYJT_ROOT / "py_fast_functional.cc",
    _PYJT_ROOT / "py_fast_functional_nn.cc",
    _REPO_ROOT / "backends" / "cuda" / "ops" / "cuda_decode_elem_ops.cc",
)
_FUNCTIONAL_SRC = _PYJT_ROOT / "py_fast_functional.cc"
_COPY_SPANS_SRC = _PYJT_ROOT / "py_fast_copy_spans.cc"


class TestEagerDecodeStreamAndUpload(unittest.TestCase):
    def test_source_contracts_for_acl_softmax_raii_streams_and_pin_backend(self):
        # 1. No raw non-RAII backend_compute_stream_acquire/release pairs remain.
        for src_path in _DECODE_SRCS:
            source = src_path.read_text(encoding="utf-8")
            self.assertNotIn("backend_compute_stream_acquire()", source, str(src_path))
            self.assertNotIn("backend_compute_stream_release(", source, str(src_path))
        # 2. ACL eager softmax block must guard on dt_ok && dim_ok && target_dt == dt.
        func_source = _FUNCTIONAL_SRC.read_text(encoding="utf-8")
        acl_pos = func_source.index("acl_eager_softmax(")
        acl_start = func_source.rindex("#ifdef IS_ACL", 0, acl_pos)
        acl_block = func_source[acl_start:acl_pos]
        self.assertIn("dt_ok && dim_ok && target_dt == dt", acl_block)
        # 3. pin_host_tensor must derive accelerator backend from allocation_device,
        # not hardcode BackendId::Cuda.
        spans_source = _COPY_SPANS_SRC.read_text(encoding="utf-8")
        pin_start = spans_source.index("PyObject* pin_host_tensor(")
        pin_end = spans_source.index("bool is_pinned_host_var(", pin_start)
        pin_body = spans_source[pin_start:pin_end]
        self.assertNotIn("Device dev{BackendId::Cuda", pin_body)
        self.assertIn("allocation_device(sv->allocator)", pin_body)

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_cuda_upload_packed_slices_i64_format_and_buffer_release(self):
        with torch.no_grad():
            # Valid native int64 upload succeeds with exact values and empty bucket support.
            arr = np.array([[10, 20, 30, 40], [1, 2, 3, 4]], dtype=np.int64)
            res = jt.core._cuda_upload_packed_slices_i64(arr, [0, 0, 2, 4], torch.Tensor, 0)
            self.assertIsNotNone(res)
            packed, pairs = res
            np.testing.assert_array_equal(packed.cpu().numpy(), arr)
            self.assertEqual(len(pairs), 3)
            self.assertEqual(tuple(pairs[0][0].shape), (0,))
            np.testing.assert_array_equal(pairs[1][0].cpu().numpy(), np.array([10, 20], dtype=np.int64))
            np.testing.assert_array_equal(pairs[1][1].cpu().numpy(), np.array([1, 2], dtype=np.int64))
            np.testing.assert_array_equal(pairs[2][0].cpu().numpy(), np.array([30, 40], dtype=np.int64))
            np.testing.assert_array_equal(pairs[2][1].cpu().numpy(), np.array([3, 4], dtype=np.int64))

            # Reject float64, uint64, complex64, and non-native big-endian >i8.
            for bad in (
                np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float64),
                np.array([[1, 2], [3, 4]], dtype=np.uint64),
                np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=np.complex64),
                np.array([[1, 2], [3, 4]], dtype=np.dtype(">i8")),
            ):
                self.assertIsNone(
                    jt.core._cuda_upload_packed_slices_i64(bad, [0, 2], torch.Tensor, 0),
                    f"expected rejection for dtype={bad.dtype}",
                )

            # Verify Py_buffer export release on BOTH failed validation AND successful upload.
            raw_bytes = bytearray(arr.tobytes())
            mv = memoryview(raw_bytes).cast("q", shape=(2, 4))
            self.assertIsNone(jt.core._cuda_upload_packed_slices_i64(mv, [0, 5], torch.Tensor, 0))
            self.assertIsNone(jt.core._cuda_upload_packed_slices_i64(mv, [2, 1], torch.Tensor, 0))
            ok_res = jt.core._cuda_upload_packed_slices_i64(mv, [0, 2, 4], torch.Tensor, 0)
            self.assertIsNotNone(ok_res)
            mv.release()
            # Resize raises BufferError if any Py_buffer export leaked.
            raw_bytes.append(0)
            np.testing.assert_array_equal(ok_res[0].cpu().numpy(), arr)

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_cuda_upload_packed_slices_i64_pinned_source_overwrite_safety(self):
        with torch.no_grad():
            big = torch.ones((2048, 2048), device="cuda", dtype=torch.float32)
            big.sync()

            # Test <=64 KiB (4096*2*8 == 65536 B exact bounce threshold),
            # >64 KiB first step (4097 -> 65552 B), and 256 KiB (16384).
            for nnz in (64, 4096, 4097, 16384):
                pinned = torch.empty((2, nnz), dtype=torch.int64, pin_memory=True)
                pinned.sync()
                self.assertTrue(jt.core._is_pinned_host_var(pinned))
                raw_ptr = int(pinned.data_ptr())
                self.assertNotEqual(raw_ptr, 0)
                np_view = np.ctypeslib.as_array(
                    (ctypes.c_int64 * (2 * nnz)).from_address(raw_ptr)
                ).reshape(2, nnz)
                self.assertEqual(int(np_view.ctypes.data), raw_ptr)

                expected = np.empty((2, nnz), dtype=np.int64)
                expected[0] = np.arange(nnz, dtype=np.int64) + 17
                expected[1] = np.arange(nnz, dtype=np.int64) * 3 + 5
                np_view[:] = expected

                # Explicitly submit heavy GPU compute work on compute stream
                # without waiting on host so the stream has a real backlog.
                busy = torch.matmul(big, big)
                busy = torch.matmul(busy, big)
                busy.sync(False, False)

                res = jt.core._cuda_upload_packed_slices_i64(
                    np_view, [0, nnz // 2, nnz], torch.Tensor, 0
                )
                # Immediately poison pinned host buffer while GPU work is in flight.
                np_view[:] = -1
                self.assertIsNotNone(res)
                packed, pairs = res
                _ = float(busy[0, 0].item())
                np.testing.assert_array_equal(packed.cpu().numpy(), expected)
                np.testing.assert_array_equal(pairs[0][0].cpu().numpy(), expected[0, : nnz // 2])
                np.testing.assert_array_equal(pairs[1][1].cpu().numpy(), expected[1, nnz // 2 :])

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_raii_cleanup_reentrant_decline_and_cross_thread_stream_handoff(self):
        with torch.no_grad():
            arr = np.array([[1, 2], [3, 4]], dtype=np.int64)
            raw_bytes = bytearray(arr.tobytes())
            mv = memoryview(raw_bytes).cast("q", shape=(2, 2))
            cb_res = []

            def _inside_executor(_a):
                # Inside jt.fetch callback drained by sync_all(True), TryExecutorEntryScope
                # declines; PyBufferGuard must still release the buffer cleanly.
                cb_res.append(jt.core._cuda_upload_packed_slices_i64(mv, [0, 2], torch.Tensor, 0))

            trigger = torch.ones((1,), device="cuda", dtype=torch.float32)
            jt.fetch(trigger, _inside_executor)
            jt.sync_all(True)
            self.assertEqual(cb_res, [None])
            mv.release()
            raw_bytes.append(0)

            # Exercise both RAII-guarded fast ops on main thread, then hand off compute
            # stream to a worker thread to prove no unbalanced stream acquisition remains.
            idx = torch.tensor([2, 0, 2, 1], device="cuda", dtype=torch.int64)
            src = torch.arange(12, device="cuda", dtype=torch.float32).view(4, 3)
            idx.sync()
            src.sync()
            dst = torch.zeros((3, 3), device="cuda", dtype=torch.float32)
            dst.sync()
            out = jt.core._cuda_eager_index_add_inplace(dst, 0, idx, src, 2.0)
            self.assertIs(out, dst)
            ref = np.zeros((3, 3), dtype=np.float32)
            for r, row in zip([2, 0, 2, 1], src.cpu().numpy()):
                ref[r] += 2.0 * row
            np.testing.assert_allclose(dst.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)

            dst_pending = torch.full((3, 3), 0.0, device="cuda", dtype=torch.float32)
            out_p = jt.core._cuda_eager_index_add_inplace(dst_pending, 0, idx, src, 1.0)
            self.assertIs(out_p, dst_pending)
            np.testing.assert_allclose(dst_pending.cpu().numpy(), ref * 0.5, rtol=1e-5, atol=1e-5)

            up = jt.core._cuda_upload_packed_slices_i64(arr, [0, 2], torch.Tensor, 0)
            self.assertIsNotNone(up)
            jt.sync_all(True)

            worker_out = []
            worker_err = []

            def _worker():
                try:
                    with torch.no_grad():
                        w = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
                        worker_out.append((w * 3.0).cpu().numpy())
                except Exception as exc:
                    worker_err.append(exc)

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=30)
            self.assertFalse(t.is_alive())
            self.assertEqual(worker_err, [])
            np.testing.assert_allclose(worker_out[0], np.array([3.0, 6.0, 9.0], dtype=np.float32))

            # _pin_host_tensor from CUDA and CPU tensors + softmax dtype override.
            pinned_from_cuda = jt.core._pin_host_tensor(src, torch.Tensor)
            self.assertIsNotNone(pinned_from_cuda)
            self.assertTrue(jt.core._is_pinned_host_var(pinned_from_cuda))
            np.testing.assert_allclose(pinned_from_cuda.numpy(), src.cpu().numpy())

            cpu_src = torch.tensor([1.0, 2.0, 3.0], device="cpu", dtype=torch.float32)
            pinned_from_cpu = jt.core._pin_host_tensor(cpu_src, torch.Tensor)
            self.assertIsNotNone(pinned_from_cpu)
            self.assertTrue(jt.core._is_pinned_host_var(pinned_from_cpu))
            np.testing.assert_allclose(pinned_from_cpu.numpy(), cpu_src.numpy())

            x16 = torch.randn((4, 16), device="cuda", dtype=torch.bfloat16)
            x16.sync()
            sm = F.softmax(x16, dim=-1, dtype=torch.float32)
            lsm = F.log_softmax(x16, dim=-1, dtype=torch.float32)
            self.assertEqual(str(sm.dtype), "torch.float32")
            self.assertEqual(str(lsm.dtype), "torch.float32")


if __name__ == "__main__":
    unittest.main()

def test_repeated_cpu_stream_context_does_not_leak_contextvars():
    """R2-P1-2: Constructing StreamContext repeatedly must keep ContextVar keys O(1) bounded."""
    import contextvars
    import gc
    from jittor.compat.torch.installers.cuda.bindings import Stream, StreamContext

    with StreamContext(Stream()):
        pass
    gc.collect()
    base_keys = len(contextvars.copy_context())
    for _ in range(2000):
        with StreamContext(Stream()):
            pass
    gc.collect()
    after_keys = len(contextvars.copy_context())
    assert after_keys <= base_keys + 2, f"ContextVar keys leaked: before={base_keys}, after={after_keys}"
