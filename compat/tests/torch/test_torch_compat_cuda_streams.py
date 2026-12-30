"""Logical stream-state contracts for Jittor's single backend stream."""

import unittest

import torch
import torch.cuda.nvtx as nvtx
from torch.cuda.memory import CUDAPluggableAllocator

from jittor.compat._aliases import torch_namespace_owned


class TestCudaStreams(unittest.TestCase):
    def test_cuda_api_objects_are_pickleable_and_describe_limits(self):
        import pickle
        from jittor.compat.torch.fidelity import Fidelity, fidelity_of
        for name in ("Stream", "StreamContext", "Event", "device", "device_of", "FloatTensor",
                     "current_stream", "set_stream", "default_stream", "memory_stats",
                     "memory_allocated", "empty_cache", "get_rng_state"):
            implementation = getattr(torch.cuda, name)
            with self.subTest(name=name):
                self.assertNotIn("<locals>", implementation.__qualname__)
                self.assertIs(pickle.loads(pickle.dumps(implementation)), implementation)
                self.assertIs(fidelity_of("torch.cuda." + name).implementation, implementation)
        self.assertIs(fidelity_of("torch.cuda.Stream").level, Fidelity.APPROXIMATE)
        self.assertIn("every allocation",
                      fidelity_of("torch.cuda.max_memory_allocated").detail)
        # `get_rng_state` used to be a placeholder that returned the constant
        # `[0]`, and this assertion pinned that as UNIMPLEMENTED. It is a real
        # seed-plus-position now (`api.py`'s `_RNG_STATE_MAGIC` block, and
        # `test_torch_cuda_rng_state.py` for the round-trip), so APPROXIMATE is
        # the level -- approximate rather than checked because the bytes are
        # jittor's own format, not torch's CUDA state bytes: they round-trip
        # through jittor and must not be parsed or handed to torch.
        self.assertIs(fidelity_of("torch.cuda.get_rng_state").level,
                      Fidelity.APPROXIMATE)

    def test_batch_invariant_precision_controls_are_mutable(self):
        matmul = torch.backends.cuda.matmul
        old_fp16 = matmul.allow_fp16_reduced_precision_reduction
        old_bf16 = matmul.allow_bf16_reduced_precision_reduction
        old_matmul_precision = matmul.fp32_precision
        old_conv_precision = torch.backends.cudnn.conv.fp32_precision
        old_rnn_precision = torch.backends.cudnn.rnn.fp32_precision
        old_blas = torch.backends.cuda._preferred_blas_library
        try:
            matmul.allow_fp16_reduced_precision_reduction = (False, False)
            matmul.allow_bf16_reduced_precision_reduction = (False, False)
            matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            torch.backends.cudnn.rnn.fp32_precision = "ieee"
            previous = torch.backends.cuda.preferred_blas_library("cublaslt")
            self.assertEqual(previous, old_blas)
            self.assertEqual(
                matmul.allow_fp16_reduced_precision_reduction, (False, False))
            self.assertEqual(
                matmul.allow_bf16_reduced_precision_reduction, (False, False))
            self.assertEqual(torch.backends.cuda._preferred_blas_library, "cublaslt")
        finally:
            matmul.allow_fp16_reduced_precision_reduction = old_fp16
            matmul.allow_bf16_reduced_precision_reduction = old_bf16
            matmul.fp32_precision = old_matmul_precision
            torch.backends.cudnn.conv.fp32_precision = old_conv_precision
            torch.backends.cudnn.rnn.fp32_precision = old_rnn_precision
            torch.backends.cuda._preferred_blas_library = old_blas

    def test_pluggable_allocator_fails_closed(self):
        self.assertIs(torch.cuda.CUDAPluggableAllocator, CUDAPluggableAllocator)
        with self.assertRaisesRegex(NotImplementedError, "pluggable allocators"):
            CUDAPluggableAllocator("allocator.so", "allocate", "free")

    def test_nvtx_nested_ranges_and_decorator(self):
        self.assertIs(torch.cuda.nvtx, nvtx)
        self.assertEqual(nvtx.range_push("outer"), 0)
        self.assertEqual(nvtx.range_push("inner"), 1)
        self.assertEqual(nvtx.range_pop(), 1)
        self.assertEqual(nvtx.range_pop(), 0)
        self.assertEqual(nvtx.range_pop(), -1)

        @nvtx.range("decorated {}", "call")
        def decorated():
            return 3

        self.assertEqual(decorated(), 3)
        with nvtx.range("context"):
            self.assertIsNone(nvtx.mark("point"))
        handle = nvtx.range_start("cross-thread")
        self.assertIsInstance(handle, int)
        self.assertIsNone(nvtx.range_end(handle))
        self.assertTrue(torch_namespace_owned(torch))

    def setUp(self):
        torch.cuda.set_stream(torch.cuda.default_stream())

    def tearDown(self):
        torch.cuda.set_stream(torch.cuda.default_stream())

    def test_set_stream_tracks_exact_object(self):
        default = torch.cuda.default_stream()
        selected = torch.cuda.Stream()
        self.assertIs(torch.cuda.current_stream(), default)
        self.assertIsNone(torch.cuda.set_stream(selected))
        self.assertIs(torch.cuda.current_stream(), selected)
        self.assertIsNone(torch.cuda.set_stream(None))
        self.assertIs(torch.cuda.current_stream(), selected)

    def test_record_stream_keeps_tensor_storage_alive(self):
        value = torch.tensor([1., 2.], device="cpu")
        self.assertIsNone(value.record_stream(torch.cuda.current_stream()))
        with self.assertRaisesRegex(TypeError, "torch.cuda.Stream"):
            value.record_stream(object())
        if torch.cuda.is_available():
            device_value = torch.tensor([3., 4.], device="cuda")
            self.assertIsNone(device_value.record_stream(torch.cuda.current_stream()))
            self.assertEqual(device_value.cpu().tolist(), [3., 4.])

    def test_integer_device_selects_cuda_device(self):
        stream = torch.cuda.Stream(device=0, priority=-1)
        self.assertEqual(stream.device, torch.device("cuda", 0))
        self.assertEqual(stream.priority, -1)

    def test_public_stream_context_restores_after_exception(self):
        from jittor.compat.torch.fidelity import Fidelity, fidelity_of

        def context(stream: torch.cuda.Stream) -> torch.cuda.StreamContext:
            return torch.cuda.stream(stream)

        before = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        ctx = context(stream)
        self.assertIsInstance(ctx, torch.cuda.StreamContext)
        self.assertIs(fidelity_of("torch.cuda.StreamContext").level, Fidelity.APPROXIMATE)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with ctx, torch.cuda.StreamContext(None):
                self.assertIs(torch.cuda.current_stream(), stream)
                raise RuntimeError("abort")
        self.assertIs(torch.cuda.current_stream(), before)
        with self.assertRaises(TypeError):
            torch.cuda.StreamContext(object())

    def test_stream_context_restores_nested_state(self):
        default = torch.cuda.default_stream()
        outer = torch.cuda.Stream()
        inner = torch.cuda.Stream()
        with torch.cuda.stream(outer):
            self.assertIs(torch.cuda.current_stream(), outer)
            with torch.cuda.stream(inner):
                self.assertIs(torch.cuda.current_stream(), inner)
            self.assertIs(torch.cuda.current_stream(), outer)
        self.assertIs(torch.cuda.current_stream(), default)

    def test_stream_context_none_is_noop(self):
        selected = torch.cuda.Stream()
        torch.cuda.set_stream(selected)
        with torch.cuda.stream(None):
            self.assertIs(torch.cuda.current_stream(), selected)
        self.assertIs(torch.cuda.current_stream(), selected)

    def test_invalid_stream_fails_closed(self):
        with self.assertRaisesRegex(TypeError, "torch.cuda.Stream"):
            torch.cuda.set_stream(object())
        with self.assertRaisesRegex(TypeError, "torch.cuda.Stream"):
            torch.cuda.stream(object())


    def test_record_stream_accelerator_backend_id_parity(self):
        from jittor.compat.torch.installers.tensor import method_api

        class _FakeStream:
            def __init__(self, idx, handle=12345):
                self._idx = idx
                self.cuda_stream = handle

            def _device_index(self):
                return self._idx

        class _FakeTensor:
            def __init__(self, pb, dev_id, is_meta=False, meta_dict=False):
                self.placement_backend = pb
                self.device_id = dev_id
                self._is_meta = is_meta
                if meta_dict:
                    self._jittor_torch_meta = True

        orig_stream_type = method_api._STREAM_TYPE
        orig_rec = method_api._CUDA_RECORD_VAR_STREAM
        orig_device = method_api._device
        calls = []
        try:
            method_api._STREAM_TYPE = _FakeStream
            method_api._CUDA_RECORD_VAR_STREAM = lambda tensor, h: calls.append(
                (tensor.placement_backend, tensor.device_id, h)
            )
            # Explicit CPU (0) is a no-op regardless of stream device.
            cpu_t = _FakeTensor(0, -1)
            self.assertIsNone(method_api._record_stream(cpu_t, _FakeStream(0, 77)))
            self.assertIsNone(method_api._record_stream(cpu_t, _FakeStream(1, 77)))
            self.assertEqual(calls, [])

            # Meta tensors are no-ops even if explicit placement is non-zero.
            for meta_t in (_FakeTensor(1, 0, is_meta=True), _FakeTensor(2, 0, meta_dict=True)):
                self.assertIsNone(method_api._record_stream(meta_t, _FakeStream(1, 77)))
            self.assertEqual(calls, [])

            # All accelerator BackendIds (Cuda=1, Acl=2, Rocm=3, Corex=4) must
            # validate device index and register both default (0) and user streams.
            for pb in (1, 2, 3, 4):
                t = _FakeTensor(pb, 0)
                calls.clear()
                self.assertIsNone(method_api._record_stream(t, _FakeStream(0, 0)))
                self.assertIsNone(method_api._record_stream(t, _FakeStream(0, 999)))
                self.assertEqual(calls, [(pb, 0, 0), (pb, 0, 999)])
                with self.assertRaisesRegex(RuntimeError, "devices differ"):
                    method_api._record_stream(t, _FakeStream(1, 999))
                with self.assertRaisesRegex(RuntimeError, "valid accelerator device index"):
                    method_api._record_stream(_FakeTensor(pb, -1), _FakeStream(0, 999))

            # Implicit placement (-1) accepts both cuda and npu device types and skips cpu/meta.
            for dev_obj, expect_call in (
                (torch.device("cpu"), False),
                (torch.device("meta"), False),
                (torch.device("cuda", 0), True),
                (torch.device("npu", 0), True),
            ):
                method_api._device = lambda _self, d=dev_obj: d
                calls.clear()
                t = _FakeTensor(-1, 0)
                self.assertIsNone(method_api._record_stream(t, _FakeStream(0, 42)))
                self.assertEqual(calls, [(-1, 0, 42)] if expect_call else [])
                if expect_call:
                    with self.assertRaisesRegex(RuntimeError, "devices differ"):
                        method_api._record_stream(t, _FakeStream(1, 42))
        finally:
            method_api._STREAM_TYPE = orig_stream_type
            method_api._CUDA_RECORD_VAR_STREAM = orig_rec
            method_api._device = orig_device

    def test_to_same_device_and_dtype_fastpath_accelerator_parity(self):
        from jittor.compat.torch.installers.tensor import method_api

        class _FakeAccelVar:
            def __init__(self, pb, dev_id=0, dtype="float32", loc="device"):
                self.placement_backend = pb
                self.device_id = dev_id
                self.dtype = dtype
                self._loc = loc
                self._is_meta = False

            def location(self):
                return self._loc

        orig_cast_if_needed = method_api._cast_if_needed
        orig_make_cuda = method_api._owner._make_cuda_resident
        cast_if_needed_calls = []
        migrate_calls = []
        migrated_sentinel = object()
        try:
            method_api._cast_if_needed = lambda tensor, dt: (
                cast_if_needed_calls.append((tensor.placement_backend, dt)) or ("cast_if_needed", dt)
            )
            method_api._owner._make_cuda_resident = lambda tensor, force=False, device=None: (
                migrate_calls.append((tensor.placement_backend, force, device)) or migrated_sentinel
            )
            for pb in (1, 2, 3, 4):
                t = _FakeAccelVar(pb, dev_id=0, dtype="float32", loc="device")
                self.assertIs(method_api._to(t, torch.device("cuda", 0)), t)
                self.assertIs(method_api._to(t, device=torch.device("cuda", 0)), t)
                self.assertIs(method_api._to(t, device=torch.device("cuda", 0), dtype=torch.float32), t)
                if not torch.cuda.is_available() or torch.cuda.current_device() == 0:
                    self.assertIs(method_api._to(t, device="cuda"), t)
                cast_if_needed_calls.clear()
                res = method_api._to(t, dtype=torch.float16)
                self.assertEqual(res, ("cast_if_needed", "float16"))
                self.assertEqual(cast_if_needed_calls, [(pb, "float16")])

                # Host-parked accelerator storage must NOT take the same-device no-op fast path;
                # it must fall through to forced device migration.
                migrate_calls.clear()
                parked = _FakeAccelVar(pb, dev_id=0, dtype="float32", loc="cpu")
                res_migrated = method_api._to(parked, torch.device("cuda", 0))
                self.assertIs(res_migrated, migrated_sentinel)
                self.assertEqual(migrate_calls, [(pb, True, torch.device("cuda", 0))])
        finally:
            method_api._cast_if_needed = orig_cast_if_needed
            method_api._owner._make_cuda_resident = orig_make_cuda

        if torch.cuda.is_available():
            import jittor as jt
            real = torch.tensor([1.0, 2.0], device="cuda")
            self.assertIs(real.to(real.device), real)
            copied = real.to(real.device, copy=True)
            self.assertIsNot(copied, real)
            self.assertEqual(copied.cpu().tolist(), [1.0, 2.0])
            # Pending CPU tensor passed to _cuda_record_var_stream must NOT be materialized,
            # while a pending CUDA tensor MUST materialize cleanly.
            with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
                cpu_pending = torch.tensor([1.0, 2.0], device="cpu") + 1.0
                self.assertFalse(cpu_pending.is_finished)
                jt.core._cuda_record_var_stream(cpu_pending, 0)
                self.assertFalse(cpu_pending.is_finished)
                cuda_pending = torch.tensor([1.0, 2.0], device="cuda") + 1.0
                self.assertFalse(cuda_pending.is_finished)
                cuda_pending.record_stream(torch.cuda.default_stream())
                self.assertTrue(cuda_pending.is_finished)

    def test_stream_context_restores_native_stream_after_inner_set_stream(self):
        """Entering StreamContext on the already-current stream or same-handle alias restores native stream after inner set_stream."""
        from unittest import mock
        from jittor.compat.torch.installers.cuda import api as cuda_api

        prev = torch.cuda.current_stream()
        dev_idx = prev._device_index()
        prev_h = int(prev.cuda_stream)
        same_handle_alias = cuda_api._Stream(device=dev_idx, _is_default=True)
        same_handle_alias.cuda_stream = prev_h
        other = cuda_api._Stream(device=dev_idx, _is_default=True)
        other.cuda_stream = prev_h + 42
        expected_calls = [(dev_idx, prev_h + 42), (dev_idx, prev_h)]
        recorded = []

        def _fake_set(d, handle):
            recorded.append((int(d), int(handle)))

        with mock.patch.object(cuda_api, "_has_native_cuda_device", return_value=True), \
                mock.patch.object(cuda_api, "_CUDA_USER_STREAM_SET_CURRENT", side_effect=_fake_set), \
                mock.patch.object(cuda_api, "_flush_lazy_ops_async", return_value=None):
            for label, target in (("same_object", prev), ("same_handle_alias", same_handle_alias)):
                with self.subTest(case=label, exit="normal"):
                    recorded.clear()
                    with torch.cuda.StreamContext(target):
                        torch.cuda.set_stream(other)
                    self.assertIs(torch.cuda.current_stream(), prev)
                    self.assertEqual(recorded, expected_calls)

                with self.subTest(case=label, exit="exception"):
                    recorded.clear()
                    with self.assertRaisesRegex(RuntimeError, "boom"):
                        with torch.cuda.StreamContext(target):
                            torch.cuda.set_stream(other)
                            raise RuntimeError("boom")
                    self.assertIs(torch.cuda.current_stream(), prev)
                    self.assertEqual(recorded, expected_calls)


if __name__ == "__main__":
    unittest.main()
