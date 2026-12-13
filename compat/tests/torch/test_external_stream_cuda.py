"""Exercise a nonblocking CUDA driver stream with exactly one external owner."""

import ctypes
import gc
import weakref

import pytest
import torch
import jittor as jt

from _helpers.checkpoint_cuda import accelerator as accelerator


def test_borrowed_stream_context_events_and_lifetime():
    index = torch.cuda.current_device()
    before = torch.cuda.current_stream()
    raw = torch._C._cuda_getCurrentRawStream
    tls = jt.core._cuda_user_stream_get_current
    initial = tls(index)
    # Materialize both buffers and establish the device context before calling CUDA.
    source = torch.zeros(4096, dtype=torch.uint8, device="cuda")
    target = torch.zeros_like(source)
    src = ctypes.c_void_p(source.data_ptr())
    dst = ctypes.c_void_p(target.data_ptr())
    before.synchronize()
    driver = ctypes.CDLL("libcuda.so.1")
    ptr = ctypes.c_void_p()
    assert driver.cuStreamCreate(ctypes.byref(ptr), 1) == 0
    try:
        stream = torch.cuda.ExternalStream(ptr.value)
        alias = torch.cuda.ExternalStream(stream_ptr=ptr.value, device=torch.device("cuda", index))
        assert torch.cuda.ExternalStream(ptr.value, index).cuda_stream == ptr.value
        assert isinstance(stream, torch.cuda.Stream)
        assert stream.device == alias.device == torch.device("cuda", index)
        assert stream.__cuda_stream__() == (0, ptr.value)
        assert stream._as_parameter_.value == ptr.value
        with pytest.raises(ValueError, match="out of range"):
            torch.cuda.ExternalStream(ptr.value, torch.cuda.device_count())
        assert torch.cuda.current_stream() is before
        assert tls(index) == initial
        with pytest.raises(RuntimeError, match="leave stream"):
            with torch.cuda.stream(stream):
                assert torch.cuda.current_stream() is stream
                assert raw(-1) == tls(index) == ptr.value
                with torch.cuda.stream(alias):
                    assert torch.cuda.current_stream() is alias
                    with torch.cuda.stream(before):
                        assert raw(index) == (initial or 2)
                assert torch.cuda.current_stream() is stream
                assert raw(index) == tls(index) == ptr.value
                raise RuntimeError("leave stream")
        assert torch.cuda.current_device() == index
        assert torch.cuda.current_stream() is before
        assert tls(index) == initial
        assert raw(index) == (initial or 2)

        size = ctypes.c_size_t(source.numel())
        assert driver.cuMemsetD8Async(src, 7, size, stream) == 0
        before.wait_event(stream.record_event())
        compute = ctypes.c_void_p(raw(index))
        assert driver.cuMemcpyDtoDAsync_v2(dst, src, size, compute) == 0
        before.synchronize()
        assert target.sum().item() == 7 * source.numel()
        assert driver.cuMemsetD8Async(src, 9, size, compute) == 0
        stream.wait_stream(before)
        assert driver.cuMemcpyDtoDAsync_v2(dst, src, size, alias) == 0
        stream.synchronize()
        assert stream.query()
        assert target.sum().item() == 9 * source.numel()

        refs = weakref.ref(stream), weakref.ref(alias)
        del stream, alias
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert driver.cuStreamQuery(ptr) == 0
        assert driver.cuMemsetD8Async(dst, 11, size, ptr) == 0
        assert driver.cuStreamSynchronize(ptr) == 0
        assert target.sum().item() == 11 * source.numel()
    finally:
        assert driver.cuStreamDestroy_v2(ptr) == 0
