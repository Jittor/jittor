"""CUDA handle identity and graph lifetime across owned and borrowed streams."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pytest

import jittor as jt
from _helpers import capability


@pytest.fixture
def native():
    capability.require_accelerator("cuda")
    capability.require_library("cudnn")
    with jt.flag_scope(use_cuda=1, device_id=0):
        lib = ct.CDLL(None)
        # Exercise the existing C++ entry points without publishing a Python
        # API for raw handles or allowing shutdown from ordinary Python code.
        lib.bind = lib._ZN6jittor17cudnn_bind_streamEv
        lib.bind.restype = ct.c_void_p
        lib.shutdown = lib._ZN6jittor14cudnn_shutdownEv
        lib.shutdown.restype = None
        lib.jt_cudnn_owned_handle_count.restype = ct.c_uint64
        yield lib


@contextmanager
def _stream(native, owned=True):
    prev = jt.core._cuda_user_stream_get_current(0)
    if owned:
        stream = jt.core._cuda_user_stream_create(0)
    else:
        raw = ct.c_void_p()
        assert native.cudaStreamCreateWithFlags(ct.byref(raw), 1) == 0
        stream = raw.value
    try:
        jt.core._cuda_user_stream_set_current(0, stream)
        handle = native.bind()
        bound = ct.c_void_p()
        assert native.cudnnGetStream(ct.c_void_p(handle), ct.byref(bound)) == 0
        assert bound.value == stream
        yield handle
    finally:
        jt.core._cuda_user_stream_set_current(0, prev)
        if owned:
            jt.core._cuda_user_stream_destroy(0, stream)
        else:
            assert native.cudaStreamDestroy(raw) == 0


def test_owned_handles_are_thread_local(native):
    ready = Barrier(2, timeout=30)
    initial = native.jt_cudnn_owned_handle_count()

    def bind():
        assert native.cudaSetDevice(0) == 0
        with _stream(native) as handle:
            ready.wait()
            # RNN and backend convolution read this TLS symbol after binding.
            legacy = ct.c_void_p.in_dll(native, "_ZN6jittor12cudnn_handleE")
            assert legacy.value == handle
            assert native.bind() == handle
            ready.wait()
            return handle

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(bind) for _ in range(2)]
        assert len({task.result() for task in tasks}) == 2
    assert native.jt_cudnn_owned_handle_count() == initial


def test_stream_handles_and_plan_ownership(native):
    default = native.bind()
    count = native.jt_cudnn_owned_handle_count
    initial = count()
    plans = jt.cudnn.cudnn_plan_cache_size
    before = plans(0)

    def conv():
        x = jt.ones((2, 8, 8, 8), "float32")
        w = jt.ones((4, 8, 3, 3), "float32")
        y = jt.cudnn.ops.cudnn_conv(x, w, 1, 1, 0, 0, 1, 1, 1, "abcd", "oihw", "")
        assert (y.numpy() == 72).all()

    with _stream(native) as a:
        conv()
        assert plans(0) == before + 1
        with _stream(native) as b:
            assert len({default, a, b}) == 3
            assert count() == initial + 2
            conv()
            assert plans(0) == before + 2
            with _stream(native, False) as external:
                assert external not in (default, a, b)
                with _stream(native, False) as other:
                    assert external == other
                assert count() == initial + 2
        assert count() == initial + 1
        assert native.bind() == a
        assert plans(0) == before + 1
    assert count() == initial
    assert plans(0) == before
    assert native.bind() == default


@pytest.fixture
def frontend(native):
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as sdpa
    from jittor.backends.cuda.kernels.nn import cudnn_conv_epilogue_cuda as conv

    if native.cudnnGetVersion() < 90000 or sdpa._frontend_include() is None:
        pytest.skip("requires cuDNN 9 and frontend headers")
    assert sdpa._library() and conv._library()
    jt.sync_all(True)
    native.shutdown()
    native.ep = native.jt_cudnn_conv_epilogue_workspace
    native.ep.argtypes = [ct.c_void_p] + [ct.c_int] * 3 + [ct.c_int64] * 13
    native.ep.restype = ct.c_int64
    native.probe = native.jt_cudnn_conv_epilogue_supported_host
    native.probe.argtypes = native.ep.argtypes[1:]
    native.sdpa = native.jt_cudnn_sdpa_forward_workspace
    native.sdpa.argtypes = ([ct.c_void_p, ct.c_int] + [ct.c_int64] * 6
                            + [ct.c_float] + [ct.c_int] * 3 + [ct.c_int64] * 2)
    native.sdpa.restype = ct.c_int64
    native.sdpa_probe = native.jt_cudnn_sdpa_supported_host
    native.sdpa_probe.argtypes = native.sdpa.argtypes[1:]
    for stats in (native.jt_cudnn_sdpa_cache_stats, native.jt_cudnn_conv_epilogue_cache_stats):
        stats.argtypes = [ct.POINTER(ct.c_uint64)]
        stats.restype = None
    yield native
    native.shutdown()


def _stats(lib):
    sdpa, ep = (ct.c_uint64 * 6)(), (ct.c_uint64 * 5)()
    lib.jt_cudnn_sdpa_cache_stats(sdpa)
    lib.jt_cudnn_conv_epilogue_cache_stats(ep)
    return tuple(sdpa), tuple(ep)


def _conv_args(height, flags=0, act=1):
    return (0, act, flags, 1, 32, height, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1)


def _build(lib, handle, length, act=1):
    assert lib.sdpa(handle, 0, 1, 2, 2, length, 64, 64, 0.125, 0, 0, 0, 0, 0) >= 0
    assert lib.ep(handle, *_conv_args(length, act=act)) >= 0


def test_frontend_fifo_and_shutdown(frontend):
    lib = frontend
    handle = lib.bind()
    start = _stats(lib)
    for length in range(32, 32 + 257):
        # Exercise the same plan cache without compiling 257 fused activations.
        _build(lib, handle, length, act=0)
        # An unaligned head dimension exercises the negative SDPA cache.
        assert lib.sdpa(handle, 0, 1, 2, 2, length, 64, 7, 0.125, 0, 0, 0, 0, 0) == -1
        # Fused NCHW is deliberately unsupported in the epilogue builder.
        assert lib.ep(handle, *_conv_args(length, 1)) == -1
        assert lib.probe(*_conv_args(length, 1)) == 0
    sdpa, ep = full = _stats(lib)
    assert sdpa[2:] == (256, 0, 0, 256)
    assert ep[2:] == (256, 256, 256)
    assert all(a[0] > b[0] for a, b in zip(full, start))
    _build(lib, handle, 32, act=0)
    assert all(a[0] > b[0] for a, b in zip(_stats(lib), full))
    lib.shutdown()
    for after, before in zip(_stats(lib), full):
        assert after[0] > before[0] and not any(after[1:])
    _build(lib, lib.bind(), 32, act=0)
    assert all(stats[2] == 1 for stats in _stats(lib))


def test_destroy_evicts_only_bound_frontend_plans(frontend):
    lib = frontend
    with _stream(lib) as a:
        _build(lib, a, 64)
        with _stream(lib) as b:
            _build(lib, b, 64)
            both = _stats(lib)
        for after, before in zip(_stats(lib), both):
            assert after[0] > before[0]
            assert after[2] == 1 and before[2] == 2
        _build(lib, a, 64)
        assert all(stats[2] == 1 for stats in _stats(lib))
    assert all(not any(stats[1:]) for stats in _stats(lib))


def test_probe_handles_follow_cuda_device(frontend):
    if capability.device_count("cuda", backend=jt) < 2:
        pytest.skip("two CUDA devices required")
    lib = frontend
    for device in (0, 1, 0):
        with jt.flag_scope(device_id=device):
            assert lib.probe(*_conv_args(32)) == 1
            assert lib.sdpa_probe(0, 1, 2, 2, 64, 64, 64, 0.125, 0, 0, 0, 0, 0) == 1
    assert _stats(lib)[0][1:] == (2, 2, 0, 0, 0)
    assert _stats(lib)[1][1:] == (2, 0, 0, 2)
    with jt.flag_scope(device_id=1):
        lib.shutdown()
        active = ct.c_int()
        assert lib.cudaGetDevice(ct.byref(active)) == 0 and active.value == 1
        assert all(not any(stats[1:]) for stats in _stats(lib))
