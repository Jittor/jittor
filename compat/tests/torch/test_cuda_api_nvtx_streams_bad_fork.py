"""CUDA API contracts exercised against PyTorch 2.11 on a CUDA device and with it masked."""

import ctypes
import inspect
import os
import pickle

import pytest
import torch
import torch.cuda.nvtx as nvtx

from _helpers.child_process import run_python_child
from _helpers.capability import require_accelerator


def test_cuda_snapshot_and_bf16_keywords(tmp_path):
    cuda = torch.cuda
    assert inspect.signature(cuda.is_bf16_supported).parameters["including_emulation"].default is True
    assert isinstance(cuda.is_bf16_supported(including_emulation=False), bool)
    assert inspect.signature(cuda.memory_snapshot).parameters["include_traces"].default is True
    for traces in (True, False):
        assert isinstance(cuda.memory_snapshot(include_traces=traces), list)
    snapshot = cuda.memory._snapshot(device=0, augment_with_fx_traces=False)
    assert isinstance(snapshot["segments"], list)
    path = tmp_path / "snapshot.pickle"
    assert cuda.memory._dump_snapshot(str(path), augment_with_fx_traces=False) is None
    with path.open("rb") as source:
        assert pickle.load(source).keys() == snapshot.keys()


def test_nvtx_keyword_and_range_id_contract():
    nvtx.range_push(msg="outer")
    try:
        with nvtx.range(msg="inner {index}", index=1):
            assert nvtx.mark(msg="point") is None
        handle = nvtx.range_start(msg="work")
        assert nvtx.range_end(range_id=handle) is None
    finally:
        nvtx.range_pop()
    for args in ((), ("7",), (1.5,), (-1,), (1, 2)):
        with pytest.raises(TypeError):
            nvtx.range_end(*args)
    with pytest.raises(AttributeError, match="format"):
        with nvtx.range(123):
            pytest.fail("invalid NVTX format string")


@pytest.mark.parametrize("fn", [nvtx.range_push, nvtx.range_start, nvtx.mark])
def test_nvtx_rejects_invalid_messages(fn):
    with pytest.raises(TypeError):
        fn(message="unexpected keyword")
    for msg in (123, [], object()):
        with pytest.raises(TypeError):
            fn(msg)


def test_set_device_contract():
    with pytest.raises(TypeError, match="device"):
        torch.cuda.set_device()
    for arg in (1.5, [], {}, object()):
        with pytest.raises(ValueError, match="specified index or an integer"):
            torch.cuda.set_device(arg)
    for arg in ("cuda:x", "cuda:", "cuda:-1", "cuda:01", "cuda:+1"):
        with pytest.raises(RuntimeError, match="Invalid device string"):
            torch.cuda.set_device(arg)
    for arg in (True, False):
        with pytest.raises(RuntimeError, match="invalid argument to setDevice"):
            torch.cuda.set_device(arg)
    for arg in (None, -1, "cuda", torch.device("cuda")):
        assert torch.cuda.set_device(arg) is None


@pytest.mark.parametrize("flag", ["enable_timing", "blocking", "interprocess", "external"])
def test_event_flags_require_integers(flag):
    for invalid in ("yes", 1.5, [], None):
        with pytest.raises(TypeError, match="integer"):
            torch.cuda.Event(**{flag: invalid})
    with pytest.raises(OverflowError):
        torch.cuda.Event(**{flag: 256})


def test_event_rejects_invalid_arguments():
    with pytest.raises(TypeError):
        torch.cuda.Event(unknown=True)
    with pytest.raises(RuntimeError, match="expected stream"):
        torch.cuda.Event().record("bad")


@pytest.mark.parametrize("value", [1.5, "x"])
def test_stream_priority_rejects_nonintegers(value):
    with pytest.raises(TypeError, match="integer"):
        torch.cuda.Stream(priority=value)


def test_stream_event_validation():
    require_accelerator("cuda")
    for arg in (0, "cuda:0", torch.device("cuda:0")):
        assert torch.cuda.set_device(arg) is None
    stream = torch.cuda.Stream()
    with pytest.raises(AttributeError, match="record"):
        stream.record_event("bad")
    with pytest.raises(TypeError, match="enable_timing"):
        stream.record_event(enable_timing=True)
    for arg in (None, "bad"):
        with pytest.raises(AttributeError, match="record_event"):
            stream.wait_stream(arg)
        with pytest.raises(AttributeError, match="wait"):
            stream.wait_event(arg)
    event = torch.cuda.Event(enable_timing=True)
    assert stream.record_event(event) is event
    assert isinstance(stream.record_event(), torch.cuda.Event)
    event.synchronize()
    assert event.query()


def test_stream_contexts_restore_native_stream_and_clamp_priority():
    require_accelerator("cuda")
    cuda = torch.cuda
    initial = cuda.current_stream()
    raw = torch._C._cuda_getCurrentRawStream
    before = raw(-1)
    outer, inner = cuda.Stream(), cuda.Stream()
    assert outer.cuda_stream and inner.cuda_stream
    external = cuda.ExternalStream(inner.cuda_stream)
    with outer as entered:
        assert entered is outer
        assert cuda.current_stream().cuda_stream == raw(-1) == outer.cuda_stream
        for stream in (outer, inner, external):
            with pytest.raises(RuntimeError, match="unwind"):
                with stream as active:
                    assert active is stream
                    assert cuda.current_stream().cuda_stream == raw(-1) == stream.cuda_stream
                    raise RuntimeError("unwind")
            assert cuda.current_stream().cuda_stream == raw(-1) == outer.cuda_stream
        with cuda.stream(inner):
            assert raw(-1) == inner.cuda_stream
    assert cuda.current_stream().cuda_stream == initial.cuda_stream
    assert raw(-1) == before
    least, greatest = ctypes.c_int(), ctypes.c_int()
    driver = ctypes.CDLL("libcuda.so.1")
    assert driver.cuCtxGetStreamPriorityRange(ctypes.byref(least), ctypes.byref(greatest)) == 0
    # The driver may expose more than the four levels in PyTorch 2.11.
    assert cuda.Stream(priority=-100).priority == max(-3, greatest.value)
    assert cuda.Stream(priority=100).priority == least.value


def test_empty_visible_devices():
    result = run_python_child(["-c", """
import torch
cuda = torch.cuda
assert not cuda.is_available() and cuda.device_count() == 0
assert not cuda.is_initialized()
def enter_device():
    with cuda.device(0):
        raise AssertionError("entered cuda:0")
for call in (cuda.synchronize, cuda.Event().record, enter_device,
             cuda.current_stream, cuda.default_stream,
             lambda: cuda.get_device_name(0), lambda: cuda.get_device_capability(0)):
    try:
        call()
    except RuntimeError as error:
        assert "No CUDA GPUs are available" in str(error), error
    else:
        raise AssertionError(call)
assert not cuda.is_initialized()
assert torch.ones(2, device="cpu").sum().item() == 2
"""], env={"CUDA_VISIBLE_DEVICES": ""}, merge_stderr=True)
    assert result.returncode == 0, result.stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_cuda_after_fork():
    require_accelerator("cuda")
    result = run_python_child(["-c", """
import os
import torch
cuda = torch.cuda
x = torch.ones(1024, device="cuda")
assert x.is_cuda and x.sum().item() == 1024
cuda.synchronize()
assert cuda.is_initialized() and not cuda._is_in_bad_fork()
pid = os.fork()
if pid == 0:
    try:
        assert cuda._is_in_bad_fork() and not cuda.is_initialized()
        for call in (cuda.current_device, cuda.current_stream, cuda.synchronize,
                     lambda: cuda.set_device(0), cuda.Stream, cuda.Event().record,
                     lambda: (torch.ones(8, device="cuda") + 1).cpu().sum().item(),
                     lambda: torch.empty(8, device="cuda"),
                     lambda: torch.zeros(8, device="cuda")):
            try:
                call()
            except RuntimeError as error:
                assert "Cannot re-initialize CUDA in forked subprocess" in str(error), error
                assert "'spawn'" in str(error), error
            else:
                raise AssertionError(call)
        assert torch.ones(2, device="cpu").sum().item() == 2
    except (AssertionError, RuntimeError, TypeError, AttributeError) as error:
        print(repr(error), flush=True)
        os._exit(1)
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
assert not cuda._is_in_bad_fork() and cuda.is_initialized()
assert (torch.ones(8, device="cuda") + 1).cpu().sum().item() == 16
cuda.synchronize()
"""], merge_stderr=True)
    assert result.returncode == 0, result.stdout
