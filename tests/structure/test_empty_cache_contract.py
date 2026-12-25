"""Exercise the installed CUDA cache policy without allocating device memory."""

from unittest.mock import Mock, call

import pytest

from jittor.backends.cuda.kernels.cublas import lt_linear_cuda
from jittor.compat.torch.installers.cuda import api


GIB = 1 << 30


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.delenv("JITTOR_TORCH_CUDA_EMPTY_CACHE", raising=False)
    jt = Mock(has_cuda=True)
    jt.compiler.has_acl = False
    monkeypatch.setattr(api, "jt", jt)
    state = api.CudaRuntimeState()
    monkeypatch.setattr(api, "_cuda_runtime", lambda: state)
    monkeypatch.setattr(lt_linear_cuda, "clear_gated_weight_cache", jt.clear_packed)
    jt.reset_mock()
    return state, jt


@pytest.mark.parametrize("free, collect", [
    (GIB - 1, call.core._empty_device_cache()),
    (GIB, call.gc()),
    (GIB + 1, call.gc()),
])
def test_default_uses_idle_host_bytes(runtime, free, collect):
    state, jt = runtime
    assert state.empty_cache_mode == "device"
    jt.core.device_memory_used.return_value = 4096
    jt.core.device_memory_reserved.return_value = free + 4096
    api._empty_cache()
    assert jt.mock_calls == [
        call.clear_packed(), call.core.device_memory_reserved(-1),
        call.core.device_memory_used(-1), collect,
    ]


@pytest.mark.parametrize("mode, expected", [
    ("gc", [call.clear_packed(), call.gc()]),
    ("sync", [call.clear_packed(), call.sync_all(True), call.gc()]),
    ("full", [call.clear_packed(), call.sync_all(True), call.gc()]),
    ("0", []),
    ("noop", []),
    ("unknown", []),
])
def test_explicit_modes(runtime, mode, expected):
    state, jt = runtime
    state.empty_cache_mode = mode
    api._empty_cache()
    assert jt.mock_calls == expected


@pytest.mark.parametrize("mode, failure", [
    ("sync", "sync_all"), ("full", "gc"), ("gc", "gc"),
    ("device", "_empty_device_cache"),
])
def test_cache_failures_propagate(runtime, mode, failure):
    state, jt = runtime
    state.empty_cache_mode = mode
    jt.core.device_memory_reserved.return_value = 0
    jt.core.device_memory_used.return_value = 0
    target = jt.core if mode == "device" else jt
    error = RuntimeError(failure)
    getattr(target, failure).side_effect = error
    with pytest.raises(RuntimeError) as exc:
        api._empty_cache()
    assert exc.value is error
    if failure == "sync_all":
        jt.gc.assert_not_called()
