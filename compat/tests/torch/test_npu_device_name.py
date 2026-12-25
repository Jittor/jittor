"""Native ACL device name query through ``torch.npu.get_device_name``."""

import os

import pytest
import torch

import jittor as jt


def _on_acl():
    return bool(getattr(jt.compiler, "has_acl", 0)) and bool(jt.flags.use_cuda)


def test_device_name_refuses_when_acl_unavailable():
    if torch.npu.is_available():
        pytest.skip("this is the non-ACL refusal case; ACL cases run below")
    with pytest.raises(RuntimeError, match="ACL"):
        torch.npu.get_device_name()


@pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu",
                    reason="requires a selected ACL device")
@pytest.mark.parametrize("entry", [
    None,
    0,
    "npu",
    "npu:0",
    torch.device("npu"),
    torch.device("npu:0"),
])
def test_device_name_queries_native_acl_and_preserves_current_device(entry):
    assert _on_acl(), "JITTOR_TEST_DEVICES=npu but ACL is not active"
    previous = torch.npu.current_device()
    before_fallbacks = jt.core.backend_fallback_count()
    with torch.npu.device(entry):
        expected = jt.core.backend_device_name("acl")
    assert isinstance(expected, str) and expected.strip()
    name = torch.npu.get_device_name(device=entry)
    assert isinstance(name, str) and name == expected
    assert torch.npu.current_device() == previous
    assert jt.core.backend_fallback_count() == before_fallbacks


@pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu",
                    reason="requires a selected ACL device")
def test_device_name_queries_nonzero_rank_and_restores_current_device():
    assert _on_acl(), "JITTOR_TEST_DEVICES=npu but ACL is not active"
    count = torch.npu.device_count()
    if count < 2:
        pytest.skip("requires at least two visible NPUs")
    previous = torch.npu.current_device()
    before_fallbacks = jt.core.backend_fallback_count()
    other = 1 if previous == 0 else 0
    try:
        with torch.npu.device(other):
            expected_other = jt.core.backend_device_name("acl")
        for spec in (other, f"npu:{other}", torch.device("npu", other)):
            name = torch.npu.get_device_name(spec)
            assert isinstance(name, str) and name == expected_other
            assert torch.npu.current_device() == previous
    finally:
        torch.npu.set_device(previous)
    assert jt.core.backend_fallback_count() == before_fallbacks


@pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu",
                    reason="requires a selected ACL device")
def test_device_name_rejects_invalid_device():
    assert _on_acl(), "JITTOR_TEST_DEVICES=npu but ACL is not active"
    previous = torch.npu.current_device()
    with pytest.raises(ValueError, match="Expected an npu device"):
        torch.npu.get_device_name("cuda:0")
    with pytest.raises(ValueError, match="out of range"):
        torch.npu.get_device_name(torch.npu.device_count())
    with pytest.raises(TypeError, match="bool"):
        torch.npu.get_device_name(True)
    assert torch.npu.current_device() == previous
