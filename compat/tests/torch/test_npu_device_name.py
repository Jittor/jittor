import pytest
import torch
import jittor as jt


@pytest.mark.parametrize("entry", [None, 0, "npu:0", torch.device("npu:0")])
def test_device_name_queries_native_acl_and_preserves_current_device(entry):
    previous = torch.npu.current_device()
    expected = jt.core.backend_device_name("acl")
    assert expected
    assert torch.npu.get_device_name(device=entry) == expected
    assert torch.npu.current_device() == previous
    assert jt.core.backend_fallback_count() == 0


def test_device_name_rejects_foreign_device():
    previous = torch.npu.current_device()
    with pytest.raises(ValueError, match="Expected an npu device"):
        torch.npu.get_device_name("cuda:0")
    assert torch.npu.current_device() == previous


def test_device_name_original_verl_flop_query():
    from verl.utils.flops_counter import get_device_flops
    assert get_device_flops() > 0
    assert jt.core.backend_fallback_count() == 0
