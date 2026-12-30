"""Public Torch device parsing, independent of optional downstream packages."""
import pytest
import torch


def test_parse_to_cpu_returns_device_object():
    parsed_device = torch._C._nn._parse_to("cpu")[0]
    assert isinstance(parsed_device, torch.device)
    assert parsed_device.type == "cpu"
    assert parsed_device.index is None


@pytest.mark.parametrize("kind", ["cpu", "cuda", "meta"])
def test_devices_and_device_strings_are_distinct_keys(kind):
    default = torch.device(kind)
    indexed = torch.device(kind, 0)
    spelling = f"{kind}:0"
    assert default != indexed == torch.device(spelling)
    assert default != kind and kind != default
    assert indexed != spelling and spelling != indexed
    assert indexed not in (kind, spelling)
    keys = {default: 1, indexed: 2, kind: 3, spelling: 4}
    assert len(keys) == 4
    assert keys[torch.device(kind)] == 1
    assert keys[torch.device(spelling)] == 2


def test_device_comparison_defers_to_an_unrelated_type():
    class Other:
        def __eq__(self, value):
            return isinstance(value, torch.device)

    assert torch.device("cpu") == Other()
