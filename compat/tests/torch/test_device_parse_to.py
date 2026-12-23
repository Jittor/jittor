"""Public Torch device parsing, independent of optional downstream packages."""
import torch

def test_parse_to_cpu_returns_device_object():
    parsed_device = torch._C._nn._parse_to("cpu")[0]
    assert isinstance(parsed_device, torch.device)
    assert parsed_device.type == "cpu"
    assert parsed_device.index is None



def test_device_equality_keeps_device_objects_distinct_from_strings():
    cpu = torch.device("cpu")
    indexed_cpu = torch.device("cpu", 0)

    assert cpu == torch.device("cpu")
    assert cpu != indexed_cpu
    assert cpu != "cpu" and "cpu" != cpu
    assert indexed_cpu != "cpu:0"
    assert cpu not in ("cpu", "disk")
    assert {cpu, "cpu"} == {torch.device("cpu"), "cpu"}
