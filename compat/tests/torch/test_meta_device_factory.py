"""A ``device="meta"`` factory argument is observable on the result.

Transformers' meta-state-dict path asks for metadata-only tensors through the
factory argument as well as through ``with torch.device("meta")``. Jittor has
no meta backend, so the result is really allocated on the host and reports
``meta`` through the same mark the context uses; it must not silently claim a
CPU identity.
"""

import torch


def test_factory_meta_argument_reports_meta():
    value = torch.empty((2, 3), device="meta")
    assert value.device.type == "meta"
    assert value.is_meta
    assert tuple(value.shape) == (2, 3)


def test_meta_factory_result_does_not_leak_into_later_factories():
    assert torch.zeros(4, device="meta").device.type == "meta"
    assert torch.zeros(4).device.type == "cpu"


def test_tensor_meta_context_is_factory_local():
    # Transformers' init_weights probes exactly this empty-data constructor.
    existing = torch.tensor([1], device="cpu")
    with torch.device("meta"):
        probe = torch.tensor([])
        value = torch.tensor([2.5])
        assert probe.is_meta and probe.device == torch.device("meta")
        assert value.is_meta
        assert tuple(probe.shape) == (0,)
        assert existing.device.type == "cpu"
        assert torch.tensor([], device="cpu").device.type == "cpu"
        with torch.device("cpu"):
            assert torch.tensor([]).device.type == "cpu"
        assert torch.tensor([]).device.type == "meta"
    assert probe.is_meta and value.is_meta
    assert torch.tensor([]).device.type == "cpu"
    assert torch.tensor([], device="meta").is_meta
    assert torch.tensor([1], device="meta").is_meta
    moved = value.to("cpu")
    assert moved.device.type == "cpu" and value.is_meta
    assert moved.tolist() == [2.5]
    assert value.to(torch.float64).is_meta
