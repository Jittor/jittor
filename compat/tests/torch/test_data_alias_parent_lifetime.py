"""Repeated public data reads must not keep view parents alive."""
import gc
import sys
import pytest
import torch
from jittor.compat.torch.installers.tensor import method_api

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_data_getter_releases_each_temporary_parent(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for name, getter in (("public",torch.Tensor.data.fget),):
        root = torch.arange(8, dtype=torch.float32, device=device)
        view = root.view(2,4)
        parent = view._view_base_object()
        assert parent is not None
        gc.collect()
        before = sys.getrefcount(parent)
        for _ in range(64):
            alias = getter(view)
            assert alias.data_ptr() == view.data_ptr()
            del alias
        gc.collect()
        after = sys.getrefcount(parent)
        print(name, device, "parent refs", before, after)
        assert after == before, (name,device,"leaked parent references",after-before)
