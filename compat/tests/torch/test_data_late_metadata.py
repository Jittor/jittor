import pytest
import torch
from jittor.compat.torch.tensor_object_state import TensorObjectState

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_data_metadata_is_read_after_scalar_state_callbacks(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    value = torch.tensor([1., 2.], device=device)
    class LateMetadata(TensorObjectState):
        def __getattribute__(self, name):
            if name == "scalar_marker":
                value._torch_shared_memory_handle = "late-mapping"
                value._torch_shared_memory_spec = ("late-mapping",)
            return super().__getattribute__(name)
    value.__dict__["_torch_object_state"] = LateMetadata()
    alias = value.data
    assert alias._torch_shared_memory_handle == "late-mapping"
    assert alias._torch_shared_memory_spec == ("late-mapping",)
