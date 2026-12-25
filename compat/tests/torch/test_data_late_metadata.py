import pytest
import torch
from _device_assertions import require_residency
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

    require_residency(alias, device)
    assert alias.data_ptr() == value.data_ptr()
    alias.add_(1.)
    assert value.cpu().tolist() == [2., 3.]


def test_data_path_uses_state_subclass_descriptor_for_writes_reads_and_reset():
    class CustomState(TensorObjectState):
        @property
        def data_path(self):
            return self.path

        @data_path.setter
        def data_path(self, path):
            self.path = path

    value = torch.tensor([1., 2.])
    state = CustomState()
    value.__dict__["_torch_object_state"] = state
    value._torch_data_path = (1,)
    assert state.path == (1,)
    state.path = (0,)
    assert value._torch_data_path == (0,)
    del value._torch_data_path
    assert state.path == ()
