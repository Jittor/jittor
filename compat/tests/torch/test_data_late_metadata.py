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

def test_tensor_state_subclass_observes_writes_and_deletion():
    value = torch.tensor([1.0])
    events = []

    class TrackedState(TensorObjectState):
        def __setattr__(self, name, item):
            if name == "data_path":
                events.append(item)
            super().__setattr__(name, item)

    value.__dict__["_torch_object_state"] = state = TrackedState()
    events.clear()
    value._torch_data_path = (1, 2)
    assert state.data_path == (1, 2)
    del value._torch_data_path
    assert state.data_path == ()
    assert events == [(1, 2), ()]


def test_tensor_state_preserves_subclass_exceptions_and_rejects_foreign_states():
    value = torch.tensor([1.0])

    class Unavailable(TensorObjectState):
        def __getattribute__(self, name):
            if name == "scalar_marker":
                raise RuntimeError("metadata unavailable")
            return super().__getattribute__(name)

    value.__dict__["_torch_object_state"] = Unavailable()
    with pytest.raises(RuntimeError, match="metadata unavailable"):
        _ = value.data
    value.__dict__["_torch_object_state"] = object()
    with pytest.raises(TypeError, match="TensorObjectState"):
        _ = value._torch_0d
    with pytest.raises(TypeError, match="TensorObjectState"):
        value._torch_0d = False
    with pytest.raises(TypeError, match="TensorObjectState"):
        del value._torch_0d


def test_unpickled_state_without_a_slot_still_gets_the_default():
    value = torch.tensor([1.0])
    value.__dict__["_torch_object_state"] = TensorObjectState.__new__(TensorObjectState)
    assert value._torch_0d is False
    value._torch_0d = True
    assert value._torch_0d is True
    del value._torch_0d
    assert value._torch_0d is False
