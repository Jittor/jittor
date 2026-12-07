import jittor as jt
import torch

def test_metadata_predicate_never_calls_non_string_dictionary_keys():
    calls = []
    class CollisionKey:
        def __hash__(self):
            return hash("_torch_shared_memory_spec")
        def __eq__(self, other):
            calls.append(other)
            return False
    value = torch.tensor([1., 2.])
    value.__dict__[CollisionKey()] = True
    assert jt.core._plain_data_metadata(value) is False
    assert calls == []
    alias = value.data
    assert alias.data_ptr() == value.data_ptr()
    assert calls
