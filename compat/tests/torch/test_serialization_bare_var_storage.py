"""Native Var checkpoint state preserves values and shared physical layout."""
import io

import jittor as jt
import numpy as np
import torch


def _bare_payload(specifications, length=12):
    # Native optimizer internals may return Vars below the Torch frontend.
    # Select the actual native result type while making their physical views.
    token = jt.core._set_tensor_frontend_type(jt.core.Var)
    try:
        base = jt.core.Var(np.arange(length, dtype=np.float32))
        payload = {"base": base}
        for name, shape, strides, offset in specifications:
            payload[name] = base._strided_view(shape, strides, offset)
    finally:
        jt.core._reset_tensor_frontend_type(token)
    assert all(type(value) is jt.core.Var for value in payload.values())
    assert not hasattr(base, "untyped_storage")
    return payload


def _round_trip(payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


def _assert_shared(loaded):
    pointer = loaded["base"].untyped_storage().data_ptr()
    assert pointer != 0
    assert all(value.untyped_storage().data_ptr() == pointer for value in loaded.values())
    np.testing.assert_array_equal(loaded["base"].detach().numpy(), np.arange(12, dtype=np.float32))


def test_bare_var_checkpoint_shared_offset_views():
    loaded = _round_trip(_bare_payload([
        ("left", (5,), (1,), 1),
        ("right", (3,), (2,), 2),
    ]))
    _assert_shared(loaded)
    for name, stride, offset, expected in [
        ("left", (1,), 1, [1, 2, 3, 4, 5]),
        ("right", (2,), 2, [2, 4, 6]),
    ]:
        value = loaded[name]
        assert tuple(value.stride()) == stride
        assert value.storage_offset() == offset
        np.testing.assert_array_equal(value.detach().numpy(), expected)
    with torch.no_grad():
        loaded["left"][0] = 77.0
    assert loaded["base"][1].item() == 77.0


def test_bare_var_checkpoint_noncontiguous_and_zero_stride():
    loaded = _round_trip(_bare_payload([
        ("noncontiguous", (3, 2), (4, 1), 1),
        ("zero_stride", (2, 3, 2), (0, 4, 1), 1),
    ]))
    _assert_shared(loaded)
    expected = np.array([[1, 2], [5, 6], [9, 10]], dtype=np.float32)
    for name, shape, strides, values in [
        ("noncontiguous", (3, 2), (4, 1), expected),
        ("zero_stride", (2, 3, 2), (0, 4, 1), np.stack([expected, expected])),
    ]:
        value = loaded[name]
        assert tuple(value.shape) == shape
        assert tuple(value.stride()) == strides
        assert value.storage_offset() == 1
        assert not value.is_contiguous()
        np.testing.assert_array_equal(value.detach().numpy(), values)
    with torch.no_grad():
        loaded["noncontiguous"][0, 0] = 91.0
    assert loaded["base"][1].item() == 91.0
    assert loaded["zero_stride"][1, 0, 0].item() == 91.0


def test_bare_var_checkpoint_empty_offset_view_keeps_root():
    payload = _bare_payload([])
    token = jt.core._set_tensor_frontend_type(jt.core.Var)
    try:
        # Native slicing preserves the real offset of an empty interior slice;
        # a direct zero-sized _strided_view normalizes that descriptor to zero.
        payload["empty"] = payload["base"]._strided_view((3, 4), (4, 1), 0)[:, 2:2]
    finally:
        jt.core._reset_tensor_frontend_type(token)
    assert type(payload["empty"]) is jt.core.Var
    jt.sync(list(payload.values()), device_sync=False, weak_sync=False)
    assert payload["empty"]._storage_offset() == 2
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    import pickle
    encoded = pickle.loads(buffer.getvalue())
    assert encoded["empty"]["storage_offset"] == 2
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    _assert_shared(loaded)
    assert tuple(loaded["empty"].shape) == (3, 0)
    assert tuple(loaded["empty"].stride()) == (4, 1)
    assert loaded["empty"].storage_offset() == 2
    assert loaded["empty"].numel() == 0
