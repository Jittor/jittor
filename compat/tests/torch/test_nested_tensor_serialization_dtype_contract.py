"""Regression tests for public torch.dtype passing in nested tensor rebuild and nonzero tracing.

Covers torch.strided / torch.jagged nested tensor pickle, copy.deepcopy, and
torch.save / torch.load roundtrips across dtypes, direct _rebuild_var_from_numpy
rebuilds, CUDA guarded-array Tensor.nonzero() under keep_graph=2, and strict
rejection of string dtypes by torch.tensor / torch.as_tensor.
"""

import copy
import io
import pickle
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch
from _helpers.capability import require_accelerator
from jittor._runtime import step_capture
from jittor.compat.torch.nested import _rebuild_var_from_numpy

_DTYPES = [
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.uint8,
    torch.bool,
    torch.complex64,
]


def _make_nested(dtype, layout):
    if dtype == torch.bool:
        rows = [[True, False], [True]]
    else:
        rows = [[1, 2], [3]]
    return torch.nested.nested_tensor(rows, dtype=dtype, layout=layout)


def _assert_nested_equal(actual, expected):
    assert actual.is_nested
    assert actual.layout == expected.layout
    assert actual.dtype == expected.dtype
    assert actual.to_padded_tensor(0).tolist() == expected.to_padded_tensor(0).tolist()
    if expected.layout == torch.jagged:
        assert actual.offsets().tolist() == expected.offsets().tolist()


@pytest.mark.parametrize("layout", [torch.strided, torch.jagged])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_nested_tensor_pickle_roundtrip(layout, dtype):
    nt = _make_nested(dtype, layout)
    restored = pickle.loads(pickle.dumps(nt))
    _assert_nested_equal(restored, nt)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bfloat16, torch.bool])
def test_jagged_nested_tensor_deepcopy(dtype):
    nt = _make_nested(dtype, torch.jagged)
    copied = copy.deepcopy(nt)
    _assert_nested_equal(copied, nt)


@pytest.mark.parametrize("layout", [torch.strided, torch.jagged])
@pytest.mark.parametrize("weights_only", [False, True])
def test_nested_tensor_torch_save_and_load(layout, weights_only):
    nt = _make_nested(torch.float32, layout)
    buf = io.BytesIO()
    torch.save(nt, buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=weights_only)
    _assert_nested_equal(restored, nt)


def test_rebuild_var_from_numpy_accepts_str_none_and_torch_dtype():
    arr_f32 = np.array([1.0, 2.5], dtype=np.float32)

    from_str = _rebuild_var_from_numpy(arr_f32, "float32")
    assert isinstance(from_str, torch.Tensor)
    assert from_str.dtype == torch.float32
    assert from_str.tolist() == [1.0, 2.5]

    from_bf16 = _rebuild_var_from_numpy(arr_f32, "bfloat16")
    assert isinstance(from_bf16, torch.Tensor)
    assert from_bf16.dtype == torch.bfloat16
    assert from_bf16.tolist() == [1.0, 2.5]

    from_torch_dt = _rebuild_var_from_numpy(arr_f32, torch.float64)
    assert from_torch_dt.dtype == torch.float64
    assert from_torch_dt.tolist() == [1.0, 2.5]

    from_none = _rebuild_var_from_numpy(arr_f32, None)
    assert from_none.dtype == torch.float32
    assert from_none.tolist() == [1.0, 2.5]


def test_dense_pickle_and_strict_public_string_dtype_rejection():
    dense = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    assert pickle.loads(pickle.dumps(dense)).tolist() == [1.0, 2.0, 3.0]
    assert copy.deepcopy(dense).tolist() == [1.0, 2.0, 3.0]

    with pytest.raises(TypeError, match="argument 'dtype' must be torch.dtype, not str"):
        torch.tensor([1.0], dtype="float32")
    with pytest.raises(TypeError, match="argument 'dtype' must be torch.dtype, not str"):
        torch.as_tensor([1.0], dtype="float32")


@pytest.mark.cuda
def test_cuda_nested_serialization_and_guarded_nonzero_trace():
    require_accelerator("cuda")

    for layout in (torch.strided, torch.jagged):
        nt = torch.nested.nested_tensor(
            [[1.0, 2.0], [3.0]], dtype=torch.float32, device="cuda", layout=layout
        )
        restored = pickle.loads(pickle.dumps(nt))
        assert restored.layout == layout
        assert restored.dtype == torch.float32
        assert restored.to_padded_tensor(0).cpu().tolist() == [[1.0, 2.0], [3.0, 0.0]]

    nt_j = torch.nested.nested_tensor(
        [[1.0, 2.0], [3.0]], dtype=torch.float32, device="cuda", layout=torch.jagged
    )
    copied = copy.deepcopy(nt_j)
    assert copied.layout == torch.jagged
    assert copied.dtype == torch.float32
    assert copied.to_padded_tensor(0).cpu().tolist() == [[1.0, 2.0], [3.0, 0.0]]

    mask_np = np.array([True, False, True], dtype=np.bool_)
    mask = torch.tensor(mask_np, device="cuda")
    mask.sync()
    with jt.flag_scope(keep_graph=2), patch.object(
        step_capture, "guarded_array", return_value=mask_np
    ):
        idx = mask.nonzero()
    assert idx.dtype == torch.int64
    assert idx.device.type == "cuda"
    assert idx.cpu().tolist() == [[0], [2]]
