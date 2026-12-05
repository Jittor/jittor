"""Regression tests for 2-D row and pair gathers indexed by reshaped views."""

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


_TEST_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("cols", [3, 4, 16, 37])
def test_gather_rows_2d_with_reshaped_view_indices(device, idx_dtype, cols):
    rng = np.random.default_rng(17)
    rows = 169
    table_np = rng.normal(size=(rows, cols)).astype(np.float32)
    idx_2d_np = rng.integers(0, rows, size=(49, 49), dtype=np.int64)
    expected = table_np[idx_2d_np.reshape(-1)]

    with torch.no_grad(), forbid_backend_fallbacks():
        table = torch.tensor(table_np, device=device, dtype=torch.float32)
        idx_2d = torch.tensor(idx_2d_np, device=device, dtype=idx_dtype)
        # Materialize the 2-D index tensor before flattening so eager CUDA view
        # unwrapping encounters a finished multi-D base tensor.
        jt.sync([table, idx_2d], device == "cuda")

        for _ in range(3):
            flat_idx = idx_2d.view(-1)
            out = table[flat_idx]
            out_leading = table[None, flat_idx]
            out_slice = table[flat_idx, :]
            jt.sync([out, out_leading, out_slice], device == "cuda")

            np.testing.assert_array_equal(out.cpu().numpy(), expected)
            np.testing.assert_array_equal(out_leading.cpu().numpy(), expected[None])
            np.testing.assert_array_equal(out_slice.cpu().numpy(), expected)


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_gather_pairs_2d_with_reshaped_view_indices(device, idx_dtype):
    rng = np.random.default_rng(29)
    n_rows, n_cols = 37, 23
    table_np = rng.normal(size=(n_rows, n_cols)).astype(np.float32)
    i0_2d_np = rng.integers(0, n_rows, size=(19, 17), dtype=np.int64)
    i1_2d_np = rng.integers(0, n_cols, size=(19, 17), dtype=np.int64)
    expected = table_np[i0_2d_np.reshape(-1), i1_2d_np.reshape(-1)]

    with torch.no_grad(), forbid_backend_fallbacks():
        table = torch.tensor(table_np, device=device, dtype=torch.float32)
        i0_2d = torch.tensor(i0_2d_np, device=device, dtype=idx_dtype)
        i1_2d = torch.tensor(i1_2d_np, device=device, dtype=idx_dtype)
        jt.sync([table, i0_2d, i1_2d], device == "cuda")

        for _ in range(3):
            flat_i0 = i0_2d.view(-1)
            flat_i1 = i1_2d.view(-1)
            out = table[flat_i0, flat_i1]
            out_trailing = table[flat_i0, flat_i1, None]
            jt.sync([out, out_trailing], device == "cuda")

            np.testing.assert_array_equal(out.cpu().numpy(), expected)
            np.testing.assert_array_equal(out_trailing.cpu().numpy(), expected[:, None])
