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

        # Probe launcher availability with a materialized 1-D index so a
        # view-unwrapping regression cannot silently disable the assertion.
        probe_idx = torch.tensor([0, 1], device=device, dtype=idx_dtype)
        jt.sync([probe_idx], device == "cuda")
        eager_rows_supported = (
            device == "cuda"
            and jt.core._cuda_eager_gather_rows_2d(table, probe_idx, False) is not None
        )
        for _ in range(3):
            flat_idx = idx_2d.view(-1)
            out = table[flat_idx]
            out_leading = table[None, flat_idx]
            out_slice = table[flat_idx, :]
            if eager_rows_supported:
                # Verify eager CUDA gather fast path executed (ready output, no pending getitem op).
                assert out._producer_name() == ""
                assert out_leading._producer_name() == ""
                assert out_slice._producer_name() == ""
            jt.sync([out, out_leading, out_slice], device == "cuda")

            np.testing.assert_array_equal(out.cpu().numpy(), expected)
            np.testing.assert_array_equal(out_leading.cpu().numpy(), expected[None])
            np.testing.assert_array_equal(out_slice.cpu().numpy(), expected)


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize(
    "i0_dtype,i1_dtype",
    [
        (torch.int64, torch.int64),
        (torch.int32, torch.int32),
        (torch.int64, torch.int32),
        (torch.int32, torch.int64),
    ],
)
def test_gather_pairs_2d_with_reshaped_view_indices(device, i0_dtype, i1_dtype):
    rng = np.random.default_rng(29)
    n_rows, n_cols = 37, 23
    table_np = rng.normal(size=(n_rows, n_cols)).astype(np.float32)
    i0_full_np = rng.integers(0, n_rows, size=(22, 17), dtype=np.int64)
    i1_full_np = rng.integers(0, n_cols, size=(22, 17), dtype=np.int64)
    # Materialize nonzero-offset slices before reshaping so unwrap_ready_cuda_view
    # resolves to finished 2-D views with storage_offset_bytes > 0.
    i0_2d_np = i0_full_np[3:, :]
    i1_2d_np = i1_full_np[3:, :]
    expected = table_np[i0_2d_np.reshape(-1), i1_2d_np.reshape(-1)]

    with torch.no_grad(), forbid_backend_fallbacks():
        table = torch.tensor(table_np, device=device, dtype=torch.float32)
        i0_full = torch.tensor(i0_full_np, device=device, dtype=i0_dtype)
        i1_full = torch.tensor(i1_full_np, device=device, dtype=i1_dtype)
        i0_2d = i0_full[3:, :]
        i1_2d = i1_full[3:, :]
        jt.sync([table, i0_2d, i1_2d], device == "cuda")
        assert int(i0_2d._storage_offset()) == 3 * 17
        assert int(i1_2d._storage_offset()) == 3 * 17

        probe_i0 = torch.tensor([0, 1], device=device, dtype=i0_dtype)
        probe_i1 = torch.tensor([0, 1], device=device, dtype=i1_dtype)
        jt.sync([probe_i0, probe_i1], device == "cuda")
        eager_pairs_supported = (
            device == "cuda"
            and jt.core._cuda_eager_gather_pairs_2d(table, probe_i0, probe_i1, False) is not None
        )
        for _ in range(3):
            flat_i0 = i0_2d.view(-1)
            flat_i1 = i1_2d.view(-1)
            out = table[flat_i0, flat_i1]
            out_trailing = table[flat_i0, flat_i1, None]
            if eager_pairs_supported:
                assert out._producer_name() == ""
                assert out_trailing._producer_name() == ""
            jt.sync([out, out_trailing], device == "cuda")

            np.testing.assert_array_equal(out.cpu().numpy(), expected)
            np.testing.assert_array_equal(out_trailing.cpu().numpy(), expected[:, None])
