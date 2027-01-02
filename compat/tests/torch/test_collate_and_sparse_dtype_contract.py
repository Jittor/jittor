"""Regression tests for public torch.dtype usage in default_collate and sparse constructors."""
import numpy as np
import pytest
import torch
import torch.utils.data as data


class _LargeSampleDataset(data.Dataset):
    def __init__(self, count, shape=(1024, 65), dtype=torch.float32):
        self.big = torch.ones((count,) + tuple(shape), dtype=dtype)
        # Materialize host storage so CPU collate fast path exercises large-batch allocation.
        _ = self.big[0, 0, 0].item()

    def __len__(self):
        return len(self.big)

    def __getitem__(self, index):
        return self.big[index]


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1024, 65), torch.float32),
        ((512, 65), torch.float64),
        ((512, 65), torch.int64),
        ((1024, 257), torch.bool),
        ((1024, 257), torch.uint8),
    ],
)
def test_default_collate_large_batch_cpu_tensors(shape, dtype):
    big = torch.ones((128,) + shape, dtype=dtype)
    _ = big[0, 0, 0].item()
    batch = [big[i] for i in range(128)]
    out = data.default_collate(batch)
    assert out.shape == torch.Size((128,) + shape)
    assert out.dtype == dtype
    assert bool(out[0, 0, 0].item()) is True


def test_default_collate_large_batch_dict_and_custom_dataloader():
    big = torch.ones((128, 1024, 65), dtype=torch.float32)
    _ = big[0, 0, 0].item()
    batch = [{"x": big[i], "y": big[i]} for i in range(128)]
    out = data.default_collate(batch)
    assert out["x"].shape == torch.Size((128, 1024, 65))
    assert out["y"].shape == torch.Size((128, 1024, 65))
    assert out["x"].dtype == torch.float32
    assert out["y"].dtype == torch.float32

    loader = data.DataLoader(_LargeSampleDataset(128), batch_size=128)
    loaded = next(iter(loader))
    assert loaded.shape == torch.Size((128, 1024, 65))
    assert loaded.dtype == torch.float32


def test_default_collate_numpy_fallback_paths():
    out_bool = data.default_collate([np.array([True, False]), np.array([False, True])])
    assert out_bool.shape == torch.Size((2, 2))
    assert out_bool.dtype == torch.bool
    assert out_bool.tolist() == [[True, False], [False, True]]

    with torch.device("cpu"):
        out_ctx = data.default_collate([
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([3.0, 4.0], dtype=np.float32),
        ])
    assert out_ctx.shape == torch.Size((2, 2))
    assert out_ctx.dtype == torch.float32
    assert out_ctx.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    ro1 = np.array([1.0, 2.0], dtype=np.float32)
    ro2 = np.array([3.0, 4.0], dtype=np.float32)
    ro1.setflags(write=False)
    ro2.setflags(write=False)
    out_ro = data.default_collate([ro1, ro2])
    assert out_ro.shape == torch.Size((2, 2))
    assert out_ro.dtype == torch.float32
    assert out_ro.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    out_nc = data.default_collate([
        np.arange(8, dtype=np.float32)[::2],
        np.arange(8, 16, dtype=np.float32)[::2],
    ])
    assert out_nc.shape == torch.Size((2, 4))
    assert out_nc.dtype == torch.float32
    assert out_nc.tolist() == [[0.0, 2.0, 4.0, 6.0], [8.0, 10.0, 12.0, 14.0]]


def test_sparse_coo_and_csr_explicit_and_empty_constructors():
    empty_default = torch.sparse_coo_tensor(size=(2, 3))
    assert empty_default.shape == torch.Size((2, 3))
    assert empty_default.dtype == torch.float32

    empty_kw = torch.sparse_coo_tensor(size=(2, 3), dtype=torch.float32)
    assert empty_kw.shape == torch.Size((2, 3))
    assert empty_kw.dtype == torch.float32

    empty_pos = torch.sparse_coo_tensor((2, 3), dtype=torch.float32)
    assert empty_pos.shape == torch.Size((2, 3))
    assert empty_pos.dtype == torch.float32

    coo_f32 = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        (2, 2),
        dtype=torch.float32,
    )
    assert coo_f32.shape == torch.Size((2, 2))
    assert coo_f32.dtype == torch.float32

    coo_c128 = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        torch.tensor([1.0 + 2.0j, 2.0 + 3.0j], dtype=torch.complex128),
        (2, 2),
        dtype=torch.complex128,
    )
    assert coo_c128.shape == torch.Size((2, 2))
    assert coo_c128.dtype == torch.complex128

    csr_f32 = torch.sparse_csr_tensor(
        torch.tensor([0, 1, 2], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        size=(2, 2),
        dtype=torch.float32,
    )
    assert csr_f32.shape == torch.Size((2, 2))
    assert csr_f32.dtype == torch.float32

    legacy_f32 = torch.sparse.FloatTensor(
        torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        (2, 2),
    )
    assert legacy_f32.shape == torch.Size((2, 2))
    assert legacy_f32.dtype == torch.float32

    legacy_f16 = torch.sparse.HalfTensor(2, 3)
    assert legacy_f16.shape == torch.Size((2, 3))
    assert legacy_f16.dtype == torch.float16

    legacy_f64 = torch.sparse.DoubleTensor(2, 3)
    assert legacy_f64.shape == torch.Size((2, 3))
    assert legacy_f64.dtype == torch.float64


def test_public_factories_and_sparse_still_reject_string_dtype():
    with pytest.raises(TypeError):
        torch.empty((2,), dtype="float32")
    with pytest.raises(TypeError):
        torch.as_tensor([1.0, 2.0], dtype="float32")
    with pytest.raises(TypeError):
        torch.sparse_coo_tensor(size=(2, 3), dtype="float32")
    with pytest.raises(TypeError):
        torch.sparse_csr_tensor([0, 1], [0], [1.0], size=(1, 1), dtype="float32")
