"""NumPy 2.0+ compatibility regressions for the Torch and FSDP2 compat layers."""
import warnings

import numpy as np
import pytest
import torch
import jittor as jt
from jittor.compat.fsdp2.dtensor import DTensor, DeviceMesh, Replicate, zeros as dtensor_zeros


def test_torch_tensor_nep50_integer_wrapping():
    assert torch.tensor([-1], dtype=torch.uint8).tolist() == [255]
    assert torch.tensor([256], dtype=torch.uint8).tolist() == [0]
    assert torch.tensor([200], dtype=torch.int8).tolist() == [-56]
    assert torch.tensor([2**63], dtype=torch.uint64).tolist() == [2**63]
    assert torch.tensor([-1], dtype=torch.uint64).tolist() == [2**64 - 1]
    assert torch.tensor(np.int64(-1), dtype=torch.uint8).item() == 255
    assert torch.tensor(200, dtype=torch.int8).item() == -56
    with pytest.raises(OverflowError):
        torch.tensor([2**63], dtype=torch.int64)


def test_uint64_preserved_across_tensor_and_from_numpy():
    values = np.array([0, 1, 2**63 + 5, 2**64 - 1], dtype=np.uint64)
    t = torch.tensor(values)
    assert t.dtype == torch.uint64
    np.testing.assert_array_equal(t.numpy(), values)

    t_contig = torch.from_numpy(values)
    assert t_contig.dtype == torch.uint64
    np.testing.assert_array_equal(t_contig.numpy(), values)

    t_noncontig = torch.from_numpy(values[::-1])
    assert t_noncontig.dtype == torch.uint64
    np.testing.assert_array_equal(t_noncontig.numpy(), values[::-1])

    t_scalar = torch.tensor(np.uint64(2**63 + 9))
    assert t_scalar.dtype == torch.uint64
    assert t_scalar.item() == 2**63 + 9


def test_torch_einsum_emits_no_numpy_core_deprecation_warning():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        out = torch.einsum("ij,jk->ik", a, b)
    np.testing.assert_allclose(out.numpy(), a.numpy() @ b.numpy())
    numpy_core_warnings = [
        str(w.message) for w in caught
        if issubclass(w.category, DeprecationWarning) and "numpy.core" in str(w.message)
    ]
    assert numpy_core_warnings == []


def test_torch_tensor_array_protocol_copy_and_dtypes():
    t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        t.__array__(copy=False)
    if int(np.__version__.split(".")[0]) >= 2:
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.asarray(t, copy=False)
    np.testing.assert_array_equal(np.asarray(t, dtype=np.dtype("U6")), t.numpy().astype(np.dtype("U6")))
    assert t.__array__(dtype=torch.float64).dtype == np.float64
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        sd = np.asarray(t, dtype=np.dtypes.StringDType())
        assert isinstance(sd.dtype, np.dtypes.StringDType)


def test_dtensor_array_protocol_and_dtype_helpers():
    mesh = DeviceMesh("cpu", [0], _init_backend=False)
    local = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    dt = DTensor(local, device_mesh=mesh, placements=(Replicate(),))
    np.testing.assert_array_equal(np.asarray(dt), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert np.asarray(dt, dtype=np.float64).dtype == np.float64
    assert dt.__array__(dtype=torch.float64).dtype == np.float64
    assert np.asarray(dt, dtype=np.dtype("U6")).dtype == np.dtype("U6")
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        dt.__array__(copy=False)
    if int(np.__version__.split(".")[0]) >= 2:
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.asarray(dt, copy=False)
    grad_dt = DTensor(
        torch.tensor([1.0, 2.0], requires_grad=True),
        device_mesh=mesh,
        placements=(Replicate(),),
    )
    with pytest.raises(RuntimeError, match="requires grad"):
        np.asarray(grad_dt)
    z = dtensor_zeros(2, 3, device_mesh=mesh, placements=(Replicate(),), dtype=torch.float64)
    assert tuple(z.shape) == (2, 3)
    assert str(z.dtype) in ("float64", "torch.float64")
