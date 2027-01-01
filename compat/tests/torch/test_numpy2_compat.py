"""NumPy 2.0+ compatibility regressions for the Torch and FSDP2 compat layers."""
import pickle
import warnings

import numpy as np
import pytest
import torch
import jittor as jt
from jittor.compat.fsdp2.dtensor import DTensor, DeviceMesh, Replicate, zeros as dtensor_zeros


def test_torch_tensor_nep50_integer_wrapping():
    cases = (
        ("uint8", [-1, 256, 511], [255, 0, 255]),
        ("int8", [128, 200, -129], [-128, -56, 127]),
        ("uint16", [-1, 65536], [65535, 0]),
        ("int16", [32768, -32769], [-32768, 32767]),
        ("uint32", [-1, 2**32], [2**32 - 1, 0]),
        ("int32", [2**31, -2**31 - 1], [-2**31, 2**31 - 1]),
        ("uint64", [-1, 2**63, 2**64 - 1], [2**64 - 1, 2**63, 2**64 - 1]),
    )
    for dt_name, inp, exp in cases:
        tdt = getattr(torch, dt_name)
        assert torch.tensor(inp, dtype=tdt).tolist() == exp
    assert torch.tensor(np.int64(-1), dtype=torch.uint8).item() == 255
    assert torch.tensor(200, dtype=torch.int8).item() == -56
    with pytest.raises(OverflowError):
        torch.tensor([2**63], dtype=torch.int64)
    with pytest.raises(OverflowError):
        torch.tensor([2**64], dtype=torch.uint64)


def test_uint64_preserved_across_tensor_and_from_numpy():
    values = np.array([0, 1, 2**63 + 5, 2**64 - 1], dtype=np.uint64)
    t = torch.tensor(values)
    assert t.dtype == torch.uint64
    np.testing.assert_array_equal(t.numpy(), values)

    t_contig = torch.from_numpy(values)
    assert t_contig.dtype == torch.uint64
    np.testing.assert_array_equal(t_contig.numpy(), values)

    t_noncontig = torch.from_numpy(values[::2])
    assert t_noncontig.dtype == torch.uint64
    np.testing.assert_array_equal(t_noncontig.numpy(), values[::2])
    with pytest.raises(ValueError, match="negative"):
        torch.from_numpy(values[::-1])

    t_scalar = torch.tensor(np.uint64(2**63 + 9))
    assert t_scalar.dtype == torch.uint64
    assert t_scalar.item() == 2**63 + 9


def test_torch_einsum_fft_and_array_emit_no_numpy_core_deprecation_warning():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    mesh = DeviceMesh("cpu", [0], _init_backend=False)
    dt = DTensor(a, device_mesh=mesh, placements=(Replicate(),))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        out = torch.einsum("ij,jk->ik", a, b)
        _ = torch.tensor(np.array([1.0, 2.0], dtype=np.float32))
        _ = torch.from_numpy(np.array([1.0, 2.0], dtype=np.float32))
        _ = np.asarray(out)
        _ = np.asarray(dt)
        _ = torch.fft.fft(torch.tensor([1.0, 2.0, 3.0, 4.0])).numpy()
    np.testing.assert_allclose(out.numpy(), a.numpy() @ b.numpy())
    numpy_core_warnings = [
        str(w.message) for w in caught
        if issubclass(w.category, DeprecationWarning) and "numpy.core" in str(w.message)
    ]
    assert numpy_core_warnings == []


def test_torch_tensor_array_protocol_copy_and_dtypes():
    t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    with pytest.raises(TypeError, match="unexpected keyword argument 'copy'"):
        t.__array__(copy=False)
    if int(np.__version__.split(".")[0]) >= 2:
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.asarray(t, copy=False)
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.array(t, copy=False)
        np.testing.assert_array_equal(np.array(t, copy=True), np.array([1.0, 2.0, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(np.array(t, copy=None), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(t, dtype=np.dtype("U6")), t.numpy().astype(np.dtype("U6")))
    np.testing.assert_array_equal(np.asarray(t, dtype=np.dtype(">f4")), t.numpy().astype(np.dtype(">f4")))
    assert t.__array__(dtype=torch.float64).dtype == np.float64
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        sd = np.asarray(t, dtype=np.dtypes.StringDType())
        assert isinstance(sd.dtype, np.dtypes.StringDType)
    # requires_grad=True refusal on torch.Tensor.__array__
    tg = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="requires grad"):
        np.asarray(tg)
    # ufunc interop on detached tensor
    np.testing.assert_allclose(np.sin(t), np.sin(t.numpy()), rtol=1e-6)
    np.testing.assert_allclose(np.add(t, 2.0), t.numpy() + 2.0, rtol=1e-6)


def test_torch_all_14_dtypes_layouts_and_big_endian(tmp_path):
    dtypes = (
        "bool", "int8", "uint8", "int16", "uint16", "int32",
        "uint32", "int64", "uint64", "float16", "float32",
        "float64", "complex64", "complex128",
    )

    class SubArray(np.ndarray):
        pass

    for dt in dtypes:
        base = np.arange(12).reshape(2, 2, 3).astype(dt)
        if dt.startswith("complex"):
            base = base + 1j * base
        ro = base.copy()
        ro.setflags(write=False)
        bc = np.broadcast_to(base[:1, :1, :], (2, 2, 3))
        mm = np.memmap(tmp_path / f"tmm_{dt}.dat", dtype=dt, mode="w+", shape=(2, 2, 3))
        mm[:] = base
        mm.flush()
        for arr in (
            base,
            np.asfortranarray(base),
            base[:, :, ::2],
            bc,
            ro,
            base.view(SubArray),
            mm,
            np.array(base[0, 0, 0], dtype=dt),
            np.empty((0,), dtype=dt),
            np.empty((2, 0, 3), dtype=dt),
        ):
            t = torch.tensor(arr)
            assert t.dtype == getattr(torch, dt)
            assert tuple(t.shape) == arr.shape
            np.testing.assert_array_equal(t.numpy(), np.asarray(arr))
            t_as = torch.as_tensor(arr)
            assert t_as.dtype == getattr(torch, dt)
            np.testing.assert_array_equal(t_as.numpy(), np.asarray(arr))
            t_fn = torch.from_numpy(arr)
            assert t_fn.dtype == getattr(torch, dt)
            np.testing.assert_array_equal(t_fn.numpy(), np.asarray(arr))
        sc = base[0, 0, 0]
        assert torch.tensor(sc).dtype == getattr(torch, dt)
        assert torch.as_tensor(sc).dtype == getattr(torch, dt)
        with pytest.raises(TypeError, match="expected np.ndarray"):
            torch.from_numpy(sc)
        neg_arr = base[:, ::-1, ::2]
        for fn in (torch.tensor, torch.as_tensor, torch.from_numpy):
            with pytest.raises(ValueError, match="negative"):
                fn(neg_arr)
        del mm

    for dt in (">f2", ">f4", ">f8", ">i2", ">i4", ">i8", ">u2", ">u4", ">u8", ">c8", ">c16"):
        src = np.arange(1, 7).astype(dt).reshape(2, 3)
        if dt.startswith(">c"):
            src = (np.arange(1, 7) + 1j * np.arange(2, 8)).astype(dt).reshape(2, 3)
        for fn in (torch.tensor, torch.as_tensor, torch.from_numpy):
            with pytest.raises(ValueError, match="byte order"):
                fn(src)


def test_torch_numpy_scalars_fill_indexing_and_binary_ops():
    scalars = (
        np.bool_(True), np.int8(-5), np.uint8(200), np.int16(-1000), np.uint16(40000),
        np.int32(-100000), np.uint32(3000000000), np.int64(-10**12), np.uint64(2**63 + 7),
        np.float16(1.5), np.float32(2.25), np.float64(3.125),
        np.complex64(1.0 + 2.0j), np.complex128(3.0 - 4.0j),
    )
    for s in scalars:
        t1 = torch.tensor(s)
        t2 = torch.as_tensor(s)
        assert t1.dtype == getattr(torch, np.dtype(type(s)).name)
        assert t2.dtype == t1.dtype
        assert t1.shape == ()

    # torch.full and Var.fill_ with NumPy scalars
    for s in (np.bool_(True), np.int8(-5), np.int32(7), np.float16(1.5), np.float32(2.25), np.float64(3.125)):
        tdt = getattr(torch, np.dtype(type(s)).name)
        tf = torch.full((2, 2), s, dtype=tdt)
        assert tf.dtype == tdt
        np.testing.assert_array_equal(tf.numpy(), np.full((2, 2), s, dtype=np.dtype(type(s))))
        z = torch.zeros((2, 2), dtype=tdt)
        z.fill_(s)
        np.testing.assert_array_equal(z.numpy(), np.full((2, 2), s, dtype=np.dtype(type(s))))

    # Indexing with NumPy int and bool scalars (and 0-d bool/int arrays)
    x = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)
    for idx in (np.int8(1), np.int32(1), np.int64(1), np.uint8(1), np.uint64(1), np.array(1, dtype=np.int32)):
        assert x[idx].item() == 20.0
    np.testing.assert_array_equal(x[np.bool_(True)].numpy(), np.array([[10.0, 20.0, 30.0]], dtype=np.float32))
    assert tuple(x[np.bool_(False)].shape) == (0, 3)
    np.testing.assert_array_equal(x[np.array(True)].numpy(), np.array([[10.0, 20.0, 30.0]], dtype=np.float32))
    assert tuple(x[np.array(False)].shape) == (0, 3)

    # Binary ops with NumPy scalars
    for s in (np.bool_(True), np.int8(1), np.int32(2), np.uint64(5), np.float16(1.5), np.float32(1.5), np.float64(1.5), np.complex64(1 + 2j)):
        np.testing.assert_allclose((x + s).numpy(), x.numpy() + s, rtol=1e-5, atol=1e-5)


def test_torch_serialization_weights_only_with_numpy2_objects(tmp_path):
    p = tmp_path / "np2_payload.pt"
    payload = {
        "arr_f32": np.array([1.0, 2.5], dtype=np.float32),
        "arr_u64": np.array([0, 2**63 + 5, 2**64 - 1], dtype=np.uint64),
        "arr_c128": np.array([1.0 + 2.0j], dtype=np.complex128),
        "dtype_f64": np.dtype("float64"),
        "scalar_bool": np.bool_(True),
        "scalar_i64": np.int64(-42),
        "scalar_u64": np.uint64(2**63 + 9),
        "scalar_f16": np.float16(1.5),
        "tensor": torch.tensor([3.0, 4.0], dtype=torch.float32),
    }
    if hasattr(np, "dtypes"):
        payload["dtype_cls_f32"] = np.dtypes.Float32DType
        payload["dtype_cls_i64"] = np.dtypes.Int64DType
        payload["dtype_cls_u64"] = np.dtypes.UInt64DType
        if hasattr(np.dtypes, "StringDType"):
            payload["dtype_cls_str"] = np.dtypes.StringDType

    torch.save(payload, str(p))
    for weights_only in (True, False):
        loaded = torch.load(str(p), weights_only=weights_only)
        np.testing.assert_array_equal(loaded["arr_f32"], payload["arr_f32"])
        np.testing.assert_array_equal(loaded["arr_u64"], payload["arr_u64"])
        np.testing.assert_array_equal(loaded["arr_c128"], payload["arr_c128"])
        assert loaded["dtype_f64"] == np.dtype("float64")
        assert loaded["scalar_bool"] == np.bool_(True)
        assert loaded["scalar_i64"] == np.int64(-42)
        assert loaded["scalar_u64"] == np.uint64(2**63 + 9)
        assert loaded["scalar_f16"] == np.float16(1.5)
        np.testing.assert_array_equal(loaded["tensor"].numpy(), np.array([3.0, 4.0], dtype=np.float32))
        if hasattr(np, "dtypes"):
            assert loaded["dtype_cls_f32"] is np.dtypes.Float32DType
            assert loaded["dtype_cls_i64"] is np.dtypes.Int64DType
            assert loaded["dtype_cls_u64"] is np.dtypes.UInt64DType
            if hasattr(np.dtypes, "StringDType"):
                assert loaded["dtype_cls_str"] is np.dtypes.StringDType

    # ObjectDType must stay refused under weights_only=True
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "ObjectDType"):
        p_obj = tmp_path / "np2_obj_dtype.pt"
        torch.save({"obj_cls": np.dtypes.ObjectDType}, str(p_obj))
        with pytest.raises(pickle.UnpicklingError):
            torch.load(str(p_obj), weights_only=True)


def test_torch_unsupported_numpy2_dtypes_and_high_rank_reject():
    bad = [
        np.array([object()], dtype=object),
        np.array(["a", "b"], dtype="U4"),
        np.array([b"a", b"b"], dtype="S4"),
        np.array([b"\x01\x02"], dtype=np.void),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
        np.array([1, 2], dtype="timedelta64[s]"),
        np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f4")]),
        np.array([1.25, 2.5], dtype=np.longdouble),
        np.array([1.0 + 2.0j], dtype=np.clongdouble),
    ]
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        bad.append(np.array(["a", "b"], dtype=np.dtypes.StringDType()))
    for sample in bad:
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            torch.tensor(sample)
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            torch.from_numpy(sample)
    if int(np.__version__.split(".")[0]) >= 2:
        hi = np.zeros((1,) * 40, dtype=np.float32)
        with pytest.raises(RuntimeError, match="at most 32 dimensions"):
            torch.tensor(hi)


def test_torch_cuda_numpy2_roundtrip_and_serialization(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dtypes = (
        "bool", "int8", "uint8", "int16", "uint16", "int32",
        "uint32", "int64", "uint64", "float16", "float32",
        "float64", "complex64", "complex128",
    )
    for dt in dtypes:
        arr = np.arange(6).astype(dt).reshape(2, 3)
        if dt.startswith("complex"):
            arr = arr + 1j * arr
        t = torch.tensor(arr, device="cuda")
        assert t.is_cuda and t.dtype == getattr(torch, dt)
        np.testing.assert_array_equal(t.cpu().numpy(), arr)
        t_fn = torch.from_numpy(arr).to("cuda")
        assert t_fn.is_cuda and t_fn.dtype == getattr(torch, dt)
        np.testing.assert_array_equal(t_fn.cpu().numpy(), arr)
        with pytest.raises(TypeError):
            torch.from_numpy(arr, device="cuda")
    # CUDA tensor + NumPy 2.0 objects save/load
    p = tmp_path / "cuda_np2.pt"
    cuda_t = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
    torch.save({"t": cuda_t, "u64": np.array([2**63 + 1], dtype=np.uint64)}, str(p))
    loaded = torch.load(str(p), weights_only=True)
    np.testing.assert_array_equal(loaded["t"].cpu().numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(loaded["u64"], np.array([2**63 + 1], dtype=np.uint64))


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
