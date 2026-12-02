"""Exercise the NumPy C-API with both the 1.x and 2.x runtime layouts.

Run this file once per NumPy version in separate environments. These cases
used to crash at CopyInto or silently copy zero bytes under NumPy 2.
"""

import inspect
import textwrap
import warnings

import numpy as np
import pytest
import jittor as jt

from _helpers.child_process import run_python_child


def test_numpy_array_and_ring_buffer_copy_preserve_values_and_dtypes():
    # A bad C-API slot can kill the interpreter. Keep that failure observable
    # to pytest, including Jittor's SIGCHLD handler, with the crash boundary.
    process = run_python_child(
        ["-c", textwrap.dedent("""
            import numpy as np
            import jittor as jt

            assert jt.flags.use_cuda == 0
            dtypes = (
                'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32',
                'uint32', 'int64', 'uint64', 'float16', 'float32',
                'float64', 'complex64', 'complex128',
            )
            for dtype in dtypes:
                source = np.arange(24).reshape(2, 3, 4).astype(dtype)
                if dtype.startswith('complex'):
                    source += 1j * source
                layouts = (
                    source, source[:, ::-1, ::2], np.asfortranarray(source),
                )
                for array in layouts:
                    # Explicit dtype bypasses Jittor's documented default
                    # auto_convert_64_to_32, so these check the ABI copy.
                    result = jt.array(array, dtype=str(array.dtype)).numpy()
                    assert result.dtype == array.dtype
                    np.testing.assert_array_equal(result, array)
                    ring = jt.RingBuffer(1 << 16)
                    ring.push(array)
                    restored = ring.pop()
                    assert restored.dtype == array.dtype
                    np.testing.assert_array_equal(restored, array)

            for source in (np.array(3.5), np.empty((2, 0, 3), np.float32)):
                result = jt.array(source, dtype=str(source.dtype)).numpy()
                assert result.shape == source.shape
                np.testing.assert_array_equal(result, source)
            print('NUMPY_ABI_PASSED', np.__version__)
        """)],
        env={"JT_BACKEND": "cpu", "JT_USE_CUDA": "0", "use_cuda": "0"},
        merge_stderr=True,
        crash_isolated=True,
    )
    assert process.returncode == 0, process.stdout
    assert "NUMPY_ABI_PASSED" in process.stdout


def test_native_shape_is_a_property_with_variable_rank():
    # The binding returns NanoVector, an integer sequence. Tuple[int, ...]
    # in the generated stub must not be mistaken for a runtime tuple promise.
    descriptor = inspect.getattr_static(jt.Var, "shape")
    assert hasattr(descriptor, "__get__")
    for dimensions in ((), (5,), (2, 3, 4), (1,) * 10):
        var = jt.zeros(dimensions)
        assert not callable(var.shape)
        assert tuple(var.shape) == dimensions
        assert all(type(size) is int for size in var.shape)


def test_unsupported_numpy_dtypes_reject_without_oob_read():
    # NumPy 2.0's StringDType has type_num == 2056 (>= NPY_END == 24).
    # get_type_str must bounds-check both the lookup and its error message,
    # and reject longdouble / clongdouble / datetime64 / timedelta64 / void cleanly.
    samples = [
        np.array([object()], dtype=object),
        np.array(["a", "bb"], dtype="U4"),
        np.array([b"a", b"bb"], dtype="S4"),
        np.array([(1, 2)], dtype=[("x", "i4"), ("y", "i4")]),
        np.array([b"\x01\x02"], dtype=np.void),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
        np.array([1, 2], dtype="timedelta64[s]"),
        np.array([1.25, 2.5], dtype=np.longdouble),
        np.array([1.0 + 2.0j], dtype=np.clongdouble),
    ]
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        samples.append(np.array(["a", "bb"], dtype=np.dtypes.StringDType()))
    target = jt.zeros((2,), dtype="float32")
    for sample in samples:
        with pytest.raises(RuntimeError, match="Numpy type not support"):
            jt.array(sample)
        with pytest.raises(RuntimeError, match="Numpy type not support"):
            target.data = sample

    # NumPy 2.0 raised NPY_MAXDIMS from 32 to 64; >32-D arrays must raise cleanly.
    max_dims = 64 if int(np.__version__.split(".")[0]) >= 2 else 32
    if max_dims > 32:
        for nd in (33, 48, 64):
            hi = np.zeros((1,) * nd, dtype=np.float32)
            with pytest.raises(RuntimeError, match="at most 32 dimensions"):
                jt.array(hi)


def test_all_14_dtypes_all_layouts_and_memmap(tmp_path):
    dtypes = (
        "bool", "int8", "uint8", "int16", "uint16", "int32",
        "uint32", "int64", "uint64", "float16", "float32",
        "float64", "complex64", "complex128",
    )

    class SubArray(np.ndarray):
        pass

    with jt.flag_scope(auto_convert_64_to_32=0):
        for dt in dtypes:
            base = np.arange(24).reshape(2, 3, 4).astype(dt)
            if dt.startswith("complex"):
                base = base + 1j * base
            ro = base.copy()
            ro.setflags(write=False)
            bc = np.broadcast_to(base[:1, :1, :], (2, 3, 4))
            mm_path = tmp_path / f"mm_{dt}.dat"
            mm = np.memmap(mm_path, dtype=dt, mode="w+", shape=(2, 3, 4))
            mm[:] = base
            mm.flush()

            layouts = (
                base,
                np.asfortranarray(base),
                base[:, ::2, :],
                base[:, ::-1, ::-2],
                bc,
                ro,
                base.view(SubArray),
                mm,
                np.array(base[0, 0, 0], dtype=dt),
                np.empty((0,), dtype=dt),
                np.empty((2, 0, 3), dtype=dt),
            )
            for arr in layouts:
                v = jt.array(arr)
                assert v.dtype == dt
                assert tuple(v.shape) == arr.shape
                np.testing.assert_array_equal(v.numpy(), np.asarray(arr))
            del mm


def test_big_endian_numpy_arrays_copy_and_ring_buffer_byte_swap():
    for dt in (">f2", ">f4", ">f8", ">i2", ">i4", ">i8", ">u2", ">u4", ">u8", ">c8", ">c16"):
        native_dt = np.dtype(dt).newbyteorder("=")
        src = np.arange(1, 7).astype(dt).reshape(2, 3)
        if dt.startswith(">c"):
            src = (np.arange(1, 7) + 1j * np.arange(2, 8)).astype(dt).reshape(2, 3)
        expected = src.astype(native_dt)
        with jt.flag_scope(auto_convert_64_to_32=0):
            got = jt.array(src)
            assert got.dtype == native_dt.name
            np.testing.assert_array_equal(got.numpy(), expected)
            # Non-contiguous big-endian view
            got_nc = jt.array(src[:, ::-1])
            np.testing.assert_array_equal(got_nc.numpy(), expected[:, ::-1])
            # ArrayArgs converter path (Var.data = ...)
            dst = jt.zeros((2, 3), dtype=native_dt.name)
            dst.data = src
            np.testing.assert_array_equal(dst.numpy(), expected)
        # RingBuffer path
        ring = jt.RingBuffer(1 << 16)
        ring.push(src)
        restored = ring.pop()
        assert restored.dtype == native_dt
        np.testing.assert_array_equal(restored, expected)
        # Zero-copy reuse must refuse non-native byteorder
        with pytest.raises(RuntimeError, match="is_c_style"):
            jt.reuse_np_array(src)

    # 0-d big-endian scalar arrays
    for dt, val in ((">f2", 2.5), (">f4", 3.25), (">f8", 6.125), (">i4", -42), (">u8", 2**63 + 3)):
        native_dt = np.dtype(dt).newbyteorder("=")
        src0 = np.array(val, dtype=dt)
        with jt.flag_scope(auto_convert_64_to_32=0):
            got0 = jt.array(src0)
            assert got0.shape == ()
            assert got0.dtype == native_dt.name
            np.testing.assert_array_equal(got0.numpy(), np.array(val, dtype=native_dt))


def test_reuse_np_array_aliasing_gc_lifetime_and_safety_refusals():
    import gc

    # Zero-copy aliasing + GC lifetime
    buf = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    with jt.flag_scope(use_cuda=0):
        v = jt.reuse_np_array(buf)
        buf[1] = 42.0
        np.testing.assert_array_equal(v.numpy(), np.array([1.0, 42.0, 3.0, 4.0], dtype=np.float32))
        del buf
        gc.collect()
        np.testing.assert_array_equal(v.numpy(), np.array([1.0, 42.0, 3.0, 4.0], dtype=np.float32))

    # Safe refusal on read-only, non-contiguous, 0-stride broadcast, and non-native byteorder
    ro = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises(RuntimeError, match="writeable"):
        jt.reuse_np_array(ro)
    # reuse_array=1 must safely fall back to copying a read-only array
    with jt.flag_scope(use_cuda=0, reuse_array=1):
        copied = jt.array(ro)
        np.testing.assert_array_equal(copied.numpy(), ro)

    bc = np.broadcast_to(np.array([1.0, 2.0], dtype=np.float32), (3, 2))
    with pytest.raises(RuntimeError, match="is_c_style"):
        jt.reuse_np_array(bc)
    with pytest.raises(RuntimeError, match="is_c_style"):
        jt.reuse_np_array(np.arange(6, dtype=np.float32)[::2])
    with pytest.raises(RuntimeError, match="is_c_style"):
        jt.reuse_np_array(np.arange(4, dtype=">f4"))


def test_numpy_scalars_indexing_binary_ops_and_ufuncs():
    x = jt.array([10.0, 20.0, 30.0], dtype="float32")
    for idx in (np.int8(1), np.int16(1), np.int32(1), np.int64(1), np.uint8(1), np.uint32(1), np.uint64(1)):
        assert x[idx].item() == 20.0
    np.testing.assert_array_equal(x[np.bool_(True)].numpy(), np.array([[10.0, 20.0, 30.0]], dtype=np.float32))
    assert tuple(x[np.bool_(False)].shape) == (0, 3)

    scalars = (
        np.bool_(True), np.int8(1), np.uint8(2), np.int16(3), np.uint16(4),
        np.int32(5), np.uint32(6), np.int64(7), np.uint64(8),
        np.float16(1.5), np.float32(1.5), np.float64(1.5),
        np.complex64(1.0 + 2.0j), np.complex128(1.0 + 2.0j),
    )
    for s in scalars:
        v = jt.array(s)
        assert v.shape == ()
        res = x + s
        np.testing.assert_allclose(res.numpy(), x.numpy() + s, rtol=1e-5, atol=1e-5)

    # NumPy ufunc interoperability via __array__
    np.testing.assert_allclose(np.sin(x), np.sin(x.numpy()), rtol=1e-6)
    np.testing.assert_allclose(np.add(x, 1.0), x.numpy() + 1.0, rtol=1e-6)


def test_bidirectional_dlpack_all_14_dtypes():
    dtypes = (
        "bool", "int8", "uint8", "int16", "uint16", "int32",
        "uint32", "int64", "uint64", "float16", "float32",
        "float64", "complex64", "complex128",
    )
    with jt.flag_scope(use_cuda=0):
        for dt in dtypes:
            arr = np.arange(6).astype(dt).reshape(2, 3)
            if dt.startswith("complex"):
                arr = arr + 1j * arr
            v = jt.from_dlpack(arr)
            assert v.dtype == dt
            back = np.from_dlpack(v)
            assert back.dtype == arr.dtype
            np.testing.assert_array_equal(back, arr)

    if jt.has_cuda:
        with jt.flag_scope(use_cuda=1):
            for dt in dtypes:
                arr = np.arange(6).astype(dt).reshape(2, 3)
                if dt.startswith("complex"):
                    arr = arr + 1j * arr
                v = jt.array(arr, dtype=dt)
                cap = jt.to_dlpack(v)
                v2 = jt.from_dlpack(cap)
                assert v2.dtype == dt
                np.testing.assert_array_equal(v2.numpy(), arr)


def test_numpy_bool_scalar_and_ndarray_subclass():
    for val in (True, False):
        s = np.bool_(val)
        v = jt.array(s)
        assert v.dtype == "bool" and v.shape == () and v.item() is val
        dst = jt.array([not val], dtype="bool")
        dst.data = s
        assert dst.item() is val
    eq = jt.array([True, False]) == np.bool_(True)
    np.testing.assert_array_equal(eq.numpy(), np.array([True, False]))

    class SubArray(np.ndarray):
        pass

    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    sub = base.view(SubArray)
    np.testing.assert_array_equal(jt.array(sub).numpy(), base)
    np.testing.assert_array_equal(jt.array(sub[:, ::-1]).numpy(), base[:, ::-1])
    dst = jt.zeros((2, 3), dtype="float32")
    dst.data = sub
    np.testing.assert_array_equal(dst.numpy(), base)
    sub_be = base.astype(">f4").view(SubArray)
    np.testing.assert_array_equal(jt.array(sub_be).numpy(), base)
    dst.data = sub_be
    np.testing.assert_array_equal(dst.numpy(), base)


def test_var_array_protocol_copy_and_native_numpy_dtypes():
    v = jt.array([1.0, 2.0, 3.0], dtype="float32")
    with pytest.raises(ValueError, match="Unable to avoid copy"):
        v.__array__(copy=False)
    if int(np.__version__.split(".")[0]) >= 2:
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.asarray(v, copy=False)
        with pytest.raises(ValueError, match="Unable to avoid copy"):
            np.array(v, copy=False)
        arr_copy = np.asarray(v, copy=True)
        np.testing.assert_array_equal(arr_copy, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # Native NumPy dtype objects must not be mangled through _jittor_dtype_name.
    u8 = np.asarray(v, dtype=np.dtype("U8"))
    assert u8.dtype == np.dtype("U8")
    np.testing.assert_array_equal(u8, v.numpy().astype(np.dtype("U8")))
    be = np.asarray(v, dtype=np.dtype(">f4"))
    assert be.dtype == np.dtype(">f4")
    np.testing.assert_array_equal(be, v.numpy().astype(np.dtype(">f4")))
    f64 = np.asarray(v, dtype=np.float64)
    assert f64.dtype == np.float64
    jt_f64 = v.__array__(dtype=jt.float64)
    assert jt_f64.dtype == np.float64
    ns_f64 = v.__array__(dtype=jt.NanoString("float64"))
    assert ns_f64.dtype == np.float64
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        sd = np.asarray(v, dtype=np.dtypes.StringDType())
        assert isinstance(sd.dtype, np.dtypes.StringDType)
        np.testing.assert_array_equal(sd, v.numpy().astype(np.dtypes.StringDType()))


def test_einsum_and_linalg_emit_no_numpy_core_deprecation_warning():
    a = jt.array([[2.0, 1.0], [1.0, 3.0]], dtype="float32")
    b = jt.array([[5.0, 6.0], [7.0, 8.0]], dtype="float32")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        out = jt.einsum("ij,jk->ik", a, b)
        _ = jt.array(np.array([1.0, 2.0], dtype=np.float32))
        _ = np.asarray(out)
        _ = jt.linalg.norm(a).numpy()
        _ = jt.linalg.solve(a, b).numpy()
    np.testing.assert_allclose(out.numpy(), a.numpy() @ b.numpy())
    numpy_core_warnings = [
        str(w.message) for w in caught
        if issubclass(w.category, DeprecationWarning) and "numpy.core" in str(w.message)
    ]
    assert numpy_core_warnings == []


def test_jt_array_nep50_integer_wrapping():
    cases = (
        ("uint8", [-1, 256, 511], [255, 0, 255]),
        ("int8", [128, 200, -129], [-128, -56, 127]),
        ("uint16", [-1, 65536], [65535, 0]),
        ("int16", [32768, -32769], [-32768, 32767]),
        ("uint32", [-1, 2**32], [2**32 - 1, 0]),
        ("int32", [2**31, -2**31 - 1], [-2**31, 2**31 - 1]),
        ("uint64", [-1, 2**63, 2**64 - 1], [2**64 - 1, 2**63, 2**64 - 1]),
    )
    for dt, inp, exp in cases:
        np.testing.assert_array_equal(jt.array(inp, dtype=dt).numpy(), np.array(exp, dtype=dt))
    with pytest.raises(OverflowError):
        jt.array([2**63], dtype="int64")
    with pytest.raises(OverflowError):
        jt.array([2**64], dtype="uint64")
    np.testing.assert_array_equal(
        jt.array([range(-1, 0), [2**63]], dtype="uint64").numpy(),
        np.array([[2**64 - 1], [2**63]], dtype=np.uint64),
    )
    np.testing.assert_array_equal(
        jt.array((range(-2, 0), (2**63, 2**64 - 1)), dtype="uint64").numpy(),
        np.array([[2**64 - 2, 2**64 - 1], [2**63, 2**64 - 1]], dtype=np.uint64),
    )
    np.testing.assert_array_equal(
        jt.array([range(-1, 0), [256]], dtype="uint8").numpy(),
        np.array([[255], [0]], dtype=np.uint8),
    )
    with pytest.raises(OverflowError):
        jt.array([range(-1, 0), [2**64]], dtype="uint64")


def test_numpy_complex128_scalar_preserves_precision_when_auto_convert_disabled():
    z = np.complex128(1.0 + 2**-40 + 2j)
    with jt.flag_scope(auto_convert_64_to_32=0):
        as_scalar = jt.array(z)
        as_ndarray = jt.array(np.asarray(z))
        assert str(as_scalar.dtype) == "complex128"
        assert str(as_ndarray.dtype) == "complex128"
        assert as_scalar.shape == ()
        assert as_scalar.item() == as_ndarray.item() == complex(z)


def test_numpy_auto_convert_64_to_32_consistent_across_layouts_and_byteorder():
    with jt.flag_scope(auto_convert_64_to_32=1):
        for src_dt, want_dt, be_dt in (
            (np.float64, "float32", ">f8"),
            (np.int64, "int32", ">i8"),
            (np.uint64, "int32", ">u8"),
        ):
            base = np.arange(12, dtype=src_dt).reshape(3, 4)
            variants = (
                base,
                base[:, ::2],
                base[::-1, ::-2],
                np.asfortranarray(base),
                np.broadcast_to(base[:1, :], (3, 4)),
                base.astype(be_dt),
            )
            for arr in variants:
                v = jt.array(arr)
                assert str(v.dtype) == want_dt, (src_dt, arr.dtype, arr.strides, v.dtype)
                np.testing.assert_array_equal(v.numpy(), arr.astype(want_dt))
        # Complex dtypes must not be narrowed by auto_convert_64_to_32 regardless of layout.
        for c_dt, c_name in ((np.complex64, "complex64"), (np.complex128, "complex128")):
            c_arr = (np.arange(6, dtype=np.float64) + 1j).astype(c_dt)
            assert str(jt.array(c_arr[::2]).dtype) == c_name
