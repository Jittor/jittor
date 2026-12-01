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
    # get_type_str must bounds-check both the lookup and its error message.
    samples = [
        np.array([object()], dtype=object),
        np.array(["a", "bb"], dtype="U4"),
        np.array([b"a", b"bb"], dtype="S4"),
        np.array([(1, 2)], dtype=[("x", "i4"), ("y", "i4")]),
    ]
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        samples.append(np.array(["a", "bb"], dtype=np.dtypes.StringDType()))
    target = jt.zeros((2,), dtype="float32")
    for sample in samples:
        with pytest.raises(RuntimeError, match="Numpy type not support"):
            jt.array(sample)
        with pytest.raises(RuntimeError, match="Numpy type not support"):
            target.data = sample


def test_big_endian_numpy_arrays_copy_and_ring_buffer_byte_swap():
    for dt in (">i2", ">i4", ">u4", ">i8", ">f4", ">f8", ">c8"):
        native_dt = np.dtype(dt).newbyteorder("=")
        src = np.arange(1, 7).astype(dt).reshape(2, 3)
        if dt == ">c8":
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

    # 0-d big-endian scalar array
    src0 = np.array(3.25, dtype=">f4")
    got0 = jt.array(src0)
    assert got0.shape == ()
    np.testing.assert_allclose(got0.numpy(), np.array(3.25, dtype=np.float32))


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


def test_einsum_emits_no_numpy_core_deprecation_warning():
    a = jt.array([[1.0, 2.0], [3.0, 4.0]])
    b = jt.array([[5.0, 6.0], [7.0, 8.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        out = jt.einsum("ij,jk->ik", a, b)
    np.testing.assert_allclose(out.numpy(), a.numpy() @ b.numpy())
    numpy_core_warnings = [
        str(w.message) for w in caught
        if issubclass(w.category, DeprecationWarning) and "numpy.core" in str(w.message)
    ]
    assert numpy_core_warnings == []


def test_jt_array_nep50_integer_wrapping():
    np.testing.assert_array_equal(jt.array([-1], dtype="uint8").numpy(), np.array([255], dtype=np.uint8))
    np.testing.assert_array_equal(jt.array([256], dtype="uint8").numpy(), np.array([0], dtype=np.uint8))
    np.testing.assert_array_equal(jt.array([200], dtype="int8").numpy(), np.array([-56], dtype=np.int8))
    np.testing.assert_array_equal(jt.array([2**63], dtype="uint64").numpy(), np.array([2**63], dtype=np.uint64))
    np.testing.assert_array_equal(jt.array([-1], dtype="uint64").numpy(), np.array([2**64 - 1], dtype=np.uint64))
    with pytest.raises(OverflowError):
        jt.array([2**63], dtype="int64")
