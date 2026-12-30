"""Contract and cross-backend algorithmic tests for native ROCm unique (#18272)."""
import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor._runtime import dispatch
from jittor.backends.rocm import kernels as rocm_kernels
from jittor.backends.rocm.kernels import unique as rocm_unique

ROOT = Path(__file__).resolve().parents[4]


def test_rocm_unique_registration_and_zero_cub_headers():
    """ROCm registers tensor.unique for all supported dtypes without CUB/Thrust headers."""
    specs = [spec for spec in rocm_kernels._KERNEL_SPECS if spec[0] == "tensor.unique"]
    assert len(specs) == 1
    op_name, impl, supports, dtypes, priority = specs[0]
    assert op_name == "tensor.unique"
    assert impl == ("unique", "unique")
    assert supports is None
    assert priority == 100
    expected_dtypes = {
        "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
        "int64", "uint64", "float16", "bfloat16", "float32", "float64",
    }
    assert expected_dtypes.issubset(set(dtypes))

    src = (ROOT / "backends" / "rocm" / "kernels" / "unique.py").read_text(encoding="utf-8")
    for forbidden in ("cub/cub.cuh", "thrust/", "cuda_runtime.h", "cub::", "thrust::"):
        assert forbidden not in src

    tree = ast.parse(src)
    code_callers = set()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "code"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "jt"
                ):
                    raise AssertionError("Unexpected top-level jt.code() call in ROCm unique.py")
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "code"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "jt"
            ):
                code_callers.add(node.name)
                kw = {k.arg: k.value for k in sub.keywords if k.arg is not None}
                assert isinstance(kw.get("cpu_header"), ast.Name) and kw["cpu_header"].id == "_F64_BITS_NEQ_HEADER"
                assert isinstance(kw.get("cuda_header"), ast.Name) and kw["cuda_header"].id == "_F64_BITS_NEQ_CUDA_HEADER"
    assert code_callers == {"_f64_keep_1d", "_f64_keep_rows"}


def test_rocm_dispatch_bypasses_cuda_cub_sorting_path():
    """Under ROCm backend dispatch, jt.unique never reaches _cuda_tensor_ops / misc.unique_code."""
    import jittor.ops.sorting as sorting_mod

    calls = []

    def _fake_try_dispatch(op_name, *args, **kwargs):
        if op_name == "tensor.unique":
            calls.append((args[0].shape, str(args[0].dtype), args[1:]))
            return rocm_unique.unique(*args, **kwargs)
        return None

    def _forbid_select_kernel(name, *args, **kwargs):
        raise AssertionError(f"ROCm unique must not fall through to {name}")

    with jt.flag_scope(use_cuda=0, backend_fallback="error"):
        with patch.object(sorting_mod, "_BACKEND_UNIQUE", return_value=None), \
             patch.object(sorting_mod, "try_dispatch", side_effect=_fake_try_dispatch), \
             patch.object(sorting_mod, "select_kernel", side_effect=_forbid_select_kernel):
            x = jt.array(np.array([3, 1, 3, 2], dtype=np.int64), dtype="int64")
            vals, inv, cnt = jt.unique(x, sorted=True, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(vals.numpy(), np.array([1, 2, 3], dtype=np.int64))
            np.testing.assert_array_equal(inv.numpy(), np.array([2, 0, 2, 1], dtype=np.int32))
            np.testing.assert_array_equal(cnt.numpy(), np.array([1, 1, 2], dtype=np.int32))

            m = jt.array(np.array([[1, 2], [0, 9], [1, 1], [1, 2]], dtype=np.int64), dtype="int64")
            vals_d, inv_d, cnt_d = jt.unique(m, return_inverse=True, return_counts=True, dim=0)
            np.testing.assert_array_equal(vals_d.numpy(), np.array([[0, 9], [1, 1], [1, 2]], dtype=np.int64))
            np.testing.assert_array_equal(inv_d.numpy(), np.array([2, 0, 1, 2], dtype=np.int32))
            np.testing.assert_array_equal(cnt_d.numpy(), np.array([1, 1, 2], dtype=np.int32))

            empty = jt.array(np.array([], dtype=np.int64), dtype="int64")
            ev, ei, ec = jt.unique(empty, return_inverse=True, return_counts=True)
            assert ev.shape == (0,) and ei.shape == (0,) and ec.shape == (0,)

    assert len(calls) == 3


def _run_unique_matrix(use_cuda):
    expected_loc = "device" if use_cuda else "cpu"
    with jt.flag_scope(use_cuda=use_cuda, backend_fallback="error"):
        # 1. Exact #18272 reproducer + all 4 return_inverse/return_counts combinations
        raw = np.array([3, 1, 3, 2], dtype=np.int64)
        x = jt.array(raw, dtype="int64")
        with patch.object(jt.Var, "item", side_effect=AssertionError("unique must not call .item()")):
            r0 = rocm_unique.unique(x)
            r1 = rocm_unique.unique(x, return_inverse=True)
            r2 = rocm_unique.unique(x, return_counts=True)
            r3 = rocm_unique.unique(x, return_inverse=True, return_counts=True)
        for out in (r0, *r1, *r2, *r3):
            out.sync()
            assert out.location() == expected_loc
        np.testing.assert_array_equal(r0.numpy(), [1, 2, 3])
        np.testing.assert_array_equal(r1[0].numpy(), [1, 2, 3])
        np.testing.assert_array_equal(r1[1].numpy(), [2, 0, 2, 1])
        np.testing.assert_array_equal(r2[0].numpy(), [1, 2, 3])
        np.testing.assert_array_equal(r2[1].numpy(), [1, 1, 2])
        np.testing.assert_array_equal(r3[0].numpy(), [1, 2, 3])
        np.testing.assert_array_equal(r3[1].numpy(), [2, 0, 2, 1])
        np.testing.assert_array_equal(r3[2].numpy(), [1, 1, 2])
        assert str(r3[1].dtype) == "int32" and str(r3[2].dtype) == "int32"

        # 2. All 13 dtypes (including colliding floats, wide int64, and adversarial uint64)
        dtype_cases = [
            ("bool", np.array([True, False, True, False], dtype=np.bool_)),
            ("int8", np.array([3, -128, 127, -128, 3, 0], dtype=np.int8)),
            ("uint8", np.array([255, 0, 128, 0, 255], dtype=np.uint8)),
            ("int16", np.array([32767, -32768, 0, 32767, -1], dtype=np.int16)),
            ("uint16", np.array([65535, 0, 32768, 65535], dtype=np.uint16)),
            ("int32", np.array([3, -2147483648, 2147483647, 3, 0], dtype=np.int32)),
            ("uint32", np.array([0, 2**31, 2**32 - 1, 2**31, 1], dtype=np.uint32)),
            ("int64", np.array([2**32 + 7, 7, -(2**40), 2**32 + 7, 7], dtype=np.int64)),
            ("uint64", np.array([0, 2**31, 2**32 - 1, 2**32, 2**63 - 1, 2**63, 2**64 - 1, 0], dtype=np.uint64)),
            ("float16", np.array([1.5, 1.25, -1.5, 1.5, 0.0, -0.0], dtype=np.float16)),
            ("float32", np.array([1.5, 1.2, 1.5, -1.2, -1.5, 1.2, -0.0, 0.0], dtype=np.float32)),
            ("float64", np.array([1.5, 1.2, 1.5, -1.2, -1.5, 1.2, -0.0, 0.0], dtype=np.float64)),
        ]
        for dt, arr in dtype_cases:
            t = jt.array(arr, dtype=dt)
            assert str(t.dtype) == dt
            v, inv, cnt = rocm_unique.unique(t, True, True, True)
            for out in (v, inv, cnt):
                out.sync()
                assert out.location() == expected_loc
            want_v, want_inv, want_cnt = np.unique(arr, return_inverse=True, return_counts=True)
            assert str(v.dtype) == dt
            np.testing.assert_array_equal(v.numpy(), want_v)
            np.testing.assert_array_equal(inv.numpy(), want_inv)
            np.testing.assert_array_equal(cnt.numpy(), want_cnt)

        # bfloat16 check (NumPy lacks native bfloat16)
        bf_in = jt.array(np.array([2.0, -1.0, 2.0, 0.5, -0.0, 0.0], dtype=np.float32)).cast("bfloat16")
        bv, binv, bcnt = rocm_unique.unique(bf_in, True, True, True)
        for out in (bv, binv, bcnt):
            out.sync()
            assert out.location() == expected_loc
        assert str(bv.dtype) == "bfloat16"
        np.testing.assert_array_equal(bv.float32().numpy(), np.array([-1.0, 0.0, 0.5, 2.0], dtype=np.float32))
        np.testing.assert_array_equal(binv.numpy(), np.array([3, 0, 3, 2, 1, 1], dtype=np.int32))
        np.testing.assert_array_equal(bcnt.numpy(), np.array([1, 2, 1, 2], dtype=np.int32))

        # 3. 2-D and 3-D dim-wise unique (including rank-3 dim=2 / dim=-1 moveaxis order!)
        m2 = np.array([[1, 2], [0, 9], [1, 1], [1, 2]], dtype=np.int64)
        for dim in (0, 1, -1, -2):
            tm = jt.array(m2, dtype="int64")
            v, inv, cnt = rocm_unique.unique(tm, True, True, True, dim=dim)
            for out in (v, inv, cnt):
                out.sync()
                assert out.location() == expected_loc
            want_v, want_inv, want_cnt = np.unique(m2, axis=dim, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(v.numpy(), want_v)
            np.testing.assert_array_equal(inv.numpy(), want_inv)
            np.testing.assert_array_equal(cnt.numpy(), want_cnt)

        # Rank-3 tensor where moveaxis(2, 0) differs from transpose(2, 0) lexicographic order
        # Shape (2, 2, 3), dim=2:
        # slice 0: [[1, 0], [0, 2]] -> flat [1, 0, 0, 2]
        # slice 1: [[0, 9], [1, 0]] -> flat [0, 9, 1, 0]
        # slice 2: [[1, 0], [0, 1]] -> flat [1, 0, 0, 1]
        # moveaxis order: slice 1 < slice 2 < slice 0 (matches np.unique(..., axis=2) & torch.unique(..., dim=2))
        t3 = np.stack([
            np.array([[1, 0], [0, 2]], dtype=np.int32),
            np.array([[0, 9], [1, 0]], dtype=np.int32),
            np.array([[1, 0], [0, 1]], dtype=np.int32),
            np.array([[0, 9], [1, 0]], dtype=np.int32),
        ], axis=2)
        for dim in (2, -1):
            v3, inv3, cnt3 = rocm_unique.unique(jt.array(t3, dtype="int32"), True, True, True, dim=dim)
            want_v3, want_inv3, want_cnt3 = np.unique(t3, axis=2, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(v3.numpy(), want_v3)
            np.testing.assert_array_equal(inv3.numpy(), want_inv3)
            np.testing.assert_array_equal(cnt3.numpy(), want_cnt3)

        # 4. Empty, singleton, and 0-D scalar cases matching PyTorch
        s0 = jt.array(np.array(42, dtype=np.int64), dtype="int64")
        v, inv, cnt = rocm_unique.unique(s0, True, True, True)
        assert v.shape == (1,) and inv.shape == () and cnt.shape == (1,)
        np.testing.assert_array_equal(v.numpy(), [42])
        assert int(inv.numpy()) == 0 and int(cnt.numpy()[0]) == 1
        with pytest.raises(IndexError):
            rocm_unique.unique(s0, dim=0)
        with pytest.raises(IndexError):
            rocm_unique.unique(s0, dim=-1)

        for shape, dim, exp_v, exp_i, exp_c in (
            ((0,), None, (0,), (0,), (0,)),
            ((2, 0, 3), None, (0,), (2, 0, 3), (0,)),
            ((0, 3), 0, (0, 3), (0,), (0,)),
            ((3, 0), 1, (3, 0), (0,), (0,)),
            ((1, 3), 0, (1, 3), (1,), (1,)),
        ):
            t = jt.empty(shape, dtype="int64")
            v, inv, cnt = rocm_unique.unique(t, True, True, True, dim=dim)
            assert tuple(v.shape) == exp_v
            assert tuple(inv.shape) == exp_i
            assert tuple(cnt.shape) == exp_c
            assert str(v.dtype) == "int64"
            assert str(inv.dtype) == "int32"
            assert str(cnt.dtype) == "int32"

        for bad_shape, bad_dim in (((3, 0), 0), ((0, 0), 0)):
            with pytest.raises(RuntimeError):
                rocm_unique.unique(jt.empty(bad_shape, dtype="int64"), dim=bad_dim)

        with pytest.raises(IndexError):
            rocm_unique.unique(jt.zeros((2, 3), dtype="int32"), dim=2)

        # 5. All-NaN inputs (each NaN is its own unique element, inverse is a permutation)
        for shape in ((3,), (1,), (2, 2)):
            xn = jt.full(shape, float("nan"), "float32")
            vn, invn, cntn = rocm_unique.unique(xn, True, True, True)
            n = int(np.prod(shape))
            assert len(vn.numpy()) == n
            assert np.isnan(vn.numpy()).all()
            assert sorted(invn.numpy().reshape(-1).tolist()) == list(range(n))
            assert cntn.numpy().tolist() == [1] * n

        # 6. Scan/sort/where boundary sizes (127/128/129, 2047/2048/2049, 4095/4096/4097)
        rng = np.random.default_rng(18272)
        for n in (127, 128, 129, 2047, 2048, 2049, 4095, 4096, 4097):
            arr = rng.integers(-50, 50, size=(n,), dtype=np.int64)
            t = jt.array(arr, dtype="int64")
            v, inv, cnt = rocm_unique.unique(t, True, True, True)
            for out in (v, inv, cnt):
                out.sync()
                assert out.location() == expected_loc
            want_v, want_inv, want_cnt = np.unique(arr, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(v.numpy(), want_v)
            np.testing.assert_array_equal(inv.numpy(), want_inv)
            np.testing.assert_array_equal(cnt.numpy(), want_cnt)


def test_rocm_unique_algorithm_cpu():
    _run_unique_matrix(use_cuda=0)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA device required for GPU execution test")
def test_rocm_unique_algorithm_cuda():
    _run_unique_matrix(use_cuda=1)
    # Also test mixed NaNs + signed zeros on CUDA (stable radix sort handles NaNs safely)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        raw = np.array([np.nan, 1.0, np.nan, -0.0, 0.0, -2.5, 1.0], dtype=np.float32)
        v, inv, cnt = rocm_unique.unique(jt.array(raw, dtype="float32"), True, True, True)
        vn = v.numpy()
        invn = inv.numpy()
        cntn = cnt.numpy()
        assert len(vn) == 5
        np.testing.assert_array_equal(vn[:3], np.array([-2.5, 0.0, 1.0], dtype=np.float32))
        assert np.isnan(vn[3]) and np.isnan(vn[4])
        assert cntn.tolist() == [1, 2, 2, 1, 1]
        assert invn[1] == 2 and invn[6] == 2
        assert invn[3] == 1 and invn[4] == 1
        assert invn[5] == 0
        assert sorted([int(invn[0]), int(invn[2])]) == [3, 4]


def test_rocm_unique_float64_high_precision():
    """Distinct float64 values separated by 1e-12 must not collapse on gfx928 (where double ops narrow to float)."""
    arr_1d = np.array([1.0 + 1e-12, 1.0, 1.0 + 1e-12, -2.5, 1.0, 0.0, -0.0, np.nan, np.nan], dtype=np.float64)
    arr_2d = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12], [1.0, 1.0], [1.0, 1.0 + 1e-12]], dtype=np.float64)
    for use_cuda in ([0, 1] if jt.has_cuda else [0]):
        with jt.flag_scope(use_cuda=use_cuda, backend_fallback="error", auto_convert_64_to_32=0):
            x = jt.array(arr_1d, dtype="float64")
            v, inv, cnt = rocm_unique.unique(x, True, True, True)
            vn, invn, cntn = v.numpy(), inv.numpy(), cnt.numpy()
            assert vn.dtype == np.float64
            finite = vn[~np.isnan(vn)]
            np.testing.assert_array_equal(finite, [-2.5, 0.0, 1.0, 1.0 + 1e-12])
            assert int(np.isnan(vn).sum()) == 2
            assert int(cntn.sum()) == len(arr_1d)
            assert int(cntn[2]) == 2 and int(cntn[3]) == 2
            assert int(invn[5]) == int(invn[6]) == 1

            x2 = jt.array(arr_2d, dtype="float64")
            v2, inv2, cnt2 = rocm_unique.unique(x2, True, True, True, dim=0)
            np.testing.assert_array_equal(v2.numpy(), [[1.0, 1.0], [1.0, 1.0 + 1e-12]])
            np.testing.assert_array_equal(inv2.numpy(), [0, 1, 0, 1])
            np.testing.assert_array_equal(cnt2.numpy(), [2, 2])


def test_rocm_unique_oversized_and_invalid_dim_guards():
    """INT_MAX and INT_MAX+1 reach ROCm's explicit guard (never CUB), and non-int dim is rejected."""
    import jittor.ops.sorting as sorting_mod

    class _FakeOversizedVar(jt.Var):
        pass

    with jt.flag_scope(use_cuda=0, backend_fallback="error"):
        base = jt.array(np.array([1, 2], dtype=np.int32), dtype="int32")

        # Invalid dim types rejected via operator.index()
        with pytest.raises(TypeError):
            rocm_unique.unique(base, dim=1.5)
        with pytest.raises(TypeError):
            rocm_unique.unique(base, dim="0")

        # INT_MAX and INT_MAX + 1 must hit ROCm's explicit RuntimeError, never misc.unique_code
        def _fake_try_dispatch(op_name, *args, **kwargs):
            if op_name == "tensor.unique":
                return rocm_unique.unique(*args, **kwargs)
            return None

        def _forbid_select_kernel(name, *args, **kwargs):
            raise AssertionError(f"Oversized ROCm unique fell through to {name}")

        for oversized in (2147483647, 2147483648):
            with patch.object(sorting_mod, "_BACKEND_UNIQUE", return_value=None), \
                 patch.object(sorting_mod, "try_dispatch", side_effect=_fake_try_dispatch), \
                 patch.object(sorting_mod, "select_kernel", side_effect=_forbid_select_kernel), \
                 patch.object(jt.Var, "numel", return_value=oversized):
                with pytest.raises(RuntimeError, match="2147483647"):
                    jt.unique(base, return_inverse=True, return_counts=True)


def test_rocm_unique_single_run_dynamic_counts():
    """All-equal vectors and repeated identical rows exercise empty positions[1:] in _run_lengths."""
    for use_cuda in ([0, 1] if jt.has_cuda else [0]):
        with jt.flag_scope(use_cuda=use_cuda, backend_fallback="error"):
            for n in (4, 4097):
                arr = np.full((n,), 7, dtype=np.int64)
                v, inv, cnt = rocm_unique.unique(jt.array(arr, dtype="int64"), True, True, True)
                np.testing.assert_array_equal(v.numpy(), [7])
                np.testing.assert_array_equal(inv.numpy(), np.zeros((n,), dtype=np.int32))
                np.testing.assert_array_equal(cnt.numpy(), [n])
            rows = np.tile(np.array([[1, 2, 3]], dtype=np.int32), (5, 1))
            vr, invr, cntr = rocm_unique.unique(jt.array(rows, dtype="int32"), True, True, True, dim=0)
            np.testing.assert_array_equal(vr.numpy(), [[1, 2, 3]])
            np.testing.assert_array_equal(invr.numpy(), np.zeros((5,), dtype=np.int32))
            np.testing.assert_array_equal(cntr.numpy(), [5])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required for multi-device placement test")
def test_rocm_unique_non_ambient_device():
    """Explicit non-ambient device placement (including uint64) keeps all intermediates/outputs on input device."""
    if jt.get_device_count() < 2:
        pytest.skip("needs at least 2 GPUs")
    saved = jt.flags.device_id
    try:
        jt.flags.device_id = 0
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            for dt, arr in (
                ("int64", np.array([3, 1, 3, 2, 1], dtype=np.int64)),
                ("uint64", np.array([0, 2**63, 2**64 - 1, 2**63, 0], dtype=np.uint64)),
            ):
                x = jt.array(arr, dtype=dt).to_device(1)
                assert x.device_id == 1
                v, inv, cnt = rocm_unique.unique(x, True, True, True)
                for out in (v, inv, cnt):
                    out.sync()
                    assert out.location() == "device" and out.device_id == 1
                want_v, want_inv, want_cnt = np.unique(arr, return_inverse=True, return_counts=True)
                np.testing.assert_array_equal(v.numpy(), want_v)
                np.testing.assert_array_equal(inv.numpy(), want_inv)
                np.testing.assert_array_equal(cnt.numpy(), want_cnt)
    finally:
        jt.flags.device_id = saved
