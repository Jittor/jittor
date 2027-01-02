"""Regression tests for torch.lerp, Tensor.lerp, Tensor.lerp_, and aten.lerp contracts."""

import re
import unittest
import warnings

import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests


_DISALLOWED_INT_BOOL_DTYPES = (
    (torch.int8, "Char", "signed char"),
    (torch.uint8, "Byte", "unsigned char"),
    (torch.int16, "Short", "short int"),
    (torch.int32, "Int", "int"),
    (torch.int64, "Long", "long int"),
    (torch.bool, "Bool", "bool"),
)

_CPP_TYPE_NAMES = (
    (torch.int8, "signed char"),
    (torch.uint8, "unsigned char"),
    (torch.int16, "short int"),
    (torch.int32, "int"),
    (torch.int64, "long int"),
    (torch.bool, "bool"),
    (torch.float16, "c10::Half"),
    (torch.bfloat16, "c10::BFloat16"),
    (torch.float64, "double"),
    (torch.complex64, "c10::complex<float>"),
    (torch.complex128, "c10::complex<double>"),
)


def _tensor(values, dtype, device, requires_grad=False):
    t = torch.tensor(values, dtype=dtype, device=device)
    if requires_grad:
        t = t.requires_grad_(True)
    return t


def _expected_not_impl_pattern(device, scalar_name, tensor_weight=False):
    if str(device).startswith("cuda"):
        kernel = "lerp_cuda"
    else:
        kernel = "lerp_kernel_tensor" if tensor_weight else "lerp_kernel_scalar"
    return rf'^"{kernel}" not implemented for \'{re.escape(scalar_name)}\'$'


def _assert_unchanged(tensor, expected_dtype, expected_shape, expected_vals, expected_ver):
    assert tensor.dtype == expected_dtype
    assert tuple(tensor.shape) == tuple(expected_shape)
    assert tensor._version == expected_ver
    np.testing.assert_array_equal(tensor.detach().cpu().numpy(), expected_vals)


class TestLerpContracts(unittest.TestCase):
    def test_rejects_integer_and_bool_dtypes(self, device):
        for dt, scalar_name, _ in _DISALLOWED_INT_BOOL_DTYPES:
            vals_a = [False, True] if dt is torch.bool else [1, 2]
            vals_b = [True, True] if dt is torch.bool else [3, 4]
            vals_w = [True, False] if dt is torch.bool else [1, 2]
            a = _tensor(vals_a, dt, device)
            b = _tensor(vals_b, dt, device)
            w = _tensor(vals_w, dt, device)
            w0 = _tensor(True if dt is torch.bool else 1, dt, device)

            pat_scalar = _expected_not_impl_pattern(device, scalar_name, tensor_weight=False)
            pat_tensor = _expected_not_impl_pattern(device, scalar_name, tensor_weight=True)

            with pytest.raises(NotImplementedError, match=pat_scalar):
                torch.lerp(a, b, 0.5)
            with pytest.raises(NotImplementedError, match=pat_scalar):
                a.lerp(b, 0.5)
            with pytest.raises(NotImplementedError, match=pat_tensor):
                torch.lerp(a, b, w)
            with pytest.raises(NotImplementedError, match=pat_tensor):
                torch.lerp(a, b, w0)

            buf = a.clone()
            ver = buf._version
            orig = buf.detach().cpu().numpy().copy()
            with pytest.raises(NotImplementedError, match=pat_scalar):
                buf.lerp_(b, 0.5)
            _assert_unchanged(buf, dt, (2,), orig, ver)
            with pytest.raises(NotImplementedError, match=pat_tensor):
                buf.lerp_(b, w)
            _assert_unchanged(buf, dt, (2,), orig, ver)

    def test_end_and_non0d_weight_dtype_strict_matching(self, device):
        a32 = _tensor([1.0, 2.0], torch.float32, device)
        b32 = _tensor([3.0, 4.0], torch.float32, device)
        for dt, cpp_name in _CPP_TYPE_NAMES:
            vals = [False, True] if dt is torch.bool else [1, 2]
            other = _tensor(vals, dt, device)
            end_pat = rf"^expected dtype float for `end` but got dtype {re.escape(cpp_name)}$"
            w_pat = rf"^expected dtype float for `weight` but got dtype {re.escape(cpp_name)}$"

            with pytest.raises(RuntimeError, match=end_pat):
                torch.lerp(a32, other, 0.5)
            with pytest.raises(RuntimeError, match=end_pat):
                a32.lerp(other, 0.5)
            with pytest.raises(RuntimeError, match=w_pat):
                torch.lerp(a32, b32, other)
            with pytest.raises(RuntimeError, match=w_pat):
                a32.lerp(b32, other)

            buf = a32.clone()
            ver = buf._version
            orig = buf.detach().cpu().numpy().copy()
            with pytest.raises(RuntimeError, match=end_pat):
                buf.lerp_(other, 0.5)
            _assert_unchanged(buf, torch.float32, (2,), orig, ver)
            with pytest.raises(RuntimeError, match=w_pat):
                buf.lerp_(b32, other)
            _assert_unchanged(buf, torch.float32, (2,), orig, ver)

        # Reverse float64 / complex128 / int64 mismatch and validation order
        a64 = _tensor([1.0, 2.0], torch.float64, device)
        b64 = _tensor([3.0, 4.0], torch.float64, device)
        ai = _tensor([1, 2], torch.int64, device)
        bi = _tensor([3, 4], torch.int64, device)

        with pytest.raises(RuntimeError, match=r"^expected dtype double for `end` but got dtype float$"):
            torch.lerp(a64, b32, 0.5)
        with pytest.raises(RuntimeError, match=r"^expected dtype double for `weight` but got dtype float$"):
            torch.lerp(a64, b64, a32)
        with pytest.raises(RuntimeError, match=r"^expected dtype long int for `end` but got dtype float$"):
            torch.lerp(ai, b32, b64)
        with pytest.raises(RuntimeError, match=r"^expected dtype long int for `weight` but got dtype float$"):
            torch.lerp(ai, bi, a32)
        # Dtype mismatch must precede shape mismatch
        with pytest.raises(RuntimeError, match=r"^expected dtype float for `end` but got dtype double$"):
            torch.lerp(a32, _tensor([1.0, 2.0, 3.0], torch.float64, device), 0.5)
        with pytest.raises(RuntimeError, match=r"^expected dtype float for `weight` but got dtype double$"):
            torch.lerp(a32, b32, _tensor([1.0, 2.0, 3.0], torch.float64, device))

        c128 = _tensor([1.0 + 2.0j], torch.complex128, device)
        c64 = _tensor([0.5 + 0.0j], torch.complex64, device)
        with pytest.raises(
            RuntimeError,
            match=r"^expected dtype c10::complex<double> for `weight` but got dtype c10::complex<float>$",
        ):
            torch.lerp(c128, c128, c64)

    def test_scalar_and_0d_weight_promotion_and_complex_rules(self, device):
        # Supported float/complex dtypes with scalar and matching tensor weight
        for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            a = _tensor([1.0, 2.0], dt, device)
            b = _tensor([3.0, 4.0], dt, device)
            r_scalar = torch.lerp(a, b, 0.5)
            r_int_w = torch.lerp(a, b, 1)
            r_bool_w = torch.lerp(a, b, True)
            r_0d_f64 = torch.lerp(a, b, _tensor(0.5, torch.float64, device))
            r_0d_i64 = torch.lerp(a, b, _tensor(1, torch.int64, device))
            r_0d_bool = torch.lerp(a, b, _tensor(True, torch.bool, device))
            for r in (r_scalar, r_int_w, r_bool_w, r_0d_f64, r_0d_i64, r_0d_bool):
                assert r.dtype == dt, dt
                assert not r.requires_grad, dt
            np.testing.assert_allclose(r_scalar.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)
            np.testing.assert_allclose(r_0d_f64.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)
            np.testing.assert_allclose(r_0d_bool.float().cpu().numpy(), [3.0, 4.0], atol=1e-2)

        # Complex scalar weights
        a32 = _tensor([1.0, 2.0], torch.float32, device)
        b32 = _tensor([3.0, 4.0], torch.float32, device)
        with pytest.raises(RuntimeError, match=r"cannot be converted to type float without overflow"):
            torch.lerp(a32, b32, 0.5 + 0.5j)
        r_zero_imag = torch.lerp(a32, b32, 0.5 + 0.0j)
        assert r_zero_imag.dtype == torch.float32
        np.testing.assert_allclose(r_zero_imag.cpu().numpy(), [2.0, 3.0], atol=1e-6)

        for cdt in (torch.complex64, torch.complex128):
            ca = _tensor([1.0 + 2.0j], cdt, device)
            cb = _tensor([3.0 + 4.0j], cdt, device)
            rc = torch.lerp(ca, cb, 0.5 + 0.5j)
            assert rc.dtype == cdt
            np.testing.assert_allclose(rc.cpu().numpy(), [1.0 + 4.0j], atol=1e-5)

        # 0-D complex weight on float/complex inputs
        w_c64 = _tensor(0.5 + 0.5j, torch.complex64, device)
        r_f32_c64 = torch.lerp(a32, b32, w_c64)
        assert r_f32_c64.dtype == torch.complex64
        np.testing.assert_allclose(r_f32_c64.cpu().numpy(), [2.0 + 1.0j, 3.0 + 1.0j], atol=1e-5)

        r_f64_c64 = torch.lerp(a32.double(), b32.double(), w_c64)
        assert r_f64_c64.dtype == torch.complex128
        np.testing.assert_allclose(r_f64_c64.cpu().numpy(), [2.0 + 1.0j, 3.0 + 1.0j], atol=1e-6)

        ca64 = _tensor([1.0 + 2.0j], torch.complex64, device)
        cb64 = _tensor([3.0 + 4.0j], torch.complex64, device)
        r_c64_c128 = torch.lerp(ca64, cb64, _tensor(0.5 + 0.5j, torch.complex128, device))
        assert r_c64_c128.dtype == torch.complex64

        if str(device) == "cpu":
            with pytest.raises(NotImplementedError, match=r"ComplexHalf"):
                torch.lerp(a32.half(), b32.half(), w_c64)

        # 0-D + 0-D + 0-D pairwise promotion (and non-widening when input or end has ndim > 0)
        for in_dt, w_dt, exp_dt in (
            (torch.float32, torch.float64, torch.float64),
            (torch.float16, torch.float32, torch.float32),
            (torch.bfloat16, torch.float16, torch.float32),
            (torch.complex64, torch.complex128, torch.complex128),
            (torch.float16, torch.complex64, torch.complex64),
            (torch.float16, torch.complex128, torch.complex128),
            (torch.bfloat16, torch.complex64, torch.complex64),
            (torch.int64, torch.float32, torch.float32),
        ):
            a0 = _tensor(1.0 + 2.0j if in_dt.is_complex else (1 if in_dt is torch.int64 else 1.0), in_dt, device)
            b0 = _tensor(3.0 + 4.0j if in_dt.is_complex else (3 if in_dt is torch.int64 else 3.0), in_dt, device)
            w0 = _tensor(0.5 + 0.5j if w_dt.is_complex else 0.5, w_dt, device)
            r0 = torch.lerp(a0, b0, w0)
            assert r0.dtype == exp_dt and tuple(r0.shape) == () and not r0.requires_grad, (in_dt, w_dt)

        # Mixed 0-D / 1-D with 0-D weight does not widen float or complex precision
        assert torch.lerp(_tensor(1.0, torch.float32, device), b32, _tensor(0.5, torch.float64, device)).dtype == torch.float32
        assert torch.lerp(a32, _tensor(3.0, torch.float32, device), _tensor(0.5, torch.float64, device)).dtype == torch.float32
        assert torch.lerp(a32, b32, _tensor(0.5 + 0.5j, torch.complex128, device)).dtype == torch.complex64

        # All-0-D in-place and out= cast cleanly back to destination dtype when allowed
        s0_f32 = _tensor(1.0, torch.float32, device)
        s0_f32.lerp_(_tensor(3.0, torch.float32, device), _tensor(0.5, torch.float64, device))
        assert s0_f32.dtype == torch.float32 and tuple(s0_f32.shape) == ()
        np.testing.assert_allclose(s0_f32.cpu().item(), 2.0, atol=1e-6)

        s0_f16 = _tensor(1.0, torch.float16, device)
        s0_f16.lerp_(_tensor(3.0, torch.float16, device), _tensor(0.5, torch.float32, device))
        assert s0_f16.dtype == torch.float16
        np.testing.assert_allclose(s0_f16.float().cpu().item(), 2.0, atol=1e-2)

        s0_f32_bad = _tensor(1.0, torch.float32, device)
        ver0 = s0_f32_bad._version
        with pytest.raises(
            RuntimeError,
            match=r"^result type ComplexFloat can't be cast to the desired output type Float$",
        ):
            s0_f32_bad.lerp_(_tensor(3.0, torch.float32, device), _tensor(0.5 + 0.5j, torch.complex64, device))
        _assert_unchanged(s0_f32_bad, torch.float32, (), np.array(1.0, dtype=np.float32), ver0)

        out0_f32 = torch.empty((), dtype=torch.float32, device=device)
        ret0_f32 = torch.lerp(
            _tensor(1.0, torch.float32, device),
            _tensor(3.0, torch.float32, device),
            _tensor(0.5, torch.float64, device),
            out=out0_f32,
        )
        assert ret0_f32 is out0_f32 and out0_f32.dtype == torch.float32
        np.testing.assert_allclose(out0_f32.cpu().item(), 2.0, atol=1e-6)

        # Int/bool inputs with 0-D float tensor weight promote to float weight dtype
        w0_f32 = _tensor(0.5, torch.float32, device)
        for dt, _, _ in _DISALLOWED_INT_BOOL_DTYPES:
            vals_a = [True, True] if dt is torch.bool else [1, 2]
            vals_b = [True, True] if dt is torch.bool else [3, 4]
            a = _tensor(vals_a, dt, device)
            b = _tensor(vals_b, dt, device)
            r = torch.lerp(a, b, w0_f32)
            assert r.dtype == torch.float32 and not r.requires_grad, dt
            expected = [1.0, 1.0] if dt is torch.bool else [2.0, 3.0]
            np.testing.assert_allclose(r.cpu().numpy(), expected, atol=1e-6)

    def test_broadcast_and_shape_error_contracts(self, device):
        a = _tensor([[1.0], [2.0]], torch.float32, device)
        b = _tensor([[3.0, 5.0]], torch.float32, device)
        w = _tensor([[0.5, 0.25], [0.25, 0.5]], torch.float32, device)
        r = torch.lerp(a, b, w)
        assert tuple(r.shape) == (2, 2)
        np.testing.assert_allclose(r.cpu().numpy(), [[2.0, 2.0], [2.25, 3.5]], atol=1e-6)

        a2 = _tensor([1.0, 2.0], torch.float32, device)
        b2 = _tensor([3.0, 4.0], torch.float32, device)
        c3 = _tensor([1.0, 2.0, 3.0], torch.float32, device)
        with pytest.raises(
            RuntimeError,
            match=r"The size of tensor a \(2\) must match the size of tensor b \(3\) at non-singleton dimension 0",
        ):
            torch.lerp(a2, c3, 0.5)
        with pytest.raises(
            RuntimeError,
            match=r"The size of tensor a \(2\) must match the size of tensor b \(3\) at non-singleton dimension 0",
        ):
            torch.lerp(a2, b2, c3)

        # Shape check precedes NotImplementedError for int tensors
        with pytest.raises(
            RuntimeError,
            match=r"The size of tensor a \(2\) must match the size of tensor b \(3\) at non-singleton dimension 0",
        ):
            torch.lerp(_tensor([1, 2], torch.int64, device), _tensor([1, 2, 3], torch.int64, device), 0.5)

        # In-place must reject broadcast expansion without mutating self
        buf = a2.clone()
        ver = buf._version
        orig = buf.detach().cpu().numpy().copy()
        with pytest.raises(
            RuntimeError,
            match=r"^output with shape \[2\] doesn't match the broadcast shape \[2, 2\]$",
        ):
            buf.lerp_(torch.ones((2, 2), dtype=torch.float32, device=device), 0.5)
        _assert_unchanged(buf, torch.float32, (2,), orig, ver)

        with pytest.raises(
            RuntimeError,
            match=r"^output with shape \[2\] doesn't match the broadcast shape \[2, 2\]$",
        ):
            buf.lerp_(b2, torch.ones((2, 2), dtype=torch.float32, device=device))
        _assert_unchanged(buf, torch.float32, (2,), orig, ver)

    def test_out_parameter_contracts_and_aten_out_overloads(self, device):
        a = _tensor([1.0, 2.0], torch.float32, device)
        b = _tensor([3.0, 4.0], torch.float32, device)
        w = _tensor([0.25, 0.75], torch.float32, device)
        w0_f64 = _tensor(0.5, torch.float64, device)

        # Tensor methods do not accept out=
        with pytest.raises(TypeError):
            a.lerp(b, 0.5, out=torch.empty((2,), device=device))
        with pytest.raises(TypeError):
            a.clone().lerp_(b, 0.5, out=torch.empty((2,), device=device))

        # Empty out resizes silently without warning
        out_empty = torch.empty((0,), dtype=torch.float32, device=device)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ret = torch.lerp(a, b, 0.5, out=out_empty)
        assert ret is out_empty
        assert tuple(out_empty.shape) == (2,)
        np.testing.assert_allclose(out_empty.cpu().numpy(), [2.0, 3.0], atol=1e-6)
        assert not [x for x in caught if issubclass(x.category, UserWarning)]

        # Non-empty wrong-shape out resizes with deprecation UserWarning
        out_wrong = torch.zeros((5,), dtype=torch.float32, device=device)
        with pytest.warns(UserWarning, match=r"An output with one or more elements was resized"):
            ret = torch.lerp(a, b, 0.5, out=out_wrong)
        assert ret is out_wrong
        assert tuple(out_wrong.shape) == (2,)
        np.testing.assert_allclose(out_wrong.cpu().numpy(), [2.0, 3.0], atol=1e-6)

        # Scalar & 0-D weight out= follows can_cast
        for target_dt in (torch.float64, torch.float16, torch.complex64):
            out_cast = torch.empty((2,), dtype=target_dt, device=device)
            ret = torch.lerp(a, b, 0.5, out=out_cast)
            assert ret is out_cast and out_cast.dtype == target_dt
            np.testing.assert_allclose(out_cast.cpu().numpy(), [2.0, 3.0], atol=1e-2)

            out_cast_0d = torch.empty((2,), dtype=target_dt, device=device)
            ret0 = torch.lerp(a, b, w0_f64, out=out_cast_0d)
            assert ret0 is out_cast_0d and out_cast_0d.dtype == target_dt
            np.testing.assert_allclose(out_cast_0d.cpu().numpy(), [2.0, 3.0], atol=1e-2)

        out_i64 = _tensor([-7, -7], torch.int64, device)
        with pytest.raises(
            RuntimeError,
            match=r"^result type Float can't be cast to the desired output type Long$",
        ):
            torch.lerp(a, b, 0.5, out=out_i64)
        np.testing.assert_array_equal(out_i64.cpu().numpy(), [-7, -7])

        ca = _tensor([1.0 + 2.0j], torch.complex64, device)
        cb = _tensor([3.0 + 4.0j], torch.complex64, device)
        out_f32 = _tensor([-7.0], torch.float32, device)
        with pytest.raises(
            RuntimeError,
            match=r"^result type ComplexFloat can't be cast to the desired output type Float$",
        ):
            torch.lerp(ca, cb, 0.5, out=out_f32)
        np.testing.assert_array_equal(out_f32.cpu().numpy(), [-7.0])

        # Non-0D tensor weight out= requires exact dtype match
        for target_dt, scalar_name in (
            (torch.float64, "Double"),
            (torch.float16, "Half"),
            (torch.int64, "Long"),
        ):
            out_bad = torch.zeros((2,), dtype=target_dt, device=device)
            with pytest.raises(
                RuntimeError,
                match=rf"^Found dtype {scalar_name} but expected Float$",
            ):
                torch.lerp(a, b, w, out=out_bad)
            np.testing.assert_array_equal(out_bad.cpu().numpy(), [0, 0])

        # ATen out overloads follow the exact same Scalar_out vs Tensor_out distinction
        out64 = torch.empty((2,), dtype=torch.float64, device=device)
        ret_s = torch.ops.aten.lerp.Scalar_out(a, b, 0.5, out=out64)
        assert ret_s is out64 and out64.dtype == torch.float64
        np.testing.assert_allclose(out64.cpu().numpy(), [2.0, 3.0], atol=1e-6)

        out64_0d = torch.empty((2,), dtype=torch.float64, device=device)
        ret_t0 = torch.ops.aten.lerp.Tensor_out(a, b, w0_f64, out=out64_0d)
        assert ret_t0 is out64_0d and out64_0d.dtype == torch.float64
        np.testing.assert_allclose(out64_0d.cpu().numpy(), [2.0, 3.0], atol=1e-6)

        out64_bad = torch.zeros((2,), dtype=torch.float64, device=device)
        with pytest.raises(RuntimeError, match=r"^Found dtype Double but expected Float$"):
            torch.ops.aten.lerp.Tensor_out(a, b, w, out=out64_bad)

        # out= autograd rejection (checked BEFORE end dtype mismatch!)
        ag_pat = (
            r"^lerp\(\): functions with out=\.\.\. arguments don't support "
            r"automatic differentiation, but one of the arguments requires grad\.$"
        )
        out_plain = _tensor([-7.0, -7.0], torch.float32, device)
        a_rg = _tensor([1.0, 2.0], torch.float32, device, requires_grad=True)
        w0_rg = _tensor(0.5, torch.float32, device, requires_grad=True)
        out_rg = _tensor([-7.0, -7.0], torch.float32, device, requires_grad=True)

        with pytest.raises(RuntimeError, match=ag_pat):
            torch.lerp(a_rg, b.double(), 0.5, out=out_plain)
        np.testing.assert_array_equal(out_plain.cpu().numpy(), [-7.0, -7.0])
        with pytest.raises(RuntimeError, match=ag_pat):
            torch.lerp(a, b, w0_rg, out=out_plain)
        with pytest.raises(RuntimeError, match=ag_pat):
            torch.lerp(a, b, 0.5, out=out_rg)
        np.testing.assert_array_equal(out_rg.detach().cpu().numpy(), [-7.0, -7.0])

        with torch.no_grad():
            ret_ng = torch.lerp(a_rg, b, 0.5, out=out_rg)
            assert ret_ng is out_rg
            np.testing.assert_allclose(out_rg.detach().cpu().numpy(), [2.0, 3.0], atol=1e-6)

        # out aliasing input and expanded overlapping view rejection
        alias = a.clone()
        ret_alias = torch.lerp(alias, b, 0.5, out=alias)
        assert ret_alias is alias
        np.testing.assert_allclose(alias.cpu().numpy(), [2.0, 3.0], atol=1e-6)

        exp_out = torch.zeros((2,), dtype=torch.float32, device=device).expand(2, 2)
        with pytest.raises(
            RuntimeError,
            match=r"more than one element of the written-to tensor refers to a single memory location",
        ):
            torch.lerp(
                torch.ones((2, 2), dtype=torch.float32, device=device),
                torch.zeros((2, 2), dtype=torch.float32, device=device),
                0.5,
                out=exp_out,
            )

    def test_inplace_non_mutation_autograd_and_views(self, device):
        # 0-D promotion that cannot cast back into self.dtype must fail without mutating self
        ai = _tensor([1, 2], torch.int64, device)
        bi = _tensor([3, 4], torch.int64, device)
        ver_i = ai._version
        with pytest.raises(
            RuntimeError,
            match=r"^result type Float can't be cast to the desired output type Long$",
        ):
            ai.lerp_(bi, _tensor(0.5, torch.float32, device))
        _assert_unchanged(ai, torch.int64, (2,), [1, 2], ver_i)

        af = _tensor([1.0, 2.0], torch.float32, device)
        bf = _tensor([3.0, 4.0], torch.float32, device)
        ver_f = af._version
        with pytest.raises(
            RuntimeError,
            match=r"^result type ComplexFloat can't be cast to the desired output type Float$",
        ):
            af.lerp_(bf, _tensor(0.5 + 0.5j, torch.complex64, device))
        _assert_unchanged(af, torch.float32, (2,), [1.0, 2.0], ver_f)

        # float16 + 0-D float64 keeps float16 in-place
        ah = _tensor([1.0, 2.0], torch.float16, device)
        bh = _tensor([3.0, 4.0], torch.float16, device)
        ret_h = ah.lerp_(bh, _tensor(0.5, torch.float64, device))
        assert ret_h is ah and ah.dtype == torch.float16
        np.testing.assert_allclose(ah.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)

        # Leaf requiring grad rejected BEFORE end dtype / shape checks
        leaf = _tensor([1.0, 2.0], torch.float32, device, requires_grad=True)
        with pytest.raises(
            RuntimeError,
            match=r"a leaf Variable that requires grad is being used in an in-place operation",
        ):
            leaf.lerp_(bf.double(), 0.5)
        with pytest.raises(
            RuntimeError,
            match=r"a leaf Variable that requires grad is being used in an in-place operation",
        ):
            leaf.lerp_(torch.ones((2, 2), dtype=torch.float32, device=device), 0.5)

        # Non-leaf under no_grad preserves graph and bumps version
        x = _tensor([1.0, 2.0], torch.float32, device, requires_grad=True)
        y = x * 2.0
        v_before = y._version
        with torch.no_grad():
            r_ng = y.lerp_(bf, 0.5)
        assert r_ng is y
        assert y.requires_grad is True and y.is_leaf is False and y.grad_fn is not None
        assert y._version == v_before + 1
        (y * 3.0).sum().backward()
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [6.0, 6.0], atol=1e-5)

        # Autograd: scalar weight, 1-D tensor weight, 0-D float64 weight on float32 inputs
        a_g = _tensor([1.0, 2.0], torch.float32, device, requires_grad=True)
        b_g = _tensor([3.0, 4.0], torch.float32, device, requires_grad=True)
        w0_g = _tensor(0.5, torch.float64, device, requires_grad=True)
        out_g = torch.lerp(a_g, b_g, w0_g)
        assert out_g.dtype == torch.float32
        out_g.sum().backward()
        np.testing.assert_allclose(a_g.grad.cpu().numpy(), [0.5, 0.5], atol=1e-5)
        np.testing.assert_allclose(b_g.grad.cpu().numpy(), [0.5, 0.5], atol=1e-5)
        assert w0_g.grad.dtype == torch.float64 and tuple(w0_g.grad.shape) == ()
        np.testing.assert_allclose(w0_g.grad.cpu().item(), 4.0, atol=1e-5)

        # Frozen self & frozen end + trainable weight in self.lerp_(end, w)
        for w_val, expected_w_grad in (([0.25, 0.75], [2.0, 2.0]), (0.5, 4.0)):
            buf_f = _tensor([1.0, 2.0], torch.float32, device)
            _ = buf_f.data_ptr()
            w_t = _tensor(w_val, torch.float32, device, requires_grad=True)
            buf_f.lerp_(bf, w_t)
            assert buf_f.requires_grad is True
            buf_f.sum().backward()
            np.testing.assert_allclose(w_t.grad.detach().cpu().numpy(), expected_w_grad, atol=1e-5)

        # Expanded overlapping view rejects lerp_
        exp_self = _tensor([1.0, 2.0], torch.float32, device).expand(2, 2)
        with pytest.raises(
            RuntimeError,
            match=r"more than one element of the written-to tensor refers to a single memory location",
        ):
            exp_self.lerp_(torch.zeros((2, 2), dtype=torch.float32, device=device), 0.5)

        # Endpoint precision (#18487) preserved for functional, out=, and in-place
        big = _tensor([float(2 ** 30)], torch.float32, device)
        one = _tensor([1.0], torch.float32, device)
        np.testing.assert_array_equal(torch.lerp(big, one, 1.0).cpu().numpy(), [1.0])
        out_ep = torch.empty((1,), dtype=torch.float32, device=device)
        torch.lerp(big, one, 1.0, out=out_ep)
        np.testing.assert_array_equal(out_ep.cpu().numpy(), [1.0])
        buf_ep = big.clone()
        buf_ep.lerp_(one, 1.0)
        np.testing.assert_array_equal(buf_ep.cpu().numpy(), [1.0])

    def test_argument_type_validation_and_public_surface(self, device):
        assert not hasattr(torch, "lerp_")
        a = _tensor([1.0, 2.0], torch.float32, device)
        b = _tensor([3.0, 4.0], torch.float32, device)

        for bad_call in (
            lambda: torch.lerp(1.0, b, 0.5),
            lambda: torch.lerp(a, 3.0, 0.5),
            lambda: torch.lerp(a, b, "0.5"),
            lambda: torch.lerp(a, b, None),
            lambda: torch.lerp(a, b, 0.5, out="bad"),
            lambda: a.lerp(3.0, 0.5),
            lambda: a.lerp(b, "0.5"),
            lambda: a.clone().lerp_(3.0, 0.5),
            lambda: a.clone().lerp_(b, "0.5"),
        ):
            with pytest.raises(TypeError):
                bad_call()

        # __torch_function__ subclass dispatch
        seen = []

        class _TrackedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                seen.append((func, tuple(sorted(kwargs.keys()))))
                return super().__torch_function__(func, types, args, kwargs)

        ta = a.as_subclass(_TrackedTensor)
        tb = b.as_subclass(_TrackedTensor)
        tw = _tensor([0.25, 0.75], torch.float32, device).as_subclass(_TrackedTensor)
        tout = torch.empty_like(a).as_subclass(_TrackedTensor)
        res = torch.lerp(ta, tb, 0.5, out=tout)
        assert res is tout
        assert any(fn is torch.lerp and kw == ("out",) for fn, kw in seen)

        seen.clear()
        r_m = ta.lerp(tb, 0.5)
        assert isinstance(r_m, _TrackedTensor)
        assert any(fn is torch.Tensor.lerp for fn, _ in seen)

        seen.clear()
        ta_ip = a.clone().as_subclass(_TrackedTensor)
        r_ip = ta_ip.lerp_(tb, 0.5)
        assert r_ip is ta_ip
        assert any(fn is torch.Tensor.lerp_ for fn, _ in seen)

        # ATen kernels must NOT invert Layer-2 back into Layer-1 __torch_function__
        for aten_call in (
            lambda: torch.ops.aten.lerp.Scalar(ta, tb, 0.5),
            lambda: torch.ops.aten.lerp.Tensor(ta, tb, tw),
            lambda: torch.ops.aten.lerp.Scalar_out(ta, tb, 0.5, out=tout),
            lambda: torch.ops.aten.lerp.Tensor_out(ta, tb, tw, out=tout),
            lambda: torch.ops.aten.lerp_.Scalar(a.clone().as_subclass(_TrackedTensor), tb, 0.5),
            lambda: torch.ops.aten.lerp_.Tensor(a.clone().as_subclass(_TrackedTensor), tb, tw),
        ):
            seen.clear()
            aten_call()
            assert not any(
                fn in (torch.lerp, torch.Tensor.lerp, torch.Tensor.lerp_) for fn, _ in seen
            ), seen

    def test_wrapper_subclass_and_torch_dispatch_modes(self, device):
        from torch.utils._python_dispatch import TorchDispatchMode

        seen = []

        class _Wrap(torch.Tensor):
            @staticmethod
            def __new__(cls, inner):
                r = torch.Tensor._make_wrapper_subclass(
                    cls, inner.shape, strides=inner.stride(), dtype=inner.dtype, device=inner.device
                )
                r._inner = inner
                return r

            def __init__(self, inner):
                pass

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                seen.append(str(func))
                kwargs = {} if kwargs is None else kwargs

                def unwrap(x):
                    return x._inner if isinstance(x, cls) else x

                inner_args = tuple(unwrap(x) for x in args)
                inner_kw = {k: unwrap(v) for k, v in kwargs.items()}
                res = func(*inner_args, **inner_kw)
                if "out" in kwargs and isinstance(kwargs["out"], cls):
                    return kwargs["out"]
                if (
                    func in (torch.ops.aten.lerp_.Scalar, torch.ops.aten.lerp_.Tensor)
                    and isinstance(args[0], cls)
                ):
                    return args[0]
                return cls(res) if isinstance(res, torch.Tensor) else res

        # Wrapper subclass outside TorchDispatchMode for both float32 and float16
        # (float16 verifies Layer-2 dispatch runs BEFORE eager dtype validation).
        for dt in (torch.float32, torch.float16):
            a_plain = _tensor([1.0, 2.0], dt, device)
            b_plain = _tensor([3.0, 4.0], dt, device)
            w_plain = _tensor([0.25, 0.75], dt, device)
            wa = _Wrap(a_plain.clone())
            wb = _Wrap(b_plain.clone())
            ww = _Wrap(w_plain.clone())

            seen.clear()
            r1 = torch.lerp(wa, b_plain, 0.5)
            assert isinstance(r1, _Wrap) and r1._inner.dtype == dt
            assert any(s.endswith("lerp.Scalar") for s in seen), seen
            np.testing.assert_allclose(r1._inner.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)

            seen.clear()
            r2 = torch.lerp(wa, wb, ww)
            assert isinstance(r2, _Wrap) and r2._inner.dtype == dt
            assert any(s.endswith("lerp.Tensor") for s in seen), seen
            np.testing.assert_allclose(r2._inner.float().cpu().numpy(), [1.5, 3.5], atol=1e-2)

            seen.clear()
            r3 = wa.lerp(b_plain, 0.5)
            assert isinstance(r3, _Wrap)
            assert any(s.endswith("lerp.Scalar") for s in seen), seen

            seen.clear()
            w_ip = _Wrap(a_plain.clone())
            r4 = w_ip.lerp_(b_plain, 0.5)
            assert r4 is w_ip
            assert any(s.endswith("lerp_.Scalar") for s in seen), seen
            np.testing.assert_allclose(w_ip._inner.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)

            seen.clear()
            w_ip2 = _Wrap(a_plain.clone())
            r5 = w_ip2.lerp_(b_plain, ww)
            assert r5 is w_ip2
            assert any(s.endswith("lerp_.Tensor") for s in seen), seen
            np.testing.assert_allclose(w_ip2._inner.float().cpu().numpy(), [1.5, 3.5], atol=1e-2)

            seen.clear()
            w_out = _Wrap(torch.empty((2,), dtype=dt, device=device))
            r6 = torch.lerp(wa, b_plain, 0.5, out=w_out)
            assert r6 is w_out
            assert any(s.endswith("lerp.Scalar_out") for s in seen), seen
            np.testing.assert_allclose(w_out._inner.float().cpu().numpy(), [2.0, 3.0], atol=1e-2)

            seen.clear()
            w_out2 = _Wrap(torch.empty((2,), dtype=dt, device=device))
            r7 = torch.lerp(wa, b_plain, ww, out=w_out2)
            assert r7 is w_out2
            assert any(s.endswith("lerp.Tensor_out") for s in seen), seen
            np.testing.assert_allclose(w_out2._inner.float().cpu().numpy(), [1.5, 3.5], atol=1e-2)

        # Single and nested TorchDispatchMode with out= and in-place lerp_
        outer_ops, inner_ops = [], []

        class _LogMode(TorchDispatchMode):
            def __init__(self, log):
                self._log = log

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self._log.append(str(func))
                return func(*args, **(kwargs or {}))

        a32 = _tensor([1.0, 2.0], torch.float32, device)
        b32 = _tensor([3.0, 4.0], torch.float32, device)
        w32 = _tensor([0.25, 0.75], torch.float32, device)
        out_buf = torch.empty((2,), dtype=torch.float32, device=device)

        with _LogMode(outer_ops):
            r_s = torch.lerp(a32, b32, 0.5, out=out_buf)
            assert r_s is out_buf
            with _LogMode(inner_ops):
                r_t = torch.lerp(a32, b32, w32, out=out_buf)
                assert r_t is out_buf
                a_clone = a32.clone()
                a_clone.lerp_(b32, 0.5)

        assert any(s.endswith("lerp.Scalar_out") for s in outer_ops), outer_ops
        assert any(s.endswith("lerp.Tensor_out") for s in outer_ops), outer_ops
        assert any(s.endswith("lerp_.Scalar") for s in outer_ops), outer_ops
        assert any(s.endswith("lerp.Tensor_out") for s in inner_ops), inner_ops
        assert any(s.endswith("lerp_.Scalar") for s in inner_ops), inner_ops
        np.testing.assert_allclose(out_buf.cpu().numpy(), [1.5, 3.5], atol=1e-6)
        np.testing.assert_allclose(a_clone.cpu().numpy(), [2.0, 3.0], atol=1e-6)

    def test_partial_memory_overlap_contracts(self, device):
        pat = r"some elements of the input tensor and the written-to tensor refer to a single memory location"
        w2 = torch.full((2, 2), 0.5, dtype=torch.float32, device=device)

        # Transposed partial overlap in lerp_ (direct and via detach().t()) and out=
        for make_call in (
            lambda y: y.lerp_(y.t(), 0.5),
            lambda y: y.lerp_(y.detach().t(), 0.5),
            lambda y: y.lerp_(y.detach().t(), w2),
            lambda y: y.lerp_(w2, y.t()),
            lambda y: torch.lerp(y, y.t(), 0.5, out=y),
            lambda y: torch.lerp(y, w2, y.t(), out=y),
        ):
            y = torch.arange(4.0, dtype=torch.float32, device=device).reshape(2, 2)
            _ = y.data_ptr()
            orig = y.detach().cpu().numpy().copy()
            ver = y._version
            with pytest.raises(RuntimeError, match=pat):
                make_call(y)
            _assert_unchanged(y, torch.float32, (2, 2), orig, ver)

        # Overlapping contiguous slices in lerp_ and out=
        x = torch.arange(5.0, dtype=torch.float32, device=device)
        orig_x = x.detach().cpu().numpy().copy()
        with pytest.raises(RuntimeError, match=pat):
            x[1:].lerp_(x[:-1], 0.5)
        np.testing.assert_array_equal(x.cpu().numpy(), orig_x)

        with pytest.raises(RuntimeError, match=pat):
            torch.lerp(x[:-1], x[:-1], 0.5, out=x[1:])
        np.testing.assert_array_equal(x.cpu().numpy(), orig_x)

        # Exact self-aliasing is allowed for both lerp_ and out=
        y_same = torch.arange(4.0, dtype=torch.float32, device=device).reshape(2, 2)
        y_same.lerp_(y_same, 0.5)
        np.testing.assert_allclose(y_same.cpu().numpy(), [[0.0, 1.0], [2.0, 3.0]], atol=1e-6)

        y_out = torch.arange(4.0, dtype=torch.float32, device=device).reshape(2, 2)
        ret = torch.lerp(y_out, y_out, 0.5, out=y_out)
        assert ret is y_out
        np.testing.assert_allclose(y_out.cpu().numpy(), [[0.0, 1.0], [2.0, 3.0]], atol=1e-6)

        # Disjoint and non-dense strided views remain allowed (matches TensorIterator)
        z = torch.arange(10.0, dtype=torch.float32, device=device)
        z[0:6:2].lerp_(z[1:7:2], 0.5)
        np.testing.assert_allclose(z[0:6:2].cpu().numpy(), [0.5, 2.5, 4.5], atol=1e-6)

        z2 = torch.arange(10.0, dtype=torch.float32, device=device)
        z2[0:6:2].lerp_(z2[2:8:2], 0.5)
        np.testing.assert_allclose(z2[0:6:2].cpu().numpy(), [1.0, 3.0, 5.0], atol=1e-6)


def test_meta_lerp_contracts():
    ma = torch.empty((2,), dtype=torch.float32, device="meta")
    mb = torch.empty((2,), dtype=torch.float32, device="meta")
    mi = torch.empty((2,), dtype=torch.int64, device="meta")

    r = torch.lerp(ma, mb, 0.5)
    assert r.device.type == "meta" and r.dtype == torch.float32 and tuple(r.shape) == (2,)

    # Meta int64 keeps int64 dtype without invoking CPU/CUDA kernel check
    ri = torch.lerp(mi, mi, 0.5)
    assert ri.device.type == "meta" and ri.dtype == torch.int64 and tuple(ri.shape) == (2,)

    # Meta + CPU 0-D tensor weight allowed
    r_0d = torch.lerp(ma, mb, torch.tensor(0.5))
    assert r_0d.device.type == "meta" and r_0d.dtype == torch.float32

    # Meta end mismatch rejected
    with pytest.raises(RuntimeError, match=r"expected dtype.*for `end`.*got dtype"):
        torch.lerp(ma, torch.empty((2,), dtype=torch.float64, device="meta"), 0.5)

    # Meta + CPU end rejected
    with pytest.raises(RuntimeError):
        torch.lerp(ma, torch.tensor([1.0, 2.0]), 0.5)

    # Meta out= resize
    mout = torch.empty((0,), dtype=torch.float32, device="meta")
    ret = torch.lerp(ma, mb, 0.5, out=mout)
    assert ret is mout and mout.device.type == "meta" and tuple(mout.shape) == (2,)


def test_cuda_cpu_cross_device_lerp_contracts():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    a_cu = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cuda")
    b_cu = torch.tensor([3.0, 4.0], dtype=torch.float32, device="cuda")
    b_cpu = torch.tensor([3.0, 4.0], dtype=torch.float32, device="cpu")
    w1_cpu = torch.tensor([0.5, 0.5], dtype=torch.float32, device="cpu")
    out_cpu = torch.empty((2,), dtype=torch.float32, device="cpu")

    for bad_call in (
        lambda: torch.lerp(a_cu, b_cpu, 0.5),
        lambda: torch.lerp(a_cu, b_cu, w1_cpu),
        lambda: torch.lerp(a_cu, b_cu, 0.5, out=out_cpu),
    ):
        with pytest.raises(RuntimeError, match=r"Expected all tensors to be on the same device"):
            bad_call()

    # 0-D CPU scalar tensor weight IS allowed with CUDA input/end (including autograd)
    for w_dt in (torch.float32, torch.float64):
        w0_cpu = torch.tensor(0.5, dtype=w_dt, device="cpu")
        r = torch.lerp(a_cu, b_cu, w0_cpu)
        assert r.device.type == "cuda" and r.dtype == torch.float32
        np.testing.assert_allclose(r.cpu().numpy(), [2.0, 3.0], atol=1e-6)

    a_cu_rg = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cuda", requires_grad=True)
    b_cu_rg = torch.tensor([3.0, 4.0], dtype=torch.float32, device="cuda", requires_grad=True)
    w0_cpu_rg = torch.tensor(0.5, dtype=torch.float32, device="cpu", requires_grad=True)
    r_rg = torch.lerp(a_cu_rg, b_cu_rg, w0_cpu_rg)
    assert r_rg.device.type == "cuda" and r_rg.dtype == torch.float32
    r_rg.sum().backward()
    assert w0_cpu_rg.grad.device.type == "cpu"
    np.testing.assert_allclose(w0_cpu_rg.grad.item(), 4.0, atol=1e-5)

    # Reverse: CPU input/end + CUDA 0-D weight is rejected
    a_cpu = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
    w0_cu = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match=r"Expected all tensors to be on the same device"):
        torch.lerp(a_cpu, b_cpu, w0_cu)


instantiate_device_type_tests(TestLerpContracts, globals())
