"""Regression tests for torch.histc and aten.histc.out contracts (#19754)."""

import contextlib
import unittest
import warnings

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_IS_JITTOR = hasattr(torch, "_torch_compat_install_context")


@contextlib.contextmanager
def _device_scope(device):
    if not _IS_JITTOR:
        yield None
        return
    import jittor as jt

    with jt.runtime.scope(use_cuda=int(device == "cuda")):
        yield jt


class TestHistcContracts(unittest.TestCase):
    def test_basic_values_dtypes_bounds_and_aten_default(self, device="cpu"):
        with _device_scope(device):
            xmix = torch.tensor([-1.0, 0.0, 0.5, 2.0], device=device)
            xpos = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
            xneg = torch.tensor([-4.0, -3.0, -2.0, -1.0], device=device)
            xconst = torch.tensor([5.0, 5.0, 5.0, 5.0], device=device)
            xzero = torch.zeros(4, device=device)
            x64 = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=torch.float64, device=device)
            xf = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)

            np.testing.assert_allclose(torch.histc(xmix, 2, -1.0, 2.0).cpu().numpy(), [2.0, 2.0])
            np.testing.assert_allclose(
                torch.histc(input=xmix, bins=2, min=-1.0, max=2.0).cpu().numpy(), [2.0, 2.0]
            )
            np.testing.assert_allclose(torch.histc(xmix, 4).cpu().numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(torch.histc(xpos, 4).cpu().numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(torch.histc(xneg, 4).cpu().numpy(), [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_allclose(torch.histc(xconst, 4).cpu().numpy(), [0.0, 0.0, 4.0, 0.0])
            np.testing.assert_allclose(torch.histc(xzero, 4).cpu().numpy(), [0.0, 0.0, 4.0, 0.0])
            np.testing.assert_allclose(torch.histc(xmix, 2, 1.0, 1.0).cpu().numpy(), [2.0, 2.0])

            # Default bins=100
            self.assertEqual(tuple(torch.histc(xf).shape), (100,))

            # float64 keeps input dtype (including asymmetric counts & non-contiguous views)
            h64 = torch.histc(x64, 2, 0.0, 2.0)
            self.assertTrue(h64.dtype == torch.float64)
            np.testing.assert_allclose(h64.cpu().numpy(), [2.0, 2.0])
            h64_def = torch.histc(x64, 2)
            self.assertTrue(h64_def.dtype == torch.float64)
            np.testing.assert_allclose(h64_def.cpu().numpy(), [2.0, 2.0])
            h64_nc = torch.histc(
                torch.tensor([0.0, 9.0, 1.0, 9.0, 2.0, 9.0], dtype=torch.float64, device=device)[::2],
                2,
                0.0,
                2.0,
            )
            self.assertTrue(h64_nc.dtype == torch.float64)
            np.testing.assert_allclose(h64_nc.cpu().numpy(), [1.0, 2.0])

            # float16 / bfloat16 (PyTorch CUDA rejects Half/BFloat16; Jittor supports both devices)
            if device == "cpu" or _IS_JITTOR:
                for dt in (torch.float16, torch.bfloat16):
                    h = torch.histc(xmix.to(dt), 2, -1.0, 2.0)
                    self.assertTrue(h.dtype == dt)
                    np.testing.assert_allclose(h.float().cpu().numpy(), [2.0, 2.0])

            # 0-D tensor bounds & bool bounds
            np.testing.assert_allclose(
                torch.histc(xmix, 2, torch.tensor(0.0), 4.0).cpu().numpy(), [2.0, 1.0]
            )
            np.testing.assert_allclose(
                torch.histc(xmix, 2, 0.0, torch.tensor(4.0)).cpu().numpy(), [2.0, 1.0]
            )
            np.testing.assert_allclose(
                torch.histc(xf, 2, False, True).cpu().numpy(), [0.0, 1.0]
            )
            np.testing.assert_allclose(
                torch.histc(xf, torch.tensor(2), 0.0, 4.0).cpu().numpy(), [1.0, 3.0]
            )

            # NaN/Inf values ignored within finite bounds; max boundary lands in last bin
            np.testing.assert_allclose(
                torch.histc(torch.tensor([0.0, float("nan"), 1.0], device=device), 2, 0.0, 1.0)
                .cpu()
                .numpy(),
                [1.0, 1.0],
            )
            np.testing.assert_allclose(
                torch.histc(torch.tensor([0.0, float("inf"), 1.0], device=device), 2, 0.0, 1.0)
                .cpu()
                .numpy(),
                [1.0, 1.0],
            )
            np.testing.assert_allclose(
                torch.histc(torch.tensor([0.0, 2.0, 4.0], device=device), 4, 0.0, 4.0)
                .cpu()
                .numpy(),
                [1.0, 0.0, 1.0, 1.0],
            )

            # Empty, 2D flatten, non-contiguous, all out-of-range, requires_grad=True input
            np.testing.assert_allclose(
                torch.histc(torch.empty(0, device=device), 3).cpu().numpy(), [0.0, 0.0, 0.0]
            )
            np.testing.assert_allclose(
                torch.histc(torch.tensor([[0.0, 1.0], [2.0, 3.0]], device=device), 2, 0.0, 4.0)
                .cpu()
                .numpy(),
                [2.0, 2.0],
            )
            np.testing.assert_allclose(
                torch.histc(
                    torch.tensor([0.0, 9.0, 1.0, 9.0, 2.0, 9.0], device=device)[::2], 2, 0.0, 2.0
                )
                .cpu()
                .numpy(),
                [1.0, 2.0],
            )
            np.testing.assert_allclose(
                torch.histc(torch.tensor([5.0, 6.0], device=device), 2, 0.0, 2.0).cpu().numpy(),
                [0.0, 0.0],
            )
            rg_out = torch.histc(xmix.clone().requires_grad_(True), 2, -1.0, 2.0)
            self.assertFalse(rg_out.requires_grad)
            np.testing.assert_allclose(rg_out.cpu().numpy(), [2.0, 2.0])

            # ATen default overload
            aten_res = torch.ops.aten.histc.default(xf, 2, 0.0, 4.0)
            self.assertEqual(aten_res.device.type, device)
            np.testing.assert_allclose(aten_res.cpu().numpy(), [1.0, 3.0])

    def test_0d_inputs(self, device="cpu"):
        with _device_scope(device):
            r_in = torch.histc(torch.tensor(1.0, device=device), 2, 0.0, 2.0)
            self.assertEqual(tuple(r_in.shape), (2,))
            self.assertEqual(r_in.device.type, device)
            np.testing.assert_allclose(r_in.cpu().numpy(), [0.0, 1.0])

            r_max = torch.histc(torch.tensor(2.0, device=device), 2, 0.0, 2.0)
            np.testing.assert_allclose(r_max.cpu().numpy(), [0.0, 1.0])

            r_oor = torch.histc(torch.tensor(5.0, device=device), 2, 0.0, 2.0)
            np.testing.assert_allclose(r_oor.cpu().numpy(), [0.0, 0.0])

            r_def = torch.histc(torch.tensor(2.0, device=device), 4)
            np.testing.assert_allclose(r_def.cpu().numpy(), [0.0, 0.0, 1.0, 0.0])

    def test_argument_and_dtype_validation(self, device="cpu"):
        with _device_scope(device):
            xf = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)

            with self.assertRaisesRegex(TypeError, r"argument 'input' \(position 1\) must be Tensor, not list"):
                torch.histc([[1.0, 2.0]], 2, 0.0, 4.0)

            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not float"):
                torch.histc(xf, 2.5, 0.0, 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not bool"):
                torch.histc(xf, True, 0.0, 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not NoneType"):
                torch.histc(xf, None, 0.0, 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not Tensor"):
                torch.histc(xf, torch.tensor([2]), 0.0, 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not Tensor"):
                torch.histc(xf, torch.tensor(True), 0.0, 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'bins' \(position 2\) must be int, not Tensor"):
                torch.histc(xf, torch.tensor(2.0), 0.0, 4.0)

            with self.assertRaisesRegex(RuntimeError, r"bins must be > 0"):
                torch.histc(xf, 0, 0.0, 4.0)
            with self.assertRaisesRegex(RuntimeError, r"bins must be > 0"):
                torch.histc(xf, -2, 0.0, 4.0)
            if device == "cpu" or _IS_JITTOR:
                with self.assertRaisesRegex(
                    RuntimeError, r"torch\.histogram\(\): bins must be > 0, but got 0 for dimension 0"
                ):
                    torch.histc(xf, 0, 0.0, 4.0)
                with self.assertRaisesRegex(
                    RuntimeError, r"torch\.histogram\(\): bins must be > 0, but got -2 for dimension 0"
                ):
                    torch.histc(xf, -2, 0.0, 4.0)

            with self.assertRaisesRegex(TypeError, r"argument 'min' \(position 3\) must be Number, not str"):
                torch.histc(xf, 2, "a", 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'max' \(position 4\) must be Number, not str"):
                torch.histc(xf, 2, 0.0, "b")
            with self.assertRaisesRegex(TypeError, r"argument 'min' \(position 3\) must be Number, not Tensor"):
                torch.histc(xf, 2, torch.tensor([0.0]), 4.0)
            with self.assertRaisesRegex(TypeError, r"argument 'max' \(position 4\) must be Number, not Tensor"):
                torch.histc(xf, 2, 0.0, torch.tensor([4.0]))
            with self.assertRaisesRegex(TypeError, r"argument 'min' \(position 3\) must be Number, not NoneType"):
                torch.histc(xf, 2, None, 4.0)
            with self.assertRaises(RuntimeError):
                torch.histc(xf, 2, 1 + 2j, 4.0)

            # Unsupported dtypes: complex64, complex128, bool
            with self.assertRaises(NotImplementedError):
                torch.histc(torch.tensor([1 + 1j, 2 + 2j], dtype=torch.complex64, device=device), 2, 0.0, 4.0)
            with self.assertRaises(NotImplementedError):
                torch.histc(torch.tensor([1 + 1j, 2 + 2j], dtype=torch.complex128, device=device), 2, 0.0, 4.0)
            with self.assertRaises(NotImplementedError):
                torch.histc(torch.tensor([True, False], device=device), 2, 0, 1)

            # Keyword-only out= rejects 5th positional argument and non-Tensor out
            with self.assertRaises(TypeError):
                torch.histc(xf, 2, 0.0, 4.0, torch.empty(2, device=device))
            with self.assertRaisesRegex(TypeError, r"argument 'out' must be Tensor, not list"):
                torch.histc(xf, 2, 0.0, 4.0, out=[0.0, 0.0])

    def test_non_finite_range_errors(self, device="cpu"):
        with _device_scope(device):
            xf = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
            with self.assertRaisesRegex(RuntimeError, r"range of \[.*, inf\] is not finite"):
                torch.histc(torch.tensor([float("inf"), float("inf")], device=device), 2)
            with self.assertRaisesRegex(RuntimeError, r"range of \[-inf, .*\] is not finite"):
                torch.histc(torch.tensor([float("-inf"), float("-inf")], device=device), 2)
            with self.assertRaisesRegex(RuntimeError, r"range of \[-inf, inf\] is not finite"):
                torch.histc(xf, 2, float("-inf"), float("inf"))
            with self.assertRaisesRegex(RuntimeError, r"range of \[nan, 4\] is not finite"):
                torch.histc(xf, 2, float("nan"), 4.0)
            with self.assertRaisesRegex(RuntimeError, r"range of \[0, nan\] is not finite"):
                torch.histc(xf, 2, 0.0, float("nan"))
            with self.assertRaisesRegex(RuntimeError, r"is not finite"):
                torch.histc(torch.tensor([float("nan"), float("nan")], device=device), 2)
            with self.assertRaisesRegex(RuntimeError, r"is not finite"):
                torch.histc(torch.tensor([1.0, float("nan"), 3.0], device=device), 2)
            with self.assertRaisesRegex(RuntimeError, r"range of \[1, inf\] is not finite"):
                torch.histc(torch.tensor([1.0, float("inf"), 3.0], device=device), 2)

            if device == "cpu" or _IS_JITTOR:
                with self.assertRaisesRegex(
                    RuntimeError, r"torch\.histc: range of \[3\.40282e\+38, inf\] is not finite"
                ):
                    torch.histc(torch.tensor([float("inf"), float("inf")], device=device), 2)
                with self.assertRaisesRegex(
                    RuntimeError, r"torch\.histc: range of \[1\.79769e\+308, inf\] is not finite"
                ):
                    torch.histc(
                        torch.tensor([float("inf"), float("inf")], dtype=torch.float64, device=device), 2
                    )

    def test_out_and_aten_out_contracts(self, device="cpu"):
        with _device_scope(device), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xf = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
            x64 = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=torch.float64, device=device)

            # Same shape, identity preserved
            o_same = torch.empty(2, dtype=torch.float32, device=device)
            res = torch.histc(xf, 2, 0.0, 4.0, out=o_same)
            self.assertIs(res, o_same)
            np.testing.assert_allclose(o_same.cpu().numpy(), [1.0, 3.0])

            # Resize from [1], [0], and [2, 2] to [bins]
            for shape in ((1,), (0,), (2, 2)):
                o = torch.empty(shape, dtype=torch.float32, device=device)
                r = torch.histc(xf, 2, 0.0, 4.0, out=o)
                self.assertIs(r, o)
                self.assertEqual(tuple(o.shape), (2,))
                np.testing.assert_allclose(o.cpu().numpy(), [1.0, 3.0])

            # float64 out=
            o64 = torch.empty(2, dtype=torch.float64, device=device)
            r64 = torch.histc(x64, 2, 0.0, 2.0, out=o64)
            self.assertIs(r64, o64)
            self.assertTrue(o64.dtype == torch.float64)
            np.testing.assert_allclose(o64.cpu().numpy(), [2.0, 2.0])

            # requires_grad input with plain out succeeds and produces non-grad output
            o_plain = torch.empty(2, dtype=torch.float32, device=device)
            r_in_rg = torch.histc(xf.clone().requires_grad_(True), 2, 0.0, 4.0, out=o_plain)
            self.assertIs(r_in_rg, o_plain)
            self.assertFalse(o_plain.requires_grad)
            np.testing.assert_allclose(o_plain.cpu().numpy(), [1.0, 3.0])

            # ATen histc.out overload (same shape + resize)
            o_aten = torch.empty(2, dtype=torch.float32, device=device)
            r_aten = torch.ops.aten.histc.out(xf, 2, 0.0, 4.0, out=o_aten)
            self.assertIs(r_aten, o_aten)
            np.testing.assert_allclose(o_aten.cpu().numpy(), [1.0, 3.0])

            o_aten_zero = torch.empty(0, dtype=torch.float32, device=device)
            r_aten_zero = torch.ops.aten.histc.out(xf, 2, 0.0, 4.0, out=o_aten_zero)
            self.assertIs(r_aten_zero, o_aten_zero)
            self.assertEqual(tuple(o_aten_zero.shape), (2,))
            np.testing.assert_allclose(o_aten_zero.cpu().numpy(), [1.0, 3.0])

            # Exact dtype mismatch message (PyTorch CUDA permits float->double; CPU & Jittor reject both)
            if device == "cpu" or _IS_JITTOR:
                msg = (
                    r"torch\.histogram: input tensor and hist tensor should have the same dtype, "
                    r"but got input float and hist double"
                )
                with self.assertRaisesRegex(RuntimeError, msg):
                    torch.histc(xf, 2, 0.0, 4.0, out=torch.empty(2, dtype=torch.float64, device=device))
                with self.assertRaisesRegex(RuntimeError, msg):
                    torch.ops.aten.histc.out(
                        xf, 2, 0.0, 4.0, out=torch.empty(2, dtype=torch.float64, device=device)
                    )

            # Jittor-specific compatibility contracts: out.requires_grad rejection,
            # integer dtype preservation, and finite min > max ValueError.
            if _IS_JITTOR:
                with self.assertRaises(RuntimeError):
                    torch.histc(xf, 2, 0.0, 4.0, out=torch.empty(2, device=device, requires_grad=True))
                for dt in (torch.int8, torch.int32, torch.int64):
                    xi = torch.tensor([-1, 0, 1, 2, 3, 3, 4], dtype=dt, device=device)
                    yi = torch.histc(xi, bins=4, min=0, max=3)
                    self.assertTrue(yi.dtype == dt)
                    np.testing.assert_array_equal(yi.cpu().numpy(), [1, 1, 1, 2])
                with self.assertRaises(ValueError):
                    torch.histc(torch.tensor([1.0, 2.0], device=device), bins=4, min=3.0, max=1.0)

    def test_torch_function_and_dispatch_mode(self, device="cpu"):
        with _device_scope(device):
            events = []

            class Rec(torch.Tensor):
                @classmethod
                def __torch_function__(cls, func, types, args=(), kwargs=None):
                    events.append((func.__name__, bool(kwargs and "out" in kwargs)))
                    return super().__torch_function__(func, types, args, kwargs or {})

            sx = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device).as_subclass(Rec)
            so = torch.empty(2, device=device).as_subclass(Rec)
            out = torch.histc(sx, 2, 0.0, 4.0, out=so)
            self.assertIs(type(out), Rec)
            self.assertIs(out, so)
            self.assertEqual(events, [("histc", True)])
            np.testing.assert_allclose(out.cpu().numpy(), [1.0, 3.0])

            aten_events = []

            class RecordDispatch(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    aten_events.append(str(func))
                    return func(*args, **(kwargs or {}))

            x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
            buf = torch.empty(2, device=device)
            with RecordDispatch():
                r1 = torch.histc(x, 2, 0.0, 4.0)
                r2 = torch.histc(x, 2, 0.0, 4.0, out=buf)
            self.assertIs(r2, buf)
            np.testing.assert_allclose(r1.cpu().numpy(), [1.0, 3.0])
            np.testing.assert_allclose(buf.cpu().numpy(), [1.0, 3.0])
            self.assertTrue(any("aten.histc.default" in ev for ev in aten_events), aten_events)
            self.assertTrue(any("aten.histc.out" in ev for ev in aten_events), aten_events)


class TestHistcCrossDeviceAndMeta(unittest.TestCase):
    def test_meta_histc_and_out(self):
        m = torch.empty(4, dtype=torch.float32, device="meta")
        r = torch.histc(m, 5, 0.0, 4.0)
        self.assertEqual(tuple(r.shape), (5,))
        self.assertTrue(r.dtype == torch.float32)
        self.assertEqual(r.device.type, "meta")

        r_def = torch.histc(m, 5)
        self.assertEqual(tuple(r_def.shape), (5,))
        self.assertEqual(r_def.device.type, "meta")

        r_0d = torch.histc(torch.empty((), dtype=torch.float32, device="meta"), 5, 0.0, 4.0)
        self.assertEqual(tuple(r_0d.shape), (5,))
        self.assertEqual(r_0d.device.type, "meta")

        mo = torch.empty(0, dtype=torch.float32, device="meta")
        rmo = torch.histc(m, 5, 0.0, 4.0, out=mo)
        self.assertIs(rmo, mo)
        self.assertEqual(tuple(mo.shape), (5,))
        self.assertEqual(mo.device.type, "meta")

        with self.assertRaisesRegex(RuntimeError, r"bins must be > 0"):
            torch.histc(m, 0, 0.0, 4.0)

        with self.assertRaises(RuntimeError):
            torch.histc(m, 5, 0.0, 4.0, out=torch.empty(5, dtype=torch.float32, device="cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cross_device_out_and_scalar_bounds(self):
        with self.assertRaisesRegex(RuntimeError, r"same device"):
            torch.histc(
                torch.tensor([1.0, 2.0], device="cuda"),
                2,
                0.0,
                4.0,
                out=torch.empty(2, device="cpu"),
            )
        with self.assertRaisesRegex(RuntimeError, r"same device"):
            torch.histc(
                torch.tensor([1.0, 2.0], device="cpu"),
                2,
                0.0,
                4.0,
                out=torch.empty(2, device="cuda"),
            )
        # 0-D scalar bound tensors on a different device are accepted (converted to scalar).
        r_cu = torch.histc(
            torch.tensor([1.0, 2.0], device="cuda"), 2, torch.tensor(0.0, device="cpu"), 4.0
        )
        self.assertEqual(r_cu.device.type, "cuda")
        np.testing.assert_allclose(r_cu.cpu().numpy(), [1.0, 1.0])

        r_cpu = torch.histc(
            torch.tensor([1.0, 2.0], device="cpu"), 2, torch.tensor(0.0, device="cuda"), 4.0
        )
        self.assertEqual(r_cpu.device.type, "cpu")
        np.testing.assert_allclose(r_cpu.cpu().numpy(), [1.0, 1.0])


if _IS_JITTOR:
    from _helpers.device_types import instantiate_device_type_tests

    instantiate_device_type_tests(TestHistcContracts, globals(), only_for=("cpu", "cuda"))
elif torch.cuda.is_available():
    class TestHistcContractsCUDA(TestHistcContracts):
        pass

    for _name in list(TestHistcContracts.__dict__):
        if _name.startswith("test_"):
            def _make_cuda_test(_fn):
                return lambda self: _fn(self, device="cuda")

            setattr(TestHistcContractsCUDA, _name, _make_cuda_test(getattr(TestHistcContracts, _name)))


if __name__ == "__main__":
    unittest.main()
