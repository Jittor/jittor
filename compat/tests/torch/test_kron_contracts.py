"""Regression tests for torch.kron, Tensor.kron, and aten.kron.out contracts."""

import unittest

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from _helpers.device_types import JittorTestCase, instantiate_device_type_tests
except ImportError:
    JittorTestCase = unittest.TestCase

    def instantiate_device_type_tests(cls, globals_dict, only_for=None):
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        if only_for is not None:
            devs = [d for d in devs if d in only_for]
        for dev in devs:
            attrs = {}
            for name in dir(cls):
                if name.startswith("test_"):
                    fn = getattr(cls, name)
                    attrs[name] = (lambda self, _fn=fn, _d=dev: _fn(self, _d))
            globals_dict[f"{cls.__name__}{dev.upper()}"] = type(
                f"{cls.__name__}{dev.upper()}", (cls,), attrs
            )
        globals_dict.pop(cls.__name__, None)


class TestKronContracts(JittorTestCase):
    def test_normal_paths_and_dtypes(self, device):
        a2 = torch.tensor([[1, 2], [3, 4]], device=device)
        b2 = torch.tensor([[0, 5], [6, 7]], device=device)
        expected_2d = [
            [0, 5, 0, 10],
            [6, 7, 12, 14],
            [0, 15, 0, 20],
            [18, 21, 24, 28],
        ]

        r2 = torch.kron(a2, b2)
        self.assertEqual(r2.cpu().tolist(), expected_2d)
        self.assertTrue(r2.dtype == torch.int64)
        self.assertEqual(a2.kron(b2).cpu().tolist(), expected_2d)
        self.assertEqual(torch.ops.aten.kron.default(a2, b2).cpu().tolist(), expected_2d)

        a1 = torch.tensor([1, 2], device=device)
        b1 = torch.tensor([3, 4, 5], device=device)
        s0 = torch.tensor(2, device=device)
        self.assertEqual(torch.kron(a1, b1).cpu().tolist(), [3, 4, 5, 6, 8, 10])
        self.assertEqual(torch.kron(s0, torch.tensor(3, device=device)).cpu().tolist(), 6)
        self.assertEqual(tuple(torch.kron(s0, torch.tensor(3, device=device)).shape), ())
        self.assertEqual(torch.kron(s0, b1).cpu().tolist(), [6, 8, 10])
        self.assertEqual(torch.kron(a1, s0).cpu().tolist(), [2, 4])

        a3 = torch.arange(8, dtype=torch.int64, device=device).reshape(2, 2, 2)
        b3 = torch.tensor([1, 2, 3], dtype=torch.int64, device=device)
        self.assertEqual(tuple(torch.kron(a3, b3).shape), (2, 2, 6))
        self.assertEqual(tuple(torch.kron(a3, b2).shape), (2, 4, 4))
        self.assertEqual(tuple(torch.kron(a1, a3).shape), (2, 2, 4))

        rp = torch.kron(
            torch.tensor([1, 2], dtype=torch.int32, device=device),
            torch.tensor([0.5, 2.0], device=device),
        )
        self.assertTrue(rp.dtype == torch.float32)
        self.assertEqual(rp.cpu().tolist(), [0.5, 2.0, 1.0, 4.0])

        rf64 = torch.kron(
            torch.tensor([1.0, 2.0], dtype=torch.float64, device=device),
            torch.tensor([3.0], device=device),
        )
        self.assertTrue(rf64.dtype == torch.float64)
        self.assertEqual(rf64.cpu().tolist(), [3.0, 6.0])

        rf16 = torch.kron(
            torch.tensor([1.0, 2.0], dtype=torch.float16, device=device),
            torch.tensor([3.0, 4.0], dtype=torch.float16, device=device),
        )
        self.assertTrue(rf16.dtype == torch.float16)
        self.assertEqual(rf16.cpu().tolist(), [3.0, 4.0, 6.0, 8.0])

        rbool = torch.kron(
            torch.tensor([True, False], device=device),
            torch.tensor([False, True], device=device),
        )
        self.assertTrue(rbool.dtype == torch.bool)
        self.assertEqual(rbool.cpu().tolist(), [False, True, False, False])

        ru8 = torch.kron(
            torch.tensor([1, 2], dtype=torch.uint8, device=device),
            torch.tensor([3, 4], dtype=torch.uint8, device=device),
        )
        self.assertTrue(ru8.dtype == torch.uint8)
        self.assertEqual(ru8.cpu().tolist(), [3, 4, 6, 8])

        rc = torch.kron(
            torch.tensor([1 + 1j, 2 - 1j], device=device),
            torch.tensor([2 + 0j], device=device),
        )
        self.assertTrue(rc.dtype == torch.complex64)
        self.assertEqual(rc.cpu().tolist(), [2 + 2j, 4 - 2j])

        e_rows = torch.kron(torch.empty(0, 2, dtype=torch.int64, device=device), b2)
        self.assertEqual(tuple(e_rows.shape), (0, 4))
        e_1d = torch.kron(torch.empty(0, dtype=torch.int64, device=device), b1)
        self.assertEqual(tuple(e_1d.shape), (0,))

        self.assertEqual(
            torch.kron(a2.t(), b2.t()).cpu().tolist(),
            [[0, 6, 0, 18], [5, 7, 15, 21], [0, 12, 0, 24], [10, 14, 20, 28]],
        )

    def test_keyword_and_signature_contracts(self, device):
        a2 = torch.tensor([[1, 2], [3, 4]], device=device)
        b2 = torch.tensor([[0, 5], [6, 7]], device=device)
        expected = [
            [0, 5, 0, 10],
            [6, 7, 12, 14],
            [0, 15, 0, 20],
            [18, 21, 24, 28],
        ]

        self.assertEqual(torch.kron(input=a2, other=b2).cpu().tolist(), expected)
        self.assertEqual(torch.kron(a2, other=b2).cpu().tolist(), expected)
        self.assertEqual(a2.kron(other=b2).cpu().tolist(), expected)

        with self.assertRaisesRegex(
            TypeError, r"kron\(\) got an unexpected keyword argument 'out'"
        ):
            a2.kron(b2, out=torch.empty((4, 4), dtype=torch.int64, device=device))

        with self.assertRaises(TypeError) as ctx_no_args:
            torch.kron()
        self.assertIn("input", str(ctx_no_args.exception))
        self.assertIn("other", str(ctx_no_args.exception))

        with self.assertRaises(TypeError) as ctx_one_arg:
            torch.kron(a2)
        self.assertIn("other", str(ctx_one_arg.exception))

        with self.assertRaises(TypeError) as ctx_method_no_args:
            a2.kron()
        self.assertIn("other", str(ctx_method_no_args.exception))

        with self.assertRaisesRegex(
            TypeError, r"kron\(\) takes 2 positional arguments but 3 were given"
        ):
            torch.kron(a2, b2, b2)

        with self.assertRaisesRegex(
            TypeError, r"kron\(\) got an unexpected keyword argument 'foo'"
        ):
            torch.kron(a2, b2, foo=1)

    def test_non_tensor_argument_validation(self, device):
        a2 = torch.tensor([[1, 2], [3, 4]], device=device)
        b2 = torch.tensor([[0, 5], [6, 7]], device=device)

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'input' \(position 1\) must be Tensor, not list"
        ):
            torch.kron([[1, 2]], b2)

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'other' \(position 2\) must be Tensor, not list"
        ):
            torch.kron(a2, [[1, 2]])

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'input' \(position 1\) must be Tensor, not int"
        ):
            torch.kron(1, b2)

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'other' \(position 2\) must be Tensor, not int"
        ):
            torch.kron(a2, 2)

        with self.assertRaisesRegex(
            TypeError,
            r"kron\(\): argument 'input' \(position 1\) must be Tensor, not numpy\.ndarray",
        ):
            torch.kron(np.array([1, 2]), b2)

        with self.assertRaisesRegex(
            TypeError,
            r"kron\(\): argument 'other' \(position 2\) must be Tensor, not numpy\.ndarray",
        ):
            torch.kron(a2, np.array([1, 2]))

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'out' must be Tensor, not list"
        ):
            torch.kron(a2, b2, out=[])

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'out' must be Tensor, not numpy\.ndarray"
        ):
            torch.kron(a2, b2, out=np.zeros((4, 4)))

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'other' \(position 1\) must be Tensor, not list"
        ):
            a2.kron([[1, 2]])

        with self.assertRaisesRegex(
            TypeError, r"kron\(\): argument 'other' \(position 1\) must be Tensor, not int"
        ):
            a2.kron(2)

    def test_out_and_aten_kron_out_contracts(self, device):
        a2 = torch.tensor([[1, 2], [3, 4]], device=device)
        b2 = torch.tensor([[0, 5], [6, 7]], device=device)
        s0 = torch.tensor(2, device=device)
        expected = [
            [0, 5, 0, 10],
            [6, 7, 12, 14],
            [0, 15, 0, 20],
            [18, 21, 24, 28],
        ]
        expected_f = [[float(v) for v in row] for row in expected]

        # Same shape, resize from [1], resize from [0], and non-contiguous out
        out_same = torch.empty((4, 4), dtype=torch.int64, device=device)
        self.assertIs(torch.kron(a2, b2, out=out_same), out_same)
        self.assertEqual(out_same.cpu().tolist(), expected)

        out_r1 = torch.empty(1, dtype=torch.int64, device=device)
        self.assertIs(torch.kron(a2, b2, out=out_r1), out_r1)
        self.assertEqual(tuple(out_r1.shape), (4, 4))
        self.assertEqual(out_r1.cpu().tolist(), expected)

        out_r0 = torch.empty(0, dtype=torch.int64, device=device)
        self.assertIs(torch.kron(a2, b2, out=out_r0), out_r0)
        self.assertEqual(tuple(out_r0.shape), (4, 4))
        self.assertEqual(out_r0.cpu().tolist(), expected)

        base = torch.empty((4, 8), dtype=torch.int64, device=device)
        out_nc = base[:, ::2]
        self.assertIs(torch.kron(a2, b2, out=out_nc), out_nc)
        self.assertEqual(out_nc.cpu().tolist(), expected)

        # 0-D out (same shape, resize from [1], and self-aliasing)
        out_0d = torch.empty((), dtype=torch.int64, device=device)
        self.assertIs(torch.kron(s0, torch.tensor(3, device=device), out=out_0d), out_0d)
        self.assertEqual(tuple(out_0d.shape), ())
        self.assertEqual(out_0d.cpu().tolist(), 6)

        out_0d_r1 = torch.empty(1, dtype=torch.int64, device=device)
        self.assertIs(torch.kron(s0, torch.tensor(3, device=device), out=out_0d_r1), out_0d_r1)
        self.assertEqual(tuple(out_0d_r1.shape), ())
        self.assertEqual(out_0d_r1.cpu().tolist(), 6)

        alias_0d = torch.tensor(2, device=device)
        self.assertIs(torch.kron(alias_0d, torch.tensor(3, device=device), out=alias_0d), alias_0d)
        self.assertEqual(alias_0d.cpu().tolist(), 6)

        # Empty result resize
        out_empty = torch.empty(1, dtype=torch.int64, device=device)
        self.assertIs(
            torch.kron(torch.empty(0, 2, dtype=torch.int64, device=device), b2, out=out_empty),
            out_empty,
        )
        self.assertEqual(tuple(out_empty.shape), (0, 4))

        # Allowed can_cast promotions/conversions
        for dt in (torch.float32, torch.float64):
            out_f = torch.empty((4, 4), dtype=dt, device=device)
            self.assertIs(torch.kron(a2, b2, out=out_f), out_f)
            self.assertTrue(out_f.dtype == dt)
            self.assertEqual(out_f.cpu().tolist(), expected_f)

        out_f32_from_f64 = torch.empty((4, 4), dtype=torch.float32, device=device)
        self.assertIs(torch.kron(a2.double(), b2.double(), out=out_f32_from_f64), out_f32_from_f64)
        self.assertEqual(out_f32_from_f64.cpu().tolist(), expected_f)

        out_i64_from_bool = torch.empty(4, dtype=torch.int64, device=device)
        self.assertIs(
            torch.kron(
                torch.tensor([True, False], device=device),
                torch.tensor([False, True], device=device),
                out=out_i64_from_bool,
            ),
            out_i64_from_bool,
        )
        self.assertEqual(out_i64_from_bool.cpu().tolist(), [0, 1, 0, 0])

        out_c64 = torch.empty(6, dtype=torch.complex64, device=device)
        self.assertIs(
            torch.kron(
                torch.tensor([1.0, 2.0], device=device),
                torch.tensor([3.0, 4.0, 5.0], device=device),
                out=out_c64,
            ),
            out_c64,
        )
        self.assertEqual(out_c64.cpu().tolist(), [3 + 0j, 4 + 0j, 5 + 0j, 6 + 0j, 8 + 0j, 10 + 0j])

        out_bf16 = torch.empty(6, dtype=torch.bfloat16, device=device)
        self.assertIs(
            torch.kron(
                torch.tensor([1.0, 2.0], dtype=torch.bfloat16, device=device),
                torch.tensor([3.0, 4.0, 5.0], dtype=torch.bfloat16, device=device),
                out=out_bf16,
            ),
            out_bf16,
        )
        self.assertTrue(out_bf16.dtype == torch.bfloat16)
        self.assertEqual(out_bf16.float().cpu().tolist(), [3.0, 4.0, 5.0, 6.0, 8.0, 10.0])

        # Disallowed casts raise ATen scalar type names
        with self.assertRaisesRegex(
            RuntimeError, r"result type Float can't be cast to the desired output type Long"
        ):
            torch.kron(
                a2.float(), b2.float(), out=torch.empty((4, 4), dtype=torch.int64, device=device)
            )

        with self.assertRaisesRegex(
            RuntimeError, r"result type Long can't be cast to the desired output type Bool"
        ):
            torch.kron(a2, b2, out=torch.empty((4, 4), dtype=torch.bool, device=device))

        with self.assertRaisesRegex(
            RuntimeError,
            r"result type ComplexFloat can't be cast to the desired output type Float",
        ):
            torch.kron(
                torch.tensor([1 + 1j], device=device),
                torch.tensor([2 + 0j], device=device),
                out=torch.empty(1, dtype=torch.float32, device=device),
            )

        # ATen kron.out overload parity
        aten_i64 = torch.empty((4, 4), dtype=torch.int64, device=device)
        self.assertIs(torch.ops.aten.kron.out(a2, b2, out=aten_i64), aten_i64)
        self.assertEqual(aten_i64.cpu().tolist(), expected)

        aten_f32 = torch.empty(1, dtype=torch.float32, device=device)
        self.assertIs(torch.ops.aten.kron.out(a2, b2, out=aten_f32), aten_f32)
        self.assertEqual(tuple(aten_f32.shape), (4, 4))
        self.assertEqual(aten_f32.cpu().tolist(), expected_f)

        with self.assertRaisesRegex(
            RuntimeError, r"result type Float can't be cast to the desired output type Long"
        ):
            torch.ops.aten.kron.out(
                a2.float(), b2.float(), out=torch.empty((4, 4), dtype=torch.int64, device=device)
            )

    def test_out_autograd_rejection_and_backward(self, device):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
        y = torch.tensor([[0.5, 2.0], [3.0, -1.0]], device=device, requires_grad=True)
        z = torch.kron(x, y)
        self.assertTrue(z.requires_grad)
        w = torch.arange(1, 17, dtype=torch.float32, device=device).reshape(4, 4)
        (z * w).sum().backward()
        self.assertEqual(x.grad.cpu().tolist(), [[13.5, 22.5], [49.5, 58.5]])
        self.assertEqual(y.grad.cpu().tolist(), [[78.0, 88.0], [118.0, 128.0]])

        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        b = torch.tensor([[0.0, 5.0], [6.0, 7.0]], device=device)
        buf = torch.empty((4, 4), dtype=torch.float32, device=device)

        with self.assertRaisesRegex(
            RuntimeError, r"functions with out=\.\.\. arguments don't support automatic differentiation"
        ):
            torch.kron(a.clone().requires_grad_(True), b, out=buf)

        with self.assertRaisesRegex(
            RuntimeError, r"functions with out=\.\.\. arguments don't support automatic differentiation"
        ):
            torch.kron(a, b.clone().requires_grad_(True), out=buf)

        with self.assertRaisesRegex(
            RuntimeError, r"functions with out=\.\.\. arguments don't support automatic differentiation"
        ):
            torch.kron(
                a, b, out=torch.empty((4, 4), dtype=torch.float32, device=device, requires_grad=True)
            )

        with self.assertRaisesRegex(
            RuntimeError, r"functions with out=\.\.\. arguments don't support automatic differentiation"
        ):
            torch.ops.aten.kron.out(a.clone().requires_grad_(True), b, out=buf)

        with self.assertRaisesRegex(
            RuntimeError, r"functions with out=\.\.\. arguments don't support automatic differentiation"
        ):
            torch.ops.aten.kron.out(
                a, b, out=torch.empty((4, 4), dtype=torch.float32, device=device, requires_grad=True)
            )

        with torch.no_grad():
            res = torch.kron(a.clone().requires_grad_(True), b, out=buf)
            self.assertIs(res, buf)
            self.assertEqual(
                buf.cpu().tolist(),
                [
                    [0.0, 5.0, 0.0, 10.0],
                    [6.0, 7.0, 12.0, 14.0],
                    [0.0, 15.0, 0.0, 20.0],
                    [18.0, 21.0, 24.0, 28.0],
                ],
            )

    def test_torch_function_and_dispatch_mode(self, device):
        seen = []

        class TrackedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        a2 = torch.tensor([[1, 2], [3, 4]], device=device)
        b2 = torch.tensor([[0, 5], [6, 7]], device=device)
        expected = [
            [0, 5, 0, 10],
            [6, 7, 12, 14],
            [0, 15, 0, 20],
            [18, 21, 24, 28],
        ]

        sub_a = a2.as_subclass(TrackedTensor)
        res = torch.kron(sub_a, b2)
        self.assertIn(torch.kron, seen)
        self.assertEqual(res.cpu().tolist(), expected)

        seen.clear()
        sub_out = torch.empty((4, 4), dtype=torch.int64, device=device).as_subclass(TrackedTensor)
        res_out = torch.kron(a2, b2, out=sub_out)
        self.assertIn(torch.kron, seen)
        self.assertIs(res_out, sub_out)
        self.assertEqual(sub_out.cpu().tolist(), expected)

        seen.clear()
        res_meth = sub_a.kron(b2)
        self.assertIn(torch.Tensor.kron, seen)
        self.assertEqual(res_meth.cpu().tolist(), expected)

        # Plain receiver + subclass other must also pass torch.Tensor.kron
        seen.clear()
        sub_b = b2.as_subclass(TrackedTensor)
        res_meth_r = a2.kron(sub_b)
        self.assertEqual(seen, [torch.Tensor.kron])
        self.assertEqual(res_meth_r.cpu().tolist(), expected)

        # Layer-2 ATen kernels must NOT fire Layer-1 __torch_function__(torch.kron / Tensor.kron)
        seen.clear()
        aten_def_res = torch.ops.aten.kron.default(sub_a, b2)
        self.assertNotIn(torch.kron, seen)
        self.assertNotIn(torch.Tensor.kron, seen)
        self.assertEqual(aten_def_res.cpu().tolist(), expected)

        seen.clear()
        sub_aten_out = torch.empty((4, 4), dtype=torch.int64, device=device).as_subclass(
            TrackedTensor
        )
        aten_out_res = torch.ops.aten.kron.out(sub_a, b2, out=sub_aten_out)
        self.assertIs(aten_out_res, sub_aten_out)
        self.assertNotIn(torch.kron, seen)
        self.assertNotIn(torch.Tensor.kron, seen)
        self.assertEqual(sub_aten_out.cpu().tolist(), expected)

        # Subclass delegating torch.kron to aten.kron.* must not recurse
        class DelegateToAten(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.kron:
                    if kwargs.get("out") is not None:
                        return torch.ops.aten.kron.out(*args, **kwargs)
                    return torch.ops.aten.kron.default(*args, **kwargs)
                return super().__torch_function__(func, types, args, kwargs)

        del_a = a2.as_subclass(DelegateToAten)
        self.assertEqual(torch.kron(del_a, b2).cpu().tolist(), expected)
        del_out = torch.empty((4, 4), dtype=torch.int64, device=device).as_subclass(
            DelegateToAten
        )
        self.assertIs(torch.kron(del_a, b2, out=del_out), del_out)
        self.assertEqual(del_out.cpu().tolist(), expected)

        # TorchDispatchMode on 2D float32 fast path (CPU & CUDA), out=, and aten.kron.out
        dispatched = []

        class RecordDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                dispatched.append(str(func))
                return func(*args, **(kwargs or {}))

        a_f32 = a2.float()
        b_f32 = b2.float()
        expected_f = [[float(v) for v in row] for row in expected]

        with RecordDispatch():
            res_2d = torch.kron(a_f32, b_f32)
        self.assertTrue(any("kron" in name or "mul" in name for name in dispatched))
        self.assertEqual(res_2d.cpu().tolist(), expected_f)

        dispatched.clear()
        buf_f32 = torch.empty((4, 4), dtype=torch.float32, device=device)
        with RecordDispatch():
            res_2d_out = torch.kron(a_f32, b_f32, out=buf_f32)
        self.assertIs(res_2d_out, buf_f32)
        self.assertTrue(any("kron" in name or "mul" in name for name in dispatched))
        self.assertEqual(buf_f32.cpu().tolist(), expected_f)

        dispatched.clear()
        buf = torch.empty((4, 4), dtype=torch.int64, device=device)
        with RecordDispatch():
            out = torch.ops.aten.kron.out(a2, b2, out=buf)
        self.assertIs(out, buf)
        self.assertTrue(
            any("kron" in name or "mul" in name for name in dispatched)
        )
        self.assertEqual(buf.cpu().tolist(), expected)

        # Wrapper subclass out= dispatches through Layer-2 __torch_dispatch__
        wrapper_ops = []

        class WrapperTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, elem):
                r = torch.Tensor._make_wrapper_subclass(
                    cls,
                    elem.shape,
                    dtype=elem.dtype,
                    device=elem.device,
                    requires_grad=elem.requires_grad,
                )
                r._elem = elem
                return r

            def __init__(self, elem):
                pass

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                wrapper_ops.append(str(func))
                u_args = tuple(a._elem if isinstance(a, cls) else a for a in args)
                u_kwargs = {
                    k: (v._elem if isinstance(v, cls) else v) for k, v in kwargs.items()
                }
                res = func(*u_args, **u_kwargs)
                if "out" in kwargs and isinstance(kwargs["out"], cls):
                    return kwargs["out"]
                if isinstance(res, torch.Tensor):
                    return cls(res)
                return res

        w_a = WrapperTensor(a_f32)
        w_b = WrapperTensor(b_f32)
        w_out = WrapperTensor(torch.empty((4, 4), dtype=torch.float32, device=device))
        w_res = torch.kron(w_a, w_b, out=w_out)
        self.assertIs(w_res, w_out)
        self.assertTrue(any("kron" in name or "mul" in name for name in wrapper_ops))
        self.assertEqual(w_out._elem.cpu().tolist(), expected_f)

        # CompositeImplicitAutograd dispatch key metadata parity
        self.assertFalse(torch.ops.aten.kron.default.has_kernel_for_dispatch_key("CPU"))
        self.assertFalse(torch.ops.aten.kron.out.has_kernel_for_dispatch_key("CPU"))


class TestKronMetaAndCrossDevice(unittest.TestCase):
    def test_meta_device_contracts(self):
        ma = torch.empty(2, 3, dtype=torch.float32, device="meta")
        mb = torch.empty(4, 5, dtype=torch.float32, device="meta")

        res = torch.kron(ma, mb)
        self.assertEqual(res.device.type, "meta")
        self.assertEqual(tuple(res.shape), (8, 15))
        self.assertTrue(res.dtype == torch.float32)

        m_same = torch.empty(8, 15, dtype=torch.float32, device="meta")
        self.assertIs(torch.kron(ma, mb, out=m_same), m_same)
        self.assertEqual(tuple(m_same.shape), (8, 15))

        m_r1 = torch.empty(1, dtype=torch.float32, device="meta")
        self.assertIs(torch.kron(ma, mb, out=m_r1), m_r1)
        self.assertEqual(tuple(m_r1.shape), (8, 15))

        m_aten = torch.empty(1, dtype=torch.float64, device="meta")
        self.assertIs(torch.ops.aten.kron.out(ma, mb, out=m_aten), m_aten)
        self.assertEqual(tuple(m_aten.shape), (8, 15))
        self.assertTrue(m_aten.dtype == torch.float64)

        with self.assertRaises(RuntimeError):
            torch.kron(ma, mb, out=torch.empty(8, 15, dtype=torch.int64, device="meta"))

        with self.assertRaises(RuntimeError):
            torch.kron(ma, torch.empty(4, 5, dtype=torch.float32, device="cpu"))

        with self.assertRaises(RuntimeError):
            torch.kron(ma, mb, out=torch.empty(8, 15, dtype=torch.float32, device="cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cross_device_errors(self):
        c_a = torch.tensor([[1, 2], [3, 4]], device="cpu")
        c_b = torch.tensor([[0, 5], [6, 7]], device="cpu")
        g_a = torch.tensor([[1, 2], [3, 4]], device="cuda")
        g_b = torch.tensor([[0, 5], [6, 7]], device="cuda")

        for fn in (
            lambda: torch.kron(c_a, g_b),
            lambda: torch.kron(g_a, c_b),
            lambda: torch.kron(c_a, c_b, out=torch.empty((4, 4), dtype=torch.int64, device="cuda")),
            lambda: torch.kron(g_a, g_b, out=torch.empty((4, 4), dtype=torch.int64, device="cpu")),
            lambda: torch.ops.aten.kron.out(
                c_a, c_b, out=torch.empty((4, 4), dtype=torch.int64, device="cuda")
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"Expected all tensors to be on the same device"
            ):
                fn()


instantiate_device_type_tests(TestKronContracts, globals())
