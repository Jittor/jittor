"""Contract tests for torch.take_along_dim, aten.take_along_dim.out, and index_copy dim checks."""
import unittest

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from _helpers.device_types import instantiate_device_type_tests
except ImportError:
    def instantiate_device_type_tests(generic_cls, scope, only_for=("cpu", "cuda")):
        devs = []
        if "cpu" in only_for:
            devs.append("cpu")
        if "cuda" in only_for and torch.cuda.is_available():
            devs.append("cuda")
        for dev in devs:
            attrs = {}
            for name in dir(generic_cls):
                if name.startswith("test_"):
                    fn = getattr(generic_cls, name)
                    attrs[name] = (lambda self, _fn=fn, _d=dev: _fn(self, _d))
            cls_name = f"{generic_cls.__name__}{dev.upper()}"
            scope[cls_name] = type(cls_name, (unittest.TestCase,), attrs)
        scope.pop(generic_cls.__name__, None)


class TestTakeAlongDimContracts(unittest.TestCase):
    def test_functional_controls_broadcast_neg_index_and_grad(self, device):
        ti = torch.tensor([[10, 20, 30], [40, 50, 60]], device=device)
        ti_idx = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)
        td0_idx = torch.tensor([[1, 0, 1], [0, 1, 0]], device=device)

        self.assertEqual(
            torch.take_along_dim(ti, ti_idx, dim=1).cpu().tolist(),
            [[30, 20, 10], [40, 60, 50]],
        )
        self.assertEqual(
            torch.take_along_dim(ti, td0_idx, dim=0).cpu().tolist(),
            [[40, 20, 60], [10, 50, 30]],
        )
        self.assertEqual(
            torch.take_along_dim(ti, ti_idx, dim=-1).cpu().tolist(),
            [[30, 20, 10], [40, 60, 50]],
        )
        self.assertEqual(
            torch.take_along_dim(ti, torch.tensor([[1], [0]], device=device), dim=-2).cpu().tolist(),
            [[40, 50, 60], [10, 20, 30]],
        )
        self.assertEqual(
            torch.take_along_dim(ti, ti_idx, dim=np.int64(1)).cpu().tolist(),
            [[30, 20, 10], [40, 60, 50]],
        )
        self.assertEqual(
            torch.take_along_dim(input=ti, indices=ti_idx, dim=1).cpu().tolist(),
            [[30, 20, 10], [40, 60, 50]],
        )

        # dim=None flatten controls (1D, 2D, 0D input, 0D idx, empty idx, int32 idx)
        self.assertEqual(
            torch.take_along_dim(ti, torch.tensor([2, 1], device=device)).cpu().tolist(),
            [30, 20],
        )
        self.assertEqual(
            torch.take_along_dim(ti, torch.tensor([[2, 1], [0, 0]], device=device)).cpu().tolist(),
            [30, 20, 10, 10],
        )
        self.assertEqual(
            torch.take_along_dim(
                ti, torch.tensor([2, 1], dtype=torch.int32, device=device)
            ).cpu().tolist(),
            [30, 20],
        )
        self.assertEqual(
            torch.take_along_dim(
                torch.tensor(5.0, device=device), torch.tensor(0, device=device)
            ).cpu().tolist(),
            [5.0],
        )
        self.assertEqual(
            torch.take_along_dim(ti, torch.tensor(2, device=device)).cpu().tolist(),
            [30],
        )
        self.assertEqual(
            torch.take_along_dim(
                ti, torch.empty(0, dtype=torch.int64, device=device)
            ).cpu().tolist(),
            [],
        )

        # Broadcast, negative indices (including on CUDA), empty indices, high-dim, non-contiguous
        self.assertEqual(
            torch.take_along_dim(
                ti, torch.tensor([[2, 1, 0]], device=device), dim=1
            ).cpu().tolist(),
            [[30, 20, 10], [60, 50, 40]],
        )
        self.assertEqual(
            torch.take_along_dim(
                torch.tensor([[10, 20, 30]], device=device),
                torch.tensor([[2], [1]], device=device),
                dim=1,
            ).cpu().tolist(),
            [[30], [20]],
        )
        self.assertEqual(
            torch.take_along_dim(
                ti, torch.tensor([[0, -1, 0], [-3, -2, -1]], device=device), dim=1
            ).cpu().tolist(),
            [[10, 30, 10], [40, 50, 60]],
        )
        self.assertEqual(
            torch.take_along_dim(
                ti, torch.empty(2, 0, dtype=torch.int64, device=device), dim=1
            ).cpu().tolist(),
            [[], []],
        )
        x3 = torch.arange(24, device=device).reshape(2, 3, 4)
        idx3 = torch.tensor([[[0, 1, 2, 0]], [[2, 1, 0, 2]]], device=device)
        self.assertEqual(
            torch.take_along_dim(x3, idx3, dim=1).cpu().tolist(),
            [[[0, 5, 10, 3]], [[20, 17, 14, 23]]],
        )
        self.assertEqual(
            torch.take_along_dim(
                torch.arange(12, device=device).reshape(4, 3).t(),
                torch.tensor([[0, 1], [2, 3], [1, 0]], device=device),
                dim=1,
            ).cpu().tolist(),
            [[0, 3], [7, 10], [5, 2]],
        )

        # Bool, complex, int32 input controls
        self.assertEqual(
            torch.take_along_dim(
                torch.tensor([[True, False, True], [False, True, False]], device=device),
                ti_idx,
                dim=1,
            ).cpu().tolist(),
            [[True, False, True], [False, False, True]],
        )
        self.assertEqual(
            torch.take_along_dim(
                (ti + 1j * ti).to(torch.complex64), ti_idx, dim=1
            ).cpu().tolist(),
            [[(30 + 30j), (20 + 20j), (10 + 10j)], [(40 + 40j), (60 + 60j), (50 + 50j)]],
        )
        self.assertEqual(
            torch.take_along_dim(ti.int(), ti_idx, dim=1).cpu().tolist(),
            [[30, 20, 10], [40, 60, 50]],
        )

        # Autograd with positive and negative indices
        x = ti.clone().float().requires_grad_(True)
        neg_idx = torch.tensor([[0, -1, -1], [-2, 0, -3]], device=device)
        res = torch.take_along_dim(x, neg_idx, dim=1)
        res.sum().backward()
        self.assertEqual(res.detach().cpu().tolist(), [[10.0, 30.0, 30.0], [50.0, 40.0, 40.0]])
        self.assertEqual(x.grad.detach().cpu().tolist(), [[1.0, 0.0, 2.0], [2.0, 1.0, 0.0]])

    def test_index_dtype_validation(self, device):
        ti = torch.tensor([[10, 20, 30], [40, 50, 60]], device=device)
        ti_idx = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)

        for bad_dtype, expected_name in (
            (torch.int32, "Int"),
            (torch.int16, "Short"),
            (torch.uint8, "Byte"),
            (torch.int8, "Char"),
            (torch.bool, "Bool"),
            (torch.float16, "Half"),
            (torch.bfloat16, "BFloat16"),
            (torch.float32, "Float"),
            (torch.float64, "Double"),
        ):
            with self.subTest(bad_dtype=bad_dtype):
                with self.assertRaisesRegex(
                    RuntimeError,
                    f"torch.take_along_dim\\(\\): dtype of indices should be Long but got {expected_name}",
                ):
                    torch.take_along_dim(ti, ti_idx.to(bad_dtype), dim=1)

        # dim=None rejects non-int32/int64 indices
        for bad_dtype in (torch.int16, torch.uint8, torch.bool, torch.float32):
            with self.subTest(dim_none_bad_dtype=bad_dtype):
                with self.assertRaisesRegex(
                    RuntimeError, "gather\\(\\): Expected dtype int32/int64 for index"
                ):
                    torch.take_along_dim(
                        ti, torch.tensor([1, 0], device=device).to(bad_dtype)
                    )

    def test_dim_and_argument_type_validation(self, device):
        ti = torch.tensor([[10, 20, 30], [40, 50, 60]], device=device)
        ti_idx = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)
        z2 = torch.zeros(2, 3, dtype=torch.int64, device=device)
        t3 = torch.arange(8, device=device).reshape(2, 2, 2)
        z3 = torch.zeros(2, 2, 2, dtype=torch.int64, device=device)
        t1 = torch.tensor([10, 20, 30], device=device)
        z1 = torch.tensor([0], device=device)

        # Out-of-range positive and negative dim (1D, 2D, 3D)
        for tensor, idx, bad_dim, lo, hi in (
            (t1, z1, 1, -1, 0),
            (t1, z1, -2, -1, 0),
            (ti, z2, 2, -2, 1),
            (ti, z2, -3, -2, 1),
            (t3, z3, 3, -3, 2),
            (t3, z3, -4, -3, 2),
        ):
            with self.subTest(rank=tensor.ndim, bad_dim=bad_dim):
                with self.assertRaisesRegex(
                    IndexError,
                    f"Dimension out of range \\(expected to be in range of \\[{lo}, {hi}\\], but got {bad_dim}\\)",
                ):
                    torch.take_along_dim(tensor, idx, dim=bad_dim)

        # 0-D input with explicit dim
        s0 = torch.tensor(5.0, device=device)
        i0 = torch.tensor(0, device=device)
        for bad_0d_dim in (0, -1):
            with self.assertRaisesRegex(
                IndexError, "Dimension specified as 0 but tensor has no dimensions"
            ):
                torch.take_along_dim(s0, i0, dim=bad_0d_dim)
        for bad_0d_oob in (1, -2):
            with self.assertRaisesRegex(
                IndexError,
                f"Dimension out of range \\(expected to be in range of \\[-1, 0\\], but got {bad_0d_oob}\\)",
            ):
                torch.take_along_dim(s0, i0, dim=bad_0d_oob)

        # Non-int dim (bool, float, str)
        for bad_dim, type_name in ((True, "bool"), (False, "bool"), (1.0, "float"), ("1", "str")):
            with self.assertRaisesRegex(
                TypeError, f"take_along_dim\\(\\): argument 'dim' must be int, not {type_name}"
            ):
                torch.take_along_dim(ti, ti_idx, dim=bad_dim)

        # Non-Tensor input, indices, out, and positional out
        with self.assertRaisesRegex(
            TypeError, "take_along_dim\\(\\): argument 'input' \\(position 1\\) must be Tensor, not list"
        ):
            torch.take_along_dim([[10, 20, 30], [40, 50, 60]], ti_idx, dim=1)
        with self.assertRaisesRegex(
            TypeError, "take_along_dim\\(\\): argument 'indices' \\(position 2\\) must be Tensor, not list"
        ):
            torch.take_along_dim(ti, [[2, 1, 0], [0, 2, 1]], dim=1)
        with self.assertRaisesRegex(
            TypeError, "take_along_dim\\(\\): argument 'input' \\(position 1\\) must be Tensor, not numpy.ndarray"
        ):
            torch.take_along_dim(np.array([[1, 2]]), ti_idx, dim=1)
        with self.assertRaisesRegex(
            TypeError, "take_along_dim\\(\\): argument 'indices' \\(position 2\\) must be Tensor, not numpy.ndarray"
        ):
            torch.take_along_dim(ti, np.array([[0, 1, 2]]), dim=1)
        with self.assertRaisesRegex(
            TypeError, "take_along_dim\\(\\): argument 'out' must be Tensor, not list"
        ):
            torch.take_along_dim(ti, ti_idx, dim=1, out=[0])
        with self.assertRaises(TypeError):
            torch.take_along_dim(ti, ti_idx, 1, torch.empty(2, 3, dtype=torch.int64, device=device))

        # Sibling index_copy dim validation (no modulo wrap or ZeroDivisionError)
        with self.assertRaisesRegex(
            IndexError, "Dimension out of range \\(expected to be in range of \\[-2, 1\\], but got 2\\)"
        ):
            torch.index_copy(
                ti, 2, torch.tensor([0], device=device), torch.tensor([[9, 9, 9]], device=device)
            )
        with self.assertRaisesRegex(
            IndexError, "Dimension out of range \\(expected to be in range of \\[-2, 1\\], but got -3\\)"
        ):
            torch.index_copy(
                ti, -3, torch.tensor([0], device=device), torch.tensor([[9, 9, 9]], device=device)
            )
        with self.assertRaises(TypeError):
            torch.index_copy(
                ti, True, torch.tensor([0], device=device), torch.tensor([[9], [9]], device=device)
            )
        self.assertEqual(
            int(
                torch.index_copy(
                    torch.tensor(5, device=device),
                    0,
                    torch.tensor([0], device=device),
                    torch.tensor(9, device=device),
                ).item()
            ),
            9,
        )
        with self.assertRaisesRegex(
            IndexError, "Dimension out of range \\(expected to be in range of \\[-1, 0\\], but got 1\\)"
        ):
            torch.index_copy(
                torch.tensor(5, device=device),
                1,
                torch.tensor([0], device=device),
                torch.tensor(9, device=device),
            )

    def test_out_and_aten_take_along_dim_out(self, device):
        ti = torch.tensor([[10, 20, 30], [40, 50, 60]], device=device)
        ti_idx = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)
        expected = [[30, 20, 10], [40, 60, 50]]

        # Public functional out=: same shape, [1] resize, [0] resize, non-contiguous, f32, dim=None
        for buf in (
            torch.empty(2, 3, dtype=torch.int64, device=device),
            torch.empty(1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(3, 2, dtype=torch.int64, device=device).t(),
        ):
            ret = torch.take_along_dim(ti, ti_idx, dim=1, out=buf)
            self.assertIs(ret, buf)
            self.assertEqual(buf.cpu().tolist(), expected)

        out_f32 = torch.empty(2, 3, dtype=torch.float32, device=device)
        self.assertIs(torch.take_along_dim(ti.float(), ti_idx, dim=1, out=out_f32), out_f32)
        self.assertEqual(out_f32.cpu().tolist(), [[30.0, 20.0, 10.0], [40.0, 60.0, 50.0]])

        out_flat = torch.empty(1, dtype=torch.int64, device=device)
        self.assertIs(
            torch.take_along_dim(ti, torch.tensor([2, 1], device=device), out=out_flat),
            out_flat,
        )
        self.assertEqual(out_flat.cpu().tolist(), [30, 20])

        # Exact dtype mismatch messages
        for src_dt, dst_dt, exp_msg in (
            (torch.int64, torch.float32, "Expected out tensor to have dtype long int, but got float instead"),
            (torch.float64, torch.float16, "Expected out tensor to have dtype double, but got c10::Half instead"),
            (torch.bool, torch.int32, "Expected out tensor to have dtype bool, but got int instead"),
            (
                torch.complex64,
                torch.bfloat16,
                "Expected out tensor to have dtype c10::complex<float>, but got c10::BFloat16 instead",
            ),
        ):
            with self.subTest(src_dt=src_dt, dst_dt=dst_dt):
                with self.assertRaisesRegex(RuntimeError, exp_msg):
                    torch.take_along_dim(
                        ti.to(src_dt),
                        ti_idx,
                        dim=1,
                        out=torch.empty(2, 3, dtype=dst_dt, device=device),
                    )

        # Autograd rejection with out= (and allowed under torch.no_grad())
        with self.assertRaisesRegex(
            RuntimeError,
            "functions with out=... arguments don't support automatic differentiation",
        ):
            torch.take_along_dim(
                ti.float().requires_grad_(True),
                ti_idx,
                dim=1,
                out=torch.empty(2, 3, device=device),
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "functions with out=... arguments don't support automatic differentiation",
        ):
            torch.take_along_dim(
                ti.float(),
                ti_idx,
                dim=1,
                out=torch.empty(2, 3, device=device, requires_grad=True),
            )
        out_ng = torch.empty(2, 3, device=device)
        with torch.no_grad():
            ret_ng = torch.take_along_dim(
                ti.float().requires_grad_(True), ti_idx, dim=1, out=out_ng
            )
        self.assertIs(ret_ng, out_ng)
        self.assertEqual(out_ng.cpu().tolist(), [[30.0, 20.0, 10.0], [40.0, 60.0, 50.0]])

        # torch.ops.aten.take_along_dim.default & .out overloads
        self.assertEqual(
            torch.ops.aten.take_along_dim.default(ti, ti_idx, 1).cpu().tolist(), expected
        )
        for buf in (
            torch.empty(2, 3, dtype=torch.int64, device=device),
            torch.empty(1, dtype=torch.int64, device=device),
        ):
            ret_a = torch.ops.aten.take_along_dim.out(ti, ti_idx, 1, out=buf)
            self.assertIs(ret_a, buf)
            self.assertEqual(buf.cpu().tolist(), expected)

        out_a_flat = torch.empty(1, dtype=torch.int64, device=device)
        self.assertIs(
            torch.ops.aten.take_along_dim.out(
                ti, torch.tensor([2, 1], device=device), out=out_a_flat
            ),
            out_a_flat,
        )
        self.assertEqual(out_a_flat.cpu().tolist(), [30, 20])

        with self.assertRaisesRegex(
            RuntimeError, "Expected out tensor to have dtype long int, but got float instead"
        ):
            torch.ops.aten.take_along_dim.out(
                ti, ti_idx, 1, out=torch.zeros(2, 3, dtype=torch.float32, device=device)
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "functions with out=... arguments don't support automatic differentiation",
        ):
            torch.ops.aten.take_along_dim.out(
                ti.float().requires_grad_(True),
                ti_idx,
                1,
                out=torch.empty(2, 3, device=device),
            )

    def test_torch_function_and_dispatch_mode(self, device):
        seen = []

        class TrackedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        ti = torch.tensor([[10, 20, 30], [40, 50, 60]], device=device)
        idx = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)

        sub_in = ti.as_subclass(TrackedTensor)
        res = torch.take_along_dim(sub_in, idx, dim=1)
        self.assertIn(torch.take_along_dim, seen)
        self.assertEqual(res.cpu().tolist(), [[30, 20, 10], [40, 60, 50]])

        seen.clear()
        sub_out = torch.empty(2, 3, dtype=torch.int64, device=device).as_subclass(TrackedTensor)
        res_out = torch.take_along_dim(ti, idx, dim=1, out=sub_out)
        self.assertIn(torch.take_along_dim, seen)
        self.assertIs(res_out, sub_out)
        self.assertEqual(sub_out.cpu().tolist(), [[30, 20, 10], [40, 60, 50]])

        # TorchDispatchMode interception of aten.take_along_dim.out
        dispatched = []

        class RecordDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                dispatched.append(str(func))
                return func(*args, **(kwargs or {}))

        buf = torch.empty(2, 3, dtype=torch.int64, device=device)
        with RecordDispatch():
            out = torch.ops.aten.take_along_dim.out(ti, idx, 1, out=buf)
        self.assertIs(out, buf)
        self.assertTrue(
            any("take_along_dim" in name or "gather" in name for name in dispatched)
        )
        self.assertEqual(buf.cpu().tolist(), [[30, 20, 10], [40, 60, 50]])

    def test_autograd_backward_including_negative_indices(self, device):
        x = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            device=device,
            requires_grad=True,
        )
        idx = torch.tensor([[0, -1, 0], [1, -2, -1]], device=device)
        y = torch.take_along_dim(x, idx, dim=1)
        weights = torch.tensor([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]], device=device)
        (y * weights).sum().backward()
        self.assertEqual(x.grad.cpu().tolist(), [[5.0, 0.0, 2.0], [0.0, 24.0, 32.0]])

        x_flat = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            device=device,
            requires_grad=True,
        )
        idx_flat = torch.tensor([5, 0, 5], dtype=torch.int32, device=device)
        y_flat = torch.take_along_dim(x_flat, idx_flat)
        (y_flat * torch.tensor([2.0, 3.0, 5.0], device=device)).sum().backward()
        self.assertEqual(x_flat.grad.cpu().tolist(), [[3.0, 0.0, 0.0], [0.0, 0.0, 7.0]])


class TestTakeAlongDimMetaAndCrossDevice(unittest.TestCase):
    def test_meta_device_contracts(self):
        m_in = torch.empty(2, 3, device="meta")
        m_idx = torch.empty(2, 2, dtype=torch.int64, device="meta")

        r1 = torch.take_along_dim(m_in, m_idx, dim=1)
        self.assertEqual(r1.device.type, "meta")
        self.assertEqual(tuple(r1.shape), (2, 2))

        r2 = torch.take_along_dim(m_in, m_idx)
        self.assertEqual(r2.device.type, "meta")
        self.assertEqual(tuple(r2.shape), (4,))

        with self.assertRaisesRegex(
            IndexError, "Dimension out of range \\(expected to be in range of \\[-2, 1\\], but got 2\\)"
        ):
            torch.take_along_dim(m_in, m_idx, dim=2)
        with self.assertRaisesRegex(
            RuntimeError, "torch.take_along_dim\\(\\): dtype of indices should be Long but got Int"
        ):
            torch.take_along_dim(m_in, torch.empty(2, 2, dtype=torch.int32, device="meta"), dim=1)

        m_out = torch.empty(1, device="meta")
        self.assertIs(torch.take_along_dim(m_in, m_idx, dim=1, out=m_out), m_out)
        self.assertEqual(tuple(m_out.shape), (2, 2))

        m_out2 = torch.empty(1, device="meta")
        self.assertIs(torch.ops.aten.take_along_dim.out(m_in, m_idx, 1, out=m_out2), m_out2)
        self.assertEqual(tuple(m_out2.shape), (2, 2))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_cross_device_rejected(self):
        with self.assertRaisesRegex(
            RuntimeError, "Expected tensor to have cpu Device, but got tensor with cuda:0 Device"
        ):
            torch.take_along_dim(
                torch.tensor([[10, 20, 30], [40, 50, 60]]),
                torch.tensor([[2, 1, 0], [0, 2, 1]], device="cuda"),
                dim=1,
            )
        with self.assertRaisesRegex(
            RuntimeError, "Expected tensor to have cuda:0 Device, but got tensor with cpu Device"
        ):
            torch.take_along_dim(
                torch.tensor([[10, 20, 30], [40, 50, 60]], device="cuda"),
                torch.tensor([[2, 1, 0], [0, 2, 1]], device="cuda"),
                dim=1,
                out=torch.empty(2, 3, dtype=torch.int64),
            )
        with self.assertRaisesRegex(
            RuntimeError, "Expected tensor to have cpu Device, but got tensor with cuda:0 Device"
        ):
            torch.take_along_dim(
                torch.tensor([[10, 20, 30]]),
                torch.tensor([0, 1], device="cuda"),
            )


instantiate_device_type_tests(
    TestTakeAlongDimContracts, globals(), only_for=("cpu", "cuda")
)

if __name__ == "__main__":
    unittest.main()
