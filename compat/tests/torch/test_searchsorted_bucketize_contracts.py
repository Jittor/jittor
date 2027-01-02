"""Contract tests for torch.searchsorted and torch.bucketize (sorter, side/right, dtypes, args)."""
import unittest

import numpy as np
import torch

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


class TestSearchsortedBucketizeContracts(unittest.TestCase):
    def test_searchsorted_sorter_functional(self, device):
        unsorted = torch.tensor([5, 1, 7, 3], device=device)
        sorter = torch.tensor([1, 3, 0, 2], device=device)

        self.assertEqual(
            torch.searchsorted(
                unsorted, torch.tensor([2, 3, 6, 8], device=device), sorter=sorter
            ).cpu().tolist(),
            [1, 1, 3, 4],
        )
        self.assertEqual(
            torch.searchsorted(
                unsorted,
                torch.tensor([1, 3, 5, 7], device=device),
                right=True,
                sorter=sorter,
            ).cpu().tolist(),
            [1, 2, 3, 4],
        )
        self.assertEqual(
            torch.searchsorted(
                unsorted,
                torch.tensor([1, 3, 5, 7], device=device),
                side="right",
                sorter=sorter,
            ).cpu().tolist(),
            [1, 2, 3, 4],
        )

        # 2D and 3D batched sorter
        b2 = torch.tensor([[5, 1, 7, 3], [8, 2, 6, 4]], device=device)
        q2 = torch.tensor([[2, 3], [3, 5]], device=device)
        s2 = torch.tensor([[1, 3, 0, 2], [1, 3, 2, 0]], device=device)
        self.assertEqual(
            torch.searchsorted(b2, q2, sorter=s2).cpu().tolist(),
            [[1, 1], [1, 2]],
        )
        self.assertEqual(
            torch.searchsorted(b2.unsqueeze(0), q2.unsqueeze(0), sorter=s2.unsqueeze(0)).cpu().tolist(),
            [[[1, 1], [1, 2]]],
        )

        # Non-contiguous sorted_sequence and non-contiguous sorter
        nc_sorter = torch.tensor([1, 9, 3, 9, 0, 9, 2], device=device)[::2]
        self.assertEqual(
            torch.searchsorted(
                unsorted, torch.tensor([2, 6], device=device), sorter=nc_sorter
            ).cpu().tolist(),
            [1, 3],
        )
        self.assertEqual(
            torch.searchsorted(
                torch.tensor([[5, 1, 7, 3], [8, 2, 6, 4]], device=device).t(),
                torch.tensor([[2, 3], [3, 5], [1, 2], [4, 5]], device=device),
                sorter=torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]], device=device),
            ).cpu().tolist(),
            [[0, 0], [2, 2], [0, 0], [1, 2]],
        )

        # Duplicates with right=True
        self.assertEqual(
            torch.searchsorted(
                torch.tensor([1, 3, 3, 5], device=device),
                torch.tensor([3, 4], device=device),
                right=True,
                sorter=torch.tensor([0, 2, 1, 3], device=device),
            ).cpu().tolist(),
            [3, 3],
        )

        # 0-D tensor query and Python scalar query with sorter
        r0 = torch.searchsorted(unsorted, torch.tensor(4, device=device), sorter=sorter)
        self.assertEqual(tuple(r0.shape), ())
        self.assertTrue(r0.dtype == torch.int64)
        self.assertEqual(int(r0.item()), 2)

        r_scalar = torch.searchsorted(unsorted, 4, sorter=sorter)
        self.assertEqual(tuple(r_scalar.shape), ())
        self.assertEqual(int(r_scalar.item()), 2)

        # out= and out_int32=True with sorter
        out64 = torch.zeros(2, dtype=torch.int64, device=device)
        ret64 = torch.searchsorted(
            unsorted, torch.tensor([2, 6], device=device), sorter=sorter, out=out64
        )
        self.assertIs(ret64, out64)
        self.assertEqual(out64.cpu().tolist(), [1, 3])

        out32 = torch.zeros(2, dtype=torch.int32, device=device)
        ret32 = torch.searchsorted(
            unsorted,
            torch.tensor([2, 6], device=device),
            sorter=sorter,
            out_int32=True,
            out=out32,
        )
        self.assertIs(ret32, out32)
        self.assertTrue(out32.dtype == torch.int32)
        self.assertEqual(out32.cpu().tolist(), [1, 3])

        # Empty boundaries & empty queries with sorter
        self.assertEqual(
            torch.searchsorted(
                torch.tensor([], device=device),
                torch.tensor([1, 2], device=device),
                sorter=torch.tensor([], dtype=torch.int64, device=device),
            ).cpu().tolist(),
            [0, 0],
        )
        self.assertEqual(
            torch.searchsorted(
                torch.empty((2, 0), device=device),
                torch.ones((2, 3), device=device),
                sorter=torch.empty((2, 0), dtype=torch.int64, device=device),
            ).cpu().tolist(),
            [[0, 0, 0], [0, 0, 0]],
        )
        self.assertEqual(
            torch.searchsorted(
                unsorted,
                torch.tensor([], dtype=torch.int64, device=device),
                sorter=sorter,
            ).cpu().tolist(),
            [],
        )

        # All real numeric dtypes with sorter
        for dt in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            with self.subTest(dtype=dt):
                seq = torch.tensor([5, 1, 7, 3], dtype=dt, device=device)
                vals = torch.tensor([2, 3, 6, 8], dtype=dt, device=device)
                self.assertEqual(
                    torch.searchsorted(seq, vals, sorter=sorter).cpu().tolist(),
                    [1, 1, 3, 4],
                )

    def test_searchsorted_sorter_validation(self, device):
        unsorted = torch.tensor([5, 1, 7, 3], device=device)
        q = torch.tensor([2], device=device)

        # Shape mismatches
        for bad_sorter in (
            torch.tensor([1, 3], device=device),
            torch.tensor([[1, 3, 0, 2]], device=device),
            torch.tensor(0, device=device),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "torch.searchsorted\\(\\): boundary and sorter must have the same size"
            ):
                torch.searchsorted(unsorted, q, sorter=bad_sorter)

        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): boundary and sorter must have the same size"
        ):
            torch.searchsorted(
                torch.tensor([[5, 1, 7, 3], [8, 2, 6, 4]], device=device),
                torch.tensor([[2, 3], [3, 5]], device=device),
                sorter=torch.tensor([1, 3, 0, 2], device=device),
            )
        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): boundary and sorter must have the same size"
        ):
            torch.searchsorted(
                torch.empty((2, 0), device=device),
                torch.ones((2, 3), device=device),
                sorter=torch.empty((3, 0), dtype=torch.int64, device=device),
            )

        # Non-int64 sorter dtypes (including on empty boundaries)
        for bad_dtype, expected_name in (
            (torch.int32, "Int"),
            (torch.float32, "Float"),
            (torch.float64, "Double"),
            (torch.float16, "Half"),
            (torch.bfloat16, "BFloat16"),
            (torch.bool, "Bool"),
            (torch.uint8, "Byte"),
            (torch.int8, "Char"),
            (torch.int16, "Short"),
        ):
            with self.subTest(bad_dtype=bad_dtype):
                bad_sorter = torch.tensor([1, 0, 1, 0], dtype=bad_dtype, device=device)
                with self.assertRaisesRegex(
                    RuntimeError,
                    f"torch.searchsorted\\(\\): sorter must be a tensor of long dtype but got dtype {expected_name}",
                ):
                    torch.searchsorted(unsorted, q, sorter=bad_sorter)

        with self.assertRaisesRegex(
            RuntimeError,
            "torch.searchsorted\\(\\): sorter must be a tensor of long dtype but got dtype Int",
        ):
            torch.searchsorted(
                torch.tensor([], device=device),
                torch.tensor([1.0], device=device),
                sorter=torch.tensor([], dtype=torch.int32, device=device),
            )

        # Negative and out-of-range sorter indices (including with empty values)
        for bad_idx in (
            torch.tensor([-1, 0, 1, 2], device=device),
            torch.tensor([0, 1, 2, 4], device=device),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "torch.searchsorted\\(\\): sorter index out of range"
            ):
                torch.searchsorted(unsorted, q, sorter=bad_idx)
            with self.assertRaisesRegex(
                RuntimeError, "torch.searchsorted\\(\\): sorter index out of range"
            ):
                torch.searchsorted(
                    unsorted,
                    torch.tensor([], dtype=torch.int64, device=device),
                    sorter=bad_idx,
                )

        # Non-tensor sorter raises TypeError
        with self.assertRaisesRegex(
            TypeError, "searchsorted\\(\\) received an invalid combination of arguments"
        ):
            torch.searchsorted(unsorted, q, sorter=[1, 3, 0, 2])

    def test_searchsorted_side_and_right_contracts(self, device):
        b = torch.tensor([1, 3, 5, 7], device=device)
        v = torch.tensor([1, 3, 5], device=device)

        self.assertEqual(torch.searchsorted(b, v, side="left").cpu().tolist(), [0, 1, 2])
        self.assertEqual(torch.searchsorted(b, v, side="right").cpu().tolist(), [1, 2, 3])
        self.assertEqual(torch.searchsorted(b, v, right=True, side=None).cpu().tolist(), [1, 2, 3])
        self.assertEqual(torch.searchsorted(b, v, right=True, side="right").cpu().tolist(), [1, 2, 3])
        self.assertEqual(torch.searchsorted(b, v, right=False, side="left").cpu().tolist(), [0, 1, 2])
        self.assertEqual(torch.searchsorted(b, v, right=False, side="right").cpu().tolist(), [1, 2, 3])

        with self.assertRaisesRegex(
            RuntimeError,
            "torch.searchsorted\\(\\): side can only be 'left' or 'right' but got middle",
        ):
            torch.searchsorted(b, v, side="middle")

        with self.assertRaisesRegex(
            RuntimeError,
            "torch.searchsorted\\(\\): side and right can't be set to opposites, "
            "got side of left while right was True",
        ):
            torch.searchsorted(b, v, right=True, side="left")

        with self.assertRaisesRegex(
            TypeError, "searchsorted\\(\\) received an invalid combination of arguments"
        ):
            torch.searchsorted(b, v, side=123)

    def test_effective_bool_and_complex_dtype_contracts(self, device):
        kernel = "searchsorted_out_cuda" if device == "cuda" else "searchsorted_out_cpu"

        # Effective bool rejected
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'Bool\''
        ):
            torch.searchsorted(
                torch.tensor([False, True, True], device=device),
                torch.tensor([False, True], device=device),
            )
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'Bool\''
        ):
            torch.searchsorted(torch.tensor([False, True], device=device), True)
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'Bool\''
        ):
            torch.bucketize(
                torch.tensor([False, True], device=device),
                torch.tensor([False, True], device=device),
            )

        # Effective complex64 / complex128 rejected
        for cdt, cname in ((torch.complex64, "ComplexFloat"), (torch.complex128, "ComplexDouble")):
            with self.assertRaisesRegex(
                NotImplementedError, f'"{kernel}" not implemented for \'{cname}\''
            ):
                torch.searchsorted(
                    torch.tensor([1 + 0j, 3 + 0j], dtype=cdt, device=device),
                    torch.tensor([2 + 0j], dtype=cdt, device=device),
                )
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'ComplexFloat\''
        ):
            torch.searchsorted(torch.tensor([1, 3, 5], device=device), 1 + 0j)
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'ComplexFloat\''
        ):
            torch.searchsorted(
                torch.tensor([1.0, 3.0], device=device),
                torch.tensor([2 + 0j], dtype=torch.complex64, device=device),
            )
        with self.assertRaisesRegex(
            NotImplementedError, f'"{kernel}" not implemented for \'ComplexFloat\''
        ):
            torch.bucketize(
                torch.tensor([2 + 0j], dtype=torch.complex64, device=device),
                torch.tensor([1 + 0j, 3 + 0j], dtype=torch.complex64, device=device),
            )

        # Bool promoted with int/float remains valid
        self.assertEqual(
            torch.searchsorted(
                torch.tensor([False, True], device=device),
                torch.tensor([0, 2], device=device),
            ).cpu().tolist(),
            [0, 2],
        )
        self.assertEqual(
            torch.searchsorted(
                torch.tensor([0, 1], device=device),
                torch.tensor([False, True], device=device),
            ).cpu().tolist(),
            [0, 1],
        )
        self.assertEqual(
            int(torch.searchsorted(torch.tensor([False, True], device=device), 1).item()),
            1,
        )
        self.assertEqual(
            int(torch.searchsorted(torch.tensor([1, 3, 5], device=device), True).item()),
            0,
        )
        self.assertEqual(
            torch.bucketize(
                torch.tensor([0, 2], device=device),
                torch.tensor([False, True], device=device),
            ).cpu().tolist(),
            [0, 2],
        )

    def test_bucketize_and_searchsorted_argument_contracts(self, device):
        b = torch.tensor([1, 3, 5, 7], device=device)
        unsorted = torch.tensor([5, 1, 7, 3], device=device)
        sorter = torch.tensor([1, 3, 0, 2], device=device)

        # bucketize controls
        self.assertEqual(
            torch.bucketize(torch.tensor([0, 4, 8], device=device), b).cpu().tolist(),
            [0, 2, 4],
        )
        self.assertEqual(
            torch.bucketize(input=torch.tensor([0, 4], device=device), boundaries=b).cpu().tolist(),
            [0, 2],
        )
        self.assertEqual(int(torch.bucketize(3.5, b).item()), 2)
        self.assertEqual(int(torch.bucketize(self=3.5, boundaries=b).item()), 2)

        # bucketize rejects unsupported kwargs, non-bool flags, positional flags, and non-tensor args
        for bad_call in (
            lambda: torch.bucketize(torch.tensor([2, 6], device=device), unsorted, sorter=sorter),
            lambda: torch.bucketize(torch.tensor([1, 4], device=device), b, side="right"),
            lambda: torch.bucketize(torch.tensor([0, 4], device=device), b, foo=1),
            lambda: torch.bucketize(torch.tensor([1, 4], device=device), b, right=1),
            lambda: torch.bucketize(torch.tensor([1, 4], device=device), b, out_int32=1),
            lambda: torch.bucketize(torch.tensor([1, 4], device=device), b, True),
            lambda: torch.bucketize([0, 4], b),
            lambda: torch.bucketize(torch.tensor([0, 4], device=device), [1, 3, 5]),
            lambda: torch.bucketize(torch.tensor([2], device=device), b, out=[0]),
            lambda: torch.bucketize(input=3.5, boundaries=b),
        ):
            with self.assertRaisesRegex(
                TypeError, "bucketize\\(\\) received an invalid combination of arguments"
            ):
                bad_call()

        # bucketize rejects non-1D boundaries
        with self.assertRaisesRegex(
            RuntimeError, "boundaries tensor must be 1 dimension, but got dim\\(2\\)"
        ):
            torch.bucketize(
                torch.tensor([0, 4, 8], device=device),
                torch.tensor([[1, 3], [5, 7]], device=device),
            )
        with self.assertRaisesRegex(
            RuntimeError, "boundaries tensor must be 1 dimension, but got dim\\(0\\)"
        ):
            torch.bucketize(
                torch.tensor([0, 4], device=device),
                torch.tensor(3, device=device),
            )

        # searchsorted valid keyword & scalar calls
        self.assertEqual(
            torch.searchsorted(sorted_sequence=b, input=torch.tensor([0, 4], device=device)).cpu().tolist(),
            [0, 2],
        )
        self.assertEqual(int(torch.searchsorted(b, 4).item()), 2)
        self.assertEqual(int(torch.searchsorted(b, self=3.5).item()), 2)
        self.assertEqual(int(torch.searchsorted(sorted_sequence=b, self=3.5).item()), 2)

        # searchsorted rejects list/ndarray, values=, non-bool flags, positional flags, bad out=, input=<scalar>
        for bad_call in (
            lambda: torch.searchsorted([1, 3, 5], [0, 4]),
            lambda: torch.searchsorted(np.array([1, 3, 5]), np.array([0, 4])),
            lambda: torch.searchsorted(b, values=torch.tensor([0, 4], device=device)),
            lambda: torch.searchsorted(b, torch.tensor([1, 3], device=device), right=1),
            lambda: torch.searchsorted(b, torch.tensor([1, 3], device=device), out_int32=1),
            lambda: torch.searchsorted(b, torch.tensor([1, 3], device=device), True),
            lambda: torch.searchsorted(b, torch.tensor([2], device=device), out=[0]),
            lambda: torch.searchsorted(sorted_sequence=b, input=3.5),
        ):
            with self.assertRaisesRegex(
                TypeError, "searchsorted\\(\\) received an invalid combination of arguments"
            ):
                bad_call()

        # 0-D sorted_sequence error
        with self.assertRaisesRegex(
            RuntimeError,
            "torch.searchsorted\\(\\): boundaries tensor should have positive dimension, but got 0 dimension",
        ):
            torch.searchsorted(torch.tensor(3, device=device), torch.tensor([1, 2], device=device))

        # requires_grad inputs produce non-grad integer outputs and accept integer out=
        seq_g = torch.tensor([1.0, 3.0, 5.0], device=device, requires_grad=True)
        q_g = torch.tensor([2.0], device=device, requires_grad=True)
        res = torch.searchsorted(seq_g, q_g)
        self.assertFalse(res.requires_grad)
        self.assertIsNone(res.grad_fn)
        self.assertEqual(res.cpu().tolist(), [1])

        out_i64 = torch.zeros(1, dtype=torch.int64, device=device)
        self.assertIs(torch.searchsorted(seq_g, q_g, out=out_i64), out_i64)
        self.assertEqual(out_i64.cpu().tolist(), [1])
        self.assertIs(torch.bucketize(q_g, seq_g, out=out_i64), out_i64)
        self.assertEqual(out_i64.cpu().tolist(), [1])

        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): output tensor's dtype is wrong"
        ):
            torch.searchsorted(
                seq_g.detach(),
                q_g.detach(),
                out=torch.zeros(1, device=device, requires_grad=True),
            )

    def test_torch_function_dispatch(self, device):
        seen = []

        class TrackedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        b = torch.tensor([5, 1, 7, 3], device=device).as_subclass(TrackedTensor)
        q = torch.tensor([2, 6], device=device).as_subclass(TrackedTensor)
        s = torch.tensor([1, 3, 0, 2], device=device)
        r_ss = torch.searchsorted(b, q, sorter=s)
        self.assertIn(torch.searchsorted, seen)
        self.assertEqual(r_ss.cpu().tolist(), [1, 3])

        seen.clear()
        b_sorted = torch.tensor([1, 3, 5, 7], device=device).as_subclass(TrackedTensor)
        r_bk = torch.bucketize(q, b_sorted)
        self.assertIn(torch.bucketize, seen)
        self.assertEqual(r_bk.cpu().tolist(), [1, 3])


class TestSearchsortedBucketizeMetaAndCrossDevice(unittest.TestCase):
    def test_meta_device_contracts(self):
        m_seq = torch.empty(4, device="meta")
        m_val = torch.empty(2, device="meta")
        m_sorter = torch.empty(4, dtype=torch.int64, device="meta")

        r1 = torch.searchsorted(m_seq, m_val)
        self.assertEqual(r1.device.type, "meta")
        self.assertEqual(tuple(r1.shape), (2,))
        self.assertEqual(r1.dtype, torch.int64)

        r2 = torch.searchsorted(m_seq, m_val, sorter=m_sorter, out_int32=True)
        self.assertEqual(r2.device.type, "meta")
        self.assertEqual(tuple(r2.shape), (2,))
        self.assertEqual(r2.dtype, torch.int32)

        m_out = torch.empty(2, dtype=torch.int64, device="meta")
        self.assertIs(torch.searchsorted(m_seq, m_val, out=m_out), m_out)

        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): boundary and sorter must have the same size"
        ):
            torch.searchsorted(m_seq, m_val, sorter=torch.empty(2, dtype=torch.int64, device="meta"))

        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): side and right can't be set to opposites"
        ):
            torch.searchsorted(m_seq, m_val, right=True, side="left")

        r_bk = torch.bucketize(m_val, m_seq)
        self.assertEqual(r_bk.device.type, "meta")
        self.assertEqual(tuple(r_bk.shape), (2,))
        self.assertEqual(r_bk.dtype, torch.int64)

        # Meta allows bool/complex shape inference matching PyTorch
        r_bool = torch.searchsorted(
            torch.empty(4, dtype=torch.bool, device="meta"),
            torch.empty(2, dtype=torch.bool, device="meta"),
        )
        self.assertEqual(r_bool.device.type, "meta")
        self.assertEqual(tuple(r_bool.shape), (2,))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_cross_device_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
            torch.searchsorted(torch.tensor([1, 3, 5]), torch.tensor([2], device="cuda"))
        with self.assertRaisesRegex(
            RuntimeError, "torch.searchsorted\\(\\): sorter and boundary tensors should have same device type"
        ):
            torch.searchsorted(
                torch.tensor([5, 1, 7, 3], device="cuda"),
                torch.tensor([2], device="cuda"),
                sorter=torch.tensor([1, 3, 0, 2]),
            )
        with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
            torch.bucketize(torch.tensor([2], device="cuda"), torch.tensor([1, 3, 5]))
        with self.assertRaisesRegex(RuntimeError, "Expected all tensors to be on the same device"):
            torch.searchsorted(
                torch.tensor([1, 3, 5], device="cuda"),
                torch.tensor([2], device="cuda"),
                out=torch.zeros(1, dtype=torch.int64),
            )


instantiate_device_type_tests(
    TestSearchsortedBucketizeContracts, globals(), only_for=("cpu", "cuda")
)

if __name__ == "__main__":
    unittest.main()
