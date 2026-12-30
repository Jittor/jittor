"""In-place logical operators use the original allocation and destination dtype."""

import unittest

import torch
from _helpers.device_types import instantiate_device_type_tests


class TestLogicalInplace(unittest.TestCase):
    def test_binary_broadcast_truth_and_aliases(self, device):
        for name, expected in (
            ("logical_and_", [[0, 0, 1], [1, 0, 0]]),
            ("logical_or_", [[1, 1, 1], [1, 0, 1]]),
            ("logical_xor_", [[1, 1, 0], [0, 0, 1]]),
        ):
            for dtype in (torch.bool, torch.int32, torch.float32):
                with self.subTest(name=name, dtype=dtype):
                    x = torch.tensor([[0, 2, -3], [4, 0, 0]], dtype=dtype, device=device)
                    other = torch.tensor([2, 0, -4], dtype=torch.int64, device=device)
                    view = x.view(-1)
                    ptr, version = x.data_ptr(), x._version
                    self.assertIs(getattr(x, name)(other), x)
                    self.assertEqual(x._version, version + 1)
                    self.assertEqual(x.data_ptr(), ptr)
                    self.assertEqual(x.device.type, device)
                    self.assertIs(x.dtype, dtype)
                    self.assertEqual(x.cpu().tolist(), expected)
                    self.assertEqual(view.cpu().tolist(), expected[0] + expected[1])

    def test_unary_preserves_boolean_and_integer_semantics(self, device):
        x = torch.tensor([True, False], device=device)
        self.assertIs(x.bitwise_not_(), x)
        self.assertEqual(x.cpu().tolist(), [False, True])
        y = torch.tensor([-2147483648, -1, 0, 5], dtype=torch.int32, device=device)
        before = y.clone()
        self.assertIs(y.bitwise_not_(), y)
        self.assertEqual(y.cpu().tolist(), [2147483647, 0, -1, -6])
        self.assertEqual(before.cpu().tolist(), [-2147483648, -1, 0, 5])
        self.assertIs(y.logical_not_(), y)
        self.assertIs(y.dtype, torch.int32)
        self.assertEqual(y.cpu().tolist(), [0, 1, 0, 0])

    def test_invalid_operands_leave_storage_unchanged(self, device):
        x = torch.tensor([0.0, -2.0], device=device)
        version = x._version
        with self.assertRaisesRegex(RuntimeError, "broadcast shape"):
            x.logical_or_(torch.ones((2, 2), device=device))
        with self.assertRaises(TypeError):
            x.logical_and_(1)
        with self.assertRaises(NotImplementedError):
            x.bitwise_not_()
        self.assertEqual(x._version, version)
        self.assertEqual(x.cpu().tolist(), [0.0, -2.0])

    def test_view_writes_and_leaf_guard(self, device):
        x = torch.tensor([0.0, -2.0, 0.0, 8.0], device=device)
        view = x[1:3]
        self.assertIs(view.logical_not_(), view)
        self.assertEqual(x.cpu().tolist(), [0.0, 0.0, 1.0, 8.0])
        leaf = torch.tensor([0.0, 2.0], device=device, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "leaf"):
            leaf.logical_not_()
        self.assertEqual(leaf.detach().cpu().tolist(), [0.0, 2.0])


instantiate_device_type_tests(TestLogicalInplace, globals())
