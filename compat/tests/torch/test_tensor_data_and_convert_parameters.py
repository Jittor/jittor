"""Regression tests for Tensor.data requires_grad dtype guard and parameter vector utilities."""

import unittest

import numpy as np
import pytest
import torch
import torch.nn as nn

from _helpers.device_types import instantiate_device_type_tests


class TestTensorDataAndConvertParameters(unittest.TestCase):
    def test_data_set_rejects_integral_and_bool_when_requires_grad(self, device):
        for bad_dtype, values in (
            (torch.int64, [9, 8]),
            (torch.int32, [9, 8]),
            (torch.int16, [9, 8]),
            (torch.int8, [9, 8]),
            (torch.uint8, [9, 8]),
            (torch.bool, [True, False]),
        ):
            rhs = torch.tensor(values, dtype=bad_dtype, device=device)

            # nn.Parameter (requires_grad=True by default)
            param = nn.Parameter(torch.tensor([1.0, 2.0], device=device))
            before_ptr = param.data_ptr()
            with self.assertRaisesRegex(
                RuntimeError,
                "data set to a tensor that requires gradients must be floating point or complex dtype",
            ):
                param.data = rhs
            self.assertIs(param.dtype, torch.float32)
            self.assertEqual(tuple(param.shape), (2,))
            self.assertTrue(param.requires_grad)
            self.assertEqual(param.data_ptr(), before_ptr)
            np.testing.assert_array_equal(param.detach().cpu().numpy(), [1.0, 2.0])

            # Leaf tensor with requires_grad=True
            leaf = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
            with self.assertRaisesRegex(
                RuntimeError,
                "data set to a tensor that requires gradients must be floating point or complex dtype",
            ):
                leaf.data = rhs
            self.assertIs(leaf.dtype, torch.float32)
            self.assertTrue(leaf.requires_grad)

            # Non-leaf tensor with requires_grad=True
            nonleaf = leaf * 2.0
            with self.assertRaisesRegex(
                RuntimeError,
                "data set to a tensor that requires gradients must be floating point or complex dtype",
            ):
                nonleaf.data = rhs
            self.assertIs(nonleaf.dtype, torch.float32)
            self.assertTrue(nonleaf.requires_grad)

    def test_data_set_allows_float_complex_and_nograd_integral(self, device):
        for ok_dtype, values in (
            (torch.float16, [9.0, 8.0]),
            (torch.bfloat16, [9.0, 8.0]),
            (torch.float32, [9.0, 8.0]),
            (torch.float64, [9.0, 8.0]),
            (torch.complex64, [9.0 + 1.0j, 8.0 + 2.0j]),
            (torch.complex128, [9.0 + 1.0j, 8.0 + 2.0j]),
        ):
            param = nn.Parameter(torch.tensor([1.0, 2.0], device=device))
            before_ver = param._version
            param.data = torch.tensor(values, dtype=ok_dtype, device=device)
            self.assertIs(param.dtype, ok_dtype)
            self.assertTrue(param.requires_grad)
            self.assertTrue(param.is_leaf)
            self.assertEqual(param._version, before_ver)

        # Frozen Parameter and plain requires_grad=False tensor accept int64/bool.
        frozen = nn.Parameter(torch.tensor([1.0, 2.0], device=device), requires_grad=False)
        frozen.data = torch.tensor([9, 8], dtype=torch.int64, device=device)
        self.assertIs(frozen.dtype, torch.int64)
        self.assertFalse(frozen.requires_grad)
        self.assertEqual(frozen.detach().cpu().tolist(), [9, 8])

        plain = torch.tensor([1.0, 2.0], device=device)
        plain.data = torch.tensor([True, False], dtype=torch.bool, device=device)
        self.assertIs(plain.dtype, torch.bool)
        self.assertFalse(plain.requires_grad)
        self.assertEqual(plain.detach().cpu().tolist(), [True, False])

        # Non-Tensor assignment still raises TypeError.
        with self.assertRaisesRegex(TypeError, "Variable data has to be a tensor, but got list"):
            plain.data = [1.0, 2.0]

        # Shape replacement (including empty) preserves requires_grad.
        resizable = nn.Parameter(torch.tensor([1.0, 2.0], device=device))
        resizable.data = torch.empty(0, device=device)
        self.assertEqual(tuple(resizable.shape), (0,))
        self.assertTrue(resizable.requires_grad)
        resizable.data = torch.ones((2, 3), device=device)
        self.assertEqual(tuple(resizable.shape), (2, 3))
        self.assertTrue(resizable.requires_grad)

    def test_vector_to_parameters_rejects_int_and_bool_for_requires_grad(self, device):
        for vec in (
            torch.tensor([9, 8, 7, 6], dtype=torch.int64, device=device),
            torch.tensor([True, False, True, False], dtype=torch.bool, device=device),
        ):
            params = [
                nn.Parameter(torch.tensor([1.0, 2.0], device=device)),
                nn.Parameter(torch.tensor([3.0, 4.0], device=device)),
            ]
            with self.assertRaisesRegex(
                RuntimeError,
                "data set to a tensor that requires gradients must be floating point or complex dtype",
            ):
                nn.utils.vector_to_parameters(vec, params)
            self.assertIs(params[0].dtype, torch.float32)
            self.assertIs(params[1].dtype, torch.float32)
            np.testing.assert_array_equal(params[0].detach().cpu().numpy(), [1.0, 2.0])
            np.testing.assert_array_equal(params[1].detach().cpu().numpy(), [3.0, 4.0])

        # Frozen parameters accept integral vectors cleanly.
        frozen = [
            nn.Parameter(torch.tensor([1.0, 2.0], device=device), requires_grad=False),
            nn.Parameter(torch.tensor([3.0, 4.0], device=device), requires_grad=False),
        ]
        nn.utils.vector_to_parameters(torch.tensor([9, 8, 7, 6], dtype=torch.int64, device=device), frozen)
        self.assertTrue(all(p.dtype is torch.int64 for p in frozen))
        self.assertEqual([p.detach().cpu().tolist() for p in frozen], [[9, 8], [7, 6]])

        # Floating / complex vectors still succeed and preserve leaf requires_grad.
        params_c = [
            nn.Parameter(torch.tensor([1.0, 2.0], device=device)),
            nn.Parameter(torch.tensor([3.0, 4.0], device=device)),
        ]
        vec_rg = torch.tensor([9.0, 8.0, 7.0, 6.0], device=device, requires_grad=True)
        nn.utils.vector_to_parameters(vec_rg, params_c)
        self.assertTrue(all(p.requires_grad and p.is_leaf for p in params_c))
        self.assertEqual([p.detach().cpu().tolist() for p in params_c], [[9.0, 8.0], [7.0, 6.0]])

    def test_vector_to_parameters_shape_and_zero_dim_errors(self, device):
        def _params():
            return [
                nn.Parameter(torch.tensor([1.0, 2.0], device=device)),
                nn.Parameter(torch.tensor([3.0, 4.0], device=device)),
            ]

        # Short vector: second parameter gets 0-element slice -> RuntimeError (not JittorShapeError).
        with self.assertRaisesRegex(RuntimeError, r"^shape '\[2\]' is invalid for input of size 0$"):
            nn.utils.vector_to_parameters(torch.tensor([9.0, 8.0], device=device), _params())

        # Partially short vector: second parameter gets 1-element slice.
        with self.assertRaisesRegex(RuntimeError, r"^shape '\[2\]' is invalid for input of size 1$"):
            nn.utils.vector_to_parameters(torch.tensor([9.0, 8.0, 7.0], device=device), _params())

        # Short vector against 0-D scalar parameter -> shape '[]'.
        with self.assertRaisesRegex(RuntimeError, r"^shape '\[\]' is invalid for input of size 0$"):
            nn.utils.vector_to_parameters(
                torch.empty(0, device=device),
                [nn.Parameter(torch.tensor(3.0, device=device))],
            )

        # 2-D vector: vec[0:2] has shape (2, 2) -> numel 4 != 2.
        with self.assertRaisesRegex(RuntimeError, r"^shape '\[2\]' is invalid for input of size 4$"):
            nn.utils.vector_to_parameters(
                torch.arange(4.0, device=device).reshape(2, 2), _params()
            )

        # 2-D non-contiguous vector with matching numel raises view stride RuntimeError.
        with self.assertRaisesRegex(RuntimeError, "view size is not compatible"):
            nn.utils.vector_to_parameters(
                torch.arange(4.0, device=device).reshape(2, 2).t(),
                [nn.Parameter(torch.zeros(4, device=device))],
            )

        # 0-D vector with non-empty parameters raises IndexError matching PyTorch.
        with self.assertRaisesRegex(IndexError, r"^slice\(\) cannot be applied to a 0-dim tensor\.$"):
            nn.utils.vector_to_parameters(torch.tensor(1.0, device=device), _params())

        # 0-D vector with empty parameters returns None without error.
        self.assertIsNone(nn.utils.vector_to_parameters(torch.tensor(1.0, device=device), []))

        # Non-Tensor vector raises TypeError.
        with self.assertRaisesRegex(TypeError, "expected torch.Tensor, but got: list"):
            nn.utils.vector_to_parameters([9.0, 8.0], _params())
        with self.assertRaisesRegex(TypeError, "expected torch.Tensor, but got: NoneType"):
            nn.utils.vector_to_parameters(None, _params())

    def test_convert_parameters_valid_shapes_generators_and_noncontig_p2v(self, device):
        # Scalar + 1-D + empty + strided 1-D vector round-trip and generator single-pass consumption.
        p_empty = nn.Parameter(torch.empty(0, device=device))
        p_scalar = nn.Parameter(torch.tensor(3.0, device=device))
        p_mat = nn.Parameter(torch.zeros((2, 2), device=device))

        gen = iter([p_empty, p_scalar, p_mat])
        nn.utils.vector_to_parameters(torch.tensor([9.0, 1.0, 2.0, 3.0, 4.0], device=device), gen)
        self.assertEqual(list(gen), [])
        self.assertEqual(tuple(p_empty.shape), (0,))
        self.assertEqual(tuple(p_scalar.shape), ())
        self.assertEqual(p_scalar.detach().cpu().tolist(), 9.0)
        self.assertEqual(p_mat.detach().cpu().tolist(), [[1.0, 2.0], [3.0, 4.0]])

        flat = nn.utils.parameters_to_vector(p for p in (p_empty, p_scalar, p_mat))
        self.assertEqual(flat.detach().cpu().tolist(), [9.0, 1.0, 2.0, 3.0, 4.0])

        # Strided 1-D vector with compatible strides succeeds.
        p_strided = nn.Parameter(torch.zeros((2, 2), device=device))
        nn.utils.vector_to_parameters(torch.arange(8.0, device=device)[::2], [p_strided])
        self.assertEqual(p_strided.detach().cpu().tolist(), [[0.0, 2.0], [4.0, 6.0]])

        # parameters_to_vector rejects empty iterable and non-contiguous parameter cleanly.
        with self.assertRaisesRegex(ValueError, "expected a non-empty list of Tensors"):
            nn.utils.parameters_to_vector([])
        with self.assertRaisesRegex(RuntimeError, "view size is not compatible"):
            nn.utils.parameters_to_vector([torch.arange(4.0, device=device).reshape(2, 2).t()])


instantiate_device_type_tests(TestTensorDataAndConvertParameters, globals())


def test_data_set_and_module_type_reject_same_integral_requires_grad_contract():
    mod = nn.Linear(2, 2)
    with pytest.raises(
        RuntimeError,
        match="data set to a tensor that requires gradients must be floating point or complex dtype",
    ):
        mod.type(torch.int64)
    with pytest.raises(
        RuntimeError,
        match="data set to a tensor that requires gradients must be floating point or complex dtype",
    ):
        mod.weight.data = torch.zeros((2, 2), dtype=torch.int64)
    assert mod.weight.dtype == torch.float32
    assert mod.bias.dtype == torch.float32
