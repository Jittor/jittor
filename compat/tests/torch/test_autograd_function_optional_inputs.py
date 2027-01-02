"""Torch custom backward may pad gradients for omitted positional defaults."""
import unittest

import numpy as np
import torch


class TestOptionalFunctionInputs(unittest.TestCase):
    def test_omitted_defaults_allow_trailing_none(self):
        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, factor=2, offset=1):
                ctx.factor = factor
                return x * factor + offset

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * ctx.factor, None, None

        for args, expected in [((), 2), ((3,), 3), ((4, 2), 4)]:
            with self.subTest(args=args):
                x = torch.tensor([1., -2.], requires_grad=True)
                Scale.apply(x, *args).sum().backward()
                np.testing.assert_array_equal(x.grad.numpy(), [expected, expected])

    def test_interior_none_preserves_later_input(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, factor, y, offset=0):
                return x + y * factor + offset

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, None, grad_output * 2, None

        x = torch.tensor([3.], requires_grad=True)
        y = torch.tensor([1.], requires_grad=True)
        Add.apply(x, 2, y).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [1.])
        np.testing.assert_array_equal(y.grad.numpy(), [2.])

    def test_non_none_extra_gradient_is_rejected(self):
        class Invalid(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, offset=0):
                return x + offset

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, None, grad_output

        x = torch.tensor([1.], requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "incorrect number of gradients"):
            Invalid.apply(x).sum().backward()

    def test_save_for_backward_preserves_none_slots(self):
        class Square(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(None, x, None)
                return x * x

            @staticmethod
            def backward(ctx, grad_output):
                left, x, right = ctx.saved_tensors
                self.assertIsNone(left)
                self.assertIsNone(right)
                return grad_output * 2 * x

        x = torch.tensor([3.], requires_grad=True)
        Square.apply(x).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [6.])

    def test_save_for_backward_rejects_non_tensor_after_none(self):
        class Invalid(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(None, x, 1)
                return x * x

        x = torch.tensor([3.], requires_grad=True)
        with self.assertRaisesRegex(TypeError, "argument 2 is of type int"):
            Invalid.apply(x)
