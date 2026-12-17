"""Regression tests for torch.no_grad()/enable_grad() decorator return identity."""

import inspect
import unittest

import torch


class TestGradModeDecoratorIdentity(unittest.TestCase):
    def test_called_no_grad_and_enable_grad_return_python_function(self):
        @torch.no_grad()
        def infer_fn(x):
            return x + 1, torch.is_grad_enabled()

        @torch.enable_grad()
        def grad_fn(x):
            return x + 1, torch.is_grad_enabled()

        self.assertTrue(inspect.isfunction(infer_fn))
        self.assertEqual(infer_fn.__name__, "infer_fn")
        self.assertTrue(inspect.isfunction(grad_fn))
        self.assertEqual(grad_fn.__name__, "grad_fn")

        x = torch.tensor([1.0], requires_grad=True)
        out, enabled = infer_fn(x)
        self.assertFalse(enabled)
        self.assertFalse(out.requires_grad)

        with torch.no_grad():
            out2, enabled2 = grad_fn(x)
            self.assertTrue(enabled2)
            self.assertTrue(out2.requires_grad)


if __name__ == "__main__":
    unittest.main()
