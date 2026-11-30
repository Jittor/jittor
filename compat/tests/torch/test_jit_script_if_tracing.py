"""Conditional JIT decoration must preserve eager calls, not fake scripting."""
import unittest
from unittest.mock import patch

import torch


class TestScriptIfTracing(unittest.TestCase):
    def test_exports_and_metadata(self):
        def original(value, *, scale=2):
            """Original docs."""
            return value * scale
        wrapped = torch.jit._script_if_tracing(original)
        self.assertIsNot(wrapped, original)
        self.assertIs(torch.jit._script_if_tracing, torch.jit.script_if_tracing)
        self.assertIs(wrapped.__wrapped__, original)
        self.assertIs(getattr(wrapped, "__original_fn"), original)
        self.assertIs(getattr(wrapped, "__script_if_tracing_wrapper"), True)
        self.assertEqual(wrapped.__name__, original.__name__)
        self.assertEqual(wrapped.__doc__, original.__doc__)
        self.assertEqual(wrapped(3, scale=4), 12)

    def test_real_eager_tensor_call(self):
        @torch.jit._script_if_tracing
        def calculate(value):
            return value * 2 + 1
        value = torch.tensor([1.0, 2.0])
        result = calculate(value)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.tolist(), [3.0, 5.0])
        self.assertEqual(value.tolist(), [1.0, 2.0])

    def test_return_identity_mutation_and_exactly_one_call(self):
        calls = []
        @torch.jit._script_if_tracing
        def append(value, item):
            calls.append(item)
            value.append(item)
            return value
        value = []
        self.assertIs(append(value, 3), value)
        self.assertEqual(value, [3])
        self.assertEqual(calls, [3])

    def test_original_exception_identity(self):
        error = ValueError("original error")
        @torch.jit._script_if_tracing
        def fail():
            raise error
        with self.assertRaises(ValueError) as caught:
            fail()
        self.assertIs(caught.exception, error)

    def test_signature_errors_propagate(self):
        @torch.jit._script_if_tracing
        def one(value):
            return value
        with self.assertRaises(TypeError):
            one()
        with self.assertRaises(TypeError):
            one(1, 2)

    def test_actual_script_request_is_rejected(self):
        @torch.jit._script_if_tracing
        def identity(value):
            return value
        with self.assertRaisesRegex(NotImplementedError, "TorchScript compilation"):
            torch.jit.script(identity)
        with self.assertRaisesRegex(NotImplementedError, "TorchScript compilation"):
            torch.jit.script()(identity)

    def test_actual_trace_request_is_rejected(self):
        @torch.jit._script_if_tracing
        def identity(value):
            return value
        with self.assertRaisesRegex(NotImplementedError, "TorchScript compilation"):
            torch.jit.trace(identity, ())
        with self.assertRaisesRegex(NotImplementedError, "TorchScript compilation"):
            torch.jit.trace_module(identity, ())

    def test_conditional_non_eager_branches_refuse_before_call(self):
        # Controlled state predicates exercise the refusal branch, not a real
        # tracing capability or downstream collection result.
        calls = []
        wrapped = torch.jit._script_if_tracing(lambda: calls.append(1))
        for predicate in ("is_tracing", "is_scripting"):
            with self.subTest(predicate=predicate):
                with patch.object(torch.jit, predicate, return_value=True):
                    with self.assertRaisesRegex(NotImplementedError, "TorchScript compilation"):
                        wrapped()
        self.assertEqual(calls, [])

    def test_normal_eager_state_and_public_decorator(self):
        self.assertFalse(torch.jit.is_tracing())
        self.assertFalse(torch.jit.is_scripting())
        fn = torch.jit.script_if_tracing(lambda value: value)
        value = object()
        self.assertIs(fn(value), value)


if __name__ == "__main__":
    unittest.main()
