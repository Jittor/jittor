
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
import unittest

import jittor as jt

from _helpers.devices import cuda_test_case
from _helpers.operator_unary_cases import UnaryOpCases


class TestUnaryOp(UnaryOpCases, unittest.TestCase):
    __test__ = True


class TestUnaryOpCuda(UnaryOpCases, cuda_test_case(2)):
    __test__ = True


@_test_preserve_policy(jt, 'amp_reg')
class TestUnaryOpCpuFp16(UnaryOpCases, cuda_test_case(0)):
    __test__ = True

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        super().setUp()
        self._previous_amp_reg = jt.introspection.policy.runtime.amp_reg
        _test_policy_stack.enter_context(jt.runtime.scope(amp_reg=2 | 4 | 8 | 16))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            _test_policy_stack.enter_context(jt.runtime.scope(amp_reg=self._previous_amp_reg))
            super().tearDown()


@_test_preserve_policy(jt, 'amp_reg')
class TestUnaryOpCudaFp16(UnaryOpCases, cuda_test_case(2)):
    __test__ = True

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        super().setUp()
        self._previous_amp_reg = jt.introspection.policy.runtime.amp_reg
        _test_policy_stack.enter_context(jt.runtime.scope(amp_reg=2 | 4 | 8 | 16))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            _test_policy_stack.enter_context(jt.runtime.scope(amp_reg=self._previous_amp_reg))
            super().tearDown()




class TestFloatToUint8Wrap(unittest.TestCase):
    def _check_cast(self, use_cuda):
        vals = [-1.9, -0.5, 0.0, 1.9, 2.5, 255.9, 256.0, -257.0, 300.7, -300.7]
        expected = [255, 0, 0, 1, 2, 255, 0, 255, 44, 212]
        vals_16 = [-2.0, -1.5, -0.5, 0.0, 1.5, 254.0, 256.0, -258.0, 300.0, -300.0]
        expected_16 = [254, 255, 0, 0, 1, 254, 0, 254, 44, 212]
        with jt.flag_scope(use_cuda=use_cuda):
            for dtype, arr, exp in (
                ("float32", vals, expected),
                ("float64", vals, expected),
                ("float16", vals_16, expected_16),
                ("bfloat16", vals_16, expected_16),
            ):
                x = jt.array(arr).cast(dtype)
                self.assertEqual(x.uint8().numpy().tolist(), exp)
                with jt.flag_scope(auto_flush_ops=0):
                    y = (x + 0).cast("uint8")
                    self.assertEqual(y.numpy().tolist(), exp)

    def test_float_to_uint8_wrap_cpu(self):
        self._check_cast(0)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_float_to_uint8_wrap_cuda(self):
        self._check_cast(1)


if __name__ == "__main__":
    unittest.main()
