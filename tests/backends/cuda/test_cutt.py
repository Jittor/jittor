
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2019 
#     Guoye Yang <498731903@qq.com>
#     Dun Liang <randonlang@gmail.com>. 
# All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os
import unittest
import unittest.mock
import jittor as jt
import numpy as np
from jittor import compile_extern
from _helpers.cutt import require_cutt_ops
from _helpers.logs import find_log_with_re
import copy

class TestCutt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cutt_ops = require_cutt_ops()

    @jt.flag_scope(use_cuda=1)
    def test(self):
        t = self.cutt_ops.cutt_test("213")
        assert t.data == 123


class TestCuttUnavailableIsNotSkipped(unittest.TestCase):
    """A failed cuTT build must fail, not skip.

    This is how a broken cuTT build stayed invisible: the transpose ops fall
    back to the built-in kernel and report "cutt is unavailable", so the whole
    cuTT suite skipped and the gate stayed green.
    """

    def test_load_failure_with_cuda_and_cutt_enabled_is_an_error(self):
        if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
            self.skipTest("no CUDA on this machine")
        import _helpers.cutt as helper
        raised = None
        with unittest.mock.patch.object(helper, "get_library_ops", return_value=None), \
                unittest.mock.patch.dict(os.environ, {"use_cutt": "1"}):
            os.environ.pop("JT_BUILD_USE_CUTT", None)
            try:
                helper.require_cutt_ops()
            except BaseException as exc:
                raised = exc
        # Catching BaseException rather than asserting on AssertionError is the
        # point: if the helper goes back to skipping, a SkipTest escaping an
        # assertRaises block would mark this test skipped, which is the very
        # outcome being ruled out.
        self.assertIsNotNone(raised, "a failed cuTT load raised nothing")
        self.assertNotIsInstance(
            raised, unittest.SkipTest,
            "a failed cuTT build was turned into a skip: {}".format(raised))
        self.assertIsInstance(raised, AssertionError)
        self.assertIn("build failed", str(raised))

    def test_disabled_by_env_still_skips(self):
        if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
            self.skipTest("no CUDA on this machine")
        import _helpers.cutt as helper
        with unittest.mock.patch.dict(os.environ, {"use_cutt": "0"}):
            os.environ.pop("JT_BUILD_USE_CUTT", None)
            with self.assertRaises(unittest.SkipTest):
                helper.require_cutt_ops()

    def test_prefixed_setting_takes_precedence_over_legacy_flag(self):
        # Only the build switch is under test. No CUDA library is loaded.
        import _helpers.cutt as helper
        with unittest.mock.patch.object(_test_capability, "check_accelerator") as capability, \
                unittest.mock.patch.object(helper, "get_library_ops") as load:
            capability.return_value.enabled = True
            with unittest.mock.patch.dict(os.environ, {"JT_BUILD_USE_CUTT": "0", "use_cutt": "1"}):
                with self.assertRaisesRegex(unittest.SkipTest, "disabled"):
                    helper.require_cutt_ops()
                load.assert_not_called()
            with unittest.mock.patch.dict(os.environ, {"JT_BUILD_USE_CUTT": "1", "use_cutt": "0"}):
                self.assertIs(helper.require_cutt_ops(), load.return_value)
                load.assert_called_once_with("cutt", load=True)


if __name__ == "__main__":
    unittest.main()
