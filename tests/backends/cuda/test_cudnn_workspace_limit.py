# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""cuDNN convolution workspace limits must not depend on eager MemInfo probing.

Deferred CUDA context creation leaves ``mem_info.total_cuda_ram`` at zero until
memory info is explicitly queried.  Computing cuDNN workspace budgets from
``mem_info.total_cuda_ram * max_workspace_ratio`` therefore collapsed the
workspace limit to zero across 2-D and 3-D cuDNN convolution ops and the
backend plan builder, rejecting every engine that needed scratch memory.
"""

from _helpers import capability as _test_capability
from _helpers.child_process import run_python_child
from pathlib import Path
from _helpers.logs import find_log_with_re
import unittest

import numpy as np

import jittor as jt


ROOT = Path(__file__).resolve().parents[3]


class TestCudnnWorkspaceLimitContract(unittest.TestCase):
    """Static guard: cuDNN ops must query cudnn_workspace_limit(), not MemInfo."""

    def test_cudnn_sources_do_not_use_mem_info_total_cuda_ram_for_workspace(self):
        cudnn_dirs = (
            ROOT / "backends/cuda/kernels/cudnn",
            ROOT / "backends/cuda/libraries/cudnn",
        )
        offenders = []
        for directory in cudnn_dirs:
            for path in sorted(directory.rglob("*")):
                if path.suffix not in (".h", ".cc", ".cu"):
                    continue
                text = path.read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), 1):
                    body = line.strip()
                    if body.startswith("//"):
                        continue
                    if "mem_info.total_cuda_ram" in body:
                        offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {body}")
        self.assertEqual(
            offenders,
            [],
            "cuDNN workspace limits must use cudnn_workspace_limit() instead of "
            "mem_info.total_cuda_ram:\n" + "\n".join(offenders),
        )


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "No CUDA found",
)
@_test_capability.library_required("cudnn", backend=jt)
class TestCudnnWorkspaceLimitRuntime(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        jt.sync_all()

    def test_fresh_process_builds_workspace_requiring_plans_without_mem_info_query(self):
        """A fresh process must get non-zero cuDNN workspace limits without calling get_mem_info()."""
        code = r"""
import ctypes
import jittor as jt
import numpy as np

# Deferred context contract: importing jittor without CUDA work must not bind a primary context.
try:
    libcuda = ctypes.CDLL("libcuda.so.1")
    ctx = ctypes.c_void_p()
    if libcuda.cuCtxGetCurrent(ctypes.byref(ctx)) == 0:
        assert ctx.value is None, f"expected deferred CUDA context before use_cuda, got {ctx.value}"
except OSError:
    pass

jt.flags.use_cuda = 1
cudnn = jt.cudnn
cudnn.cudnn_clear_plan_cache()
cudnn.set_benchmark(1)

import re
rng = np.random.RandomState(7)
x = jt.array(rng.randn(4, 64, 32, 32).astype("float32")).float16()
w = jt.array(rng.randn(64, 64, 4, 4).astype("float32")).float16()
outputs = []
for ratio in (0.0, 0.25):
    cudnn.set_max_workspace_ratio(ratio)
    with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix="cudnn_conv=100") as logs:
        y = jt.nn.conv_transpose2d(x, w, stride=2, padding=1)
        outputs.append(y.float32().numpy())
    rows = [m.groups() for line in logs if (m := re.search(
        r"cuDNN (?:plan|legacy) workspace=(\d+) limit=(\d+)", line["msg"]))]
    assert rows, "no cuDNN workspace selection"
    for workspace, limit in rows:
        assert (int(limit) > 0) == (ratio > 0), (ratio, rows)
        assert int(workspace) <= int(limit), (ratio, rows)
np.testing.assert_allclose(*outputs, atol=5e-2, rtol=5e-2)
print("OK")
"""
        proc = run_python_child(["-c", code], without_torch_mode=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_invalid_workspace_ratios(self):
        self.addCleanup(jt.cudnn.set_max_workspace_ratio, 0.25)
        for ratio in (-0.01, 1.01, float("inf"), float("-inf"), float("nan")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(
                (ValueError, RuntimeError), "workspace ratio"
            ):
                jt.cudnn.set_max_workspace_ratio(ratio)

    def test_workspace_limits_and_gradients(self):
        cudnn = jt.cudnn
        self.addCleanup(cudnn.set_max_workspace_ratio, 0.25)
        self.addCleanup(cudnn.set_benchmark, cudnn.get_benchmark())
        self.addCleanup(cudnn.cudnn_clear_plan_cache)
        self.addCleanup(cudnn.cudnn_clear_algorithm_cache)
        rng = np.random.RandomState(13)

        def run(conv, inputs, nd):
            x, w = (jt.array(a).start_grad() for a in inputs)
            if not jt.flags.use_cuda:
                y = conv(x, w, padding=1)
            elif nd == 2:
                y = cudnn.ops.cudnn_conv(x, w, 1, 1, 1, 1, 1, 1, 1, "abcd", "oihw", "")
            else:
                y = cudnn.ops.cudnn_conv3d(x, w, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, "ncdhw")
            gx, gw = jt.grad(y.sum(), [x, w])
            jt.sync([y, gx, gw])
            return [v.numpy() for v in (y, gx, gw)]

        with jt.flag_scope(auto_convert_64_to_32=0, float32_cudnn_precision="highest"):
            for nd, conv in ((2, jt.nn.conv2d), (3, jt.nn.conv3d)):
                # FP64 forces the legacy path, including both backward passes.
                for dtype in ("float32", "float64"):
                    inputs = [rng.randn(*shape).astype(dtype) for shape in (
                        (2, 8) + (8,) * nd, (8, 8) + (3,) * nd)]
                    with jt.flag_scope(use_cuda=0):
                        expected = run(conv, inputs, nd)
                    for ratio in (0.0, 0.25):
                        with self.subTest(nd=nd, dtype=dtype, ratio=ratio):
                            cudnn.set_benchmark(0)
                            cudnn.set_max_workspace_ratio(ratio)
                            cudnn.cudnn_clear_plan_cache()
                            cudnn.cudnn_clear_algorithm_cache()
                            with jt.log_capture_scope(
                                log_silent=1, log_v=0, log_vprefix="cudnn_conv=100"
                            ) as logs:
                                actual = run(conv, inputs, nd)
                            rows = find_log_with_re(
                                logs, r"cuDNN (plan|legacy) workspace=(\d+) limit=(\d+)"
                            )
                            self.assertGreaterEqual(len(rows), 3, (nd, dtype, ratio, rows))
                            for path, workspace, limit in rows:
                                if dtype == "float64":
                                    self.assertEqual(path, "legacy")
                                self.assertEqual(int(limit) > 0, ratio > 0)
                                self.assertLessEqual(int(workspace), int(limit), rows)
                            for got, want in zip(actual, expected):
                                np.testing.assert_allclose(got, want, atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
