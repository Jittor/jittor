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
import unittest

import numpy as np

import jittor as jt


ROOT = Path(__file__).resolve().parents[3]


class TestCudnnWorkspaceLimitContract(unittest.TestCase):
    """Static guard: cuDNN ops must query cudnn_workspace_limit(), not MemInfo."""

    def test_cudnn_sources_do_not_use_mem_info_total_cuda_ram_for_workspace(self):
        cudnn_dirs = (
            ROOT / "backends/cuda/kernels/cudnn",
            ROOT / "backends/cuda/libraries/cudnn/include",
        )
        offenders = []
        for directory in cudnn_dirs:
            for path in sorted(directory.glob("*")):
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

# FP16 ConvTranspose2d (cudnn_conv_backward_x) and Conv2d forward + backward_w
# shapes that require workspace > 0 for fast cuDNN backend plans.
rng = np.random.RandomState(7)
x_t = jt.array(rng.randn(4, 64, 32, 32).astype("float32")).cast("float16")
w_t = jt.array(rng.randn(64, 64, 4, 4).astype("float32")).cast("float16")

cudnn.set_max_workspace_ratio(0.0)
y_zero = jt.nn.conv_transpose2d(x_t, w_t, stride=2, padding=1)
y_zero.sync()
jt.sync_all(True)
plans_zero = cudnn.cudnn_plan_cache_size()

cudnn.cudnn_clear_plan_cache()
cudnn.set_max_workspace_ratio(0.25)
y_default = jt.nn.conv_transpose2d(x_t, w_t, stride=2, padding=1)
y_default.sync()
jt.sync_all(True)
plans_default = cudnn.cudnn_plan_cache_size()

# Also verify Conv2d forward + backward_x + backward_w without ever querying mem_info.
x_c = jt.array(rng.randn(4, 64, 32, 32).astype("float32")).cast("float16").start_grad()
w_c = jt.array(rng.randn(64, 64, 3, 3).astype("float32")).cast("float16").start_grad()
y_c = jt.nn.conv2d(x_c, w_c, padding=1)
gx_c, gw_c = jt.grad(y_c.float32().sum(), [x_c, w_c])
jt.sync([y_c, gx_c, gw_c])
jt.sync_all(True)
plans_after_conv2d = cudnn.cudnn_plan_cache_size()

assert plans_default >= 1, (
    f"expected cuDNN backend plan under default max_workspace_ratio=0.25 "
    f"(got plans_default={plans_default}, plans_zero={plans_zero})"
)
assert plans_after_conv2d >= plans_default + 3, (
    f"expected fwd+bwdx+bwdw backend plans (got {plans_after_conv2d} vs {plans_default})"
)
np.testing.assert_allclose(
    y_default.float32().numpy(),
    y_zero.float32().numpy(),
    atol=5e-2,
    rtol=5e-2,
)
print(f"OK plans_zero={plans_zero} plans_default={plans_default} plans_after_conv2d={plans_after_conv2d}")
"""
        proc = run_python_child(["-c", code], without_torch_mode=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OK ", proc.stdout)

    def test_workspace_ratio_zero_and_default_match_cpu_reference(self):
        """Both max_workspace_ratio=0.0 and 0.25 must match CPU reference across 2D/3D convs."""
        cudnn = jt.cudnn
        self.addCleanup(cudnn.set_max_workspace_ratio, 0.25)
        self.addCleanup(cudnn.cudnn_clear_plan_cache)

        rng = np.random.RandomState(13)
        x2_np = rng.randn(2, 16, 16, 16).astype("float32")
        w2_np = rng.randn(16, 16, 3, 3).astype("float32")
        wt_np = rng.randn(16, 16, 4, 4).astype("float32")
        x3_np = rng.randn(1, 8, 4, 8, 8).astype("float32")
        w3_np = rng.randn(8, 8, 3, 3, 3).astype("float32")

        with jt.flag_scope(use_cuda=0):
            y2_ref = jt.nn.conv2d(jt.array(x2_np), jt.array(w2_np), padding=1).numpy()
            yt_ref = jt.nn.conv_transpose2d(
                jt.array(x2_np), jt.array(wt_np), stride=2, padding=1
            ).numpy()
            y3_ref = jt.nn.conv3d(jt.array(x3_np), jt.array(w3_np), padding=1).numpy()

        with jt.runtime.scope(float32_cudnn_precision="highest"):
            for ratio in (0.0, 0.25):
                with self.subTest(max_workspace_ratio=ratio):
                    cudnn.set_max_workspace_ratio(ratio)
                    cudnn.cudnn_clear_plan_cache()
                    y2 = jt.nn.conv2d(
                        jt.array(x2_np), jt.array(w2_np), padding=1
                    ).numpy()
                    yt = jt.nn.conv_transpose2d(
                        jt.array(x2_np), jt.array(wt_np), stride=2, padding=1
                    ).numpy()
                    y3 = jt.nn.conv3d(
                        jt.array(x3_np), jt.array(w3_np), padding=1
                    ).numpy()
                    np.testing.assert_allclose(y2, y2_ref, atol=2e-3, rtol=2e-3)
                    np.testing.assert_allclose(yt, yt_ref, atol=2e-3, rtol=2e-3)
                    np.testing.assert_allclose(y3, y3_ref, atol=2e-3, rtol=2e-3)


if __name__ == "__main__":
    unittest.main()
