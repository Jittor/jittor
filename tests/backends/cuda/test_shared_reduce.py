# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""SharedReducePass: optional block-wide warp/shared-memory hybrid reduction.

The pass rewrites the per-thread ``atomicAdd`` that ends a CUDA reduction into

    acc = shared_reduce<T, shared_reduce_add>(acc);
    if (threadIdx.x == 0) atomicAdd(&yp[yid], acc);

so one block writes its output once instead of once per thread. It first
re-plans the thread ranges (``apply_reduce_thread_order``) so that a block
covers whole reduced dimensions, which is what makes the block-wide fold legal.

Level 4 uses warp shuffles for local folds and shared memory only for one partial
per warp. Tests pin the default warp path, the opt-in block path, and its
one-global-write contract. Measurements live in
https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-performance-engineering/references/cuda-kernel-proofs.md.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy

from _helpers import capability as _test_capability
import os
import unittest

import numpy as np

import jittor as jt
from jittor_utils.backend_resources import backend_root


@_test_preserve_policy(jt, 'para_opt_level', 'use_cuda')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No cuda found")
class TestSharedReduce(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._use_cuda = jt.introspection.policy.runtime.use_cuda
        self._level = jt.introspection.policy.runtime.para_opt_level
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=self._level))
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._use_cuda))

    def _reduce(self, shape, dims, tag, **options):
        """Run one reduction and return (generated source, relative error)."""
        value = np.random.RandomState(abs(hash((shape, dims))) % 2**31)
        value = value.randn(*shape).astype("float32")
        x = jt.array(value, dtype="float32")
        x.sync()
        # a compile option nothing reads, so that each case gets its own kernel
        # instead of the one an earlier case with another para_opt_level left in
        # the cache
        compile_options = {"test_shared_reduce": tag}
        compile_options.update(options)
        with jt.profile_scope(compile_options=compile_options) as rep:
            got = jt.reduce(x, "add", dims).data
        expected = value.sum(axis=tuple(dims))
        scale = max(1.0, float(np.abs(expected).max()))
        error = float(np.abs(got.reshape(expected.shape) - expected).max()) / scale
        source = open(rep[1][1], encoding="utf-8").read()
        return source, error

    def test_off_at_the_default_level(self):
        self.assertEqual(jt.introspection.policy.runtime.para_opt_level, 3)
        source, error = self._reduce((8, 96, 32, 32), (0, 2, 3), 1)
        self.assertLess(error, 1e-5)
        self.assertNotIn("shared_reduce<", source)
        self.assertIn("_wr_mask", source)

    def test_explicit_block_fold_at_default_level(self):
        self.assertEqual(jt.introspection.policy.runtime.para_opt_level, 3)
        source, error = self._reduce((257, 257), (1,), 51, use_shared_reduce=2)
        self.assertLess(error, 1e-5)
        self.assertIn("shared_reduce<", source)
        self.assertIn("if (threadIdx.x == 0)", source)
        self.assertNotIn("_wr_mask", source)
        self.assertEqual(jt.introspection.policy.runtime.para_opt_level, 3)

    def test_level_4_uses_one_block_write(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=4))
            source, error = self._reduce((8, 96, 32, 32), (0, 2, 3), 2)
            self.assertLess(error, 1e-5)
            self.assertIn("shared_reduce<", source)
            self.assertIn("if (threadIdx.x == 0)", source)
            self.assertNotIn("_wr_mask", source)

    def test_shared_reduce_helper_is_two_stage(self):
        # The helper lives with the CUDA backend's kernel sources, not under
        # python/jittor/src: `fd4d8820d` moved it there and left this assertion
        # pointing at a src/type/cuda_atomic.h that still exists but no longer
        # defines shared_reduce. Ask the build for the directory it compiles
        # rather than spelling a path, so the next move fails loudly instead.
        path = os.path.join(backend_root(jt.compiler.jittor_path, "cuda"),
                            "kernels", "core", "cuda_atomic.h")
        source = open(path, encoding="utf-8").read()
        self.assertIn("inline static T shared_reduce(T u)", source)
        body = source.split("inline static T shared_reduce(T u)", 1)[1]
        body = body.split("\n}\n", 1)[0]
        cuda_body = body.split("#else", 1)[1].split("#endif", 1)[0]
        self.assertIn("__shfl_down_sync", cuda_body)
        self.assertIn("warp_values[32]", cuda_body)
        self.assertEqual(cuda_body.count("__syncthreads()"), 2)

    def test_warp_pass_leaves_the_guarded_atomic_alone(self):
        # WarpReducePass runs after SharedReducePass and matches the same
        # atomicAdd. Inside "if (threadIdx.x == 0)" one lane is active, so its
        # shuffle path could never be taken; it must not be emitted at all.
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=4))
            source, error = self._reduce((8, 128, 32, 32), (0, 2, 3), 3)
            self.assertLess(error, 1e-5)
            self.assertIn("shared_reduce<", source)
            self.assertNotIn("_wr_mask", source)

    def test_values_match_over_several_shapes(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=4))
            for index, (shape, dims) in enumerate((
                ((8, 384, 32, 32), (0, 2, 3)),
                ((8, 128, 64, 64), (0, 2, 3)),
                ((4, 32, 64, 64), (2, 3)),
                ((16, 8, 4, 4), (0, 2, 3)),
                ((129, 37), (0,)),
            )):
                with self.subTest(shape=shape, dims=dims):
                    source, error = self._reduce(shape, dims, 10 + index)
                    self.assertLess(error, 1e-5)

    def test_values_match_on_the_unet_reduction_shapes(self):
        # Every reduction the code generator emits for one step of
        # large_diffusers_unet2d, read off the profiler with
        # profiler_record_shape=1 (see the caliber section of
        # cuda-reduction-strategy-comparison). These are the shapes 3.22's
        # acceptance is measured on, so the block path has to be right on them
        # and not only on round synthetic ones.
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=4))
            for index, (shape, dims) in enumerate((
                ((4, 256, 384), (0, 1)),      # linear bias gradients, 24 per step
                ((4, 128, 64, 64), (2, 3)),   # time-embedding broadcast gradients
                ((4, 384, 16, 16), (2, 3)),
                ((4, 256, 32, 32), (2, 3)),
                ((4, 384), (0,)),             # time-embedding linear bias gradient
                ((4, 384, 256), (0, 2)),
                ((4, 32, 12, 256), (2, 3)),   # the six attention GroupNorms that
                                              # fall back to the code generator
            )):
                with self.subTest(shape=shape, dims=dims):
                    source, error = self._reduce(shape, dims, 30 + index)
                    self.assertIn("shared_reduce<", source)
                    self.assertLess(error, 1e-5)

    def test_gradient_through_the_block_reduction(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            _test_policy_stack.enter_context(jt.runtime.scope(para_opt_level=4))
            value = np.random.RandomState(3).randn(4, 8, 16, 16).astype("float32")
            x = jt.array(value, dtype="float32")
            x.start_grad()
            loss = (x * 2).sum([2, 3]).sum()
            grad = jt.grad(loss, x).numpy()
            np.testing.assert_allclose(grad, np.full_like(value, 2.0), rtol=1e-6)

    def test_fused_orthogonal_reductions_do_not_fail_or_corrupt(self):
        # Regression: fusing a row reduction marked use_shared_reduce=2 (e.g.
        # full_reduce stage 1) with a column reduction (e.g. backward over batch)
        # previously emitted `shared_reduce<auto, ...>` and mixed distinct output
        # columns across threads in the same block.
        rng = np.random.RandomState(20261202)
        x_np = rng.randn(1024, 512).astype("float32")
        p_np = np.full((512,), 0.2, dtype="float32")
        for level in (3, 4):
            with self.subTest(para_opt_level=level):
                with jt.runtime.scope(para_opt_level=level):
                    x = jt.array(x_np)
                    p = jt.array(p_np)
                    p.start_grad()
                    y = jt.exp(jt.sin(jt.tanh(x * p)))
                    loss = y.mean()
                    gp = jt.grad(loss, p)
                    jt.sync([loss, gp])
                    # Reference in float64
                    xp = x_np.astype("float64") * p_np.astype("float64")
                    t = np.tanh(xp)
                    s = np.sin(t)
                    e = np.exp(s)
                    ref_loss = e.mean()
                    ref_gp = (e * np.cos(t) * (1.0 - t * t) * x_np.astype("float64")).sum(axis=0) / x_np.size
                    np.testing.assert_allclose(float(loss.item()), ref_loss, rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(gp.numpy(), ref_gp, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
