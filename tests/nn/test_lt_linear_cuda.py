# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""`nn.Linear` through cuBLASLt: bias folded in, algorithm picked by timing.

The fast path answers for a forward under no_grad on dense float16/float32; every
other shape of the problem has to reach the portable path instead, because
this op has no backward and silently losing a gradient would be worse than
any speedup. So most of what is pinned here is the falling back.

The compute dtype is `dtype_infer(x, weight)`'s answer and not a property of
this module, so an autocast scope is a case of the same op rather than a second
one. Two things about it are pinned deliberately, because both were wrong at
some point: the result has to come out in the dtype the *portable* path would
produce (float32 out of a float16 graph is silently wrong downstream), and the
scale type handed to cuBLASLt has to stay `CUDA_R_32F` -- the operand type there
makes every fp16 algorithm query fail, and the fallback hides it.
"""

from _helpers import capability as _test_capability
import unittest
from unittest.mock import patch

import numpy as np

import jittor as jt
from jittor import nn
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as _lt
from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_linear_cuda


def _reference(x, w, b):
    cin = w.shape[1]
    flat = x.reshape(-1, cin) @ w.T + b
    return flat.reshape(list(x.shape[:-1]) + [w.shape[0]])


class TestSmallGemvPolicy(unittest.TestCase):
    def test_half_projection_regimes(self):
        for dtype in ("bfloat16", "float16"):
            for rows, cin, cout, expected in (
                (1, 64, 64, "gemv_16f"),
                (16, 8192, 512, "gemv_16f"),
                (17, 8192, 512, ""),
                (17, 4096, 2048, "gemv_16f_m32"),
                (32, 4096, 2048, "gemv_16f_m32"),
                (33, 4096, 2048, ""),
                (17, 4104, 2048, ""),
                (17, 4096, 2047, ""),
                (8, 4095, 2048, ""),
            ):
                with self.subTest(rows=rows, cin=cin, cout=cout, dtype=dtype):
                    self.assertEqual(_lt._special_regime(rows, cin, cout, dtype), expected)
                    self.assertEqual(_lt._special_regime(rows, cin, cout, dtype, act="relu"), "")


# `check_accelerator(...).enabled`, not `machine_has_accelerator`: the
# question a gate asks is whether CUDA is usable in *this build*, not
# whether the machine has a card. The helper's own docstring says so --
# it is "the question to ask before reporting that something is
# unverifiable here". A CPU-only build on a GPU box answered yes, the
# class ran, and `jt.flags.use_cuda = 1` raised `No CUDA found`. It also
# keeps the loud path: a CUDA build that FAILED still asserts rather
# than skipping (see tests/_helpers/capability.py).
@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestLtLinearCuda(unittest.TestCase):

    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        self._amp_reg = jt.flags.amp_reg
        jt.flags.use_cuda = 1
        self.rs = np.random.RandomState(0)

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda
        jt.flags.amp_reg = self._amp_reg

    def _arrays(self, shape, cin, cout):
        x = (self.rs.randn(*shape) * 0.1).astype("float32")
        w = (self.rs.randn(cout, cin) * 0.1).astype("float32")
        b = (self.rs.randn(cout) * 0.1).astype("float32")
        return x, w, b

    def test_narrow_bf16_capture_keeps_standard_training_admission(self):
        # The product meets the ordinary training floor, but K < 8
        # excludes it from the additional low-rank capture route.
        rows, cin, cout = 8192, 4, 8192
        x = jt.ones((rows, cin), dtype="bfloat16")
        weight = jt.ones((cout, cin), dtype="bfloat16")
        with patch.object(_lt, "_capture_active", return_value=False):
            self.assertFalse(_lt._supports_training(x, weight, None))
        with patch.object(_lt, "_capture_active", return_value=True):
            self.assertTrue(_lt._supports_training(x, weight, None))

    def test_it_matches_the_portable_path_at_every_rank(self):
        for shape, cin, cout in (((2048, 512), 512, 1536),
                                 ((1, 1, 512), 512, 1536),
                                 ((8, 256, 512), 512, 1536),
                                 ((2048, 2048), 2048, 512)):
            with self.subTest(shape=shape):
                xn, wn, bn = self._arrays(shape, cin, cout)
                x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
                with jt.no_grad():
                    got = lt_linear_cuda(x, w, b)
                self.assertIsNotNone(got, "should be served")
                want = _reference(xn, wn, bn)
                self.assertEqual(tuple(got.shape), want.shape)
                np.testing.assert_allclose(got.numpy(), want, rtol=2e-5, atol=2e-5)

    def test_dynamic_rows_share_source_with_independent_matmul_plans(self):
        cin, cout = 128, 192
        for dtype in ("float32", "bfloat16"):
            rows = (1024, 1171, 1024)
            sources = [_lt._source(n, cin, cout, dtype) for n in rows]
            self.assertEqual(sources[0], sources[1])
            with jt.no_grad(), jt.runtime.scope(float32_matmul_precision="highest"):
                for n in rows:
                    arrays = self._arrays((n, cin), cin, cout)
                    args = [jt.array(a).cast(dtype) for a in arrays]
                    result = lt_linear_cuda(*args)
                    self.assertIsNotNone(result)
                    expected = _reference(*(a.float32().numpy() for a in args))
                    tol = 1e-2 if dtype == "bfloat16" else 1e-5
                    np.testing.assert_allclose(result.float32().numpy(), expected,
                                               rtol=tol, atol=tol)

    def test_specialized_linear_launches_keep_rows_dynamic(self):
        # Tiny K, narrow outputs and small dense products use distinct launches.
        for cin, cout in ((4, 64), (3, 33), (64, 7), (64, 64)):
            with self.subTest(cin=cin, cout=cout), jt.no_grad():
                rows = (4096, 4167)
                self.assertEqual(*(_lt._source(n, cin, cout, "float32") for n in rows))
                for n in rows:
                    arrays = self._arrays((n, cin), cin, cout)
                    result = lt_linear_cuda(*(jt.array(a) for a in arrays))
                    self.assertIsNotNone(result)
                    np.testing.assert_allclose(result.numpy(), _reference(*arrays),
                                               rtol=1e-5, atol=1e-5)

    def test_decode_and_many_dynamic_rows_share_cached_source_and_guard_single_row(self):
        for dtype in ("float32", "float16", "bfloat16"):
            self.assertEqual(_lt._source(1, 128, 1024, dtype),
                             _lt._source(4, 128, 1024, dtype))
        _lt._compiled_source.cache_clear()
        for n in range(1024, 1024 + 300):
            _lt._source(n, 128, 192, "bfloat16")
        info = _lt._compiled_source.cache_info()
        self.assertEqual(info.misses, 1)
        self.assertEqual(info.hits, 299)

        # Exercise the runtime `rows == 1` guard on row_product when a kernel
        # compiled at rows=1 runs on a multi-row input, then sweep >32 distinct
        # row counts across both tuned plans and the bounded heuristic fallback.
        with jt.no_grad(), jt.runtime.scope(float32_matmul_precision="highest"):
            src_1 = _lt._source_cublaslt(1, 128, 512, "float32")
            for n in (1, 3):
                xn, wn, bn = self._arrays((n, 128), 128, 512)
                got = jt.code((n, 512), "float32",
                              [jt.array(xn), jt.array(wn), jt.array(bn)],
                              cuda_header=_lt._HEADER, cuda_src=src_1)
                np.testing.assert_allclose(got.numpy(), _reference(xn, wn, bn),
                                           rtol=1e-5, atol=1e-5)

            cin, cout = 128, 256
            _, wn, bn = self._arrays((1, cin), cin, cout)
            w = jt.array(wn).cast("bfloat16")
            b = jt.array(bn).cast("bfloat16")
            row_counts = list(range(64, 64 + 40)) + [64, 71, 99]
            for n in row_counts:
                xn = (self.rs.randn(n, cin) * 0.1).astype("float32")
                x = jt.array(xn).cast("bfloat16")
                got = lt_linear_cuda(x, w, b)
                self.assertIsNotNone(got)
                want = _reference(x.float32().numpy(), w.float32().numpy(), b.float32().numpy())
                np.testing.assert_allclose(got.float32().numpy(), want, rtol=1e-2, atol=1e-2)

    def test_float32_follows_the_tf32_policy(self):
        # The float32 route used to compute in full float32 whatever the
        # float32 matmul policy said, so `allow_tf32` left every linear layer
        # on the SIMT kernels. Under the policy it now rounds like the
        # portable path does -- visibly away from float64, the way TF32 does --
        # and without it the result is still full float32.
        xn, wn, bn = self._arrays((2048, 1024), 1024, 1024)
        want = xn.astype("float64") @ wn.astype("float64").T + bn
        x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
        with jt.no_grad():
            full = lt_linear_cuda(x, w, b).numpy()
            with jt.flag_scope(cuda_allow_tf32=1):
                tf32 = lt_linear_cuda(x, w, b).numpy()
                portable = (jt.matmul(x, w.transpose()) + b).numpy()
        self.assertLess(np.abs(full - want).max(), 1e-4)
        self.assertGreater(np.abs(tf32 - want).max(), 1e-4)
        np.testing.assert_allclose(tf32, want, rtol=0, atol=5e-2)
        # Same precision as the portable path under the same policy.
        self.assertLess(np.abs(tf32 - want).max(), 4 * np.abs(portable - want).max() + 1e-6)

    def test_it_matches_the_portable_path_in_float16(self):
        # float16 operands are served now, and the reference is the same
        # product in float32 -- so the tolerance is float16's, not float32's.
        for shape, cin, cout in (((2048, 512), 512, 1536),
                                 ((8, 256, 512), 512, 1536)):
            with self.subTest(shape=shape):
                xn, wn, bn = self._arrays(shape, cin, cout)
                x = jt.array(xn).cast("float16")
                w = jt.array(wn).cast("float16")
                b = jt.array(bn).cast("float16")
                with jt.no_grad():
                    got = lt_linear_cuda(x, w, b)
                self.assertIsNotNone(got, "float16 should be served")
                self.assertEqual(str(got.dtype), "float16")
                want = _reference(xn, wn, bn)
                np.testing.assert_allclose(got.numpy().astype("float32"), want,
                                           rtol=5e-3, atol=5e-3)

    def test_it_matches_the_portable_path_in_bfloat16(self):
        # bf16 shares the float32 accumulator with half: the bias lands in the
        # epilogue before the single rounding to bf16, which is the order
        # `linear_bias_accumulator` exists to preserve for a bf16 product.
        for shape, cin, cout in (((2048, 512), 512, 1536),
                                 ((8, 256, 512), 512, 1536)):
            with self.subTest(shape=shape):
                xn, wn, bn = self._arrays(shape, cin, cout)
                x = jt.array(xn).cast("bfloat16")
                w = jt.array(wn).cast("bfloat16")
                b = jt.array(bn).cast("bfloat16")
                with jt.no_grad():
                    got = lt_linear_cuda(x, w, b)
                self.assertIsNotNone(got, "bfloat16 should be served")
                self.assertEqual(str(got.dtype), "bfloat16")
                want = _reference(xn, wn, bn)
                np.testing.assert_allclose(got.numpy().astype("float32"), want,
                                           rtol=2e-2, atol=2e-2)

    def test_an_autocast_scope_keeps_the_portable_result_dtype(self):
        # `jt.nn.linear` computes float16 under `amp_prefer16` even though both
        # operands are still float32. If this op answers float32 instead, one
        # linear layer at a time lifts a float16 graph back to float32.
        xn, wn, bn = self._arrays((256, 512), 512, 512)
        x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
        jt.flags.amp_reg = jt.amp_flags.prefer16
        with jt.no_grad():
            portable = jt.nn.linear(x, w, b)
            fused = lt_linear_cuda(x, w, b)
            self.assertIsNotNone(fused, "should be served under the amp register")
            self.assertEqual(str(portable.dtype), str(fused.dtype),
                             "the fused route must not change the result dtype")
            np.testing.assert_allclose(fused.numpy().astype("float32"),
                                       portable.numpy().astype("float32"),
                                       rtol=2e-3, atol=2e-3)

    def test_short_fp16_capture_uses_eager_matmul_at_product_threshold(self):
        # 8 * 8192 * 512 is exactly the minimum product. Seven rows stay
        # below the capture threshold even though the GEMV tile is legal.
        with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad():
            x, w, _ = self._arrays((8, 8192), 8192, 512)
            x, w = jt.array(x).float16(), jt.array(w).float16()
            ref = x.float32().numpy() @ w.float32().numpy().T
            short = x[:7].contiguous()
            with jt.flag_scope(keep_graph=2), patch.object(
                    _lt, "_gemm_source", wraps=_lt._gemm_source) as generate:
                self.assertIsNone(_lt.lt_linear_capture_cuda(short, w))
                y = _lt.lt_linear_capture_cuda(x, w)
                self.assertIsNotNone(y)
                self.assertEqual(generate.call_count, 0)
            self.assertEqual(y.dtype, x.dtype)
            np.testing.assert_allclose(y.float32().numpy(), ref, rtol=3e-3, atol=3e-3)

    def test_narrow_bfloat16_capture_replays_across_the_row_threshold(self):
        # Integer multiples of 1/32 keep the FP32 dot products exact.
        wn = self.rs.randint(-7, 8, size=(512, 8192)).astype("float32") / 32
        weight = jt.array(wn).bfloat16()
        with jt.no_grad():
            for rows in (15, 16):
                with self.subTest(rows=rows):
                    runner = jt.capture_step(lambda x: nn.linear(x, weight))
                    try:
                        for _ in range(5):
                            xn = self.rs.randint(-7, 8, size=(rows, 8192)).astype("float32") / 32
                            out = runner(jt.array(xn).bfloat16())
                            expected = jt.array(xn @ wn.T).bfloat16()
                            self.assertEqual(out.dtype, weight.dtype)
                            np.testing.assert_array_equal(out.float32().numpy(), expected.float32().numpy())
                        self.assertGreater(runner.stats["graph"], 0)
                    finally:
                        runner.invalidate()

    def test_bias_free_bfloat16_deep_projection_replays(self):
        xn = self.rs.randint(-7, 8, size=(2, 64, 2048)).astype("float32") / 32
        wn = self.rs.randint(-7, 8, size=(512, 2048)).astype("float32") / 32
        weight = jt.array(wn).cast("bfloat16")
        runner = jt.capture_step(lambda x: nn.linear(x, weight))
        try:
            with jt.no_grad(), patch.object(_lt, "_gemm_source", wraps=_lt._gemm_source) as source:
                # The discovery call uses the ordinary cuBLAS linear. Exercise
                # the FP32-reduction plans once the step enters capture.
                runner(jt.array(xn).cast("bfloat16")).sync()
                for step in range(6):
                    values = xn + np.float32((step % 2) / 32)
                    x = jt.array(values).cast("bfloat16")
                    expected = jt.array(values @ wn.T).cast("bfloat16")
                    actual = runner(x)
                    np.testing.assert_array_equal(actual.float32().numpy(), expected.float32().numpy())
                self.assertTrue(any(call.kwargs.get("bf16_inference") for call in source.call_args_list))
                self.assertGreater(runner.stats["graph"], 0)
        finally:
            runner.invalidate()

    def test_repeated_calls_answer_the_same(self):
        # The algorithm is chosen once by timing and then fixed; the answer
        # must not move afterwards.
        xn, wn, bn = self._arrays((512, 512), 512, 512)
        x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
        with jt.no_grad():
            first = lt_linear_cuda(x, w, b).numpy().copy()
            for _ in range(4):
                np.testing.assert_array_equal(lt_linear_cuda(x, w, b).numpy(), first)

    def test_a_gradient_falls_back_and_still_learns(self):
        model = nn.Linear(8, 4)
        opt = nn.SGD(model.parameters(), lr=0.1)
        x = jt.array(np.arange(16, dtype="float32").reshape(2, 8) * 0.1)
        before = model.weight.numpy().copy()
        for _ in range(3):
            opt.step((model(x) ** 2).mean())
        self.assertFalse(np.array_equal(model.weight.numpy(), before))
        grad = jt.grad((model(x) ** 2).mean(), [model.weight])[0].numpy()
        self.assertTrue(np.isfinite(grad).all())
        self.assertGreater(np.abs(grad).max(), 0)

    def test_short_captured_training_matches_float64_products(self):
        # Short sequence batches have fewer than 512 rows but still large
        # GEMMs. Capture amortizes the custom Function's eager host cost.
        xn, wn, bn = self._arrays((96, 1024), 1024, 1024)
        dn = self.rs.randn(96, 1024).astype('float32') * .1
        x, w, b, dout = (jt.array(a) for a in (xn, wn, bn, dn))
        self.assertIsNone(_lt.lt_linear_train_cuda(x, w, b))
        providers = []

        def step(input):
            out = _lt.lt_linear_train_cuda(input, w, b)
            providers.append(out is not None)
            if out is None:
                out = nn.linear(input, w, b)
            return (out, *jt.grad((out * dout).sum(), [input, w, b]))

        runner = jt.capture_step(step)
        try:
            for index in range(6):
                current = xn + np.float32(index * .01)
                expected = [current.astype('float64') @ wn.astype('float64').T + bn,
                            dn.astype('float64') @ wn.astype('float64'),
                            dn.astype('float64').T @ current.astype('float64'),
                            dn.astype('float64').sum(0)]
                actual = runner(jt.array(current))
                for value, want in zip(actual, expected):
                    value.sync()
                    self.assertEqual(value.location(), 'device')
                    np.testing.assert_allclose(value.numpy(), want, rtol=1e-4, atol=1e-5)
            self.assertIn(True, providers, 'capture must use the timed training provider')
            self.assertIsNone(runner.refused)
            self.assertGreaterEqual(runner.stats['replayed'], 2)
        finally:
            runner.invalidate()

    def test_what_it_refuses(self):
        xn, wn, bn = self._arrays((512, 512), 512, 512)
        x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
        with jt.no_grad():
            # float64 has its own accumulate rule, which this op does not carry
            self.assertIsNone(lt_linear_cuda(x.cast("float64"),
                                             w.cast("float64"),
                                             b.cast("float64")))
            # a problem too small to be worth timing
            small = jt.array(self.rs.randn(2, 4).astype("float32"))
            sw = jt.array(self.rs.randn(3, 4).astype("float32"))
            sb = jt.array(self.rs.randn(3).astype("float32"))
            self.assertIsNone(lt_linear_cuda(small, sw, sb))
            # no bias
            self.assertIsNone(lt_linear_cuda(x, w, None))
        # on CPU
        jt.flags.use_cuda = 0
        try:
            with jt.no_grad():
                self.assertIsNone(lt_linear_cuda(x, w, b))
        finally:
            jt.flags.use_cuda = 1

    def test_a_host_placed_operand_declines_even_when_use_cuda_is_on(self):
        # `use_cuda` says where a new tensor would go, not where these live.
        # The Torch frontend keeps a `torch.tensor(...)` on the host -- with an
        # explicit placement of its own -- while the flag the shim sets for the
        # process says CUDA; this op carries no cpu_src, and serving that call
        # failed in codegen ("code requires source for the selected backend")
        # instead of falling back. An explicit placement is what the gate reads,
        # so stamping one on the operands reproduces it without the shim.
        xn, wn, bn = self._arrays((2048, 512), 512, 1536)
        token = jt.core._set_construction_placement(0, 0)   # BackendId::Cpu
        try:
            x, w, b = jt.array(xn), jt.array(wn), jt.array(bn)
        finally:
            jt.core._restore_construction_placement(token)
        self.assertEqual([int(v.placement_backend) for v in (x, w, b)], [0, 0, 0])
        with jt.no_grad():
            self.assertIsNone(lt_linear_cuda(x, w, b))
            # The portable path still answers the same call.
            np.testing.assert_allclose(
                jt.nn.linear(x, w, b).numpy(), _reference(xn, wn, bn),
                rtol=2e-5, atol=2e-5)

    def test_the_module_agrees_with_the_portable_module(self):
        jt.set_global_seed(7)
        model = nn.Linear(512, 256)
        x = jt.array((self.rs.randn(64, 512) * 0.1).astype("float32"))
        with jt.no_grad():
            fast = model(x).numpy().copy()
        w, b = model.weight.numpy(), model.bias.numpy()
        np.testing.assert_allclose(fast, x.numpy() @ w.T + b, rtol=2e-5, atol=2e-5)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestLtLinearTraining(unittest.TestCase):
    """The training route: the portable forward, and a backward whose bias
    gradient comes out of the weight gradient's GEMM (cuBLASLt's BGRADB).
    Checked against the same step on the CPU in float64."""

    def setUp(self):
        self.rs = np.random.RandomState(1)
        self.calls = []
        self.accumulator_calls = []
        from jittor._runtime.backend_libraries import get_library_ops
        ops = get_library_ops("cublas")
        original_cublas = ops.cublas_matmul

        def observed_cublas(a, b, *args, **kwargs):
            fp32_output = args[2] if len(args) > 2 else kwargs.get("fp32_output", False)
            if fp32_output:
                self.assertEqual(str(a.dtype), "bfloat16")
                self.assertEqual(str(b.dtype), "bfloat16")
                for value in (a, b):
                    value.sync()
                    self.assertEqual(value.location(), "device")
                self.accumulator_calls.append((tuple(a.shape), tuple(b.shape)))
            return original_cublas(a, b, *args, **kwargs)

        ops.cublas_matmul = observed_cublas
        self.addCleanup(setattr, ops, "cublas_matmul", original_cublas)
        # Small problems keep the float64 CPU reference cheap; the size floor
        # the route applies is its own case below.
        for name, value in (("_MIN_ROWS", 1), ("_MIN_PRODUCT", 1), ("_MIN_PRODUCT_FP32", 1),
                            ("_MIN_PRODUCT_BF16_NO_BIAS", 1)):
            self.addCleanup(setattr, _lt, name, getattr(_lt, name))
            setattr(_lt, name, value)
        original = _lt._LtLinearProduct.grad

        def counted(ctx, grad):
            self.calls.append(1)
            return original(ctx, grad)

        _lt._LtLinearProduct.grad = counted
        self.addCleanup(setattr, _lt._LtLinearProduct, "grad", original)

    def _arrays(self, shape, cin, cout):
        x = (self.rs.randn(*shape, cin) * 0.5).astype("float32")
        w = (self.rs.randn(cout, cin) * 0.5).astype("float32")
        b = (self.rs.randn(cout) * 0.5).astype("float32")
        return x, w, b

    def _step(self, use_cuda, x, w, b, dout, dtype, x_grad=True, bias_grad=True,
              transposed=False, no_bias=False):
        with jt.flag_scope(use_cuda=use_cuda, cuda_allow_tf32=0):
            jx, jw, jb = (jt.array(t).cast(dtype) for t in (x, w, b))
            if not x_grad:
                jx = jx.stop_grad()
            if not bias_grad:
                jb = jb.stop_grad()
            out = nn.linear(jx, jw, None if no_bias else jb)
            jd = jt.array(dout).cast(dtype)
            # A transposed product hands the backward a strided gradient.
            loss = (out.transpose() * jd.transpose()).sum() if transposed else (out * jd).sum()
            wants = [v for v, keep in ((jx, x_grad), (jw, True), (jb, bias_grad and not no_bias))
                     if keep]
            grads = jt.grad(loss, wants)
            return [out.float64().numpy()] + [g.float64().numpy() for g in grads]

    def _check(self, shape, cin, cout, dtype, tol, **kw):
        x, w, b = self._arrays(shape, cin, cout)
        dout = self.rs.randn(*shape, cout).astype("float32")
        want = self._step(0, x, w, b, dout, "float64", **kw)
        self.calls.clear()
        self.accumulator_calls.clear()
        from jittor._runtime import forbid_backend_fallbacks
        initial = jt.core.backend_fallback_count()
        with forbid_backend_fallbacks():
            got = self._step(1, x, w, b, dout, dtype, **kw)
        self.assertEqual(jt.core.backend_fallback_count(), initial)
        # BF16 with a bias uses the native FP32 accumulator output so its bias
        # is added before rounding. The timed Function rounds the product
        # first and would also sever higher-order derivatives on this route.
        expected_calls = [] if dtype == "bfloat16" and not kw.get("no_bias") else [1]
        self.assertEqual(self.calls, expected_calls, "unexpected Linear backward provider")
        expected_accumulators = [(tuple(x.shape), tuple(w.shape))] if not expected_calls else []
        self.assertEqual(self.accumulator_calls, expected_accumulators,
                         "BF16 Linear must use the native FP32 accumulator output")
        self.assertEqual(len(got), len(want))
        for i, (g, r) in enumerate(zip(got, want)):
            np.testing.assert_allclose(g, r, rtol=tol, atol=tol * np.abs(r).max(),
                                       err_msg=f"{dtype} {shape}: output, then gradients; #{i}")

    def test_gradients_match_the_cpu_in_every_dtype(self):
        for dtype, tol in (("float32", 1e-4), ("float16", 2e-2), ("bfloat16", 6e-2)):
            for shape, cin, cout in (((96,), 64, 160), ((3, 40), 72, 48)):
                with self.subTest(dtype=dtype, shape=shape):
                    self._check(shape, cin, cout, dtype, tol)

    def test_without_a_bias(self):
        for dtype, tol in (("float32", 1e-4), ("float16", 2e-2)):
            with self.subTest(dtype=dtype):
                self._check((3, 40), 72, 48, dtype, tol, no_bias=True)
        self._check((96,), 64, 160, "float32", 1e-4, no_bias=True, transposed=True)

    def test_a_module_without_a_bias_takes_the_route(self):
        # `nn.Linear(bias=False)` has a native fast path; a large product that
        # records gradients leaves it for the timed GEMMs.
        _lt._MIN_ROWS, _lt._MIN_PRODUCT = 1024, 1 << 28
        with jt.flag_scope(use_cuda=1):
            model = nn.Linear(768, 768, bias=False)
            x = jt.array(self.rs.randn(2048, 768).astype("float32"))
            out = model(x)
            grad = jt.grad((out * out).sum(), [model.weight])[0]
            grad.sync()
        self.assertEqual(self.calls, [1])

    def test_eager_bias_free_bf16_product_uses_native_gradients(self):
        from unittest.mock import patch
        _lt._MIN_PRODUCT_BF16_NO_BIAS = 1 << 33
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            x = jt.ones((3, 512, 512), dtype="bfloat16")
            w = jt.full((768, 512), 1. / 512, dtype="bfloat16")
            self.assertFalse(_lt._supports_training(x, w, None))
            with patch.object(_lt, "_capture_active", return_value=True):
                self.assertTrue(_lt._supports_training(x, w, None))
            out = nn.linear(x, w)
            dx, dw = jt.grad(out.float32().sum(), [x, w])
            np.testing.assert_array_equal(out.float32().numpy(), 1.)
            np.testing.assert_array_equal(dx.float32().numpy(), 1.5)
            np.testing.assert_array_equal(dw.float32().numpy(), 1536.)
        self.assertEqual(self.calls, [])

    def test_moderate_fp32_product_keeps_native_gradients(self):
        _lt._MIN_ROWS, _lt._MIN_PRODUCT, _lt._MIN_PRODUCT_FP32 = 1024, 1 << 28, 1 << 30
        with jt.flag_scope(use_cuda=1):
            model = nn.Linear(768, 768, bias=False)
            model.weight.assign(jt.full((768, 768), 1. / 768, dtype="float32"))
            x = jt.ones((1344, 768), dtype="float32")
            out = model(x)
            dx, dw = jt.grad(out.sum(), [x, model.weight])
            np.testing.assert_allclose(out.numpy(), 1., rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(dx.numpy(), 1., rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(dw.numpy(), np.full((768, 768), 1344., dtype="float32"))
        self.assertEqual(self.calls, [])

    def test_without_an_input_or_a_bias_gradient(self):
        self._check((3, 40), 72, 48, "float32", 1e-4, x_grad=False)
        self._check((3, 40), 72, 48, "float32", 1e-4, bias_grad=False)

    def test_a_gradient_too_large_to_fold_sums_the_bias_gradient(self):
        # The fold is taken for a gradient the L2 cache holds; with none to
        # hold it, dW still comes from cuBLASLt and db from a plain sum.
        saved = dict(_lt._L2_BYTES)
        self.addCleanup(lambda: (_lt._L2_BYTES.clear(), _lt._L2_BYTES.update(saved)))
        with jt.flag_scope(use_cuda=1):
            _lt._L2_BYTES[int(jt.core.current_device())] = 0
        self._check((3, 40), 72, 48, "float32", 1e-4)
        self._check((96,), 64, 160, "float16", 2e-2)

    def test_a_strided_output_gradient_takes_the_portable_products(self):
        self._check((96,), 64, 160, "float32", 1e-4, transposed=True)

    def test_what_it_leaves_to_the_portable_route(self):
        with jt.flag_scope(use_cuda=1):
            x, w, b = (jt.array(t) for t in self._arrays((64,), 96, 80))
            self.assertIsNone(_lt.lt_linear_train_cuda(x, w.stop_grad(), b))
            with jt.no_grad():
                self.assertIsNone(_lt.lt_linear_train_cuda(x, w, b))
            self.assertIsNone(_lt.lt_linear_train_cuda(x.float64(), w.float64(), b.float64()))
            self.assertIsNone(_lt.lt_linear_train_cuda(x[:, ::2], w[:, ::2], b))
            # Too small for a better GEMM to repay the Function's host time:
            # a diffusion UNet's 16-row time-embedding projection.
            _lt._MIN_ROWS, _lt._MIN_PRODUCT = 1024, 1 << 28
            self.assertIsNone(_lt.lt_linear_train_cuda(
                jt.array(self.rs.randn(16, 512).astype("float32")),
                jt.array(self.rs.randn(512, 512).astype("float32")),
                jt.array(self.rs.randn(512).astype("float32"))))
            self.assertIsNotNone(_lt.lt_linear_train_cuda(
                jt.array(self.rs.randn(4096, 768).astype("float32")),
                jt.array(self.rs.randn(768, 768).astype("float32")),
                jt.array(self.rs.randn(768).astype("float32"))))
        with jt.flag_scope(use_cuda=0):
            self.assertIsNone(_lt.lt_linear_train_cuda(x, w, b))

    def test_capture_dispatch_boundaries_for_bf16_shared_short_gemm(self):
        from unittest.mock import patch
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # rows=8, cout=1024, cin=4096 (product=2^25): delegates to _get_cublas_matmul and offers ReLU fusion.
            w_big = jt.array(self.rs.randn(1024, 4096).astype("float32") * 0.05).cast("bfloat16")
            x8 = jt.array(self.rs.randn(8, 4096).astype("float32") * 0.05).cast("bfloat16")
            x15 = jt.array(self.rs.randn(15, 4096).astype("float32") * 0.05).cast("bfloat16")
            x16 = jt.array(self.rs.randn(16, 4096).astype("float32") * 0.05).cast("bfloat16")
            # rows=8, cout=512, cin=8192 (product=2^25): cout < 1024 stays on rows>=16 policy -> None at rows=8.
            w_small = jt.array(self.rs.randn(512, 8192).astype("float32") * 0.05).cast("bfloat16")
            x8_s = jt.array(self.rs.randn(8, 8192).astype("float32") * 0.05).cast("bfloat16")
            x16_s = jt.array(self.rs.randn(16, 8192).astype("float32") * 0.05).cast("bfloat16")

            for x_in in (x8, x15, x16):
                with jt.flag_scope(keep_graph=2), patch.object(_lt, "_gemm_source", wraps=_lt._gemm_source) as gs:
                    out = _lt.lt_linear_capture_cuda(x_in, w_big)
                    self.assertIsNotNone(out)
                    self.assertEqual(gs.call_count, 0)
                    # Activation fusion offer still produces fused ReLU when consumed.
                    act_out = jt.nn.relu(out)
                    self.assertGreaterEqual(gs.call_count, 1)
                ref = jt.nn.relu(jt.nn.matmul_transpose(x_in, w_big)).float32().numpy()
                np.testing.assert_allclose(act_out.float32().numpy(), ref, rtol=4e-2, atol=4e-2)

            with jt.flag_scope(keep_graph=2):
                self.assertIsNone(_lt.lt_linear_capture_cuda(x8_s, w_small))
            with jt.flag_scope(keep_graph=2), patch.object(_lt, "_gemm_source", wraps=_lt._gemm_source) as gs:
                out16 = _lt.lt_linear_capture_cuda(x16_s, w_small)
                self.assertIsNotNone(out16)
                self.assertEqual(gs.call_count, 1)

    def test_requires_grad_disabled_skips_unused_backward_products(self):
        from unittest.mock import patch
        from jittor.nn.functional.activation import lt_swiglu_gate_up_train_cuda

        with jt.flag_scope(use_cuda=1):
            x_np, w_np, b_np = self._arrays((64,), 96, 80)
            g_np = self.rs.randn(64, 80).astype("float32")

            # 1. Frozen weight via requires_grad_(False) declines lt_linear_train_cuda.
            x = jt.array(x_np)
            w_frozen = jt.array(w_np)
            w_frozen.requires_grad = False
            self.assertFalse(w_frozen.requires_grad)
            self.assertFalse(w_frozen.is_stop_grad())
            b = jt.array(b_np)
            self.assertIsNone(_lt.lt_linear_train_cuda(x, w_frozen, b))
            self.assertIsNone(_lt.lt_linear_train_cuda(x, w_frozen, None))

            # 2. Frozen input skips dx GEMM while producing exact dw and db.
            x_frozen = jt.array(x_np)
            x_frozen.requires_grad = False
            w = jt.array(w_np)
            b = jt.array(b_np)
            g = jt.array(g_np)
            calls = []
            orig_gemm = _lt.lt_linear_gemm_cuda

            def tracked_gemm(kind, *args, **kw):
                calls.append(kind)
                return orig_gemm(kind, *args, **kw)

            with patch.object(_lt, "lt_linear_gemm_cuda", side_effect=tracked_gemm):
                out = _lt.lt_linear_train_cuda(x_frozen, w, b)
                self.assertIsNotNone(out)
                dw, db = jt.grad((out * g).sum(), [w, b])
                jt.sync([dw, db], True)
            self.assertNotIn("dx", calls)
            np.testing.assert_allclose(dw.numpy(), g_np.T @ x_np, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(db.numpy(), g_np.sum(axis=0), rtol=1e-4, atol=1e-4)

            # 3. Frozen bias skips folded wgrad and bias reduction while keeping dx & dw.
            x = jt.array(x_np)
            w = jt.array(w_np)
            b_frozen = jt.array(b_np)
            b_frozen.requires_grad = False
            with patch.object(_lt, "lt_linear_wgrad_cuda", wraps=_lt.lt_linear_wgrad_cuda) as wg_spy:
                out = _lt.lt_linear_train_cuda(x, w, b_frozen)
                self.assertIsNotNone(out)
                dx, dw = jt.grad((out * g).sum(), [x, w])
                jt.sync([dx, dw], True)
                self.assertEqual(wg_spy.call_count, 0)
            np.testing.assert_allclose(dx.numpy(), g_np @ w_np, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(dw.numpy(), g_np.T @ x_np, rtol=1e-4, atol=1e-4)

            # 4. Direct _LtLinearProduct call with frozen weight skips dw cleanly.
            for trainable_bias in (False, True):
                calls.clear()
                x = jt.array(x_np)
                wf = jt.array(w_np)
                wf.requires_grad = False
                bf = jt.array(b_np)
                if not trainable_bias:
                    bf.requires_grad = False
                with patch.object(_lt, "lt_linear_gemm_cuda", side_effect=tracked_gemm), \
                        patch.object(_lt, "lt_linear_wgrad_cuda", wraps=_lt.lt_linear_wgrad_cuda) as wg_spy:
                    out = _lt._LtLinearProduct.apply(x, wf, bf)
                    targets = [x, bf] if trainable_bias else [x]
                    grads = jt.grad((out * g).sum(), targets)
                    jt.sync(grads, True)
                    self.assertNotIn("dw", calls)
                    self.assertEqual(wg_spy.call_count, 0)
                np.testing.assert_allclose(grads[0].numpy(), g_np @ w_np, rtol=1e-4, atol=1e-4)
                if trainable_bias:
                    np.testing.assert_allclose(grads[1].numpy(), g_np.sum(axis=0), rtol=1e-4, atol=1e-4)

            # 5. lt_swiglu_gate_up_train_cuda respects requires_grad_(False) on x, w_gate, w_up.
            xs = jt.array(self.rs.randn(64, 64).astype("float32") * 0.2).bfloat16()
            wg = jt.array(self.rs.randn(64, 64).astype("float32") * 0.2).bfloat16()
            wu = jt.array(self.rs.randn(64, 64).astype("float32") * 0.2).bfloat16()
            gs = jt.array(self.rs.randn(64, 64).astype("float32") * 0.2).bfloat16().stop_grad()

            # Reference gradients via portable ops.
            ref_x, ref_wg, ref_wu = xs.clone(), wg.clone(), wu.clone()
            ref_out = jt.nn.silu(jt.nn.matmul_transpose(ref_x, ref_wg)) * jt.nn.matmul_transpose(ref_x, ref_wu)
            ref_dx, ref_dwg, ref_dwu = jt.grad((ref_out * gs).sum(), [ref_x, ref_wg, ref_wu])
            jt.sync([ref_dx, ref_dwg, ref_dwu], True)

            # Freeze both weights -> 0 dw GEMMs, exact dx.
            calls.clear()
            x1, wg1, wu1 = xs.clone(), wg.clone(), wu.clone()
            wg1.requires_grad = False
            wu1.requires_grad = False
            with patch.object(_lt, "lt_linear_gemm_cuda", side_effect=tracked_gemm):
                out1 = lt_swiglu_gate_up_train_cuda(x1, wg1, wu1)
                (dx1,) = jt.grad((out1 * gs).sum(), [x1])
                dx1.sync(True)
            self.assertEqual(calls, [])
            np.testing.assert_allclose(dx1.float32().numpy(), ref_dx.float32().numpy(), rtol=3e-2, atol=3e-2)

            # Freeze x -> 0 dx GEMM, exact dwg & dwu.
            x2, wg2, wu2 = xs.clone(), wg.clone(), wu.clone()
            x2.requires_grad = False
            with patch.object(_lt, "_lt_gate_up_dx_interleaved_cuda",
                              wraps=_lt._lt_gate_up_dx_interleaved_cuda) as dx_spy:
                out2 = lt_swiglu_gate_up_train_cuda(x2, wg2, wu2)
                dwg2, dwu2 = jt.grad((out2 * gs).sum(), [wg2, wu2])
                jt.sync([dwg2, dwu2], True)
                self.assertEqual(dx_spy.call_count, 0)
            np.testing.assert_allclose(dwg2.float32().numpy(), ref_dwg.float32().numpy(), rtol=3e-2, atol=3e-2)
            np.testing.assert_allclose(dwu2.float32().numpy(), ref_dwu.float32().numpy(), rtol=3e-2, atol=3e-2)

    def test_torch_lora_frozen_base_skips_lt_training_eager_and_captured(self):
        from _helpers.child_process import run_child_script

        script = """
import numpy as np
import jittor as jt
jt.flags.use_cuda = 1
import torch
from jittor._runtime.step_capture import capture_step
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as ltl

torch.manual_seed(0)
base = torch.nn.Linear(1024, 1024, bias=False).to(device="cuda", dtype=torch.bfloat16)
for p in base.parameters():
    p.requires_grad_(False)
# Regression precondition: Torch requires_grad_(False) keeps is_stop_grad() False.
assert not base.weight.requires_grad
assert not base.weight.is_stop_grad()
lora_a = torch.nn.Linear(1024, 16, bias=False).to(device="cuda", dtype=torch.bfloat16)
lora_b = torch.nn.Linear(16, 1024, bias=False).to(device="cuda", dtype=torch.bfloat16)
x_pool = [torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
jt.sync_all(True)

lt_calls = 0
orig_exec = ltl._LtLinearProduct.execute
def spy_exec(self, x, weight, *bias):
    global lt_calls
    if not weight.requires_grad:
        lt_calls += 1
    return orig_exec(self, x, weight, *bias)
ltl._LtLinearProduct.execute = spy_exec

def step_fn(x):
    y = base(x) + lora_b(lora_a(x))
    loss = y.float().pow(2).mean()
    dx, da, db = torch.autograd.grad(loss, (x, lora_a.weight, lora_b.weight))
    return loss, dx, da, db

# Eager backward check (verifies base.weight.grad remains None under loss.backward()).
x_bwd = x_pool[0].clone().requires_grad_(True)
(base(x_bwd) + lora_b(lora_a(x_bwd))).float().pow(2).mean().backward()
jt.sync_all(True)
assert lt_calls == 0, f"expected 0 frozen-weight LT calls in eager backward, got {lt_calls}"
assert base.weight.grad is None
assert x_bwd.grad is not None and lora_a.weight.grad is not None and lora_b.weight.grad is not None
lora_a.weight.grad = None
lora_b.weight.grad = None

# Eager reference on final varying input x_pool[-1].
x_ref = x_pool[-1].clone().requires_grad_(True)
loss_e, dx_e, da_e, db_e = step_fn(x_ref)
jt.sync_all(True)
assert lt_calls == 0, f"expected 0 frozen-weight LT calls in eager, got {lt_calls}"
ref_dx = dx_e.float().cpu().numpy().copy()
ref_da = da_e.float().cpu().numpy().copy()
ref_db = db_e.float().cpu().numpy().copy()

# Captured check across distinct inputs, asserting actual CUDA graph replay.
cap = capture_step(step_fn, record_delay=0)
for x_raw in x_pool:
    x_c = x_raw.clone().requires_grad_(True)
    loss_c, dx_c, da_c, db_c = cap(x_c)
    jt.sync_all(True)
assert lt_calls == 0, f"expected 0 frozen-weight LT calls in capture, got {lt_calls}"
assert cap.refused is None, cap.refused
assert cap.stats["replayed"] > 0, cap.stats
assert cap.stats["graph"] > 0, cap.graph_refused
np.testing.assert_allclose(dx_c.float().cpu().numpy(), ref_dx, rtol=3e-2, atol=3e-2)
np.testing.assert_allclose(da_c.float().cpu().numpy(), ref_da, rtol=3e-2, atol=3e-2)
np.testing.assert_allclose(db_c.float().cpu().numpy(), ref_db, rtol=3e-2, atol=3e-2)
"""
        result = run_child_script(
            script, env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""},
            text=True, merge_stderr=True)
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
