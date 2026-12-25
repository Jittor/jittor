"""CUDA BF16 biased training projections round only after adding bias."""

import unittest
from unittest.mock import patch

import numpy as np

import jittor as jt
from _helpers import capability
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt


def _reference(x, w, b):
    with jt.flag_scope(amp_reg=0):
        x, w, b = (v.cast("bfloat16").contiguous() for v in (x, w, b))
        product = lt.get_library_ops("cublas").cublas_matmul(x, w, False, True, True)
        return (product + b.float32()).cast("bfloat16")


@unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "requires CUDA")
class TestBf16LinearBias(unittest.TestCase):
    def setUp(self):
        scope = jt.flag_scope(use_cuda=1, amp_reg=0, backend_fallback="error",
                              transpose_storage_view=1)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)
        self.rng = np.random.default_rng(47)

    def _input(self, shape, dtype="bfloat16"):
        # Exact BF16 operands with FP32-exact dot products, even when
        # the two libraries select different reduction orders.
        values = self.rng.integers(-23, 24, shape).astype("float32") / 64
        return jt.array(values).cast(dtype).start_grad()

    def _check(self, values, mask=7, amp=0, fused=True):
        for i, value in enumerate(values):
            if not mask & (1 << i):
                value.stop_grad()
        targets = [v for v in values if v.requires_grad]
        x, w, _ = values
        g = self._input(x.shape[:-1] + (w.shape[0],)).stop_grad()

        def run(fn):
            with jt.flag_scope(amp_reg=amp):
                y = fn(*values)
            self.assertEqual(str(y.dtype), "bfloat16")
            grads = jt.grad((y * g).sum(), targets) if targets else []
            self.assertEqual([str(t.dtype) for t in grads], [str(v.dtype) for v in targets])
            result = [y, *grads]
            jt.sync(result, True, False)
            self.assertTrue(all(v.location() == "device" for v in result))
            return [v.float32().numpy().copy() for v in result]

        expected = run(_reference)
        with patch.object(lt, "_bf16_bias_kernel", wraps=lt._bf16_bias_kernel) as kernel:
            actual = run(jt.nn.linear)
        self.assertEqual(kernel.call_count, int(fused))
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)

    def test_native_and_autocast_gradient_subsets(self):
        for mask in range(8):
            for amp in (0, jt.amp_flags.prefer_bfloat16):
                with self.subTest(mask=mask, amp=amp):
                    dtype = "float32" if amp else "bfloat16"
                    shape = (4, 512, 1024) if amp else (2048, 1024)
                    values = [self._input(s, dtype) for s in (shape, (2048, 1024), (2048,))]
                    self._check(values, mask, amp, fused=bool(mask))

    def test_mixed_autocast_and_one_rounding(self):
        self._check([self._input((2, 2, 512, 1024), "float16"),
                     self._input((2048, 1024), "float32"), self._input((2048,), "float16")],
                    amp=jt.amp_flags.prefer_bfloat16)
        # Each dot is 1.01568603515625. Rounding the product first would
        # lose the entire residual after cancellation.
        row = np.zeros((2048, 1024), dtype="float32")
        row[:, 0] = 1.0078125
        x, w = [jt.array(row).bfloat16() for _ in range(2)]
        b = jt.full((2048,), -1.015625, dtype="bfloat16")
        y = jt.nn.linear(x, w, b)
        np.testing.assert_array_equal(y.float32().numpy(), 2 ** -14)

    def test_higher_order_and_reentry(self):
        x, w, b = [self._input(s) for s in ((2048, 1024), (2048, 1024), (2048,))]
        y = jt.nn.linear(x, w, b)
        other = jt.nn.linear(x, -w, b)
        for out, sign in ((y, 1), (other, -1), (y, 1)):
            dx = jt.grad(out.sum(), x)
            mixed = jt.grad(dx.sum(), w)
            np.testing.assert_array_equal(mixed.float32().numpy(), sign * 2048)
            dw = jt.grad(out.sum(), w)
            mixed = jt.grad(dw.sum(), x)
            np.testing.assert_array_equal(mixed.float32().numpy(), sign * 2048)

    def test_small_odd_and_strided_inputs_use_accumulator(self):
        for rows, cin, cout in ((1, 1024, 2048), (16, 512, 512), (512, 768, 3072),
                                (1024, 1024, 4096), (2056, 1025, 2056)):
            self._check([self._input(s) for s in ((rows, cin), (cout, cin), (cout,))],
                        fused=False)
        x = self._input((4, 512, 1024)).transpose(1, 0, 2)
        w = self._input((1024, 2048)).transpose()
        b = self._input((4096,))[::2]
        self.assertFalse(x._storage_is_contiguous())
        self.assertFalse(w._storage_is_contiguous())
        self._check([x, w, b], fused=False)

    def test_empty_dimensions_and_offset_bias(self):
        for rows, cin, cout in ((0, 1024, 2048), (2048, 0, 2048), (2048, 1024, 0)):
            values = [self._input(s) for s in ((rows, cin), (cout, cin), (cout,))]
            with patch.object(lt, "_bf16_bias_kernel", wraps=lt._bf16_bias_kernel) as kernel:
                y = jt.nn.linear(*values)
            kernel.assert_not_called()
            self.assertEqual(tuple(y.shape), (rows, cout))
            if rows and cout:
                np.testing.assert_array_equal(y.float32().numpy(),
                                              _reference(*values).float32().numpy())
            else:
                y.sync()
        bias = self._input((2049,))[1:]
        self.assertEqual(bias._storage_offset(), 1)
        self._check([self._input((2048, 1024)), self._input((2048, 1024)), bias], fused=False)

    def test_deterministic_uses_accumulator(self):
        original = jt.core.backend_deterministic_algorithms_enabled()
        self.addCleanup(jt.core.backend_set_deterministic_algorithms, original)
        jt.core.backend_set_deterministic_algorithms(True)
        self._check([self._input(s) for s in ((2048, 1024), (2048, 1024), (2048,))],
                    fused=False)

    def test_pending_activation_survives_auto_flush_during_tape_registration(self):
        for limit in range(1, 9):
            x, w, b = [jt.ones(shape, dtype="bfloat16").start_grad()
                       for shape in ((2048, 1024), (2048, 1024), (2048,))]
            jt.sync([x, w, b], True, False)
            with self.subTest(limit=limit), jt.flag_scope(
                    auto_flush_ops=limit, auto_flush_bytes=0, async_execution=0):
                activation = x + x
                self.assertFalse(activation.is_finished)
                y = jt.nn.linear(activation, w, b)
                grads = jt.grad(y.sum(), [x, w, b])
                jt.sync([y, *grads], True, False)
                for grad, expected in zip(grads, (4096, 4096, 2048)):
                    np.testing.assert_array_equal(grad.float32().numpy(), expected)

    def test_only_requested_derivatives_read_saved_storage(self):
        for policy in (jt.autograd.NATIVE, jt.autograd.EXPLICIT_REQUIRES_GRAD):
            for target, changed, frozen in ((0, 1, True), (1, 0, True), (2, 1, False),
                                            (0, 0, False), (1, 1, False)):
                for alias in (False, True):
                    with self.subTest(policy=policy.name, target=target, changed=changed,
                                      alias=alias), jt.autograd.policy_scope(policy):
                        values = [jt.ones(s, dtype="bfloat16").start_grad()
                                  for s in ((2048, 1024), (2048, 1024), (2048,))]
                        if frozen:
                            values[changed].stop_grad()
                        y = jt.nn.linear(*values)
                        y.sync()
                        with jt.no_grad():
                            dest = values[changed]
                            if alias:
                                dest = dest.reshape((-1,))
                            dest._copy_into(jt.zeros_like(dest))
                        if frozen and policy.preserve_requires_grad_on_assignment:
                            with self.assertRaisesRegex(RuntimeError, "inplace operation"):
                                jt.grad(y.sum(), values[target])
                            continue
                        ops = lt.get_library_ops("cublas")
                        with patch.object(ops, "cublas_matmul", wraps=ops.cublas_matmul) as mm:
                            grad = jt.grad(y.sum(), values[target])
                        self.assertEqual(mm.call_count, int(target != 2))
                        np.testing.assert_array_equal(grad.float32().numpy(), 0 if frozen else 2048)

    def test_torch_saved_storage_and_gradient_targets(self):
        # The frontend selects its own autograd policy inside native calls.
        # Keep its process-global installation out of the native test process.
        from _helpers.child_process import run_python_child
        child = run_python_child(["-c", _TORCH_SAVED_STORAGE],
                                 env={"JITTOR_TORCH_SHIM": "1"}, merge_stderr=True)
        self.assertEqual(child.returncode, 0, child.stdout)

    def test_frozen_torch_weight_with_native_activation(self):
        from _helpers.child_process import run_python_child
        child = run_python_child(["-c", _MIXED_FRONTEND],
                                 env={"JITTOR_TORCH_SHIM": "1"}, merge_stderr=True)
        self.assertEqual(child.returncode, 0, child.stdout)

    def test_promoted_strided_gradient_with_different_backward_amp(self):
        values = [self._input(s) for s in ((2048, 1024), (2048, 1024), (2048,))]
        g = self._input((2048, 2048), "float32").stop_grad()
        def backward(fn):
            loss = (fn(*values).transpose().float32() * g).sum()
            with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
                grads = jt.grad(loss, values)
            return [v.float32().numpy().copy() for v in grads]

        for got, expected in zip(backward(jt.nn.linear), backward(_reference)):
            np.testing.assert_array_equal(got, expected)

    def test_missing_plan_and_unsupported_launch(self):
        args = [self._input(s) for s in ((2048, 1024), (2048, 1024), (2048,))]
        source = _training_source()
        for needle, replacement in (
                ("add_candidates(op, la, lc, wsize, false, false);", ""),
                ("if (!aligned) return CUBLAS_STATUS_NOT_SUPPORTED;",
                 "return CUBLAS_STATUS_NOT_SUPPORTED;")):
            self.assertEqual(source.count(needle), 1)
            kernel = jt.compile_code(cuda_header=lt._HEADER,
                                     cuda_src=source.replace(needle, replacement))
            with patch.object(lt, "_bf16_bias_kernel", return_value=kernel):
                self._check(args)

    def test_unaligned_import_does_not_consume_a_plan(self):
        x, w, b = [self._input(s) for s in ((2048, 1024), (2048, 1024), (2048,))]
        unaligned = jt.from_dlpack(self._input((2049,)).stop_grad()[1:])
        self.assertEqual(unaligned._storage_offset(), 0)
        self.assertNotEqual(unaligned._storage_address % 16, 0)
        # Instrument a private copy of the generated code. No misaligned
        # call may reach lookup and both aligned calls must share one plan.
        source = _training_source()
        lookup = "Plan* plan = nullptr;"
        launch = "bool launched = false;"
        self.assertIn(lookup, source)
        self.assertIn(launch, source)
        source = source.replace(lookup, "CHECK(aligned); " + lookup)
        source = source.replace(launch, "CHECK(tuned_plans == 1); " + launch)
        kernel = jt.compile_code(cuda_header=lt._HEADER, cuda_src=source)
        with patch.object(lt, "_bf16_bias_kernel", return_value=kernel) as serve:
            for bias in (unaligned, b, unaligned, b):
                y = jt.nn.linear(x, w, bias)
                np.testing.assert_array_equal(y.float32().numpy(),
                                              _reference(x, w, bias).float32().numpy())
            self.assertEqual(serve.call_count, 4)

    def test_captured_training_replays_changing_inputs(self):
        w, b = [self._input(s) for s in ((2048, 1024), (2048,))]

        def step(x, fn=jt.nn.linear):
            y = fn(x, w, b)
            return (y, *jt.grad(y.sum(), [x, w, b]))

        runner = jt.capture_step(step)
        try:
            for _ in range(6):
                x = self._input((2048, 1024))
                expected = step(x, _reference)
                actual = runner(x)
                for got, want in zip(actual, expected):
                    np.testing.assert_array_equal(got.float32().numpy(), want.float32().numpy())
            self.assertIsNone(runner.refused)
            self.assertGreaterEqual(runner.stats["replayed"], 2)
        finally:
            runner.invalidate()


def _training_source():
    regime = lt._cublaslt_regime(0, 1024, 2048, "bfloat16")
    return lt._compiled_cublaslt(regime, 1024, 2048, "bfloat16", bf16_training=True)


_TORCH_SAVED_STORAGE = """
import torch
import jittor as jt
from unittest.mock import patch
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

jt.flags.use_cuda = 1
for target, changed, frozen in ((0, 1, True), (1, 0, True), (2, 1, False), (0, 0, False)):
    for alias in (False, True):
        args = [torch.ones(s, device='cuda', dtype=torch.bfloat16,
                           requires_grad=not (frozen and changed == i))
                for i, s in enumerate(((2048, 1024), (2048, 1024), (2048,)))]
        with patch.object(lt, '_bf16_bias_kernel', wraps=lt._bf16_bias_kernel) as kernel:
            y = torch.nn.functional.linear(*args)
            kernel.assert_called_once()
        y.sync()
        with torch.no_grad():
            dest = args[changed].view(-1) if alias else args[changed]
            dest.copy_(torch.zeros_like(dest))
        try:
            grad, = torch.autograd.grad(y.sum(), args[target])
        except RuntimeError as error:
            if not frozen or 'inplace operation' not in str(error):
                raise
        else:
            assert not frozen and (grad.float().cpu().numpy() == 2048).all()
"""


_MIXED_FRONTEND = """
import unittest
from unittest.mock import patch

import torch
import jittor as jt
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

jt.flags.use_cuda = 1
x = jt.ones((2048, 1024), dtype="bfloat16").start_grad()
w = torch.ones((2048, 1024), device="cuda", dtype=torch.bfloat16, requires_grad=False)
b = jt.ones((2048,), dtype="bfloat16").start_grad()
assert type(x) is jt.Var and type(b) is jt.Var
assert jt.autograd.get_policy() is jt.autograd.NATIVE
with patch.object(lt, "_bf16_bias_kernel", wraps=lt._bf16_bias_kernel) as kernel:
    y = jt.nn.linear(x, w, b)
    kernel.assert_called_once()
y.sync()
with torch.no_grad():
    w.copy_(torch.zeros_like(w))
with unittest.TestCase().assertRaisesRegex(RuntimeError, "inplace operation"):
    jt.grad(y.sum(), x)
"""
