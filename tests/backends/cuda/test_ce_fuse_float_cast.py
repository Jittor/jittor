"""CUDA CE should consume a temporary widening directly, preserving observable casts."""

import sys
import textwrap
import unittest

import numpy as np

from _helpers import capability
from _helpers.child_process import run_child_script

import jittor as jt
from jittor.nn import cross_entropy_loss as ce


def _reference(x, labels, reduction="mean", weight=None):
    x = x.astype(np.float64)
    labels = labels.ravel()
    valid = labels != -100
    safe = np.where(valid, labels, 0)
    rows = np.arange(len(labels))
    scale = valid.astype(np.float64)
    if weight is not None:
        scale *= weight[safe]
    if reduction == "mean":
        scale /= scale.sum()
    z = x - x.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -scale * logp[rows, safe]
    grad = np.exp(logp)
    grad[rows, safe] -= 1
    return (loss if reduction == "none" else loss.sum()), grad * scale[:, None]


def _operand(loss):
    if loss._producer_name() == "reshape":
        loss = loss._input(0)
    assert loss._producer_name() == "fast_cross_entropy", loss._producer_name()
    return loss._input(0)


def _child(code, **env):
    result = run_child_script(textwrap.dedent(code), name="ce_float_cast", text=True,
                              timeout=1800, crash_isolated=True,
                              env=dict(JT_CUDA_KERNEL_MATH="strict", JITTOR_ARGS="", **env))
    assert result.returncode == 0, (result.stdout + result.stderr)[-4000:]
    return result.stdout


@unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "requires CUDA")
class TestCrossEntropyFloatCast(unittest.TestCase):
    def setUp(self):
        scope = jt.flag_scope(use_cuda=1, lazy_execution=1, auto_flush_ops=0)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_shapes_reductions_and_inference(self):
        rng = np.random.RandomState(89)
        for dtype in ("float16", "bfloat16"):
            for pattern in ("direct", "cast_view", "view_cast", "cast_reshape", "contiguous", "spatial"):
                c = 1031 if pattern == "direct" else 24
                shape = ((12, c) if pattern == "direct" else
                         (2, c, 2, 3) if pattern == "spatial" else (3, 4, c))
                x = jt.array(rng.randn(*shape).astype("float32")).cast(dtype)
                values = x.float32().numpy()
                flat = (values.transpose(0, 2, 3, 1) if pattern == "spatial" else values).reshape(-1, c)
                labels = rng.randint(c, size=12).astype("int32")
                labels[2::5] = -100
                if pattern == "spatial":
                    labels = labels.reshape(2, 2, 3)
                t = jt.array(labels)

                def compute():
                    if pattern == "contiguous":
                        return ce(x.float().contiguous().view(-1, c), t, ignore_index=-100, reduction=red)
                    if pattern == "cast_view":
                        return ce(x.float().view(-1, c), t, ignore_index=-100, reduction=red)
                    if pattern == "view_cast":
                        return ce(x.view(-1, c).float(), t, ignore_index=-100, reduction=red)
                    if pattern == "cast_reshape":
                        return ce(x.float().reshape((-1, c)), t, ignore_index=-100, reduction=red)
                    return ce(x.float32(), t, ignore_index=-100, reduction=red)

                for red in ("mean", "sum", "none"):
                    with self.subTest(dtype=dtype, pattern=pattern, reduction=red):
                        loss_ref, grad_ref = _reference(flat, labels, red)
                        if red == "none":
                            loss_ref = loss_ref.reshape(labels.shape)
                        if pattern == "spatial":
                            grad_ref = grad_ref.reshape(2, 2, 3, c).transpose(0, 3, 1, 2)
                        with jt.no_grad():
                            pred = compute()
                            self.assertFalse(pred.requires_grad)
                            self.assertEqual(str(_operand(pred).dtype), dtype)
                            self.assertEqual(str(pred.dtype), "float32")
                            np.testing.assert_allclose(pred.numpy(), loss_ref, rtol=3e-6, atol=2e-6)
                        loss = compute()
                        self.assertEqual(str(_operand(loss).dtype), dtype)
                        self.assertEqual(str(loss.dtype), "float32")
                        dx, = jt.grad(loss.sum() if red == "none" else loss, [x])
                        self.assertEqual(str(dx.dtype), dtype)
                        dx.sync()
                        self.assertEqual(dx.location(), "device")
                        self.assertEqual(loss.location(), "device")
                        np.testing.assert_allclose(loss.numpy(), loss_ref, rtol=3e-6, atol=2e-6)
                        np.testing.assert_allclose(dx.float32().numpy(), grad_ref.reshape(shape),
                                                   rtol=8e-3 if dtype == "bfloat16" else 1e-3,
                                                   atol=1e-7)

    def test_non_tensor_target_reaches_registered_kernel(self):
        from jittor._runtime.dispatch import override_kernel
        from jittor.nn.functional.loss import _ce_cast_candidate, _ensure_cuda_loss_kernels

        _ensure_cuda_loss_kernels()
        labels = [0, 1]
        seen = []

        def custom(output, target, **kwargs):
            seen.append(target)
            return output.sum()

        x = jt.ones((2, 3)).float16()
        self.assertFalse(_ce_cast_candidate(None, labels, None))
        with override_kernel("nn.cross_entropy_loss", "cuda", custom):
            loss = ce(x.float(), labels)
        self.assertEqual(seen, [labels])
        self.assertEqual(loss.item(), 6.)

    def test_weight_stays_float32(self):
        # All three round to 1 in both narrow formats.
        w = np.array([1.00031, 1.00022, 1.00041], dtype="float32")
        labels = np.array([0, 2], dtype="int32")
        weight = jt.array(w).stop_grad()
        for dtype in ("float16", "bfloat16"):
            x = jt.array([[1., -2., 3.], [2., 1., 0.]]).cast(dtype)
            expected, grad = _reference(x.float32().numpy(), labels, "none", w)
            loss = ce(x.float(), jt.array(labels), weight=weight, reduction="none")
            self.assertEqual(str(_operand(loss).dtype), "float32")
            dx, = jt.grad(loss.sum(), [x])
            np.testing.assert_allclose(loss.numpy(), expected, rtol=2e-6)
            np.testing.assert_allclose(dx.float32().numpy(), grad, rtol=5e-3)

    def test_retained_cast_and_view_are_gradient_targets(self):
        labels = np.array([0, 2], dtype="int32")
        t = jt.array(labels)
        x = jt.array([[1., -2., 3.], [2., 1., 0.]]).float16()
        _, expected = _reference(x.float32().numpy(), labels)
        for pattern in ("direct", "named_base", "named_view", "finished", "shared"):
            with self.subTest(pattern=pattern):
                wide = x.float() if pattern != "named_view" else x.float().view(-1, 3)
                if pattern == "finished":
                    wide.sync()
                if pattern == "shared":
                    other = wide * 2
                loss = ce(wide.view(-1, 3), t) if pattern == "named_base" else ce(wide, t)
                self.assertEqual(str(_operand(loss).dtype), "float32")
                dw, = jt.grad(loss, [wide], retain_graph=True)
                dx, = jt.grad(loss, [x], retain_graph=True)
                self.assertEqual(str(dw.dtype), "float32")
                np.testing.assert_allclose(dw.numpy(), expected, atol=2e-7)
                np.testing.assert_allclose(dx.float32().numpy(), expected, rtol=1e-3)
                if pattern == "shared":
                    total, = jt.grad(loss + other.sum(), [wide])
                    np.testing.assert_allclose(total.numpy(), expected + 2, atol=3e-7)

    def test_frame_observers_preserve_fp32_gradient_target(self):
        from jittor.nn.functional.loss import _ce_cast_input

        x = jt.array([[1., -2., 3.], [2., 1., 0.]]).float16()
        t = jt.array([0, 2])
        wide = x.float()
        ref, = jt.grad(ce(wide, t), [wide])
        expected = ref.numpy()
        self.assertGreater(np.max(np.abs(expected)), .1)

        for install, current in ((sys.setprofile, sys.getprofile), (sys.settrace, sys.gettrace)):
            with self.subTest(observer=install.__name__):
                saved = {}

                def observe(frame, event, arg):
                    if frame.f_code is _ce_cast_input.__code__ and event == "call":
                        # Keeping the tuple would leave its element's refcount unchanged.
                        saved["tuple"] = frame.f_locals["operand"]
                    if frame.f_code is ce.__code__:
                        if event == "return":
                            saved["tensor"] = frame.f_locals["output"]
                        return observe

                previous = current()
                try:
                    install(observe)
                    loss = ce(x.float(), t)
                finally:
                    install(previous)
                self.assertNotIn("tuple", saved)
                self.assertEqual(str(_operand(loss).dtype), "float32")
                self.assertEqual(_operand(loss).id, saved["tensor"].id)
                dw, = jt.grad(loss, [saved["tensor"]])
                self.assertEqual(str(dw.dtype), "float32")
                np.testing.assert_array_equal(dw.numpy(), expected)

    def test_hooks_and_stopped_edges(self):
        x = jt.array([[1., -2., 3.], [2., 1., 0.]]).float16()
        labels = np.array([0, 2], dtype="int32")
        t = jt.array(labels)
        loss_ref, expected = _reference(x.float32().numpy(), labels)

        def hooked():
            tmp = x.float()
            tmp.register_hook(lambda g: g * 2)
            return tmp

        loss = ce(hooked(), t)
        self.assertEqual(str(_operand(loss).dtype), "float32")
        dx, = jt.grad(loss, [x])
        np.testing.assert_allclose(dx.float32().numpy(), expected * 2, rtol=1e-3)
        from unittest.mock import patch
        import jittor.nn.functional.loss as _loss_mod
        # Normal execution (eager CE may handle materialized stopped FP32 inputs).
        for make_disc in (lambda: x.float().detach(), lambda: x.float().stop_grad()):
            loss = ce(make_disc(), t)
            self.assertEqual(str(loss.dtype), "float32")
            np.testing.assert_allclose(loss.numpy(), loss_ref, atol=2e-6)
            dx, = jt.grad(loss + x.float().sum(), [x])
            np.testing.assert_array_equal(dx.float32().numpy(), np.ones((2, 3)))
        # Lazy fallback structure check with eager CE temporarily disabled.
        with patch.object(_loss_mod, "_CUDA_EAGER_CE", None):
            for make_disc in (lambda: x.float().detach(), lambda: x.float().stop_grad()):
                loss = ce(make_disc(), t)
                self.assertEqual(str(_operand(loss).dtype), "float32")
                dx, = jt.grad(loss + x.float().sum(), [x])
                np.testing.assert_array_equal(dx.float32().numpy(), np.ones((2, 3)))
        frozen = x.detach().stop_grad()
        independent = frozen.float().start_grad()
        dw, = jt.grad(ce(independent, t), [independent])
        np.testing.assert_allclose(dw.numpy(), expected, atol=2e-7)

    def test_other_consumers_without_a_python_owner_and_capture(self):
        x = jt.ones((2, 5)).float16()
        t = jt.array([0, 2])
        other = []

        def branch():
            wide = x.float()
            other.append(wide * 2)
            return wide

        loss = ce(branch(), t)
        self.assertEqual(str(_operand(loss).dtype), "float32")
        dx, = jt.grad(loss + other[0].sum(), [x])
        _, expected = _reference(np.ones((2, 5)), np.array([0, 2]))
        np.testing.assert_allclose(dx.float().numpy(), expected + 2, rtol=1e-3)
        with jt.flag_scope(keep_graph=1):
            kept = ce(x.float(), t)
            self.assertEqual(str(_operand(kept).dtype), "float32")

    def test_repeat_and_double_backward(self):
        for dtype in ("float16", "bfloat16"):
            x = jt.array([[1., 0., -2.], [2., 0., 1.]]).cast(dtype)
            t = jt.array([0, 2])
            v = jt.array([[1., 3., -5.], [-2., 4., 2.]])
            loss = ce(x.float(), t)
            wide = x.float()
            ref_loss = ce(wide, t)
            self.assertEqual(str(_operand(loss).dtype), dtype)
            self.assertEqual(str(_operand(ref_loss).dtype), "float32")
            dx, = jt.grad(loss, [x], retain_graph=True)
            again, = jt.grad(loss, [x], retain_graph=True)
            hv, = jt.grad((dx.float() * v).sum(), [x])
            ref, = jt.grad(ref_loss, [x], retain_graph=True)
            hv_ref, = jt.grad((ref.float() * v).sum(), [x])
            np.testing.assert_array_equal(dx.float().numpy(), again.float().numpy())
            np.testing.assert_array_equal(hv.float().numpy(), hv_ref.float().numpy())

    def test_mixed_derivative_with_respect_to_upstream_seed(self):
        # FastCrossEntropyBwdOp input 3 is dloss. Its derivative must use
        # the FP32 probabilities, even when the first dx was written narrow.
        logits = np.array([[1., 0., -2.], [2., 0., 1.], [0., 1., 2.]], dtype=np.float64)
        vector = np.array([[1., 3., -5.], [-2., 4., 2.], [3., 1., 1.]], dtype=np.float64)
        for dtype in ("float16", "bfloat16"):
            x = jt.array(logits.astype("float32")).cast(dtype)
            direction = jt.array(vector.astype("float32"))
            for ignored in (False, True):
                labels = np.array([-100] * 3 if ignored else [0, -100, 2], dtype="int32")
                t = jt.array(labels)
                # d/dseed <dx, v> is the per-row dot product of v with
                # softmax(x) - one_hot(t), with the loss reduction applied.
                _, drows = _reference(logits, labels, reduction="none")
                dots = (drows * vector).sum(axis=1)
                analytical = {"none": dots, "sum": dots.sum(),
                              "mean": dots.sum() / max(1, np.count_nonzero(labels != -100))}
                for red in ("sum", "mean", "none"):
                    with self.subTest(dtype=dtype, reduction=red, all_ignored=ignored):
                        seed = (jt.array([1.25, -0.5, 0.75]) if red == "none"
                                else jt.array([1.25]).reshape(()))
                        self.assertTrue(seed.requires_grad)
                        self.assertEqual(str(seed.dtype), "float32")
                        loss = ce(x.float(), t, ignore_index=-100, reduction=red)
                        wide = x.float()
                        ref = ce(wide, t, ignore_index=-100, reduction=red)
                        self.assertEqual(str(_operand(loss).dtype), dtype)
                        self.assertEqual(str(_operand(ref).dtype), "float32")

                        def mixed(value):
                            dx, = jt.grad((value * seed).sum(), [x], retain_graph=True)
                            ds, = jt.grad((dx.float() * direction).sum(), [seed])
                            self.assertEqual(tuple(ds.shape), tuple(seed.shape))
                            return ds.numpy()

                        actual, expected = mixed(loss), mixed(ref)
                        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
                        np.testing.assert_allclose(actual, analytical[red], atol=2e-6, rtol=2e-6)
                        if ignored:
                            np.testing.assert_array_equal(actual, np.zeros_like(expected))
                        else:
                            self.assertGreater(np.max(np.abs(actual)), 1e-3)
                            if red == "none":
                                self.assertEqual(actual[1], 0.)

    def test_slice_and_noncontiguous_fall_back(self):
        x = jt.ones((2, 4, 5)).float16()
        t = jt.zeros((6,), "int32")
        loss = ce(x.float()[..., :-1, :].contiguous().view(-1, 5), t)
        self.assertEqual(str(_operand(loss).dtype), "float32")
        dx, = jt.grad(loss, [x])
        expected = np.tile(np.array([-.8, .2, .2, .2, .2]) / 6, (2, 4, 1))
        expected[:, -1] = 0
        np.testing.assert_allclose(dx.float().numpy(), expected, rtol=1e-3)
        transposed = jt.ones((5, 6)).float16().transpose(0, 1)
        if not transposed._storage_is_contiguous():
            self.assertEqual(str(_operand(ce(transposed.float(), t)).dtype), "float32")

    def test_torch_autocast_and_retention(self):
        _child("""
            import jittor as jt
            import torch
            import torch.nn.functional as F
            import numpy as np
            jt.flags.use_cuda = 1
            jt.flags.lazy_execution = 1
            jt.flags.auto_flush_ops = 0
            t = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
            for dt in (torch.float16, torch.bfloat16):
                x = torch.tensor([[1., 0., -2.], [2., 0., 1.]], device="cuda",
                                 dtype=dt, requires_grad=True)
                wide = x.float()
                held = F.cross_entropy(wide, t)
                wide.retain_grad()
                held.backward()
                assert wide.grad is not None and wide.grad.dtype == torch.float32
                expected = wide.grad.float().cpu().numpy()
                assert np.abs(expected).max() > .1
                for mode in ("explicit", "autocast"):
                    if mode == "explicit":
                        loss = F.cross_entropy(x.float(), t)
                    else:
                        with torch.amp.autocast("cuda", dtype=dt):
                            loss = F.cross_entropy(x, t)
                    assert loss.dtype == torch.float32
                    assert loss._input(0).dtype == dt, mode
                    dx, = torch.autograd.grad(loss, x, create_graph=True)
                    assert dx.dtype == dt
                    np.testing.assert_allclose(loss.item(), held.item(), atol=2e-6)
                    np.testing.assert_allclose(dx.detach().float().cpu().numpy(), expected, rtol=5e-3)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dt):
                    pred = F.cross_entropy(x, t)
                    assert pred.dtype == torch.float32 and not pred.requires_grad
                    assert pred._input(0).dtype == dt
                    np.testing.assert_allclose(pred.item(), held.item(), atol=2e-6)
                frozen = x.detach()
                leaf = frozen.float().requires_grad_(True)
                grad, = torch.autograd.grad(F.cross_entropy(leaf, t), leaf)
                np.testing.assert_allclose(grad.detach().cpu().numpy(), expected, atol=2e-7)
        """, JITTOR_TORCH_SHIM="1", JITTOR_TORCH_KEEP_HOME="1")

    def test_torch_views_and_rejected_holders(self):
        _child("""
            import jittor as jt
            import torch
            import torch.nn.functional as F
            import numpy as np
            from jittor.nn.functional.loss import _ce_cast_input, _ce_cast_candidate

            jt.flags.use_cuda = 1
            jt.flags.lazy_execution = 1
            jt.flags.auto_flush_ops = 0
            # Inspect both view orders while the view ops are still pending,
            # even when a previous subcase has materialized the same input.
            jt.flags.eager_storage_views = 0
            t = torch.arange(6, device="cuda")
            for dtype in (torch.float16, torch.bfloat16):
                for training in (True, False):
                    # Construct a fresh pending tensor in each mode so prior syncs do
                    # not turn view(-1, 8) into a materialized physical storage alias.
                    base = torch.randn((2, 3, 8), dtype=torch.float32, device="cuda")
                    if training:
                        x = base.to(dtype).detach().requires_grad_(True)
                    else:
                        with torch.no_grad():
                            x = base.to(dtype)
                    with torch.enable_grad() if training else torch.no_grad():
                        probe = x.float().view(-1, 8)
                        if not training:
                            assert probe._producer_name() == "clone"
                            probe = probe._input(0)
                        assert probe._producer_name() == "reshape"
                        assert probe._input(0)._producer_unary() == "float32"
                        probe = x.view(-1, 8).float()
                        assert probe._producer_unary() == "float32"
                        assert probe._input(0)._producer_name() in ("reshape", "clone")
                        a = F.cross_entropy(x.float().view(-1, 8), t)
                        b = F.cross_entropy(x.view(-1, 8).float(), t)
                        for loss in (a, b):
                            assert loss._producer_name() == "fast_cross_entropy"
                            assert loss.dtype == torch.float32
                            operand = loss._input(0)
                            assert operand.dtype == dtype, (training, operand.dtype)
                            if training:
                                if operand._producer_name() == "reshape":
                                    operand = operand._input(0)
                                assert operand._producer_name() == "copy"
                        np.testing.assert_allclose(a.item(), b.item(), atol=2e-6)
                        if training:
                            da, = torch.autograd.grad(a, x)
                            db, = torch.autograd.grad(b, x)
                            np.testing.assert_array_equal(da.detach().float().cpu().numpy(),
                                                          db.detach().float().cpu().numpy())
                # Separate materialized-input no_grad check: physical storage views
                # have no pending producer yet still fuse cleanly into narrow CE.
                with torch.no_grad():
                    x_mat = torch.randn((2, 3, 8), dtype=dtype, device="cuda")
                    x_mat.sync()
                    v_mat = x_mat.view(-1, 8)
                    assert v_mat.is_finished and v_mat._mem_ptr_now == x_mat._mem_ptr_now and v_mat._mem_ptr_now != 0
                    la = F.cross_entropy(x_mat.float().view(-1, 8), t)
                    lb = F.cross_entropy(x_mat.view(-1, 8).float(), t)
                    for loss in (la, lb):
                        assert loss._producer_name() == "fast_cross_entropy"
                        assert loss.dtype == torch.float32
                        assert loss._input(0).dtype == dtype
                    np.testing.assert_allclose(la.item(), lb.item(), atol=2e-6)

            x = torch.randn((2, 3, 8), dtype=torch.float16, device="cuda", requires_grad=True)

            def annotated():
                result = x.view(-1, 8).float()
                result.user_marker = "keep"
                return result

            assert F.cross_entropy(annotated(), t)._input(0).dtype == torch.float32
            labels = t.view(1, 2, 3)
            root = x.float()
            spatial = root.view(1, 8, 2, 3)
            assert _ce_cast_input((spatial,)) is spatial
            assert spatial._view_base_object() is root
            loss = F.cross_entropy(spatial, labels)
            assert loss._input(0).dtype == torch.float32
            ds, = torch.autograd.grad(loss, spatial)
            assert ds.abs().max().item() > 0
            calls = []
            class Stateful(torch.Tensor):
                def transpose(self, *axes):
                    calls.append(self.marker)
                    return super().transpose(*axes)

            special = torch.Tensor._make_subclass(Stateful, spatial, False)
            special.marker = "kept"
            assert not _ce_cast_candidate(special, labels, None, torch.Tensor)
            with torch.no_grad():
                assert _ce_cast_input((special,)) is special
                F.cross_entropy(special, labels).item()
            assert calls == ["kept"]
        """, JITTOR_TORCH_SHIM="1", JITTOR_TORCH_KEEP_HOME="1")

    def test_torch_private_cublas_product_needs_no_snapshot(self):
        _child("""
            import jittor as jt
            import torch
            import torch.nn.functional as F
            import numpy as np
            jt.flags.use_cuda = 1
            jt.flags.lazy_execution = 1
            jt.flags.auto_flush_ops = 0
            jt.flags.eager_other_op_dispatch = 0
            # Keep rows below the cuBLASLt custom Function threshold. Its
            # tape aliases the code output and is deliberately ineligible.
            t = torch.arange(32, device="cuda")
            for dt in (torch.float16, torch.bfloat16):
                for kind in ("linear", "matmul"):
                    h = torch.randn((32, 64), device="cuda", dtype=dt, requires_grad=True)
                    shape = (128, 64) if kind == "linear" else (64, 128)
                    w = torch.randn(shape, device="cuda", dtype=dt, requires_grad=True)
                    if kind == "linear":
                        loss = F.cross_entropy(F.linear(h, w).float(), t)
                        held = F.linear(h, w)
                    else:
                        loss = F.cross_entropy((h @ w).float(), t)
                        held = h @ w
                    assert loss._producer_name() == "fast_cross_entropy"
                    operand = loss._input(0)
                    assert operand.dtype == dt
                    assert operand._producer_name() == "cublas_matmul", (kind, operand._producer_name())
                    assert held._producer_name() == "cublas_matmul"
                    # The very same producer must still be snapshotted if
                    # Python retains its output and can mutate that storage.
                    control = F.cross_entropy(held.float(), t)
                    assert control._input(0)._producer_name() == "copy"
                    grads = torch.autograd.grad(loss, (h, w))
                    reference = torch.autograd.grad(control, (h, w))
                    np.testing.assert_allclose(loss.item(), control.item(), atol=2e-6)
                    for actual, expected in zip(grads, reference):
                        assert actual.dtype == dt
                        np.testing.assert_allclose(actual.detach().float().cpu().numpy(),
                                                   expected.detach().float().cpu().numpy(),
                                                   rtol=1e-3, atol=1e-6)
        """, JITTOR_TORCH_SHIM="1", JITTOR_TORCH_KEEP_HOME="1")

    def test_torch_widen_stamp_must_match_source(self):
        _child("""
            import jittor as jt
            import torch
            import torch.nn.functional as F
            jt.flags.use_cuda = 1
            jt.flags.lazy_execution = 1
            jt.flags.auto_flush_ops = 0
            with torch.no_grad():
                x = torch.randn((8, 16), device="cuda", dtype=torch.bfloat16)
                t = torch.arange(8, device="cuda")
                ptr, version = x.var_ptr, x._saved_storage_version()

                def tagged(stamp):
                    wide = x.float()
                    wide._jt_widen_src = (x, stamp)
                    return wide

                good = F.cross_entropy(tagged((ptr, version)), t)
                assert good._input(0).dtype == x.dtype
                malformed = [None, (ptr,), (ptr + 1, version), (ptr, version[:2]),
                             (ptr, [None, 0, 0]), (ptr, [1 << 100, 0, 0])]
                for i in range(3):
                    stale = version.copy()
                    stale[i] += 1
                    malformed.append((ptr, stale))
                for stamp in malformed:
                    loss = F.cross_entropy(tagged(stamp), t)
                    assert loss._input(0).dtype == torch.float32, stamp
        """, JITTOR_TORCH_SHIM="1", JITTOR_TORCH_KEEP_HOME="1")

    def test_torch_mutation_after_forward_preserves_snapshot(self):
        _child("""
            import jittor as jt
            import torch
            import torch.nn.functional as F
            import numpy as np
            jt.flags.use_cuda = 1
            jt.flags.lazy_execution = 1
            jt.flags.auto_flush_ops = 0
            t = torch.arange(8, device="cuda")
            for dt in (torch.float16, torch.bfloat16):
                for mode in ("explicit", "autocast"):
                    for writer in ("direct", "view", "detach"):
                        x = torch.randn((8, 64), device="cuda", dtype=dt, requires_grad=True)
                        wide = x.float()
                        ref = F.cross_entropy(wide, t)
                        assert ref._input(0).dtype == torch.float32
                        ref_value = ref.item()
                        if mode == "explicit":
                            loss = F.cross_entropy(x.float(), t)
                        else:
                            with torch.amp.autocast("cuda", dtype=dt):
                                loss = F.cross_entropy(x, t)
                        operand = loss._input(0)
                        assert operand.dtype == dt and operand._producer_name() == "copy"
                        del operand
                        np.testing.assert_allclose(loss.item(), ref_value, atol=2e-6)
                        with torch.no_grad():
                            dst = x if writer == "direct" else x[:] if writer == "view" else x.detach()
                            # Exercise both the tensor fast-copy attempt and
                            # the scalar broadcast fallback for each alias.
                            if dt == torch.float16:
                                dst.copy_(torch.zeros_like(x))
                            else:
                                dst.copy_(0)
                            assert x.abs().max().item() == 0
                        expected, = torch.autograd.grad(ref, x, retain_graph=True)
                        dx, = torch.autograd.grad(loss, x)
                        expected = expected.detach().float().cpu().numpy()
                        assert np.abs(expected).max() > .01
                        np.testing.assert_allclose(dx.detach().float().cpu().numpy(), expected,
                                                   rtol=.009 if dt == torch.bfloat16 else .0011,
                                                   atol=1e-7, err_msg=mode + "/" + writer)
        """, JITTOR_TORCH_SHIM="1", JITTOR_TORCH_KEEP_HOME="1")

    def test_peak_excludes_wide_logits_and_gradient(self):
        peaks = []
        for held in ("1", "0"):
            output = _child("""
                import os
                import jittor as jt
                from jittor.nn import cross_entropy_loss as ce
                jt.flags.use_cuda = 1
                jt.flags.lazy_execution = 1
                jt.flags.auto_flush_ops = 0
                with jt.no_grad():
                    x = jt.random((512, 65536), dtype="bfloat16")
                    jt.sync_all(True)
                x.start_grad()
                t = jt.zeros((512,), "int32")
                jt.sync_all(True)
                with jt.flag_scope(profile_memory_enable=2):
                    if os.environ["HOLD_CAST"] == "1":
                        wide = x.float()
                        loss = ce(wide, t)
                    else:
                        loss = ce(x.float(), t)
                    operand = loss._input(0)
                    if os.environ["HOLD_CAST"] == "0":
                        assert str(operand.dtype) == "bfloat16"
                        assert operand._producer_name() == "copy"
                    else:
                        assert str(operand.dtype) == "float32"
                    del operand
                    dx, = jt.grad(loss, [x])
                    dx.sync()
                    jt.sync_all(True)
                    assert dx.location() == "device"
                    print("PEAK", jt.core.get_peak_device_used_memory(jt.current_device()))
            """, HOLD_CAST=held)
            peaks.append(int(next(line.split()[1] for line in output.splitlines()
                                  if line.startswith("PEAK "))))
        baseline, fused = peaks
        logits = 512 * 65536 * 2
        self.assertGreaterEqual(fused, logits)
        # First-order training retains x, a narrow snapshot and dx. Higher
        # derivatives deliberately widen when recomputing probabilities.
        self.assertLess(fused, 3 * logits + 2**20)
        self.assertGreaterEqual(baseline - fused, 2 * logits - 2**20)

    def test_private_cublas_batched_matmul_skips_snapshot_while_retained_keeps_it(self):
        rng = np.random.RandomState(97)
        labels = rng.randint(16, size=12).astype("int32")
        t = jt.array(labels)
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                a = jt.array(rng.randn(2, 6, 8).astype("float32")).cast(dtype).start_grad()
                b = jt.array(rng.randn(2, 8, 16).astype("float32")).cast(dtype).start_grad()
                # Private unretained batched matmul skips the narrow copy snapshot.
                loss_priv = ce(jt.bmm(a, b).float().reshape((-1, 16)), t)
                op_priv = _operand(loss_priv)
                self.assertEqual(str(op_priv.dtype), dtype)
                self.assertEqual(op_priv._producer_name(), "reshape")
                self.assertEqual(op_priv._input(0)._producer_name(), "cublas_batched_matmul")
                # Retained batched matmul output keeps the narrow copy snapshot.
                held = jt.bmm(a, b)
                loss_held = ce(held.float().reshape((-1, 16)), t)
                op_held = _operand(loss_held)
                self.assertEqual(str(op_held.dtype), dtype)
                self.assertEqual(op_held._producer_name(), "reshape")
                self.assertEqual(op_held._input(0)._producer_name(), "copy")
                self.assertEqual(op_held._input(0)._input(0)._producer_name(), "cublas_batched_matmul")
                da_p, db_p = jt.grad(loss_priv, [a, b])
                da_h, db_h = jt.grad(loss_held, [a, b])
                np.testing.assert_allclose(loss_priv.numpy(), loss_held.numpy(), atol=2e-6)
                np.testing.assert_array_equal(da_p.float32().numpy(), da_h.float32().numpy())
                np.testing.assert_array_equal(db_p.float32().numpy(), db_h.float32().numpy())
