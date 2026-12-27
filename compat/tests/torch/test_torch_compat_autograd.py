"""Torch-grade autograd-semantics regression tests for ``import torch``.

Part of the torch-grade test-suite rewrite (round 3). Like ``test_torch_compat_ops.py``
this is a structured ``unittest`` module: every check compares jittor-as-torch's autograd
against the ANALYTIC gradient (computed by hand), and runs on BOTH CPU and CUDA (when the
build has it), so it locks autograd *semantics* rather than jittor self-consistency.

Covered: ``jt.grad`` / ``torch.autograd.grad`` / ``Var.backward`` basics; analytic grads
of ``a*b``, ``exp``, ``log``, ``matmul``, ``sum``, ``mean``, chained/composed expressions;
``stop_grad`` and ``no_grad``; gradient accumulation (sum of grads); backward through
``F.relu`` and ``softmax``; and HIGHER-ORDER (2nd) gradients via both ``jt.grad`` of a
grad and ``torch.autograd.grad(create_graph=True)``.

Notes:
  * jittor's ``jt.grad(loss, targets)`` returns a LIST even for a single target (the
    torch_compat shim coerces a lone Var target into ``[var]``); we index ``[0]``.
  * jittor has no 0-d scalars -- a reduced loss is shape ``(1,)``. ``jt.grad`` needs a
    scalar-ish loss, so we ``.sum()`` outputs before differentiating, exactly as torch
    users do.

Run:  python -m pytest compat/tests/torch/test_torch_compat_autograd.py
      python -m pytest compat/tests/torch/test_torch_compat_autograd.py
"""

from _helpers import capability as _test_capability
import unittest
import numpy as np
import torch
import jittor as jt
from jittor.autograd import EXPLICIT_REQUIRES_GRAD, policy_scope

# The legacy cuda sweep label also exercises the registered ACL/ROCm backend.
_DEVICES = [("cpu", 0)] + ([("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else [])


def both_devices(fn):
    """Run ``fn(device_name)`` once per available device under the right flag scope."""
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            fn(name)


def grad1(loss, x, **kw):
    """jt.grad of a single target -> the grad Var (jt.grad always returns a list)."""
    g = jt.grad(loss, [x], **kw)
    return g[0]


class Base(unittest.TestCase):
    def ac(self, got, ref, atol=1e-5, rtol=1e-5, msg=""):
        g = np.asarray(got); r = np.asarray(ref)
        self.assertEqual(tuple(g.shape), tuple(r.shape), f"shape {g.shape}!={r.shape}; {msg}")
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)


class TestCustomFunctionCompatibility(Base):
    def test_native_function_skips_torch_context_recording(self):

        class NativeFunction(jt.Function):
            def execute(self, value):
                return value * value

            def grad(self, grad_output):
                return grad_output

        function = NativeFunction()
        value = jt.array(np.ones((2, 3), dtype="float32"))
        function(value)
        self.assertNotIn("_fwd_input_shapes", function.__dict__)
        self.assertNotIn("_fwd_outputs", function.__dict__)
        self.assertNotIn("needs_input_grad", function.__dict__)

    def test_torch_style_function_keeps_context_and_broadcast_grad(self):
        # The torch bookkeeping lives on the per-call CONTEXT -- the object
        # handed to forward()/backward() as torch's `ctx` -- not on the
        # Function instance, exactly as in torch, where the instance is not
        # observable at all. So capture the ctx from inside execute() and
        # assert on it; asserting on `function` would be asserting that state
        # leaked back onto the shared instance.
        seen = {}

        class TorchStyleFunction(torch.autograd.Function):
            def execute(self, value, bias):
                seen["ctx"] = self
                self.seen_needs_input_grad = self.needs_input_grad
                return value + bias

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, grad_output

        function = TorchStyleFunction()
        value = jt.array(np.ones((2, 3), dtype="float32"))
        bias = jt.array(np.ones((1, 3), dtype="float32"))
        output = function(value, bias)
        grad_value, grad_bias = jt.grad(output.sum(), [value, bias])

        ctx = seen["ctx"]
        self.assertIsNot(ctx, function)
        self.assertEqual(ctx.seen_needs_input_grad, (True, True))
        self.assertEqual(ctx._fwd_input_shapes, [(2, 3), (1, 3)])
        self.assertEqual([o[0] for o in ctx._fwd_outputs], [(2, 3)])
        # ... and none of it is left on the instance, so a second call cannot
        # inherit the first call's shapes or requires-grad flags.
        for name in ("needs_input_grad", "_fwd_input_shapes", "_fwd_outputs"):
            self.assertNotIn(name, function.__dict__)
        self.ac(grad_value.numpy(), np.ones((2, 3), dtype="float32"))
        self.ac(grad_bias.numpy(), np.full((1, 3), 2.0, dtype="float32"))

    def test_new_style_function_setup_context_reaches_backward(self):
        class NewStyle(torch.autograd.Function):
            @staticmethod
            def forward(value):
                return value.detach()

            @staticmethod
            def setup_context(ctx, inputs, output):
                self.assertEqual(len(inputs), 1)
                self.assertIsNotNone(output)
                ctx.scale = 3

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * ctx.scale

        def body(device):
            value = torch.tensor([1., 2.], device=device, requires_grad=True)
            result = NewStyle.apply(value)
            grad = jt.grad(result.sum(), [value])[0]
            self.ac(grad.numpy(), [3., 3.], msg=device)

        both_devices(body)

    def test_an_unused_output_reaches_backward_as_zeros_not_none(self):
        # torch's materialize_grads=True: an output that does not reach the
        # differentiated scalar arrives at backward() as zeros_like(output).
        # The shim needs the forward outputs' shapes to build those zeros, and
        # it records them AFTER the forward returns -- so recording them on the
        # Function instance put them somewhere backward() never looks (the
        # context was copied from the instance before the call). backward()
        # then got None and the user's arithmetic raised.
        class TwoOutputs(torch.autograd.Function):
            def execute(self, value):
                return value * 2, value * 3

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                return grad_a * 2 + grad_b * 3

        value = jt.array(np.ones(4, dtype="float32"))
        first, _second = TwoOutputs()(value)
        grad_value = jt.grad(first.sum(), [value])[0]
        self.ac(grad_value.numpy(), np.full(4, 2.0, dtype="float32"))

    def test_a_second_call_does_not_steal_the_first_calls_context(self):
        # One instance, two calls with different shapes. Each call's backward
        # must use its OWN forward's input/output shapes.
        class TwoOutputs(torch.autograd.Function):
            def execute(self, value, bias):
                return value + bias, value * 3

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                return grad_a + grad_b * 3, grad_a

        function = TwoOutputs()
        v1 = jt.array(np.ones((2, 3), dtype="float32"))
        b1 = jt.array(np.ones((1, 3), dtype="float32"))
        out1, _ = function(v1, b1)
        v2 = jt.array(np.ones((7, 5), dtype="float32"))
        b2 = jt.array(np.ones((7, 5), dtype="float32"))
        out2, _ = function(v2, b2)

        g1v, g1b = jt.grad(out1.sum(), [v1, b1])
        self.ac(g1v.numpy(), np.ones((2, 3), dtype="float32"))
        self.ac(g1b.numpy(), np.full((1, 3), 2.0, dtype="float32"))
        g2v, g2b = jt.grad(out2.sum(), [v2, b2])
        self.ac(g2v.numpy(), np.ones((7, 5), dtype="float32"))
        self.ac(g2b.numpy(), np.ones((7, 5), dtype="float32"))


# ------------------------------------------------------------------ analytic gradients

class TestAnalyticGrad(Base):
    def test_mul_grad(self):
        # d/da sum(a*b) = b ;  d/db sum(a*b) = a
        rng = np.random.RandomState(0)
        a0 = rng.randn(4).astype("float32"); b0 = rng.randn(4).astype("float32")
        def body(dev):
            a = jt.array(a0); b = jt.array(b0)
            ga, gb = jt.grad((a * b).sum(), [a, b])
            self.ac(ga.numpy(), b0, atol=1e-6, msg=f"d(a*b)/da {dev}")
            self.ac(gb.numpy(), a0, atol=1e-6, msg=f"d(a*b)/db {dev}")
        both_devices(body)

    def test_exp_grad(self):
        # d/dx sum(exp(x)) = exp(x)
        x0 = np.random.RandomState(1).randn(5).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(jt.exp(x).sum(), x).numpy(), np.exp(x0), atol=1e-5,
                    msg=f"d exp {dev}")
        both_devices(body)

    def test_log_grad(self):
        # d/dx sum(log(x)) = 1/x
        x0 = (np.random.RandomState(2).rand(5) + 0.5).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(jt.log(x).sum(), x).numpy(), 1.0 / x0, atol=1e-5,
                    msg=f"d log {dev}")
        both_devices(body)

    def test_sum_grad(self):
        # d/dx sum(x) = ones
        x0 = np.random.RandomState(3).randn(3, 4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(x.sum(), x).numpy(), np.ones_like(x0), atol=1e-6,
                    msg=f"d sum {dev}")
        both_devices(body)

    def test_mean_grad(self):
        # d/dx mean(x) = 1/N
        x0 = np.random.RandomState(4).randn(6).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(x.mean(), x).numpy(), np.full(6, 1.0 / 6, "float32"),
                    atol=1e-6, msg=f"d mean {dev}")
        both_devices(body)

    def test_matmul_grad(self):
        # y = A @ B ;  d/dA sum(y) = ones(NxK) @ B^T ;  d/dB sum(y) = A^T @ ones(NxK)
        rng = np.random.RandomState(5)
        A0 = rng.randn(3, 4).astype("float32"); B0 = rng.randn(4, 5).astype("float32")
        def body(dev):
            A = jt.array(A0); B = jt.array(B0)
            gA, gB = jt.grad(jt.matmul(A, B).sum(), [A, B])
            self.ac(gA.numpy(), np.ones((3, 5)) @ B0.T, atol=1e-5, msg=f"dA {dev}")
            self.ac(gB.numpy(), A0.T @ np.ones((3, 5)), atol=1e-5, msg=f"dB {dev}")
        both_devices(body)

    def test_pow_grad(self):
        # d/dx sum(x^3) = 3 x^2
        x0 = np.random.RandomState(6).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1((x * x * x).sum(), x).numpy(), 3 * x0 ** 2, atol=1e-4,
                    msg=f"d x^3 {dev}")
        both_devices(body)

    def test_chain_grad(self):
        # d/dx sum(3*x^2) = 6x
        x0 = np.random.RandomState(7).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(((x * x) * 3).sum(), x).numpy(), 6 * x0, atol=1e-4,
                    msg=f"chain 6x {dev}")
        both_devices(body)

    def test_composed_grad(self):
        # f = sum(exp(2x) + log(x^2+1));  f' = 2 exp(2x) + 2x/(x^2+1)
        x0 = np.random.RandomState(8).randn(5).astype("float32")
        ref = 2 * np.exp(2 * x0) + 2 * x0 / (x0 ** 2 + 1)
        def body(dev):
            x = jt.array(x0)
            loss = (jt.exp(2 * x) + jt.log(x * x + 1)).sum()
            self.ac(grad1(loss, x).numpy(), ref, atol=1e-4, rtol=1e-4,
                    msg=f"composed {dev}")
        both_devices(body)


# -------------------------------------------------------------- autograd.grad / backward

class TestAutogradGradAPI(Base):
    def test_autograd_functional_vjp_module(self):
        from torch.autograd.functional import vjp
        x0 = np.random.RandomState(9).randn(4).astype("float32")
        seed0 = np.random.RandomState(90).randn(4).astype("float32")
        def body(dev):
            out, grad = vjp(lambda x: x * x, jt.array(x0), jt.array(seed0))
            self.ac(out.numpy(), x0 * x0, atol=1e-6, msg=f"functional.vjp out {dev}")
            self.ac(grad.numpy(), 2 * x0 * seed0, atol=1e-5,
                    msg=f"functional.vjp grad {dev}")
        both_devices(body)

    def test_autograd_grad_single(self):
        x0 = np.random.RandomState(10).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            (g,) = torch.autograd.grad((x * x).sum(), x)
            self.ac(g.numpy(), 2 * x0, atol=1e-5, msg=f"autograd.grad {dev}")
        both_devices(body)

    def test_autograd_grad_multi_inputs(self):
        rng = np.random.RandomState(11)
        a0 = rng.randn(3).astype("float32"); b0 = rng.randn(3).astype("float32")
        def body(dev):
            a = jt.array(a0); b = jt.array(b0)
            ga, gb = torch.autograd.grad((a * b + a).sum(), [a, b])
            self.ac(ga.numpy(), b0 + 1, atol=1e-5, msg=f"ga {dev}")
            self.ac(gb.numpy(), a0, atol=1e-5, msg=f"gb {dev}")
        both_devices(body)

    def test_autograd_grad_with_grad_outputs(self):
        # vector-Jacobian product: grad_outputs weights each output element.
        rng = np.random.RandomState(12)
        x0 = rng.randn(4).astype("float32"); w0 = rng.randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            y = x * x                              # dy_i/dx_i = 2 x_i
            (g,) = torch.autograd.grad(y, x, grad_outputs=jt.array(w0))
            self.ac(g.numpy(), w0 * 2 * x0, atol=1e-5, msg=f"vjp {dev}")
        both_devices(body)

    def test_backward_through_permutation_with_explicit_seed(self):
        def body(dev):
            values = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
            x = torch.tensor(values, device=dev, requires_grad=True)
            out = (x * x).transpose(1, 2)
            seed = torch.tensor(values + 1, device=dev).transpose(1, 2)
            out.backward(seed, retain_graph=True)
            self.ac(out.detach().cpu().numpy(), (values ** 2).transpose(0, 2, 1))
            self.ac(x.grad.cpu().numpy(), 2 * values * (values + 1))
            out.backward(seed + 1)
            self.ac(x.grad.cpu().numpy(), 2 * values * (2 * values + 3))
        both_devices(body)

    def test_backward_materializes_lazy_seed_before_hooks(self):
        buf = np.array([1., 2.], dtype=np.float32)

        def overwrite_source(grad):
            buf.fill(0)
            return grad

        with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
            x = torch.ones(2, device="cpu", requires_grad=True)
            seed = torch.from_numpy(buf) * 2
            x.register_hook(overwrite_source)
            x.backward(seed)
            np.testing.assert_array_equal(buf, [0., 0.])
            np.testing.assert_array_equal(x.grad.numpy(), [2., 4.])

    def test_backward_sets_grad(self):
        # torch-style: loss.backward() then read leaf .grad (no optimizer leaf path).
        x0 = np.random.RandomState(13).randn(4).astype("float32")
        def body(dev):
            # torch's backward/grad live on Tensor since the frontends split.
            x = torch.tensor(x0, requires_grad=True)
            (x * x).sum().backward()
            self.assertIsNotNone(getattr(x, "grad", None), f"x.grad set {dev}")
            self.ac(x.grad.numpy(), 2 * x0, atol=1e-5, msg=f"backward grad {dev}")
        both_devices(body)

    def test_backward_rejects_broadcastable_gradient(self):
        def body(dev):
            x = torch.ones(2, 3, device=dev, requires_grad=True)
            y = x.transpose(0, 1)
            for shape in [(), (2,), (1, 2), (3, 1)]:
                with self.subTest(device=dev, shape=shape):
                    with self.assertRaisesRegex(RuntimeError, "Mismatch in shape"):
                        y.backward(torch.ones(shape, device=dev))
                    self.assertIsNone(x.grad)
            # A rejected seed must leave the graph usable.
            y.backward(torch.ones_like(y))
            self.ac(x.grad.cpu().numpy(), np.ones((2, 3)))
        both_devices(body)


# ------------------------------------------------------------------------ stop / no_grad

class TestStopNoGrad(Base):
    def test_stop_grad_blocks(self):
        # loss = sum(stop_grad(2x) * x); only the bare x factor carries grad -> grad = 2x.
        x0 = np.random.RandomState(14).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            y = x * 2
            loss = (y.stop_grad() * x).sum()
            self.ac(grad1(loss, x).numpy(), 2 * x0, atol=1e-5, msg=f"stop_grad {dev}")
        both_devices(body)

    def test_no_grad_detaches(self):
        # inside torch.no_grad(), produced tensors don't require grad.
        x0 = np.random.RandomState(15).randn(3).astype("float32")
        def body(dev):
            with torch.no_grad():
                x = jt.array(x0)
                z = x * 2
            self.assertFalse(bool(getattr(z, "requires_grad", False)),
                             f"no_grad detaches {dev}")
        both_devices(body)

    def test_detach_clears_requires_grad_in_torch_policy(self):
        x0 = np.random.RandomState(150).randn(3).astype("float32")
        def body(dev):
            with policy_scope(EXPLICIT_REQUIRES_GRAD):
                x = torch.tensor(x0, requires_grad=True)
                detached = (x * 2).detach()
                self.assertFalse(bool(detached.requires_grad),
                                 f"detach requires_grad {dev}")
                self.assertTrue(bool(detached.is_stop_grad()),
                                f"detach stop_grad {dev}")
        both_devices(body)

    def test_native_stop_grad_uses_native_requires_grad_state(self):
        x0 = np.random.RandomState(151).randn(3).astype("float32")
        def body(dev):
            x = jt.array(x0)
            x.requires_grad = True
            from jittor.compat.torch.tensor_state import get_tensor_state
            state = get_tensor_state(jt)
            self.assertFalse(hasattr(state, "requires_grad"))
            x.stop_grad()
            self.assertFalse(bool(x.requires_grad), f"stop_grad flag {dev}")
            self.assertNotIn("_torch_tensor_state", vars(jt))
        both_devices(body)

    def test_is_stop_grad(self):
        x0 = np.random.RandomState(16).randn(3).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.assertFalse(x.is_stop_grad(), f"trainable {dev}")
            xs = x.stop_grad()
            self.assertTrue(xs.is_stop_grad(), f"stopped {dev}")
        both_devices(body)


# ------------------------------------------------------------- accumulation / nn backward

class TestAccumAndNN(Base):
    def test_grad_accumulation(self):
        # grads of two separate losses sum: d(2x)/dx + d(3x)/dx = 2 + 3 = 5.
        x0 = np.random.RandomState(17).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            g1 = grad1((x * 2).sum(), x)
            g2 = grad1((x * 3).sum(), x)
            self.ac((g1 + g2).numpy(), np.full(4, 5.0, "float32"), atol=1e-6,
                    msg=f"grad accum {dev}")
        both_devices(body)

    def test_backward_accumulates_into_grad(self):
        # two backward() calls accumulate into the same leaf .grad (torch semantics).
        x0 = np.random.RandomState(170).randn(4).astype("float32")
        def body(dev):
            # torch's backward/grad live on Tensor since the frontends split.
            x = torch.tensor(x0, requires_grad=True)
            (x * 2).sum().backward()
            (x * 3).sum().backward()
            self.ac(x.grad.numpy(), np.full(4, 5.0, "float32"), atol=1e-5,
                    msg=f"backward accum {dev}")
        both_devices(body)

    def test_relu_backward(self):
        # d/dx sum(relu(x)) = 1[x>0]
        x0 = np.random.RandomState(18).randn(6).astype("float32")
        def body(dev):
            x = jt.array(x0)
            self.ac(grad1(jt.nn.relu(x).sum(), x).numpy(),
                    (x0 > 0).astype("float32"), atol=1e-6, msg=f"relu bwd {dev}")
        both_devices(body)

    def test_softmax_backward_sums_to_zero(self):
        # softmax outputs sum to 1 (constant) -> d/dx sum(softmax(x)) = 0.
        x0 = np.random.RandomState(19).randn(5).astype("float32")
        def body(dev):
            x = jt.array(x0)
            g = grad1(jt.nn.softmax(x, dim=-1).sum(), x).numpy()
            self.ac(g, np.zeros(5, "float32"), atol=1e-5, msg=f"softmax sum bwd {dev}")
        both_devices(body)

    def test_softmax_backward_jacobian(self):
        # weighted softmax backward against the analytic Jacobian-vector product:
        # for s = softmax(x), grad of sum(w*s) w.r.t x is s*(w - sum(w*s)).
        rng = np.random.RandomState(190)
        x0 = rng.randn(5).astype("float32"); w0 = rng.randn(5).astype("float32")
        e = np.exp(x0 - x0.max()); s = e / e.sum()
        ref = s * (w0 - (w0 * s).sum())
        def body(dev):
            x = jt.array(x0)
            loss = (jt.nn.softmax(x, dim=-1) * jt.array(w0)).sum()
            self.ac(grad1(loss, x).numpy(), ref, atol=1e-5, msg=f"softmax jvp {dev}")
        both_devices(body)


# ----------------------------------------------------------------------- higher order

class TestHigherOrder(Base):
    def test_second_order_pow(self):
        # d2/dx2 sum(x^3) = 6x  (jittor's grad is itself differentiable).
        x0 = np.random.RandomState(20).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            g1 = grad1((x * x * x).sum(), x)       # 3 x^2
            g2 = grad1(g1.sum(), x)                # 6 x
            self.ac(g2.numpy(), 6 * x0, atol=1e-4, msg=f"2nd order x^3 {dev}")
        both_devices(body)

    def test_second_order_exp(self):
        # d2/dx2 sum(exp(x)) = exp(x)
        x0 = np.random.RandomState(21).randn(3).astype("float32")
        def body(dev):
            x = jt.array(x0)
            g1 = grad1(jt.exp(x).sum(), x)
            g2 = grad1(g1.sum(), x)
            self.ac(g2.numpy(), np.exp(x0), atol=1e-4, rtol=1e-4,
                    msg=f"2nd order exp {dev}")
        both_devices(body)

    def test_second_order_via_autograd_create_graph(self):
        # torch idiom: autograd.grad(..., create_graph=True) then differentiate again.
        x0 = np.random.RandomState(22).randn(4).astype("float32")
        def body(dev):
            x = jt.array(x0)
            (g1,) = torch.autograd.grad((x * x * x).sum(), x, create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), x)
            self.ac(g2.numpy(), 6 * x0, atol=1e-4,
                    msg=f"create_graph 2nd order {dev}")
        both_devices(body)


class TestDeferredDynamicViewAutograd(Base):
    def test_deferred_slice_provisional_token_and_deep_view_chain(self):
        # Deferred dynamic slicing followed by reshape/view (and >10-edge view chains)
        # must propagate source storage-version tokens across provisional view tokens
        # without triggering false in-place modification errors during backward().
        exp = np.array([2.0, 0.0, 6.0, 0.0, 10.0, 0.0], dtype="float32")
        def body(dev):
            with jt.flag_scope(lazy_execution=1):
                for mode in ("reshape", "view", "deep_view"):
                    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32,
                                     device=dev, requires_grad=True)
                    selected = x[x > 0]
                    sliced = selected[::2]
                    if mode == "reshape":
                        v = sliced.reshape(-1, 1)
                    elif mode == "view":
                        v = sliced.view(-1, 1)
                    else:
                        v = sliced.view(-1, 1)
                        for k in range(12):
                            v = v.view(1, -1) if (k % 2 == 0) else v.view(-1, 1)
                    loss = (v * v).sum()
                    loss.backward()
                    self.ac(x.grad.cpu().numpy(), exp, atol=1e-5, rtol=1e-5,
                            msg=f"deferred slice {mode} {dev}")

                # Genuine in-place mutation of a deferred view chain MUST still raise!
                x_mut = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32,
                                     device=dev, requires_grad=True)
                sel_m = x_mut[x_mut > 0]
                sl_m = sel_m[::2]
                v_m = sl_m.view(-1, 1)
                loss_m = (v_m * v_m).sum()
                with torch.no_grad():
                    sl_m.add_(1.0)
                with self.assertRaisesRegex(RuntimeError, "inplace"):
                    loss_m.backward()
        both_devices(body)

    def test_deferred_dynamic_mean_and_singleton_broadcast_and_inplace_guard(self):
        def body(dev):
            with jt.flag_scope(lazy_execution=1):
                # Deferred masked_select + mean() backward
                xm = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32,
                                  device=dev, requires_grad=True)
                torch.masked_select(xm, xm > 0).mean().backward()
                self.ac(xm.grad.cpu().numpy(), [0.5, 0.0, 0.5, 0.0], atol=1e-5, rtol=1e-5,
                        msg=f"deferred mean {dev}")

                # Deferred singleton broadcast backward (wb requires_grad True & False)
                for w_req in (True, False):
                    xb = torch.tensor([2.0, -1.0, -3.0, -4.0], dtype=torch.float32,
                                      device=dev, requires_grad=True)
                    wb = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32,
                                      device=dev, requires_grad=w_req)
                    (xb[xb > 0] * wb).sum().backward()
                    self.ac(xb.grad.cpu().numpy(), [60.0, 0.0, 0.0, 0.0], atol=1e-5, rtol=1e-5,
                            msg=f"deferred bcast xb w_req={w_req} {dev}")
                    if w_req:
                        self.ac(wb.grad.cpu().numpy(), [2.0, 2.0, 2.0], atol=1e-5, rtol=1e-5,
                                msg=f"deferred bcast wb {dev}")

                # Genuine in-place mutation of saved broadcast source MUST still raise!
                xb2 = torch.tensor([2.0, -1.0, -3.0, -4.0], dtype=torch.float32,
                                   device=dev, requires_grad=True)
                wb2 = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32,
                                   device=dev, requires_grad=False)
                loss2 = (xb2[xb2 > 0] * wb2).sum()
                wb2.add_(1.0)
                with self.assertRaisesRegex(RuntimeError, "inplace"):
                    loss2.backward()
        both_devices(body)

    def test_deferred_save_for_backward_custom_function_and_inplace_guard(self):
        # P0-2: ctx.save_for_backward() on a deferred dynamic view must resolve
        # its layout before snapshotting storage versions (no false inplace error
        # after forward materialization), while genuine post-forward mutation of
        # either the view or its backing source still raises RuntimeError.
        class DeferredSave(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                selected = torch.masked_select(x, x > 0)
                view = selected[::2]
                ctx.save_for_backward(view)
                ctx.x_shape = tuple(x.shape)
                ctx.x_dtype = x.dtype
                ctx.x_device = x.device
                return (view * 2.0).sum()

            @staticmethod
            def backward(ctx, grad_output):
                (saved,) = ctx.saved_tensors
                scale = saved.sum() * grad_output
                return torch.ones(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) * scale

        def body(dev):
            with jt.flag_scope(lazy_execution=1):
                x = torch.tensor([1.0, -2.0, 3.0, 4.0, 5.0, -6.0], dtype=torch.float32,
                                 device=dev, requires_grad=True)
                loss = DeferredSave.apply(x)
                self.assertAlmostEqual(float(loss.item()), 10.0, places=5)
                loss.backward()
                self.ac(x.grad.cpu().numpy(), [5.0] * 6, atol=1e-5, rtol=1e-5,
                        msg=f"DeferredSave backward {dev}")

                # Genuine in-place mutation of saved view OR its source after forward MUST raise!
                for mutate_target in ("selected", "view"):
                    captured = {}

                    class DeferredSaveMut(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, inp):
                            selected = torch.masked_select(inp, inp > 0)
                            view = selected[::2]
                            captured["selected"] = selected
                            captured["view"] = view
                            ctx.save_for_backward(view)
                            ctx.inp_shape = tuple(inp.shape)
                            ctx.inp_dtype = inp.dtype
                            ctx.inp_device = inp.device
                            return (view * 2.0).sum()

                        @staticmethod
                        def backward(ctx, grad_output):
                            (saved,) = ctx.saved_tensors
                            return torch.zeros(ctx.inp_shape, dtype=ctx.inp_dtype,
                                               device=ctx.inp_device) + saved.sum() * 0.0

                    xm = torch.tensor([1.0, -2.0, 3.0, 4.0, 5.0, -6.0], dtype=torch.float32,
                                      device=dev, requires_grad=True)
                    lm = DeferredSaveMut.apply(xm)
                    with torch.no_grad():
                        captured[mutate_target].add_(1.0)
                    with self.assertRaisesRegex(RuntimeError, "inplace"):
                        lm.backward()
        both_devices(body)

    def test_deferred_data_alias_preserves_independent_storage_version(self):
        # P1-2: `.data` on an unmaterialized dynamic tensor must retain its own
        # independent storage-version token across deferred CloneOp resolution.
        def body(dev):
            with jt.flag_scope(lazy_execution=1):
                x = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0], dtype=torch.float32,
                                 device=dev, requires_grad=True)
                selected = torch.masked_select(x, x > 0)
                alias = selected.data
                before = tuple(alias._saved_storage_version())
                alias.sync()
                after = tuple(alias._saved_storage_version())
                source = tuple(selected._saved_storage_version())
                self.assertEqual(after, before, f"deferred .data token changed on sync ({dev})")
                self.assertNotEqual(after[1], source[1], f"deferred .data shared source token ({dev})")
                self.ac(alias.cpu().numpy(), [1.0, 3.0, 5.0], atol=1e-5, rtol=1e-5)

                # Mutating `.data` updates shared bytes & bumps alias version without
                # bumping source's version counter (matching PyTorch `.data` semantics).
                x2 = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0], dtype=torch.float32,
                                  device=dev, requires_grad=True)
                sel2 = torch.masked_select(x2, x2 > 0)
                alias2 = sel2.data
                loss2 = (sel2 * sel2).sum()
                alias2.sync()
                sel_ver0 = tuple(sel2._saved_storage_version())
                alias_ver0 = tuple(alias2._saved_storage_version())
                alias2.add_(10.0)
                self.assertEqual(tuple(sel2._saved_storage_version())[1:], sel_ver0[1:],
                                 f".data mutation bumped source version ({dev})")
                self.assertNotEqual(tuple(alias2._saved_storage_version())[2], alias_ver0[2],
                                    f".data mutation did not bump alias version ({dev})")
                loss2.backward()
                self.ac(x2.grad.cpu().numpy(), [22.0, 0.0, 26.0, 0.0, 30.0], atol=1e-5, rtol=1e-5)

                # Mutating `selected` itself still raises in backward without bumping `.data`'s token.
                x3 = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0], dtype=torch.float32,
                                  device=dev, requires_grad=True)
                sel3 = torch.masked_select(x3, x3 > 0)
                alias3 = sel3.data
                loss3 = (sel3 * sel3).sum()
                alias3.sync()
                alias3_ver0 = tuple(alias3._saved_storage_version())
                with torch.no_grad():
                    sel3.add_(1.0)
                self.assertEqual(tuple(alias3._saved_storage_version())[1:], alias3_ver0[1:],
                                 f"source mutation bumped .data version ({dev})")
                with self.assertRaisesRegex(RuntimeError, "inplace"):
                    loss3.backward()
        both_devices(body)

    def test_deferred_torch_library_register_autograd_and_inplace_guard(self):
        # R6 P0-2: torch.library.register_autograd setup_context saving deferred
        # views must resolve provisional layout before snapshotting versions,
        # while genuine post-forward in-place mutation of the view or backing
        # source still raises RuntimeError.
        lib_ns = "deferred_dynshape_r6_lib"
        lib = torch.library.Library(lib_ns, "DEF")
        lib.define("scale_view(Tensor x) -> Tensor")

        def _scale_impl(x):
            return (x * 2.0).detach()

        lib.impl("scale_view", _scale_impl, "CPU")
        lib.impl("scale_view", _scale_impl, "CUDA")

        def _setup(ctx, inputs, output):
            ctx.save_for_backward(inputs[0])

        def _backward(ctx, grad):
            (saved,) = ctx.saved_tensors
            return (grad * saved,)

        torch.library.register_autograd(
            f"{lib_ns}::scale_view", _backward, setup_context=_setup
        )

        # Also test saving an intermediate deferred view returned by the op impl.
        lib.define("select_slice_scale(Tensor x) -> (Tensor, Tensor)")

        def _sel_impl(x):
            selected = torch.masked_select(x, x > 0)
            view = selected[::2]
            return ((view * 2.0).sum().detach(), view.detach())

        lib.impl("select_slice_scale", _sel_impl, "CPU")
        lib.impl("select_slice_scale", _sel_impl, "CUDA")

        def _sel_setup(ctx, inputs, output):
            ctx.save_for_backward(output[1])
            ctx.x_shape = tuple(inputs[0].shape)
            ctx.x_dtype = inputs[0].dtype
            ctx.x_device = inputs[0].device

        def _sel_backward(ctx, grad_loss, grad_view):
            (saved,) = ctx.saved_tensors
            scale = saved.sum() * grad_loss
            return (torch.ones(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) * scale,)

        torch.library.register_autograd(
            f"{lib_ns}::select_slice_scale", _sel_backward, setup_context=_sel_setup
        )

        op_scale = getattr(getattr(torch.ops, lib_ns), "scale_view")
        op_sel = getattr(getattr(torch.ops, lib_ns), "select_slice_scale")

        def body(dev):
            with jt.flag_scope(lazy_execution=1):
                # 1. Deferred view passed as input to torch.library op
                x = torch.tensor([1.0, -2.0, 3.0, 4.0, 5.0, -6.0], dtype=torch.float32,
                                 device=dev, requires_grad=True)
                selected = torch.masked_select(x, x > 0)
                view = selected[::2]  # [1.0, 4.0]
                out = op_scale(view)
                loss = out.sum()
                self.assertAlmostEqual(float(loss.item()), 10.0, places=5)
                loss.backward()
                self.ac(x.grad.cpu().numpy(), [1.0, 0.0, 0.0, 4.0, 0.0, 0.0],
                        atol=1e-5, rtol=1e-5, msg=f"library input view {dev}")

                # 2. Deferred view created inside op impl & saved from output
                x2 = torch.tensor([1.0, -2.0, 3.0, 4.0, 5.0, -6.0], dtype=torch.float32,
                                  device=dev, requires_grad=True)
                loss2, _ = op_sel(x2)
                self.assertAlmostEqual(float(loss2.item()), 10.0, places=5)
                loss2.backward()
                self.ac(x2.grad.cpu().numpy(), [5.0] * 6,
                        atol=1e-5, rtol=1e-5, msg=f"library output view {dev}")

                # 3. Genuine post-forward in-place mutation of either view OR backing source MUST raise!
                for mutate_target in ("selected", "view"):
                    xm = torch.tensor([1.0, -2.0, 3.0, 4.0, 5.0, -6.0], dtype=torch.float32,
                                      device=dev, requires_grad=True)
                    sel_m = torch.masked_select(xm, xm > 0)
                    view_m = sel_m[::2]
                    out_m = op_scale(view_m)
                    loss_m = out_m.sum()
                    with torch.no_grad():
                        (sel_m if mutate_target == "selected" else view_m).add_(1.0)
                    with self.assertRaisesRegex(RuntimeError, "inplace"):
                        loss_m.backward()
        both_devices(body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
