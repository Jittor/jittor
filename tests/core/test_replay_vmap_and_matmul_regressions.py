"""Regression tests for GraphReplay, StepCapture, Optimizer.clip_grad_norm, vmap, and matmul."""

import numpy as np
import pytest
import jittor as jt
from jittor._runtime import graph_replay, step_capture
from jittor.vmap import vmap


DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


class _SingleSlotConfig:
    __slots__ = "scale"

    def __init__(self, scale):
        self.scale = scale


def test_graph_replay_string_slots_and_scalar_to_var_and_amp_invalidation():
    class _Mod(jt.Module):
        def __init__(self):
            super().__init__()
            self.bias = 0.0

        def execute(self, x):
            return x * 2.0 + self.bias

    with jt.flag_scope(use_cuda=0):
        # 1. _walk_host_state with single-string __slots__ = "scale"
        cfg = _SingleSlotConfig(2.0)
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        cap_slots = jt.capture_step(lambda v, c: v * c.scale)
        with jt.no_grad():
            np.testing.assert_allclose(cap_slots(x, cfg).numpy(), [2.0, 4.0, 6.0, 8.0])
            np.testing.assert_allclose(cap_slots(x, cfg).numpy(), [2.0, 4.0, 6.0, 8.0])
            cfg.scale = 3.0
            np.testing.assert_allclose(cap_slots(x, cfg).numpy(), [3.0, 6.0, 9.0, 12.0])

        # 2. Replacing a plain scalar attribute with a Var must invalidate GraphReplay.
        mod = _Mod()
        mod.eval()
        rep = jt.graph_replay(mod, x)
        np.testing.assert_allclose(rep(x).numpy(), [2.0, 4.0, 6.0, 8.0])

        mod.bias = jt.array([10.0, 10.0, 10.0, 10.0], dtype="float32")
        np.testing.assert_allclose(rep(x).numpy(), [12.0, 14.0, 16.0, 18.0])

        # 3. Changing amp_reg must invalidate GraphReplay rather than replaying stale graph.
        before_captures = rep.stats["captured"]
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer32):
            _ = rep(x)
        assert rep.stats["captured"] > before_captures


def test_step_capture_mutable_guard_defaults_and_closure_alias():
    with jt.flag_scope(use_cuda=0):
        # 1. Mutable list returned by guard() must be snapshotted by value.
        state = [1]

        def step_with_guard(x):
            step_capture.guard(lambda: state)
            return x * float(state[0])

        cap_fn = jt.capture_step(step_with_guard)
        x = jt.array([2.0, 3.0], dtype="float32")
        np.testing.assert_allclose(cap_fn(x).numpy(), [2.0, 3.0])
        np.testing.assert_allclose(cap_fn(x).numpy(), [2.0, 3.0])
        state[0] = 5
        np.testing.assert_allclose(cap_fn(x).numpy(), [10.0, 15.0])

        # 2. Module bound only via function __defaults__ must have mode tracked.
        class _ModeMod(jt.Module):
            def execute(self, v):
                return v * (2.0 if self.is_training() else 3.0)

        mod = _ModeMod()
        mod.train()

        def step_with_default(v, m=mod):
            return m(v)

        cap_default = jt.capture_step(step_with_default)
        np.testing.assert_allclose(cap_default(x).numpy(), [4.0, 6.0])
        np.testing.assert_allclose(cap_default(x).numpy(), [4.0, 6.0])
        mod.eval()
        np.testing.assert_allclose(cap_default(x).numpy(), [6.0, 9.0])

        # 3. Closure-captured write aliasing a caller argument must refuse capture.
        buf = jt.array([1.0, 2.0, 3.0], dtype="float32")
        buf.sync()

        def step_alias(v):
            buf.update(buf + 1.0)
            return v + buf

        cap_alias = jt.capture_step(step_alias)
        r1 = cap_alias(buf).numpy().copy()
        r2 = cap_alias(buf).numpy().copy()
        assert cap_alias.stats["replayed"] == 0
        assert cap_alias.refused is not None
        np.testing.assert_allclose(r1, [4.0, 6.0, 8.0])
        np.testing.assert_allclose(r2, [6.0, 8.0, 10.0])


@pytest.mark.parametrize("device", DEVICES)
def test_optimizer_clip_grad_norm_mixed_dtypes(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        p32 = jt.array([3.0, 4.0], dtype="float32")
        p16 = jt.array([0.0, 0.0], dtype="float16")
        p32.start_grad()
        p16.start_grad()
        opt = jt.optim.SGD([p32, p16], lr=0.1)
        loss = (p32 * p32).sum() + (p16.float32() * p16.float32()).sum()
        opt.zero_grad()
        opt.backward(loss)
        # grad(p32) = [6, 8] -> norm = 10; clip to max_norm = 1.0
        opt.clip_grad_norm(1.0, 2)
        g32, g16 = opt.param_groups[0]["grads"]
        assert str(g32.dtype) == "float32"
        assert str(g16.dtype) == "float16"
        np.testing.assert_allclose(g32.numpy(), [0.6, 0.8], rtol=1e-4, atol=1e-4)


def test_vmap_bool_matmul_ranks_empty_batch_grad_and_dict_key_order():
    with jt.flag_scope(use_cuda=0):
        # 1. BatchedVar.__bool__ must raise RuntimeError.
        with pytest.raises(RuntimeError):
            vmap(lambda x: x if x else x)(jt.array([1.0, 0.0]))

        # 2. vmap(matmul) with different logical ranks (single-batched & double-batched).
        a = jt.array(np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4))
        b_shared = jt.array(np.arange(5 * 4 * 2, dtype=np.float32).reshape(5, 4, 2))
        got_single = vmap(lambda x: jt.matmul(x, b_shared), in_dims=0)(a)
        expect_single = np.stack([np.matmul(a.numpy()[i], b_shared.numpy()) for i in range(2)], axis=0)
        assert tuple(got_single.shape) == (2, 5, 3, 2)
        np.testing.assert_allclose(got_single.numpy(), expect_single, rtol=1e-5)

        b_batched = jt.array(np.arange(2 * 5 * 4 * 2, dtype=np.float32).reshape(2, 5, 4, 2))
        got_double = vmap(lambda x, y: jt.matmul(x, y), in_dims=(0, 0))(a, b_batched)
        expect_double = np.stack([np.matmul(a.numpy()[i], b_batched.numpy()[i]) for i in range(2)], axis=0)
        assert tuple(got_double.shape) == (2, 5, 3, 2)
        np.testing.assert_allclose(got_double.numpy(), expect_double, rtol=1e-5)

        # 3. Empty batch grad for shared parameter must return empty (0, ...) tensor.
        w = jt.array([1.0, 2.0, 3.0], dtype="float32")
        w.start_grad()
        x_empty = jt.zeros((0, 3), dtype="float32")
        g_empty = vmap(lambda x: jt.grad((x * w).sum(), w), in_dims=0)(x_empty)
        assert tuple(g_empty.shape) == (0, 3)

        # 4. Dict in_dims matches by key regardless of insertion order.
        out_dict = vmap(
            lambda d: d["a"] + d["b"],
            in_dims={"b": 0, "a": None},
        )({"a": jt.array([10.0, 20.0]), "b": jt.array([[1.0, 2.0], [3.0, 4.0]])})
        np.testing.assert_allclose(out_dict.numpy(), [[11.0, 22.0], [13.0, 24.0]])


@pytest.mark.parametrize("device", DEVICES)
def test_matmul_transpose_empty_batch_and_operand_assign_isolation(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        a_empty = jt.zeros((2, 0, 4), dtype="float32")
        b = jt.ones((5, 4), dtype="float32")
        out = jt.nn.matmul_transpose(a_empty, b)
        assert tuple(out.shape) == (2, 0, 5)

        # Mutating an operand holder after transpose-GEMM must not corrupt backward.
        a = jt.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        w = jt.array([[5.0, 6.0], [7.0, 8.0]], dtype="float32")
        a.start_grad()
        w.start_grad()
        y = jt.matmul(a, w.transpose(1, 0))
        expected_da = jt.grad(y.sum(), a).numpy().copy()
        # Rebuild fresh graph and overwrite w holder before backward.
        a2 = jt.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        w2 = jt.array([[5.0, 6.0], [7.0, 8.0]], dtype="float32")
        a2.start_grad()
        w2.start_grad()
        y2 = jt.matmul(a2, w2.transpose(1, 0))
        w2.assign(jt.zeros_like(w2))
        da2 = jt.grad(y2.sum(), a2).numpy()
        np.testing.assert_allclose(da2, expected_da, rtol=1e-5)
