"""Native loss rejects invalid labels and honors only explicit ignored labels."""
import textwrap

import numpy as np
import pytest
import jittor as jt

from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_unbatched_cross_entropy_scalar_target(device, reduction):
    if device == "cuda":
        require_accelerator("cuda")
    with jt.runtime.scope(use_cuda=int(device == "cuda")):
        x = jt.array([-1., 0., 1.])
        target = jt.array(1, dtype="int64")
        weight = jt.array([1., 2., 3.])
        loss = jt.nn.CrossEntropyLoss(weight=weight, reduction=reduction)(x, target)
        assert loss.ndim == 0
        p = np.exp([-1., 0., 1.])
        p /= p.sum()
        scale = 1. if reduction == "mean" else 2.
        np.testing.assert_allclose(loss.numpy(), -scale * np.log(p[1]), rtol=1e-6)
        np.testing.assert_allclose(jt.grad(loss, x).numpy(), scale * (p - [0, 1, 0]), atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unbatched_cross_entropy_ignored_target(device):
    if device == "cuda":
        require_accelerator("cuda")
    with jt.runtime.scope(use_cuda=int(device == "cuda")):
        x = jt.array([-1., 0., 1.])
        loss = jt.nn.cross_entropy_loss(x, jt.array(-7), ignore_index=-7, reduction="none")
        assert loss.ndim == 0
        assert loss.item() == 0
        np.testing.assert_array_equal(jt.grad(loss, x).numpy(), np.zeros(3))


@pytest.mark.parametrize("label", [-1, 3, 99])
@pytest.mark.parametrize("weighted", [False, True])
def test_invalid_native_class_target_raises(label, weighted):
    with jt.runtime.scope(use_cuda=0):
        x = jt.array([[1., 2., 3.], [3., 2., 1.]])
        w = jt.array([1., 2., 3.]) if weighted else None
        with pytest.raises(IndexError):
            jt.nn.cross_entropy_loss(x, jt.array([0, label]), weight=w).numpy()


@pytest.mark.parametrize("label", [-7, 99])
def test_weighted_ignore_index_can_be_outside_class_range(label):
    with jt.runtime.scope(use_cuda=0):
        x = jt.array([[1., 2., 3.], [3., 2., 1.]])
        loss = jt.nn.cross_entropy_loss(x, jt.array([0, label]),
                                       weight=jt.array([2., 3., 4.]), ignore_index=label)
        want = np.log(np.exp([0., 1., 2.]).sum())
        np.testing.assert_allclose(loss.numpy(), want, rtol=1e-6)
        dx = jt.grad(loss, x).numpy()
        probabilities = np.exp([0., 1., 2.]); probabilities /= probabilities.sum()
        probabilities[0] -= 1
        np.testing.assert_allclose(dx, [probabilities, [0., 0., 0.]], atol=1e-6)


@pytest.mark.parametrize("label", [-1, 3])
def test_invalid_native_class_target_on_real_cuda(label):
    require_accelerator("cuda")
    result = run_child_script(textwrap.dedent('''
        import jittor as jt
        jt.flags.use_cuda = 1
        jt.flags.backend_fallback = "error"
        x = jt.array([[1., 2., 3.], [3., 2., 1.]])
        x.sync()
        assert x.location() == "device", x.location()
        before = jt.core.backend_fallback_count()
        try:
            jt.nn.cross_entropy_loss(x, jt.array([0, LABEL])).numpy()
        except IndexError:
            assert jt.core.backend_fallback_count() == before
            print("INVALID-TARGET-CAUGHT", flush=True)
        else:
            raise AssertionError("invalid target was silently accepted")
    ''').replace("LABEL", str(label)), text=True, crash_isolated=True,
        name="native_invalid_loss_target")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INVALID-TARGET-CAUGHT" in result.stdout, result.stdout + result.stderr


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bad_row", [[-float("inf"), 0.0], [-float("inf"), -float("inf")], [float("nan"), 0.0]])
def test_cross_entropy_ignored_row_nonfinite_logits_do_not_poison_loss_or_grad(device, bad_row):
    if device == "cuda":
        require_accelerator("cuda")
    with jt.runtime.scope(use_cuda=int(device == "cuda")):
        logits = jt.array([bad_row, [0.0, 0.0]], dtype="float32")
        targets = jt.array([-100, 0], dtype="int64")
        loss = jt.nn.cross_entropy_loss(logits, targets, ignore_index=-100)
        np.testing.assert_allclose(loss.numpy(), np.log(2.0), rtol=1e-6)
        dx = jt.grad(loss, logits).numpy()
        np.testing.assert_allclose(dx, [[0.0, 0.0], [-0.5, 0.5]], atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cross_entropy_zero_class_weight_neginf_does_not_produce_nan(device):
    if device == "cuda":
        require_accelerator("cuda")
    with jt.runtime.scope(use_cuda=int(device == "cuda")):
        logits = jt.array([[-float("inf"), 0.0], [0.0, 0.0]], dtype="float32")
        targets = jt.array([0, 1], dtype="int64")
        weight = jt.array([0.0, 1.0], dtype="float32")
        loss = jt.nn.cross_entropy_loss(logits, targets, weight=weight)
        np.testing.assert_allclose(loss.numpy(), np.log(2.0), rtol=1e-6)
        dx = jt.grad(loss, logits).numpy()
        np.testing.assert_allclose(dx, [[0.0, 0.0], [0.5, -0.5]], atol=1e-6)


@pytest.mark.parametrize("ignore_index,bad_target", [(-100, -100), (0, 0)])
def test_nll_loss_ignored_row_neginf_does_not_produce_nan(ignore_index, bad_target):
    with jt.runtime.scope(use_cuda=0):
        logp = jt.array([[-float("inf"), 0.0], [-0.5, -1.5]], dtype="float32")
        targets = jt.array([bad_target, 1], dtype="int64")
        loss = jt.nn.nll_loss(logp, targets, ignore_index=ignore_index)
        np.testing.assert_allclose(loss.numpy(), 1.5, rtol=1e-6)
        dx = jt.grad(loss, logp).numpy()
        np.testing.assert_allclose(dx, [[0.0, 0.0], [0.0, -1.0]], atol=1e-6)
