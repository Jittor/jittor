"""Regression tests for native jittor.distributions correctness (#18522)."""

from contextlib import nullcontext
import math
import pickle
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.distributions import (
    Bernoulli,
    Beta,
    Categorical,
    GammaDistribution,
    Geometric,
    Normal,
)


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


def _guard(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _to_device(var, device):
    return var.cuda() if device == "cuda" else var


def _expect_location(var, device):
    var.sync()
    expected = "device" if device == "cuda" else "cpu"
    assert var.location() == expected


@pytest.mark.parametrize("device", _devices())
def test_18522_bernoulli_and_geometric_logits_zero_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        xb = _to_device(jt.array([0.0, 0.0], dtype="float32"), device).start_grad()
        yb = _to_device(jt.array([0.0, 1.0], dtype="float32"), device)
        gb = jt.grad(Bernoulli(logits=xb).log_prob(yb).sum(), xb)
        _expect_location(gb, device)
        np.testing.assert_allclose(gb.numpy(), [-0.5, 0.5], rtol=1e-5, atol=1e-5)

        xg = _to_device(jt.array([0.0, 0.0], dtype="float32"), device).start_grad()
        yg = _to_device(jt.array([0.0, 2.0], dtype="float32"), device)
        gg = jt.grad(Geometric(logits=xg).log_prob(yg).sum(), xg)
        _expect_location(gg, device)
        np.testing.assert_allclose(gg.numpy(), [0.5, -0.5], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_18522_gamma_distribution_sample_cdf_mode(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        jt.set_global_seed(123)
        for rate, expected_mean in ((2.0, 2.0), (4.0, 1.0), (1.0, 4.0)):
            dist = GammaDistribution(4.0, rate)
            samples = dist.sample((16000,))
            _expect_location(samples, device)
            mean = float(samples.mean().numpy())
            assert abs(mean - expected_mean) < 0.1, (rate, mean, expected_mean)

        x = _to_device(jt.array([1.0], dtype="float32"), device)
        for rate in (2.0, 3.0, 1.0):
            dist = GammaDistribution(1.0, rate)
            cdf = dist.cdf(x)
            _expect_location(cdf, device)
            np.testing.assert_allclose(
                cdf.numpy(), [1.0 - math.exp(-rate)], rtol=1e-5, atol=1e-5
            )

        for (conc, rate), expected_mode in (
            ((5.0, 2.0), 2.0),
            ((4.0, 1.0), 3.0),
            ((2.0, 2.0), 0.5),
            ((0.5, 2.0), 0.0),
        ):
            np.testing.assert_allclose(
                GammaDistribution(conc, rate).mode(), expected_mode, rtol=1e-6, atol=1e-6
            )


@pytest.mark.parametrize("device", _devices())
def test_18522_beta_mode_boundary_and_interior(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        a = _to_device(jt.array([2.0, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5], dtype="float32"), device)
        b = _to_device(jt.array([1.0, 3.0, 2.0, 0.5, 1.0, 0.5, 2.0], dtype="float32"), device)
        mode = Beta(a, b).mode
        _expect_location(mode, device)
        vals = mode.numpy()
        np.testing.assert_allclose(vals[:3], [1.0, 0.0, 0.5], rtol=1e-6, atol=1e-6)
        assert np.isnan(vals[3])
        assert np.isnan(vals[4])
        np.testing.assert_allclose(vals[5:], [1.0, 0.0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18522_categorical_mode_returns_index_var(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        d1 = Categorical(probs=_to_device(jt.array([0.2, 0.7, 0.1], dtype="float32"), device))
        m1 = d1.mode
        assert isinstance(m1, jt.Var)
        _expect_location(m1, device)
        assert tuple(m1.shape) == ()
        np.testing.assert_allclose(m1.numpy(), 1)
        lp1 = d1.log_prob(m1)
        assert tuple(lp1.shape) == ()
        np.testing.assert_allclose(lp1.numpy(), math.log(0.7), rtol=1e-5, atol=1e-5)

        d2 = Categorical(
            probs=_to_device(jt.array([[0.8, 0.2], [0.1, 0.9]], dtype="float32"), device)
        )
        m2 = d2.mode
        assert isinstance(m2, jt.Var)
        _expect_location(m2, device)
        assert tuple(m2.shape) == (2,)
        np.testing.assert_allclose(m2.numpy(), [0, 1])
        lp2 = d2.log_prob(m2)
        assert tuple(lp2.shape) == (2,)
        np.testing.assert_allclose(
            lp2.numpy(), [math.log(0.8), math.log(0.9)], rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("device", _devices())
def test_18522_normal_broadcast_mean_variance_and_grad(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        mu1 = _to_device(jt.array([5.0], dtype="float32"), device).start_grad()
        sig1 = _to_device(jt.array([1.0, 2.0], dtype="float32"), device)
        d1 = Normal(mu1, sig1)
        assert d1.batch_shape == (2,)
        _expect_location(d1.mean, device)
        np.testing.assert_allclose(d1.mean.numpy(), [5.0, 5.0])
        np.testing.assert_allclose(d1.mode.numpy(), [5.0, 5.0])
        np.testing.assert_allclose(jt.grad(d1.mean.sum(), mu1).numpy(), [2.0])

        mu2 = _to_device(jt.array([1.0, 2.0, 3.0], dtype="float32"), device)
        sig2 = _to_device(jt.array([2.0], dtype="float32"), device).start_grad()
        d2 = Normal(mu2, sig2)
        assert d2.batch_shape == (3,)
        _expect_location(d2.variance, device)
        np.testing.assert_allclose(d2.variance.numpy(), [4.0, 4.0, 4.0])
        np.testing.assert_allclose(d2.stddev.numpy(), [2.0, 2.0, 2.0])
        np.testing.assert_allclose(jt.grad(d2.variance.sum(), sig2).numpy(), [12.0])

        # Scalar Normal remains picklable with raw scalar attributes.
        d_scalar = Normal(2.0, 3.0)
        restored = pickle.loads(pickle.dumps(d_scalar))
        assert (restored.mu, restored.sigma, restored.batch_shape) == (2.0, 3.0, ())
