"""Regression tests for native jittor.distributions correctness."""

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
    Gamma,
    GammaDistribution,
    Geometric,
    LogitRelaxedBernoulli,
    Normal,
    OneHotCategorical,
    kl_divergence,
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
def test_bernoulli_and_geometric_logits_zero_grad(device):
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
def test_gamma_distribution_sample_cdf_mode(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        for rate, expected_mean in ((2.0, 2.0), (4.0, 1.0), (1.0, 4.0)):
            jt.set_global_seed(123)
            dist = GammaDistribution(4.0, rate)
            samples = dist.sample((16384,))
            _expect_location(samples, device)
            mean = samples.numpy().mean(dtype=np.float64)
            assert dist.mean() == expected_mean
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
def test_beta_mode_boundary_and_interior(device):
    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0), _guard(device):
        a = _to_device(jt.array([2.0, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0, 0.5], dtype="float32"), device)
        b = _to_device(jt.array([1.0, 3.0, 2.0, 0.5, 1.0, 0.5, 2.0, 0.5, 1.0], dtype="float32"), device)
        mode = Beta(a, b).mode
        _expect_location(mode, device)
        vals = mode.numpy()
        np.testing.assert_allclose(vals[:3], [1.0, 0.0, 0.5], rtol=1e-6, atol=1e-6)
        assert np.isnan(vals[3])
        assert np.isnan(vals[4])
        np.testing.assert_allclose(vals[5:], [1.0, 0.0, 1.0, 0.0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_categorical_mode_returns_index_var(device):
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

        single = Categorical(probs=_to_device(jt.array([[0.2, 0.8]]), device))
        assert tuple(single.mode.shape) == (1,)
        np.testing.assert_array_equal(single.mode.numpy(), [1])
        lp = single.log_prob(single.mode)
        _expect_location(lp, device)
        assert tuple(lp.shape) == (1,)
        np.testing.assert_allclose(lp.numpy(), [math.log(0.8)], atol=1e-6)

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
def test_normal_broadcast_mean_variance_and_grad(device):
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


@pytest.mark.parametrize("device", _devices())
def test_gamma_distribution_broadcast_parameters_and_gradients(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        jt.set_global_seed(123)
        a = _to_device(jt.array([[1.0], [2.0]]), device).start_grad()
        r = _to_device(jt.array([1.0, 2.0, 3.0]), device).start_grad()
        dist = GammaDistribution(a, r)
        assert dist.batch_shape == (2, 3)
        for shape in ((), (4,), (2, 1)):
            draw = dist.sample(shape)
            _expect_location(draw, device)
            assert tuple(draw.shape) == shape + dist.batch_shape
            assert draw.is_stop_grad()
        rates = np.arange(1., 4.)
        np.testing.assert_allclose(dist.mode().numpy(), [[0., 0., 0.], 1 / rates])
        np.testing.assert_allclose(dist.mean().numpy(), np.array([[1.], [2.]]) / rates)
        np.testing.assert_allclose(dist.variance().numpy(), np.array([[1.], [2.]]) / rates**2)

        lp = dist.log_prob(1.0)
        _expect_location(lp, device)
        np.testing.assert_allclose(lp.numpy(), np.array([[1.], [2.]]) * np.log(rates) - rates,
                                   atol=1e-6)
        da, dr = jt.grad(lp.sum(), [a, r])
        _expect_location(da, device)
        _expect_location(dr, device)
        # digamma(1) = -Euler's constant, digamma(2) = 1 - Euler's constant.
        expected = math.log(6.) + 3 * np.euler_gamma
        np.testing.assert_allclose(da.numpy(), [[expected], [expected - 3]], atol=2e-6)
        np.testing.assert_allclose(dr.numpy(), 3 / rates - 2, atol=1e-6)

        cdf = dist.cdf(_to_device(jt.array([[[0.]], [[1.]]]), device))
        _expect_location(cdf, device)
        x = np.array([0., 1.])[:, None] * rates
        ref = np.stack([1 - np.exp(-x), 1 - (1 + x) * np.exp(-x)], axis=1)
        np.testing.assert_allclose(cdf.numpy(), ref, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_igamma_mixed_dtypes(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        for alpha_dtype, value_dtype, expected_dtype in (
            ("float32", "int32", "float32"),
            ("float64", "float32", "float64"),
            ("float32", "float64", "float64"),
        ):
            alpha = _to_device(jt.array([1., 2.], dtype=alpha_dtype), device)
            value = _to_device(jt.array([1, 1], dtype=value_dtype), device)
            for result in (jt.igamma(alpha, value), GammaDistribution(alpha, 1).cdf(value)):
                _expect_location(result, device)
                assert str(result.dtype) == expected_dtype
                expected = [1 - math.exp(-1), 1 - 2 * math.exp(-1)]
                tolerance = 1e-12 if expected_dtype == "float64" else 1e-6
                np.testing.assert_allclose(result.numpy(), expected, rtol=tolerance)

        tiny = _to_device(jt.array(1e-50, dtype="float64"), device)
        zero = _to_device(jt.array(0., dtype="float32"), device)
        result = jt.igamma(tiny, zero)
        _expect_location(result, device)
        assert str(result.dtype) == "float64"
        np.testing.assert_array_equal(result.numpy(), 0.)


@pytest.mark.parametrize("device", _devices())
def test_gamma_scalar_draw_and_density_at_zero(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        jt.set_global_seed(123)
        for dist in (GammaDistribution(1., 2.), Gamma(1., 2.)):
            draw = dist.sample()
            _expect_location(draw, device)
            assert tuple(draw.shape) == ()
            assert draw.item() > 0
            lp = dist.log_prob(0.)
            _expect_location(lp, device)
            assert tuple(lp.shape) == ()
            np.testing.assert_allclose(lp.item(), math.log(2.), atol=1e-6)
        cdf = GammaDistribution(_to_device(jt.array(1.), device), 2.).cdf(1.)
        _expect_location(cdf, device)
        assert tuple(cdf.shape) == ()
        np.testing.assert_allclose(cdf.item(), 1 - math.exp(-2.), atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_expanded_discrete_log_prob_preserves_extreme_logits(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        for cls, logits, value, expected, gradient in (
            (Bernoulli, [100.], [0., 0.], -100., [-2.]),
            (Categorical, [[100., -100.]], [1, 1], -200., [[-2., 2.]]),
            (OneHotCategorical, [[100., -100.]], [[0., 1.], [0., 1.]], -200., [[-2., 2.]]),
        ):
            z = _to_device(jt.array(logits), device).start_grad()
            dist = cls(logits=z).expand((2,))
            lp = dist.log_prob(_to_device(jt.array(value), device))
            _expect_location(lp, device)
            assert tuple(lp.shape) == (2,)
            np.testing.assert_allclose(lp.numpy(), [expected, expected], atol=1e-6)
            grad = jt.grad(lp.sum(), z)
            _expect_location(grad, device)
            np.testing.assert_allclose(grad.numpy(), gradient, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_binary_probability_gradients_and_endpoints(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        for cls, values, expected in (
            (Bernoulli, [0., 1.], [-2., 2.]),
            (Geometric, [0., 2.], [2., -2.]),
        ):
            p = _to_device(jt.array([0.5, 0.5]), device).start_grad()
            lp = cls(probs=p).log_prob(_to_device(jt.array(values), device))
            grad = jt.grad(lp.sum(), p)
            _expect_location(grad, device)
            np.testing.assert_allclose(grad.numpy(), expected, atol=1e-6)

        p = _to_device(jt.array([0., 1.]), device).start_grad()
        lp = Bernoulli(probs=p).log_prob(1 - p.detach())
        np.testing.assert_allclose(lp.numpy(), math.log(np.finfo(np.float32).eps), atol=2e-6)
        np.testing.assert_array_equal(jt.grad(lp.sum(), p).numpy(), [0., 0.])
        p = _to_device(jt.array([1., 1.]), device).start_grad()
        lp = Geometric(probs=p).log_prob(_to_device(jt.array([0., 2.]), device))
        np.testing.assert_array_equal(lp.numpy(), [0., -np.inf])
        np.testing.assert_array_equal(jt.grad(lp.sum(), p).numpy(), [1., -np.inf])


@pytest.mark.parametrize("device", _devices())
def test_geometric_kl_endpoints(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        point = Geometric(probs=1.)
        identity = kl_divergence(point, point)
        _expect_location(identity, device)
        np.testing.assert_array_equal(identity.numpy(), 0.)

        source = Geometric(probs=_to_device(jt.array([1., 0.5, 1., 0.5]), device))
        target = Geometric(probs=_to_device(jt.array([1., 1., 0.5, 0.25]), device))
        result = kl_divergence(source, target)
        _expect_location(result, device)
        np.testing.assert_allclose(result.numpy(), [0., np.inf, math.log(2), math.log(4 / 3)],
                                   rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_geometric_kl_shared_source_endpoint_grad(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        p = _to_device(jt.array(0.5), device).start_grad()
        q = _to_device(jt.array([1., 0.25]), device).start_grad()
        result = kl_divergence(Geometric(probs=p), Geometric(probs=q))
        dp, dq = jt.grad(result[1], [p, q])
        for var in (result, dp, dq):
            _expect_location(var, device)
        np.testing.assert_allclose(result.numpy(), [np.inf, math.log(4 / 3)], rtol=1e-6)
        np.testing.assert_allclose(dp.numpy(), 4 * math.log(1.5), rtol=1e-6)
        np.testing.assert_allclose(dq.numpy(), [0., -8 / 3], rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_geometric_kl_extreme_source_logits(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        p = _to_device(jt.array([-120., -120., -90.], dtype="float32"), device).start_grad()
        q = _to_device(jt.array([-120., -119., -15.], dtype="float32"), device).start_grad()
        result = kl_divergence(Geometric(logits=p), Geometric(logits=q))
        dp, dq = jt.grad(result.sum(), [p, q], retain_graph=True)
        d2q = jt.grad(dq.sum(), q)
        for var in (result, dp, dq, d2q):
            _expect_location(var, device)
        # For the last pair the KL and both derivatives fit in float32,
        # but dividing the upstream gradient by softplus(-15) would overflow.
        cost = math.exp(90) * math.log1p(math.exp(-15))
        slope = math.exp(75) / (1 + math.exp(-15))
        np.testing.assert_allclose(result.numpy(), [0., math.e - 2, cost], rtol=1e-6)
        np.testing.assert_allclose(dp.numpy(), [0., 1 - math.e, -cost], rtol=1e-6)
        np.testing.assert_allclose(dq.numpy(), [0., math.e - 1, slope], rtol=1e-6)
        np.testing.assert_allclose(d2q.numpy(), [1., math.e, slope / (1 + math.exp(-15))],
                                   rtol=1e-6)

        # The first KL exceeds float32 range. Only the second contributes.
        shared = _to_device(jt.array(-120.), device).start_grad()
        q = _to_device(jt.array([0., -119.]), device).start_grad()
        result = kl_divergence(Geometric(logits=shared), Geometric(logits=q))
        dp, dq = jt.grad(result[1], [shared, q])
        for var in (result, dp, dq):
            _expect_location(var, device)
        np.testing.assert_allclose(result.numpy(), [np.inf, math.e - 2], rtol=1e-6)
        np.testing.assert_allclose(dp.numpy(), 1 - math.e, rtol=1e-6)
        np.testing.assert_allclose(dq.numpy(), [0., math.e - 1], rtol=1e-6)

        # Even a large finite positive logit still has nonzero failure probability.
        z = _to_device(jt.array([-120., 20.]), device).start_grad()
        point = _to_device(jt.array(1.), device).start_grad()
        result = kl_divergence(Geometric(logits=z), Geometric(probs=point))
        dz, dpoint = jt.grad(result.sum(), [z, point])
        for var in (result, dz, dpoint):
            _expect_location(var, device)
        np.testing.assert_array_equal(result.numpy(), [np.inf, np.inf])
        np.testing.assert_array_equal(dz.numpy(), [0., 0.])
        np.testing.assert_array_equal(dpoint.numpy(), 0.)


@pytest.mark.parametrize("device", _devices())
def test_geometric_kl_extreme_logits(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        p = _to_device(jt.array([0.5, 0.5]), device).start_grad()
        logits = _to_device(jt.array([-120., 20.], dtype="float32"), device).start_grad()
        result = kl_divergence(Geometric(probs=p), Geometric(logits=logits))
        dp, dz = jt.grad(result.sum(), [p, logits])
        _expect_location(result, device)
        _expect_location(dp, device)
        _expect_location(dz, device)
        # At p=0.5 the expected failure count is one.
        expected = [math.log1p(math.exp(z)) + math.log1p(math.exp(-z)) - math.log(4)
                    for z in (-120., 20.)]
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(dp.numpy(), [4 * math.log(2), 4 * (math.log(2) - 20)],
                                   rtol=1e-6)
        np.testing.assert_allclose(dz.numpy(), [-1., 1.], atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_scalar_bernoulli_mode_and_relaxed_sampling(device):
    with jt.flag_scope(use_cuda=int(device == "cuda")), _guard(device):
        jt.set_global_seed(123)
        for params in (dict(probs=0.5), dict(logits=0.)):
            mode = Bernoulli(**params).mode
            _expect_location(mode, device)
            assert tuple(mode.shape) == () and math.isnan(mode.item())
            sample = LogitRelaxedBernoulli(1., **params).rsample()
            _expect_location(sample, device)
            assert tuple(sample.shape) == () and math.isfinite(sample.item())
