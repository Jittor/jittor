"""Regression coverage for distribution sampling, formulas, and constructor contracts."""

import numpy as np
import pytest
import torch


def _tensor(value, *, device="cpu", dtype=torch.float32):
    return torch.tensor(value, device=device, dtype=dtype)


def _numpy(value):
    detached = value.detach() if hasattr(value, "detach") else value
    return detached.cpu().numpy() if hasattr(detached, "cpu") else np.asarray(detached)


def test_negative_binomial_uses_gamma_poisson_sampling():
    cases = ((5.0, 0.3), (1.0, 0.2), (10.0, 0.7))
    for total_count, probability in cases:
        torch.manual_seed(0)
        distribution = torch.distributions.NegativeBinomial(
            total_count=_tensor(total_count), probs=_tensor(probability)
        )
        samples = _numpy(distribution.sample((20000,)).float())
        expected_mean = total_count * probability / (1.0 - probability)
        expected_zero = (1.0 - probability) ** total_count
        assert abs(float(samples.mean()) - expected_mean) < 0.2
        if total_count == 10.0:
            assert float(np.mean(samples == 0.0)) < 1e-3
        else:
            assert abs(float(np.mean(samples == 0.0)) - expected_zero) < 0.02

    control = torch.distributions.NegativeBinomial(
        total_count=_tensor([5.0, 10.0]), probs=_tensor([0.3, 0.7])
    )
    np.testing.assert_allclose(_numpy(control.mean), [2.1428571, 23.333332], atol=1e-5)
    np.testing.assert_allclose(
        _numpy(control.log_prob(_tensor([0.0, 2.0]))), [-1.7833747, -8.745746], atol=1e-5
    )


def test_continuous_bernoulli_matches_torch_formula_and_bounds():
    distribution = torch.distributions.ContinuousBernoulli(
        probs=_tensor([0.25, 0.75, 0.499, 0.501]), validate_args=False
    )
    expected_mean = np.array([0.41023922, 0.58976078, 0.49627686, 0.50033331], dtype=np.float32)
    np.testing.assert_allclose(_numpy(distribution.mean), expected_mean, atol=2e-6)
    expected_entropy = np.array([-0.04881909, -0.04881907, -0.00002766, -0.00000066], dtype=np.float32)
    np.testing.assert_allclose(_numpy(distribution.entropy()), expected_entropy, atol=2e-6)
    np.testing.assert_allclose(
        _numpy(distribution.cdf(_tensor(-0.1))), np.zeros(4, dtype=np.float32), atol=0.0
    )
    np.testing.assert_allclose(
        _numpy(distribution.cdf(_tensor(1.1))), np.ones(4, dtype=np.float32), atol=0.0
    )
    np.testing.assert_allclose(
        _numpy(distribution.cdf(_tensor(0.5))), [0.63397455, 0.36602545, 0.50050664, 0.5], atol=2e-6
    )


def test_distribution_constraints_and_probs_logits_exclusion():
    t = lambda value: _tensor(value)
    invalid = [
        ("Laplace", lambda: torch.distributions.Laplace(t(0.0), t(-1.0))),
        ("Cauchy", lambda: torch.distributions.Cauchy(t(0.0), t(-1.0))),
        ("HalfNormal", lambda: torch.distributions.HalfNormal(t(-1.0))),
        ("HalfCauchy", lambda: torch.distributions.HalfCauchy(t(-1.0))),
        ("InverseGamma", lambda: torch.distributions.InverseGamma(t(-1.0), t(1.0))),
        ("Kumaraswamy", lambda: torch.distributions.Kumaraswamy(t(-1.0), t(2.0))),
        ("Pareto scale", lambda: torch.distributions.Pareto(t(-1.0), t(2.0))),
        ("Pareto alpha", lambda: torch.distributions.Pareto(t(1.0), t(-2.0))),
        ("VonMises", lambda: torch.distributions.VonMises(t(0.0), t(-1.0))),
        ("Weibull scale", lambda: torch.distributions.Weibull(t(-1.0), t(2.0))),
        ("Weibull concentration", lambda: torch.distributions.Weibull(t(1.0), t(-2.0))),
        ("LogNormal", lambda: torch.distributions.LogNormal(t(0.0), t(-1.0))),
        ("LogisticNormal", lambda: torch.distributions.LogisticNormal(t([0.0, 0.0]), t(-1.0))),
        ("Gumbel", lambda: torch.distributions.Gumbel(t(0.0), t(-1.0))),
        (
            "LowRankMultivariateNormal",
            lambda: torch.distributions.LowRankMultivariateNormal(
                t([0.0, 0.0]), t([[1.0], [0.5]]), t([-1.0, 1.0])
            ),
        ),
        (
            "Wishart covariance",
            lambda: torch.distributions.Wishart(t(3.0), covariance_matrix=t([[1.0, 2.0], [2.0, 1.0]])),
        ),
        (
            "Wishart precision",
            lambda: torch.distributions.Wishart(t(3.0), precision_matrix=t([[1.0, 2.0], [2.0, 1.0]])),
        ),
        (
            "Wishart scale_tril",
            lambda: torch.distributions.Wishart(t(3.0), scale_tril=t([[1.0, 2.0], [0.0, 1.0]])),
        ),
    ]
    for name, factory in invalid:
        with pytest.raises(ValueError, match="Expected parameter"):
            factory()

    both = [
        (
            lambda: torch.distributions.Bernoulli(probs=t(0.5), logits=t(0.0)),
            lambda: torch.distributions.Bernoulli(probs=t(0.5), logits=t(0.0), validate_args=False),
        ),
        (
            lambda: torch.distributions.Geometric(probs=t(0.5), logits=t(0.0)),
            lambda: torch.distributions.Geometric(probs=t(0.5), logits=t(0.0), validate_args=False),
        ),
        (
            lambda: torch.distributions.RelaxedBernoulli(t(0.5), probs=t(0.5), logits=t(0.0)),
            lambda: torch.distributions.RelaxedBernoulli(
                t(0.5), probs=t(0.5), logits=t(0.0), validate_args=False
            ),
        ),
        (
            lambda: torch.distributions.Multinomial(2, probs=t([0.2, 0.8]), logits=t([0.0, 0.0])),
            lambda: torch.distributions.Multinomial(
                2, probs=t([0.2, 0.8]), logits=t([0.0, 0.0]), validate_args=False
            ),
        ),
    ]
    for factory, factory_without_validation in both:
        with pytest.raises(ValueError, match="Either `probs` or `logits`"):
            factory()
        with pytest.raises(ValueError, match="Either `probs` or `logits`"):
            factory_without_validation()

    assert torch.distributions.Laplace(t(0.0), t(-1.0), validate_args=False).scale.item() == -1.0
    assert torch.distributions.LogNormal(t(0.0), t(-1.0), validate_args=False).scale.item() == -1.0
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        assert torch.distributions.Laplace(t(0.0), t(-1.0)).scale.item() == -1.0
        assert torch.distributions.LogNormal(t(0.0), t(-1.0)).scale.item() == -1.0
    finally:
        torch.distributions.Distribution.set_default_validate_args(True)


def test_negative_binomial_float64_logits_seed_and_shapes():
    probs = _tensor([[0.3, 0.2], [0.7, 0.4]], dtype=torch.float64)
    logits = torch.log(probs) - torch.log1p(-probs)
    distribution = torch.distributions.NegativeBinomial(
        total_count=_tensor([[5.0, 1.0], [10.0, 2.0]], dtype=torch.float64), logits=logits
    )
    torch.manual_seed(12)
    samples = distribution.sample((2, 3))
    assert samples.dtype == torch.float64
    assert tuple(samples.shape) == (2, 3, 2, 2)
    assert not samples.requires_grad

    np.random.seed(999)
    torch.manual_seed(0)
    first = distribution.sample((32,))
    np.random.seed(123)
    torch.manual_seed(0)
    second = distribution.sample((32,))
    np.testing.assert_array_equal(_numpy(first), _numpy(second))

    np.random.seed(777)
    state_before = np.random.get_state()
    torch.manual_seed(3)
    distribution.sample((8,))
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_continuous_bernoulli_endpoint_clamping_validation_and_gradients():
    for value in (0.0, 1.0, 1e-7):
        parameter = _tensor(value).requires_grad_()
        distribution = torch.distributions.ContinuousBernoulli(probs=parameter, validate_args=False)
        expected = torch.finfo(parameter.dtype).eps if value < 0.5 else 1.0 - torch.finfo(parameter.dtype).eps
        assert distribution.probs.item() == expected
        distribution.mean.backward()
        assert parameter.grad.item() == 0.0

    logits_distribution = torch.distributions.ContinuousBernoulli(
        logits=_tensor([float("-inf"), float("inf")]), validate_args=False
    )
    np.testing.assert_allclose(
        _numpy(logits_distribution.probs),
        [torch.finfo(torch.float32).eps, 1.0 - torch.finfo(torch.float32).eps],
        atol=0.0,
    )

    for validate_args in (True, False):
        for value in (float("nan"), -0.1, 1.1):
            with pytest.raises(ValueError):
                torch.distributions.ContinuousBernoulli(
                    probs=_tensor(value), validate_args=validate_args
                )
    with pytest.raises(ValueError):
        torch.distributions.ContinuousBernoulli(
            logits=_tensor(float("nan")), validate_args=True
        )
    nan_logits = torch.distributions.ContinuousBernoulli(
        logits=_tensor(float("nan")), validate_args=False
    )
    assert np.isnan(float(_numpy(nan_logits.probs)))


def test_wishart_invalid_shapes_and_unvalidated_factorization():
    with pytest.raises(ValueError):
        torch.distributions.Wishart(
            _tensor(3.0), covariance_matrix=_tensor([1.0, 2.0]), validate_args=False
        )
    with pytest.raises(ValueError):
        torch.distributions.Wishart(
            _tensor(0.5), covariance_matrix=_tensor([[1.0, 0.0], [0.0, 1.0]]), validate_args=False
        )
    with pytest.raises((ValueError, RuntimeError)):
        torch.distributions.Wishart(
            _tensor(float("nan")), covariance_matrix=_tensor([[1.0, 0.0], [0.0, 1.0]]), validate_args=False
        )
    with pytest.raises((ValueError, RuntimeError)):
        torch.distributions.Wishart(
            _tensor(3.0), precision_matrix=_tensor([[1.0, 2.0], [2.0, 1.0]]), validate_args=False
        )
    with pytest.raises((ValueError, RuntimeError)):
        torch.distributions.Wishart(
            _tensor(3.0), covariance_matrix=_tensor([[1.0, 2.0], [2.0, 1.0]]), validate_args=False
        )
    asymmetric = torch.distributions.Wishart(
        _tensor(3.0), covariance_matrix=_tensor([[1.0, 2.0], [0.0, 1.0]]), validate_args=False
    )
    assert tuple(asymmetric.scale_tril.shape) == (2, 2)


def test_batch37_r2_nb_float64_and_cb_default_validation():
    nb = torch.distributions.NegativeBinomial(
        torch.tensor(2.5, dtype=torch.float64),
        probs=torch.tensor(0.3, dtype=torch.float64),
    )
    sample = nb.sample((4,))
    assert sample.dtype == torch.float64
    assert tuple(sample.shape) == (4,)

    # Default validate_args=None rejects NaN logits and NaN probs, while clamping out-of-range finite probs.
    with pytest.raises(ValueError):
        torch.distributions.ContinuousBernoulli(logits=torch.tensor(float("nan")))
    with pytest.raises(ValueError):
        torch.distributions.ContinuousBernoulli(probs=torch.tensor(float("nan")))
    cb_clamped = torch.distributions.ContinuousBernoulli(probs=torch.tensor(-0.1))
    assert cb_clamped.probs.item() == torch.finfo(torch.float32).eps

    # validate_args=False skips logits validation (PyTorch 2.11 parity).
    cb_false_l = torch.distributions.ContinuousBernoulli(
        logits=torch.tensor(float("nan")), validate_args=False
    )
    assert torch.isnan(cb_false_l.logits).item()
