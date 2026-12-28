"""Public distribution identities, subclass entropy and transformed densities."""
import math
import pickle

import torch
import torch.distributions as d


def test_family_exports_and_hierarchy():
    from torch.distributions.exp_family import ExponentialFamily
    assert d.ExponentialFamily is ExponentialFamily
    assert pickle.loads(pickle.dumps(ExponentialFamily)) is ExponentialFamily
    assert issubclass(ExponentialFamily, d.Distribution)
    for cls in (d.Normal, d.Bernoulli, d.Beta, d.Chi2, d.ContinuousBernoulli,
                d.Dirichlet, d.Exponential, d.Gamma, d.Poisson, d.Wishart):
        assert issubclass(cls, ExponentialFamily), cls
    assert not issubclass(d.Categorical, ExponentialFamily)
    assert not issubclass(d.Uniform, ExponentialFamily)


def test_binary_family_entropy():
    class Binary(d.ExponentialFamily):
        arg_constraints = {}
        _mean_carrier_measure = 0.0

        def __init__(self, logits):
            self.logits = logits
            super().__init__(batch_shape=logits.shape, validate_args=False)

        @property
        def _natural_params(self):
            return (self.logits,)

        def _log_normalizer(self, logits):
            return torch.log1p(torch.exp(logits))

    logits = torch.tensor([0., math.log(3.)])
    expected = torch.tensor([math.log(2.), -0.75 * math.log(.75) - .25 * math.log(.25)])
    torch.testing.assert_close(Binary(logits).entropy(), expected)
    assert not logits.requires_grad


def test_concrete_natural_parameters():
    binary = d.Bernoulli(probs=torch.tensor([.25]))
    normal = d.Normal(torch.tensor([2.]), torch.tensor([3.]))
    torch.testing.assert_close(binary._natural_params[0], torch.tensor([-math.log(3.)]))
    torch.testing.assert_close(normal._natural_params[0], torch.tensor([2. / 9.]))
    torch.testing.assert_close(normal._natural_params[1], torch.tensor([-1. / 18.]))
    for dist in (binary, normal):
        torch.testing.assert_close(d.ExponentialFamily.entropy(dist), dist.entropy())


def test_transformed_distribution_density():
    from torch.distributions.transformed_distribution import TransformedDistribution
    assert d.TransformedDistribution is TransformedDistribution
    assert pickle.loads(pickle.dumps(TransformedDistribution)) is TransformedDistribution
    result = TransformedDistribution(d.Normal(0., 1.), [d.transforms.ExpTransform()])
    assert isinstance(result, d.Distribution)
    value = result.log_prob(torch.tensor([1., math.e]))
    expected = torch.tensor([-.5 * math.log(2 * math.pi), -.5 * math.log(2 * math.pi) - 1.5])
    torch.testing.assert_close(value, expected)
