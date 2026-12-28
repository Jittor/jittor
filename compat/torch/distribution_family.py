"""Torch exponential-family protocols, isolated from native distribution classes."""
import math


class ExponentialFamilyMethods:
    """Entropy from the gradient of the log partition function."""

    @property
    def _natural_params(self):
        raise NotImplementedError("natural parameters are unavailable")

    def _log_normalizer(self, *params):
        raise NotImplementedError("log normalizer is unavailable")

    @property
    def _mean_carrier_measure(self):
        raise NotImplementedError("mean carrier measure is unavailable")

    def entropy(self):
        params = tuple(value.detach().requires_grad_() for value in self._natural_params)
        log_partition = self._log_normalizer(*params)
        gradients = self._frontend.autograd.grad(log_partition.sum(), params, create_graph=True)
        entropy = log_partition - self._mean_carrier_measure
        for param, gradient in zip(params, gradients):
            contribution = param * gradient
            if contribution.ndim > len(self.batch_shape):
                contribution = contribution.reshape(tuple(self.batch_shape) + (-1,)).sum(-1)
            entropy = entropy - contribution
        return entropy


def normal_params(self):
    variance = self.scale ** 2
    return self.loc / variance, -0.5 / variance


def normal_partition(self, linear, quadratic):
    return -linear ** 2 / (4 * quadratic) + 0.5 * self._frontend.log(-math.pi / quadratic)


def binary_params(self):
    return (self.logits,)


def binary_partition(self, logits):
    return self._frontend.nn.functional.softplus(logits)


def family_members(native, original):
    if original is native.Normal:
        return {"_natural_params": property(normal_params),
                "_log_normalizer": normal_partition, "_mean_carrier_measure": 0.0}
    if original is native.Bernoulli:
        return {"_natural_params": property(binary_params),
                "_log_normalizer": binary_partition, "_mean_carrier_measure": 0.0}
    return {}
