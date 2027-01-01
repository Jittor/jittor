# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


import math
import numpy as np
from .base import Distribution
from ._constraints import constraints
from ._utils import (_bshape, _full_shape, _broadcast_var, _as_var, _lgamma, _digamma, _LOG2PI)


class Normal(Distribution):
    has_rsample = True
    support = constraints.real

    def __init__(self, mu, sigma):
        self.mu = mu
        self.sigma = sigma
        # torch parity: batch_shape = broadcast(mu, sigma), event_shape = ()
        self.batch_shape = _bshape(mu, sigma)

    def _sample_impl(self, sample_shape=None):
        # torch semantics: sample() returns
        # sample_shape + batch_shape. Build eps of the FULL shape, then affine-map
        # mu + sigma*eps (parameters broadcast in); the base class detaches.
        import jittor as jt
        shape = _full_shape(sample_shape, self.batch_shape)
        mu = self.mu if isinstance(self.mu, jt.Var) else jt.array(self.mu)
        sigma = self.sigma if isinstance(self.sigma, jt.Var) else jt.array(self.sigma)
        return mu + sigma * jt.randn(shape)

    def rsample(self, sample_shape=None):
        # reparameterized (pathwise) sample: mu + sigma*eps, eps~N(0,1).
        # Keeps the autodiff graph to mu/sigma (do NOT re-wrap Vars in jt.array,
        # which would detach). This is what VAEs/VI backprop through.
        import jittor as jt
        mu = self.mu if isinstance(self.mu, jt.Var) else jt.array(self.mu)
        sigma = self.sigma if isinstance(self.sigma, jt.Var) else jt.array(self.sigma)
        shape = _full_shape(sample_shape, self.batch_shape)
        return mu + sigma * jt.randn(shape)

    def log_prob(self, x):
        import jittor as jt
        if self._validate_args:
            self._validate_sample(x)
        var = self.sigma**2
        log_scale = jt.log(self.sigma) if isinstance(self.sigma, jt.Var) else math.log(float(self.sigma))
        return -((x-self.mu)**2) / (2*var) - log_scale - 0.5 * _LOG2PI

    def cdf(self, x):
        import jittor as jt
        if self._validate_args:
            self._validate_sample(x)
        return 0.5 * (1 + jt.erf((x - self.mu) / (self.sigma * np.sqrt(2.0))))

    def icdf(self, value):
        import jittor as jt
        return self.mu + self.sigma * math.sqrt(2.0) * jt.erfinv(2.0 * value - 1.0)

    def _broadcast_param(self, value):
        if not self.batch_shape:
            return value
        return _broadcast_var(value, self.batch_shape)

    def entropy(self):
        import jittor as jt
        sig = self._broadcast_param(self.sigma)
        log_sig = jt.log(sig) if isinstance(sig, jt.Var) else math.log(float(sig))
        ent = 0.5 + 0.5 * _LOG2PI + log_sig
        if isinstance(ent, jt.Var) and tuple(ent.shape) != tuple(self.batch_shape):
            ent = _broadcast_var(ent, self.batch_shape)
        return ent

    @property
    def mode(self):
        return self._broadcast_param(self.mu)

    @property
    def mean(self):
        return self._broadcast_param(self.mu)

    @property
    def variance(self):
        return self._broadcast_param(self.sigma) ** 2

    @property
    def stddev(self):
        return self._broadcast_param(self.sigma)

    def expand(self, batch_shape, _instance=None):
        import jittor as jt
        batch_shape = tuple(batch_shape)
        mu = self.mu if isinstance(self.mu, jt.Var) else jt.array(self.mu)
        sigma = self.sigma if isinstance(self.sigma, jt.Var) else jt.array(self.sigma)
        return type(self)(mu.expand(batch_shape), sigma.expand(batch_shape))

class Uniform(Distribution):
    def __init__(self,low,high):
        import jittor as jt
        self.low = low
        self.high = high
        # torch parity: batch_shape = broadcast(low, high), event_shape = ()
        self.batch_shape = _bshape(low, high)
        # assert on python scalars only (elementwise high>low not checked for Vars)
        if not isinstance(low, jt.Var) and not isinstance(high, jt.Var):
            if high <= low:
                raise ValueError("Uniform: high must be greater than low")

    def _sample_impl(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. jittor has no jt.uniform; draw
        # U[0,1) of the FULL shape and affine-map to [low, high) (params broadcast).
        import jittor as jt
        shape = _full_shape(sample_shape, self.batch_shape)
        low = self.low if isinstance(self.low, jt.Var) else jt.array(self.low)
        high = self.high if isinstance(self.high, jt.Var) else jt.array(self.high)
        return low + (high - low) * jt.random(shape)

    def log_prob(self,x):
        # density is 1/(high-low) inside [low,high), else 0 -> log_prob -inf.
        # Elementwise (torch semantics) so it works for batched x / params; a
        # scalar python x still reduces to a scalar.
        import jittor as jt
        span = self.high - self.low
        log_span = jt.log(span) if isinstance(span, jt.Var) else math.log(float(span))
        if isinstance(x, jt.Var) or isinstance(self.low, jt.Var) or isinstance(self.high, jt.Var):
            x = x if isinstance(x, jt.Var) else jt.array(x)
            lb = -log_span + jt.zeros_like(x)
            inside = jt.logical_and(x >= self.low, x < self.high)
            return jt.ternary(inside, lb, jt.full_like(x, -math.inf))
        if x < self.low or x >= self.high:
            return -math.inf
        return -log_span

    def entropy(self):
        import jittor as jt
        span = self.high - self.low
        return jt.log(span) if isinstance(span, jt.Var) else math.log(float(span))

    @property
    def mean(self):
        return (self.high + self.low) / 2.0

    @property
    def mode(self):
        import jittor as jt
        base = self.low if isinstance(self.low, jt.Var) else (
            self.high if isinstance(self.high, jt.Var) else jt.array(self.low).float32()
        )
        return jt.full(self.batch_shape, float("nan"), dtype=base.dtype)

    @property
    def variance(self):
        return ((self.high - self.low) ** 2) / 12.0

    @property
    def stddev(self):
        var = self.variance
        if hasattr(var, "sqrt"):
            return var.sqrt()
        return math.sqrt(var)

    def cdf(self, x):
        import jittor as jt
        return jt.clamp((x - self.low) / (self.high - self.low), 0.0, 1.0)

    def icdf(self, value):
        return self.low + value * (self.high - self.low)

    def expand(self, batch_shape, _instance=None):
        import jittor as jt
        batch_shape = tuple(batch_shape)
        low = self.low if isinstance(self.low, jt.Var) else jt.array(self.low)
        high = self.high if isinstance(self.high, jt.Var) else jt.array(self.high)
        lo_e = low.expand(batch_shape) if hasattr(low, "expand") else low.broadcast(batch_shape)
        hi_e = high.expand(batch_shape) if hasattr(high, "expand") else high.broadcast(batch_shape)
        return type(self)(lo_e, hi_e)

class GammaDistribution(Distribution):
    """Legacy shape/rate Gamma with callable statistics."""
    def __init__(self, concentration, rate):
        self.batch_shape = _bshape(concentration, rate)
        self.concentration = concentration
        self.rate = rate
        self.lgamma_alpha = _lgamma(concentration)

    def _sample_impl(self, sample_shape=None):
        from jittor.math_util.gamma import sample_gamma
        return sample_gamma(self.concentration, self._extended_shape(sample_shape)) / self.rate

    def cdf(self, value):
        from jittor import igamma
        return igamma(self.concentration, self.rate * value)

    def log_prob(self, value):
        import jittor as jt
        from jittor.ops.numerical import _xlogy_safe
        return (self.concentration * jt.log(self.rate) +
                _xlogy_safe(self.concentration - 1, value) -
                self.rate * value - self.lgamma_alpha)

    def mean(self):
        return self.concentration / self.rate

    def mode(self):
        import jittor as jt
        val = (self.concentration - 1) / self.rate
        if isinstance(val, jt.Var):
            return jt.maximum(val, 0.0)
        return np.maximum(val, 0.0)

    def variance(self):
        return self.concentration / (self.rate * self.rate)

class Exponential(Distribution):
    def __init__(self, rate):
        self.rate = rate
        # torch parity: batch_shape from the RAW rate (python scalar -> ())
        self.batch_shape = _bshape(rate)

    def _sample_impl(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. inverse-CDF -log(1-U)/rate with
        # U of the FULL shape so rate broadcasts in (was: sample_shape alone, which
        # dropped batch dims and raised a broadcast error for batched rate).
        import jittor as jt
        shape = _full_shape(sample_shape, self.batch_shape)
        u = jt.rand(shape)
        return -jt.safe_log(1 - u) / self.rate

    def log_prob(self, x):
        import jittor as jt
        log_r = jt.log(self.rate) if isinstance(self.rate, jt.Var) else math.log(float(self.rate))
        return log_r - self.rate * x

    def entropy(self):
        import jittor as jt
        log_r = jt.log(self.rate) if isinstance(self.rate, jt.Var) else math.log(float(self.rate))
        return 1 - log_r

    @property
    def mean(self):
        return 1.0 / self.rate

    @property
    def mode(self):
        import jittor as jt
        if isinstance(self.rate, jt.Var):
            return jt.zeros_like(self.rate)
        return jt.zeros(self.batch_shape, dtype="float32")

    @property
    def variance(self):
        return 1.0 / (self.rate * self.rate)

    def expand(self, batch_shape, _instance=None):
        import jittor as jt
        batch_shape = tuple(batch_shape)
        r = self.rate if isinstance(self.rate, jt.Var) else jt.array(self.rate)
        expanded = r.expand(batch_shape) if hasattr(r, "expand") else r.broadcast(batch_shape)
        return type(self)(expanded)

class Beta(Distribution):
    ''' torch.distributions.Beta(concentration1, concentration0). '''
    def __init__(self, concentration1, concentration0):
        self._concentration1 = _as_var(concentration1)  # alpha
        self._concentration0 = _as_var(concentration0)  # beta
        # torch parity: batch_shape from the RAW args (python scalar -> ())
        self.batch_shape = _bshape(concentration1, concentration0)

    @property
    def concentration1(self):
        return self._concentration1

    @concentration1.setter
    def concentration1(self, value):
        self._concentration1 = _as_var(value)

    @property
    def concentration0(self):
        return self._concentration0

    @concentration0.setter
    def concentration0(self, value):
        self._concentration0 = _as_var(value)

    @property
    def _lbeta(self):
        a, b = self.concentration1, self.concentration0
        return _lgamma(a) + _lgamma(b) - _lgamma(a + b)

    def rsample(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. Draw the two gammas at the FULL
        # shape (sample_gamma broadcasts the concentration into it) -- was: sample_shape
        # alone, which dropped the batch dims and crashed for batched concentrations.
        from jittor.math_util.gamma import sample_gamma
        a, b = self.concentration1, self.concentration0
        shape = _full_shape(sample_shape, self.batch_shape)
        x = sample_gamma(a, shape)
        y = sample_gamma(b, shape)
        return x / (x + y)

    def log_prob(self, value):
        from jittor.ops.numerical import _xlogy_safe
        value = _as_var(value)
        a, b = self.concentration1, self.concentration0
        return _xlogy_safe(a - 1, value) + _xlogy_safe(b - 1, 1 - value) - self._lbeta

    def entropy(self):
        a, b = self.concentration1, self.concentration0
        return self._lbeta - (a - 1) * _digamma(a) - (b - 1) * _digamma(b) \
            + (a + b - 2) * _digamma(a + b)

    @property
    def mean(self):
        a, b = self.concentration1, self.concentration0
        return a / (a + b)

    @property
    def mode(self):
        import jittor as jt
        a, b = self.concentration1, self.concentration0
        denom = a + b - 2.0
        safe_denom = jt.ternary(denom > 0, denom, jt.ones_like(denom))
        interior = (a - 1.0) / safe_denom
        res = jt.full_like(interior, float("nan"))
        # A single singular endpoint is also a unique mode when the
        # opposite concentration is exactly one.
        res = jt.ternary((a > b) & (a >= 1.0), jt.ones_like(interior), res)
        res = jt.ternary((b > a) & (b >= 1.0), jt.zeros_like(interior), res)
        return jt.ternary((a > 1.0) & (b > 1.0), interior, res)

    @property
    def variance(self):
        a, b = self.concentration1, self.concentration0
        s = a + b
        return a * b / (s * s * (s + 1))

    def expand(self, batch_shape, _instance=None):
        batch_shape = tuple(batch_shape)
        c1, c0 = self._concentration1, self._concentration0
        e1 = c1.expand(batch_shape) if hasattr(c1, "expand") else c1.broadcast(batch_shape)
        e0 = c0.expand(batch_shape) if hasattr(c0, "expand") else c0.broadcast(batch_shape)
        return type(self)(e1, e0)

class Gamma(Distribution):
    ''' torch.distributions.Gamma(concentration, rate) -- shape/rate parameterization.
    (The pre-existing GammaDistribution is kept for backward-compat; this adds entropy,
    torch-flexible Var args, and stays differentiable.) '''
    def __init__(self, concentration, rate):
        self.concentration = _as_var(concentration)
        self.rate = _as_var(rate)
        # torch parity: batch_shape from the RAW args (python scalar -> ())
        self.batch_shape = _bshape(concentration, rate)

    def rsample(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape (sample_gamma broadcasts the
        # concentration into the FULL shape; rate then broadcasts elementwise).
        from jittor.math_util.gamma import sample_gamma
        shape = _full_shape(sample_shape, self.batch_shape)
        return sample_gamma(self.concentration, shape) / self.rate

    def log_prob(self, value):
        import jittor as jt
        from jittor.ops.numerical import _xlogy_safe
        value = _as_var(value)
        c, r = self.concentration, self.rate
        return c * jt.log(r) + _xlogy_safe(c - 1, value) - r * value - _lgamma(c)

    def entropy(self):
        import jittor as jt
        c, r = self.concentration, self.rate
        return c - jt.log(r) + _lgamma(c) + (1 - c) * _digamma(c)

    @property
    def mean(self):
        return self.concentration / self.rate

    @property
    def mode(self):
        import jittor as jt
        return jt.clamp(self.concentration - 1.0, min_v=0.0) / self.rate

    @property
    def variance(self):
        return self.concentration / (self.rate * self.rate)

    def expand(self, batch_shape, _instance=None):
        batch_shape = tuple(batch_shape)
        c, r = self.concentration, self.rate
        ec = c.expand(batch_shape) if hasattr(c, "expand") else c.broadcast(batch_shape)
        er = r.expand(batch_shape) if hasattr(r, "expand") else r.broadcast(batch_shape)
        return type(self)(ec, er)

class LogNormal(Distribution):
    ''' torch.distributions.LogNormal(loc, scale) -- exp of a Normal(loc, scale). '''
    def __init__(self, loc, scale):
        self._loc = _as_var(loc)
        self._scale = _as_var(scale)
        # torch parity: batch_shape from the RAW args (python scalar -> ())
        self.batch_shape = _bshape(loc, scale)

    @property
    def loc(self):
        return self._loc

    @loc.setter
    def loc(self, value):
        self._loc = _as_var(value)

    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, value):
        self._scale = _as_var(value)

    def rsample(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. eps of the FULL shape, then
        # exp(loc + scale*eps) (loc/scale broadcast in) -- was: sample_shape alone,
        # which dropped batch dims and crashed for batched loc/scale.
        import jittor as jt
        shape = _full_shape(sample_shape, self.batch_shape)
        eps = jt.randn(shape)
        return jt.exp(self.loc + self.scale * eps)

    def log_prob(self, value):
        import jittor as jt
        value = _as_var(value)
        log_x = jt.log(value)
        return -0.5 * ((log_x - self.loc) / self.scale) ** 2 \
            - jt.log(self.scale) - 0.5 * _LOG2PI - log_x

    def entropy(self):
        import jittor as jt
        return 0.5 + 0.5 * _LOG2PI + jt.log(self.scale) + self.loc

    @property
    def mean(self):
        import jittor as jt
        return jt.exp(self.loc + self.scale * self.scale / 2)

    @property
    def mode(self):
        import jittor as jt
        return jt.exp(self.loc - self.scale * self.scale)

    @property
    def variance(self):
        import jittor as jt
        s2 = self.scale * self.scale
        return (jt.exp(s2) - 1) * jt.exp(2 * self.loc + s2)

    def expand(self, batch_shape, _instance=None):
        batch_shape = tuple(batch_shape)
        loc, scale = self._loc, self._scale
        el = loc.expand(batch_shape) if hasattr(loc, "expand") else loc.broadcast(batch_shape)
        es = scale.expand(batch_shape) if hasattr(scale, "expand") else scale.broadcast(batch_shape)
        return type(self)(el, es)
