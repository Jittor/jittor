# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


import numpy as np
from .base import Distribution
from ._constraints import constraints
from ._utils import (_norm_sample_shape, simple_presum, _bshape, _full_shape,
                     _logsigmoid, _as_var, _lgamma, _clamp_probs)


def _binary_logits(probs):
    import jittor as jt
    p = _clamp_probs(probs)
    return jt.log(p) - jt.log1p(-p)


def _masked_log_failure(probs, mask):
    import jittor as jt
    return jt.log1p(-jt.ternary(mask, jt.zeros_like(probs), probs))


class OneHotCategorical(Distribution):
    has_enumerate_support = True

    def __init__(self, probs=None, logits=None):
        Categorical.__init__(self, probs, logits)
        self._batch_shape = tuple(self._probs.shape[:-1])
        self._event_shape = (int(self._probs.shape[-1]),)

    @property
    def probs(self):
        return self._probs

    @property
    def logits(self):
        return self._logits

    def _sample_impl(self, sample_shape=[]):
        # torch parity: sample_shape + batch_shape + event_shape, where for a
        # one-hot draw event_shape = (num_categories,). The cum_probs comparison
        # already produces the one-hot over the last (category) axis.
        import jittor as jt
        from jittor._core.var import device_scope_like
        shape = _norm_sample_shape(sample_shape) + tuple(self.probs.shape[:-1]) + (1,)
        with device_scope_like(self.probs, prefer_reference=True):
            rand = jt.rand(shape, dtype=self.probs.dtype)
        return jt.logical_and(self.cum_probs_l < rand, rand <= self.cum_probs_r).cast(self.probs.dtype)

    def log_prob(self, x):
        # recover the category index from the one-hot, then defer to Categorical.
        # NB jt.argmax (the torch_compat shim) returns a single index Var of shape
        # batch_shape; the old `[0]` assumed the jittor-native (idx, val) 2-tuple and
        # silently grabbed element 0, collapsing the whole result to shape (1,).
        import jittor as jt
        idx = jt.argmax(x, dim=-1)
        if isinstance(idx, tuple):       # jittor-native argmax -> (indices, values)
            idx = idx[0]
        return Categorical.log_prob(self, idx)

    def entropy(self):
        import jittor as jt
        safe_logits = jt.ternary(self.probs > 0, self.logits, jt.zeros_like(self.logits))
        p_log_p = safe_logits * self.probs
        return -p_log_p.sum(-1)

    @property
    def mode(self):
        import jittor as jt
        idx = self.probs.argmax(dim=-1)
        if isinstance(idx, tuple):
            idx = idx[0]
        return jt.nn.one_hot(idx.int64(), int(self.probs.shape[-1])).cast(self.probs.dtype)

    def expand(self, batch_shape, _instance=None):
        return Categorical.expand(self, batch_shape, _instance)

class Categorical(Distribution):
    has_enumerate_support = True

    def __init__(self, probs=None, logits=None):
        import jittor as jt
        from jittor import nn
        if probs is None and logits is None:
            raise ValueError("Categorical requires probs or logits")
        # Align to torch.distributions.Categorical: logits map to probs via SOFTMAX
        # (not sigmoid+renorm), and `logits` are stored as normalized log-probs
        # (log_softmax) so log_prob/entropy are correct. probs/logits are kept
        # differentiable (only the sampling helpers are detached) so policy-gradient
        # methods (PPO/RLHF) can backprop through log_prob/entropy.
        self._from_logits = logits is not None
        if self._from_logits:
            logits = nn.log_softmax(logits, dim=-1)
            probs = jt.exp(logits)
        else:
            probs = probs / probs.sum(-1, True)
            logits = jt.log(_clamp_probs(probs))
        self._probs = probs
        self._logits = logits
        self._batch_shape = tuple(self._probs.shape[:-1])
        self._event_shape = ()
        with jt.no_grad():
            self.cum_probs = simple_presum(self._probs)
            self.cum_probs_l = self.cum_probs[..., :-1]
            self.cum_probs_r = self.cum_probs[..., 1:]

    @property
    def probs(self):
        return self._probs

    @property
    def logits(self):
        return self._logits

    @property
    def support(self):
        return constraints.integer_interval(0, self.probs.shape[-1] - 1)

    def enumerate_support(self, expand=True):
        import jittor as jt
        count = self.probs.shape[-1]
        values = jt.arange(count, dtype="int64").reshape((count,) + (1,) * len(self.batch_shape))
        return values.expand((count,) + self.batch_shape) if expand else values

    def _sample_impl(self, sample_shape=()):
        # torch parity: returns sample_shape + batch_shape, batch_shape = probs.shape[:-1].
        import jittor as jt
        shape = _norm_sample_shape(sample_shape) + tuple(self.probs.shape[:-1]) + (1,)
        rand = jt.rand(shape)
        one_hot = jt.logical_and(self.cum_probs_l < rand, rand <= self.cum_probs_r)
        index = one_hot.index(one_hot.ndim - 1)
        return (one_hot * index).sum(-1)

    def log_prob(self, x):
        import jittor as jt
        from jittor._core.var import device_scope_like
        if not isinstance(x, jt.Var):
            with device_scope_like(self.logits, prefer_reference=True):
                x = jt.array(x)
        idx = x.int64().unsqueeze(-1)
        batch_shape = np.broadcast_shapes(
            tuple(int(d) for d in idx.shape[:-1]),
            tuple(int(d) for d in self.logits.shape[:-1]),
        )
        idx_b = idx.broadcast(batch_shape + (1,))
        logits_b = self.logits.broadcast(batch_shape + (int(self.logits.shape[-1]),))
        return logits_b.gather(-1, idx_b).squeeze(-1)

    def entropy(self):
        import jittor as jt
        safe_logits = jt.ternary(self.probs > 0, self.logits, jt.zeros_like(self.logits))
        p_log_p = safe_logits * self.probs
        return -p_log_p.sum(-1)

    @property
    def mode(self):
        res = self.probs.argmax(dim=-1)
        return res[0] if isinstance(res, tuple) else res

    def expand(self, batch_shape, _instance=None):
        shape = tuple(batch_shape) + (int(self._probs.shape[-1]),)
        if self._from_logits:
            return type(self)(logits=self._logits.expand(shape))
        return type(self)(probs=self._probs.expand(shape))

class Geometric(Distribution):
    support = constraints.nonnegative_integer

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Geometric, _instance)
        new._from_logits = self._from_logits
        new.prob = new.probs = _as_var(self.probs).expand(tuple(batch_shape))
        new.logits = self.logits.expand(tuple(batch_shape))
        Distribution.__init__(new, batch_shape, (), self._validate_args)
        return new

    def __init__(self, probs=None, logits=None, p=None):
        import jittor as jt
        if probs is None and p is not None:
            probs = p
        if probs is None and logits is None:
            raise ValueError("Geometric requires probs or logits")
        if probs is None:
            self._from_logits = True
            self.prob = jt.sigmoid(logits)
            self.logits = logits
        else:
            self._from_logits = False
            # assert range on python scalars only (batched Var probs allowed)
            if not isinstance(probs, jt.Var):
                if not (0 < probs <= 1):
                    raise ValueError("Geometric probability probs must be in (0, 1]")
            self.prob = probs
            self.logits = _binary_logits(_as_var(probs))
        self.probs = self.prob
        # torch parity: batch_shape = broadcast(prob), event_shape = ()
        self.batch_shape = _bshape(self.prob)

    @property
    def mode(self):
        import jittor as jt
        base = self.prob if isinstance(self.prob, jt.Var) else jt.array(self.prob).float32()
        return jt.zeros(self.batch_shape, dtype=base.dtype)

    def _sample_impl(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. inverse-CDF: floor(log(U)/log(1-p))
        # with U of the FULL shape so prob broadcasts in (was self.probs typo + drop).
        import jittor as jt
        from jittor._core.var import device_scope_like
        shape = _full_shape(sample_shape, self.batch_shape)
        prob = _as_var(self.prob)
        tiny = float(jt.finfo(prob.dtype).tiny)
        with device_scope_like(prob, prefer_reference=True):
            u = jt.rand(shape, dtype=prob.dtype)
            u = jt.maximum(u, jt.full_like(u, tiny))
        return (jt.log(u) / jt.log1p(-prob)).floor().cast(prob.dtype)

    def log_prob(self, x):
        import jittor as jt
        if self._from_logits:
            return x * _logsigmoid(-self.logits) + _logsigmoid(self.logits)
        # At p=1 the only possible outcome is zero. Mask before log1p
        # so that neither the value nor its gradient evaluates 0 * inf.
        p = _as_var(self.prob)
        return x * _masked_log_failure(p, (p == 1) & (x == 0)) + jt.log(p)

    def entropy(self):
        import jittor as jt
        from jittor.nn import binary_cross_entropy_with_logits
        logits = self.logits if isinstance(self.logits, jt.Var) else jt.array(self.logits)
        probs = self.prob if isinstance(self.prob, jt.Var) else jt.array(self.prob)
        return binary_cross_entropy_with_logits(logits, probs, reduction="none") / probs

class Bernoulli(Distribution):
    ''' torch.distributions.Bernoulli. NB: for Bernoulli the logits->probs map IS
    sigmoid (unlike Categorical, where it is softmax -- see the Categorical fix). '''
    has_enumerate_support = True

    support = constraints.boolean

    def enumerate_support(self, expand=True):
        import jittor as jt
        values = jt.arange(2, dtype=self.probs.dtype).reshape((2,) + (1,) * len(self.batch_shape))
        return values.expand((2,) + self.batch_shape) if expand else values

    def __init__(self, probs=None, logits=None):
        import jittor as jt
        if probs is None and logits is None:
            raise ValueError("Bernoulli requires probs or logits")
        self._from_logits = logits is not None
        if self._from_logits:
            self._logits = _as_var(logits)
            self._probs = jt.sigmoid(self._logits)
        else:
            self._probs = _as_var(probs)
            self._logits = _binary_logits(self._probs)
        self.batch_shape = _bshape(logits if logits is not None else probs)

    @property
    def probs(self):
        return self._probs

    @property
    def logits(self):
        return self._logits

    def expand(self, batch_shape, _instance=None):
        if self._from_logits:
            return type(self)(logits=self._logits.expand(tuple(batch_shape)))
        return type(self)(probs=self._probs.expand(tuple(batch_shape)))

    def _sample_impl(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. Draw U of the FULL shape so
        # probs broadcasts in (was: sample_shape used as the whole output shape,
        # which dropped batch dims and raised a broadcast error for batched probs).
        import jittor as jt
        from jittor._core.var import device_scope_like
        shape = _full_shape(sample_shape, self.batch_shape)
        with device_scope_like(self.probs, prefer_reference=True):
            u = jt.rand(shape, dtype=self.probs.dtype)
        return (u < self.probs).cast(self.probs.dtype)

    def log_prob(self, x):
        # x*log(p) + (1-x)*log(1-p), stable via logsigmoid of +/- logits
        return x * _logsigmoid(self.logits) + (1 - x) * _logsigmoid(-self.logits)

    def entropy(self):
        p = self.probs
        return -(p * _logsigmoid(self.logits) + (1 - p) * _logsigmoid(-self.logits))

    @property
    def mode(self):
        import jittor as jt
        p = self.probs
        return jt.ternary(p == 0.5, jt.full_like(p, float("nan")), (p > 0.5).cast(p.dtype))

    @property
    def mean(self):
        return self.probs

    @property
    def variance(self):
        return self.probs * (1 - self.probs)

class Poisson(Distribution):
    ''' torch.distributions.Poisson(rate). NB: torch defines no closed-form entropy
    (neither do we); sampling is non-reparameterizable (numpy poisson). '''
    def __init__(self, rate):
        self.rate = _as_var(rate)
        # torch parity: batch_shape from the RAW rate (python scalar -> ())
        self.batch_shape = _bshape(rate)

    def _sample_impl(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape. Broadcast the rate into the FULL
        # shape before drawing (was: np.broadcast_to(lam, sample_shape), which dropped
        # the batch dims and raised a numpy broadcast error for batched rate).
        import jittor as jt
        from jittor._core.dtypes import dtype_name
        from jittor._core.var import device_scope_like
        shape = _full_shape(sample_shape, self.batch_shape)
        dt_name = dtype_name(self.rate.dtype)
        np_dt = "float32" if dt_name == "bfloat16" else dt_name
        lam = np.broadcast_to(self.rate.numpy(), shape)
        # Seed a local NumPy generator from Jittor's RNG. This keeps Poisson
        # draws under torch.manual_seed without mutating NumPy's global state.
        seed_hi = int(jt.randint(0, 2 ** 31, (1,), dtype=jt.int64).item())
        seed_lo = int(jt.randint(0, 2 ** 31, (1,), dtype=jt.int64).item())
        seed = (seed_hi << 31) | seed_lo
        sampled = np.asarray(np.random.default_rng(seed).poisson(lam)).astype(np_dt)
        with device_scope_like(self.rate, prefer_reference=True):
            out = jt.array(sampled, dtype=np_dt)
            return out.cast(self.rate.dtype) if dt_name != np_dt else out

    def log_prob(self, value):
        import jittor as jt
        value = _as_var(value)
        rate = self.rate
        safe_term = jt.ternary(
            jt.logical_and(rate == 0, value == 0),
            jt.zeros_like(value),
            value * jt.log(rate),
        )
        return safe_term - rate - _lgamma(value + 1)

    @property
    def mean(self):
        return self.rate

    @property
    def mode(self):
        import jittor as jt
        return jt.floor(self.rate)

    @property
    def variance(self):
        return self.rate

    def expand(self, batch_shape, _instance=None):
        batch_shape = tuple(batch_shape)
        r = self.rate
        er = r.expand(batch_shape) if hasattr(r, "expand") else r.broadcast(batch_shape)
        return type(self)(er)
