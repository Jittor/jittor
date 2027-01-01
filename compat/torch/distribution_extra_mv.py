"""Multivariate, mixture, and circular probability distributions for ``torch.distributions``."""
import math

import jittor as jt
import numpy as np

from jittor.distributions._utils import _logsumexp_last
from .distribution_api import CONSTRAINTS, _scope_like, _tensor_type
from .distribution_extra import (
    _EULER_GAMMA,
    _broadcast_vars,
    _device_of,
    _extend_shape,
    _same_device_like,
    _to_var,
    _uniform_open,
)


def _pad_batch_shape(shape, max_b):
    return (1,) * (max_b - len(shape)) + shape


def _cholesky(a):
    """Pure-Jittor batched Cholesky ``a = L @ L^T`` (CPU and CUDA, no CuPy)."""
    with _scope_like(_tensor_type(), a):
        m = int(a.shape[-1])
        batch = tuple(a.shape[:-2])
        eps = _same_device_like(1e-12, a)
        cols = []
        rem = a
        for k in range(m):
            diag = jt.sqrt(jt.maximum(rem[..., 0:1, 0:1], eps))
            col_tail = rem[..., :, 0:1] / diag
            if k > 0:
                zeros = jt.zeros(batch + (k, 1), dtype=a.dtype)
                col = jt.concat([zeros, col_tail], dim=-2)
            else:
                col = col_tail
            cols.append(col)
            if k + 1 < m:
                u = col_tail[..., 1:, :]
                rem = rem[..., 1:, 1:] - jt.matmul(u, u.transpose(-2, -1))
        return jt.concat(cols, dim=-1)


def _tril_solve(tril, rhs):
    """Pure-Jittor lower-triangular solve ``tril @ x = rhs`` (CPU and CUDA)."""
    with _scope_like(_tensor_type(), rhs):
        m = int(tril.shape[-1])
        rows = []
        for i in range(m):
            b_i = rhs[..., i:i + 1, :]
            if i > 0:
                prev = jt.concat(rows, dim=-2)
                b_i = b_i - jt.matmul(tril[..., i:i + 1, :i], prev)
            x_i = b_i / tril[..., i:i + 1, i:i + 1]
            rows.append(x_i)
        return jt.concat(rows, dim=-2)


class LowRankMultivariateNormal(jt.distributions.Distribution):
    arg_constraints = {
        "loc": CONSTRAINTS["real_vector"],
        "cov_factor": CONSTRAINTS["real"],
        "cov_diag": CONSTRAINTS["positive"],
    }
    support = CONSTRAINTS["real_vector"]
    has_rsample = True

    def __init__(self, loc, cov_factor, cov_diag, validate_args=None):
        dev = _device_of(loc) if isinstance(loc, jt.Var) else _device_of(cov_factor)
        dt = loc.dtype if isinstance(loc, jt.Var) else "float32"
        loc = _to_var(loc, device=dev, dtype=dt)
        cov_factor = _to_var(cov_factor, device=dev, dtype=dt)
        cov_diag = _to_var(cov_diag, device=dev, dtype=dt)
        if loc.ndim < 1:
            raise ValueError("loc must be at least one-dimensional.")
        if cov_factor.ndim < 2:
            raise ValueError("cov_factor must be at least two-dimensional.")
        if cov_diag.ndim < 1:
            raise ValueError("cov_diag must be at least one-dimensional.")
        event_shape = (int(loc.shape[-1]),)
        rank = int(cov_factor.shape[-1])
        b_loc = tuple(loc.shape[:-1])
        b_fac = tuple(cov_factor.shape[:-2])
        b_diag = tuple(cov_diag.shape[:-1])
        max_b = max(len(b_loc), len(b_fac), len(b_diag))
        bshape = tuple(
            max(a, b, c)
            for a, b, c in zip(
                _pad_batch_shape(b_loc, max_b),
                _pad_batch_shape(b_fac, max_b),
                _pad_batch_shape(b_diag, max_b),
            )
        )
        self.loc = loc.broadcast(bshape + event_shape)
        self.cov_factor = cov_factor.broadcast(bshape + event_shape + (rank,))
        self.cov_diag = cov_diag.broadcast(bshape + event_shape)
        self._unbroadcasted_cov_factor = cov_factor
        self._unbroadcasted_cov_diag = cov_diag
        self._capacitance_tril = self._compute_capacitance_tril()
        super().__init__(batch_shape=bshape, event_shape=event_shape, validate_args=validate_args)

    def _compute_capacitance_tril(self):
        w = self.cov_factor
        with _scope_like(_tensor_type(), w):
            d = self.cov_diag.unsqueeze(-1)
            wt = w.transpose(-2, -1)
            m = int(w.shape[-1])
            eye = jt.init.eye(m, dtype=w.dtype)
            cap = jt.matmul(wt, w / d) + eye
            return _cholesky(cap)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(LowRankMultivariateNormal, _instance)
        batch_shape = tuple(batch_shape)
        ev = self.event_shape
        rank = int(self.cov_factor.shape[-1])
        new.loc = self.loc.expand(batch_shape + ev)
        new.cov_factor = self.cov_factor.expand(batch_shape + ev + (rank,))
        new.cov_diag = self.cov_diag.expand(batch_shape + ev)
        new._unbroadcasted_cov_factor = self._unbroadcasted_cov_factor
        new._unbroadcasted_cov_diag = self._unbroadcasted_cov_diag
        new._capacitance_tril = self._capacitance_tril.expand(batch_shape + (rank, rank))
        super(LowRankMultivariateNormal, new).__init__(batch_shape, ev, validate_args=False)
        return new

    @property
    def mean(self):
        return self.loc

    @property
    def mode(self):
        return self.loc

    @property
    def variance(self):
        return (self.cov_factor ** 2).sum(-1) + self.cov_diag

    @property
    def covariance_matrix(self):
        n = self.event_shape[0]
        with _scope_like(_tensor_type(), self.cov_diag):
            eye = jt.init.eye(n, dtype=self.cov_diag.dtype)
            diag_mat = self.cov_diag.unsqueeze(-1) * eye
            return jt.matmul(self.cov_factor, self.cov_factor.transpose(-2, -1)) + diag_mat

    @property
    def scale_tril(self):
        return _cholesky(self.covariance_matrix)

    def rsample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.loc):
            shape = _extend_shape(sample_shape, self.batch_shape, self.event_shape)
            rank = int(self.cov_factor.shape[-1])
            m_shape = _extend_shape(sample_shape, self.batch_shape, (rank,))
            std_n = jt.distributions.Normal(
                _same_device_like(0.0, self.loc), _same_device_like(1.0, self.loc)
            )
            eps_m = std_n.rsample(m_shape)
            eps_n = std_n.rsample(shape)
            low_rank_part = jt.matmul(self.cov_factor, eps_m.unsqueeze(-1)).squeeze(-1)
            return self.loc + low_rank_part + jt.sqrt(self.cov_diag) * eps_n

    def log_prob(self, value):
        with _scope_like(_tensor_type(), self.loc):
            v = _same_device_like(value, self.loc)
            diff = v - self.loc
            inv_d = 1.0 / self.cov_diag
            wt_dinv_diff = jt.matmul(self.cov_factor.transpose(-2, -1), (diff * inv_d).unsqueeze(-1))
            proj = _tril_solve(self._capacitance_tril, wt_dinv_diff).squeeze(-1)
            maha = (diff * diff * inv_d).sum(-1) - (proj * proj).sum(-1)
            rank = int(self._capacitance_tril.shape[-1])
            diag_idx = jt.arange(rank)
            cap_diag = self._capacitance_tril[..., diag_idx, diag_idx]
            half_log_det = jt.log(cap_diag).sum(-1) + 0.5 * jt.log(self.cov_diag).sum(-1)
            n = self.event_shape[0]
            return -0.5 * (n * math.log(2.0 * math.pi) + maha) - half_log_det

    def entropy(self):
        with _scope_like(_tensor_type(), self.loc):
            rank = int(self._capacitance_tril.shape[-1])
            diag_idx = jt.arange(rank)
            cap_diag = self._capacitance_tril[..., diag_idx, diag_idx]
            half_log_det = jt.log(cap_diag).sum(-1) + 0.5 * jt.log(self.cov_diag).sum(-1)
            n = self.event_shape[0]
            return 0.5 * n * (1.0 + math.log(2.0 * math.pi)) + half_log_det


class MixtureSameFamily(jt.distributions.Distribution):
    arg_constraints = {}
    has_rsample = False

    def __init__(self, mixture_distribution, component_distribution, validate_args=None):
        self._mixture_distribution = mixture_distribution
        self._component_distribution = component_distribution
        if not isinstance(mixture_distribution, jt.distributions.Categorical):
            raise ValueError("The Mixture distribution needs to be an instance of Categorical")
        if not isinstance(component_distribution, jt.distributions.Distribution):
            raise ValueError("The component distribution needs to be an instance of Distribution")
        comp_batch = tuple(component_distribution.batch_shape)
        if len(comp_batch) < 1:
            raise ValueError("Component distribution must have at least one batch dimension")
        batch_shape = comp_batch[:-1]
        mix_batch = tuple(mixture_distribution.batch_shape)
        for a, b in zip(reversed(mix_batch), reversed(batch_shape)):
            if a != b and a != 1 and b != 1:
                raise ValueError(f"Mixture batch shape {mix_batch} is not compatible with {batch_shape}")
        self._num_component = comp_batch[-1]
        k = mixture_distribution.logits.shape[-1]
        if k != self._num_component:
            raise ValueError(f"`mixture_distribution component` ({k}) does not equal "
                             f"`component_distribution.batch_shape[-1]` ({self._num_component})")
        event_shape = tuple(component_distribution.event_shape)
        self._event_ndims = len(event_shape)
        super().__init__(batch_shape=batch_shape, event_shape=event_shape, validate_args=validate_args)

    @property
    def support(self):
        return jt.distributions.constraints.MixtureSameFamilyConstraint(self.component_distribution.support)

    @property
    def mixture_distribution(self):
        return self._mixture_distribution

    @property
    def component_distribution(self):
        return self._component_distribution

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(MixtureSameFamily, _instance)
        batch_shape = tuple(batch_shape)
        new._num_component = self._num_component
        new._mixture_distribution = self._mixture_distribution.expand(batch_shape)
        new._component_distribution = self._component_distribution.expand(batch_shape + (self._num_component,))
        new._event_ndims = self._event_ndims
        super(MixtureSameFamily, new).__init__(batch_shape, self.event_shape, validate_args=self._validate_args)
        return new

    def _pad_mixture_dimensions(self, x):
        for _ in range(self._event_ndims):
            x = x.unsqueeze(-1)
        return x

    @property
    def mean(self):
        probs = self._pad_mixture_dimensions(self._mixture_distribution.probs)
        return (probs * self._component_distribution.mean).sum(dim=-1 - self._event_ndims)

    @property
    def variance(self):
        probs = self._pad_mixture_dimensions(self._mixture_distribution.probs)
        comp_mean = self._component_distribution.mean
        comp_var = self._component_distribution.variance
        mix_mean = self.mean.unsqueeze(-1 - self._event_ndims)
        mean_cond_var = (probs * comp_var).sum(dim=-1 - self._event_ndims)
        var_cond_mean = (probs * ((comp_mean - mix_mean) ** 2)).sum(dim=-1 - self._event_ndims)
        return mean_cond_var + var_cond_mean

    def log_prob(self, x):
        x_pad = x.unsqueeze(-1 - self._event_ndims)
        log_prob_x = self._component_distribution.log_prob(x_pad)
        logits = self._mixture_distribution.logits
        terms = log_prob_x + jt.nn.log_softmax(logits, dim=-1)
        return _logsumexp_last(terms)

    def cdf(self, x):
        x_pad = x.unsqueeze(-1 - self._event_ndims)
        cdf_x = self._component_distribution.cdf(x_pad)
        return (cdf_x * self._mixture_distribution.probs).sum(dim=-1)

    def sample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self._mixture_distribution.probs):
            with jt.no_grad():
                sample_shape = tuple(sample_shape)
                mix_sample = self._mixture_distribution.sample(sample_shape)
                comp_samples = self._component_distribution.sample(sample_shape)
                num_comp = int(self._component_distribution.batch_shape[-1])
                oh = jt.nn.one_hot(mix_sample.int64(), num_comp).cast(comp_samples.dtype)
                for _ in range(self._event_ndims):
                    oh = oh.unsqueeze(-1)
                return (comp_samples * oh).sum(dim=-1 - self._event_ndims)


class Multinomial(jt.distributions.Distribution):
    arg_constraints = {"probs": CONSTRAINTS["simplex"], "logits": CONSTRAINTS["real_vector"]}
    support = CONSTRAINTS["nonnegative_integer"]
    has_rsample = False

    def __init__(self, total_count=1, probs=None, logits=None, validate_args=None):
        if not isinstance(total_count, int) or total_count < 0:
            raise ValueError("total_count must be a non-negative integer")
        self.total_count = total_count
        self._categorical = jt.distributions.Categorical(probs=probs, logits=logits)
        batch_shape = tuple(self._categorical.batch_shape)
        event_shape = (int(self._categorical.probs.shape[-1]),)
        super().__init__(batch_shape=batch_shape, event_shape=event_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Multinomial, _instance)
        batch_shape = tuple(batch_shape)
        new.total_count = self.total_count
        new._categorical = self._categorical.expand(batch_shape)
        super(Multinomial, new).__init__(batch_shape, self.event_shape, validate_args=False)
        return new

    @property
    def probs(self):
        return self._categorical.probs

    @property
    def logits(self):
        return self._categorical.logits

    @property
    def mean(self):
        return self.probs * float(self.total_count)

    @property
    def variance(self):
        return float(self.total_count) * self.probs * (1.0 - self.probs)

    def sample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.probs):
            sample_shape = tuple(sample_shape)
            num_classes = self.event_shape[0]
            if self.total_count == 0:
                return jt.zeros(_extend_shape(sample_shape, self.batch_shape, self.event_shape), dtype=self.probs.dtype)
            draws = self._categorical.sample((self.total_count,) + sample_shape)
            oh = jt.nn.one_hot(draws.int64(), num_classes).cast(self.probs.dtype)
            return oh.sum(dim=0)

    def log_prob(self, value):
        v = _same_device_like(value, self.probs)
        log_factorial_n = jt.lgamma.apply(v.sum(-1) + 1.0)
        log_factorial_xs = jt.lgamma.apply(v + 1.0).sum(-1)
        log_probs = self._categorical.logits
        safe_log_probs = jt.ternary(
            (v == 0) & jt.isinf(log_probs),
            _same_device_like(0.0, log_probs),
            log_probs,
        )
        terms = v * safe_log_probs
        return log_factorial_n - log_factorial_xs + terms.sum(-1)


class OneHotCategoricalStraightThrough(jt.distributions.OneHotCategorical):
    has_rsample = True

    def rsample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.probs):
            samples = self.sample(sample_shape)
            probs = self.probs
            return samples + (probs - probs.detach())


class Pareto(jt.distributions.Distribution):
    arg_constraints = {"scale": CONSTRAINTS["positive"], "alpha": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["positive"]
    has_rsample = True

    def __init__(self, scale, alpha, validate_args=None):
        self.scale, self.alpha = _broadcast_vars(scale, alpha)
        super().__init__(batch_shape=tuple(self.scale.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Pareto, _instance)
        batch_shape = tuple(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        new.alpha = self.alpha.expand(batch_shape)
        super(Pareto, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        inf_v = _same_device_like(float("inf"), self.alpha)
        denom = jt.maximum(self.alpha - 1.0, _same_device_like(1e-6, self.alpha))
        return jt.ternary(self.alpha > 1.0, self.alpha * self.scale / denom, inf_v)

    @property
    def mode(self):
        return self.scale

    @property
    def variance(self):
        inf_v = _same_device_like(float("inf"), self.alpha)
        a1 = jt.maximum(self.alpha - 1.0, _same_device_like(1e-6, self.alpha))
        a2 = jt.maximum(self.alpha - 2.0, _same_device_like(1e-6, self.alpha))
        return jt.ternary(self.alpha > 2.0, (self.scale ** 2) * self.alpha / ((a1 ** 2) * a2), inf_v)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.scale)
        return self.scale * ((1.0 - u) ** (-1.0 / self.alpha))

    def log_prob(self, value):
        v = _same_device_like(value, self.scale)
        lp = jt.log(self.alpha) + self.alpha * jt.log(self.scale) - (self.alpha + 1.0) * jt.log(v)
        return jt.ternary(v >= self.scale, lp, _same_device_like(float("-inf"), self.scale))

    def cdf(self, value):
        v = _same_device_like(value, self.scale)
        c = 1.0 - (self.scale / jt.maximum(v, self.scale)) ** self.alpha
        return jt.ternary(v >= self.scale, c, _same_device_like(0.0, self.scale))

    def icdf(self, prob):
        p = _same_device_like(prob, self.scale)
        return self.scale * ((1.0 - p) ** (-1.0 / self.alpha))

    def entropy(self):
        return jt.log(self.scale / self.alpha) + 1.0 + 1.0 / self.alpha


def _eval_poly(y, coef):
    result = coef[0]
    for c in coef[1:]:
        result = result * y + c
    return result


def _log_modified_bessel_fn_0(x):
    small_coef = (0.0045813, 0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229, 1.0)
    large_coef = (
        0.00392377, -0.01647633, 0.02635537, -0.02057706,
        0.00916281, -0.00157565, 0.00225319, 0.01328592, 0.39894228,
    )
    t_small = (x / 3.75) ** 2
    small = jt.log(_eval_poly(t_small, small_coef))
    safe_x = jt.maximum(x, _same_device_like(3.75, x))
    t_large = 3.75 / safe_x
    large = safe_x - 0.5 * jt.log(safe_x) + jt.log(_eval_poly(t_large, large_coef))
    return jt.ternary(x < 3.75, small, large)


class VonMises(jt.distributions.Distribution):
    arg_constraints = {"loc": CONSTRAINTS["real"], "concentration": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["real"]
    has_rsample = False

    def __init__(self, loc, concentration, validate_args=None):
        self.loc, self.concentration = _broadcast_vars(loc, concentration)
        super().__init__(batch_shape=tuple(self.loc.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(VonMises, _instance)
        batch_shape = tuple(batch_shape)
        new.loc = self.loc.expand(batch_shape)
        new.concentration = self.concentration.expand(batch_shape)
        super(VonMises, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return self.loc

    @property
    def mode(self):
        return self.loc

    @property
    def variance(self):
        k = self.concentration
        small_coef1 = (0.00032411, 0.00301532, 0.02658733, 0.15084934, 0.51498869, 0.87890594, 0.5)
        large_coef1 = (
            -0.00420059, 0.01787654, -0.02895312, 0.02282967,
            -0.01031555, 0.00163801, -0.00362018, -0.03988024, 0.39894228,
        )
        t_s = (k / 3.75) ** 2
        safe_k_small = jt.maximum(k, _same_device_like(1e-30, k))
        log_i1_small = jt.log(safe_k_small * _eval_poly(t_s, small_coef1))
        safe_k = jt.maximum(k, _same_device_like(3.75, k))
        t_l = 3.75 / safe_k
        log_i1_large = safe_k - 0.5 * jt.log(safe_k) + jt.log(_eval_poly(t_l, large_coef1))
        log_i1 = jt.ternary(k < 3.75, log_i1_small, log_i1_large)
        ratio = jt.ternary(k == 0, _same_device_like(0.0, k), jt.exp(log_i1 - _log_modified_bessel_fn_0(k)))
        return 1.0 - ratio

    def sample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        loc_np = np.broadcast_to(np.asarray(self.loc.detach().cpu().numpy(), dtype=np.float64), shape)
        conc_np = np.broadcast_to(np.asarray(self.concentration.detach().cpu().numpy(), dtype=np.float64), shape)
        return _to_var(np.random.vonmises(loc_np, conc_np), device=_device_of(self.loc), dtype=self.loc.dtype)

    def log_prob(self, value):
        v = _same_device_like(value, self.loc)
        return self.concentration * jt.cos(v - self.loc) - math.log(2.0 * math.pi) - _log_modified_bessel_fn_0(self.concentration)


class Weibull(jt.distributions.Distribution):
    arg_constraints = {"scale": CONSTRAINTS["positive"], "concentration": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["positive"]
    has_rsample = True

    def __init__(self, scale, concentration, validate_args=None):
        self.scale, self.concentration = _broadcast_vars(scale, concentration)
        super().__init__(batch_shape=tuple(self.scale.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Weibull, _instance)
        batch_shape = tuple(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        new.concentration = self.concentration.expand(batch_shape)
        super(Weibull, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return self.scale * jt.exp(jt.lgamma.apply(1.0 + 1.0 / self.concentration))

    @property
    def variance(self):
        g2 = jt.exp(jt.lgamma.apply(1.0 + 2.0 / self.concentration))
        g1 = jt.exp(jt.lgamma.apply(1.0 + 1.0 / self.concentration))
        return (self.scale ** 2) * (g2 - g1 ** 2)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.scale)
        return self.scale * ((-jt.log1p(-u)) ** (1.0 / self.concentration))

    def log_prob(self, value):
        v = _same_device_like(value, self.scale)
        ratio = v / self.scale
        lp = (jt.log(self.concentration / self.scale)
              + (self.concentration - 1.0) * jt.log(ratio)
              - (ratio ** self.concentration))
        return jt.ternary(v >= 0, lp, _same_device_like(float("-inf"), self.scale))

    def cdf(self, value):
        v = _same_device_like(value, self.scale)
        c = -jt.expm1(-((jt.maximum(v, _same_device_like(0.0, v)) / self.scale) ** self.concentration))
        return jt.ternary(v >= 0, c, _same_device_like(0.0, self.scale))

    def icdf(self, prob):
        p = _same_device_like(prob, self.scale)
        return self.scale * ((-jt.log1p(-p)) ** (1.0 / self.concentration))

    def entropy(self):
        return _EULER_GAMMA * (1.0 - 1.0 / self.concentration) + jt.log(self.scale / self.concentration) + 1.0


EXTRA_DISTRIBUTIONS_MV = (
    ("LowRankMultivariateNormal", "lowrank_multivariate_normal", LowRankMultivariateNormal),
    ("MixtureSameFamily", "mixture_same_family", MixtureSameFamily),
    ("Multinomial", "multinomial", Multinomial),
    ("OneHotCategoricalStraightThrough", "one_hot_categorical", OneHotCategoricalStraightThrough),
    ("Pareto", "pareto", Pareto),
    ("VonMises", "von_mises", VonMises),
    ("Weibull", "weibull", Weibull),
)
