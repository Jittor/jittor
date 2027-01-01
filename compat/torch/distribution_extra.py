"""Additional PyTorch probability distributions for ``torch.distributions`` compat."""
import math

import jittor as jt

from .distribution_api import CONSTRAINTS, _as_float_var, _scope_like, _tensor_type

_EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992


def _device_of(ref):
    if isinstance(ref, jt.Var):
        if getattr(ref, "is_cuda", False):
            return "cuda"
        if getattr(ref, "is_cpu", False):
            return "cpu"
        loc = getattr(ref, "location", None)
        if callable(loc):
            return loc()
    return None


def _to_var(val, device=None, dtype="float32"):
    dt_name = str(dtype).replace("torch.", "")
    if isinstance(val, jt.Var):
        v = val if str(val.dtype).replace("torch.", "") == dt_name else val.cast(dt_name)
        if device == "cpu" and getattr(v, "is_cuda", False) and hasattr(v, "cpu"):
            return v.cpu()
        if device == "cuda" and getattr(v, "is_cpu", False) and hasattr(v, "cuda"):
            return v.cuda()
        return v
    target = _tensor_type()
    from .frontend import tensor_frontend
    if target is not None:
        with tensor_frontend(target, device=device):
            return jt.array(val).cast(dt_name).stop_grad()
    return jt.array(val).cast(dt_name)


def _rand_on(shape, ref):
    target = _tensor_type()
    with _scope_like(target, ref):
        out = jt.rand(shape)
    dt_name = str(ref.dtype).replace("torch.", "")
    if str(out.dtype).replace("torch.", "") != dt_name:
        out = out.cast(dt_name)
    return out


def _clamp_probs(probs):
    eps = 1e-6 if str(probs.dtype).replace("torch.", "") in ("float16", "bfloat16") else 1.1920929e-7
    return jt.clamp(probs, eps, 1.0 - eps)


def _same_device_like(val, ref, dtype=None):
    dev = _device_of(ref)
    dt = ref.dtype if dtype is None else dtype
    v = _to_var(val, device=dev, dtype=dt)
    return v


def _broadcast_vars(*values):
    ref = None
    for v in values:
        if isinstance(v, jt.Var):
            ref = v
            break
    dev = _device_of(ref) if ref is not None else None
    dt = ref.dtype if ref is not None else "float32"
    dt_str = str(dt).replace("torch.", "")
    target_dtype = dt_str if ("float" in dt_str or "bfloat" in dt_str) else "float32"
    tensors = [_to_var(v, device=dev, dtype=target_dtype) for v in values]
    with _scope_like(_tensor_type(), ref):
        return jt.distributions.broadcast_all(*tensors)


def _extend_shape(sample_shape, batch_shape, event_shape=()):
    return tuple(sample_shape) + tuple(batch_shape) + tuple(event_shape)


def _sign(x):
    return jt.ternary(x > 0, 1.0, jt.ternary(x < 0, -1.0, 0.0))


def _uniform_open(shape, ref):
    eps = 1e-6 if str(ref.dtype) in ("float16", "bfloat16") else 1e-7
    u = _rand_on(shape, ref)
    return jt.clamp(u, eps, 1.0 - eps)


class Cauchy(jt.distributions.Distribution):
    arg_constraints = {"loc": CONSTRAINTS["real"], "scale": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["real"]
    has_rsample = True

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = _broadcast_vars(loc, scale)
        batch_shape = tuple(self.loc.shape)
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Cauchy, _instance)
        batch_shape = tuple(batch_shape)
        new.loc = self.loc.expand(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        super(Cauchy, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return jt.full(self.batch_shape, float("nan"), dtype=self.loc.dtype)

    @property
    def mode(self):
        return self.loc

    @property
    def variance(self):
        return jt.full(self.batch_shape, float("inf"), dtype=self.loc.dtype)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.loc)
        return self.loc + self.scale * jt.tan(math.pi * (u - 0.5))

    def log_prob(self, value):
        v = _same_device_like(value, self.loc)
        return -math.log(math.pi) - jt.log(self.scale) - jt.log1p(((v - self.loc) / self.scale) ** 2)

    def cdf(self, value):
        v = _same_device_like(value, self.loc)
        return jt.atan((v - self.loc) / self.scale) / math.pi + 0.5

    def icdf(self, value):
        v = _same_device_like(value, self.loc)
        return jt.tan(math.pi * (v - 0.5)) * self.scale + self.loc

    def entropy(self):
        return math.log(4.0 * math.pi) + jt.log(self.scale)


class Chi2(jt.distributions.Gamma):
    arg_constraints = {"df": CONSTRAINTS["positive"]}

    def __init__(self, df, validate_args=None):
        (df_v,) = _broadcast_vars(df)
        super().__init__(0.5 * df_v, _same_device_like(0.5, df_v), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Chi2, _instance)
        return super().expand(batch_shape, new)

    @property
    def df(self):
        return self.concentration * 2.0


class ContinuousBernoulli(jt.distributions.Distribution):
    arg_constraints = {"probs": CONSTRAINTS["unit_interval"], "logits": CONSTRAINTS["real"]}
    support = CONSTRAINTS["unit_interval"]
    has_rsample = True

    def __init__(self, probs=None, logits=None, lims=(0.499, 0.501), validate_args=None):
        if (probs is None) == (logits is None):
            raise ValueError("Either `probs` or `logits` must be specified, but not both.")
        self._lims = tuple(lims)
        should_validate = (
            bool(getattr(type(self), "_validate_args", True))
            if validate_args is None else bool(validate_args)
        )
        if probs is not None:
            (raw_probs,) = _broadcast_vars(probs)
            if validate_args is not None:
                invalid = ~(jt.isfinite(raw_probs) & (raw_probs >= 0.0) & (raw_probs <= 1.0))
                if bool(invalid.any().item()):
                    raise ValueError("The parameter probs has invalid values")
            self.probs = _clamp_probs(raw_probs)
            if should_validate:
                invalid = ~(jt.isfinite(self.probs) & (self.probs >= 0.0) & (self.probs <= 1.0))
                if bool(invalid.any().item()):
                    raise ValueError("Expected parameter probs to satisfy the constraint Interval(lower_bound=0.0, upper_bound=1.0)")
            self.logits = jt.log(self.probs) - jt.log1p(-self.probs)
            self._param = self.probs
        else:
            (self.logits,) = _broadcast_vars(logits)
            if should_validate:
                # PyTorch's Real constraint rejects NaN and accepts infinities.
                invalid = jt.isnan(self.logits)
                if bool(invalid.any().item()):
                    raise ValueError("Expected parameter logits to satisfy the constraint Real()")
            self.probs = _clamp_probs(jt.sigmoid(self.logits))
            self._param = self.logits
        batch_shape = tuple(self._param.shape)
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(ContinuousBernoulli, _instance)
        batch_shape = tuple(batch_shape)
        new._lims = self._lims
        new.probs = self.probs.expand(batch_shape)
        new.logits = self.logits.expand(batch_shape)
        new._param = new.probs if self._param is self.probs else new.logits
        super(ContinuousBernoulli, new).__init__(batch_shape, validate_args=False)
        return new

    def _outside_unstable_region(self):
        return jt.maximum(self.probs <= self._lims[0], self.probs > self._lims[1])

    def _cut_probs(self):
        outside = self._outside_unstable_region()
        return jt.ternary(outside, self.probs, _same_device_like(self._lims[0], self.probs))

    def _cont_bern_log_norm(self):
        cut = self._cut_probs()
        cut_below_half = jt.ternary(cut <= 0.5, cut, 1.0 - cut)
        t = jt.abs(self.probs - 0.5)
        taylor = math.log(2.0) + (4.0 / 3.0) * (t ** 2) + (104.0 / 45.0) * (t ** 4)
        exact = jt.log(jt.abs(jt.log1p(-cut_below_half) - jt.log(cut_below_half)) / (1.0 - 2.0 * cut_below_half))
        return jt.ternary(self._outside_unstable_region(), exact, taylor)

    @property
    def mean(self):
        cut = self._cut_probs()
        t = self.probs - 0.5
        taylor = 0.5 + (1.0 / 3.0) * t + (16.0 / 45.0) * (t ** 3)
        exact = cut / (2.0 * cut - 1.0) + 1.0 / (jt.log1p(-cut) - jt.log(cut))
        return jt.ternary(self._outside_unstable_region(), exact, taylor)

    @property
    def variance(self):
        cut = self._cut_probs()
        t = self.probs - 0.5
        taylor = (1.0 / 12.0) - (1.0 / 15.0) * (t ** 2)
        lg = jt.log(cut) - jt.log1p(-cut)
        exact = cut * (cut - 1.0) / ((1.0 - 2.0 * cut) ** 2) + 1.0 / (lg ** 2)
        return jt.ternary(self._outside_unstable_region(), exact, taylor)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.probs)
        cut = self._cut_probs()
        outside = self._outside_unstable_region()
        # Inverse CDF outside unstable region; linear approximation inside.
        val = jt.log1p(u * (2.0 * cut - 1.0) / (1.0 - cut)) / (jt.log(cut) - jt.log1p(-cut))
        return jt.ternary(outside, val, u)

    def log_prob(self, value):
        v = _same_device_like(value, self.probs)
        p = _clamp_probs(self.probs)
        return v * jt.log(p) + (1.0 - v) * jt.log1p(-p) + self._cont_bern_log_norm()

    def cdf(self, value):
        v = _same_device_like(value, self.probs)
        cut = self._cut_probs()
        outside = self._outside_unstable_region()
        c = ((cut ** v) * ((1.0 - cut) ** (1.0 - v)) + cut - 1.0) / (2.0 * cut - 1.0)
        unbounded = jt.ternary(outside, c, v)
        return jt.ternary(v <= 0.0, jt.zeros_like(v),
                          jt.ternary(v >= 1.0, jt.ones_like(v), unbounded))

    def entropy(self):
        log_unnorm = self.mean * self.logits + jt.log1p(-_clamp_probs(self.probs))
        return -log_unnorm - self._cont_bern_log_norm()


class FisherSnedecor(jt.distributions.Distribution):
    arg_constraints = {"df1": CONSTRAINTS["positive"], "df2": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["positive"]
    has_rsample = True

    def __init__(self, df1, df2, validate_args=None):
        self.df1, self.df2 = _broadcast_vars(df1, df2)
        self._gamma1 = jt.distributions.Gamma(0.5 * self.df1, _same_device_like(0.5, self.df1))
        self._gamma2 = jt.distributions.Gamma(0.5 * self.df2, _same_device_like(0.5, self.df2))
        super().__init__(batch_shape=tuple(self.df1.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(FisherSnedecor, _instance)
        batch_shape = tuple(batch_shape)
        new.df1 = self.df1.expand(batch_shape)
        new.df2 = self.df2.expand(batch_shape)
        new._gamma1 = self._gamma1.expand(batch_shape)
        new._gamma2 = self._gamma2.expand(batch_shape)
        super(FisherSnedecor, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        nan_v = _same_device_like(float("nan"), self.df2)
        safe = jt.maximum(self.df2 - 2.0, _same_device_like(1e-6, self.df2))
        return jt.ternary(self.df2 > 2.0, self.df2 / safe, nan_v)

    @property
    def mode(self):
        nan_v = _same_device_like(float("nan"), self.df1)
        return jt.ternary(self.df1 > 2.0, ((self.df1 - 2.0) / self.df1) * (self.df2 / (self.df2 + 2.0)), nan_v)

    @property
    def variance(self):
        nan_v = _same_device_like(float("nan"), self.df2)
        d2m2 = jt.maximum(self.df2 - 2.0, _same_device_like(1e-6, self.df2))
        d2m4 = jt.maximum(self.df2 - 4.0, _same_device_like(1e-6, self.df2))
        val = (2.0 * (self.df2 ** 2) * (self.df1 + self.df2 - 2.0)) / (self.df1 * (d2m2 ** 2) * d2m4)
        return jt.ternary(self.df2 > 4.0, val, nan_v)

    def rsample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.df1):
            x1 = self._gamma1.rsample(sample_shape)
            x2 = self._gamma2.rsample(sample_shape)
            eps = _same_device_like(1e-12, x1)
            return (self.df2 * x1) / jt.maximum(self.df1 * x2, eps)

    def log_prob(self, value):
        v = _same_device_like(value, self.df1)
        ct1 = self.df1 * 0.5
        ct2 = self.df2 * 0.5
        ct3 = self.df1 / self.df2
        t1 = jt.lgamma.apply(ct1 + ct2) - jt.lgamma.apply(ct1) - jt.lgamma.apply(ct2)
        t2 = ct1 * jt.log(ct3) + (ct1 - 1.0) * jt.log(v)
        t3 = (ct1 + ct2) * jt.log1p(ct3 * v)
        return t1 + t2 - t3


class HalfCauchy(jt.distributions.Distribution):
    arg_constraints = {"scale": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["nonnegative"]
    has_rsample = True

    def __init__(self, scale, validate_args=None):
        (self.scale,) = _broadcast_vars(scale)
        super().__init__(batch_shape=tuple(self.scale.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(HalfCauchy, _instance)
        batch_shape = tuple(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        super(HalfCauchy, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return jt.full(self.batch_shape, float("inf"), dtype=self.scale.dtype)

    @property
    def mode(self):
        return jt.zeros(self.batch_shape, dtype=self.scale.dtype)

    @property
    def variance(self):
        return jt.full(self.batch_shape, float("inf"), dtype=self.scale.dtype)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.scale)
        return self.scale * jt.tan(0.5 * math.pi * u)

    def log_prob(self, value):
        v = _same_device_like(value, self.scale)
        lp = math.log(2.0 / math.pi) - jt.log(self.scale) - jt.log1p((v / self.scale) ** 2)
        return jt.ternary(v >= 0, lp, _same_device_like(float("-inf"), self.scale))

    def cdf(self, value):
        v = _same_device_like(value, self.scale)
        return jt.ternary(v >= 0, 2.0 * jt.atan(v / self.scale) / math.pi, _same_device_like(0.0, self.scale))

    def icdf(self, prob):
        p = _same_device_like(prob, self.scale)
        return self.scale * jt.tan(0.5 * math.pi * p)

    def entropy(self):
        return math.log(2.0 * math.pi) + jt.log(self.scale)


class HalfNormal(jt.distributions.Distribution):
    arg_constraints = {"scale": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["nonnegative"]
    has_rsample = True

    def __init__(self, scale, validate_args=None):
        (self.scale,) = _broadcast_vars(scale)
        super().__init__(batch_shape=tuple(self.scale.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(HalfNormal, _instance)
        batch_shape = tuple(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        super(HalfNormal, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return self.scale * math.sqrt(2.0 / math.pi)

    @property
    def mode(self):
        return jt.zeros(self.batch_shape, dtype=self.scale.dtype)

    @property
    def variance(self):
        return (self.scale ** 2) * (1.0 - 2.0 / math.pi)

    def rsample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.scale):
            base = jt.distributions.Normal(_same_device_like(0.0, self.scale), self.scale)
            return jt.abs(base.rsample(sample_shape))

    def log_prob(self, value):
        v = _same_device_like(value, self.scale)
        lp = 0.5 * math.log(2.0 / math.pi) - jt.log(self.scale) - 0.5 * ((v / self.scale) ** 2)
        return jt.ternary(v >= 0, lp, _same_device_like(float("-inf"), self.scale))

    def cdf(self, value):
        v = _same_device_like(value, self.scale)
        return jt.ternary(v >= 0, jt.erf(v / (self.scale * math.sqrt(2.0))), _same_device_like(0.0, self.scale))

    def icdf(self, prob):
        p = _same_device_like(prob, self.scale)
        base = jt.distributions.Normal(_same_device_like(0.0, self.scale), self.scale)
        return base.icdf(0.5 + 0.5 * p)

    def entropy(self):
        return 0.5 * math.log(0.5 * math.pi) + jt.log(self.scale) + 0.5


class InverseGamma(jt.distributions.Distribution):
    arg_constraints = {"concentration": CONSTRAINTS["positive"], "rate": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["positive"]
    has_rsample = True

    def __init__(self, concentration, rate, validate_args=None):
        self.concentration, self.rate = _broadcast_vars(concentration, rate)
        self._gamma = jt.distributions.Gamma(self.concentration, self.rate)
        super().__init__(batch_shape=tuple(self.concentration.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(InverseGamma, _instance)
        batch_shape = tuple(batch_shape)
        new.concentration = self.concentration.expand(batch_shape)
        new.rate = self.rate.expand(batch_shape)
        new._gamma = self._gamma.expand(batch_shape)
        super(InverseGamma, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        inf_v = _same_device_like(float("inf"), self.concentration)
        denom = jt.maximum(self.concentration - 1.0, _same_device_like(1e-6, self.concentration))
        return jt.ternary(self.concentration > 1.0, self.rate / denom, inf_v)

    @property
    def mode(self):
        return self.rate / (self.concentration + 1.0)

    @property
    def variance(self):
        inf_v = _same_device_like(float("inf"), self.concentration)
        c1 = jt.maximum(self.concentration - 1.0, _same_device_like(1e-6, self.concentration))
        c2 = jt.maximum(self.concentration - 2.0, _same_device_like(1e-6, self.concentration))
        return jt.ternary(self.concentration > 2.0, (self.rate ** 2) / ((c1 ** 2) * c2), inf_v)

    def rsample(self, sample_shape=()):
        with _scope_like(_tensor_type(), self.concentration):
            g = self._gamma.rsample(sample_shape)
            return 1.0 / jt.maximum(g, _same_device_like(1e-12, g))

    def log_prob(self, value):
        v = _same_device_like(value, self.concentration)
        return (self.concentration * jt.log(self.rate)
                - jt.lgamma.apply(self.concentration)
                - (self.concentration + 1.0) * jt.log(v)
                - self.rate / v)

    def entropy(self):
        return (self.concentration + jt.log(self.rate)
                + jt.lgamma.apply(self.concentration)
                - (1.0 + self.concentration) * jt.digamma.apply(self.concentration))


class Kumaraswamy(jt.distributions.Distribution):
    arg_constraints = {
        "concentration1": CONSTRAINTS["positive"],
        "concentration0": CONSTRAINTS["positive"],
    }
    support = CONSTRAINTS["unit_interval"]
    has_rsample = True

    def __init__(self, concentration1, concentration0, validate_args=None):
        self.concentration1, self.concentration0 = _broadcast_vars(concentration1, concentration0)
        super().__init__(batch_shape=tuple(self.concentration1.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Kumaraswamy, _instance)
        batch_shape = tuple(batch_shape)
        new.concentration1 = self.concentration1.expand(batch_shape)
        new.concentration0 = self.concentration0.expand(batch_shape)
        super(Kumaraswamy, new).__init__(batch_shape, validate_args=False)
        return new

    def _moment(self, n):
        a, b = self.concentration1, self.concentration0
        return b * jt.exp(jt.lgamma.apply(1.0 + n / a) + jt.lgamma.apply(b) - jt.lgamma.apply(1.0 + b + n / a))

    @property
    def mean(self):
        return self._moment(1.0)

    @property
    def variance(self):
        return self._moment(2.0) - (self.mean ** 2)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = _uniform_open(shape, self.concentration1)
        return (1.0 - (1.0 - u) ** (1.0 / self.concentration0)) ** (1.0 / self.concentration1)

    def log_prob(self, value):
        v = _same_device_like(value, self.concentration1)
        a, b = self.concentration1, self.concentration0
        return jt.log(a) + jt.log(b) + (a - 1.0) * jt.log(v) + (b - 1.0) * jt.log1p(-(v ** a))

    def cdf(self, value):
        v = _same_device_like(value, self.concentration1)
        return 1.0 - (1.0 - v ** self.concentration1) ** self.concentration0

    def icdf(self, prob):
        p = _same_device_like(prob, self.concentration1)
        return (1.0 - (1.0 - p) ** (1.0 / self.concentration0)) ** (1.0 / self.concentration1)

    def entropy(self):
        a, b = self.concentration1, self.concentration0
        t1 = 1.0 - 1.0 / b
        t2 = (1.0 - 1.0 / a) * (jt.digamma.apply(b + 1.0) + _EULER_GAMMA)
        return t1 + t2 - jt.log(a * b)


class Laplace(jt.distributions.Distribution):
    arg_constraints = {"loc": CONSTRAINTS["real"], "scale": CONSTRAINTS["positive"]}
    support = CONSTRAINTS["real"]
    has_rsample = True

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = _broadcast_vars(loc, scale)
        super().__init__(batch_shape=tuple(self.loc.shape), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Laplace, _instance)
        batch_shape = tuple(batch_shape)
        new.loc = self.loc.expand(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        super(Laplace, new).__init__(batch_shape, validate_args=False)
        return new

    @property
    def mean(self):
        return self.loc

    @property
    def mode(self):
        return self.loc

    @property
    def variance(self):
        return 2.0 * (self.scale ** 2)

    @property
    def stddev(self):
        return math.sqrt(2.0) * self.scale

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        u = 2.0 * _uniform_open(shape, self.loc) - 1.0
        return self.loc - self.scale * _sign(u) * jt.log1p(-jt.abs(u))

    def log_prob(self, value):
        v = _same_device_like(value, self.loc)
        return -jt.log(2.0 * self.scale) - jt.abs(v - self.loc) / self.scale

    def cdf(self, value):
        v = _same_device_like(value, self.loc)
        diff = v - self.loc
        return 0.5 - 0.5 * _sign(diff) * jt.expm1(-jt.abs(diff) / self.scale)

    def icdf(self, value):
        v = _same_device_like(value, self.loc)
        term = v - 0.5
        return self.loc - self.scale * _sign(term) * jt.log1p(-2.0 * jt.abs(term))

    def entropy(self):
        return 1.0 + jt.log(2.0 * self.scale)

def _mvlgamma(a, p):
    total = 0.25 * p * (p - 1) * math.log(math.pi)
    for j in range(1, p + 1):
        total = total + jt.lgamma.apply(a + 0.5 * (1 - j))
    return total


class LKJCholesky(jt.distributions.Distribution):
    """LKJ distribution over Cholesky factors of correlation matrices."""

    has_rsample = False
    support = CONSTRAINTS["corr_cholesky"]
    arg_constraints = {"concentration": CONSTRAINTS["positive"]}

    def __init__(self, dim, concentration=1.0, validate_args=None):
        if int(dim) < 2:
            raise ValueError("Expected dim to be an integer greater than or equal to 2, got %r" % (dim,))
        self._frontend_type = _tensor_type()
        self.dim = int(dim)
        ref = concentration if isinstance(concentration, jt.Var) else None
        with _scope_like(self._frontend_type, ref):
            self.concentration = _as_float_var(concentration, ref)
            batch_shape = tuple(int(s) for s in self.concentration.shape)
        super().__init__(batch_shape=batch_shape, event_shape=(self.dim, self.dim),
                         validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        target_shape = tuple(int(s) for s in batch_shape)
        with _scope_like(self._frontend_type, self.concentration):
            return type(self)(self.dim, self.concentration.broadcast(target_shape),
                              validate_args=False)

    def _sample_impl(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        with _scope_like(self._frontend_type, self.concentration):
            # Row zero is fixed. The first active row starts at offset zero.
            offset = jt.maximum(jt.arange(self.dim, dtype=self.concentration.dtype) - 1, 0)
            marginal = self.concentration.unsqueeze(-1) + 0.5 * (self.dim - 2)
            beta = jt.distributions.Beta(offset + 0.5, marginal - 0.5 * offset)
            y = beta.rsample(sample_shape).cast(self.concentration.dtype).unsqueeze(-1)
            u_normal = jt.randn(shape, dtype=self.concentration.dtype)
            rows = jt.arange(self.dim).unsqueeze(1)
            cols = jt.arange(self.dim).unsqueeze(0)
            tril_mask = (rows > cols).cast(u_normal.dtype)
            u_normal = u_normal * tril_mask
            norm = jt.sqrt(jt.maximum((u_normal * u_normal).sum(dim=-1, keepdims=True), 1e-12))
            u_hypersphere = (u_normal / norm) * tril_mask
            w = jt.sqrt(jt.maximum(y, 0.0)) * u_hypersphere
            diag_elems = jt.sqrt(jt.maximum(1.0 - (w * w).sum(dim=-1), 1e-12))
            eye = (rows == cols).cast(w.dtype)
            w = w + diag_elems.unsqueeze(-1) * eye
            return w

    def log_prob(self, value):
        with _scope_like(self._frontend_type, self.concentration):
            v = _as_float_var(value, self.concentration)
            idx = jt.arange(1, self.dim)
            diag_elems = v[..., idx, idx]
            order = jt.arange(2, self.dim + 1, dtype=self.concentration.dtype)
            order = 2.0 * (self.concentration - 1.0).unsqueeze(-1) + self.dim - order
            unnormalized_log_pdf = (order * jt.log(diag_elems)).sum(dim=-1)
            dm1 = self.dim - 1
            alpha = self.concentration + 0.5 * dm1
            denominator = jt.lgamma.apply(alpha) * dm1
            numerator = _mvlgamma(alpha - 0.5, dm1)
            pi_constant = 0.5 * dm1 * math.log(math.pi)
            normalize_term = pi_constant + numerator - denominator
            return unnormalized_log_pdf - normalize_term


EXTRA_DISTRIBUTIONS = (
    ("Cauchy", "cauchy", Cauchy),
    ("Chi2", "chi2", Chi2),
    ("ContinuousBernoulli", "continuous_bernoulli", ContinuousBernoulli),
    ("FisherSnedecor", "fishersnedecor", FisherSnedecor),
    ("HalfCauchy", "half_cauchy", HalfCauchy),
    ("HalfNormal", "half_normal", HalfNormal),
    ("InverseGamma", "inverse_gamma", InverseGamma),
    ("Kumaraswamy", "kumaraswamy", Kumaraswamy),
    ("Laplace", "laplace", Laplace),
)
