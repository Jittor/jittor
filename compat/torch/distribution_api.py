"""Stable sampling fallback types; native distribution mathematics stays native."""
from contextlib import nullcontext
from functools import wraps
from types import MappingProxyType
from typing import Any, ContextManager, cast
import jittor as jt
from jittor.distributions._constraints import constraints, _Constraint
from .context import get_install_context
from .frontend import tensor_frontend


def _native_distribution_call(name, arguments):
    context = get_install_context(jt)
    implementation = context.state["distribution_functions"][name]
    with tensor_frontend(context.state["Var"]):
        return implementation(*arguments)


def kl_divergence(cur_dist, old_dist): return _native_distribution_call("kl_divergence", (cur_dist, old_dist))
def broadcast_all(*values):
    from numbers import Number as _Number
    from jittor.distributions._utils import _check_runtime_broadcast_shapes
    ctx = get_install_context(jt)
    target = ctx.target_namespace
    is_tlike = lambda v: isinstance(v, jt.Var) or hasattr(v, "__torch_function__")
    if not all(is_tlike(v) or isinstance(v, _Number) for v in values):
        raise ValueError(
            "Input arguments must all be instances of Number, "
            "torch.Tensor or objects implementing __torch_function__."
        )
    if not values:
        return ()
    if not all(is_tlike(v) for v in values):
        first = next((v for v in values if isinstance(v, jt.Var)), None)
        opts = {"dtype": first.dtype, "device": first.device} if first is not None else {"dtype": target.get_default_dtype()}
        values = tuple(v if is_tlike(v) else target.tensor(v, **opts) for v in values)
    _check_runtime_broadcast_shapes([v for v in values if isinstance(v, jt.Var)])
    return target.broadcast_tensors(*values)


def simple_presum(x): return _native_distribution_call("simple_presum", (x,))


DISTRIBUTION_FUNCTIONS = MappingProxyType({
    "kl_divergence": kl_divergence,
    "broadcast_all": broadcast_all,
    "simple_presum": simple_presum,
})

def _tensor_type():
    context = get_install_context(jt, required=False)
    return None if context is None else context.target_namespace.Var

def _sampling_scope(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        target = getattr(self, "_frontend_type", None)
        ref = next((getattr(self, k, None) for k in ("probs", "logits", "total_count", "loc", "scale", "df", "temperature")
                    if isinstance(getattr(self, k, None), jt.Var)), None)
        scope: ContextManager[Any] = tensor_frontend(target, like=ref) if target is not None else nullcontext()
        with scope:
            return function(self, *args, **kwargs)
    return call

def unsupported_register_kl(*args, **kwargs):
    raise NotImplementedError("this distribution backend has no KL registration support")


CONSTRAINTS = MappingProxyType({
    name: getattr(constraints, name) for name in dir(type(constraints))
    if isinstance(getattr(constraints, name), _Constraint)
})


def _constant_like(x, value):
    # Native scalar factories may round through float32 and create trainable leaves.
    target = get_install_context(jt).target_namespace
    return target.tensor(value, dtype=x.dtype, device=x.device)


def _with_event_dim(constraint, event_dim):
    extra = event_dim - constraint.event_dim
    return constraints.independent(constraint, extra) if extra else constraint


class Gumbel(jt.distributions.Distribution):
    has_rsample = True

    def __init__(self, loc, scale, validate_args=None):
        self._frontend_type = _tensor_type()
        self.loc = loc
        self.scale = scale
        super().__init__(batch_shape=self._batch_shape(loc, scale), event_shape=(),
                         validate_args=validate_args)

    @property
    def mode(self):
        return self.loc

    @property
    def mean(self):
        return self.loc + self.scale * 0.5772156649015329
    @staticmethod
    def _batch_shape(*params):
        shapes = []
        for p in params:
            if hasattr(p, "shape"):
                shapes.append(tuple(int(s) for s in p.shape))
            else:
                shapes.append(())
        out = ()
        for shape in shapes:
            res = []
            for i in range(1, max(len(out), len(shape)) + 1):
                a = out[-i] if i <= len(out) else 1
                b = shape[-i] if i <= len(shape) else 1
                res.append(b if a == 1 else a if b == 1 or a == b else max(a, b))
            out = tuple(reversed(res))
        return out
    @staticmethod
    def _sample_shape(sample_shape, batch_shape=()):
        if sample_shape is None:
            sample_shape = ()
        elif isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        else:
            sample_shape = tuple(int(s) for s in sample_shape)
        return sample_shape + tuple(batch_shape)
    @_sampling_scope
    def rsample(self, sample_shape=None):
        from jittor._core.var import device_scope_like
        ref = (self.loc if isinstance(self.loc, jt.Var)
               else self.scale if isinstance(self.scale, jt.Var) else None)
        dev_scope = device_scope_like(ref, prefer_reference=True) if ref is not None else nullcontext()
        with dev_scope:
            u = cast(Any, jt.random(self._sample_shape(sample_shape, self.batch_shape)))
            eps = 1e-6
            u = jt.clamp(u, eps, 1.0 - eps)
            loc = self.loc if isinstance(self.loc, jt.Var) else jt.array(self.loc)
            scale = self.scale if isinstance(self.scale, jt.Var) else jt.array(self.scale)
            return cast(Any, loc - cast(Any, scale) * cast(Any, jt.log(-cast(Any, jt.log(u)))))
    @_sampling_scope
    def sample(self, sample_shape=None):
        return self.rsample(sample_shape).stop_grad()


class Transform:
    """Minimal torch.distributions.transforms.Transform base class."""
    bijective = False
    domain = CONSTRAINTS["real"]
    codomain = CONSTRAINTS["real"]

    def __init__(self, cache_size=0):
        self._cache_size = cache_size

    @property
    def event_dim(self):
        if self.domain.event_dim != self.codomain.event_dim:
            raise ValueError("Please use domain.event_dim or codomain.event_dim")
        return self.domain.event_dim

    @property
    def sign(self):
        raise NotImplementedError

    def __call__(self, x):
        with _scope_like(_tensor_type(), x):
            return self._call(x)

    def _call(self, x):
        raise NotImplementedError

    def _inverse(self, y):
        raise NotImplementedError

    def log_abs_det_jacobian(self, x, y): raise NotImplementedError
    def forward_shape(self, shape): return tuple(shape)
    def inverse_shape(self, shape): return tuple(shape)
    @property
    def inv(self): return _InverseTransform(self)


def _broadcast_shapes(*shapes):
    out = ()
    for s in shapes:
        res = []
        for i in range(1, max(len(out), len(s)) + 1):
            d1 = out[-i] if i <= len(out) else 1
            d2 = s[-i] if i <= len(s) else 1
            if d1 == d2 or d2 == 1:
                res.append(d1)
            elif d1 == 1:
                res.append(d2)
            else:
                raise RuntimeError(f"Shapes {shapes} cannot be broadcast")
        out = tuple(reversed(res))
    return out


def _broadcast_var(v, shape):
    cur = tuple(int(d) for d in v.shape)
    if cur == shape:
        return v
    if not shape:
        return v.reshape(())
    if not cur:
        v = v.reshape((1,) * len(shape))
    return v.broadcast(shape)


def _sum_rightmost(value, dim):
    for _ in range(max(0, int(dim))):
        value = value.sum(-1)
    return value


def _transform_event_dims(transform):
    return transform.domain.event_dim, transform.codomain.event_dim


class _InverseTransform(Transform):
    def __init__(self, transform):
        super().__init__(cache_size=getattr(transform, "_cache_size", 0))
        self._inv = transform
        self.bijective = transform.bijective
        self.domain = transform.codomain
        self.codomain = transform.domain

    @property
    def sign(self):
        return self._inv.sign

    def _call(self, x):
        return self._inv._inverse(x)

    def _inverse(self, y):
        return self._inv._call(y)

    def log_abs_det_jacobian(self, x, y): return -self._inv.log_abs_det_jacobian(y, x)
    def forward_shape(self, shape): return self._inv.inverse_shape(shape)
    def inverse_shape(self, shape): return self._inv.forward_shape(shape)
    @property
    def inv(self): return self._inv


class AffineTransform(Transform):
    """Affine bijection y = loc + scale * x."""
    bijective = True

    def __init__(self, loc, scale, event_dim=0, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.loc = loc
        self.scale = scale
        self.domain = self.codomain = _with_event_dim(constraints.real, int(event_dim))

    @property
    def sign(self):
        if isinstance(self.scale, jt.Var):
            return self.scale.sign()
        return 1 if self.scale >= 0 else -1

    def _call(self, x):
        return self.loc + self.scale * x

    def _inverse(self, y): return (y - self.loc) / self.scale
    def _param_shape(self):
        s1 = tuple(int(d) for d in self.loc.shape) if isinstance(self.loc, jt.Var) else ()
        s2 = tuple(int(d) for d in self.scale.shape) if isinstance(self.scale, jt.Var) else ()
        return _broadcast_shapes(s1, s2)
    def forward_shape(self, shape): return _broadcast_shapes(tuple(shape), self._param_shape())
    def inverse_shape(self, shape): return _broadcast_shapes(tuple(shape), self._param_shape())
    def log_abs_det_jacobian(self, x, y):
        with _scope_like(_tensor_type(), x):
            scale = self.scale if isinstance(self.scale, jt.Var) else _constant_like(x, self.scale)
            shape = _broadcast_shapes(tuple(int(d) for d in x.shape), tuple(int(d) for d in scale.shape))
            result = _broadcast_var(jt.log(jt.abs(scale)), shape)
            return _sum_rightmost(result, self.event_dim)


class ComposeTransform(Transform):
    """Composition of a sequence of transforms."""

    def __init__(self, parts, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.parts = list(parts)
        self.bijective = all(getattr(p, "bijective", False) for p in self.parts)

    @property
    def _in_event_dim(self):
        ed = 0
        for part in reversed(self.parts):
            in_d, out_d = _transform_event_dims(part)
            ed = in_d + max(ed - out_d, 0)
        return ed

    @property
    def _out_event_dim(self):
        ed = 0
        for part in self.parts:
            in_d, out_d = _transform_event_dims(part)
            ed = out_d + max(ed - in_d, 0)
        return ed

    @property
    def domain(self):
        if not self.parts:
            return constraints.real
        return _with_event_dim(self.parts[0].domain, self._in_event_dim)

    @property
    def codomain(self):
        if not self.parts:
            return constraints.real
        return _with_event_dim(self.parts[-1].codomain, self._out_event_dim)

    @property
    def sign(self):
        result = 1
        for part in self.parts:
            result = result * part.sign
        return result

    def _call(self, x):
        for part in self.parts:
            x = part(x)
        return x

    def _inverse(self, y):
        for part in reversed(self.parts):
            y = part._inverse(y)
        return y
    def forward_shape(self, shape):
        for part in self.parts: shape = part.forward_shape(shape)
        return tuple(shape)
    def inverse_shape(self, shape):
        for part in reversed(self.parts): shape = part.inverse_shape(shape)
        return tuple(shape)
    def log_abs_det_jacobian(self, x, y):
        if not self.parts:
            with _scope_like(_tensor_type(), x):
                return jt.zeros_like(x).stop_grad()
        total = None
        cur = x
        ed = self._in_event_dim
        for part in self.parts:
            nxt = part(cur)
            in_d, out_d = _transform_event_dims(part)
            term = part.log_abs_det_jacobian(cur, nxt)
            base_shape = tuple(int(d) for d in cur.shape[: cur.ndim - in_d]) if in_d > 0 else tuple(int(d) for d in cur.shape)
            term = _broadcast_var(term, _broadcast_shapes(tuple(int(d) for d in term.shape), base_shape))
            term = _sum_rightmost(term, ed - in_d)
            total = term if total is None else total + term
            ed = out_d + (ed - in_d)
            cur = nxt
        return total


class TransformedDistribution:
    """Distribution obtained by applying one or more transforms to a base distribution."""

    def __init__(self, base_distribution, transforms, validate_args=None):
        if isinstance(transforms, Transform):
            transforms = [transforms]
        if not isinstance(transforms, list) or not all(isinstance(t, Transform) for t in transforms):
            raise ValueError("transforms must be a Transform or a list of Transforms")
        self.transforms = transforms
        chain = ComposeTransform(transforms)
        shape = tuple(base_distribution.batch_shape) + tuple(base_distribution.event_shape)
        base_dim = len(base_distribution.event_shape)
        in_dim, out_dim = _transform_event_dims(chain)
        if len(shape) < in_dim:
            raise ValueError(f"base_distribution shape {shape} has fewer dims than transform event_dim={in_dim}")
        output = chain.forward_shape(shape)
        expanded = chain.inverse_shape(output)
        if expanded != shape:
            base_distribution = base_distribution.expand(expanded[:len(expanded) - base_dim])
        if in_dim > base_dim:
            base_distribution = self._distributions.Independent(base_distribution, in_dim - base_dim)
        self.base_dist = base_distribution
        split = len(output) - (out_dim + max(0, base_dim - in_dim))
        super().__init__(output[:split], output[split:], validate_args=validate_args)

    @property
    def has_rsample(self):
        return self.base_dist.has_rsample

    @property
    def support(self):
        if not self.transforms:
            return self.base_dist.support
        return _with_event_dim(self.transforms[-1].codomain, len(self.event_shape))

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(TransformedDistribution, _instance)
        shape = tuple(batch_shape) + self.event_shape
        for transform in reversed(self.transforms):
            shape = transform.inverse_shape(shape)
        new.base_dist = self.base_dist.expand(shape[:len(shape) - len(self.base_dist.event_shape)])
        new.transforms = self.transforms
        super(TransformedDistribution, new).__init__(batch_shape, self.event_shape, self._validate_args)
        return new

    def _forward(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x

    def sample(self, sample_shape=()):
        with jt.no_grad():
            return self._forward(self.base_dist.sample(sample_shape))

    def rsample(self, sample_shape=()):
        return self._forward(self.base_dist.rsample(sample_shape))

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        event_dim = len(self.event_shape)
        log_prob = 0
        for transform in reversed(self.transforms):
            x = transform.inv(value)
            in_dim, out_dim = _transform_event_dims(transform)
            jacobian = transform.log_abs_det_jacobian(x, value)
            log_prob = log_prob - _sum_rightmost(jacobian, event_dim - out_dim)
            event_dim += in_dim - out_dim
            value = x
        return log_prob + self.base_dist.log_prob(value)

    def _monotonize_cdf(self, value):
        sign = ComposeTransform(self.transforms).sign
        if isinstance(sign, int) and sign == 1:
            return value
        return sign * (value - 0.5) + 0.5

    def cdf(self, value):
        for transform in reversed(self.transforms):
            value = transform.inv(value)
        if self._validate_args:
            self.base_dist._validate_sample(value)
        return self._monotonize_cdf(self.base_dist.cdf(value))

    def icdf(self, value):
        return self._forward(self.base_dist.icdf(self._monotonize_cdf(value)))


class RelaxedDistribution:
    """Expose the parameters of the continuous base law without discrete moments."""
    has_rsample = True

    @property
    def temperature(self):
        return self.base_dist.temperature

    @property
    def probs(self):
        return self.base_dist.probs

    @property
    def logits(self):
        return self.base_dist.logits


class RelaxedBernoulli(RelaxedDistribution):
    """Sigmoid transform of a logit-relaxed Bernoulli variable."""
    arg_constraints = {"probs": constraints.unit_interval, "logits": constraints.real}
    support = constraints.unit_interval

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        if probs is not None and logits is not None:
            raise ValueError("Either `probs` or `logits` must be specified, but not both.")
        d = self._distributions
        base = d.LogitRelaxedBernoulli(temperature, probs, logits)
        super().__init__(base, d.SigmoidTransform(), validate_args=validate_args)


class RelaxedOneHotCategorical(RelaxedDistribution):
    """Exponential transform of a log-relaxed categorical variable."""
    arg_constraints = {"probs": constraints.simplex, "logits": constraints.real_vector}
    support = constraints.simplex

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        d = self._distributions
        base = d.ExpRelaxedCategorical(temperature, probs, logits, validate_args=validate_args)
        super().__init__(base, d.ExpTransform(), validate_args=validate_args)


class StudentT(jt.distributions.Distribution):
    """Student's t-distribution over native Jittor tensor arithmetic."""
    has_rsample = True

    def __init__(self, df, loc=0.0, scale=1.0, validate_args=None):
        from jittor._core.dtypes import dtype_name as _dn
        from jittor._core.var import device_scope_like
        self._frontend_type = _tensor_type()
        t_args = [t for t in (df, loc, scale) if isinstance(t, jt.Var)]
        ref = t_args[0] if t_args else None
        df_dt = _dn(df.dtype) if isinstance(df, jt.Var) else None
        samp_dt = df_dt if df_dt in ("float64", "float32", "bfloat16", "float16") else "float32"
        ctx = (tensor_frontend(self._frontend_type, device=ref.device)
               if (ref is not None and self._frontend_type is not None)
               else (device_scope_like(ref, prefer_reference=True) if ref is not None else nullcontext()))
        with ctx:
            df_v = (df.cast(samp_dt) if _dn(df.dtype) != samp_dt else df) if isinstance(df, jt.Var) else jt.array(df, dtype=samp_dt)
            loc_v = loc if isinstance(loc, jt.Var) else jt.array(loc, dtype=samp_dt)
            scale_v = scale if isinstance(scale, jt.Var) else jt.array(scale, dtype=samp_dt)
            bs = Gumbel._batch_shape(df_v, loc_v, scale_v)
            self.df, self.loc, self.scale = _broadcast_var(df_v, bs), _broadcast_var(loc_v, bs), _broadcast_var(scale_v, bs)
        self._sample_dtype = samp_dt
        super().__init__(batch_shape=bs, event_shape=(), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        bs = tuple(int(s) for s in batch_shape)
        cur = tuple(self.batch_shape)
        if len(bs) < len(cur) or any(c != 1 and c != t for c, t in zip(cur, bs[len(bs) - len(cur):])):
            raise ValueError(f"Cannot expand StudentT batch_shape {cur} to {bs}")
        new = self._get_checked_instance(StudentT, _instance)
        new._frontend_type, new._sample_dtype = self._frontend_type, self._sample_dtype
        new.df, new.loc, new.scale = _broadcast_var(self.df, bs), _broadcast_var(self.loc, bs), _broadcast_var(self.scale, bs)
        jt.distributions.Distribution.__init__(new, batch_shape=bs, event_shape=(), validate_args=False)
        return new

    @property
    def mode(self): return self.loc
    @property
    def mean(self):
        with _scope_like(self._frontend_type, self.df): return jt.where(self.df > 1.0, self.loc, jt.full_like(self.loc, float("nan")))
    @property
    def variance(self):
        with _scope_like(self._frontend_type, self.df):
            denom = jt.where(self.df > 2.0, self.df - 2.0, jt.ones_like(self.df))
            var = jt.where(self.df > 2.0, self.scale * self.scale * self.df / denom, jt.full_like(self.df, float("inf")))
            return jt.where(self.df > 1.0, var, jt.full_like(self.df, float("nan")))
    @property
    def stddev(self):
        with _scope_like(self._frontend_type, self.df): return self.variance.sqrt()

    @_sampling_scope
    def log_prob(self, value):
        import math
        v = value if isinstance(value, jt.Var) else jt.array(value).float32()
        y = (v - self.loc) / self.scale
        z = (self.scale.log() + 0.5 * self.df.log() + 0.5 * math.log(math.pi)
             + jt.lgamma.apply(0.5 * self.df) - jt.lgamma.apply(0.5 * (self.df + 1.0)))
        return -0.5 * (self.df + 1.0) * jt.log1p((y * y) / self.df) - z

    @_sampling_scope
    def rsample(self, sample_shape=()):
        from jittor.contrib.math_util.gamma import sample_gamma
        from jittor._core.dtypes import dtype_name as _dn
        from jittor._core.var import device_scope_like
        shape = Gumbel._sample_shape(sample_shape, self.batch_shape)
        dt = getattr(self, "_sample_dtype", _dn(self.df.dtype))
        work_dt = "float32" if dt in ("float16", "bfloat16") else dt
        target = getattr(self, "_frontend_type", None)
        ctx = (tensor_frontend(target, device=self.df.device)
               if target is not None else device_scope_like(self.df, prefer_reference=True))
        with ctx:
            df_w = self.df.cast(work_dt) if _dn(self.df.dtype) != work_dt else self.df
            normal = jt.randn(shape, dtype=work_dt)
            half_df = 0.5 * df_w
            std_t = normal * jt.rsqrt(sample_gamma(half_df, shape, dtype=work_dt) / half_df)
            if work_dt != dt:
                std_t = std_t.cast(dt)
            return self.loc + self.scale * std_t

    @_sampling_scope
    def sample(self, sample_shape=()):
        return self.rsample(sample_shape).stop_grad()


class NegativeBinomial(jt.distributions.Distribution):
    """Negative binomial distribution over native Jittor tensor arithmetic."""
    has_rsample = False

    def __init__(self, total_count, probs=None, logits=None, validate_args=None):
        self._frontend_type = _tensor_type()
        if (probs is None) == (logits is None):
            raise ValueError("Either `probs` or `logits` must be specified, but not both.")
        ref = next((v for v in (probs, logits, total_count) if isinstance(v, jt.Var)), None)
        with _scope_like(self._frontend_type, ref):
            from jittor.distributions._utils import _clamp_probs
            if logits is None:
                self.total_count, self.probs = _broadcast_vars(total_count, probs)
                if str(self.total_count.dtype) != str(self.probs.dtype):
                    self.total_count = self.total_count.cast(self.probs.dtype)
                p_c = _clamp_probs(self.probs)
                self.logits = jt.log(p_c) - jt.log1p(-p_c)
            else:
                self.total_count, self.logits = _broadcast_vars(total_count, logits)
                if str(self.total_count.dtype) != str(self.logits.dtype):
                    self.total_count = self.total_count.cast(self.logits.dtype)
                self.probs = jt.sigmoid(self.logits)
            bs = tuple(int(s) for s in self.logits.shape)
        super().__init__(batch_shape=bs, event_shape=(), validate_args=validate_args)

    @property
    def mode(self):
        with _scope_like(self._frontend_type, self.logits): return jt.floor(jt.clamp(self.total_count - 1.0, min_v=0.0) * jt.exp(self.logits))
    @property
    def mean(self):
        with _scope_like(self._frontend_type, self.logits): return self.total_count * jt.exp(self.logits)
    @property
    def variance(self):
        with _scope_like(self._frontend_type, self.logits): return self.mean / jt.sigmoid(-self.logits)

    @_sampling_scope
    def log_prob(self, value):
        v = _as_float_var(value, self.logits)
        log_unnorm = self.total_count * jt.nn.log_sigmoid(-self.logits) + v * jt.nn.log_sigmoid(self.logits)
        tc_plus_v = self.total_count + v
        log_norm = jt.lgamma.apply(tc_plus_v) - jt.lgamma.apply(1.0 + v) - jt.lgamma.apply(self.total_count)
        return log_unnorm + jt.where(tc_plus_v == 0.0, jt.zeros_like(log_norm), log_norm)

    @_sampling_scope
    def sample(self, sample_shape=()):
        target_dtype = self.logits.dtype
        rate = jt.exp(-self.logits)
        gamma = jt.distributions.Gamma(self.total_count, rate)
        gamma_sample = gamma.sample(sample_shape)
        if gamma_sample.dtype != target_dtype:
            gamma_sample = gamma_sample.cast(target_dtype)
        out = jt.distributions.Poisson(gamma_sample).sample().stop_grad()
        if out.dtype != target_dtype:
            out = out.cast(target_dtype)
        return out

def _scope_like(target, reference):
    return nullcontext() if target is None else tensor_frontend(target, like=reference)

def _as_float_var(value, reference=None):
    if isinstance(value, jt.Var):
        if str(value.dtype).replace("torch.", "") in ("float32", "float64", "float16", "bfloat16"):
            return value
        return value.float32()
    dtype = str(reference.dtype).replace("torch.", "") if isinstance(reference, jt.Var) else "float32"
    if dtype not in ("float32", "float64", "float16", "bfloat16"):
        dtype = "float32"
    return jt.array(value).cast(dtype)

def _broadcast_vars(*values):
    ref = next((v for v in values if isinstance(v, jt.Var)), None)
    tensors = [_as_float_var(v, ref) for v in values]
    out_shape = ()
    for tensor in tensors:
        shape = tuple(int(s) for s in tensor.shape)
        merged = []
        for i in range(1, max(len(out_shape), len(shape)) + 1):
            a = out_shape[-i] if i <= len(out_shape) else 1
            b = shape[-i] if i <= len(shape) else 1
            if a != b and a != 1 and b != 1:
                raise ValueError("Incompatible shapes for broadcast: %s vs %s" % (out_shape, shape))
            merged.append(b if a == 1 else a)
        out_shape = tuple(reversed(merged))
    if not out_shape:
        return tuple(tensors)
    return tuple(t.broadcast(out_shape) if tuple(int(s) for s in t.shape) != out_shape else t
                 for t in tensors)


class Binomial(jt.distributions.Distribution):
    """Binomial distribution over native Jittor tensor arithmetic."""

    has_rsample = False
    arg_constraints = {
        "total_count": CONSTRAINTS["nonnegative_integer"],
        "probs": CONSTRAINTS["unit_interval"],
        "logits": CONSTRAINTS["real"],
    }

    def __init__(self, total_count=1, probs=None, logits=None, validate_args=None):
        if (probs is None) == (logits is None):
            raise ValueError("Either `probs` or `logits` must be specified, but not both.")
        self._frontend_type = _tensor_type()
        ref = next((v for v in (probs, logits, total_count) if isinstance(v, jt.Var)), None)
        with _scope_like(self._frontend_type, ref):
            if probs is not None:
                total_v, probs_v = _broadcast_vars(total_count, probs)
                self.total_count = total_v
                self.probs = probs_v
                from jittor.distributions._utils import _clamp_probs
                clamped = _clamp_probs(probs_v)
                self.logits = jt.log(clamped) - jt.log1p(-clamped)
            else:
                total_v, logits_v = _broadcast_vars(total_count, logits)
                self.total_count = total_v
                self.logits = logits_v
                self.probs = jt.sigmoid(logits_v)
            self._param = self.probs if probs is not None else self.logits
            batch_shape = tuple(int(s) for s in self._param.shape)
        super().__init__(batch_shape=batch_shape, event_shape=(), validate_args=validate_args)

    @property
    def param_shape(self): return self._param.shape
    @property
    def mean(self):
        with _scope_like(self._frontend_type, self._param): return self.total_count * self.probs
    @property
    def mode(self):
        with _scope_like(self._frontend_type, self._param):
            return jt.minimum(jt.floor((self.total_count + 1.0) * self.probs), self.total_count)
    @property
    def variance(self):
        with _scope_like(self._frontend_type, self._param): return self.total_count * self.probs * (1.0 - self.probs)
    @property
    def stddev(self):
        with _scope_like(self._frontend_type, self._param): return self.variance.sqrt()

    def expand(self, batch_shape, _instance=None):
        target_shape = tuple(int(s) for s in batch_shape)
        with _scope_like(self._frontend_type, self._param):
            tc = self.total_count.broadcast(target_shape)
            if self._param is self.probs:
                return type(self)(total_count=tc, probs=self.probs.broadcast(target_shape),
                                  validate_args=False)
            return type(self)(total_count=tc, logits=self.logits.broadcast(target_shape),
                              validate_args=False)

    def _sample_impl(self, sample_shape=()):
        import numpy as np
        shape = self._extended_shape(sample_shape)
        with _scope_like(self._frontend_type, self._param):
            max_n = int(self.total_count.max().item()) if self.total_count.numel() > 0 else 0
            if max_n == 0:
                return jt.zeros(shape, dtype=self.probs.dtype)
            if max_n <= 64:
                probs = self.probs.broadcast(shape)
                total = self.total_count.broadcast(shape)
                draws = jt.rand((max_n,) + shape, dtype=probs.dtype)
                idx = jt.arange(max_n, dtype=total.dtype).reshape((max_n,) + (1,) * len(shape))
                hits = (draws < probs.unsqueeze(0)) & (idx < total.unsqueeze(0))
                return hits.cast(probs.dtype).sum(dim=0)
            n_np = np.broadcast_to(self.total_count.numpy().astype(np.int64), shape)
            p_np = np.clip(np.broadcast_to(self.probs.numpy().astype(np.float64), shape), 0.0, 1.0)
            sampled = np.random.binomial(n_np, p_np)
            return jt.array(sampled).cast(self.probs.dtype)

    def log_prob(self, value):
        with _scope_like(self._frontend_type, self._param):
            v = _as_float_var(value, self._param)
            log_factorial_n = jt.lgamma.apply(self.total_count + 1.0)
            log_factorial_k = jt.lgamma.apply(v + 1.0)
            log_factorial_nmk = jt.lgamma.apply(self.total_count - v + 1.0)
            clamped_logits = jt.maximum(self.logits, 0.0)
            normalize_term = (
                self.total_count * clamped_logits
                + self.total_count * jt.log1p(jt.exp(-jt.abs(self.logits)))
                - log_factorial_n
            )
            return v * self.logits - log_factorial_k - log_factorial_nmk - normalize_term

    def enumerate_support(self, expand=True):
        with _scope_like(self._frontend_type, self._param):
            total_count = int(self.total_count.max().item())
            if int(self.total_count.min().item()) != total_count:
                raise NotImplementedError("Inhomogeneous total count not supported by `enumerate_support`.")
            values = jt.arange(1 + total_count, dtype=self.probs.dtype)
            values = values.reshape((1 + total_count,) + (1,) * len(self.batch_shape))
            if expand:
                values = values.broadcast((1 + total_count,) + self.batch_shape)
            return values

    def entropy(self):
        with _scope_like(self._frontend_type, self._param):
            total_count = int(self.total_count.max().item())
            if int(self.total_count.min().item()) != total_count:
                raise NotImplementedError("Inhomogeneous total count not supported by `entropy`.")
            lp = self.log_prob(self.enumerate_support(expand=False))
            return -(jt.exp(lp) * lp).sum(dim=0)
