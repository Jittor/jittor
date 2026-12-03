"""Stable sampling fallback types; native distribution mathematics stays native."""
from contextlib import nullcontext
from functools import wraps
from types import MappingProxyType
from typing import Any, ContextManager, cast
import jittor as jt
from jittor import nn
from ..diagnostics import EXPECTED, swallowed
from .context import get_install_context
from .frontend import tensor_frontend


def _native_distribution_call(name, arguments):
    context = get_install_context(jt)
    implementation = context.state["distribution_functions"][name]
    with tensor_frontend(context.state["Var"]):
        return implementation(*arguments)


def kl_divergence(cur_dist, old_dist):
    return _native_distribution_call("kl_divergence", (cur_dist, old_dist))


def broadcast_all(*values):
    return _native_distribution_call("broadcast_all", values)


def simple_presum(x):
    return _native_distribution_call("simple_presum", (x,))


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
        scope: ContextManager[Any]
        if target is not None:
            scope = tensor_frontend(target)
        else:
            scope = nullcontext()
        with scope:
            return function(self, *args, **kwargs)
    return call


def unsupported_register_kl(*args, **kwargs):
    raise NotImplementedError("this distribution backend has no KL registration support")


class _Constraint:
    is_discrete = False
    event_dim = 0

    def __init__(self, *a, **k): pass
    def check(self, x):
        try:
            return jt.ones_like(x).bool()
        except EXPECTED as exc:
            swallowed("torch/installers/distributions.py check: return jt.ones_like(x).bool()", exc)
            return True


CONSTRAINTS = MappingProxyType({name: _Constraint() for name in (
    "positive", "real", "nonnegative", "nonnegative_integer", "positive_integer",
    "unit_interval", "simplex", "lower_triangular", "lower_cholesky", "corr_cholesky",
    "positive_definite", "positive_semidefinite", "square", "symmetric", "boolean",
    "real_vector", "dependent", "independent",
)})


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


class RelaxedBernoulli(jt.distributions.Distribution):
    has_rsample = True

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        self._frontend_type = _tensor_type()
        if probs is None and logits is None:
            raise ValueError("Either probs or logits must be specified")
        self.temperature = temperature
        if logits is None:
            probs_v = cast(Any, probs if isinstance(probs, jt.Var) else jt.array(probs))
            self.probs = probs_v
            self.logits = cast(Any, jt.log(probs_v) - cast(Any, jt.log(1.0 - cast(Any, probs_v))))
        else:
            self.logits = cast(Any, logits if isinstance(logits, jt.Var) else jt.array(logits))
            self.probs = jt.sigmoid(self.logits)
        super().__init__(batch_shape=tuple(self.logits.shape), event_shape=(),
                         validate_args=validate_args)
    @_sampling_scope
    def rsample(self, sample_shape=None):
        shape = tuple(self.logits.shape)
        if sample_shape is None:
            sample_shape = ()
        elif isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        else:
            sample_shape = tuple(int(s) for s in sample_shape)
        u = cast(Any, jt.random(sample_shape + shape))
        eps = 1e-6
        u = jt.clamp(u, eps, 1.0 - eps)
        temp = self.temperature if isinstance(self.temperature, jt.Var) else jt.array(self.temperature)
        return jt.sigmoid((self.logits + jt.log(u) - jt.log(1.0 - u)) / temp)
    @_sampling_scope
    def sample(self, sample_shape=None):
        return self.rsample(sample_shape).stop_grad()


class RelaxedOneHotCategorical(jt.distributions.Distribution):
    has_rsample = True

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        self._frontend_type = _tensor_type()
        if probs is None and logits is None:
            raise ValueError("Either probs or logits must be specified")
        self.temperature = temperature
        if logits is None:
            probs_v = cast(Any, probs if isinstance(probs, jt.Var) else jt.array(probs))
            self.probs = probs_v / probs_v.sum(-1, keepdims=True)
            self.logits = jt.log(self.probs)
        else:
            self.logits = logits if isinstance(logits, jt.Var) else jt.array(logits)
            self.probs = nn.softmax(self.logits, dim=-1)
        super().__init__(
            batch_shape=tuple(self.logits.shape[:-1]),
            event_shape=(int(self.logits.shape[-1]),),
            validate_args=validate_args,
        )
    @_sampling_scope
    def rsample(self, sample_shape=None):
        shape = tuple(self.logits.shape)
        if sample_shape is None:
            sample_shape = ()
        elif isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        else:
            sample_shape = tuple(int(s) for s in sample_shape)
        u = cast(Any, jt.random(sample_shape + shape))
        eps = 1e-6
        u = jt.clamp(u, eps, 1.0 - eps)
        gumbels = cast(Any, -cast(Any, jt.log(-cast(Any, jt.log(u)))))
        temp = self.temperature if isinstance(self.temperature, jt.Var) else jt.array(self.temperature)
        return nn.softmax((self.logits + gumbels) / temp, dim=-1)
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

    def __call__(self, x):
        return self._call(x)

    def _call(self, x):
        raise NotImplementedError

    def _inverse(self, y):
        raise NotImplementedError

    def log_abs_det_jacobian(self, x, y):
        raise NotImplementedError

    @property
    def inv(self):
        return _InverseTransform(self)


class _InverseTransform(Transform):
    def __init__(self, transform):
        super().__init__(cache_size=getattr(transform, "_cache_size", 0))
        self._inv = transform
        self.bijective = transform.bijective
        self.domain = transform.codomain
        self.codomain = transform.domain

    def _call(self, x):
        return self._inv._inverse(x)

    def _inverse(self, y):
        return self._inv._call(y)

    def log_abs_det_jacobian(self, x, y):
        return -self._inv.log_abs_det_jacobian(y, x)

    @property
    def inv(self):
        return self._inv


class AffineTransform(Transform):
    """Affine bijection y = loc + scale * x."""
    bijective = True

    def __init__(self, loc, scale, event_dim=0, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.loc = loc
        self.scale = scale
        self._event_dim = event_dim

    @property
    def sign(self):
        if isinstance(self.scale, jt.Var):
            return jt.sign(self.scale)
        return 1 if self.scale >= 0 else -1

    def _call(self, x):
        return self.loc + self.scale * x

    def _inverse(self, y):
        return (y - self.loc) / self.scale

    def log_abs_det_jacobian(self, x, y):
        scale = self.scale if isinstance(self.scale, jt.Var) else jt.array(self.scale)
        result = jt.log(jt.abs(scale))
        if self._event_dim > 0:
            for _ in range(self._event_dim):
                result = result.sum(-1)
        return result


class ComposeTransform(Transform):
    """Composition of a sequence of transforms."""

    def __init__(self, parts, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.parts = list(parts)
        self.bijective = all(getattr(p, "bijective", False) for p in self.parts)

    def _call(self, x):
        for part in self.parts:
            x = part(x)
        return x

    def _inverse(self, y):
        for part in reversed(self.parts):
            y = part._inverse(y)
        return y

    def log_abs_det_jacobian(self, x, y):
        if not self.parts:
            return jt.zeros_like(x)
        total = None
        cur = x
        for part in self.parts:
            nxt = part(cur)
            term = part.log_abs_det_jacobian(cur, nxt)
            total = term if total is None else total + term
            cur = nxt
        return total


class TransformedDistribution:
    """Distribution obtained by applying one or more transforms to a base distribution."""

    def __init__(self, base_distribution, transforms, validate_args=None):
        self.base_dist = base_distribution
        if isinstance(transforms, Transform):
            self.transforms = [transforms]
        else:
            self.transforms = list(transforms)
        base_batch = tuple(getattr(base_distribution, "batch_shape", ()))
        base_event = tuple(getattr(base_distribution, "event_shape", ()))
        base_shape = base_batch + base_event
        t_event_dim = max(
            (int(getattr(t, "_event_dim", getattr(t, "event_dim", 0))) for t in self.transforms),
            default=0,
        )
        event_dim = max(len(base_event), t_event_dim)
        if event_dim > len(base_shape):
            raise ValueError(
                f"base_distribution shape {base_shape} has fewer dims than transform event_dim={event_dim}"
            )
        self._event_dim = event_dim
        self._extra_event_dim = event_dim - len(base_event)
        self.batch_shape = base_shape[: len(base_shape) - event_dim]
        self.event_shape = base_shape[len(base_shape) - event_dim :]

    def sample(self, sample_shape=()):
        x = self.base_dist.sample(sample_shape)
        for transform in self.transforms:
            x = transform(x)
        return x

    def rsample(self, sample_shape=()):
        x = self.base_dist.rsample(sample_shape)
        for transform in self.transforms:
            x = transform(x)
        return x

    def log_prob(self, value):
        y = value
        event_dim = self._event_dim
        log_det = None
        for transform in reversed(self.transforms):
            x = transform._inverse(y)
            t_edim = int(getattr(transform, "_event_dim", getattr(transform, "event_dim", 0)))
            term = transform.log_abs_det_jacobian(x, y)
            for _ in range(event_dim - t_edim):
                term = term.sum(-1)
            log_det = term if log_det is None else log_det + term
            y = x
        lp = self.base_dist.log_prob(y)
        for _ in range(self._extra_event_dim):
            lp = lp.sum(-1)
        return lp if log_det is None else lp - log_det

    @property
    def mean(self):
        x = self.base_dist.mean
        for transform in self.transforms:
            x = transform(x)
        return x

    @property
    def stddev(self):
        return self.variance.sqrt()

    @property
    def variance(self):
        var = self.base_dist.variance
        for transform in self.transforms:
            if isinstance(transform, AffineTransform):
                var = var * (transform.scale * transform.scale)
        return var


class StudentT(jt.distributions.Distribution):
    """Student's t-distribution over native Jittor tensor arithmetic."""
    has_rsample = True

    def __init__(self, df, loc=0.0, scale=1.0, validate_args=None):
        from jittor._core.var import device_scope_like
        self._frontend_type = _tensor_type()
        ref = next((t for t in (df, loc, scale) if isinstance(t, jt.Var)), None)
        ctx = (tensor_frontend(self._frontend_type, device=ref.device)
               if (ref is not None and self._frontend_type is not None)
               else (device_scope_like(ref, prefer_reference=True) if ref is not None else nullcontext()))
        with ctx:
            self.df = df if isinstance(df, jt.Var) else jt.array(df).float32()
            self.loc = loc if isinstance(loc, jt.Var) else jt.array(loc).float32()
            self.scale = scale if isinstance(scale, jt.Var) else jt.array(scale).float32()
        super().__init__(
            batch_shape=Gumbel._batch_shape(self.df, self.loc, self.scale),
            event_shape=(),
            validate_args=validate_args,
        )

    @property
    def mode(self):
        return self.loc

    @property
    def mean(self):
        return self.loc

    @property
    def variance(self):
        return self.scale * self.scale * self.df / jt.clamp(self.df - 2.0, min_v=1e-6)

    @property
    def stddev(self):
        return self.variance.sqrt()

    @_sampling_scope
    def log_prob(self, value):
        import math
        v = value if isinstance(value, jt.Var) else jt.array(value).float32()
        y = (v - self.loc) / self.scale
        z = (
            self.scale.log()
            + 0.5 * self.df.log()
            + 0.5 * math.log(math.pi)
            + jt.lgamma.apply(0.5 * self.df)
            - jt.lgamma.apply(0.5 * (self.df + 1.0))
        )
        return -0.5 * (self.df + 1.0) * jt.log1p((y * y) / self.df) - z

    @_sampling_scope
    def rsample(self, sample_shape=()):
        from jittor.contrib.math_util.gamma import sample_gamma
        from jittor._core.dtypes import dtype_name as _dtype_name
        from jittor._core.var import device_scope_like
        shape = Gumbel._sample_shape(sample_shape, self.batch_shape)
        dt = _dtype_name(self.df.dtype)
        target = getattr(self, "_frontend_type", None)
        ctx = (tensor_frontend(target, device=self.df.device)
               if target is not None else device_scope_like(self.df, prefer_reference=True))
        with ctx:
            normal = jt.randn(shape, dtype=dt)
            half_df = 0.5 * self.df
            chi2_over_df = sample_gamma(half_df, shape, dtype=dt) / half_df
            return self.loc + self.scale * normal * jt.rsqrt(chi2_over_df)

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
        self.total_count = total_count if isinstance(total_count, jt.Var) else jt.array(total_count).float32()
        if logits is None:
            self.probs = probs if isinstance(probs, jt.Var) else jt.array(probs).float32()
            self.logits = jt.log(jt.clamp(self.probs, min_v=1e-6)) - jt.log(jt.clamp(1.0 - self.probs, min_v=1e-6))
        else:
            self.logits = logits if isinstance(logits, jt.Var) else jt.array(logits).float32()
            self.probs = jt.sigmoid(self.logits)
        super().__init__(
            batch_shape=Gumbel._batch_shape(self.total_count, self.logits),
            event_shape=(),
            validate_args=validate_args,
        )

    @property
    def mode(self):
        return jt.floor(jt.clamp(self.total_count - 1.0, min_v=0.0) * jt.exp(self.logits))

    @property
    def mean(self):
        return self.total_count * jt.exp(self.logits)

    @property
    def variance(self):
        return self.mean / jt.clamp(1.0 - self.probs, min_v=1e-6)

    @_sampling_scope
    def log_prob(self, value):
        v = value if isinstance(value, jt.Var) else jt.array(value).float32()
        log_unnormalized = v * jt.log(jt.clamp(self.probs, min_v=1e-6)) + self.total_count * jt.log(
            jt.clamp(1.0 - self.probs, min_v=1e-6)
        )
        log_norm = (
            jt.lgamma.apply(self.total_count + v)
            - jt.lgamma.apply(1.0 + v)
            - jt.lgamma.apply(self.total_count)
        )
        return log_unnormalized + log_norm

    @_sampling_scope
    def sample(self, sample_shape=()):
        shape = Gumbel._sample_shape(sample_shape, self.batch_shape)
        return jt.floor(jt.clamp(self.mean + jt.randn(shape) * self.variance.sqrt(), min_v=0.0)).stop_grad()


def _scope_like(target, reference):
    if target is None:
        return nullcontext()
    return tensor_frontend(target, like=reference)


def _as_float_var(value, reference=None):
    if isinstance(value, jt.Var):
        if str(value.dtype) in ("float32", "float64", "float16", "bfloat16"):
            return value
        return value.float32()
    dtype = reference.dtype if isinstance(reference, jt.Var) else "float32"
    if str(dtype) not in ("float32", "float64", "float16", "bfloat16"):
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


def _mvlgamma(a, p):
    import math
    total = 0.25 * p * (p - 1) * math.log(math.pi)
    for j in range(1, p + 1):
        total = total + jt.lgamma.apply(a + 0.5 * (1 - j))
    return total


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
                eps = 1.1920929e-7 if str(probs_v.dtype) == "float32" else 1e-6
                clamped = jt.clamp(probs_v, min_v=eps, max_v=1.0 - eps)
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
    def param_shape(self):
        return self._param.shape

    @property
    def mean(self):
        with _scope_like(self._frontend_type, self._param):
            return self.total_count * self.probs

    @property
    def mode(self):
        with _scope_like(self._frontend_type, self._param):
            return jt.minimum(jt.floor((self.total_count + 1.0) * self.probs), self.total_count)

    @property
    def variance(self):
        with _scope_like(self._frontend_type, self._param):
            return self.total_count * self.probs * (1.0 - self.probs)

    @property
    def stddev(self):
        with _scope_like(self._frontend_type, self._param):
            return self.variance.sqrt()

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


class LKJCholesky(jt.distributions.Distribution):
    """LKJ distribution over Cholesky factors of correlation matrices."""

    has_rsample = False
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
        import numpy as np
        shape = self._extended_shape(sample_shape)
        prefix = shape[:-2]
        with _scope_like(self._frontend_type, self.concentration):
            conc_np = np.broadcast_to(self.concentration.numpy().astype(np.float64), prefix)
            # Beta parameters for rows 0..dim-1 follow PyTorch's onion parameterization.
            marginal_conc = conc_np[..., None] + 0.5 * (self.dim - 2)
            offset = 0.5 * np.arange(self.dim, dtype=np.float64)
            beta_conc0 = np.maximum(marginal_conc - offset, 1e-6)
            beta_conc1 = np.where(offset == 0.0, 1.0, offset)
            y_np = np.random.beta(beta_conc1, beta_conc0)
            y_np[..., 0] = 0.0
            y = jt.array(y_np).cast(self.concentration.dtype).unsqueeze(-1)
            u_normal = jt.randn(shape, dtype=self.concentration.dtype)
            # Strictly lower triangular mask (k=-1)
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
        import math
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
