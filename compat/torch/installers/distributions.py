"""Distribution installation binds stable implementation owners and module paths."""
import types as _types_dist
from ..distribution_api import (
    CONSTRAINTS, _Constraint, _InverseTransform, AffineTransform, Binomial,
    ComposeTransform, Gumbel, NegativeBinomial, StudentT, Transform, TransformedDistribution,
    constraints, _constant_like, _scope_like, _tensor_type,
)
from ..distribution_extra import EXTRA_DISTRIBUTIONS, LKJCholesky
from ..distribution_extra_mv import EXTRA_DISTRIBUTIONS_MV
from ..fidelity import Fidelity, register_api_bindings


def _sum_rightmost(value, dim):
    """Sum out ``dim`` many rightmost dimensions of a given tensor."""
    if dim == 0:
        return value
    required_shape = tuple(value.shape[:-dim]) + (-1,)
    return value.reshape(required_shape).sum(-1)


class lazy_property:
    """Caching descriptor matching ``torch.distributions.utils.lazy_property``."""

    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.__doc__ = getattr(wrapped, "__doc__", None)
        self.__name__ = getattr(wrapped, "__name__", None)

    def __get__(self, instance, obj_type=None):
        if instance is None:
            return self
        value = self.wrapped(instance)
        setattr(instance, self.wrapped.__name__, value)
        return value


def _standard_normal(shape, dtype, device):
    import jittor as jt
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    return target.randn(tuple(shape), dtype=dtype, device=device)


def logits_to_probs(logits, is_binary=False):
    import jittor as jt
    if is_binary:
        return jt.sigmoid(logits)
    return jt.nn.softmax(logits, dim=-1)


euler_constant = 0.5772156649015329


def is_tensor_like(inp):
    import jittor as jt
    return isinstance(inp, jt.Var) or hasattr(inp, "__torch_function__")


def _finfo_eps(target, dt):
    if not getattr(dt, "is_floating_point", False):
        raise TypeError(
            "torch.finfo() requires a floating point input type. "
            "Use torch.iinfo to handle 'torch.finfo'"
        )
    return float(target.finfo(dt).eps)


def clamp_probs(probs):
    """Clamp probability tensor away from 0 and 1 using dtype machine epsilon."""
    import jittor as jt
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    eps = _finfo_eps(target, probs.dtype)
    lo = target.full_like(probs, eps)
    hi = target.ones_like(probs) - lo
    return target.minimum(target.maximum(probs, lo), hi)


def probs_to_logits(probs, is_binary=False):
    import jittor as jt
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    ps_clamped = clamp_probs(probs)
    if is_binary:
        return target.log(ps_clamped) - target.log1p(-ps_clamped)
    return target.log(ps_clamped)


def vec_to_tril_matrix(vec, diag=0):
    import jittor as jt
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    diag = int(diag)
    last_dim = int(vec.shape[-1])
    n = (
        -(1 + 2 * diag)
        + ((1 + 2 * diag) ** 2 + 8 * last_dim + 4 * abs(diag) * (diag + 1)) ** 0.5
    ) / 2
    eps = _finfo_eps(target, vec.dtype)
    if round(n) - n > eps:
        raise ValueError(
            f"The size of last dimension is {last_dim} which cannot be expressed as "
            "the lower triangular part of a square D x D matrix."
        )
    n_i = int(round(n))
    mat = target.zeros(tuple(int(s) for s in vec.shape[:-1]) + (n_i, n_i), dtype=vec.dtype, device=vec.device)
    arange = target.arange(n_i, device=vec.device)
    tril_mask = arange < arange.view(-1, 1) + (diag + 1)
    expected = int(tril_mask.sum().item())
    if last_dim != expected:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(int(s) for s in vec.shape)} "
            f"cannot be broadcast to indexing result of shape {list(int(s) for s in vec.shape[:-1]) + [expected]}"
        )
    mat[..., tril_mask] = vec
    return mat


def tril_matrix_to_vec(mat, diag=0):
    import jittor as jt
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    diag = int(diag)
    n = int(mat.shape[-1])
    if diag < -n or diag >= n:
        raise ValueError(f"diag ({diag}) provided is outside [{-n}, {n - 1}].")
    arange = target.arange(n, device=mat.device)
    tril_mask = arange < arange.view(-1, 1) + (diag + 1)
    return mat[..., tril_mask]


class TanhTransform(Transform):
    """Transform via the mapping ``y = tanh(x)``."""
    domain = CONSTRAINTS["real"]
    codomain = constraints.interval(-1.0, 1.0)
    bijective = True
    sign = +1

    def _call(self, x):
        import jittor as jt
        return jt.tanh(x)

    def _inverse(self, y):
        import jittor as jt
        return 0.5 * (jt.log1p(y) - jt.log1p(-y))

    def log_abs_det_jacobian(self, x, y):
        import math
        import jittor as jt
        return 2.0 * (math.log(2.0) - x - jt.nn.softplus(-2.0 * x))


_KL_REGISTRY = {}


def _kl_divergence_with_registry(p, q, fallback):
    pair = (type(p), type(q))
    fn = _KL_REGISTRY.get(pair)
    if fn is not None:
        return fn(p, q)
    for (tp, tq), handler in _KL_REGISTRY.items():
        if isinstance(p, tp) and isinstance(q, tq):
            return handler(p, q)
    return fallback(p, q)


def _register_kl(type_p, type_q):
    def _decorator(fun):
        _KL_REGISTRY[(type_p, type_q)] = fun
        return fun
    return _decorator


def _clip_unit_interval(x):
    import jittor as jt
    # Form the upper bound in the input dtype, including for double precision.
    info = jt.finfo(x.dtype)
    lo = _constant_like(x, float(info.tiny))
    hi = _constant_like(x, 1.0 - float(info.eps))
    return jt.minimum(jt.maximum(x, lo), hi)


def _clipped_sigmoid(x):
    import jittor as jt
    with _scope_like(_tensor_type(), x):
        return _clip_unit_interval(jt.sigmoid(x))


class ExpTransform(Transform):
    """Transform via the mapping ``y = exp(x)``."""
    domain = CONSTRAINTS["real"]
    codomain = CONSTRAINTS["positive"]
    bijective = True
    sign = +1

    def _call(self, x):
        import jittor as jt
        return jt.exp(x)

    def _inverse(self, y):
        import jittor as jt
        return jt.log(y)

    def log_abs_det_jacobian(self, x, y):
        return x


class PowerTransform(Transform):
    """Transform via the mapping ``y = x ** exponent``."""
    domain = CONSTRAINTS["positive"]
    codomain = CONSTRAINTS["positive"]
    bijective = True

    def __init__(self, exponent, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.exponent = exponent

    @property
    def sign(self):
        import jittor as jt
        if isinstance(self.exponent, jt.Var):
            return self.exponent.sign()
        return 1 if self.exponent >= 0 else -1

    def _call(self, x):
        return x ** self.exponent

    def _inverse(self, y):
        return y ** (1.0 / self.exponent)

    def log_abs_det_jacobian(self, x, y):
        import jittor as jt
        return jt.log(jt.abs(self.exponent * y / x))


class SigmoidTransform(Transform):
    """Transform via the mapping ``y = 1 / (1 + exp(-x))``."""
    domain = CONSTRAINTS["real"]
    codomain = CONSTRAINTS["unit_interval"]
    bijective = True
    sign = +1

    def _call(self, x):
        return _clipped_sigmoid(x)

    def _inverse(self, y):
        import jittor as jt
        with _scope_like(_tensor_type(), y):
            p = _clip_unit_interval(y)
            return jt.log(p) - jt.log1p(-p)

    def log_abs_det_jacobian(self, x, y):
        import jittor as jt
        return -jt.nn.softplus(-x) - jt.nn.softplus(x)


identity_transform = ComposeTransform([])


class IndependentTransform(Transform):
    def __init__(self, base_transform, reinterpreted_batch_ndims, cache_size=0):
        super().__init__(cache_size)
        self.base_transform = base_transform
        self.reinterpreted_batch_ndims = reinterpreted_batch_ndims
        self.domain = constraints.independent(base_transform.domain, reinterpreted_batch_ndims)
        self.codomain = constraints.independent(base_transform.codomain, reinterpreted_batch_ndims)
        self.bijective = base_transform.bijective

    @property
    def sign(self):
        return self.base_transform.sign

    def _call(self, x):
        if x.ndim < self.domain.event_dim:
            raise ValueError("Insufficient dimensions for IndependentTransform")
        return self.base_transform(x)

    def _inverse(self, y):
        if y.ndim < self.codomain.event_dim:
            raise ValueError("Insufficient dimensions for IndependentTransform")
        return self.base_transform.inv(y)

    def forward_shape(self, shape):
        return self.base_transform.forward_shape(shape)

    def inverse_shape(self, shape):
        return self.base_transform.inverse_shape(shape)

    def log_abs_det_jacobian(self, x, y):
        return _sum_rightmost(self.base_transform.log_abs_det_jacobian(x, y),
                              self.reinterpreted_batch_ndims)


class _SequenceTransform(Transform):
    def __init__(self, tseq, dim, cache_size):
        super().__init__(cache_size)
        self.transforms = list(tseq)
        if not all(isinstance(t, Transform) for t in self.transforms):
            raise AssertionError("Expected a sequence of transforms")
        self.dim = dim
        self.bijective = all(t.bijective for t in self.transforms)

    def _call(self, x):
        parts = self.domain._split(x)
        return self.codomain._join([t(v) for t, v in zip(self.transforms, parts)])

    def _inverse(self, y):
        parts = self.codomain._split(y)
        return self.domain._join([t.inv(v) for t, v in zip(self.transforms, parts)])

    def _jacobians(self, x, y):
        for t, a, b in zip(self.transforms, self.domain._split(x), self.codomain._split(y)):
            yield t, t.log_abs_det_jacobian(a, b)


class CatTransform(_SequenceTransform):
    def __init__(self, tseq, dim=0, lengths=None, cache_size=0):
        super().__init__(tseq, dim, cache_size)
        self.domain = constraints.cat([t.domain for t in self.transforms], dim, lengths)
        self.lengths = self.domain.lengths
        self.length = sum(self.lengths)
        self.codomain = constraints.cat([t.codomain for t in self.transforms], dim, self.lengths)

    def log_abs_det_jacobian(self, x, y):
        import jittor as jt
        terms = [_sum_rightmost(term, self.event_dim - t.event_dim)
                 for t, term in self._jacobians(x, y)]
        # An axis inside the event has already been reduced.
        axis = self.dim % x.ndim
        if axis >= x.ndim - self.event_dim:
            return sum(terms)
        with _scope_like(_tensor_type(), x):
            return jt.concat(terms, dim=axis)


class StackTransform(_SequenceTransform):
    def __init__(self, tseq, dim=0, cache_size=0):
        super().__init__(tseq, dim, cache_size)
        self.domain = constraints.stack([t.domain for t in self.transforms], dim)
        self.codomain = constraints.stack([t.codomain for t in self.transforms], dim)

    def log_abs_det_jacobian(self, x, y):
        with _scope_like(_tensor_type(), x):
            return self.domain._join([term for _, term in self._jacobians(x, y)])


class SoftmaxTransform(Transform):
    domain = constraints.real_vector
    codomain = constraints.simplex

    def _call(self, x):
        import jittor as jt
        return jt.nn.softmax(x, dim=-1)

    def _inverse(self, y):
        return y.log()

    def forward_shape(self, shape):
        if not shape:
            raise ValueError("SoftmaxTransform requires a vector")
        return tuple(shape)

    inverse_shape = forward_shape


class StickBreakingTransform(Transform):
    """Allocate successive fractions of the remaining probability mass."""
    domain = constraints.real_vector
    codomain = constraints.simplex
    bijective = True

    @staticmethod
    def _offset(x):
        import jittor as jt
        return jt.arange(x.shape[-1], 0, -1, dtype=x.dtype).stop_grad().log()

    def _call(self, x):
        import jittor as jt
        z = _clipped_sigmoid(x - self._offset(x))
        remaining = (1 - z).cumprod(dim=-1)
        one = jt.ones(tuple(x.shape[:-1]) + (1,), dtype=x.dtype).stop_grad()
        return jt.concat([z, one], dim=-1) * jt.concat([one, remaining], dim=-1)

    def _inverse(self, y):
        import jittor as jt
        parts = y[..., :-1]
        remaining = jt.maximum(1 - parts.cumsum(dim=-1), _constant_like(y, float(jt.finfo(y.dtype).tiny)))
        return parts.log() - remaining.log() + self._offset(parts)

    def log_abs_det_jacobian(self, x, y):
        import jittor as jt
        with _scope_like(_tensor_type(), x):
            shifted = x - self._offset(x)
            return (y[..., :-1].log() - jt.nn.softplus(shifted)).sum(-1)

    def forward_shape(self, shape):
        if not shape:
            raise ValueError("StickBreakingTransform requires a vector")
        return tuple(shape[:-1]) + (shape[-1] + 1,)

    def inverse_shape(self, shape):
        if not shape:
            raise ValueError("StickBreakingTransform requires a vector")
        return tuple(shape[:-1]) + (shape[-1] - 1,)


class AbsTransform(Transform):
    """Transform via the mapping ``y = |x|``."""
    domain = CONSTRAINTS["real"]
    codomain = CONSTRAINTS["positive"]
    bijective = False

    def _call(self, x):
        import jittor as jt
        return jt.abs(x)

    def _inverse(self, y):
        return y


class LowerCholeskyTransform(Transform):
    """Transform unconstrained square matrices to lower-triangular with positive diagonal."""
    domain = constraints.independent(constraints.real, 2)
    codomain = constraints.lower_cholesky

    def _call(self, x):
        import jittor as jt
        n = int(x.shape[-1])
        lower = jt.tril(x, diagonal=-1)
        diag = jt.exp(jt.diagonal(x, dim1=-2, dim2=-1))
        eye = jt.init.eye(n, dtype=x.dtype).stop_grad()
        if x.ndim > 2:
            eye = eye.reshape((1,) * (x.ndim - 2) + (n, n))
        return lower + diag.unsqueeze(-1) * eye

    def _inverse(self, y):
        import jittor as jt
        n = int(y.shape[-1])
        lower = jt.tril(y, diagonal=-1)
        diag = jt.log(jt.diagonal(y, dim1=-2, dim2=-1))
        eye = jt.init.eye(n, dtype=y.dtype).stop_grad()
        if y.ndim > 2:
            eye = eye.reshape((1,) * (y.ndim - 2) + (n, n))
        return lower + diag.unsqueeze(-1) * eye


class PositiveDefiniteTransform(Transform):
    domain = constraints.independent(constraints.real, 2)
    codomain = constraints.positive_definite

    def _call(self, x):
        lower = LowerCholeskyTransform()(x)
        return lower @ lower.transpose(-2, -1)

    def _inverse(self, y):
        import jittor as jt
        return LowerCholeskyTransform().inv(jt.linalg.cholesky(y))


class CorrCholeskyTransform(Transform):
    """Transform unconstrained vector ``(..., d*(d-1)//2)`` to correlation Cholesky factor ``(..., d, d)``."""
    domain = CONSTRAINTS["real_vector"]
    codomain = CONSTRAINTS["corr_cholesky"]
    bijective = True

    def forward_shape(self, shape):
        import math
        if len(shape) < 1:
            raise ValueError("CorrCholeskyTransform requires at least 1 event dimension")
        m = int(shape[-1])
        n = int(round((1.0 + math.sqrt(1.0 + 8.0 * m)) / 2.0))
        if n * (n - 1) // 2 != m:
            raise ValueError(f"CorrCholeskyTransform: invalid input last dim {m}")
        return tuple(shape[:-1]) + (n, n)

    def inverse_shape(self, shape):
        if len(shape) < 2 or int(shape[-1]) != int(shape[-2]):
            raise ValueError(f"CorrCholeskyTransform: invalid output shape {shape}")
        n = int(shape[-1])
        return tuple(shape[:-2]) + (n * (n - 1) // 2,)

    def _call(self, x):
        import math
        import jittor as jt
        from jittor._core.var import device_scope_like
        m = int(x.shape[-1])
        n = int(round((1.0 + math.sqrt(1.0 + 8.0 * m)) / 2.0))
        if n * (n - 1) // 2 != m:
            raise ValueError(f"CorrCholeskyTransform: invalid input last dim {m}")
        batch = tuple(int(s) for s in x.shape[:-1])
        z = jt.tanh(x)
        with device_scope_like(x):
            rows = []
            offset = 0
            one = jt.ones(batch + (1,), dtype=x.dtype).stop_grad()
            zero = jt.zeros(batch + (1,), dtype=x.dtype).stop_grad()
            for i in range(n):
                if i == 0:
                    cols = [one] + [zero] * (n - 1)
                else:
                    row_z = z[..., offset:offset + i]
                    offset += i
                    rem = one
                    cols = []
                    for j in range(i):
                        zj = row_z[..., j:j + 1]
                        cols.append(zj * rem)
                        rem = rem * jt.sqrt(jt.clamp(1.0 - zj * zj, min_v=1e-12))
                    cols.append(rem)
                    for _ in range(i + 1, n):
                        cols.append(zero)
                rows.append(jt.concat(cols, dim=-1))
            return jt.stack(rows, dim=-2)

    def _inverse(self, y):
        import jittor as jt
        import numpy as np
        from jittor._core.dtypes import dtype_name
        from jittor._core.var import device_scope_like
        n = int(y.shape[-1])
        dt = dtype_name(y.dtype)
        eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)
        batch = tuple(int(s) for s in y.shape[:-2])
        with device_scope_like(y):
            parts = []
            for i in range(1, n):
                rem_sq = jt.ones(batch + (1,), dtype=y.dtype).stop_grad()
                for j in range(i):
                    yij = y[..., i, j:j + 1]
                    rem = jt.sqrt(jt.clamp(rem_sq, min_v=1e-12))
                    zij = jt.clamp(yij / rem, min_v=-1.0 + eps, max_v=1.0 - eps)
                    parts.append(0.5 * (jt.log1p(zij) - jt.log1p(-zij)))
                    rem_sq = rem_sq - yij * yij
            if not parts:
                return jt.empty(batch + (0,), dtype=y.dtype)
            return jt.concat(parts, dim=-1)

    def log_abs_det_jacobian(self, x, y):
        import math
        import jittor as jt
        from jittor._core.var import device_scope_like
        m = int(x.shape[-1])
        n = int(round((1.0 + math.sqrt(1.0 + 8.0 * m)) / 2.0))
        weights = []
        for i in range(1, n):
            for k in range(i):
                weights.append(0.5 * float(i - k + 1))
        with device_scope_like(x):
            w = _constant_like(x, weights)
            log_sech2 = 2.0 * (math.log(2.0) - x - jt.nn.softplus(-2.0 * x))
            return (log_sech2 * w).sum(-1)


class ConstraintRegistry:
    """Registry mapping ``Constraint`` instances/types to ``Transform`` factories."""

    def __init__(self):
        self._registry = {}

    def register(self, constraint, factory=None):
        if factory is None:
            return lambda fn: self.register(constraint, fn)
        if isinstance(constraint, _Constraint):
            constraint = type(constraint)
        if not isinstance(constraint, type) or not issubclass(constraint, _Constraint):
            raise TypeError("Expected a constraint instance or class")
        self._registry[constraint] = factory
        return factory

    def __call__(self, constraint):
        factory = self._registry.get(type(constraint))
        if factory is None:
            raise NotImplementedError(f"Cannot transform {constraint!r} constraints")
        return factory(constraint)


def _transform_real(constraint):
    return identity_transform


def _transform_greater_than(constraint):
    lb = getattr(constraint, "lower_bound", 0)
    return ComposeTransform([ExpTransform(), AffineTransform(lb, 1.0)])


def _transform_less_than(constraint):
    ub = getattr(constraint, "upper_bound", 0)
    return ComposeTransform([ExpTransform(), AffineTransform(ub, -1.0)])


def _transform_interval(constraint):
    lb = getattr(constraint, "lower_bound", 0)
    ub = getattr(constraint, "upper_bound", 1)
    if isinstance(lb, (int, float)) and isinstance(ub, (int, float)) and lb == 0 and ub == 1:
        return SigmoidTransform()
    return ComposeTransform([SigmoidTransform(), AffineTransform(lb, ub - lb)])


def _build_default_constraint_registry(*, bijective):
    reg = ConstraintRegistry()
    reg.register(constraints.real, _transform_real)
    reg.register(constraints.independent, lambda c: IndependentTransform(
        reg(c.base_constraint), c.reinterpreted_batch_ndims))
    reg.register(constraints.greater_than, _transform_greater_than)
    reg.register(constraints.greater_than_eq, _transform_greater_than)
    reg.register(constraints.less_than, _transform_less_than)
    reg.register(constraints.interval, _transform_interval)
    reg.register(constraints.half_open_interval, _transform_interval)
    reg.register(constraints.cat, lambda c: CatTransform([reg(part) for part in c.cseq], c.dim, c.lengths))
    reg.register(constraints.stack, lambda c: StackTransform([reg(part) for part in c.cseq], c.dim))
    reg.register(constraints.corr_cholesky, lambda c: CorrCholeskyTransform())
    if bijective:
        reg.register(constraints.simplex, lambda c: StickBreakingTransform())
    else:
        reg.register(constraints.simplex, lambda c: SoftmaxTransform())
        reg.register(constraints.lower_cholesky, lambda c: LowerCholeskyTransform())
        reg.register(constraints.positive_definite, lambda c: PositiveDefiniteTransform())
        reg.register(constraints.positive_semidefinite, lambda c: PositiveDefiniteTransform())
    return reg


biject_to = _build_default_constraint_registry(bijective=True)
transform_to = _build_default_constraint_registry(bijective=False)


def install(ctx):
    _install_distribution_surface(ctx)


def _install_distribution_surface(ctx):
    g = ctx.jittor_module
    _modules = ctx.registry.module_map
    import jittor.distributions as _dist
    from ..distribution_frontend import make_distribution_frontend
    existing = vars(g).get("distributions")
    if (existing is None or
            getattr(existing, "_native_distribution_module", None) is not _dist):
        existing = make_distribution_frontend(_dist, g)
    _dist = existing
    _dist.__path__ = getattr(_dist, "__path__", [])
    if not hasattr(_dist, "constraints"):
        _constraints = _types_dist.ModuleType("torch.distributions.constraints")
        for _cn, _constraint in CONSTRAINTS.items():
            setattr(_constraints, _cn, _constraint)
        _constraints.Constraint = _Constraint
        _dist.constraints = _constraints
    if not hasattr(_dist.constraints, "__all__"):
        _dist.constraints.__all__ = sorted(
            _k for _k in vars(_dist.constraints) if not _k.startswith("_")
        )
    _modules["torch.distributions"] = _dist
    _modules["torch.distributions.constraints"] = _dist.constraints
    g.distributions = _dist
    _dist_utils = _types_dist.ModuleType("torch.distributions.utils")
    _dist_utils.broadcast_all = getattr(_dist, "broadcast_all")
    _dist_utils._sum_rightmost = _sum_rightmost
    _dist_utils._standard_normal = _standard_normal
    _dist_utils.lazy_property = lazy_property
    _dist_utils.logits_to_probs = logits_to_probs
    _dist_utils.probs_to_logits = probs_to_logits
    _dist_utils.clamp_probs = clamp_probs
    _dist_utils.vec_to_tril_matrix = vec_to_tril_matrix
    _dist_utils.tril_matrix_to_vec = tril_matrix_to_vec
    _dist_utils.euler_constant = euler_constant
    _dist_utils.is_tensor_like = is_tensor_like
    _modules["torch.distributions.utils"] = _dist_utils
    _dist.utils = _dist_utils
    for _cls_name, _mod_suffix in (
        ("Distribution", "distribution"),
        ("ExponentialFamily", "exp_family"),
        ("Bernoulli", "bernoulli"),
        ("Categorical", "categorical"),
        ("OneHotCategorical", "one_hot_categorical"),
        ("Normal", "normal"),
        ("Uniform", "uniform"),
        ("RelaxedBernoulli", "relaxed_bernoulli"),
        ("LogitRelaxedBernoulli", "relaxed_bernoulli"),
        ("RelaxedOneHotCategorical", "relaxed_categorical"),
        ("Beta", "beta"),
        ("Gamma", "gamma"),
        ("Exponential", "exponential"),
        ("Geometric", "geometric"),
        ("Independent", "independent"),
        ("Laplace", "laplace"),
        ("Cauchy", "cauchy"),
        ("Binomial", "binomial"),
        ("Gumbel", "gumbel"),
        ("StudentT", "studentT"),
        ("Poisson", "poisson"),
        ("Dirichlet", "dirichlet"),
        ("LogNormal", "log_normal"),
        ("LogisticNormal", "logistic_normal"),
        ("MultivariateNormal", "multivariate_normal"),
        ("Wishart", "wishart"),
    ):
        if hasattr(_dist, _cls_name):
            _sub = ctx.registry.ensure("torch.distributions." + _mod_suffix)
            setattr(_sub, _cls_name, getattr(_dist, _cls_name))
            _modules["torch.distributions." + _mod_suffix] = _sub
            setattr(_dist, _mod_suffix, _sub)
    if hasattr(_dist, "RelaxedBernoulli") or hasattr(_dist, "LogitRelaxedBernoulli"):
        _relaxed_bernoulli = _types_dist.ModuleType("torch.distributions.relaxed_bernoulli")
        if hasattr(_dist, "RelaxedBernoulli"):
            _relaxed_bernoulli.RelaxedBernoulli = _dist.RelaxedBernoulli
        if hasattr(_dist, "LogitRelaxedBernoulli"):
            _relaxed_bernoulli.LogitRelaxedBernoulli = _dist.LogitRelaxedBernoulli
        _modules["torch.distributions.relaxed_bernoulli"] = _relaxed_bernoulli
        _dist.relaxed_bernoulli = _relaxed_bernoulli
    if hasattr(_dist, "RelaxedOneHotCategorical"):
        _relaxed_categorical = _types_dist.ModuleType("torch.distributions.relaxed_categorical")
        _relaxed_categorical.ExpRelaxedCategorical = _dist.ExpRelaxedCategorical
        _relaxed_categorical.RelaxedOneHotCategorical = _dist.RelaxedOneHotCategorical
        _modules["torch.distributions.relaxed_categorical"] = _relaxed_categorical
        _dist.relaxed_categorical = _relaxed_categorical
    if hasattr(_dist, "MultivariateNormal") and hasattr(_dist, "Distribution"):
        _mv_sub = ctx.registry.ensure("torch.distributions.multivariate_normal")
        _mv_sub.Distribution = _dist.Distribution
    if hasattr(_dist, "kl_divergence"):
        _kl = _types_dist.ModuleType("torch.distributions.kl")
        _native_kl = _dist.kl_divergence
        _kl._KL_REGISTRY = _KL_REGISTRY
        _kl.kl_divergence = lambda p, q, _fb=_native_kl: _kl_divergence_with_registry(p, q, _fb)
        _kl.register_kl = _register_kl
        _modules["torch.distributions.kl"] = _kl
        _dist.kl = _kl
        _dist.kl_divergence = _kl.kl_divergence
        _dist.register_kl = _register_kl
    _adapter_state = getattr(_dist, "_distribution_adapter_state", None)
    for _cls_name, _cls in (
        ("Gumbel", Gumbel),
        ("StudentT", StudentT),
        ("NegativeBinomial", NegativeBinomial),
        ("Binomial", Binomial),
        ("LKJCholesky", LKJCholesky),
    ):
        _adapted = _adapter_state.adapt(_cls) if _adapter_state is not None else _cls
        setattr(_dist, _cls_name, getattr(_dist, _cls_name, _adapted))
    _extra_dist_names = []
    for _cls_name, _mod_suffix, _cls in EXTRA_DISTRIBUTIONS + EXTRA_DISTRIBUTIONS_MV:
        _adapted = _adapter_state.adapt(_cls) if _adapter_state is not None else _cls
        if not hasattr(_dist, _cls_name):
            setattr(_dist, _cls_name, _adapted)
        _sub = ctx.registry.ensure("torch.distributions." + _mod_suffix)
        setattr(_sub, _cls_name, getattr(_dist, _cls_name))
        _modules[_sub.__name__] = _sub
        setattr(_dist, _mod_suffix, _sub)
        _extra_dist_names.append(_cls_name)
    _dist.Transform = getattr(_dist, "Transform", Transform)
    _dist.AffineTransform = getattr(_dist, "AffineTransform", AffineTransform)
    _dist.ComposeTransform = getattr(_dist, "ComposeTransform", ComposeTransform)
    _dist.ExpTransform = getattr(_dist, "ExpTransform", ExpTransform)
    _dist.PowerTransform = getattr(_dist, "PowerTransform", PowerTransform)
    _dist.SigmoidTransform = getattr(_dist, "SigmoidTransform", SigmoidTransform)
    _dist.TanhTransform = getattr(_dist, "TanhTransform", TanhTransform)
    _dist.AbsTransform = getattr(_dist, "AbsTransform", AbsTransform)
    _dist.LowerCholeskyTransform = getattr(_dist, "LowerCholeskyTransform", LowerCholeskyTransform)
    _dist.CorrCholeskyTransform = getattr(_dist, "CorrCholeskyTransform", CorrCholeskyTransform)
    _dist.identity_transform = getattr(_dist, "identity_transform", identity_transform)
    _dist.TransformedDistribution = getattr(_dist, "TransformedDistribution", TransformedDistribution)
    _dist.biject_to = biject_to
    _dist.transform_to = transform_to
    _constraint_registry = _types_dist.ModuleType("torch.distributions.constraint_registry")
    _constraint_registry.ConstraintRegistry = ConstraintRegistry
    _constraint_registry.biject_to = biject_to
    _constraint_registry.transform_to = transform_to
    _constraint_registry.__all__ = ["ConstraintRegistry", "biject_to", "transform_to"]
    _modules["torch.distributions.constraint_registry"] = _constraint_registry
    _dist.constraint_registry = _constraint_registry
    for _cls_name, _mod_suffix in (
        ("StudentT", "studentT"),
        ("NegativeBinomial", "negative_binomial"),
        ("Binomial", "binomial"),
        ("LKJCholesky", "lkj_cholesky"),
    ):
        _sub = ctx.registry.ensure("torch.distributions." + _mod_suffix)
        setattr(_sub, _cls_name, getattr(_dist, _cls_name))
        _modules[_sub.__name__] = _sub
        setattr(_dist, _mod_suffix, _sub)
    _transforms = _types_dist.ModuleType("torch.distributions.transforms")
    _transforms.Transform = _dist.Transform
    _transforms._InverseTransform = _InverseTransform
    _transforms.AffineTransform = _dist.AffineTransform
    _transforms.ComposeTransform = _dist.ComposeTransform
    _transforms.ExpTransform = _dist.ExpTransform
    _transforms.PowerTransform = _dist.PowerTransform
    _transforms.SigmoidTransform = _dist.SigmoidTransform
    _transforms.TanhTransform = _dist.TanhTransform
    _transforms.AbsTransform = _dist.AbsTransform
    _transforms.LowerCholeskyTransform = _dist.LowerCholeskyTransform
    _transforms.CorrCholeskyTransform = _dist.CorrCholeskyTransform
    for transform in (IndependentTransform, CatTransform, StackTransform, SoftmaxTransform,
                      StickBreakingTransform, PositiveDefiniteTransform):
        setattr(_dist, transform.__name__, transform)
        setattr(_transforms, transform.__name__, transform)
    _transforms.identity_transform = _dist.identity_transform
    _transforms._clipped_sigmoid = _clipped_sigmoid
    _transforms.__all__ = sorted(
        _k for _k in vars(_transforms) if not _k.startswith("_")
    )
    _modules["torch.distributions.transforms"] = _transforms
    _dist.transforms = _transforms
    _transformed = _types_dist.ModuleType("torch.distributions.transformed_distribution")
    _transformed.TransformedDistribution = _dist.TransformedDistribution
    _modules["torch.distributions.transformed_distribution"] = _transformed
    _dist.transformed_distribution = _transformed
    for _cls_name, _mod_suffix in (
        ("Gumbel", "gumbel"),
        ("RelaxedBernoulli", "relaxed_bernoulli"),
        ("RelaxedOneHotCategorical", "relaxed_categorical"),
    ):
        _sub = ctx.registry.ensure("torch.distributions." + _mod_suffix)
        setattr(_sub, _cls_name, getattr(_dist, _cls_name))
        _modules[_sub.__name__] = _sub
        setattr(_dist, _mod_suffix, _sub)
    register_api_bindings(_dist, "torch.distributions",
        tuple(name for name in ("Gumbel", "RelaxedBernoulli", "RelaxedOneHotCategorical",
                                "StudentT", "NegativeBinomial", "Binomial", "LKJCholesky",
                                "Transform", "AffineTransform", "ComposeTransform",
                                "TransformedDistribution", "ExponentialFamily",
                                "Normal", "Uniform", "Distribution", "Bernoulli", "Beta",
                                "Categorical", "Dirichlet", "Exponential", "Gamma", "Geometric",
                                "Independent", "LogNormal", "LogisticNormal", "MultivariateNormal",
                                "OneHotCategorical", "Poisson", "Wishart") + tuple(_extra_dist_names)
              if hasattr(_dist, name)),
        Fidelity.APPROXIMATE,
        "Native distributions retain their backend limits; sampling fallbacks clamp random values and have limited validation")
    register_api_bindings(_dist.transforms, "torch.distributions.transforms",
        ("Transform", "AffineTransform", "ComposeTransform", "ExpTransform", "PowerTransform",
         "SigmoidTransform", "TanhTransform", "AbsTransform", "LowerCholeskyTransform",
         "CorrCholeskyTransform", "IndependentTransform", "SoftmaxTransform",
         "StickBreakingTransform", "PositiveDefiniteTransform", "CatTransform", "StackTransform",
         "identity_transform"),
        Fidelity.APPROXIMATE, "Bijective transform surface over native tensor arithmetic")
    register_api_bindings(_dist.transformed_distribution, "torch.distributions.transformed_distribution",
        ("TransformedDistribution",),
        Fidelity.APPROXIMATE, "Transformed distribution surface over native tensor arithmetic")
    register_api_bindings(_dist.constraints, "torch.distributions.constraints", ("Constraint",),
        Fidelity.APPROXIMATE, "Constraint checks use native tensor operations")
    for class_name in (
        "Distribution", "Normal", "Uniform", "Bernoulli", "Beta", "Binomial", "Categorical",
        "Dirichlet", "Exponential", "Gamma", "Geometric", "Independent", "LKJCholesky",
        "LogNormal", "LogisticNormal", "MultivariateNormal",
        "OneHotCategorical", "Poisson", "Wishart",
        "Gumbel", "RelaxedBernoulli", "RelaxedOneHotCategorical",
    ) + tuple(_extra_dist_names):
        distribution_type = getattr(_dist, class_name, None)
        if distribution_type is not None:
            register_api_bindings(distribution_type, "torch.distributions." + class_name,
                ("__init__", "sample", "rsample", "log_prob", "prob", "entropy", "cdf",
                 "icdf", "mean", "variance", "stddev", "loc", "scale", "expand",
                 "enumerate_support"), Fidelity.APPROXIMATE,
                "Module-owned adapter applies frontend dtype/sampling policy to native "
                "distribution mathematics; native validation and backend limitations remain")
    register_api_bindings(_dist, "torch.distributions",
        ("kl_divergence", "broadcast_all", "simple_presum"), Fidelity.APPROXIMATE,
        "Native distribution mathematics under the active Tensor frontend scope; "
        "native argument and distribution-pair restrictions remain")
    register_api_bindings(_dist_utils, "torch.distributions.utils",
        ("broadcast_all", "clamp_probs", "is_tensor_like", "lazy_property",
         "logits_to_probs", "probs_to_logits", "tril_matrix_to_vec", "vec_to_tril_matrix"),
        Fidelity.APPROXIMATE, "Shared native distribution utilities with frontend Tensor results")
    if hasattr(_dist, "kl"):
        register_api_bindings(_dist.kl, "torch.distributions.kl",
            ("kl_divergence", "register_kl"),
            Fidelity.APPROXIMATE, "Shared native KL implementation and custom KL registry")


def install_parity(ctx):
    distributions = getattr(ctx.jittor_module, "distributions", None)
    if distributions is not None and hasattr(distributions, "Geometric"):
        geometric = ctx.registry.ensure("torch.distributions.geometric")
        geometric.Geometric = distributions.Geometric
        distributions.geometric = geometric
