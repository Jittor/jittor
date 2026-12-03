"""Distribution installation binds stable implementation owners and module paths."""
import types as _types_dist
from ..distribution_api import (
    CONSTRAINTS, _Constraint, _InverseTransform, AffineTransform, Binomial,
    ComposeTransform, Gumbel, LKJCholesky, NegativeBinomial, RelaxedBernoulli,
    RelaxedOneHotCategorical, StudentT, Transform, TransformedDistribution,
)
from ..distribution_extra import EXTRA_DISTRIBUTIONS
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


def probs_to_logits(probs, is_binary=False):
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    dt = dtype_name(probs.dtype)
    eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)
    ps_clamped = jt.clamp(probs, min_v=eps, max_v=1.0 - eps)
    if is_binary:
        return jt.log(ps_clamped) - jt.log1p(-ps_clamped)
    return jt.log(ps_clamped)


class TanhTransform(Transform):
    """Transform via the mapping ``y = tanh(x)``."""
    domain = CONSTRAINTS["real"]
    codomain = CONSTRAINTS["interval"] if "interval" in CONSTRAINTS else CONSTRAINTS["real"]
    bijective = True
    sign = +1

    def _call(self, x):
        import jittor as jt
        return jt.tanh(x)

    def _inverse(self, y):
        import jittor as jt
        import numpy as np
        from jittor._core.dtypes import dtype_name
        dt = dtype_name(y.dtype)
        eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)
        y_c = jt.clamp(y, min_v=-1.0 + eps, max_v=1.0 - eps)
        return 0.5 * (jt.log1p(y_c) - jt.log1p(-y_c))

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


def _clipped_sigmoid(x):
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    dt = dtype_name(x.dtype)
    eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)
    return jt.clamp(jt.sigmoid(x), min_v=eps, max_v=1.0 - eps)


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
            return jt.sign(self.exponent)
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
        import numpy as np
        from jittor._core.dtypes import dtype_name
        dt = dtype_name(y.dtype)
        eps = float(np.finfo(np.float64 if dt == "float64" else np.float32).eps)
        y_c = jt.clamp(y, min_v=eps, max_v=1.0 - eps)
        return jt.log(y_c) - jt.log1p(-y_c)

    def log_abs_det_jacobian(self, x, y):
        import jittor as jt
        return -jt.nn.softplus(-x) - jt.nn.softplus(x)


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
    _modules["torch.distributions.utils"] = _dist_utils
    _dist.utils = _dist_utils
    for _cls_name, _mod_suffix in (
        ("Distribution", "distribution"),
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
        ("RelaxedBernoulli", RelaxedBernoulli),
        ("RelaxedOneHotCategorical", RelaxedOneHotCategorical),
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
    _dist.TransformedDistribution = getattr(_dist, "TransformedDistribution", TransformedDistribution)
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
    _transforms._clipped_sigmoid = _clipped_sigmoid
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
                                "TransformedDistribution",
                                "Normal", "Uniform", "Distribution", "Bernoulli", "Beta",
                                "Categorical", "Dirichlet", "Exponential", "Gamma", "Geometric",
                                "Independent", "LogNormal", "LogisticNormal", "MultivariateNormal",
                                "OneHotCategorical", "Poisson", "Wishart") + tuple(_extra_dist_names)
              if hasattr(_dist, name)),
        Fidelity.APPROXIMATE,
        "Native distributions retain their backend limits; sampling fallbacks clamp random values and have limited validation")
    register_api_bindings(_dist.transforms, "torch.distributions.transforms",
        ("Transform", "AffineTransform", "ComposeTransform", "ExpTransform", "PowerTransform", "SigmoidTransform", "TanhTransform"),
        Fidelity.APPROXIMATE, "Bijective transform surface over native tensor arithmetic")
    register_api_bindings(_dist.transformed_distribution, "torch.distributions.transformed_distribution",
        ("TransformedDistribution",),
        Fidelity.APPROXIMATE, "Transformed distribution surface over native tensor arithmetic")
    register_api_bindings(_dist.constraints, "torch.distributions.constraints", ("Constraint",),
        Fidelity.APPROXIMATE, "Legacy permissive constraint objects do not validate mathematical support")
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
        ("broadcast_all", "lazy_property", "logits_to_probs", "probs_to_logits"),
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
