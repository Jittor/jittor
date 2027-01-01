"""Explicit distribution method/constructor adapters with per-frontend state."""
import inspect
import pickle
import threading
from types import MethodType
from typing import Any, cast

from .distribution_family import ExponentialFamilyMethods, family_members
from .frontend import tensor_frontend


TENSOR_PARAMETERS = frozenset({
    "mu", "sigma", "loc", "scale", "low", "high", "concentration",
    "concentration0", "concentration1", "rate", "probs", "logits",
    "p", "temperature", "covariance_matrix",
    "precision_matrix", "scale_tril",
})

WISHART_MATRIX_PARAMETERS = ("covariance_matrix", "precision_matrix", "scale_tril")


def has_trainable_parameter(value, state, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, state.tensor_type):
        return bool(value.requires_grad)
    if isinstance(value, state.native.Distribution):
        return any(has_trainable_parameter(item, state, seen) for item in vars(value).values())
    if isinstance(value, (tuple, list)):
        return any(has_trainable_parameter(item, state, seen) for item in value)
    return value is not None and not isinstance(value, (bool, int, float, complex, str))


def normal_loc(instance):
    return instance.mu


def set_normal_loc(instance, value):
    instance.mu = value


def normal_scale(instance):
    return instance.sigma


def set_normal_scale(instance, value):
    instance.sigma = value


def resolve_distribution_member(class_name, name, role):
    import jittor as jt
    from .context import get_install_context
    namespace = get_install_context(jt).target_namespace.distributions
    owner = getattr(namespace, class_name)
    member = inspect.getattr_static(owner, name)
    return getattr(member, role) if role else member


class DistributionMethod:
    """Descriptor whose execution implementation is this module-owned class."""

    def __init__(self, state, implementation, name, role=""):
        self.state = state
        self.implementation = implementation
        self.__name__ = name
        self.role = role
        self.owner = None
        self.__doc__ = implementation.__doc__
        self.__signature__ = inspect.signature(implementation)

    def __get__(self, instance, owner=None):
        return self if instance is None else MethodType(self, instance)

    def __call__(_adapter, *args, **kwargs):
        state = _adapter.state
        instance = args[0] if args else kwargs.get("self")
        native = state.native
        reference = None
        inst_dict = getattr(instance, "__dict__", {}) if instance is not None else {}
        if isinstance(instance, native.MultivariateNormal):
            reference = inst_dict.get("_loc", inst_dict.get("loc"))
        elif isinstance(instance, (native.Gamma, native.GammaDistribution, native.Dirichlet)):
            reference = inst_dict.get("_concentration", inst_dict.get("concentration"))
        elif isinstance(instance, native.Beta):
            reference = inst_dict.get("_concentration1", inst_dict.get("concentration1"))
        elif isinstance(instance, native.Wishart):
            reference = next(
                (inst_dict.get(k) for k in ("scale_tril", "covariance_matrix", "precision_matrix")
                 if inst_dict.get(k) is not None),
                None,
            )
        elif isinstance(instance, state.relaxed_types):
            reference = inst_dict.get(
                "_logits", inst_dict.get("logits", inst_dict.get("_probs", inst_dict.get("probs")))
            )
        elif isinstance(instance, (native.Categorical, native.OneHotCategorical)):
            reference = inst_dict.get(
                "_probs", inst_dict.get("probs", inst_dict.get("_logits", inst_dict.get("logits")))
            )
        if reference is None and inst_dict:
            for attr in (
                "_loc", "loc", "mu", "_probs", "probs", "_logits", "logits", "rate",
                "_scale", "scale", "low", "_concentration", "concentration",
                "_concentration1", "concentration1", "_concentration0", "concentration0",
                "cov_diag", "df", "alpha", "temperature",
            ):
                cand = inst_dict.get(attr)
                if isinstance(cand, state.tensor_type):
                    reference = cand
                    break
        scalar_params = inst_dict.get("_torch_scalar_params") if inst_dict else None
        arg_ref = None
        if scalar_params:
            for item in args[1:]:
                if isinstance(item, state.tensor_type):
                    arg_ref = item
                    break
            if arg_ref is None:
                for item in kwargs.values():
                    if isinstance(item, state.tensor_type):
                        arg_ref = item
                        break
        saved_attrs = None
        if (scalar_params and arg_ref is not None and reference is not None
                and arg_ref.device != reference.device):
            saved_attrs = {}
            target_dev = arg_ref.device
            candidate_keys = set(scalar_params)
            if isinstance(instance, native.Bernoulli):
                candidate_keys.update(("_probs", "_logits"))
            for key in candidate_keys:
                if key in inst_dict and isinstance(inst_dict[key], state.tensor_type):
                    old_val = inst_dict[key]
                    if old_val.device != target_dev:
                        saved_attrs[key] = old_val
                        inst_dict[key] = old_val.to(target_dev)
            if saved_attrs:
                reference = arg_ref
        is_expand = (_adapter.__name__ == "expand")
        prev_val = inst_dict.get("_torch_validate_args", None) if is_expand else None
        if is_expand:
            _EXPAND_STATE.depth = getattr(_EXPAND_STATE, "depth", 0) + 1
        try:
            with tensor_frontend(state.tensor_type, like=reference):
                result = _adapter.implementation(*args, **kwargs)
                if (_adapter.implementation.__name__ == "rsample"
                        and isinstance(result, state.tensor_type)
                        and not has_trainable_parameter(instance, state)):
                    result = result.stop_grad()
                if is_expand and prev_val is not None and isinstance(result, native.Distribution):
                    result.__dict__["_torch_validate_args"] = prev_val
                    result._validate_args = prev_val
                return result
        finally:
            if is_expand:
                _EXPAND_STATE.depth = max(0, getattr(_EXPAND_STATE, "depth", 1) - 1)
            if saved_attrs:
                inst_dict.update(saved_attrs)

    def __reduce__(self):
        key = (cast(Any, self.owner).__name__, self.__name__, self.role)
        if resolve_distribution_member(*key) is not self:
            raise pickle.PicklingError("distribution member is not the currently published owner")
        return resolve_distribution_member, key




_EXPAND_STATE = threading.local()


def _param_violates(value, check_scalar, check_tensor):
    if value is None:
        return False
    if isinstance(value, (int, float, bool)):
        return bool(check_scalar(value))
    if getattr(value, "_is_meta", False):
        return False
    if hasattr(value, "numel"):
        if int(value.numel()) == 0:
            return False
        bad = check_tensor(value)
        return bool(bad.any().item())
    if isinstance(value, (list, tuple)):
        return any(_param_violates(v, check_scalar, check_tensor) for v in value)
    import numpy as _np
    if isinstance(value, _np.ndarray):
        if value.size == 0:
            return False
        import jittor as jt
        return _param_violates(jt.array(value), check_scalar, check_tensor)
    return False


def _is_nonneg_int_scalar(v):
    import math
    return not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 and float(v) == math.floor(float(v))


def _is_nonneg_int_tensor(t):
    import jittor as jt
    from jittor._core.dtypes import dtype_name as _dt_name
    if _dt_name(t.dtype) == "bool":
        return jt.zeros_like(t).bool()
    if t.dtype.is_int():
        return t >= 0
    return jt.isfinite(t) & (t >= 0.0) & (t == jt.floor(t))


def _check_real(val, param, dist_name):
    if _param_violates(val, lambda v: v != v, lambda t: ~(t == t)):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy the constraint Real()"
        )


def _check_positive(val, param, dist_name):
    if _param_violates(val, lambda v: not (v > 0), lambda t: ~(t > 0)):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy "
            f"the constraint GreaterThan(lower_bound=0.0)"
        )


def _check_nonnegative(val, param, dist_name):
    if _param_violates(val, lambda v: not (v >= 0), lambda t: ~(t >= 0)):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy "
            f"the constraint GreaterThanEq(lower_bound=0.0)"
        )


def _check_interval(val, param, dist_name, lo, hi, *, lo_closed=True, hi_closed=True):
    def _sc(v):
        ok_lo = (v >= lo) if lo_closed else (v > lo)
        ok_hi = (v <= hi) if hi_closed else (v < hi)
        return not (ok_lo and ok_hi)
    def _tn(t):
        ok_lo = (t >= lo) if lo_closed else (t > lo)
        ok_hi = (t <= hi) if hi_closed else (t < hi)
        return ~(ok_lo & ok_hi)
    if _param_violates(val, _sc, _tn):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy "
            f"the constraint Interval(lower_bound={lo}, upper_bound={hi})"
        )


def _check_greater_than(val, param, dist_name, lower_bound):
    _check_interval(val, param, dist_name, lower_bound, float("inf"), lo_closed=False)


def _check_positive_definite(val, param, dist_name):
    if val is None or getattr(val, "_is_meta", False):
        return
    t = _as_validation_var(val)
    if t is None:
        return
    if int(t.ndim) < 2 or int(t.shape[-1]) != int(t.shape[-2]):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy positive_definite"
        )
    import jittor as jt
    symmetric = t == t.transpose(-2, -1)
    if bool((~symmetric).any().item()):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy positive_definite"
        )
    eigenvalues = jt.linalg.eigvalsh(t)
    if bool((~(eigenvalues > 0.0)).any().item()):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy positive_definite"
        )


def _check_lower_cholesky(val, param, dist_name):
    if val is None or getattr(val, "_is_meta", False):
        return
    t = _as_validation_var(val)
    if t is None:
        return
    if int(t.ndim) < 2 or int(t.shape[-1]) != int(t.shape[-2]):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy lower_cholesky"
        )
    import jittor as jt
    diagonal = jt.diagonal(t, dim1=-2, dim2=-1)
    lower = (t == jt.tril(t)).all(dim=-1).all(dim=-1)
    if bool((~(lower & (diagonal > 0.0).all(dim=-1))).any().item()):
        raise ValueError(
            f"Expected parameter {param} of distribution {dist_name} to satisfy lower_cholesky"
        )


def _as_validation_var(value):
    import jittor as jt
    import numpy as _np
    if isinstance(value, jt.Var):
        return value
    if isinstance(value, (_np.ndarray, list, tuple)):
        return jt.array(value)
    return None


def _check_categorical_probs(probs, dist_name):
    import jittor as jt
    if probs is None:
        return
    if isinstance(probs, (int, float, bool)):
        raise ValueError("`probs` parameter must be at least one-dimensional.")
    if getattr(probs, "_is_meta", False):
        return
    t = _as_validation_var(probs)
    if t is None:
        return
    if int(t.ndim) < 1:
        raise ValueError("`probs` parameter must be at least one-dimensional.")
    if int(t.numel()) == 0:
        if int(t.shape[-1]) == 0:
            raise ValueError(f"Expected parameter probs of distribution {dist_name} to satisfy Simplex()")
        return
    if bool((~((t >= 0.0) & jt.isfinite(t))).any().item()):
        raise ValueError(f"Expected parameter probs of distribution {dist_name} to satisfy Simplex()")
    if bool((~(t.sum(dim=-1) > 0.0)).any().item()):
        raise ValueError(f"Expected parameter probs of distribution {dist_name} to satisfy Simplex()")


def _check_categorical_logits(logits, dist_name):
    import jittor as jt
    if logits is None:
        return
    if isinstance(logits, (int, float, bool)):
        raise ValueError("`logits` parameter must be at least one-dimensional.")
    if getattr(logits, "_is_meta", False):
        return
    t = _as_validation_var(logits)
    if t is None:
        return
    if int(t.ndim) < 1:
        raise ValueError("`logits` parameter must be at least one-dimensional.")
    if int(t.numel()) == 0:
        if int(t.shape[-1]) == 0:
            raise ValueError(f"Expected parameter logits of distribution {dist_name} to satisfy Real()")
        return
    if bool((jt.isnan(t) | (t == float("inf"))).any().item()):
        raise ValueError(f"Expected parameter logits of distribution {dist_name} to satisfy Real()")
    if bool((t == float("-inf")).all(dim=-1).any().item()):
        raise ValueError(f"Expected parameter logits of distribution {dist_name} to satisfy Real()")


def _validated_ctor_set(native):
    from .distribution_api import Binomial, Gumbel, NegativeBinomial, StudentT
    from .distribution_extra import (
        Cauchy, Chi2, FisherSnedecor, HalfCauchy, HalfNormal, InverseGamma,
        Kumaraswamy, Laplace,
    )
    from .distribution_extra_mv import LowRankMultivariateNormal, Pareto, VonMises, Weibull, Multinomial
    ctors = [
        native.Normal.__init__,
        native.Uniform.__init__,
        native.Bernoulli.__init__,
        native.LogitRelaxedBernoulli.__init__,
        native.ExpRelaxedCategorical.__init__,
        native.Exponential.__init__,
        native.Categorical.__init__,
        native.OneHotCategorical.__init__,
        native.Dirichlet.__init__,
        native.Geometric.__init__,
        native.Beta.__init__,
        native.Gamma.__init__,
        native.Poisson.__init__,
        Binomial.__init__,
        NegativeBinomial.__init__,
        StudentT.__init__,
        Chi2.__init__,
        FisherSnedecor.__init__,
        Cauchy.__init__,
        HalfCauchy.__init__,
        HalfNormal.__init__,
        InverseGamma.__init__,
        Kumaraswamy.__init__,
        Laplace.__init__,
        LowRankMultivariateNormal.__init__,
        Pareto.__init__,
        VonMises.__init__,
        Weibull.__init__,
        Gumbel.__init__,
        native.LogNormal.__init__,
        native.LogisticNormal.__init__,
        native.Wishart.__init__,
        Multinomial.__init__,
    ]
    if hasattr(native, "GammaDistribution"):
        ctors.append(native.GammaDistribution.__init__)
    return tuple(ctors)


def _validate_distribution_params(native, original, arguments):
    from .distribution_api import Binomial, Gumbel, NegativeBinomial, StudentT
    from .distribution_extra import (
        Cauchy, Chi2, FisherSnedecor, HalfCauchy, HalfNormal, InverseGamma,
        Kumaraswamy, Laplace,
    )
    from .distribution_extra_mv import LowRankMultivariateNormal, Pareto, VonMises, Weibull, Multinomial
    if original is native.Normal.__init__:
        _check_real(arguments.get("mu"), "loc", "Normal")
        _check_positive(arguments.get("sigma"), "scale", "Normal")
    elif original is native.Uniform.__init__:
        low, high = arguments.get("low"), arguments.get("high")
        if low is not None and high is not None:
            if isinstance(low, (int, float, bool)) and isinstance(high, (int, float, bool)):
                if not (high > low):
                    raise ValueError("Uniform requires high > low")
            elif not (getattr(low, "_is_meta", False) or getattr(high, "_is_meta", False)):
                bad = ~(high > low)
                if hasattr(bad, "numel") and int(bad.numel()) > 0 and bool(bad.any().item()):
                    raise ValueError("Uniform requires high > low")
    elif original in (native.Bernoulli.__init__, native.LogitRelaxedBernoulli.__init__):
        name = "Bernoulli" if original is native.Bernoulli.__init__ else "LogitRelaxedBernoulli"
        _check_interval(arguments.get("probs"), "probs", name, 0.0, 1.0)
        _check_real(arguments.get("logits"), "logits", name)
    elif original is native.Exponential.__init__:
        _check_positive(arguments.get("rate"), "rate", "Exponential")
    elif original in (native.Categorical.__init__, native.OneHotCategorical.__init__,
                      native.ExpRelaxedCategorical.__init__):
        name = original.__qualname__.split(".")[-2]
        probs, logits = arguments.get("probs"), arguments.get("logits")
        if (probs is None) == (logits is None):
            raise ValueError("Either `probs` or `logits` must be specified, but not both.")
        _check_categorical_probs(probs, name)
        _check_categorical_logits(logits, name)
    elif original is native.Dirichlet.__init__:
        conc = arguments.get("concentration")
        t_conc = _as_validation_var(conc)
        if isinstance(conc, (int, float, bool)) or (t_conc is not None and int(t_conc.ndim) < 1):
            raise ValueError("`concentration` parameter must be at least one-dimensional.")
        _check_positive(conc, "concentration", "Dirichlet")
    elif original is native.Geometric.__init__:
        p_val = arguments.get("probs") if arguments.get("probs") is not None else arguments.get("p")
        _check_interval(p_val, "probs", "Geometric", 0.0, 1.0, lo_closed=False, hi_closed=True)
        _check_real(arguments.get("logits"), "logits", "Geometric")
    elif original is native.Beta.__init__:
        _check_positive(arguments.get("concentration1"), "concentration1", "Beta")
        _check_positive(arguments.get("concentration0"), "concentration0", "Beta")
    elif original is native.Gamma.__init__ or (
        hasattr(native, "GammaDistribution") and original is native.GammaDistribution.__init__
    ):
        _check_positive(arguments.get("concentration"), "concentration", "Gamma")
        _check_positive(arguments.get("rate"), "rate", "Gamma")
    elif original is native.Poisson.__init__:
        _check_nonnegative(arguments.get("rate"), "rate", "Poisson")
    elif original is Binomial.__init__:
        tc = arguments.get("total_count")
        if _param_violates(tc, lambda v: not _is_nonneg_int_scalar(v), lambda t: ~_is_nonneg_int_tensor(t)):
            raise ValueError(
                "Expected parameter total_count of distribution Binomial to satisfy "
                "the constraint IntegerGreaterThan(lower_bound=0)"
            )
        _check_interval(arguments.get("probs"), "probs", "Binomial", 0.0, 1.0)
        _check_real(arguments.get("logits"), "logits", "Binomial")
    elif original is NegativeBinomial.__init__:
        _check_nonnegative(arguments.get("total_count"), "total_count", "NegativeBinomial")
        _check_interval(arguments.get("probs"), "probs", "NegativeBinomial", 0.0, 1.0, lo_closed=True, hi_closed=False)
        _check_real(arguments.get("logits"), "logits", "NegativeBinomial")
    elif original is StudentT.__init__:
        _check_positive(arguments.get("df"), "df", "StudentT")
        _check_real(arguments.get("loc"), "loc", "StudentT")
        _check_positive(arguments.get("scale"), "scale", "StudentT")
    elif original is FisherSnedecor.__init__:
        _check_positive(arguments.get("df1"), "df1", "FisherSnedecor")
        _check_positive(arguments.get("df2"), "df2", "FisherSnedecor")
    elif original is Chi2.__init__:
        _check_positive(arguments.get("df"), "df", "Chi2")
    elif original is Cauchy.__init__:
        _check_real(arguments.get("loc"), "loc", "Cauchy")
        _check_positive(arguments.get("scale"), "scale", "Cauchy")
    elif original is HalfCauchy.__init__:
        _check_positive(arguments.get("scale"), "scale", "HalfCauchy")
    elif original is HalfNormal.__init__:
        _check_positive(arguments.get("scale"), "scale", "HalfNormal")
    elif original is InverseGamma.__init__:
        _check_positive(arguments.get("concentration"), "concentration", "InverseGamma")
        _check_positive(arguments.get("rate"), "rate", "InverseGamma")
    elif original is Kumaraswamy.__init__:
        _check_positive(arguments.get("concentration1"), "concentration1", "Kumaraswamy")
        _check_positive(arguments.get("concentration0"), "concentration0", "Kumaraswamy")
    elif original is Laplace.__init__:
        _check_real(arguments.get("loc"), "loc", "Laplace")
        _check_positive(arguments.get("scale"), "scale", "Laplace")
    elif original is Pareto.__init__:
        _check_positive(arguments.get("scale"), "scale", "Pareto")
        _check_positive(arguments.get("alpha"), "alpha", "Pareto")
    elif original is VonMises.__init__:
        _check_real(arguments.get("loc"), "loc", "VonMises")
        _check_positive(arguments.get("concentration"), "concentration", "VonMises")
    elif original is Weibull.__init__:
        _check_positive(arguments.get("scale"), "scale", "Weibull")
        _check_positive(arguments.get("concentration"), "concentration", "Weibull")
    elif original is native.LogNormal.__init__:
        _check_real(arguments.get("loc"), "loc", "LogNormal")
        _check_positive(arguments.get("scale"), "scale", "LogNormal")
    elif original is native.LogisticNormal.__init__:
        _check_real(arguments.get("loc"), "loc", "LogisticNormal")
        _check_positive(arguments.get("scale"), "scale", "LogisticNormal")
    elif original is Gumbel.__init__:
        _check_real(arguments.get("loc"), "loc", "Gumbel")
        _check_positive(arguments.get("scale"), "scale", "Gumbel")
    elif original is LowRankMultivariateNormal.__init__:
        _check_real(arguments.get("loc"), "loc", "LowRankMultivariateNormal")
        _check_real(arguments.get("cov_factor"), "cov_factor", "LowRankMultivariateNormal")
        _check_positive(arguments.get("cov_diag"), "cov_diag", "LowRankMultivariateNormal")
    elif original is Multinomial.__init__:
        _check_nonnegative(arguments.get("total_count"), "total_count", "Multinomial")
        _check_categorical_probs(arguments.get("probs"), "Multinomial")
        _check_categorical_logits(arguments.get("logits"), "Multinomial")
    elif original is native.Wishart.__init__:
        matrices = (
            ("covariance_matrix", arguments.get("covariance_matrix")),
            ("precision_matrix", arguments.get("precision_matrix")),
            ("scale_tril", arguments.get("scale_tril")),
        )
        matrix_name, matrix = next((name, value) for name, value in matrices if value is not None)
        rank = int(matrix.shape[-1])
        _check_greater_than(arguments.get("df"), "df", "Wishart", rank - 1)
        if matrix_name == "scale_tril":
            _check_lower_cholesky(matrix, matrix_name, "Wishart")
        else:
            _check_positive_definite(matrix, matrix_name, "Wishart")


_REFERENCE_PARAMS = TENSOR_PARAMETERS | frozenset({"df", "df1", "df2", "total_count"})


def _set_default_validate_args(cls, value):
    if value not in (True, False):
        raise ValueError("Expected bool, got %r" % (value,))
    cls._validate_args = bool(value)


def _default_validate_args(state, instance):
    dist_mod = getattr(state.target, "distributions", None)
    front_base = getattr(dist_mod, "Distribution", None) if dist_mod is not None else None
    for cls in (type(instance), front_base):
        if cls is not None and "_validate_args" in vars(cls):
            return bool(vars(cls)["_validate_args"])
    return True


class DistributionConstructor(DistributionMethod):
    def __call__(_adapter, instance, *args, **kwargs):
        state = _adapter.state
        original = _adapter.implementation
        signature = _adapter.__signature__
        if original is state.native.Normal.__init__:
            kwargs = dict(kwargs)
            for public, internal in (("loc", "mu"), ("scale", "sigma")):
                if public in kwargs:
                    if internal in kwargs:
                        raise TypeError("received both %s and %s" % (public, internal))
                    kwargs[internal] = kwargs.pop(public)
        validated_ctors = _validated_ctor_set(state.native)
        validate_args = None
        if "validate_args" in kwargs and "validate_args" not in signature.parameters:
            kwargs = dict(kwargs)
            validate_args = kwargs.pop("validate_args")
            if original not in validated_ctors and validate_args not in (None, False):
                raise NotImplementedError("this native distribution does not implement validate_args=True")
        bound = signature.bind(instance, *args, **kwargs)
        if "validate_args" in signature.parameters:
            validate_args = bound.arguments.get("validate_args")
        reference = None
        if original is state.native.Wishart.__init__:
            matrices = (bound.arguments.get(name) for name in WISHART_MATRIX_PARAMETERS)
            reference = next((arg for arg in matrices if isinstance(arg, state.tensor_type)), None)
        if reference is None:
            reference = next(
                (arg for name, arg in bound.arguments.items()
                 if name in _REFERENCE_PARAMS and isinstance(arg, state.tensor_type)),
                None,
            )
        expanding = getattr(_EXPAND_STATE, "depth", 0) > 0
        should_validate = False if expanding else (
            _default_validate_args(state, instance) if validate_args is None else bool(validate_args)
        )
        scalar_param_names = []
        with tensor_frontend(state.tensor_type, like=reference):
            for name, value in tuple(bound.arguments.items()):
                if name not in TENSOR_PARAMETERS or value is None:
                    continue
                if isinstance(value, (int, float, bool)):
                    scalar_param_names.append(name)
                if isinstance(value, (int, float, bool)) and reference is not None:
                    dev = reference.device
                    dtype = reference.dtype if reference.is_floating_point() else (
                        state.target.get_default_dtype() if isinstance(value, (int, float)) else None
                    )
                else:
                    dev = None
                    dtype = state.target.get_default_dtype() if isinstance(value, (int, float)) else None
                if dev is None:
                    bound.arguments[name] = state.target.as_tensor(value, dtype=dtype)
                else:
                    bound.arguments[name] = state.target.as_tensor(value, dtype=dtype, device=dev)
            if original in (state.native.Categorical.__init__, state.native.OneHotCategorical.__init__):
                if (bound.arguments.get("probs") is None) == (bound.arguments.get("logits") is None):
                    raise ValueError("Either `probs` or `logits` must be specified, but not both.")
            if (bound.arguments.get("probs") is not None
                    and bound.arguments.get("logits") is not None):
                raise ValueError("Either `probs` or `logits` must be specified, but not both.")
            if original in validated_ctors and should_validate:
                _validate_distribution_params(state.native, original, bound.arguments)
            result = original(*bound.args, **bound.kwargs)
        if not expanding:
            instance.__dict__["_torch_validate_args"] = should_validate
            instance._validate_args = should_validate
        if reference is None and scalar_param_names:
            instance.__dict__["_torch_scalar_params"] = tuple(scalar_param_names)
        return result


class DistributionAdapterState:
    """Configuration and class identities belonging to exactly one frontend."""

    def __init__(self, native, target):
        self.native = native
        self.target = target
        self.tensor_type = target.Var
        self.adapters = {}
        self.relaxed_types = tuple(
            cls for cls in (
                getattr(native, "LogitRelaxedBernoulli", None),
                getattr(native, "RelaxedBernoulli", None),
                getattr(native, "ExpRelaxedCategorical", None),
                getattr(native, "RelaxedOneHotCategorical", None),
            ) if cls is not None
        )

    @property
    def exponential_family(self):
        if not hasattr(self, "_family"):
            self._family = type("ExponentialFamily", (
                ExponentialFamilyMethods, self.adapt(self.native.Distribution),
            ), {"__module__": "torch.distributions.exp_family",
                "__doc__": ExponentialFamilyMethods.__doc__, "_frontend": self.target})
        return self._family

    def adapt(self, original):
        if original in self.adapters:
            return self.adapters[original]
        bases = (original,)
        # Chi2 inherits the public family through the adapted Gamma class.
        from .distribution_extra import ContinuousBernoulli
        family = original in (
            self.native.Normal, self.native.Bernoulli, self.native.Beta,
            self.native.Dirichlet, self.native.Exponential, self.native.Gamma,
            self.native.Poisson, self.native.Wishart, ContinuousBernoulli,
        )
        if family:
            bases += (self.exponential_family,)
        elif original is not self.native.Distribution:
            bases += tuple(self.adapt(base) for base in original.__bases__
                           if issubclass(base, self.native.Distribution))
        constructor = DistributionConstructor(self, original.__init__, "__init__")
        owned = [constructor]
        attributes = {"__module__": "torch.distributions", "__init__": constructor}
        # Dynamically constructed classes do not inherit class docstrings.
        # When the native class is undocumented, expose the actual constructor.
        doc = original.__doc__
        if not doc or not doc.strip():
            signature = constructor.__signature__
            params = list(signature.parameters.values())[1:]
            doc = f"{original.__name__}{signature.replace(parameters=params)}\n\n" \
                  f"Distribution backed by {original.__module__}.{original.__qualname__}."
        attributes["__doc__"] = doc
        if original is self.native.Distribution:
            attributes["_validate_args"] = True
            attributes["set_default_validate_args"] = classmethod(_set_default_validate_args)
        if original is self.native.Normal:
            attributes["loc"] = property(normal_loc, set_normal_loc)
            attributes["scale"] = property(normal_scale, set_normal_scale)
        if family:
            attributes.update(family_members(self.native, original))
        for name in dir(original):
            if name.startswith("_"):
                continue
            descriptor = inspect.getattr_static(original, name)
            if isinstance(descriptor, property):
                accessors = []
                for role in ("fget", "fset", "fdel"):
                    function = getattr(descriptor, role)
                    adapted = DistributionMethod(self, function, name, role) if function else None
                    accessors.append(adapted)
                    if adapted is not None:
                        cast(Any, owned).append(adapted)
                attributes[name] = cast(Any, property)(*accessors, doc=descriptor.__doc__)
            elif inspect.isfunction(descriptor):
                adapted = DistributionMethod(self, descriptor, name)
                attributes[name] = adapted
                cast(Any, owned).append(adapted)
            elif isinstance(descriptor, (dict, list, set)):
                attributes[name] = descriptor.copy()
        result = type(original.__name__, bases, attributes)
        for implementation in owned:
            implementation.owner = result
        self.adapters[original] = result
        return result
