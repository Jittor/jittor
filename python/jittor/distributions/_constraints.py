# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


import types


class _Constraint:
    is_discrete = False
    event_dim = 0

    def __init__(self, *args, **kwargs):
        pass

    def check(self, value):
        raise NotImplementedError


class _Real(_Constraint):
    def check(self, value):
        return value == value  # Both infinities are real, NaN is not.


class _Boolean(_Constraint):
    is_discrete = True

    def check(self, value):
        return (value == 0) | (value == 1)


class _IntegerGreaterThan(_Constraint):
    is_discrete = True

    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        return (value >= self.lower_bound) & (value % 1 == 0)


class _IndependentConstraint(_Constraint):
    """Reduce the rightmost batch dimensions of a constraint to one event."""

    def __init__(self, base_constraint, reinterpreted_batch_ndims):
        if not isinstance(base_constraint, _Constraint):
            raise AssertionError("expected a Constraint instance")
        if not isinstance(reinterpreted_batch_ndims, int) or reinterpreted_batch_ndims < 0:
            raise AssertionError("expected a nonnegative number of batch dimensions")
        self.base_constraint = base_constraint
        self.reinterpreted_batch_ndims = reinterpreted_batch_ndims

    @property
    def event_dim(self):
        return self.base_constraint.event_dim + self.reinterpreted_batch_ndims

    @property
    def is_discrete(self):
        return self.base_constraint.is_discrete

    def check(self, value):
        valid = self.base_constraint.check(value)
        if valid.ndim < self.reinterpreted_batch_ndims:
            raise ValueError(f"Expected value.dim() >= {self.event_dim} but got {value.ndim}")
        for _ in range(self.reinterpreted_batch_ndims):
            valid = valid.all(dim=-1)
        return valid


class MixtureSameFamilyConstraint(_Constraint):
    """Check each component along the mixture's hidden batch dimension."""

    def __init__(self, base_constraint):
        if not isinstance(base_constraint, _Constraint):
            raise AssertionError("Expected a component constraint")
        self.base_constraint = base_constraint

    @property
    def event_dim(self):
        return self.base_constraint.event_dim

    @property
    def is_discrete(self):
        return self.base_constraint.is_discrete

    def check(self, value):
        if value.ndim < self.event_dim:
            raise ValueError(f"Expected value.dim() >= {self.event_dim} but got {value.ndim}")
        valid = self.base_constraint.check(value.unsqueeze(-1 - self.event_dim))
        return valid.all(dim=-1)


class _Interval(_Constraint):
    def __init__(self, lower_bound, upper_bound):
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def check(self, value):
        return (value >= self.lower_bound) & (value <= self.upper_bound)

class _HalfOpenInterval(_Interval):
    def check(self, value):
        return (value >= self.lower_bound) & (value < self.upper_bound)


class _IntegerInterval(_Interval):
    is_discrete = True

    def check(self, value):
        return super().check(value) & (value % 1 == 0)


class _GreaterThan(_Constraint):
    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        return value > self.lower_bound

class _GreaterThanEq(_Constraint):
    def __init__(self, lower_bound):
        self.lower_bound = lower_bound

    def check(self, value):
        return value >= self.lower_bound

class _LessThan(_Constraint):
    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, value):
        return value < self.upper_bound

class _LessThanEq(_Constraint):
    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, value):
        return value <= self.upper_bound

class _Simplex(_Constraint):
    event_dim = 1

    def check(self, value):
        return (value >= 0).all(dim=-1) & ((value.sum(dim=-1) - 1).abs() < 1e-6)


class _LowerTriangular(_Constraint):
    event_dim = 2

    def check(self, value):
        import jittor as jt
        return (jt.triu(value, diagonal=1) == 0).all(dim=-1).all(dim=-1)

class _LowerCholesky(_LowerTriangular):
    def check(self, value):
        import jittor as jt
        diag = jt.diagonal(value, dim1=-2, dim2=-1)
        return super().check(value) & (diag > 0).all(dim=-1)


class _CorrCholesky(_LowerCholesky):
    def check(self, value):
        import jittor as jt
        tol = 10 * value.shape[-1] * jt.finfo(value.dtype).eps
        norms = (value * value).sum(dim=-1).sqrt()
        return super().check(value) & ((norms - 1).abs() <= tol).all(dim=-1)


class _Square(_Constraint):
    event_dim = 2

    def check(self, value):
        import jittor as jt
        return jt.full(tuple(value.shape[:-2]), value.shape[-1] == value.shape[-2], dtype="bool")


class _Symmetric(_Square):
    def check(self, value):
        if value.shape[-1] != value.shape[-2]:
            return super().check(value)
        delta = (value - value.transpose(-2, -1)).abs()
        return (delta <= 1e-6 + 1e-5 * value.abs()).all(dim=-1).all(dim=-1)


class _PositiveDefinite(_Symmetric):
    def check(self, value):
        from jittor.linalg.decompositions import cholesky_ex
        symmetric = super().check(value)
        if value.shape[-1] != value.shape[-2]:
            return symmetric
        return symmetric & (cholesky_ex(value)[1] == 0)


class _PositiveSemidefinite(_Symmetric):
    def check(self, value):
        from jittor.linalg.decompositions import eigvalsh
        symmetric = super().check(value)
        if value.shape[-1] != value.shape[-2]:
            return symmetric
        return symmetric & (eigvalsh(value) >= 0).all(dim=-1)


class _SequenceConstraint(_Constraint):
    def __init__(self, cseq, dim=0):
        self.cseq = list(cseq)
        if not all(isinstance(c, _Constraint) for c in self.cseq):
            raise AssertionError("Expected a sequence of constraints")
        self.dim = dim

    @property
    def is_discrete(self):
        return any(c.is_discrete for c in self.cseq)

    @property
    def event_dim(self):
        return max(c.event_dim for c in self.cseq)

    def check(self, value):
        return self._join([c.check(v) for c, v in zip(self.cseq, self._split(value))])


class _Cat(_SequenceConstraint):
    def __init__(self, cseq, dim=0, lengths=None):
        super().__init__(cseq, dim)
        self.lengths = [1] * len(self.cseq) if lengths is None else list(lengths)
        if len(self.lengths) != len(self.cseq):
            raise AssertionError("Expected one length per constraint")

    def _split(self, value):
        if value.shape[self.dim] != sum(self.lengths):
            raise AssertionError("Expected dimension size to equal the sum of lengths")
        return value.split(self.lengths, dim=self.dim)

    def _join(self, values):
        import jittor as jt
        return jt.concat(values, dim=self.dim)


class _Stack(_SequenceConstraint):
    @property
    def event_dim(self):
        ndim = super().event_dim
        return ndim + int(self.dim < -ndim)

    def _split(self, value):
        if value.shape[self.dim] != len(self.cseq):
            raise AssertionError("Expected one slice per constraint")
        return value.unbind(dim=self.dim)

    def _join(self, values):
        import jittor as jt
        return jt.stack(values, dim=self.dim)


class _DependentProperty(property):
    def __init__(self, fn=None, is_discrete=False, event_dim=None):
        self.is_discrete = is_discrete
        self.event_dim = event_dim
        super().__init__(fn) if fn is not None else super().__init__()

    def __call__(self, fn):
        return type(self)(fn, self.is_discrete, self.event_dim)

def _dependent_property(fn=None, *, is_discrete=False, event_dim=None):
    prop = _DependentProperty(is_discrete=is_discrete, event_dim=event_dim)
    return prop(fn) if fn is not None else prop

class _ConstraintsModule(types.ModuleType):
    Constraint = _Constraint
    _Real = _Real
    real = _Real()
    positive = _GreaterThan(0)
    nonnegative = _GreaterThanEq(0)
    nonnegative_integer = _IntegerGreaterThan(0)
    positive_integer = _IntegerGreaterThan(1)
    unit_interval = _Interval(0, 1)
    simplex = _Simplex()
    lower_triangular = _LowerTriangular()
    lower_cholesky = _LowerCholesky()
    corr_cholesky = _CorrCholesky()
    positive_definite = _PositiveDefinite()
    positive_semidefinite = _PositiveSemidefinite()
    square = _Square()
    symmetric = _Symmetric()
    boolean = _Boolean()
    real_vector = _IndependentConstraint(real, 1)
    dependent = _Constraint()
    independent = _IndependentConstraint
    MixtureSameFamilyConstraint = MixtureSameFamilyConstraint
    dependent_property = staticmethod(_dependent_property)
    greater_than = _GreaterThan
    greater_than_eq = _GreaterThanEq
    less_than = _LessThan
    less_than_eq = _LessThanEq
    interval = _Interval
    half_open_interval = _HalfOpenInterval
    integer_interval = _IntegerInterval
    cat = _Cat
    stack = _Stack

constraints = _ConstraintsModule("torch.distributions.constraints")
