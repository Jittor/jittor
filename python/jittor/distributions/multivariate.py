# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


from .base import Distribution
from .continuous import Normal
from ._utils import _as_var, _full_shape, _lgamma, _digamma, _LOG2PI


class Dirichlet(Distribution):
    ''' torch.distributions.Dirichlet(concentration) -- last-dim parameter vector. '''
    def __init__(self, concentration):
        self.concentration = _as_var(concentration)
        # torch parity: last dim is the event; batch_shape = concentration.shape[:-1],
        # event_shape = (concentration.shape[-1],)
        self.batch_shape = tuple(self.concentration.shape[:-1])
        self.event_shape = (int(self.concentration.shape[-1]),)

    def rsample(self, sample_shape=None):
        # torch parity: sample_shape + batch_shape + event_shape. Gamma-draw at the
        # FULL shape (concentration broadcasts in) then normalize over the event axis;
        # was: sample_shape alone, which dropped batch dims and crashed when batched.
        from jittor._core.dtypes import dtype_name
        from jittor.math_util.gamma import sample_gamma
        a = self.concentration
        shape = _full_shape(sample_shape, self.batch_shape, self.event_shape)
        g = sample_gamma(a, shape, dtype=dtype_name(a.dtype))
        return g / g.sum(-1, keepdims=True)

    def log_prob(self, value):
        from jittor.ops.numerical import _xlogy_safe
        value = _as_var(value)
        a = self.concentration
        a0 = a.sum(-1)
        return _xlogy_safe(a - 1, value).sum(-1) + _lgamma(a0) - _lgamma(a).sum(-1)

    def entropy(self):
        a = self.concentration
        k = a.shape[-1]
        a0 = a.sum(-1)
        return _lgamma(a).sum(-1) - _lgamma(a0) - (k - a0) * _digamma(a0) \
            - ((a - 1) * _digamma(a)).sum(-1)

    @property
    def mean(self):
        a = self.concentration
        return a / a.sum(-1, keepdims=True)

class LogisticNormal(Distribution):
    ''' torch.distributions.LogisticNormal(loc, scale).

    This is a lightweight transformed Normal for PyTorch-ecosystem import paths
    (tensordict patches deterministic_sample at import time). For vector events
    it maps through softmax; for scalar events it maps through sigmoid.
    '''
    def __init__(self, loc, scale, validate_args=None):
        import jittor as jt
        from jittor import nn
        self.loc = _as_var(loc)
        self.scale = _as_var(scale)
        self.base_dist = Normal(self.loc, self.scale)
        self.batch_shape = tuple(self.loc.shape[:-1]) if self.loc.ndim > 1 else ()
        self.event_shape = (int(self.loc.shape[-1]),) if self.loc.ndim > 0 else ()

        def _logistic_transform(x):
            if x.ndim > 0 and int(x.shape[-1]) > 1:
                return nn.softmax(x, dim=-1)
            return jt.sigmoid(x)
        self.transforms = [_logistic_transform]

    def rsample(self, sample_shape=None):
        x = self.base_dist.rsample(sample_shape)
        for transform in self.transforms:
            x = transform(x)
        return x

    def log_prob(self, value):
        # Best-effort inverse transform. This is mainly for compatibility; verl's
        # DataProto/tensordict import path only needs the class to exist.
        import jittor as jt
        value = _as_var(value)
        eps = 1e-6
        if value.ndim > 0 and int(value.shape[-1]) > 1:
            z = jt.log(jt.maximum(value, eps))
        else:
            v = jt.minimum(jt.maximum(value, eps), 1 - eps)
            z = jt.log(v) - jt.log(1 - v)
        return self.base_dist.log_prob(z)

    @property
    def mean(self):
        x = self.loc
        for transform in self.transforms:
            x = transform(x)
        return x

def _broadcast_to_shape(var, target_shape):
    shape = tuple(int(d) for d in var.shape)
    if shape == target_shape:
        return var
    if not target_shape:
        return var.reshape(())
    if not shape:
        var = var.reshape((1,) * len(target_shape))
    return var.broadcast(target_shape)


class MultivariateNormal(Distribution):
    ''' torch.distributions.MultivariateNormal(loc, covariance_matrix=None,
    precision_matrix=None, scale_tril=None). Supports both a shared (k,k)
    covariance and batched (*batch, k, k) covariances. '''
    def __init__(self, loc, covariance_matrix=None, precision_matrix=None,
                 scale_tril=None, validate_args=None):
        import jittor as jt
        from ._utils import _broadcast_two
        provided = (covariance_matrix is not None) + (precision_matrix is not None) + (scale_tril is not None)
        if provided != 1:
            raise ValueError(
                "Exactly one of covariance_matrix or precision_matrix or scale_tril may be specified."
            )
        self.loc = _as_var(loc)
        self._covariance_matrix = None
        self._precision_matrix = None
        if scale_tril is not None:
            self._L = _as_var(scale_tril)
        elif covariance_matrix is not None:
            self._covariance_matrix = _as_var(covariance_matrix)
            self._L = jt.linalg.cholesky(self._covariance_matrix)
        else:
            self._precision_matrix = _as_var(precision_matrix)
            self._covariance_matrix = jt.linalg.inv(self._precision_matrix)
            self._L = jt.linalg.cholesky(self._covariance_matrix)
        self._Linv = jt.linalg.inv(self._L)
        diag_L = jt.diagonal(self._L, dim1=-2, dim2=-1)
        self._half_logdet = jt.log(diag_L).sum(-1)                  # (*batch_cov,)
        # torch parity: last dim of loc is the event; batch_shape broadcasts
        # loc.shape[:-1] and scale_tril.shape[:-2].
        self.batch_shape = _broadcast_two(
            tuple(int(d) for d in self.loc.shape[:-1]),
            tuple(int(d) for d in self._L.shape[:-2]),
        )
        self.event_shape = (int(self.loc.shape[-1]),)

    @property
    def scale_tril(self):
        return _broadcast_to_shape(self._L, self.batch_shape + self.event_shape + self.event_shape)

    @property
    def covariance_matrix(self):
        if self._covariance_matrix is None:
            self._covariance_matrix = self._L.matmul(self._L.transpose(-2, -1))
        return _broadcast_to_shape(self._covariance_matrix, self.batch_shape + self.event_shape + self.event_shape)

    @property
    def precision_matrix(self):
        if self._precision_matrix is None:
            self._precision_matrix = self._Linv.transpose(-2, -1).matmul(self._Linv)
        return _broadcast_to_shape(self._precision_matrix, self.batch_shape + self.event_shape + self.event_shape)

    def rsample(self, sample_shape=None):
        import jittor as jt
        from jittor._core.var import device_scope_like
        shape = _full_shape(sample_shape, self.batch_shape, self.event_shape)
        with device_scope_like(self.loc):
            eps = jt.randn(shape, dtype=self.loc.dtype)
        # Batched row-vector * L^T: (..., 1, k) @ (..., k, k) -> (..., k)
        colored = eps.unsqueeze(-2).matmul(self._L.transpose(-1, -2)).squeeze(-2)
        return self.loc + colored

    def log_prob(self, value):
        value = _as_var(value)
        k = self.loc.shape[-1]
        diff = value - self.loc
        z = diff.unsqueeze(-2).matmul(self._Linv.transpose(-1, -2)).squeeze(-2)
        maha = (z * z).sum(-1)
        return -0.5 * (k * _LOG2PI + 2 * self._half_logdet + maha)

    def entropy(self):
        k = self.loc.shape[-1]
        ent = 0.5 * k * (1 + _LOG2PI) + self._half_logdet
        return _broadcast_to_shape(ent, self.batch_shape)

    @property
    def mean(self):
        return _broadcast_to_shape(self.loc, self.batch_shape + self.event_shape)

    @property
    def variance(self):
        import jittor as jt
        diag_cov = jt.diagonal(self.covariance_matrix, dim1=-2, dim2=-1)
        return _broadcast_to_shape(diag_cov, self.batch_shape + self.event_shape)
