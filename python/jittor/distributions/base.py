# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


from ._constraints import constraints
from ._utils import _full_shape


class Distribution:
    ''' Base class for every distribution in this module, matching
    torch.distributions.Distribution closely enough for ``isinstance`` checks
    and for the shared ``sample`` contract.

    ``sample()`` is implemented **here, once**, and always detaches: torch's
    ``sample`` is ``with torch.no_grad(): return self.rsample(...)``, so a draw
    never carries a gradient path back to the parameters. Subclasses provide
    ``_sample_impl`` (the drawing itself) and never call ``stop_grad``
    themselves. Half the distributions here used to override ``sample``
    without detaching, which silently reconnected policy/variational
    parameters to their own samples.
    '''
    has_rsample = False
    has_enumerate_support = False
    arg_constraints = {}
    _validate_args = False
    _batch_shape = ()
    _event_shape = ()

    @staticmethod
    def set_default_validate_args(value: bool):
        if value not in [True, False]:
            raise ValueError("Expected bool, got %r" % (value,))
        Distribution._validate_args = bool(value)

    def __init__(self, batch_shape=(), event_shape=(), validate_args=None):
        self._batch_shape = tuple(batch_shape)
        self._event_shape = tuple(event_shape)
        self._validate_args = (
            self.__class__._validate_args if validate_args is None else bool(validate_args)
        )

    @property
    def batch_shape(self):
        return self._batch_shape

    @batch_shape.setter
    def batch_shape(self, value):
        self._batch_shape = tuple(value)

    @property
    def event_shape(self):
        return self._event_shape

    @event_shape.setter
    def event_shape(self, value):
        self._event_shape = tuple(value)

    @property
    def support(self):
        raise NotImplementedError

    def _extended_shape(self, sample_shape=None):
        return _full_shape(sample_shape, self.batch_shape, self.event_shape)

    def _validate_sample(self, value):
        import jittor as jt
        if not isinstance(value, jt.Var):
            raise ValueError("The value argument to log_prob must be a Tensor")
        shape = tuple(value.shape)
        if self.event_shape and shape[-len(self.event_shape):] != self.event_shape:
            raise ValueError(f"The right-most size of value must match event_shape: {shape} vs {self.event_shape}")
        expected = self.batch_shape + self.event_shape
        if any(i != j and i != 1 and j != 1 for i, j in zip(reversed(shape), reversed(expected))):
            raise ValueError(f"Value is not broadcastable with batch_shape+event_shape: {shape} vs {expected}")
        support = self.support
        if not support.check(value).all().item():
            raise ValueError(f"Expected value argument (Tensor of shape {shape}) to be within the support "
                             f"({support}) of the distribution {type(self).__name__}")

    def _get_checked_instance(self, cls, _instance=None):
        # A frontend adapter subclasses the implementation. Keep its public type.
        if _instance is not None:
            if not isinstance(_instance, cls):
                raise TypeError(f"Expected an instance of {cls.__name__}")
            return _instance
        return type(self).__new__(type(self))

    def cdf(self, value):
        raise NotImplementedError

    def icdf(self, value):
        raise NotImplementedError

    def enumerate_support(self, expand=True):
        raise NotImplementedError

    def expand(self, batch_shape, _instance=None):
        raise NotImplementedError

    def _sample_impl(self, sample_shape=None):
        ''' Draw a sample. Subclasses override this, never :meth:`sample`. '''
        if type(self).rsample is Distribution.rsample:
            raise NotImplementedError(
                "%s implements neither _sample_impl nor rsample"
                % type(self).__name__)
        return self.rsample(sample_shape)

    def sample(self, sample_shape=None):
        ''' A detached draw: no gradient flows back to the parameters. '''
        import jittor as jt
        result = self._sample_impl(sample_shape)
        return result.stop_grad() if isinstance(result, jt.Var) else result

    def rsample(self, sample_shape=None):
        ''' The reparameterised (pathwise-differentiable) draw.

        Defaults to the undetached ``_sample_impl``, which is the pathwise
        sample for the location-scale and inverse-CDF distributions here. For a
        discrete distribution there is no reparameterisation and the draw
        simply carries no gradient -- torch raises in that case, jittor has
        always returned the draw, and callers rely on that.
        '''
        if type(self)._sample_impl is Distribution._sample_impl:
            raise NotImplementedError(
                "%s implements neither _sample_impl nor rsample"
                % type(self).__name__)
        return self._sample_impl(sample_shape)

    def log_prob(self, value):
        raise NotImplementedError
    def entropy(self):
        raise NotImplementedError

    @property
    def mean(self):
        raise NotImplementedError

    @property
    def mode(self):
        raise NotImplementedError

    @property
    def variance(self):
        raise NotImplementedError

    @property
    def stddev(self):
        return self.variance.sqrt()

class Independent(Distribution):
    ''' torch.distributions.Independent: reinterpret the last
    `reinterpreted_batch_ndims` batch dims of `base_distribution` as event dims, i.e.
    sum log_prob/entropy over them. Common in RL continuous control:
    Independent(Normal(mu, sigma), 1). '''
    def __init__(self, base_distribution, reinterpreted_batch_ndims, validate_args=None):
        self.base_dist = base_distribution
        self.reinterpreted_batch_ndims = int(reinterpreted_batch_ndims)
        base_batch = tuple(getattr(base_distribution, "batch_shape", ()))
        base_event = tuple(getattr(base_distribution, "event_shape", ()))
        if self.reinterpreted_batch_ndims > len(base_batch):
            raise ValueError(
                f"Expected reinterpreted_batch_ndims <= len(base_distribution.batch_shape), "
                f"actual {self.reinterpreted_batch_ndims} vs {len(base_batch)}"
            )
        split = len(base_batch) - self.reinterpreted_batch_ndims
        batch_shape = base_batch[:split]
        event_shape = base_batch[split:] + base_event
        super().__init__(batch_shape=batch_shape, event_shape=event_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        batch_shape = tuple(batch_shape)
        base_batch_shape = batch_shape + self.event_shape[:self.reinterpreted_batch_ndims]
        new = self._get_checked_instance(Independent, _instance)
        new.base_dist = self.base_dist.expand(base_batch_shape)
        new.reinterpreted_batch_ndims = self.reinterpreted_batch_ndims
        Distribution.__init__(new, batch_shape, self.event_shape, self._validate_args)
        return new

    @property
    def has_rsample(self):
        return self.base_dist.has_rsample

    @property
    def has_enumerate_support(self):
        return self.reinterpreted_batch_ndims == 0 and self.base_dist.has_enumerate_support

    def enumerate_support(self, expand=True):
        if self.reinterpreted_batch_ndims:
            raise NotImplementedError("Enumeration over cartesian product is not implemented")
        return self.base_dist.enumerate_support(expand=expand)

    @property
    def support(self):
        support = self.base_dist.support
        if self.reinterpreted_batch_ndims:
            return constraints.independent(support, self.reinterpreted_batch_ndims)
        return support

    @property
    def mean(self):
        return self.base_dist.mean

    @property
    def mode(self):
        return self.base_dist.mode

    @property
    def variance(self):
        return self.base_dist.variance

    def _sample_impl(self, sample_shape=None):
        return self.base_dist.sample(sample_shape)

    def rsample(self, sample_shape=None):
        return self.base_dist.rsample(sample_shape) if hasattr(self.base_dist, "rsample") \
            else self.base_dist.sample(sample_shape)

    def log_prob(self, x):
        lp = self.base_dist.log_prob(x)
        for _ in range(self.reinterpreted_batch_ndims):
            lp = lp.sum(-1)
        return lp

    def entropy(self):
        ent = self.base_dist.entropy()
        for _ in range(self.reinterpreted_batch_ndims):
            ent = ent.sum(-1)
        return ent
