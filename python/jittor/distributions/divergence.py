# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


import math
from .._core.function import Function
from .continuous import Normal, Uniform
from .discrete import Categorical, OneHotCategorical, Geometric, Bernoulli, _masked_log_failure
from ._utils import _as_var, _logsigmoid


class _LogSoftplus(Function):
    def execute(self, z):
        import jittor as jt
        # Below log(eps), log(softplus(z)) = z to working precision.
        # Mask before log because softplus itself can underflow to zero.
        eps = 2. ** -7 if str(z.dtype) == "bfloat16" else jt.finfo(z.dtype).eps
        tail = z < math.log(eps)
        cost = jt.ternary(tail, 1., -_logsigmoid(-z))
        self.z = z
        return jt.ternary(tail, z, jt.log(cost))

    def grad(self, grad_output):
        import jittor as jt
        # Form sigmoid(z) / softplus(z) in [0, 1] before multiplying.
        # Dividing a large upstream gradient by softplus(z) can overflow.
        # Recompute from the saved input to keep higher derivatives connected.
        return grad_output * jt.exp(_logsigmoid(self.z) - _LogSoftplus.apply(self.z))


def _geometric_kl(source, target):
    import jittor as jt
    # KL = log(p/q) + E_p[failures] * (log(1-p) - log(1-q)).
    # Only explicit probabilities can be point masses for finite inputs.
    if target._from_logits:
        zq = _as_var(target.logits)
        log_q = _logsigmoid(zq)
        target_one = None
    else:
        q = _as_var(target.probs)
        target_one = q == 1
        log_q = jt.log(q)
        log_failure_q = _masked_log_failure(q, target_one)

    if source._from_logits:
        zp = _as_var(source.logits)
        # Combine the mean exp(-zp) with each failure cost before exp.
        # For two very negative logits the costs reduce to 1 and exp(zq-zp).
        if target_one is None:
            exponent = _LogSoftplus.apply(zq) - zp
        else:
            safe_cost = jt.ternary(target_one, 1., -log_failure_q)
            exponent = jt.log(safe_cost) - zp
        # A genuinely unrepresentable KL must not leak 0 * inf through
        # exp's backward when only another batch element is differentiated.
        infinite = exponent >= math.log(jt.finfo(exponent.dtype).max)
        if target_one is not None:
            infinite = infinite | target_one
        cost_p = jt.exp(_LogSoftplus.apply(zp) - zp)
        cost_q = jt.exp(jt.ternary(infinite, 0., exponent))
        result = _logsigmoid(zp) - log_q + (cost_q - cost_p)
        return jt.ternary(infinite, math.inf, result)

    p = _as_var(source.probs)
    source_one = p == 1
    if target_one is None:
        log_failure_q = _logsigmoid(-zq)
    log_ratio = _masked_log_failure(p, source_one) - log_failure_q
    result = jt.log(p) - log_q + (1 - p) * log_ratio / p
    if target_one is not None:
        result = jt.ternary(target_one, math.inf, result)
    return jt.ternary(source_one, -log_q, result)


def kl_divergence(cur_dist, old_dist):
    import jittor as jt
    if not isinstance(cur_dist, type(old_dist)):
        raise TypeError(
            "kl_divergence: distributions must have matching types ({} vs {})".format(
                type(cur_dist).__name__, type(old_dist).__name__
            )
        )
    if isinstance(cur_dist, Normal):
        vr = (cur_dist.sigma / old_dist.sigma)**2
        t1 = ((cur_dist.mu - old_dist.mu) / old_dist.sigma)**2
        return 0.5*(vr+t1-1-jt.safe_log(vr))
    if isinstance(cur_dist, Categorical) or isinstance(cur_dist,OneHotCategorical):
        t = cur_dist.probs * (cur_dist.logits-old_dist.logits)
        return t.sum(-1)
    if isinstance(cur_dist, Uniform):
        res = jt.safe_log((old_dist.high - old_dist.low) / (cur_dist.high - cur_dist.low))
        low_oob = old_dist.low > cur_dist.low
        high_oob = old_dist.high < cur_dist.high
        if isinstance(low_oob, jt.Var) or isinstance(high_oob, jt.Var):
            out_of_support = jt.logical_or(low_oob, high_oob)
            finite_flag = (res == res).cast(res.dtype)
            inf_val = (finite_flag - finite_flag) + math.inf
            return jt.ternary(out_of_support, inf_val, res)
        if low_oob or high_oob:
            if isinstance(res, jt.Var):
                finite_flag = (res == res).cast(res.dtype)
                return (finite_flag - finite_flag) + math.inf
            return math.inf
        return res
    if isinstance(cur_dist, Geometric):
        return _geometric_kl(cur_dist, old_dist)
    if isinstance(cur_dist, Bernoulli):
        # KL(p||q) = p*log(p/q) + (1-p)*log((1-p)/(1-q))
        p, q = cur_dist.probs, old_dist.probs
        return p * (jt.safe_log(p) - jt.safe_log(q)) + (1 - p) * (jt.safe_log(1 - p) - jt.safe_log(1 - q))
    # No branch matched. Falling off the end returned None, which every caller
    # then fed into arithmetic; torch raises NotImplementedError for a pair it
    # has no registered formula for, and so do we.
    raise NotImplementedError(
        "kl_divergence is not implemented for %s; the supported distributions "
        "are Normal, Categorical, OneHotCategorical, Uniform, Geometric and "
        "Bernoulli" % type(cur_dist).__name__)
