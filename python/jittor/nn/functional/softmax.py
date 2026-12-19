"""Softmax-family implementations exposed through :mod:`jittor.nn`."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import backend_op

_BACKEND_UNARY_EXT = backend_op("unary_ext")
_BACKEND_REDUCE_EXT = backend_op("reduce_ext")


def _get_softmax_dim(ndim):
    # Mirrors torch.nn.functional._get_softmax_dim: when ``dim`` is not given,
    # torch softmaxes over dim 0 for 0/1/3-D inputs and dim 1 otherwise.
    if ndim == 0 or ndim == 1 or ndim == 3:
        return 0
    return 1


def softmax(x, dim=None, log=False):
    # torch-compatible default: ``dim=None`` selects a single axis via
    # ``_get_softmax_dim`` (NOT a reduction over all elements). Passing an
    # explicit ``dim`` keeps the previous behavior unchanged.
    if dim is None:
        dim = _get_softmax_dim(x.ndim)
    if isinstance(dim, int) and not -max(x.ndim, 1) <= dim < max(x.ndim, 1):
        raise IndexError("softmax dimension out of range for input rank {}".format(x.ndim))
    if 0 in x.shape:
        return x.clone()
    if x.ndim == 0:
        import operator
        if isinstance(dim, bool):
            raise TypeError("softmax dim must be an integer, not bool")
        dim_idx = operator.index(dim)
        if dim_idx not in (-1, 0):
            raise IndexError("softmax dimension out of range for input rank 0")
        return softmax(x.reshape((1,)), dim=0, log=log).reshape(())
    # ``jittor.backends.cuda.kernels.nn.softmax_cuda`` owns the dispatch entry
    # for every backend's fused softmax, ACL's included, so it cannot be
    # imported at module scope -- the backend packages import ``jittor.nn``.
    # The import statement below walks five package objects to hand back a
    # module that is already in ``sys.modules``, and it used to run on every
    # single softmax, so the module object is kept on this function. The memo
    # lives on the function rather than in a module global because
    # ``tests/nn/test_acl_registry_routing.py`` executes this definition on its
    # own, in a namespace built from the ``FunctionDef`` nodes of this file, and
    # a module-level assignment is not one of those. The *attribute* is still
    # read per call, so replacing ``_softmax_v1`` is still honoured.
    softmax_cuda = getattr(softmax, "_backend", None)
    if softmax_cuda is None:
        from jittor.backends.cuda.kernels.nn import softmax_cuda
        softmax._backend = softmax_cuda

    fused = softmax_cuda._softmax_v1(x, log=log, dim=dim)
    if fused is not None:
        return fused
    dtype, x = x.dtype, x._to_float()
    if log:
        a = x - jt.max(x, dim, keepdims=True)
        ret = a - a.exp().sum(dim, keepdims=True).log()
    else:
        x = (x - jt.max(x, dim, keepdims=True)).exp()
        ret = x / x.sum(dim, keepdims=True)
    return ret.cast(dtype)


def log_softmax(x,dim=None):
    # Both spellings share the same native parameter checks and backend table.
    return jt.nn.softmax(x,dim=dim, log=True)


def log_sigmoid(x):
    res = _BACKEND_UNARY_EXT(x, 36, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("nn.logsigmoid", x)
    if fast is not None:
        return fast
    # Split at 0 with masked operands so neither branch overflows exp() (avoiding
    # -inf/NaN for large negative x and 0 * inf = NaN in ternary backward) and
    # the derivative at x == 0 stays exact (0.5, not 0 from min/abs subgradients).
    neg = x < 0
    zeros = jt.zeros_like(x)
    neg_x = jt.ternary(neg, x, zeros)
    pos_x = jt.ternary(neg, zeros, x)
    result = jt.ternary(neg, neg_x - jt.log1p(jt.exp(neg_x)), -jt.log1p(jt.exp(-pos_x)))
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16") and \
            _jittor_dtype_name(result.dtype) != _jittor_dtype_name(x.dtype):
        result = result.cast(x.dtype)
    return result


def logsumexp(x, dim, keepdims=False, keepdim=False):
    keep = keepdim or keepdims
    if isinstance(dim, int) and isinstance(x, jt.Var) and x.ndim >= 1:
        norm_dim = dim + x.ndim if dim < 0 else dim
        if norm_dim == x.ndim - 1 and x.shape[norm_dim] > 0:
            from jittor._runtime.dispatch import try_dispatch
            fused = try_dispatch("nn.logsumexp", x, dim=norm_dim, keepdim=bool(keep))
            if fused is not None:
                return fused
            res = _BACKEND_REDUCE_EXT(x, 3, 0.0, bool(keep))
            if res is not None:
                return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("nn.logsumexp", x, dim, keep)
    if fast is not None:
        return fast
    maximum = jt.max(x, dim, keepdims=True)
    finite_max = jt.isfinite(maximum)
    safe_max = jt.ternary(finite_max, maximum, jt.zeros_like(maximum))
    shifted = jt.ternary(finite_max, x - safe_max, jt.zeros_like(x))
    lse_finite = shifted.exp().sum(dim, keepdims=True).log() + safe_max
    result = jt.ternary(finite_max, lse_finite, maximum)
    # The shift-exp-sum-log chain runs in float32 for a half input -- `exp` is
    # a white-list op, so it widens whatever it is handed -- and that is the
    # right place to compute it. But the *result* has to come back at the
    # input's dtype: torch 2.13's `logsumexp` answers float16 for a float16
    # input and bfloat16 for a bfloat16 one, on CPU and CUDA, and this returned
    # a float32, which then infects everything downstream of it.
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16") and \
            _jittor_dtype_name(result.dtype) != _jittor_dtype_name(x.dtype):
        result = result.cast(x.dtype)
    if keep:
        return result
    # `dim` may name several axes -- torch takes a tuple here, and einops
    # reduces over all of them at once. `Var.squeeze` takes one axis, so
    # handing it the tuple raised `TypeError: '<' not supported between
    # instances of 'tuple' and 'int'`. Drop them highest-first so the
    # remaining indices do not shift under each other.
    if isinstance(dim, (tuple, list)):
        for axis in sorted((a if a >= 0 else a + x.ndim for a in dim),
                           reverse=True):
            result = result.squeeze(axis)
        return result
    return result.squeeze(dim)
