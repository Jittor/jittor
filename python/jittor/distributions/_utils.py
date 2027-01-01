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


def _norm_sample_shape(sample_shape):
    ''' Normalize a torch-style sample_shape (None / int / tuple / list /
    jt.NanoVector / torch.Size) to a plain tuple of ints. '''
    if sample_shape is None:
        return ()
    if isinstance(sample_shape, int):
        return (sample_shape,)
    return tuple(int(s) for s in sample_shape)

def _prod(shape):
    p = 1
    for d in shape:
        p *= d
    return p

def _bshape(*params):
    ''' Broadcast the parameter shapes to obtain batch_shape (torch semantics).
    0-D scalar Vars and Python numbers contribute (); 1-element dimensioned
    batches like shape (1,) preserve their batch axis. '''
    shapes = []
    for p in params:
        if hasattr(p, "shape"):
            shapes.append(tuple(int(d) for d in p.shape))
        else:
            shapes.append(())                            # python number == scalar
    out = ()
    for s in shapes:
        out = _broadcast_two(out, s)
    return out

def _broadcast_two(a, b):
    ''' numpy/torch broadcast of two shape tuples. '''
    res = []
    for i in range(1, max(len(a), len(b)) + 1):
        da = a[-i] if i <= len(a) else 1
        db = b[-i] if i <= len(b) else 1
        if da == 1:
            res.append(db)
        elif db == 1 or da == db:
            res.append(da)
        else:
            raise ValueError(f"incompatible parameter shapes for broadcast: {a} vs {b}")
    return tuple(reversed(res))

def _full_shape(sample_shape, batch_shape, event_shape=()):
    ''' torch's sample_shape + batch_shape + event_shape.

    This used to collapse an empty result to ``(1,)`` because jittor had no
    0-d Var. It has one now, so a scalar distribution's ``sample(())`` is the
    0-d value torch returns rather than a one-element vector. '''
    return _norm_sample_shape(sample_shape) + tuple(batch_shape) + tuple(event_shape)

def _clamp_probs(probs):
    import jittor as jt
    eps = float(jt.finfo(probs.dtype).eps)
    flag = (probs == probs).cast(probs.dtype)
    zero = flag - flag
    lo = zero + eps
    hi = (zero + 1.0) - lo
    return jt.minimum(jt.maximum(probs, lo), hi)

def _is_tensor_like_native(v):
    import jittor as jt
    return isinstance(v, jt.Var) or hasattr(v, "__torch_function__")

def _scalar_to_like_var(val, dtype):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    dt = dtype_name(dtype)
    if dt == "bfloat16":
        return jt.array(float(val), dtype="float32").cast("bfloat16")
    if dt in ("float16", "float32", "float64"):
        return jt.array(float(val), dtype=dt)
    if dt == "bool":
        return jt.array(bool(val), dtype="bool")
    return jt.array(int(val), dtype=dt)

def _check_runtime_broadcast_shapes(tensors):
    out = ()
    for t in tensors:
        s = tuple(int(d) for d in t.shape)
        ndim = max(len(out), len(s))
        res = []
        for idx in range(ndim):
            da = out[idx - (ndim - len(out))] if idx >= ndim - len(out) else 1
            db = s[idx - (ndim - len(s))] if idx >= ndim - len(s) else 1
            if da != db and da != 1 and db != 1:
                raise RuntimeError(
                    f"The size of tensor a ({da}) must match the size of tensor b ({db}) "
                    f"at non-singleton dimension {idx}"
                )
            res.append(db if da == 1 else da)
        out = tuple(res)
    return out

def _broadcast_var(value, shape):
    import jittor as jt
    value = value if isinstance(value, jt.Var) else jt.array(value)
    cur = tuple(int(d) for d in value.shape)
    if cur == tuple(shape) or not shape:
        return value
    if _prod(cur) == 1:
        value = value.reshape((1,) * len(shape))
    return value.broadcast(shape)

def broadcast_all(*values):
    import jittor as jt
    from numbers import Number as _Number
    from jittor._core.var import device_scope_like
    if not all(_is_tensor_like_native(v) or isinstance(v, _Number) for v in values):
        raise ValueError(
            "Input arguments must all be instances of Number, "
            "torch.Tensor or objects implementing __torch_function__."
        )
    if not values:
        return ()
    first_var = next((v for v in values if isinstance(v, jt.Var)), None)
    if not all(_is_tensor_like_native(v) for v in values):
        if first_var is not None:
            with device_scope_like(first_var, prefer_reference=True):
                converted = [
                    v if _is_tensor_like_native(v) else _scalar_to_like_var(v, first_var.dtype)
                    for v in values
                ]
        else:
            converted = [v if _is_tensor_like_native(v) else jt.array(float(v), dtype="float32") for v in values]
    else:
        converted = list(values)
    batch_shape = _check_runtime_broadcast_shapes(converted)
    return tuple(_broadcast_var(v, batch_shape) for v in converted)

def simple_presum(x):
    import jittor as jt
    src = '''
__inline_static__
@python.jittor.auto_parallel(1)
void kernel(int n0, int i0, in0_type* x, in0_type* out, int nl) {
    out[i0*(nl+1)] = 0;
    for (int i=0; i<nl; i++)
        out[i0*(nl+1)+i+1] = out[i0*(nl+1)+i] + x[i0*nl+i];
}
kernel(in0->num/in0->shape[in0->shape.size()-1], 0, in0_p, out0_p, in0->shape[in0->shape.size()-1]);
    '''
    return jt.code(x.shape[:-1]+(x.shape[-1]+1,), x.dtype, [x],
        cpu_src=src, cuda_src=src)

def _logsumexp_last(value, keepdims=False):
    import jittor as jt
    result = jt.logsumexp(value, dim=-1, keepdims=keepdims)
    # The native reduction can create differentiable zero buffers internally.
    return result.stop_grad() if value.is_stop_grad() else result


def _logsigmoid(z):
    # Delegate to stable log_sigmoid so grad at z == 0 is 0.5 (not 0 from min/abs).
    import jittor as jt
    z_var = z if isinstance(z, jt.Var) else jt.array(z, dtype="float32")
    return jt.nn.log_sigmoid(z_var)

def _softplus(z):
    # stable log(1+exp(z)) = -log(sigmoid(-z)), preserving grad == 0.5 at z == 0.
    return -_logsigmoid(-z)

def _log_temperature(temperature):
    import jittor as jt
    if isinstance(temperature, jt.Var):
        return jt.log(temperature)
    return math.log(float(temperature))

def _no_closed_form(cls_name, name):
    raise NotImplementedError(
        f"{cls_name}.{name} has no closed form (torch.distributions raises here "
        f"too). The discrete parent's {name} describes a different random "
        f"variable and would be silently wrong.")

_LOG2PI = math.log(2 * math.pi)

def _as_var(x):
    import jittor as jt
    return x if isinstance(x, jt.Var) else jt.array(x, dtype="float32")

def _lgamma(x):
    from jittor import lgamma, digamma
    return lgamma.apply(_as_var(x))

def _digamma(x):
    from jittor import lgamma, digamma
    return digamma.apply(_as_var(x))
