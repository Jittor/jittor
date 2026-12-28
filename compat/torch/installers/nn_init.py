"""torch.nn.init on jittor.

Its own module because it is its own family: a dozen in-place initialisers that
share one assignment helper and nothing else with the rest of the nn surface.
"""
import types
from numbers import Number
from types import MappingProxyType

import jittor as jt
import jittor.init as _native_init
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like
from jittor.init.scaling import _kaiming_uniform_

from ...diagnostics import EXPECTED, swallowed
from ..context import get_install_context, registry_for
from ..fidelity import Fidelity, register_api_bindings


_NATIVE_INITIALIZERS = MappingProxyType({
    name: getattr(_native_init, name)
    for name in ("kaiming_normal_", "gauss_", "xavier_uniform_", "xavier_gauss_",
                 "xavier_normal_", "relu_invariant_gauss_", "invariant_uniform_")
    if hasattr(_native_init, name)
})

def _native_initializer(name, tensor, *args, **kwargs):
    # Native initializers assign a fresh Var. Run that existing mathematics on
    # a temporary, so it cannot replace the destination's autograd identity.
    target = get_install_context(jt).target_namespace
    with jt.no_grad(), device_scope_like(tensor):
        value = target.empty_like(tensor)
        _NATIVE_INITIALIZERS[name](value, *args, **kwargs)
        return _assign(tensor, value)

def _assign(tensor, value):
    with jt.no_grad():
        if hasattr(tensor, "copy_"):
            # The Tensor writeback owner preserves storage, pending readers,
            # reversible requires_grad and existing non-leaf graph edges.
            return tensor.copy_(value)
        # Keep the legacy native-Var entry point without installing Torch
        # methods on the native class. Read the actual reversible flag.
        was_trainable = bool(tensor.requires_grad)
        tensor.assign(value)
        if was_trainable:
            tensor.start_grad()
        else:
            tensor.stop_grad()
    return tensor


def _not_var(t):
    return not isinstance(t, jt.Var)


def _initialization_dtype(tensor):
    dtype = _jittor_dtype_name(tensor.dtype)
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise RuntimeError("random initialization requires a supported floating dtype")
    # Apply the distribution's scale/offset before rounding to low precision.
    return dtype, "float32" if dtype in ("float16", "bfloat16") else dtype


def _meta_random_values(tensor, generator):
    from .factories import _validate_meta_generator
    _validate_meta_generator(get_install_context(jt).target_namespace, generator)
    # The writeback owner records a metadata-only self-copy. Returning early
    # from the initializer itself would miss alias and version bookkeeping.
    return tensor


def _normal_values(tensor, mean=0.0, std=1.0, generator=None):
    """Shared draw/validation owner; callers retain their in-place policy."""
    mean, std = float(mean), float(std)
    if not std >= 0:
        raise RuntimeError("normal expects std >= 0.0")
    dtype, compute_dtype = _initialization_dtype(tensor)
    if getattr(tensor, "_is_meta", False):
        return _meta_random_values(tensor, generator)
    target = get_install_context(jt).target_namespace
    # Factories own generator validation, device placement and native draws.
    with jt.no_grad():
        draw = target.randn(tuple(tensor.shape), dtype=compute_dtype,
                            device=tensor.device, generator=generator)
        value = (draw * std + mean).cast(dtype)
    return value


def normal_(tensor, mean=0.0, std=1.0, generator=None):
    if _not_var(tensor): return tensor
    return _assign(tensor, _normal_values(tensor, mean, std, generator))


def _uniform_values(tensor, a=0.0, b=1.0, generator=None):
    """Sample with target dtype/device, before the caller writes any storage."""
    a, b = float(a), float(b)
    if getattr(tensor, "_is_meta", False):
        # Torch checks bounds inside the data kernel, which meta never runs.
        return _meta_random_values(tensor, generator)
    dtype, compute_dtype = _initialization_dtype(tensor)
    target = get_install_context(jt).target_namespace
    limits = target.finfo(tensor.dtype)
    if not (limits.min <= a <= limits.max and limits.min <= b <= limits.max):
        raise RuntimeError("uniform_ bounds are out of range for the tensor dtype")
    if a > b or b - a > limits.max:
        raise RuntimeError("uniform_ requires an ordered range within the tensor dtype limit")
    with jt.no_grad():
        draw = target.rand(tuple(tensor.shape), dtype=compute_dtype,
                           device=tensor.device, generator=generator)
        value = (draw * (b - a) + a).cast(dtype)
    return value


def _exponential_values(tensor, lambd=1.0, generator=None):
    """Inverse-CDF exponential draw on the tensor's device.

    Reuses the native device RNG and mathematical primitives. CPU uniform
    draws can include 0 while cuRAND draws can include 1, so keep the inverse
    CDF strictly inside its domain before narrowing to the target dtype.
    """
    rate = float(lambd)
    if not rate > 0:
        raise RuntimeError("exponential_ requires lambd > 0")
    dtype, _ = _initialization_dtype(tensor)
    draw_dtype = "float64" if dtype == "float64" else "float32"
    target = get_install_context(jt).target_namespace
    with jt.no_grad():
        uniform = target.rand(tuple(tensor.shape), dtype=draw_dtype,
                              device=tensor.device, generator=generator)
    tiny = 2.0 ** (-1022 if draw_dtype == "float64" else -126)
    upper = 1.0 - 2.0 ** (-53 if draw_dtype == "float64" else -24)
    uniform = jt.ternary(uniform < tiny, tiny, uniform)
    uniform = jt.ternary(uniform > upper, upper, uniform)
    return (-jt.log(uniform) / rate).cast(dtype)


def uniform_(tensor, a=0.0, b=1.0, generator=None, *, low=None, high=None):
    if low is not None:
        if a != 0.0 and a != low:
            raise TypeError("uniform_ received conflicting values for a and low")
        a = low
    if high is not None:
        if b != 1.0 and b != high:
            raise TypeError("uniform_ received conflicting values for b and high")
        b = high
    if _not_var(tensor): return tensor
    return _assign(tensor, _uniform_values(tensor, a, b, generator))


def _fill(tensor, value):
    if _not_var(tensor):
        return tensor
    if getattr(tensor, "_is_meta", False):
        if not isinstance(value, (Number, jt.Var)):
            raise TypeError("fill_ expects a number or a scalar tensor")
        if isinstance(value, jt.Var) and value.ndim:
            raise RuntimeError("fill_ expects a scalar tensor")
        return _assign(tensor, tensor)
    with device_scope_like(tensor):
        return _assign(tensor, jt.full(tensor.shape, value, dtype=tensor.dtype))


def zeros_(tensor):
    return _fill(tensor, 0)


def kaiming_uniform_(tensor, a=0, mode='fan_in',
                     nonlinearity='leaky_relu', generator=None):
    if generator is None:
        return _kaiming_uniform_(tensor, uniform_, a, mode, nonlinearity)
    # The native helper refuses an explicit generator: it cannot advance a
    # per-generator stream. `uniform_` can -- it draws from the shim Generator
    # through the factory RNG owner -- so the same Kaiming bound is computed
    # here and the draw goes through that path. RandLoRA initialises its
    # projections this way.
    if _not_var(tensor):
        return tensor
    import math
    from jittor.init._fan import calculate_std
    bound = math.sqrt(3.0) * calculate_std(tensor, mode, nonlinearity, a)
    return uniform_(tensor, -bound, bound, generator)


def ones_(tensor):
    return _fill(tensor, 1)


def constant_(tensor, val=0.0, *, value=None):
    if value is not None:
        if val != 0.0 and val != value:
            raise TypeError("constant_ received conflicting values for val and value")
        val = value
    return _fill(tensor, val)


def _cody_erf_or_erfc(x, complementary=False):
    import numpy as _np
    # Vectorized Cody (1969) rational Chebyshev approximation in float64
    # (max abs error <= 5e-16 across R), used when scipy is unavailable.
    x = _np.asarray(x, dtype=_np.float64)
    ax = _np.abs(x)
    out = _np.zeros_like(ax) if complementary else _np.ones_like(ax)

    m1 = ax <= 0.46875
    if _np.any(m1):
        z = ax[m1]
        y = z * z
        a = (3.16112374387056560e00, 1.13864154151050156e02,
             3.77485237685302021e02, 3.20937758913846947e03,
             1.85777706184603153e-01)
        b = (2.36012909523441209e01, 2.44024637934444173e02,
             1.28261652607737228e03, 2.84423683343917062e03)
        xnum = a[4] * y
        xden = y
        for i in range(3):
            xnum = (xnum + a[i]) * y
            xden = (xden + b[i]) * y
        val = z * (xnum + a[3]) / (xden + b[3])
        out[m1] = (1.0 - val) if complementary else val

    m2 = (~m1) & (ax <= 4.0)
    if _np.any(m2):
        z = ax[m2]
        c = (5.64188496988670089e-01, 8.88314979438837594e00,
             6.61191906371416295e01, 2.98635138197400131e02,
             8.81952221241769090e02, 1.71204761263407058e03,
             2.05107837782607147e03, 1.23033935479799725e03,
             2.15311535474403846e-08)
        d = (1.57449261107098347e01, 1.17693950891312499e02,
             5.37181101862009858e02, 1.62138957456669019e03,
             3.29079923573345963e03, 4.36261909014324716e03,
             3.43936767414372164e03, 1.23033935480374942e03)
        xnum = c[8] * z
        xden = z
        for i in range(7):
            xnum = (xnum + c[i]) * z
            xden = (xden + d[i]) * z
        res = (xnum + c[7]) / (xden + d[7])
        zsq = _np.trunc(z * 16.0) / 16.0
        delta = (z - zsq) * (z + zsq)
        erfc_val = _np.exp(-zsq * zsq) * _np.exp(-delta) * res
        out[m2] = erfc_val if complementary else (1.0 - erfc_val)

    m3 = (ax > 4.0) & (ax < 26.5)
    if _np.any(m3):
        z = ax[m3]
        p = (3.05326634961232344e-01, 3.60344899949804439e-01,
             1.25781726111229246e-01, 1.60837851487422766e-02,
             6.58749161529837803e-04, 1.63153871373020978e-02)
        q = (2.56852019228982242e00, 1.87295284992346047e00,
             5.27905102951428412e-01, 6.05183413124413191e-02,
             2.33520497626869185e-03)
        y = 1.0 / (z * z)
        xnum = p[5] * y
        xden = y
        for i in range(4):
            xnum = (xnum + p[i]) * y
            xden = (xden + q[i]) * y
        res = y * (xnum + p[4]) / (xden + q[4])
        res = (0.56418958354775628695 - res) / z
        zsq = _np.trunc(z * 16.0) / 16.0
        delta = (z - zsq) * (z + zsq)
        erfc_val = _np.exp(-zsq * zsq) * _np.exp(-delta) * res
        out[m3] = erfc_val if complementary else (1.0 - erfc_val)

    if complementary:
        return _np.where(x < 0.0, 2.0 - out, out)
    return _np.copysign(out, x)


def _erf_np(x):
    return _cody_erf_or_erfc(x, complementary=False)


def _erfc_np(x):
    return _cody_erf_or_erfc(x, complementary=True)


def _erfinv_np(x):
    import math as _math
    import numpy as _np
    x = _np.asarray(x, dtype=_np.float64)
    x_clamped = _np.clip(x, -1.0 + 1e-15, 1.0 - 1e-15)
    try:
        from scipy.special import erfinv as _scipy_erfinv
    except ImportError:
        _scipy_erfinv = None
    if _scipy_erfinv is not None:
        return _scipy_erfinv(x_clamped)
    # Pure-NumPy vectorized Winitzki initial approximation + 3 guarded Halley
    # refinements using cancellation-free erfc residuals for |x| > 0.5.
    ax = _np.abs(x_clamped)
    a = 0.147
    one_minus_ax = 1.0 - ax
    ln = _np.log(one_minus_ax * (1.0 + ax))
    t = 2.0 / (_np.pi * a) + ln * 0.5
    ay = _np.sqrt(_np.maximum(_np.sqrt(t * t - ln / a) - t, 0.0))
    inv_sqrt_pi = 2.0 / _math.sqrt(_math.pi)
    tail = ax > 0.5
    for _ in range(3):
        err = _np.where(tail, one_minus_ax - _erfc_np(ay), _erf_np(ay) - ax)
        dy = inv_sqrt_pi * _np.exp(-ay * ay)
        delta = err / _np.maximum(dy, 1e-300)
        denom = 1.0 + ay * delta
        step = _np.where(denom > 0.5, delta / _np.where(denom > 0.5, denom, 1.0), delta)
        ay = _np.maximum(ay - step, 0.0)
    return _np.copysign(ay, x_clamped)


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
    if _not_var(tensor): return tensor
    if a > b:
        raise ValueError("trunc_normal_: lower bound a must be <= upper bound b")
    import math as _math
    import numpy as _np
    # Exact inverse-CDF sampling on absolute interval [a, b], matching PyTorch.
    sqrt2 = _math.sqrt(2.0)
    low_u = _math.erf((float(a) - float(mean)) / (float(std) * sqrt2))
    high_u = _math.erf((float(b) - float(mean)) / (float(std) * sqrt2))
    if getattr(tensor, "_is_meta", False):
        # Preserve all five in-place writes without allocating or sampling
        # a host array proportional to the (possibly enormous) meta shape.
        with jt.no_grad():
            uniform_(tensor, low_u, high_u, generator)
            return tensor.erfinv_().mul_(float(std) * sqrt2).add_(float(mean)).clamp_(a, b)
    if generator is not None and hasattr(generator, "_rng"):
        u = generator._rng.uniform(low_u, high_u, size=tuple(int(d) for d in tensor.shape))
    elif generator is not None and hasattr(generator, "initial_seed"):
        rng = _np.random.RandomState(int(generator.initial_seed()) & 0xFFFFFFFF)
        u = rng.uniform(low_u, high_u, size=tuple(int(d) for d in tensor.shape))
    else:
        u = _np.random.uniform(low_u, high_u, size=tuple(int(d) for d in tensor.shape))
    z = _erfinv_np(u) * sqrt2
    x = _np.clip(z * float(std) + float(mean), float(a), float(b))
    with device_scope_like(tensor):
        src = jt.array(x, dtype="float64").cast(_jittor_dtype_name(tensor.dtype))
    return _assign(tensor, src)


def _fan(t):
    # Python ints, as torch returns: callers compute ``math.sqrt(scale / fan)``
    # and compare fans while building the model.
    sh = tuple(int(dim) for dim in t.shape)
    if len(sh) < 2:
        return sh[0], sh[0]
    num_input_fmaps, num_output_fmaps = sh[1], sh[0]
    rf = 1
    for s in sh[2:]:
        rf *= s
    return num_input_fmaps * rf, num_output_fmaps * rf


def _calculate_correct_fan(tensor, mode):
    mode = str(mode).lower()
    if mode not in ("fan_in", "fan_out"):
        raise ValueError("Mode %s not supported, please use fan_in or fan_out" % mode)
    fan_in, fan_out = get_install_context(jt).target_namespace.nn.init._calculate_fan_in_and_fan_out(tensor)
    return fan_in if mode == "fan_in" else fan_out


def _dirac(tensor, groups=1):
    """Identity ("Dirac delta") init for 3/4/5-D conv weights.

    Was `lambda t, *a, **k: t`: an outright no-op, so a model relying
    on dirac_ to start as an identity mapping started from whatever
    uninitialised memory the tensor held instead.
    """
    import numpy as _np
    shape = [int(d) for d in tensor.shape]
    if len(shape) not in (3, 4, 5):
        raise ValueError(
            "Only tensors with 3, 4, or 5 dimensions are supported")
    groups = int(groups)
    out_channels = shape[0]
    if out_channels % groups != 0:
        raise ValueError("dim 0 must be divisible by groups")
    out_per_group = out_channels // groups
    min_dim = min(out_per_group, shape[1])
    arr = _np.zeros(shape, dtype=_np.float64)
    centre = tuple(slice(d // 2, d // 2 + 1) for d in shape[2:])
    for g in range(groups):
        for d in range(min_dim):
            arr[(g * out_per_group + d, d) + centre] = 1.0
    tensor.assign(jt.array(arr).cast(_jittor_dtype_name(tensor.dtype)))
    return tensor


def _orth(t, gain=1.0):
    import numpy as _np
    from jittor._core.var import device_scope_like
    if int(t.numel()) == 0:
        return t
    sh = t.shape
    rows = int(sh[0])
    cols = int(t.numel() // rows) if len(sh) > 1 else 1
    dt = _jittor_dtype_name(t.dtype)
    flattened = _np.random.randn(rows, cols)
    if rows < cols:
        flattened = flattened.T
    q, r = _np.linalg.qr(flattened)
    ph = _np.sign(_np.diag(r))
    ph = _np.where(ph == 0, 1.0, ph)
    q = q * ph
    if rows < cols:
        q = q.T
    with device_scope_like(t):
        arr = jt.array((float(gain) * q).reshape(sh), dtype=dt)
        t.assign(arr if _jittor_dtype_name(arr.dtype) == dt else arr.cast(dt))
    return t


def _sparse(tensor, sparsity, std=0.01, generator=None):
    """Sparse init for a 2-D weight: was a no-op, now really sparse."""
    import numpy as _np
    shape = [int(d) for d in tensor.shape]
    if len(shape) != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    rows, cols = shape
    num_zeros = int(_np.ceil(float(sparsity) * rows))
    rng = _np.random.default_rng()
    arr = rng.normal(0.0, float(std), size=(rows, cols))
    for col in range(cols):
        zero_rows = rng.permutation(rows)[:num_zeros]
        arr[zero_rows, col] = 0.0
    tensor.assign(jt.array(arr).cast(_jittor_dtype_name(tensor.dtype)))
    return tensor


class _GuardedInit(types.ModuleType):
    _protected = set()

    def __reduce__(self):
        import importlib
        # Only the installed singleton can be restored by its public name.
        if self.__name__ == "torch.nn.init" and registry_for(jt).get(self.__name__) is self:
            return importlib.import_module, (self.__name__,)
        return super().__reduce__()

    def __setattr__(self, key, value):
        if key in self._protected:
            name = getattr(value, "__name__", "")
            if (not callable(value)) or name in ("_skip_init", "skip_init", "<lambda>"):
                return
        object.__setattr__(self, key, value)


def kaiming_normal_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu", generator=None):
    if not getattr(tensor, "_is_meta", False):
        return _native_initializer("kaiming_normal_", tensor, a, mode, nonlinearity, generator)
    from jittor.init._fan import calculate_std
    return normal_(tensor, 0.0, calculate_std(tensor, mode, nonlinearity, a), generator)


def gauss_(tensor, *args, **kwargs):
    return _native_initializer('gauss_', tensor, *args, **kwargs)


def xavier_uniform_(tensor, gain=1.0, generator=None):
    if generator is None and not getattr(tensor, "_is_meta", False):
        return _native_initializer('xavier_uniform_', tensor, gain)
    # Native xavier_uniform_ has no generator parameter. Its distribution is
    # uniform(-bound, bound) with bound = gain * sqrt(6 / (fan_in + fan_out));
    # route the draw through uniform_, which advances the shim Generator.
    if _not_var(tensor):
        return tensor
    import math
    from jittor.init._fan import _calculate_fan_in_and_fan_out
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tuple(tensor.shape))
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return uniform_(tensor, -bound, bound, generator)


def xavier_gauss_(tensor, *args, **kwargs):
    return _native_initializer('xavier_gauss_', tensor, *args, **kwargs)


def xavier_normal_(tensor, gain=1.0, generator=None):
    if generator is None and not getattr(tensor, "_is_meta", False):
        # jittor's xavier_normal implementation is named xavier_gauss_; native
        # jittor.init has no xavier_normal_ symbol.
        return _native_initializer('xavier_gauss_', tensor, gain)
    if _not_var(tensor):
        return tensor
    import math
    from jittor.init._fan import _calculate_fan_in_and_fan_out
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tuple(tensor.shape))
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return normal_(tensor, 0.0, std, generator)


def relu_invariant_gauss_(tensor, *args, **kwargs):
    return _native_initializer('relu_invariant_gauss_', tensor, *args, **kwargs)


def invariant_uniform_(tensor, *args, **kwargs):
    return _native_initializer('invariant_uniform_', tensor, *args, **kwargs)


_INITIALIZER_APIS = {
    'kaiming_normal_': kaiming_normal_,
    'kaiming_uniform_': kaiming_uniform_,
    'gauss_': gauss_,
    'xavier_uniform_': xavier_uniform_,
    'xavier_gauss_': xavier_gauss_,
    'xavier_normal_': xavier_normal_,
    'relu_invariant_gauss_': relu_invariant_gauss_,
    'invariant_uniform_': invariant_uniform_,
}

def _install_init_aliases(registry=None):
    _registry = registry_for(jt, registry)
    _modules = _registry.module_map
    _tensor_type = _registry.target_namespace.Var
    _target_nn = _registry.target_namespace.nn
    _init = types.ModuleType("torch.nn.init")
    _init.__package__ = "torch.nn"
    for _name, _value in vars(_native_init).items():
        if not _name.startswith("__"):
            setattr(_init, _name, _value)
    # Torch-style in-place initializers. uniform_/normal_ use the factory RNG
    # owner; remaining initializer limitations are registered below.

    # in-place inits are sometimes called on a NON-Var constant: jittor represents a
    # disabled affine term (e.g. LayerNorm(bias=False) -> self.bias = 0.0) as a Python
    # scalar, and a model's _init_weights may still call init.zeros_(module.bias) on it.
    # Such a constant isn't a learnable parameter, so initializing it is a no-op.
    # override with the tolerant versions (also covers jittor's own names)
    for name, fn in [("normal_", normal_), ("uniform_", uniform_),
                     ("kaiming_uniform_", kaiming_uniform_),
                     ("zeros_", zeros_), ("ones_", ones_), ("constant_", constant_),
                     ("trunc_normal_", trunc_normal_)]:
        setattr(_init, name, fn)
    # Reuse native kaiming/xavier/gauss mathematics, then the same no-grad
    # destination writeback as the Torch-style initializers above.
    for _nm in ("kaiming_normal_", "kaiming_uniform_", "gauss_",
                "xavier_uniform_", "xavier_gauss_", "xavier_normal_",
                "relu_invariant_gauss_", "invariant_uniform_"):
        # xavier_normal_ has no native jittor symbol (jittor names the same
        # distribution xavier_gauss_); install the Torch-style implementation
        # unconditionally instead of aliasing it to the native function, which
        # cannot accept a generator.
        if hasattr(_init, _nm) or _nm == "xavier_normal_":
            setattr(_init, _nm, _INITIALIZER_APIS[_nm])
            if hasattr(_tensor_type, _nm):
                setattr(_tensor_type, _nm, getattr(_init, _nm))
    # initializers torch has that jittor lacks -- best-effort implementations
    # jittor.init's own `_calculate_fan_in_and_fan_out` takes a *shape*; torch's
    # takes the tensor. Handed a tensor, the native one indexes it and returns
    # tensors, so bind the tensor adapter even though the name already exists.
    _init._calculate_fan_in_and_fan_out = _fan
    _init._calculate_correct_fan = _calculate_correct_fan
    if not hasattr(_init, "dirac_"):
        _init.dirac_ = _dirac
    if not hasattr(_init, "orthogonal_"):
        _init.orthogonal_ = _orth
    if not hasattr(_init, "sparse_"):
        _init.sparse_ = _sparse

    # torch.nn.init also exposes deprecated non-underscore spellings of the
    # in-place initializers (normal/xavier_normal/kaiming_uniform/kaiming_normal),
    # which forward to the `_` versions. Some older model code calls them. Add
    # each alias only when its `_` target exists and the alias is still missing.
    for tname in ("normal", "xavier_normal", "kaiming_uniform", "kaiming_normal"):
        target = tname + "_"
        if not hasattr(_init, tname) and hasattr(_init, target):
            setattr(_init, tname, getattr(_init, target))

    # Keep transformers/diffusers no_init_weights() from replacing jittor's
    # construction-time init functions with no-op stubs. torch.nn is jittor.nn
    # on the bare `import jittor as torch` path, and jittor.nn.Conv/Linear call
    # the same module-global init functions to allocate weights.
    guarded = _GuardedInit("torch.nn.init")
    protected = set()
    for key in dir(_init):
        if not key.startswith("__"):
            try:
                value = getattr(_init, key)
                object.__setattr__(guarded, key, value)
                if callable(value):
                    protected.add(key)
            except EXPECTED as exc:
                swallowed("torch/installers/nn_init.py _install_init_aliases: value = getattr(_init, key)", exc)
    object.__setattr__(guarded, "_protected", protected)
    _target_nn.init = guarded
    _modules["torch.nn.init"] = guarded
    register_api_bindings(
        guarded, "torch.nn.init",
        ("normal_", "uniform_", "zeros_", "ones_", "constant_", "trunc_normal_",
         "kaiming_uniform_", "kaiming_normal_", "gauss_", "xavier_uniform_",
         "xavier_gauss_", "xavier_normal_", "relu_invariant_gauss_",
         "invariant_uniform_", "_calculate_fan_in_and_fan_out",
         "_calculate_correct_fan", "dirac_", "orthogonal_", "sparse_"),
        Fidelity.APPROXIMATE,
        "Native initialization with retained trainability; generator arguments "
        "are not fully honored, truncated normal clamps samples, and some "
        "initializers use NumPy host sampling",
    )
