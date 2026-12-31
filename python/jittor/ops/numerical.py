"""Numerical tensor operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
import math
from jittor_core import Var
import jittor_core as _jittor_core
from jittor_core import ops as _native_ops
from .._core.flags import flags as _jt_flags
from .._runtime.dispatch import backend_op, registered_kernel, select_kernel, try_dispatch

_BACKEND_UNARY_EXT = backend_op("unary_ext")
_BACKEND_BINARY_EXT = backend_op("binary_ext")
_BACKEND_REDUCE_EXT = backend_op("reduce_ext")

# `jittor.ops.any_` and `all_` are the native ops (jittor/ops/__init__.py
# resolves every name it does not define there); asked for directly, without
# the import and the module `__getattr__` on every truth test.
#
# `_logical_reduce` reduces a bool Var straight into a bool result on CPU and
# CUDA (`any_`/`all_` give int32 there, which the `.bool()` below then casts:
# a second kernel per truth test). It answers NotImplemented for everything
# else.
_logical_reduce = getattr(_jittor_core, "_logical_reduce", None)


def _try_lastdim_bool_reduce(x, dim, keepdims, kind, op_name):
    if not isinstance(x, Var) or x.ndim < 1 or x.numel() == 0 or _jt_flags.profiler_enable:
        return None
    if isinstance(dim, int) and not isinstance(dim, bool):
        d = dim
    elif (isinstance(dim, (tuple, list)) and len(dim) == 1
          and isinstance(dim[0], int) and not isinstance(dim[0], bool)):
        d = dim[0]
    else:
        return None
    nd = d + x.ndim if d < 0 else d
    if nd != x.ndim - 1 or x.shape[nd] <= 0:
        return None
    if registered_kernel(op_name, "cuda") is not None:
        return None
    return _BACKEND_REDUCE_EXT(x, kind, 0.0, bool(keepdims))


def all(x, dim=(), keepdims=False, keepdim=None):
    """Reduce with logical AND. Takes `keepdims` or torch's `keepdim`."""
    if keepdim is not None:
        keepdims = keepdim
    fast = _try_lastdim_bool_reduce(x, dim, keepdims, 11, "tensor.all")
    if fast is not None:
        return fast
    result = try_dispatch("tensor.all", x, dim, keepdims)
    if result is not None:
        return result
    x = _as_truth(x)
    if _logical_reduce is not None:
        result = _logical_reduce(x, dim, keepdims, True)
        if result is not NotImplemented:
            return result
    return _native_ops.all_(x, dim, keepdims=keepdims).bool()


def any(x, dim=(), keepdims=False, keepdim=None):
    """Reduce with logical OR. Takes `keepdims` or torch's `keepdim`."""
    if keepdim is not None:
        keepdims = keepdim
    fast = _try_lastdim_bool_reduce(x, dim, keepdims, 10, "tensor.any")
    if fast is not None:
        return fast
    result = try_dispatch("tensor.any", x, dim, keepdims)
    if result is not None:
        return result
    x = _as_truth(x)
    if _logical_reduce is not None:
        result = _logical_reduce(x, dim, keepdims, False)
        if result is not NotImplemented:
            return result
    return _native_ops.any_(x, dim, keepdims=keepdims).bool()


def _as_truth(x):
    """Convert numeric inputs to truth values before logical reduction.

    The logical reductions run on their input's dtype, and CUDA has no atomic
    OR or AND on a floating-point type: ``any``/``all`` of a float tensor did
    not compile on the device (``reduce_op.cc``: no ``atomicOr`` for the
    argument list). Transformers' static KV cache asks exactly that of a bf16
    model, and ``any`` of a float32 mask-like tensor failed the same way.
    NaN counts as true, as in torch.
    """
    if isinstance(x, Var) and x.dtype.is_float():
        return x != 0
    # Preserve the existing numeric truth contract for non-floating inputs:
    # logical all([2, 4, 8]) is true, independently of integer bit patterns.
    if isinstance(x, Var) and _jittor_dtype_name(x.dtype) != "bool":
        return x != 0
    return x


def normalize(input, p=2, dim=1, eps=1e-12):
    r'''
    Performs L_p normalization of inputs over specified dimension.

    Args:

        input – input array of any shape

        p (float) – the exponent value in the norm formulation. Default: 2

        dim (int) – the dimension to reduce. Default: 1

        eps (float) – small value to avoid division by zero. Default: 1e-12

    .. note::
        This is now a thin alias for :func:`jittor.nn.normalize`; the two used
        to be separate implementations of the same name with **different
        semantics**, and this one was the odd one out. What changed here:

        * ``eps`` clamps the norm (``v / max(||v||_p, eps)``, torch's rule)
          instead of clamping the *sum of squares*, whose effective floor was
          ``sqrt(eps)``. With the old default of ``eps=1e-30`` the floor was
          ``1e-15``, so ``normalize([1e-20, 0])`` returned ``1e-5`` where torch
          returns ``1e-8``.
        * The default ``eps`` is torch's ``1e-12`` (was ``1e-30``).
        * ``p=1`` is protected at all. It used to divide by an unclamped sum of
          absolute values, so **a zero vector produced NaN**.
        * ``p=inf`` and other values of ``p`` work (used to hit an ``assert``).

    Example:

        >>> x = jt.random((6,3))
        [[0.18777736 0.9739261  0.77647036]
        [0.13710196 0.27282116 0.30533272]
        [0.7272278  0.5174613  0.9719775 ]
        [0.02566639 0.37504175 0.32676998]
        [0.0231761  0.5207773  0.70337296]
        [0.58966476 0.49547017 0.36724383]]

        >>> jt.normalize(x)
        [[0.14907198 0.7731768  0.61642134]
        [0.31750825 0.63181424 0.7071063 ]
        [0.5510936  0.39213243 0.736565  ]
        [0.05152962 0.7529597  0.656046  ]
        [0.02647221 0.59484214 0.80340654]
        [0.6910677  0.58067477 0.4303977 ]]
    '''
    from jittor.nn.functional.vector import normalize as _normalize
    return _normalize(input, p=p, dim=dim, eps=eps)


def _broadcast_shapes_num(a_shape, b_shape):
    sa = [int(s) for s in a_shape]
    sb = [int(s) for s in b_shape]
    nd = max(len(sa), len(sb))
    out = []
    for k in range(nd):
        da = sa[len(sa) - nd + k] if k >= nd - len(sa) else 1
        db = sb[len(sb) - nd + k] if k >= nd - len(sb) else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise RuntimeError(f"Shapes {sa} and {sb} are not broadcastable")
    return tuple(out)


def _reduce_broadcast_num(grad, target_shape):
    target_shape = tuple(int(s) for s in target_shape)
    gshape = tuple(int(s) for s in grad.shape)
    if gshape == target_shape:
        return grad
    ndim_diff = len(gshape) - len(target_shape)
    axes = list(range(ndim_diff))
    for i, (ts, gs) in enumerate(zip(target_shape, gshape[ndim_diff:])):
        if ts == 1 and gs != 1:
            axes.append(i + ndim_diff)
    if axes:
        grad = grad.sum(dims=axes, keepdims=True)
    if tuple(int(s) for s in grad.shape) != target_shape:
        grad = grad.reshape(target_shape)
    return grad


_BINARY_IEEE_SOURCES = {}


def _binary_ieee_for(a, b, func):
    import jittor as jt
    src = _BINARY_IEEE_SOURCES.get(func)
    if src is None:
        if len(_BINARY_IEEE_SOURCES) >= 64:
            _BINARY_IEEE_SOURCES.clear()
        src = _BINARY_IEEE_SOURCES[func] = f'''
        __inline_static__
        @python.jittor.auto_parallel(1)
        void kernel(int n0, int i0, in0_type* _a, in1_type* _b, out0_type* y) {{
            using namespace std;
            auto a = _a[i0];
            auto b = _b[i0];
            y[i0] = {func};
        }}
        kernel(in0->num, 0, in0_p, in1_p, out0_p);
        '''
    flags = jt.flags
    previous = flags.compile_options
    options = dict(previous)
    options["FLAGS: -O2 "] = 1
    flags.compile_options = options
    try:
        return jt.code(a.shape, a.dtype, [a, b], cpu_src=src, cuda_src=src)
    finally:
        flags.compile_options = previous


def _xlogy_safe(x, y):
    import jittor as jt
    from jittor._core.var import device_scope_like
    if not isinstance(x, Var) and not isinstance(y, Var):
        x = jt.array(x)
        y = jt.array(y)
    elif not isinstance(x, Var):
        with device_scope_like(y, prefer_reference=True):
            x = jt.array(x)
    elif not isinstance(y, Var):
        with device_scope_like(x, prefer_reference=True):
            y = jt.array(y)
    common = jt.binary_dtype_infer("add", x.dtype, y.dtype)
    common_dn = str(common).replace("torch.", "")
    if common_dn not in ("float16", "bfloat16", "float32", "float64"):
        common_dn = "float32"
    if str(x.dtype).replace("torch.", "") != common_dn:
        x = x.cast(common_dn)
    if str(y.dtype).replace("torch.", "") != common_dn:
        y = y.cast(common_dn)

    class _XLogY(jt.Function):
        def execute(self, a, b):
            self.a = a
            self.b = b
            with device_scope_like(a, prefer_reference=True):
                prod = a * jt.log(b)
                zero_cond = (a == 0) & jt.logical_not(jt.isnan(b))
                out = jt.ternary(zero_cond, jt.zeros_like(prod).stop_grad(), prod)
            if not a.is_stop_grad() or not b.is_stop_grad():
                out.start_grad()
            return out

        def grad(self, grad_output):
            a, b = self.a, self.b
            with device_scope_like(a, prefer_reference=True):
                log_b = jt.log(b)
                dx_factor = jt.ternary((a == 0) & (b == 0), jt.zeros_like(log_b), log_b)
                da = grad_output * dx_factor
                db = grad_output * (a / b)
            return _reduce_broadcast_num(da, a.shape), _reduce_broadcast_num(db, b.shape)

    return _XLogY.apply(x, y)


def hypot(a,b):
    import jittor as jt
    from jittor._core.var import device_scope_like
    res = _BACKEND_BINARY_EXT(a, b, 8)
    if res is not None:
        return res
    with device_scope_like(a, prefer_reference=True):
        aa = jt.abs(a)
        bb = jt.abs(b)
        any_inf = jt.isinf(a) | jt.isinf(b)
        safe_aa = jt.ternary(any_inf, jt.ones_like(aa).stop_grad(), aa)
        safe_bb = jt.ternary(any_inf, jt.ones_like(bb).stop_grad(), bb)
        # Use a single complementary mask so ties (|a| == |b|) route one
        # operand to mx and the other to mn instead of sending both gradients
        # to the second operand via BinaryOp::grad(maximum/minimum).
        swap = safe_aa >= safe_bb
        mx = jt.ternary(swap, safe_aa, safe_bb)
        mn = jt.ternary(swap, safe_bb, safe_aa)
        is_zero = (mx == 0)
        safe_mx = jt.ternary(is_zero, jt.ones_like(mx).stop_grad(), mx)
        r = mn / safe_mx
        finite_h = jt.ternary(is_zero, mx, mx * jt.sqrt(1.0 + r * r))
        inf_val = jt.full_like(finite_h, float("inf")).stop_grad()
        return jt.ternary(any_inf, inf_val, finite_h)


_DEGREES_PER_RADIAN = 180.0 / np.pi

_RADIANS_PER_DEGREE = np.pi / 180.0

def rad2deg(x):
    res = _BACKEND_UNARY_EXT(x, 24, 0.0, 0.0, 0)
    if res is not None:
        return res
    return x * _DEGREES_PER_RADIAN


def deg2rad(x):
    res = _BACKEND_UNARY_EXT(x, 23, 0.0, 0.0, 0)
    if res is not None:
        return res
    return x * _RADIANS_PER_DEGREE


def arctan2(y,x):
    res = _BACKEND_BINARY_EXT(y, x, 1)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("math.atan2", y, x)
    if fast is not None:
        return fast
    import jittor as jt
    from jittor._core.var import device_scope_like
    if not isinstance(y, Var):
        with device_scope_like(x, prefer_reference=True):
            y = jt.array(y)
    if not isinstance(x, Var):
        with device_scope_like(y, prefer_reference=True):
            x = jt.array(x)
    common = jt.binary_dtype_infer("add", y.dtype, x.dtype)
    out_dn = str(common).replace("torch.", "")
    if out_dn not in ("float16", "bfloat16", "float32", "float64"):
        out_dn = "float32"
    if str(y.dtype).replace("torch.", "") != out_dn:
        y = y.cast(out_dn)
    if str(x.dtype).replace("torch.", "") != out_dn:
        x = x.cast(out_dn)
    out_shape = _broadcast_shapes_num(y.shape, x.shape)

    class _Atan2(jt.Function):
        def execute(self, y_in, x_in):
            self.y = y_in
            self.x = x_in
            yb = jt.broadcast(y_in, out_shape) if tuple(int(s) for s in y_in.shape) != out_shape else y_in
            xb = jt.broadcast(x_in, out_shape) if tuple(int(s) for s in x_in.shape) != out_shape else x_in
            if yb.numel() == 0:
                return yb + xb
            if out_dn in ("float16", "bfloat16"):
                out = _binary_ieee_for(yb.cast("float32"), xb.cast("float32"), "atan2(a, b)").cast(out_dn)
            else:
                out = _binary_ieee_for(yb, xb, "atan2(a, b)")
            if not y_in.is_stop_grad() or not x_in.is_stop_grad():
                out.start_grad()
            return out

        def grad(self, grad_output):
            y_in, x_in = self.y, self.x
            denom = x_in * x_in + y_in * y_in
            dy = grad_output * (x_in / denom)
            dx = -grad_output * (y_in / denom)
            return _reduce_broadcast_num(dy, y_in.shape), _reduce_broadcast_num(dx, x_in.shape)

    return _Atan2.apply(y, x)


atan2 = arctan2

def log2(x):
    import jittor as jt
    res = _BACKEND_UNARY_EXT(x, 3, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.log2", x)
    if fast is not None:
        return fast
    return jt.log(x)/math.log(2.0)


def safe_log(x):
    import jittor as jt
    return jt.safe_clip(x, 1e-30, 1e30).log()


def _simple_for(x, func):
    """One elementwise C++ expression, compiled at ``-O2`` on purpose.

    It is for bodies that are exactly the expressions ``-ffinite-math-only`` is
    allowed to fold to a constant: the compiler has been told no operand is
    ever NaN or infinite, so ``x != x`` becomes false and ``|x| == inf``
    becomes false, and every hand-written NaN check silently stops checking.
    The float class predicates were its callers until they became unary ops
    that test the bit pattern instead (``type/fp_class_compute.h``), which no
    flag can fold and which fuse.

    This started as a workaround: CPU kernels were built with ``-Ofast``, which
    implies that promise, so the predicate had to escape the fused kernel's
    flags to work at all. Kernels now build at ``-O3`` instead of ``-Ofast``,
    which makes the escape **redundant on a default CPU build**.

    It is kept as defence in depth rather than deleted, for two reasons that
    are still true: the flags a kernel is compiled with are decided outside
    this function and a user's ``cc_flags``/``kernel_flags`` can put ``-Ofast``
    back; and CUDA kernels still carry nvcc's ``--use_fast_math``. Deleting it
    would trade a kernel that is slightly slower for a predicate whose
    correctness depends on build configuration -- and the failure mode is
    silent, which is what makes it the wrong trade.
    """
    import jittor as jt
    src = _SIMPLE_FOR_SOURCES.get(func)
    if src is None:
        if len(_SIMPLE_FOR_SOURCES) >= 64:
            _SIMPLE_FOR_SOURCES.clear()
        src = _SIMPLE_FOR_SOURCES[func] = f'''
        __inline_static__
        @python.jittor.auto_parallel(1)
        void kernel(int n0, int i0, in0_type* _x, out0_type* y) {{
            using namespace std;
            auto x = _x[i0];
            y[i0] = {func};
        }}
        kernel(in0->num, 0, in0_p, out0_p);
        '''
    # `flag_scope(compile_options={"FLAGS: -O2 ": 1})`, written out: the
    # caller's options with this one added, restored afterwards. The scope
    # object cost more than the code op it wrapped.
    flags = jt.flags
    previous = flags.compile_options
    options = dict(previous)
    options["FLAGS: -O2 "] = 1
    flags.compile_options = options
    try:
        return jt.code(x.shape, "bool", [x], cpu_src=src, cuda_src=src)
    finally:
        flags.compile_options = previous


# expression -> kernel source of `_simple_for`; callers use a handful of
# expressions, and the source was rebuilt on every call.
_SIMPLE_FOR_SOURCES = {}


def _ieee_acl():
    from jittor.backends.acl.kernels._soc import ieee_comparisons
    return ieee_comparisons()


def _inf_masks_acl(x):
    # On SoCs without IEEE comparisons (Ascend310P) x==+inf matches {nan,+inf}
    # and x==-inf matches {nan,-inf}; NaN is the only value in both masks.
    return x == float("inf"), x == float("-inf")


def _isnan_acl(x):
    import jittor as jt
    x = x if isinstance(x, Var) else jt.array(x)
    if not x.dtype.is_float(): return jt.zeros(x.shape, "bool")
    if not _ieee_acl():
        pos, neg = _inf_masks_acl(x)
        return jt.logical_and(pos, neg)
    return jt.ops.binary(x, x, "not_equal")


def _isinf_acl(x):
    import jittor as jt
    x = x if isinstance(x, Var) else jt.array(x)
    if not x.dtype.is_float(): return jt.zeros(x.shape, "bool")
    if not _ieee_acl():
        pos, neg = _inf_masks_acl(x)
        return jt.logical_xor(pos, neg)
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.isinf", x)
    if fast is not None:
        return fast
    return x.abs() == float("inf")


def _isfinite_acl(x):
    import jittor as jt
    from .._core.var import device_scope_like
    x = x if isinstance(x, Var) else jt.array(x)
    if not x.dtype.is_float():
        with device_scope_like(x, prefer_reference=True):
            return jt.ones(x.shape, "bool")
    if not _ieee_acl():
        pos, neg = _inf_masks_acl(x)
        return jt.logical_not(jt.logical_or(pos, neg))
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.isfinite", x)
    if fast is not None:
        return fast
    return x.abs() < float("inf")


def _isposinf_acl(x):
    import jittor as jt
    if not _ieee_acl():
        pos, neg = _inf_masks_acl(x)
        return jt.logical_and(pos, jt.logical_not(neg))
    return (x > 0) & _isinf_acl(x)


def _isneginf_acl(x):
    import jittor as jt
    if not _ieee_acl():
        pos, neg = _inf_masks_acl(x)
        return jt.logical_and(neg, jt.logical_not(pos))
    return (x < 0) & _isinf_acl(x)


def _classify(x, predicate, acl_body, integral):
    """One body for isnan/isinf/isfinite and the two signed-infinity variants.

    ``integral`` is the answer for a dtype that has neither nan nor infinity --
    torch's answer too: isnan/isinf are all-False over an integer tensor and
    isfinite is all-True. That used to fall out of casting the integer to float;
    saying it directly is what lets the float kernel keep the input's own type.
    """
    import jittor as jt
    x = x if isinstance(x, Var) else jt.array(x)
    if jt.core._checked_dtype_name(x.dtype).startswith("complex"):
        # torch: nan/inf if either part is, finite only if both parts are.
        # A complex value is not ordered, so the signed tests are refused.
        if predicate in ("isneginf", "isposinf"):
            raise TypeError("%s does not support complex inputs" % predicate)
        real = _classify(x.real, predicate, acl_body, integral)
        imag = _classify(x.imag, predicate, acl_body, integral)
        return (real & imag) if predicate == "isfinite" else (real | imag)
    if not x.dtype.is_float():
        from .._core.var import device_scope_like
        with device_scope_like(x, prefer_reference=True):
            return (jt.ones if integral else jt.zeros)(x.shape, "bool")
    return select_kernel("misc.classify", x)(x, predicate, acl_body)


def _classify_acl(x, predicate, acl_body):
    return acl_body(x)


def _classify_code(x, predicate, acl_body):
    """The predicate as a unary op that tests the bit pattern.

    It used to be a ``jt.code`` kernel of its own (``_simple_for``), pinned to
    ``-O2`` so that no fast-math flag could fold ``x != x`` away. The unary op
    keeps that guarantee by never comparing floats at all -- see
    ``type/fp_class_compute.h`` -- and, unlike the code kernel, it fuses with
    whatever reads or feeds it. The signed variants add a sign test, which no
    flag can fold either: ``x < 0`` is true of finite negatives too.
    """
    if predicate == "isneginf":
        return (x < 0) & _native_ops.unary(x, "isinf")
    if predicate == "isposinf":
        return (x > 0) & _native_ops.unary(x, "isinf")
    return _native_ops.unary(x, predicate)


def isnan(x):
    import jittor as jt
    return jt.misc._classify(x, "isnan", jt.misc._isnan_acl, False)


def isfinite(x):
    import jittor as jt
    return jt.misc._classify(x, "isfinite", jt.misc._isfinite_acl, True)


def isinf(x):
    import jittor as jt
    return jt.misc._classify(x, "isinf", jt.misc._isinf_acl, False)


def isneginf(x):
    import jittor as jt
    return jt.misc._classify(
        x, "isneginf", jt.misc._isneginf_acl, False)


def isposinf(x):
    import jittor as jt
    return jt.misc._classify(
        x, "isposinf", jt.misc._isposinf_acl, False)


def rsqrt(x):
    import jittor as jt
    res = _BACKEND_UNARY_EXT(x, 7, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("math.rsqrt", x)
    if fast is not None:
        return fast
    return 1/jt.sqrt(x)


def sinc(x):
    """Normalized sinc: ``sin(pi*x) / (pi*x)``, taken as ``1`` at ``x == 0``.

    The origin is a removable singularity, so the division is guarded rather
    than left to evaluate 0/0: both the value and the gradient there are the
    limit, which is what the mathematical definition and ``torch.sinc`` use.
    """
    angle = x * np.pi
    nonzero = angle != 0
    return nonzero.ternary(angle.sin() / nonzero.ternary(angle, 1.0), 1.0)


def all_equal(a: Var, b: Var) -> bool:
    return (a == b).all().item()


def _to_float(x: Var) -> Var:
    if _jittor_dtype_name(x.dtype) != "float64": x = x.float()
    return x


class Finfo:
    def __init__(self, *, bits, min_v, max_v, eps, tiny, resolution, dtype):
        self.bits = bits
        self.min = min_v
        self.max = max_v
        self.eps = eps
        self.tiny = tiny
        self.smallest_normal = tiny
        self.resolution = resolution
        self.dtype = dtype

    def __repr__(self):
        return (
            f"finfo(resolution={self.resolution}, min={self.min}, max={self.max}, "
            f"eps={self.eps}, tiny={self.tiny}, dtype={self.dtype})"
        )


bfloat16_finfo = Finfo(
    bits=16,
    min_v=-3.3895313892515355e38,
    max_v=3.3895313892515355e38,
    eps=0.0078125,
    tiny=1.1754943508222875e-38,
    resolution=0.01,
    dtype="bfloat16",
)

def finfo(dtype):
    if _jittor_dtype_name(dtype) == "bfloat16":
        return bfloat16_finfo
    if callable(dtype) and hasattr(dtype, "__name__"):
        dtype = dtype.__name__.split('.')[-1]
    else:
        dtype = _jittor_dtype_name(dtype).split('.')[-1]
    return np.finfo(dtype)


def iinfo(dtype):
    if callable(dtype) and hasattr(dtype, "__name__"):
        dtype = dtype.__name__.split('.')[-1]
    else:
        dtype = _jittor_dtype_name(dtype).split('.')[-1]
    return np.iinfo(dtype)


def expm1(x):
    import jittor as jt
    res = _BACKEND_UNARY_EXT(x, 5, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("math.expm1", x)
    if fast is not None:
        return fast
    # exp(x) rounds to 1 near zero. The factored identity below keeps
    # sinh(x) unhalved for subnormals and preserves negative zero (adding
    # the even part of exp(x) to sinh(-0) would yield positive zero).
    # Bound the arguments of both branches so inactive gradients stay finite.
    near = jt.abs(x) < 1.0
    small = jt.ternary(near, x, 0.0)
    local = jt.sinh(small) * (1.0 + jt.tanh(small * 0.5))
    tail = jt.exp(jt.ternary(near, 0.0, x)) - 1.0
    return jt.ternary(near, local, tail)
