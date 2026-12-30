"""Scan tensor operations."""

import numpy as np
import collections as _collections
from functools import wraps as _wraps
from .._core.function import Function
from .._runtime import dispatch as _dispatch_mod
from .._runtime.dispatch import backend_op, registered_kernel, select_kernel, try_dispatch

def _prod(x,dim=0):
    import jittor as jt
    x = jt.log(x)
    x = x.sum(dim=dim)
    return jt.exp(x)


def numpy_cumsum(x, dim=None):
    ''' cumsum implemented with numpy or cupy.

        This function should not be called directly. Instead, jittor.misc.cumsum is recommended.
    '''
    import jittor as jt
    def cumsum_forward(np, data):
        a = data['inputs'][0]
        b = data['outputs'][0]
        np.cumsum(a, axis=dim, out=b)

    def cumsum_backward(np, data):
        dout = data['dout']
        out = data['outputs'][0]
        np.cumsum(np.flip(dout, dim), axis=dim, out=out)
        np.copyto(out, np.flip(out, dim))
    dim = _cumsum_dim(dim, len(x.shape))
    return jt.numpy_code(x.shape, x.dtype, [x], cumsum_forward, [cumsum_backward])


def cub_cumsum(x, dim=None):
    ''' cumsum implemented with CUB.

        This function should not be called directly. Instead, jittor.misc.cumsum is recommended.
    '''
    from jittor.backends.cuda.kernels.misc.tensor_ops import _scan_2d_cuda

    # Strided kernels split the shape on either side of a canonical axis.
    dim = _cumsum_dim(dim, x.ndim)
    if x.ndim == 0 or x.numel() == 0:
        return x.clone()
    result = try_dispatch("tensor.cumsum", x, dim)
    if result is not None:
        return result

    last = x.ndim - 1
    if dim != last:
        x = x.transpose(dim, last)
    shape = x.shape
    if len(shape) > 2:
        x = x.reshape([-1, shape[-1]])
    x = _scan_2d_cuda(x, False)
    if len(shape) > 2:
        x = x.reshape(shape)
    return x.transpose(dim, last) if dim != last else x


def _cumsum_dim(dim, ndim):
    '''torch's dim contract: ``-ndim <= dim < ndim``, negatives from the end.

    The old guard was ``assert(dim >= -1 and dim < len(x.shape))``, which
    accepted exactly *one* negative value: ``cumsum(x, -2)`` on a 3-D tensor
    raised, while ``cumsum(x, 1)`` -- the same axis -- did not.
    '''
    if dim is None:
        dim = -1
    ndim = max(ndim, 1)
    if not -ndim <= dim < ndim:
        raise IndexError(
            "cumsum: dim %d is out of range for a %d-dimensional input"
            % (dim, ndim))
    return dim % ndim


def _scan_2d(x, reverse):
    '''Inclusive prefix sum along axis 1 of a 2-D var. The kernel, only.

    Which backend runs it is the one thing that varies here; the shape
    handling, the dim contract and the derivative all sit above it in
    :func:`cumsum` and :class:`_Cumsum`. The CPU side used to be
    ``jt.numpy_code``: a host callback that pulled the input out of the lazy
    graph, ran a Python function per execution, and carried its own separate
    backward.
    '''
    if x.dtype.is_complex():
        import jittor as jt
        # The real scan kernels do not implement complex compound addition.
        # Reuse them component-wise, keeping nonfinite components independent
        # (real + imag*1j would introduce Inf*0). Materialize before the
        # reinterpret view, and before kernels that require dense components.
        x = x.contiguous()
        real = _scan_2d(x.real.contiguous(), reverse)
        imag = _scan_2d(x.imag.contiguous(), reverse)
        pair = jt.concat([real.unsqueeze(-1), imag.unsqueeze(-1)], dim=-1)
        return jt.nn.view_as_complex(pair)
    kernel = select_kernel("misc.scan_2d", x, reverse)
    if kernel is None:
        raise NotImplementedError("cumsum has no scan kernel for this device")
    return kernel(x, reverse)


def _scan_2d_cpu(x, reverse):
    import jittor as jt
    from jittor._core.dtypes import dtype_name as _dtype_name
    index = "n - 1 - k" if reverse else "k"
    # The running sum is carried in float32 for a half input, not in the
    # element type. Two reasons, and the first one is that `y_type acc = 0;
    # acc += ...` did not compile at all for float16/bfloat16: the host structs
    # in `src/type/fp16_compute.h` carry comparisons and an implicit conversion
    # to float, and no compound assignment, so `jt.cumsum` on a half Var died
    # in the C++ compiler with "no match for 'operator+=' (operand types are
    # 'jittor::float16' and 'jittor::float16')" -- an op that simply did not
    # exist on CPU for these two dtypes.
    #
    # The second is that accumulating in the element type would be the wrong
    # answer even where it compiles. A scan is a reduction that keeps every
    # partial, so the error grows with the position: torch runs the scan in
    # `acc_type<T>` (float for both half types) and rounds once per output, and
    # over 4096 columns that is 4.55e-4 from the exact value for float16 where
    # a float16 accumulator is off by ~1e-2. The output stays at the input's
    # dtype either way, which is what torch returns.
    acc_type = "float32" if _dtype_name(x.dtype) in ("float16", "bfloat16") else "y_type"
    return jt.code(x.shape, x.dtype, [x], cpu_src=f'''
        @alias(x, in0)
        @alias(y, out0)
        int64 rows = y_shape0, n = y_shape1;
        for (int64 r = 0; r < rows; ++r) {{
            {acc_type} acc = 0;
            for (int64 k = 0; k < n; ++k) {{
                int64 i = {index};
                acc += ({acc_type})@x(r, i);
                @y(r, i) = acc;
            }}
        }}
    ''')


class _Cumsum(Function):
    '''cumsum's derivative, written once.

    ``d/dx_j sum_{i<=k} x_i`` is 1 exactly when ``j <= k``, so the gradient of
    an inclusive forward scan is an inclusive *reverse* scan of the seed. Each
    backend used to carry its own copy of that rule -- ``CubCumsumOp::grad`` in
    C++, a numpy flip/cumsum/flip in Python -- and neither knew about the
    other.
    '''

    def __init__(self, reverse=False):
        self.reverse = reverse

    def execute(self, x):
        import jittor as jt
        return jt.misc._scan_2d(x, self.reverse)

    def grad(self, g):
        if g is None:
            return None
        # Keep the transpose scan differentiable at every AD level instead of
        # exposing the backend's opaque code kernel as the backward graph.
        return _Cumsum(not self.reverse)(g)


_JT_SCAN = None
_BACKEND_SCAN = None
_BACKEND_CUMMINMAX = None
_SCAN_BOUND = False
_SCAN_STOCK_FNS = {}
_SCAN_CUDA_CACHE = {}
_ORIG_SCAN_SELECT_KERNEL = select_kernel


def _is_stock_cuda_scan_fn(fn, stock_fn_name):
    if fn is None:
        return True
    if (getattr(fn, "__name__", None) == stock_fn_name
            and getattr(fn, "__module__", "") == "jittor.backends.cuda.kernels.misc.tensor_ops"):
        stock_fn = _SCAN_STOCK_FNS.get(stock_fn_name)
        if stock_fn is None:
            from importlib import import_module as _imp_mod
            mod = _imp_mod("jittor.backends.cuda.kernels.misc.tensor_ops")
            stock_fn = getattr(mod, stock_fn_name, None)
            if stock_fn is not None:
                _SCAN_STOCK_FNS[stock_fn_name] = stock_fn
        return stock_fn is not None and fn is stock_fn
    return False


def _scan_cuda_uses_unified(op_name, stock_fn_name, x, dim):
    if _dispatch_mod.select_kernel is _ORIG_SCAN_SELECT_KERNEL:
        gen = _dispatch_mod.generation
        cached = _SCAN_CUDA_CACHE.get(op_name)
        if cached is not None and cached[0] == gen:
            if cached[1]:
                return True
        else:
            entries = _dispatch_mod._candidates(op_name, "cuda")
            stock_only = (
                len(entries) == 0
                or (len(entries) == 1
                    and entries[0].supports is None
                    and entries[0].dtypes is None
                    and entries[0].runtime_modes is None
                    and _is_stock_cuda_scan_fn(entries[0].implementation, stock_fn_name))
            )
            _SCAN_CUDA_CACHE[op_name] = (gen, stock_only)
            if stock_only:
                return True
    kernel = _dispatch_mod.select_kernel(op_name, x, dim)
    return _is_stock_cuda_scan_fn(kernel, stock_fn_name)


def _ensure_scan_bindings():
    global _JT_SCAN, _BACKEND_SCAN, _BACKEND_CUMMINMAX, _SCAN_BOUND
    if not _SCAN_BOUND:
        import jittor as jt
        from .._core.dtypes import dtype_name
        from .._runtime.dispatch import dispatch_context
        _JT_SCAN = jt
        backend_scan = backend_op("scan")
        cub_loaded = False

        def scan(x, dim, is_prod):
            nonlocal cub_loaded
            # Register the optional reverse scan before FastScanOp::grad
            # looks it up. Keep the shape guard in sync with fast_scan_op.cc.
            if (not cub_loaded and not is_prod and not jt.flags.no_grad
                    and x.requires_grad and dim == x.ndim - 1
                    and dtype_name(x.dtype) == "float32"):
                width = x.shape[-1]
                if (0 < width <= 128 and 8 <= x.numel() // width <= 2**31 - 8
                        and dispatch_context(x).backend == "cuda"):
                    from .._runtime.backend_libraries import get_library_ops
                    get_library_ops("cub", load=True)
                    cub_loaded = True
            return backend_scan(x, dim, is_prod)

        _BACKEND_SCAN = scan
        _BACKEND_CUMMINMAX = backend_op("cumminmax")
        _SCAN_BOUND = True


def _preserve_scan_grad(scan):
    # A scan depends only on x. Native temporaries (concat destinations,
    # extrema sentinels and custom Function tapes) can otherwise introduce
    # gradients even when the input is stopped.
    @_wraps(scan)
    def wrapped(x, dim=None):
        if not _SCAN_BOUND:
            _ensure_scan_bindings()
        if not _JT_SCAN.flags.no_grad and not x.requires_grad:
            with _JT_SCAN.no_grad():
                return scan(x, dim)
        return scan(x, dim)
    return wrapped


@_preserve_scan_grad
def cumsum(x, dim=None):
    '''
    Parameters:
    -----------
    x: jt.var
    dim: int

    Returns:
    --------
    the cumulative sum in dim of x

    One implementation for every backend. It used to be two, chosen by
    ``jt.flags.use_cuda``: CUB on CUDA and a numpy host callback on CPU, with a
    gradient rule each and a ``dim`` guard each.
    '''
    jt = _JT_SCAN
    dim = _cumsum_dim(dim, x.ndim)
    if isinstance(x, jt.Var) and x.ndim > 0 and x.numel() > 0:
        if _scan_cuda_uses_unified("tensor.cumsum", "_cumsum_cuda_fast", x, int(dim)):
            res = _BACKEND_SCAN(x, int(dim), False)
            if res is not None:
                return res
    result = try_dispatch("tensor.cumsum", x, dim)
    if result is not None:
        return result
    shape = list(x.shape)
    if len(shape) == 0:
        return x.clone()
    last = max(len(shape) - 1, 0)
    order = None
    if dim != last:
        order = list(range(len(shape)))
        order[dim], order[last] = order[last], order[dim]
        x = x.permute(order)
    moved_shape = x.shape
    if x.numel() == 0:
        # Nothing to scan, and the empty case has to be caught here rather than
        # in the kernel: flattening to 2-D cannot infer -1 against a zero-length
        # axis, and a zero-row result asks the CUDA block scan for a grid of
        # zero blocks -- "invalid configuration argument", raised
        # asynchronously, so it surfaces in whatever runs next.
        y = x.clone()
    elif len(moved_shape) == 2 and jt.flags.no_grad:
        # Inference on matrix rows already has the kernel's input layout.
        y = jt.misc._scan_2d(x, False)
    else:
        y = jt.misc._Cumsum.apply(
            x.reshape([-1, x.shape[-1]])).reshape(moved_shape)
    if order is not None:
        y = y.permute(order)
    return y


@_preserve_scan_grad
def cumprod(x, dim=None):
    """Inclusive cumulative product along dim."""
    jt = _JT_SCAN
    dim = _cumsum_dim(dim, x.ndim)
    if x.ndim == 0 or x.numel() == 0:
        return x.clone()
    can_scan = isinstance(x, jt.Var) and x.ndim > 0 and x.numel() > 0
    if can_scan:
        dname_fast = str(x.dtype)
        is_fp_scan = dname_fast in (
            "float32", "torch.float32", "float16", "torch.float16", "bfloat16", "torch.bfloat16"
        )
        if is_fp_scan and _scan_cuda_uses_unified("tensor.cumprod", "_cumprod_cuda_fast", x, int(dim)):
            is_f32 = dname_fast in ("float32", "torch.float32")
            needs_legacy_fusion = False
            if is_f32 and not (x.is_finished and (jt.flags.no_grad or x.is_stop_grad())):
                dim_size = int(x.shape[dim])
                if dim_size <= 4096:
                    if dim_size > 256:
                        needs_legacy_fusion = True
                    elif dim != x.ndim - 1:
                        inner = 1
                        for _s in x.shape[dim + 1:]:
                            inner *= int(_s)
                        needs_legacy_fusion = inner > 1
            if not needs_legacy_fusion:
                res = _BACKEND_SCAN(x, int(dim), True)
                if res is not None:
                    return res
    result = try_dispatch("tensor.cumprod", x, dim)
    if result is not None:
        return result
    if can_scan:
        res = _BACKEND_SCAN(x, int(dim), True)
        if res is not None:
            return res
    # Exact O(log L) Hillis-Steele parallel prefix product: preserves exact
    # forward values and arbitrary-order derivatives at zeros, negatives,
    # integers, and complex inputs without log/exp rounding or zero-masking
    # gradient loss.
    from jittor._core.dtypes import dtype_name as _dtype_name
    from jittor._core.var import device_scope_like
    L = int(x.shape[dim])
    if L <= 1:
        return x.clone()
    dname = _dtype_name(x.dtype)
    is_complex = dname in ("complex64", "complex128")
    one_dtype = ("float32" if dname == "complex64" else "float64") if is_complex else x.dtype
    y = x
    step = 1
    with device_scope_like(x, prefer_reference=True):
        while step < L:
            pad_shape = list(y.shape)
            pad_shape[dim] = step
            ones = jt.ones(pad_shape, dtype=one_dtype).stop_grad()
            if is_complex:
                ones = ones.cast(y.dtype).stop_grad()
            sl = [slice(None)] * y.ndim
            sl[dim] = slice(0, L - step)
            shifted = jt.concat([ones, y[tuple(sl)]], dim=dim)
            y = y * shifted
            step *= 2
    return y


_CumMax = _collections.namedtuple("cummax", ["values", "indices"])

_CumMin = _collections.namedtuple("cummin", ["values", "indices"])

_LINEAR_CUMMINMAX_DTYPES = (
    "float16", "bfloat16", "float32", "float64",
    "int32", "int64", "bool", "int8", "uint8", "int16", "uint16", "uint32",
)


def _cummax_min(x, dim, is_max):
    '''Prefix max/min + argmax/argmin along dim matching PyTorch semantics:
    latest-winner tie-breaking, latest-NaN propagation, winning operand signed
    zero, and exact scatter-add backward. Dispatches to precompiled CUDA/ACL
    O(L) kernels when available, then O(L) associative_scan + gather on CPU/
    CUDA/ACL fallback dtypes, with a generic latest-winner fallback for other
    backends/dtypes.'''
    jt = _JT_SCAN
    ndim = x.ndim
    eff_ndim = max(ndim, 1)
    if dim is None:
        dim = eff_ndim - 1
    else:
        import operator as _operator
        if isinstance(dim, bool):
            raise TypeError(f"dim must be an integer, got bool ({dim!r})")
        dim = _operator.index(dim)
    if not -eff_ndim <= dim < eff_ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-eff_ndim}, {eff_ndim - 1}], but got {dim})"
        )
    d = dim % eff_ndim
    if ndim == 0 or x.numel() == 0:
        from jittor._core.var import device_scope_like
        with device_scope_like(x, prefer_reference=True):
            return x.clone(), jt.zeros(x.shape, dtype="int64").stop_grad()
    if isinstance(x, jt.Var):
        tried_custom_cummin = False
        if not is_max and registered_kernel("tensor.cummin", "cuda") is not None:
            tried_custom_cummin = True
            fast = try_dispatch("tensor.cummin", x, int(d))
            if fast is not None:
                return fast[0], fast[1]
        res = _BACKEND_CUMMINMAX(x, int(d), not is_max)
        if res is not None:
            return res[0], res[1]
        if is_max:
            fast = try_dispatch("tensor.cummax", x, int(d))
            if fast is not None:
                return fast[0], fast[1]
        elif not tried_custom_cummin:
            fast = try_dispatch("tensor.cummin", x, int(d))
            if fast is not None:
                return fast[0], fast[1]
    from jittor._core.var import device_scope_like
    from jittor._core.dtypes import dtype_name as _dtype_name
    import math as _math
    import numpy as _np
    dt_name = _dtype_name(x.dtype)
    is_float = dt_name in ("float16", "bfloat16", "float32", "float64")
    from jittor._runtime.dispatch import dispatch_context as _dispatch_context
    backend_name = _dispatch_context(x).backend
    with device_scope_like(x, prefer_reference=True):
        use_linear_scan = (
            dt_name in _LINEAR_CUMMINMAX_DTYPES
            and (
                backend_name in ("cpu", "cuda")
                or (backend_name == "acl" and 1 <= ndim <= 8 and dt_name != "float64")
            )
        )
        if use_linear_scan:
            # O(L) latest-winner index derivation via ScanOp (which uses
            # right >= left / right <= left and right-wins NaN semantics),
            # followed by differentiable gather so signed zeros and scatter-add
            # gradients match PyTorch exactly.
            with jt.no_grad():
                work = x
                if dt_name in ("bool", "int8", "uint8", "int16", "uint16"):
                    work = x.int32()
                elif dt_name == "uint32":
                    work = x.int64()
                prefix = jt.associative_scan(
                    work, dim=d, op="max" if is_max else "min"
                )
                wins = (work == prefix)
                if is_float:
                    wins = wins | jt.isnan(work)
                L = int(x.shape[d])
                bshape = [1] * ndim
                bshape[d] = L
                pos = jt.arange(0, L, 1, dtype="int64").reshape(bshape).broadcast(x.shape)
                candidates = jt.ternary(wins, pos, jt.zeros_like(pos))
                idxs = jt.associative_scan(candidates, dim=d, op="max").stop_grad()
            if dt_name == "bool":
                vals = (jt.gather(work, d, idxs) != 0).stop_grad()
            elif (backend_name == "cpu"
                  and dt_name in ("float16", "bfloat16")
                  and not jt.flags.no_grad
                  and not x.is_stop_grad()):
                # CPU GetitemOp backward accumulates scatter-adds in the input dtype;
                # widen to FP32 so long winning runs do not saturate or overflow FP16/BF16.
                vals = jt.gather(x.float32(), d, idxs).cast(x.dtype)
            else:
                vals = jt.gather(x, d, idxs)
            return vals, idxs

        # Generic fallback for backends without native ScanOp (e.g. ROCm) or uint64.
        perm = [k for k in range(ndim) if k != d] + [d]
        xt = x.permute(perm)
        L = int(xt.shape[-1])
        tgt = list(xt.shape[:-1]) + [L, L]
        def _vals(mm):
            return mm.values if hasattr(mm, "values") else (
                mm[0] if isinstance(mm, (tuple, list)) else mm)
        with jt.no_grad():
            xe = xt.unsqueeze(-2).broadcast(tgt)
            if is_float:
                sentinel = -_math.inf if is_max else _math.inf
            elif dt_name == "bool":
                sentinel = False if is_max else True
            else:
                info = _np.iinfo(getattr(_np, dt_name))
                sentinel = int(info.min if is_max else info.max)
            ii = jt.arange(0, L, 1, dtype="int64").reshape([L, 1]).broadcast((L, L))
            jj = jt.arange(0, L, 1, dtype="int64").reshape([1, L]).broadcast((L, L))
            mask = (jj <= ii).broadcast(tgt)
            sval = jt.array(sentinel, dtype=dt_name).broadcast(tgt)
            masked = jt.ternary(mask, xe, sval)
            best_v = _vals(masked.max(dim=-1)) if is_max else _vals(masked.min(dim=-1))
            tie_mask = (xe == best_v.unsqueeze(-1)) & mask
            jj_b = jj.broadcast(tgt)
            neg_one = jt.full(tgt, -1, dtype="int64")
            idxs = _vals(jt.ternary(tie_mask, jj_b, neg_one).max(dim=-1))
            if is_float:
                nan_mask = jt.isnan(xe) & mask
                has_nan = nan_mask.any(dim=-1)
                last_nan = _vals(jt.ternary(nan_mask, jj_b, neg_one).max(dim=-1))
                idxs = jt.ternary(has_nan, last_nan, idxs)
            idxs = idxs.int64().stop_grad()
        if (dt_name in ("float16", "bfloat16")
                and not jt.flags.no_grad
                and not x.is_stop_grad()):
            vals = jt.gather(xt.float32(), -1, idxs).cast(xt.dtype)
        else:
            vals = jt.gather(xt, -1, idxs)
        inv = [0] * ndim
        for newpos, oldpos in enumerate(perm):
            inv[oldpos] = newpos
        return vals.permute(inv), idxs.permute(inv)


@_preserve_scan_grad
def cummax(x, dim=None):
    ''' torch's cummax(input, dim) -> namedtuple(values, indices). '''
    v, i = _cummax_min(x, dim, True)
    return _CumMax(v, i)


@_preserve_scan_grad
def cummin(x, dim=None):
    ''' torch's cummin(input, dim) -> namedtuple(values, indices). '''
    v, i = _cummax_min(x, dim, False)
    return _CumMin(v, i)


def numpy_cumprod(a, dim):
    import jittor as jt
    class CumprodFunc(Function):
        def forward_code(self, np, data):
            a = data["inputs"][0]
            b = data["outputs"][0]
            out = np.cumprod(a, self.dim)
            np.copyto(b, out)

        def backward_code(self, np, data):
            a, b, dout = data["inputs"]
            out = data["outputs"][0]

            sdim = a.shape[self.dim]
            dim = (len(a.shape)+1)*[1]
            dim[self.dim+1] = sdim
            res = np.tile(np.expand_dims(b, self.dim+1), dim)
            dout = np.tile(np.expand_dims(dout, self.dim+1), dim)

            dim[self.dim]=sdim
            dim[self.dim+1]=1
            a = np.tile(np.expand_dims(a, self.dim), dim)
            res = res/a

            mask = np.tril(np.ones((sdim, sdim)))
            for i in range(self.dim):
                mask = np.expand_dims(mask, 0)
            for i in range(len(a.shape)-self.dim-2):
                mask = np.expand_dims(mask, -1)
            res = np.sum(mask*res*dout, self.dim)

            np.copyto(out, res)

        def execute(self, a, dim):
            self.save_vars = a
            self.dim = dim
            self.res = jt.numpy_code(
                a.shape,
                a.dtype,
                [a],
                self.forward_code,
            )
            return self.res

        def grad(self, grad_a):
            a = self.save_vars
            b = self.res
            return jt.numpy_code(
                a.shape,
                a.dtype,
                [a, b, grad_a],
                self.backward_code,
            )

    func = CumprodFunc()
    if dim<0:
        dim+=len(a.shape)
    return func(a, dim)
