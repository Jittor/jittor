"""Torch numerical linalg operations."""

from math import prod as _prod

from ..._dispatch_mode import _active_threads
from ..._tf_fast import maybe_dispatch_unary_tf
from ...return_types import (
    linalg_cholesky_ex as _CholeskyExResult,
    linalg_cholesky_ex_out as _CholeskyExOutResult,
    linalg_eig as _EigResult,
    linalg_eigh as _EighResult,
    linalg_eigh_out as _EighOutResult,
    linalg_lstsq as _LstsqResult,
    linalg_lu_factor as _LUFactorResult,
    linalg_lu_factor_ex as _LUFactorExResult,
    linalg_lu_factor_ex_out as _LUFactorExOutResult,
    linalg_lu_factor_out as _LUFactorOutResult,
    linalg_qr as _QRFactors,
    linalg_slogdet as _SlogdetResult,
    svd as _SvdResult,
)


def _require_linalg_dtype(value, op_name):
    from jittor._core.dtypes import dtype_name
    name = dtype_name(value.dtype)
    if name in ("bool", "int8", "uint8", "int16", "int32", "int64", "uint16", "uint32", "uint64"):
        raise RuntimeError(
            f"linalg.{op_name}: Expected a floating point or complex tensor as input. Got {name}"
        )
    return name

def eye(n, m=None, dtype=None, device=None, requires_grad=False, out=None, **kwargs):
    """Create a square or rectangular identity matrix, on ``device``.

    ``device=`` used to be swallowed by ``**kwargs``: this function entered
    ``tensor_frontend(target.Var)`` with no device at all, so
    ``torch.eye(3, device="cuda:1")`` was built on the *ambient* device and
    reported ``cuda:0``. It is the only factory `_wrap_constructors` does not
    reach -- `_bind_missing` installs this one first, so the adapter that
    carries ``device`` into the placement scope sees ``torch.eye`` already
    present and leaves it alone -- which is why it was the last one still
    dropping the argument.
    """
    from . import (
        _dtype_to_str,
    )
    if kwargs:
        raise TypeError("eye() got unexpected keyword argument '%s'" % next(iter(kwargs)))
    if type(n) is not int:
        raise TypeError("eye(): argument 'n' (position 1) must be int, not %s" % type(n).__name__)
    if m is not None and type(m) is not int:
        raise TypeError("eye(): argument 'm' (position 2) must be int, not %s" % type(m).__name__)
    if n < 0:
        raise RuntimeError("n must be greater or equal to 0, got %d" % n)
    if m is not None and m < 0:
        raise RuntimeError("m must be greater or equal to 0, got %d" % m)
    if isinstance(dtype, str):
        raise TypeError("eye(): dtype must be torch.dtype")
    if _active_threads and out is None:
        from ...wrapper_subclass import dispatch_torch_dispatch
        args = (n,) if m is None else (n, m)
        handled, result = dispatch_torch_dispatch("eye", args, dict(kwargs, dtype=dtype, device=device))
        if handled:
            return result.requires_grad_(True) if requires_grad else result
    shape = (int(n), int(n)) if m is None else (int(n), int(m))
    import jittor as jt
    import jittor.init as _init
    from ...frontend import tensor_frontend
    from ...nested import _torch_register_leaf
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    if type(dtype) is type:
        dtype = {
            bool: target.bool, int: target.int64, float: target.float64,
            complex: target.complex128,
        }.get(dtype, dtype)
    if dtype is not None and not isinstance(dtype, target.dtype):
        raise TypeError("eye(): dtype must be torch.dtype")
    if out is not None:
        if dtype is not None and _dtype_to_str(dtype) != _dtype_to_str(out.dtype):
            raise RuntimeError("eye: dtype must match out dtype")
        if device is not None and target.device(device) != out.device:
            raise RuntimeError("eye: device must match out device")
        dtype, device = out.dtype, out.device
    with tensor_frontend(target.Var, device=device):
        result = _init.eye(shape, _dtype_to_str(dtype) or "float32")
        result.requires_grad = bool(requires_grad)
    if out is not None:
        if tuple(out.shape) != shape:
            out.assign(result)
        else:
            out.copy_(result)
        if requires_grad:
            out.requires_grad_(True)
        return out
    if requires_grad:
        _torch_register_leaf(result)
    return result


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    """Compute p-norm distances between corresponding rows of two tensors."""
    from . import (
        nn,
    )
    return nn.pairwise_distance(x1, x2, p=p, eps=eps, keepdim=keepdim)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """Compute cosine similarity along a tensor dimension."""
    from . import (
        nn,
    )
    if x1.dtype.is_complex() or x2.dtype.is_complex():
        from ...dtype_metadata import _torch_scalar_type_name
        from ..core import _result_type_many
        label = _torch_scalar_type_name(_result_type_many(x1, x2))
        raise RuntimeError(f"expected common dtype to be floating point, yet common dtype is {label}")
    return nn.cosine_similarity(x1, x2, dim=dim, eps=eps)


def svd(x, some=True, compute_uv=True, **kwargs):
    """Compute a singular value decomposition via Jittor's native linalg owner."""
    from jittor.linalg._helpers import _conj_T, _is_native_complex

    from . import (
        jt,
    )
    if not compute_uv:
        m, n = x.shape[-2:]
        batch = tuple(x.shape[:-2])
        s = jt.linalg.svdvals(x)
        if _is_native_complex(x):
            s = s.real

            def zero_basis(size):
                # Construct zeros as real scalar pairs. ACL Expand cannot
                # broadcast a complex scalar or a float64 component.
                shape = batch + (size, size, 2)
                from jittor._core.var import device_scope_like
                with device_scope_like(x, prefer_reference=True):
                    if x.element_size() == 16:
                        words = jt.zeros(shape[:-1] + (4,), dtype="float32")
                        pairs = jt.reinterpret_view(words, shape, "float64")
                    else:
                        pairs = jt.zeros(shape, dtype="float32")
                    return jt.nn.view_as_complex(pairs)
            return _SvdResult((zero_basis(m), s, zero_basis(n)))
        return _SvdResult((x.new_zeros(batch + (m, m)), s, x.new_zeros(batch + (n, n))))
    u, s, vh = jt.linalg.svd(x, full_matrices=not bool(some))
    if _is_native_complex(x):
        s = s.real
    v = _conj_T(vh)
    return _SvdResult((u, s, v))


def svd_lowrank(A, q=6, niter=2, M=None):
    """Return the truncated native SVD with right singular vectors in columns."""
    from operator import index

    from jittor.linalg._helpers import _conj_T, _is_native_complex

    from . import (
        jt,
    )
    q = 6 if q is None else index(q)
    if q < 0:
        raise ValueError("svd_lowrank requires a nonnegative rank")
    if M is not None:
        A = A - M
    u, s, vh = jt.linalg.svd(A)
    if _is_native_complex(A):
        s = s.real
    q = min(q, s.shape[-1])
    return u[..., :q], s[..., :q], _conj_T(vh[..., :q, :])


def pca_lowrank(A, q=6, center=True, niter=2):
    """Compute a low-rank decomposition after optional feature centering."""
    from . import (
        svd_lowrank,
    )
    centered = A - A.mean(-2, keepdims=True) if center else A
    return svd_lowrank(centered, q=q, niter=niter)


def qr(input, mode="reduced", *, out=None):
    """Return the QR factors with the torch.linalg.qr mode and named outputs."""
    import jittor.linalg as native_linalg
    if input.ndim < 2:
        raise RuntimeError("linalg.qr: The input tensor A must have at least 2 dimensions.")
    _require_linalg_dtype(input, "qr")

    return _linalg_out("qr", out, _QRFactors(native_linalg.qr(input, mode=mode)), input)


def det(input, *, out=None):
    """Matrix determinant with torch's shape: ``input.shape[:-2]`` (0-dim for one matrix).

    The native owner keeps a legacy trailing 1 for an unbatched input, which
    turned anything computed from one determinant into a batch of one.
    """
    from . import (
        jt,
    )
    return _linalg_out("det", out, jt.linalg.det(input).reshape(tuple(input.shape[:-2])), input)


def slogdet(input, *, out=None):
    """torch.linalg.slogdet: namedtuple(sign, logabsdet), each shaped ``input.shape[:-2]``."""
    import jittor.linalg as native_linalg
    sign, logabsdet = native_linalg.slogdet(input)
    shape = tuple(input.shape[:-2])
    return _linalg_out("slogdet", out, _SlogdetResult((sign.reshape(shape), logabsdet.reshape(shape))), input)


def logdet(input):
    """torch.logdet: log determinant for positive-det matrices, -inf for 0, nan for <0."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    sign, logabsdet = slogdet(input)
    if dtype_name(input.dtype).startswith("complex"):
        res = jt.log(sign) + logabsdet
    else:
        neg_inf = jt.full_like(logabsdet, float("-inf")).stop_grad()
        nan_val = jt.full_like(logabsdet, float("nan")).stop_grad()
        res = jt.where(sign > 0, logabsdet, jt.where(sign == 0, neg_inf, nan_val))
    if not input.requires_grad and res.requires_grad:
        res = res.detach()
    return res


def _get_cholesky_ex_result():
    return _CholeskyExResult


def cholesky_ex(input, *, upper=False, check_errors=False, out=None):
    """torch.linalg.cholesky_ex: return ``(L, info)`` with real per-batch potrf info."""
    import jittor as jt
    from jittor.linalg.decompositions import cholesky_ex as _native_cholesky_ex
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    _CholeskyEx = _get_cholesky_ex_result()
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        try:
            factor, info = _native_cholesky_ex(
                input, upper=bool(upper), check_errors=bool(check_errors)
            )
        except RuntimeError as exc:
            err_cls = getattr(getattr(target, "linalg", None), "LinAlgError", RuntimeError)
            if check_errors and "positive-definite" in str(exc) and err_cls is not RuntimeError:
                raise err_cls(str(exc)) from exc
            raise
    if out is not None:
        out_l, out_info = out
        if out_l.shape != factor.shape:
            out_l.resize_(factor.shape)
        out_l.copy_(factor)
        if out_info.shape != info.shape:
            out_info.resize_(info.shape)
        out_info.copy_(info)
        return _CholeskyExOutResult((out_l, out_info))
    return _CholeskyEx((factor, info))


def _run_in_frontend(fn, *args, **kwargs):
    from . import jt
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var):
        return fn(*args, **kwargs)


def _run_in_frontend_like(like, fn, *args, **kwargs):
    from . import jt
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=like, default_placement=False):
        return fn(*args, **kwargs)


_BACKEND_DOT = None
_BACKEND_LINALG_PAIR = None


def _get_backend_dot():
    global _BACKEND_DOT
    fn = _BACKEND_DOT
    if fn is None:
        from jittor._runtime.dispatch import backend_op
        fn = backend_op("dot")
        _BACKEND_DOT = fn
    return fn


def _get_backend_linalg_pair():
    global _BACKEND_LINALG_PAIR
    fn = _BACKEND_LINALG_PAIR
    if fn is None:
        from jittor._runtime.dispatch import backend_op
        fn = backend_op("linalg_pair")
        _BACKEND_LINALG_PAIR = fn
    return fn


def _check_out_autograd(op_name, out, *tensors):
    from . import jt
    if out is None or jt.flags.no_grad:
        return
    if any(getattr(t, "requires_grad", False) for t in (*tensors, out) if t is not None):
        raise RuntimeError(
            "%s(): functions with out=... arguments don't support automatic "
            "differentiation, but one of the arguments requires grad." % op_name
        )


def _linalg_out(name, out, result, *inputs):
    """Validate every output before writing any part of a decomposition."""
    if out is None:
        return result
    from . import jt
    from ..core import can_cast
    from ...tensor_state import compatibility_owner
    import warnings

    multi = isinstance(result, tuple)
    if multi and (not isinstance(out, (list, tuple)) or len(out) != len(result)):
        raise TypeError(f"{name}(): out must be a tuple of {len(result)} tensors")
    buffers = out if multi else (out,)
    values = result if multi else (result,)
    # These ATen out kernels accept category-preserving casts. The other
    # kernels require the result dtype, even for a wider output buffer.
    allow_cast = name in ("cond", "matrix_rank", "eig", "eigvals", "lstsq")
    for buf, value in zip(buffers, values):
        if not isinstance(buf, jt.Var):
            raise TypeError(f"{name}(): expected a Tensor in out, got {type(buf).__name__}")
        if not _same_device(buf, value):
            raise RuntimeError(f"{name}(): expected out on device {value.device}, got {buf.device}")
        if _linalg_dt_name(buf.dtype) != _linalg_dt_name(value.dtype):
            if not allow_cast or not can_cast(value.dtype, buf.dtype):
                raise RuntimeError(f"{name}(): expected out dtype {value.dtype}, got {buf.dtype}")
        if name not in ("cond", "matrix_rank", "norm", "matrix_norm", "eigvals"):
            _check_out_autograd(name, buf, *inputs)
    for buf, value in zip(buffers, values):
        if tuple(buf.shape) != tuple(value.shape):
            if buf.numel():
                warnings.warn(
                    f"An output with one or more elements was resized since it had shape {list(buf.shape)}, "
                    f"which does not match the required output shape {list(value.shape)}.",
                    UserWarning, stacklevel=3,
                )
            buf.resize_(value.shape)
        buf.copy_(value)
    if multi:
        result_type = getattr(compatibility_owner(jt).return_types, f"linalg_{name}_out")
        return result_type(buffers)
    return out


def _finish_linalg_out(op_name, out, result, inputs, *, exact_dtype=True):
    from ..core import _write_tensor_out
    from . import jt
    if not isinstance(out, jt.Var):
        raise TypeError(
            f"{op_name}(): argument 'out' must be Tensor, not {type(out).__name__}"
        )
    if not _same_device(out, result):
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, {result.device} and {out.device}!"
        )
    if exact_dtype and _linalg_dt_name(out.dtype) != _linalg_dt_name(result.dtype):
        raise RuntimeError(
            f"{op_name}(): expected out tensor to have dtype {result.dtype}, but got {out.dtype} instead"
        )
    return _write_tensor_out(out, result, op_name, inputs)


def dot(input, tensor, *, out=None):
    """torch.dot: 1-D inner product returning a 0-D scalar tensor."""
    from . import jt
    if out is not None:
        if not isinstance(out, jt.Var):
            raise TypeError(
                f"dot(): argument 'out' must be Tensor, not {type(out).__name__}"
            )
        _check_out_autograd("dot", out, input, tensor)
    if input.dtype != tensor.dtype:
        raise RuntimeError("dot : expected both vectors to have same dtype")
    if input.ndim != 1 or tensor.ndim != 1:
        raise RuntimeError(
            "1D tensors expected, but got %dD and %dD tensors"
            % (input.ndim, tensor.ndim))
    if int(input.shape[0]) != int(tensor.shape[0]):
        raise RuntimeError(
            "inconsistent tensor size, expected tensor [%d] and src [%d] to have the same number of elements"
            % (int(input.shape[0]), int(tensor.shape[0])))
    result = None
    _, VarCls, _ = _linalg_fast_ready()
    ta, tb = type(input), type(tensor)
    if ta is VarCls and tb is VarCls:
        dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
        result = dot_op(input, tensor)
    elif ta in (VarCls, jt.Var) and tb in (VarCls, jt.Var):
        dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
        result = _run_in_frontend_like(input, dot_op, input, tensor)
    if result is None:
        if isinstance(input, jt.Var):
            result = _run_in_frontend_like(
                input, lambda a, b: jt.sum(a * b).reshape(()), input, tensor
            )
        else:
            result = _run_in_frontend(lambda a, b: jt.sum(a * b).reshape(()), input, tensor)
    if out is not None:
        return _finish_linalg_out("dot", out, result, (input, tensor), exact_dtype=True)
    return result


def _canonical_dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def _same_device(a, b):
    da = getattr(a, "device", None)
    db = getattr(b, "device", None)
    if da is None or db is None:
        return True
    ta = getattr(da, "type", None)
    tb = getattr(db, "type", None)
    if ta is not None and tb is not None:
        return str(ta) == str(tb) and (getattr(da, "index", None) or 0) == (getattr(db, "index", None) or 0)
    return str(da) == str(db)


_EINSUM_PLAN_CACHE = {}
_EINSUM_FALLBACK = [None]
_TENSORDOT_FALLBACK = [None]
_LINALG_AC_STATE = [None]
_LINALG_NS = [None]
_LINALG_VAR_TYPE = [None]
_LINALG_FLOAT_DTYPES = frozenset(("float32", "float16", "bfloat16"))
_LINALG_ALL_FLOAT_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64"))
_LINALG_16F_DTYPES = frozenset(("float16", "bfloat16"))
_LINALG_FAST_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64", "int32", "int64"))
_LINALG_DT_CACHE = {}


def _linalg_fast_ready():
    ac = _LINALG_AC_STATE[0]
    if ac is None:
        from . import jt
        from ...amp import _autocast_state as ac
        from ...context import get_install_context
        _LINALG_AC_STATE[0] = ac
        ns = get_install_context(jt).target_namespace
        _LINALG_NS[0] = ns
        _LINALG_VAR_TYPE[0] = getattr(ns, "Var", jt.Var)
    ns = _LINALG_NS[0]
    return ac, _LINALG_VAR_TYPE[0], getattr(ns, "matmul", None) or ns.Var.matmul


def _linalg_dt_name(dt):
    if type(dt) is str:
        return dt
    try:
        s = _LINALG_DT_CACHE.get(dt)
    except TypeError:
        return _canonical_dtype_name(dt)
    if s is None:
        s = _canonical_dtype_name(dt)
        if len(_LINALG_DT_CACHE) < 64:
            _LINALG_DT_CACHE[dt] = s
    return s


def _compile_einsum_plan(equation, ndims):
    """Compile common 1- and 2-operand string einsum equations into direct tensor plans."""
    eq = equation.replace(" ", "")
    if "." in eq:
        return None
    if "->" in eq:
        parts = eq.split("->")
        if len(parts) != 2:
            return None
        lhs, out_sub = parts
        explicit = True
    else:
        lhs, out_sub = eq, None
        explicit = False
    in_subs = lhs.split(",")
    n_ops = len(in_subs)
    if n_ops != len(ndims) or n_ops not in (1, 2):
        return None
    for sub, nd in zip(in_subs, ndims):
        if len(sub) != nd:
            return None
        for ch in sub:
            if not ("a" <= ch <= "z" or "A" <= ch <= "Z"):
                return None
        if len(set(sub)) != nd:
            return None  # repeated label within an operand -> native fallback
    if explicit:
        if len(set(out_sub)) != len(out_sub):
            return None
        all_in = set("".join(in_subs))
        for ch in out_sub:
            if ch not in all_in:
                return None
    else:
        counts = {}
        for sub in in_subs:
            for ch in sub:
                counts[ch] = counts.get(ch, 0) + 1
        out_sub = "".join(sorted(ch for ch, c in counts.items() if c == 1))

    if n_ops == 1:
        sa = in_subs[0]
        if out_sub == sa:
            return ("u_id",)
        if len(out_sub) == len(sa):
            perm = tuple(sa.index(ch) for ch in out_sub)
            return ("u_perm", perm)
        out_set = set(out_sub)
        sum_dims = tuple(i for i, ch in enumerate(sa) if ch not in out_set)
        rem = [ch for ch in sa if ch in out_set]
        perm = tuple(rem.index(ch) for ch in out_sub)
        if perm == tuple(range(len(rem))):
            perm = None
        return ("u_sum", sum_dims, perm)

    sa, sb = in_subs
    set_a, set_b, set_o = set(sa), set(sb), set(out_sub)
    # Any axis private to A or B that is summed out -> fallback to native
    for ch in set_a - set_b:
        if ch not in set_o:
            return None
    for ch in set_b - set_a:
        if ch not in set_o:
            return None

    batch = [ch for ch in out_sub if ch in set_a and ch in set_b]
    free_a = [ch for ch in out_sub if ch in set_a and ch not in set_b]
    free_b = [ch for ch in out_sub if ch in set_b and ch not in set_a]
    contract = [ch for ch in sa if ch in set_b and ch not in set_o]

    # Exact shape equality checks needed for all shared labels (batch + contract)
    eq_pairs = tuple((sa.index(ch), sb.index(ch)) for ch in sa if ch in set_b)

    if not contract:
        if len(sa) == 1 and len(sb) == 1 and out_sub == sa + sb:
            return ("outer", eq_pairs)
        if sa == sb and out_sub == sa:
            return ("mul_same", eq_pairs)
        return None

    if not batch and not free_a and not free_b:
        if len(sa) == 1 and len(sb) == 1:
            return ("dot_1d", eq_pairs)
        if sa == sb:
            return ("mul_sum_all", eq_pairs)
        perm_b = tuple(sb.index(ch) for ch in sa)
        return ("mul_perm_sum_all", eq_pairs, perm_b)

    # Pure contraction with non-empty contract and at least one output axis
    if not free_a and not free_b:
        # e.g. "bij,bij->b"
        if sa == sb:
            sum_dims = tuple(sa.index(ch) for ch in contract)
            rem = [ch for ch in sa if ch in set_o]
            perm = tuple(rem.index(ch) for ch in out_sub)
            if perm == tuple(range(len(rem))):
                perm = None
            return ("mul_sum", eq_pairs, sum_dims, perm)
        return None

    # Special zero-reshape GEMM/BMM fast paths
    if len(free_a) == 1 and len(free_b) == 1 and len(contract) == 1:
        b_str = "".join(batch)
        fa_c, fb_c, ct_c = free_a[0], free_b[0], contract[0]
        if sa == b_str + fa_c + ct_c and out_sub == b_str + fa_c + fb_c:
            if sb == b_str + ct_c + fb_c:
                return ("mm_direct", eq_pairs)
            if sb == b_str + fb_c + ct_c:
                if not batch:
                    return ("mm_2d_nt", eq_pairs)
                return ("mm_nd_nt", eq_pairs)

    # General 2-operand contraction via permute -> reshape -> matmul -> reshape -> permute
    a_target = batch + free_a + contract
    b_target = batch + contract + free_b
    a_perm = tuple(sa.index(ch) for ch in a_target)
    if a_perm == tuple(range(len(sa))):
        a_perm = None
    b_perm = tuple(sb.index(ch) for ch in b_target)
    if b_perm == tuple(range(len(sb))):
        b_perm = None
    out_raw = batch + free_a + free_b
    out_perm = tuple(out_raw.index(ch) for ch in out_sub)
    if out_perm == tuple(range(len(out_raw))):
        out_perm = None
    return ("contract", eq_pairs, a_perm, b_perm,
            len(batch), len(free_a), len(free_b), len(contract), out_perm)


def einsum(equation, *operands):
    """torch.einsum with cached direct GEMM/BMM/dot/permute planning."""
    from . import jt
    if isinstance(equation, str):
        ops = operands[0] if (len(operands) == 1 and isinstance(operands[0], (list, tuple))) else operands
        n_ops = len(ops)
        if n_ops in (1, 2):
            ac, VarCls, torch_matmul = _linalg_fast_ready()
            if not ac.order:
                if n_ops == 1:
                    a = ops[0]
                    if type(a) is VarCls:
                        dt = _linalg_dt_name(a.dtype)
                        if dt in _LINALG_FAST_DTYPES:
                            key = (equation, (a.ndim,))
                            plan = _EINSUM_PLAN_CACHE.get(key, False)
                            if plan is False:
                                plan = _compile_einsum_plan(equation, (a.ndim,))
                                if len(_EINSUM_PLAN_CACHE) >= 512:
                                    _EINSUM_PLAN_CACHE.clear()
                                _EINSUM_PLAN_CACHE[key] = plan
                            if plan is not None:
                                kind = plan[0]
                                if kind == "u_id":
                                    return a.view(a.shape)
                                if kind == "u_perm":
                                    return a.permute(plan[1])
                                if kind == "u_sum":
                                    res = a.sum(plan[1])
                                    return res.permute(plan[2]) if plan[2] is not None else res
                else:
                    a, b = ops[0], ops[1]
                    if type(a) is VarCls and type(b) is VarCls and a.dtype == b.dtype:
                        dt = _linalg_dt_name(a.dtype)
                        if dt in _LINALG_FAST_DTYPES:
                            sa_shape = a.shape
                            sb_shape = b.shape
                            key = (equation, (len(sa_shape), len(sb_shape)))
                            plan = _EINSUM_PLAN_CACHE.get(key, False)
                            if plan is False:
                                plan = _compile_einsum_plan(equation, (len(sa_shape), len(sb_shape)))
                                if len(_EINSUM_PLAN_CACHE) >= 512:
                                    _EINSUM_PLAN_CACHE.clear()
                                _EINSUM_PLAN_CACHE[key] = plan
                            if plan is not None:
                                eq_pairs = plan[1]
                                shapes_match = True
                                for ia, ib in eq_pairs:
                                    if sa_shape[ia] != sb_shape[ib]:
                                        shapes_match = False
                                        break
                                if shapes_match:
                                    kind = plan[0]
                                    if kind == "mm_direct":
                                        if dt == "float16" and a.placement_backend == 0 and b.placement_backend == 0:
                                            return torch_matmul(a.float(), b.float()).cast(a.dtype)
                                        res = torch_matmul(a, b)
                                        return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "mm_2d_nt":
                                        if dt == "float16" and a.placement_backend == 0 and b.placement_backend == 0:
                                            return _run_in_frontend_like(a, jt.nn.matmul_transpose, a.float(), b.float()).cast(a.dtype)
                                        if dt in _LINALG_FLOAT_DTYPES and a.placement_backend == b.placement_backend:
                                            return _run_in_frontend_like(a, jt.nn.matmul_transpose, a, b)
                                        res = torch_matmul(a, b.transpose(0, 1))
                                        return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "mm_nd_nt":
                                        if dt == "float16" and a.placement_backend == 0 and b.placement_backend == 0:
                                            return torch_matmul(a.float(), b.float().transpose(-1, -2)).cast(a.dtype)
                                        res = torch_matmul(a, b.transpose(-1, -2))
                                        return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "dot_1d":
                                        if dt in _LINALG_FLOAT_DTYPES and a.placement_backend == 1 and b.placement_backend == 1:
                                            dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
                                            r = dot_op(a, b)
                                            if r is not None:
                                                return r
                                        if dt in _LINALG_16F_DTYPES:
                                            # Accumulate in FP32 (GEMM on CUDA, FP32 cast on CPU) to avoid 16f overflow.
                                            if a.placement_backend == 1 and b.placement_backend == 1:
                                                return torch_matmul(a.reshape((1, -1)), b.reshape((-1, 1))).reshape(())
                                            if a.placement_backend == 0 and b.placement_backend == 0:
                                                return (a.float() * b.float()).sum().cast(a.dtype)
                                        else:
                                            res = (a * b).sum()
                                            return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "outer":
                                        return a.unsqueeze(1) * b.unsqueeze(0)
                                    if kind == "mul_same":
                                        return a * b
                                    if kind == "mul_sum_all":
                                        if dt in _LINALG_16F_DTYPES:
                                            if a.placement_backend == 1 and b.placement_backend == 1:
                                                return torch_matmul(a.reshape((1, -1)), b.reshape((-1, 1))).reshape(())
                                            if a.placement_backend == 0 and b.placement_backend == 0:
                                                return (a.float() * b.float()).sum().cast(a.dtype)
                                        else:
                                            res = (a * b).sum()
                                            return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "mul_perm_sum_all":
                                        if dt not in _LINALG_16F_DTYPES:
                                            res = (a * b.permute(plan[2])).sum()
                                            return res.cast(a.dtype) if dt == "int32" and res.dtype != a.dtype else res
                                    if kind == "mul_sum":
                                        if dt not in _LINALG_16F_DTYPES:
                                            res = (a * b).sum(plan[2])
                                            if dt == "int32" and res.dtype != a.dtype:
                                                res = res.cast(a.dtype)
                                            return res.permute(plan[3]) if plan[3] is not None else res
                                    if kind == "contract":
                                        _, _, a_perm, b_perm, nb, nfa, nfb, nc, out_perm = plan
                                        ta = a.permute(a_perm) if a_perm is not None else a
                                        tb = b.permute(b_perm) if b_perm is not None else b
                                        as_ = ta.shape
                                        bs_ = tb.shape
                                        b_dims = tuple(as_[:nb])
                                        fa_dims = tuple(as_[nb:nb + nfa])
                                        fb_dims = tuple(bs_[nb + nc:])
                                        m_sz = 1
                                        for d in fa_dims:
                                            m_sz *= d
                                        k_sz = 1
                                        for d in as_[nb + nfa:]:
                                            k_sz *= d
                                        n_sz = 1
                                        for d in fb_dims:
                                            n_sz *= d
                                        if m_sz > 0 and k_sz > 0 and n_sz > 0:
                                            a_mat = ta.reshape(b_dims + (m_sz, k_sz))
                                            b_mat = tb.reshape(b_dims + (k_sz, n_sz))
                                            if dt == "float16" and a.placement_backend == 0 and b.placement_backend == 0:
                                                out = torch_matmul(a_mat.float(), b_mat.float()).cast(a.dtype)
                                            else:
                                                out = torch_matmul(a_mat, b_mat)
                                                if dt == "int32" and out.dtype != a.dtype:
                                                    out = out.cast(a.dtype)
                                            out_shape = b_dims + fa_dims + fb_dims
                                            if tuple(out.shape) != out_shape:
                                                out = out.reshape(out_shape)
                                            return out.permute(out_perm) if out_perm is not None else out
    from ...wrapper_subclass import dispatch_torch_function, dispatch_torch_dispatch
    all_args = (equation,) + operands
    handled, res = dispatch_torch_function(einsum, all_args, {})
    if handled:
        return res
    ns = _LINALG_NS[0]
    if ns is None:
        _linalg_fast_ready()
        ns = _LINALG_NS[0]
    aten = getattr(getattr(ns, "ops", None), "aten", None)
    aten_op = getattr(aten, "einsum", None)
    # Normalize equation/operands into canonical PyTorch form for ATen dispatch and
    # int32 contraction-vs-reduction analysis (matching python/jittor/linalg/contractions.py).
    _torch_subs = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    norm_eq = None
    norm_tensors = None
    if isinstance(equation, str):
        norm_eq = equation
        norm_tensors = list(operands[0]) if (len(operands) == 1 and isinstance(operands[0], (list, tuple))) else list(operands)
    else:
        _in_parts = []
        _norm_t = []
        _idx = 0
        _n_all = len(all_args)
        _valid_sub = True
        while _idx + 1 < _n_all:
            _norm_t.append(all_args[_idx])
            _sub = all_args[_idx + 1]
            if not isinstance(_sub, (list, tuple)):
                _valid_sub = False
                break
            _chars = []
            for _tok in _sub:
                if _tok is Ellipsis:
                    _chars.append("...")
                elif isinstance(_tok, int) and not isinstance(_tok, bool):
                    if _tok < 0 or _tok >= len(_torch_subs):
                        raise RuntimeError(
                            f"einsum(): subscript {_tok} is out of range [0, {len(_torch_subs)})"
                        )
                    _chars.append(_torch_subs[_tok])
                else:
                    _valid_sub = False
                    break
            if not _valid_sub:
                break
            _in_parts.append("".join(_chars))
            _idx += 2
        if _valid_sub and _in_parts:
            _eq_str = ",".join(_in_parts)
            if _idx < _n_all:
                _out_sub = all_args[_idx]
                if not isinstance(_out_sub, (list, tuple)):
                    _valid_sub = False
                else:
                    _out_chars = []
                    for _tok in _out_sub:
                        if _tok is Ellipsis:
                            _out_chars.append("...")
                        elif isinstance(_tok, int) and not isinstance(_tok, bool):
                            if _tok < 0 or _tok >= len(_torch_subs):
                                raise RuntimeError(
                                    f"einsum(): subscript {_tok} is out of range [0, {len(_torch_subs)})"
                                )
                            _out_chars.append(_torch_subs[_tok])
                        else:
                            _valid_sub = False
                            break
                    if _valid_sub:
                        _eq_str = _eq_str + "->" + "".join(_out_chars)
            if _valid_sub:
                norm_eq = _eq_str
                norm_tensors = _norm_t
    if aten_op is not None and norm_eq is not None and norm_tensors is not None:
        handled, res = dispatch_torch_dispatch(aten_op.default, (norm_eq, norm_tensors), {})
        if handled:
            return res
    # Collect Var operands across string-variadic, string-packed, and interleaved sublist forms.
    if isinstance(equation, str):
        packed = (len(operands) == 1 and isinstance(operands[0], (list, tuple)))
        var_items = [x for x in (operands[0] if packed else operands) if isinstance(x, jt.Var)]
    else:
        packed = False
        var_items = [all_args[i] for i in range(0, len(all_args) - (len(all_args) % 2), 2) if isinstance(all_args[i], jt.Var)]
    like_var = var_items[0] if var_items else (equation if isinstance(equation, jt.Var) else None)
    fb = _EINSUM_FALLBACK[0]
    fn = fb if fb is not None else jt.einsum
    # Consistent binary-contraction policy (P1-1 int32 wrap, P1-2 CPU FP16 FP32 accumulation).
    # For int32, only restore int32 when every reduced axis is a shared equal-size contraction
    # across >= 2 operands (preserving int64 promotion for independent/broadcast reductions).
    restore_dt = None
    call_eq = equation
    call_ops = operands
    if len(var_items) >= 2:
        d0 = var_items[0].dtype
        d0_name = _linalg_dt_name(d0)
        if all(_linalg_dt_name(v.dtype) == d0_name for v in var_items[1:]):
            if d0_name == "float16" and all(getattr(v, "placement_backend", -1) == 0 for v in var_items):
                restore_dt = d0
                if isinstance(equation, str):
                    if packed:
                        call_ops = ([x.float() if isinstance(x, jt.Var) else x for x in operands[0]],)
                    else:
                        call_ops = tuple(x.float() if isinstance(x, jt.Var) else x for x in operands)
                else:
                    w_all = list(all_args)
                    for i in range(0, len(w_all) - (len(w_all) % 2), 2):
                        if isinstance(w_all[i], jt.Var):
                            w_all[i] = w_all[i].float()
                    call_eq = w_all[0]
                    call_ops = tuple(w_all[1:])
            elif d0_name == "int32" and norm_eq is not None and norm_tensors is not None and len(norm_tensors) == len(var_items):
                _eq_clean = norm_eq.replace(" ", "")
                _lhs, _has_arrow, _rhs = _eq_clean.partition("->")
                _in_specs = _lhs.split(",")
                if len(_in_specs) == len(var_items):
                    _op_labels = []
                    _label_sizes = {}
                    _label_ops = {}
                    _parse_ok = True
                    _ell_ndim = 0
                    for _spec, _v in zip(_in_specs, var_items):
                        if "..." in _spec:
                            if _spec.count("...") > 1:
                                _parse_ok = False
                                break
                            _pre, _post = _spec.split("...")
                            _ed = _v.ndim - len(_pre) - len(_post)
                            if _ed < 0:
                                _parse_ok = False
                                break
                            if _ed > _ell_ndim:
                                _ell_ndim = _ed
                        elif len(_spec) != _v.ndim:
                            _parse_ok = False
                            break
                    if _parse_ok:
                        for _oi, (_spec, _v) in enumerate(zip(_in_specs, var_items)):
                            if "..." in _spec:
                                _pre, _post = _spec.split("...")
                                _ed = _v.ndim - len(_pre) - len(_post)
                                _elabs = [f"@{_ell_ndim - _ed + k}" for k in range(_ed)]
                                _labs = list(_pre) + _elabs + list(_post)
                            else:
                                _labs = list(_spec)
                            _op_labels.append(_labs)
                            for _ax, _lb in enumerate(_labs):
                                _sz = int(_v.shape[_ax])
                                _label_sizes.setdefault(_lb, []).append(_sz)
                                _label_ops.setdefault(_lb, set()).add(_oi)
                        if _has_arrow:
                            if "..." in _rhs:
                                _rpre, _rpost = _rhs.split("...", 1)
                                _out_set = set(_rpre) | {f"@{k}" for k in range(_ell_ndim)} | set(_rpost)
                            else:
                                _out_set = set(_rhs)
                        else:
                            _counts = {}
                            for _labs in _op_labels:
                                for _lb in _labs:
                                    _counts[_lb] = _counts.get(_lb, 0) + 1
                            _out_set = {_lb for _lb, _c in _counts.items() if _c == 1 or _lb.startswith("@")}
                        _reduced = [lb for lb in _label_sizes if lb not in _out_set]
                        if _reduced and all(
                            len(_label_ops[lb]) >= 2 and len(set(_label_sizes[lb])) == 1
                            for lb in _reduced
                        ):
                            restore_dt = d0
    res = (_run_in_frontend_like(like_var, fn, call_eq, *call_ops)
           if like_var is not None else _run_in_frontend(fn, call_eq, *call_ops))
    if restore_dt is not None and isinstance(res, jt.Var) and _linalg_dt_name(res.dtype) != _linalg_dt_name(restore_dt):
        res = res.cast(restore_dt)
    return res


def _ordered_contraction(ndim_a, ndim_b, dims):
    """Match A[..., K] with B[K, ...] or B[..., K] in the stated axis order."""
    if type(dims) is int:
        return (dims, False) if 0 < dims <= min(ndim_a, ndim_b) else None
    if not isinstance(dims, (tuple, list)) or len(dims) != 2:
        return None
    left, right = dims
    if not isinstance(left, (tuple, list)) or not isinstance(right, (tuple, list)):
        return None
    width = len(left)
    if not 0 < width <= min(ndim_a, ndim_b) or len(right) != width:
        return None

    leading = trailing = True
    for i, (a, b) in enumerate(zip(left, right)):
        if type(a) is not int or type(b) is not int:
            return None
        if (a + ndim_a if a < 0 else a) != ndim_a - width + i:
            return None
        if b < 0:
            b += ndim_b
        leading &= b == i
        trailing &= b == ndim_b - width + i
    # For full contraction both orders match. Prefer ordinary matmul.
    if leading or trailing:
        return width, not leading
    return None


def _try_tensordot_mm(a, b, dims, dtype, matmul):
    """Lower an ordered contraction, leaving broadcast and permutations to native."""
    sa, sb = a.shape, b.shape
    na, nb = len(sa), len(sb)
    layout = _ordered_contraction(na, nb, dims)
    if layout is None:
        return None
    width, transpose = layout
    start = nb - width if transpose else 0
    k = 1
    for i in range(width):
        size = sa[na - width + i]
        if size != sb[start + i] or not size:
            return None
        k *= size
    if (na == nb == 1 and dtype in _LINALG_FLOAT_DTYPES
            and a.placement_backend == b.placement_backend == 1):
        dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
        dot = dot_op(a, b)
        if dot is not None:
            return dot

    shape = None
    if na == nb == 2 and width == 1:
        if not sa[0] or not sb[0 if transpose else 1]:
            return None
    else:
        left = tuple(sa[:na - width])
        right = tuple(sb[:start] if transpose else sb[width:])
        shape = left + right
        m, n = _prod(left), _prod(right)
        if not m or not n:
            return None
        if na != 2 or width != 1:
            a = a.reshape((m, k))
        if nb != 2 or width != 1:
            b = b.reshape((n, k) if transpose else (k, n))

    widen = dtype == "float16" and a.placement_backend == b.placement_backend == 0
    x, y = (a.float(), b.float()) if widen else (a, b)
    if transpose and dtype in _LINALG_FLOAT_DTYPES and a.placement_backend == b.placement_backend:
        from . import jt
        result = _run_in_frontend_like(a, jt.nn.matmul_transpose, x, y)
    else:
        result = matmul(x, y.transpose(0, 1) if transpose else y)
    if widen or (dtype == "int32" and result.dtype != a.dtype):
        result = result.cast(a.dtype)
    if shape is None or tuple(result.shape) == shape:
        return result
    return result.reshape(shape)


def tensordot(a, b, dims=2, out=None):
    """Contract matching axes, using the active frontend's matrix product."""
    from . import jt
    if out is None:
        ac, tensor_type, matmul = _linalg_fast_ready()
        if (not ac.order and type(a) is tensor_type and type(b) is tensor_type
                and a.dtype == b.dtype):
            dtype = _linalg_dt_name(a.dtype)
            if dtype in _LINALG_FAST_DTYPES:
                result = _try_tensordot_mm(a, b, dims, dtype, matmul)
                if result is not None:
                    return result
    else:
        _check_out_autograd("tensordot", out, a, b)
    fallback = _TENSORDOT_FALLBACK[0]
    fn = fallback if fallback is not None else jt.tensordot
    like = a if isinstance(a, jt.Var) else b if isinstance(b, jt.Var) else None
    promote = False
    restore = False
    if isinstance(a, jt.Var) and isinstance(b, jt.Var) and a.dtype == b.dtype:
        dtype = _linalg_dt_name(a.dtype)
        promote = dtype == "float16" and a.placement_backend == b.placement_backend == 0
        restore = promote or dtype == "int32"
    x, y = (a.float(), b.float()) if promote else (a, b)
    if like is None:
        result = _run_in_frontend(fn, x, y, dims=dims)
    else:
        result = _run_in_frontend_like(like, fn, x, y, dims=dims)
    if restore and isinstance(result, jt.Var) and result.dtype != a.dtype:
        result = result.cast(a.dtype)
    if out is not None:
        return _finish_linalg_out("tensordot", out, result, (a, b))
    return result


def inner(input, other, *, out=None):
    """torch.inner: sum product over the last dimension of both inputs."""
    from . import jt
    if out is None:
        ac, VarCls, _ = _linalg_fast_ready()
        if (not ac.order and type(input) is VarCls and type(other) is VarCls
                and input.dtype == other.dtype):
            dt = _linalg_dt_name(input.dtype)
            if dt in _LINALG_ALL_FLOAT_DTYPES:
                ni, no = input.ndim, other.ndim
                if ni > 0 and no > 0:
                    if int(input.shape[-1]) != int(other.shape[-1]):
                        raise RuntimeError(
                            "inner: last dimensions must match, got %d and %d"
                            % (int(input.shape[-1]), int(other.shape[-1])))
                    if (ni == 1 and no == 1 and dt in _LINALG_FLOAT_DTYPES
                            and input.placement_backend == 1 and other.placement_backend == 1):
                        dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
                        res = dot_op(input, other)
                        if res is not None:
                            return res
                    elif (ni == 2 and no == 2 and dt == "float16"
                            and input.placement_backend == 0 and other.placement_backend == 0):
                        return _run_in_frontend_like(
                            input, jt.nn.matmul_transpose, input.float(), other.float()
                        ).cast(input.dtype)
                    elif (ni == 2 and no == 2 and dt in _LINALG_FLOAT_DTYPES
                            and input.placement_backend == other.placement_backend):
                        if (input.placement_backend == 1
                                and int(input.shape[0]) * int(other.shape[0]) <= 4096
                                and int(input.shape[1]) <= 8192):
                            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
                            res = lp_op(input, other, 0, 4)
                            if res is not None:
                                return res
                        return _run_in_frontend_like(input, jt.nn.matmul_transpose, input, other)
                    else:
                        return tensordot(input, other, dims=([-1], [-1]))
    _check_out_autograd("inner", out, input, other)
    in_dname = _linalg_dt_name(input.dtype)
    other_dname = _linalg_dt_name(other.dtype)
    like_var = input if isinstance(input, jt.Var) else (other if isinstance(other, jt.Var) else None)
    _run_fn = (lambda fn, *a: _run_in_frontend_like(like_var, fn, *a)) if like_var is not None else _run_in_frontend
    if input.ndim == 0 or other.ndim == 0:
        result = _run_fn(lambda a, b: a * b, input, other)
        target_dtype = result.dtype
    else:
        if in_dname != other_dname:
            raise RuntimeError("both inputs should have same dtype")
        target_dtype = input.dtype
        if int(input.shape[-1]) != int(other.shape[-1]):
            raise RuntimeError(
                "inner: last dimensions must match, got %d and %d"
                % (int(input.shape[-1]), int(other.shape[-1])))
        ac, VarCls, _ = _linalg_fast_ready()
        ti, to = type(input), type(other)
        if (not ac.order and input.ndim == 1 and other.ndim == 1
                and in_dname in _LINALG_FLOAT_DTYPES
                and getattr(input, "placement_backend", -1) == 1
                and getattr(other, "placement_backend", -1) == 1
                and ti in (VarCls, jt.Var) and to in (VarCls, jt.Var)):
            dot_op = _BACKEND_DOT if _BACKEND_DOT is not None else _get_backend_dot()
            if ti is VarCls and to is VarCls:
                result = dot_op(input, other)
            else:
                result = _run_fn(dot_op, input, other)
        elif (input.ndim == 2 and other.ndim == 2 and input.dtype == other.dtype
                and in_dname == "float16"
                and getattr(input, "placement_backend", -1) == 0
                and getattr(other, "placement_backend", -1) == 0):
            result = _run_fn(jt.nn.matmul_transpose, input.float(), other.float()).cast(target_dtype)
        elif input.ndim == 2 and other.ndim == 2 and input.dtype == other.dtype:
            result = None
            if (not ac.order and in_dname in _LINALG_FLOAT_DTYPES
                    and getattr(input, "placement_backend", -1) == 1
                    and getattr(other, "placement_backend", -1) == 1
                    and int(input.shape[0]) * int(other.shape[0]) <= 4096
                    and int(input.shape[1]) <= 8192
                    and ti in (VarCls, jt.Var) and to in (VarCls, jt.Var)):
                lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
                if ti is VarCls and to is VarCls:
                    result = lp_op(input, other, 0, 4)
                else:
                    result = _run_fn(lp_op, input, other, 0, 4)
            if result is None:
                result = _run_fn(jt.nn.matmul_transpose, input, other)
        else:
            result = None
        if result is None:
            if (in_dname == "float16"
                    and getattr(input, "placement_backend", -1) == 0
                    and getattr(other, "placement_backend", -1) == 0):
                result = _run_fn(
                    lambda a, b: jt.tensordot(a, b, dims=([-1], [-1])), input.float(), other.float()
                ).cast(target_dtype)
            else:
                result = _run_fn(
                    lambda a, b: jt.tensordot(a, b, dims=([-1], [-1])), input, other)
    if _canonical_dtype_name(result.dtype) != _canonical_dtype_name(target_dtype):
        result = result.cast(target_dtype)
    if out is not None:
        if not _same_device(out, result):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {result.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(result.dtype):
            raise RuntimeError(
                f"inner: Expected out tensor to have dtype {result.dtype}, but got {out.dtype}"
            )
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        return out
    return result


def cross(input, other, *, dim=-1, out=None):
    """torch.linalg.cross: 3-element vector cross product along ``dim``."""
    from . import jt
    _check_out_autograd("linalg.cross", out, input, other)
    if input.ndim != other.ndim:
        raise RuntimeError("linalg.cross: inputs must have the same number of dimensions.")
    ndim = input.ndim
    orig_dim = int(dim)
    axis = orig_dim + ndim if orig_dim < 0 else orig_dim
    if axis < 0 or axis >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_dim})"
        )
    if int(input.shape[axis]) != 3 or int(other.shape[axis]) != 3:
        raise RuntimeError(
            f"linalg.cross: inputs dimension {orig_dim} must have length 3. "
            f"Got {int(input.shape[axis])} and {int(other.shape[axis])}"
        )
    if _canonical_dtype_name(input.dtype) != _canonical_dtype_name(other.dtype):
        raise RuntimeError(
            f"expected scalar type {input.dtype} but found {other.dtype}"
        )
    result = None
    if (isinstance(input, jt.Var) and isinstance(other, jt.Var)
            and input.placement_backend == 1 and other.placement_backend == 1
            and tuple(input.shape) == tuple(other.shape)):
        _, VarCls, _ = _linalg_fast_ready()
        ti, to = type(input), type(other)
        if ti is VarCls and to is VarCls:
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = lp_op(input, other, axis, 3)
        elif ti in (VarCls, jt.Var) and to in (VarCls, jt.Var):
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = _run_in_frontend_like(input, lp_op, input, other, axis, 3)
    if result is None:
        if isinstance(input, jt.Var):
            result = _run_in_frontend_like(input, jt.cross, input, other, dim=axis)
        else:
            result = _run_in_frontend(jt.cross, input, other, dim=axis)
    if out is not None:
        if not _same_device(out, result):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {result.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(result.dtype):
            raise RuntimeError(
                f"linalg.cross: expected out tensor to have dtype {result.dtype}, got {out.dtype}"
            )
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        return out
    return result


def neg(input, *, out=None):
    """torch.neg: alias for torch.negative with optional ``out=``."""
    handled, res = maybe_dispatch_unary_tf(neg, input, out=out, op_name="neg")
    if handled:
        return res
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("neg", out, inputs=(input,))
    from .batch43 import validate_bool_operation; validate_bool_operation("neg", (input,))
    from . import jt
    result = _run_in_frontend(jt.negative, input)
    if out is not None:
        return _write_tensor_out(out, result, "neg", inputs=(input,))
    return result


def bitwise_left_shift(input, other, *, out=None):
    """torch.bitwise_left_shift backed by native ``jt.left_shift``."""
    from . import jt
    result = _run_in_frontend(jt.left_shift, input, other)
    if out is not None:
        out.copy_(result)
        return out
    return result


def bitwise_right_shift(input, other, *, out=None):
    """torch.bitwise_right_shift backed by native ``jt.right_shift``."""
    from . import jt
    result = _run_in_frontend(jt.right_shift, input, other)
    if out is not None:
        out.copy_(result)
        return out
    return result


def inverse(input, *, out=None):
    """Compute a matrix inverse via Jittor's native linalg owner."""
    from . import (
        jt,
    )
    return _linalg_out("inverse", out, jt.linalg.inv(input), input)


def vecdot(x, y, *, dim=-1, out=None):
    """``torch.linalg.vecdot``: vector dot product ``sum(conj(x) * y, dim=dim)``."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("sum", out, inputs=(x, y))
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    ndim = max(x.ndim, y.ndim)
    if ndim == 0:
        raise RuntimeError("vecdot expects inputs with at least 1 dimension")
    axis = int(dim)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
        )
    like = x if x.ndim >= y.ndim else y
    with tensor_frontend(target.Var, like=like):
        lhs = x.conj() if dtype_name(x.dtype).startswith("complex") else x
        prod = lhs * y
        result = jt.sum(prod, dim=axis, keepdims=False)
        if prod.ndim == 1:
            result = result.reshape(())
    if out is not None:
        return _write_tensor_out(out, result, "sum", inputs=(x, y))
    return result


def cholesky_solve(B, L, upper=False, *, out=None):
    """``torch.cholesky_solve``: solve ``A @ X = B`` given Cholesky factor ``L``."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("cholesky_solve", out, inputs=(B, L))
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    if dtype_name(B.dtype) != dtype_name(L.dtype):
        raise RuntimeError(
            "Expected b and A to have the same dtype, but found b of type "
            f"{dtype_name(B.dtype).title()} and A of type {dtype_name(L.dtype).title()} instead."
        )
    with tensor_frontend(target.Var, like=B):
        l_t = L.conj().transpose(-2, -1) if dtype_name(L.dtype).startswith("complex") else L.transpose(-2, -1)
        triangular = dict(left=True, _mask_grad=False)
        if upper:
            y = _run_in_frontend(jt.linalg.solve_triangular, l_t, B, upper=False, **triangular)
            result = _run_in_frontend(jt.linalg.solve_triangular, L, y, upper=True, **triangular)
        else:
            y = _run_in_frontend(jt.linalg.solve_triangular, L, B, upper=False, **triangular)
            result = _run_in_frontend(jt.linalg.solve_triangular, l_t, y, upper=True, **triangular)
    if out is not None:
        return _write_tensor_out(out, result, "cholesky_solve", inputs=(B, L))
    return result


def cov(input, *, correction=1, fweights=None, aweights=None):
    """``torch.cov``: estimate covariance matrix of variables in rows of ``input``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    from ...types import _dtype_to_str

    if input.ndim > 2:
        raise RuntimeError(f"cov(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        name = dtype_name(input.dtype)
        if name == "bool" or name.startswith(("int", "uint")):
            work_dtype = _dtype_to_str(target.get_default_dtype())
            x = input.cast(work_dtype)
        else:
            work_dtype = name
            x = input
        squeeze_scalar = x.ndim < 2
        if x.ndim == 0:
            x = x.reshape(1, 1)
        elif x.ndim == 1:
            x = x.reshape(1, -1)
        n = int(x.shape[1])

        w = None
        fw = None
        aw = None
        raw_weights = []
        if fweights is not None:
            fw_raw = fweights if isinstance(fweights, jt.Var) else target.as_tensor(fweights, device=x.device)
            if fw_raw.ndim > 1 or int(fw_raw.numel()) != n:
                raise RuntimeError("cov(): expected fweights to be 1D with length equal to input.size(-1)")
            raw_weights.append(fw_raw)
            fw_name = dtype_name(fw_raw.dtype)
            fw = fw_raw.reshape(1, n)
            if fw_name == "bool" or fw_name.startswith(("int", "uint")):
                fw = fw.cast("float64")
            w = fw
        if aweights is not None:
            aw_raw = aweights if isinstance(aweights, jt.Var) else target.as_tensor(aweights, device=x.device)
            if aw_raw.ndim > 1 or int(aw_raw.numel()) != n:
                raise RuntimeError("cov(): expected aweights to be 1D with length equal to input.size(-1)")
            raw_weights.append(aw_raw)
            aw_name = dtype_name(aw_raw.dtype)
            aw = aw_raw.reshape(1, n)
            if aw_name == "bool" or aw_name.startswith(("int", "uint")):
                aw = aw.cast(_dtype_to_str(target.get_default_dtype()))
            if w is None:
                w = aw
            else:
                w_promo = _dtype_to_str(target.result_type(w, aw))
                w = w.cast(w_promo) * aw.cast(w_promo)

        corr = int(correction)
        if w is None:
            is_cplx = str(work_dtype).startswith("complex")
            avg = jt.mean(x, dim=1, keepdims=True)
            xc = x - avg
            fact = float(max(n - corr, 0))
            xc_h = xc.transpose(1, 0).conj() if is_cplx else xc.transpose(1, 0)
            cov_mat = jt.matmul(xc, xc_h) / fact
        else:
            # Follow ATen Correlation.cpp promotion rules on original dtypes:
            # float64 weights with complex64 input promote to complex128 instead
            # of downcasting weights to float32 -> inf, while int64 fweights do
            # not spuriously widen float32/complex64 outputs to 64-bit.
            from ..core import _result_type_many
            out_dtype = _result_type_many(x, *raw_weights)
            is_cplx = str(out_dtype).startswith("complex")
            w_real_dtype = _dtype_to_str(w.dtype)
            if is_cplx and out_dtype == "complex128" and w_real_dtype != "float64":
                w_real_dtype = "float64"
            elif not is_cplx and out_dtype == "float64" and w_real_dtype != "float64":
                w_real_dtype = "float64"
            w_r = w.cast(w_real_dtype)
            x_work = x if _dtype_to_str(x.dtype) == out_dtype else x.cast(out_dtype)
            w_sum = jt.sum(w_r)
            w_norm = w_r / w_sum
            avg = jt.sum(x_work * w_norm.cast(out_dtype), dim=1, keepdims=True)
            xc = x_work - avg
            if aw is None:
                fact = jt.maximum(w_sum - corr, 0.0)
            else:
                aw_r = aw.cast(w_real_dtype)
                fact = jt.maximum(w_sum - corr * jt.sum(w_norm * aw_r), 0.0)
            xc_h = xc.transpose(1, 0).conj() if is_cplx else xc.transpose(1, 0)
            cov_mat = jt.matmul(xc * (w_r / fact).cast(out_dtype), xc_h)

        if squeeze_scalar:
            return cov_mat.reshape(())
        return cov_mat


def spmm(input, mat2, *, out=None):
    """``torch.spmm``: matrix multiplication supporting sparse COO or dense 2-D inputs."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("mm", out, inputs=(input, mat2))
    from . import jt, sparse_mm
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if getattr(input, "is_sparse", False):
        result = sparse_mm(input, mat2)
    else:
        if input.ndim != 2 or mat2.ndim != 2:
            raise RuntimeError(
                f"spmm expects 2D matrices, got {input.ndim}D and {mat2.ndim}D"
            )
        target = compatibility_owner(jt)
        with tensor_frontend(target.Var, like=input):
            in_dtype = dtype_name(input.dtype)
            if in_dtype.startswith(("int", "uint", "bool")):
                # Native matmul kernels target floating types on CUDA/CPU; compute in float64 and cast back.
                result = jt.matmul(input.cast("float64"), mat2.cast("float64")).cast(in_dtype)
            else:
                result = jt.matmul(input, mat2)
    if out is not None:
        return _write_tensor_out(out, result, "mm", inputs=(input, mat2))
    return result


def ger(input, vec2, *, out=None):
    """``torch.ger``: outer product alias for ``torch.outer`` with ``out=``."""
    from . import jt

    if out is not None:
        if not isinstance(out, jt.Var):
            raise TypeError(
                f"ger(): argument 'out' must be Tensor, not {type(out).__name__}"
            )
        _check_out_autograd("ger", out, input, vec2)
    result = None
    if (isinstance(input, jt.Var) and isinstance(vec2, jt.Var)
            and input.ndim == 1 and vec2.ndim == 1
            and input.placement_backend == 1 and vec2.placement_backend == 1):
        _, VarCls, _ = _linalg_fast_ready()
        ti, tv = type(input), type(vec2)
        if ti is VarCls and tv is VarCls:
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = lp_op(input, vec2, 0, 0)
        elif ti in (VarCls, jt.Var) and tv in (VarCls, jt.Var):
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = _run_in_frontend_like(input, lp_op, input, vec2, 0, 0)
    if result is None:
        if isinstance(input, jt.Var):
            result = _run_in_frontend_like(input, jt.outer, input, vec2)
        else:
            result = _run_in_frontend(jt.outer, input, vec2)
    if out is not None:
        return _finish_linalg_out("ger", out, result, (input, vec2), exact_dtype=False)
    return result


dsmm = spmm


def lstsq(A, B, rcond=None, *, driver=None, out=None):
    """``torch.linalg.lstsq``: least-squares solution and driver-specific diagnostics."""
    import numpy as np
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if A.ndim < 2:
        raise RuntimeError(f"linalg.lstsq: A must have at least 2 dimensions, got {A.ndim}")
    target = compatibility_owner(jt)
    m, n = int(A.shape[-2]), int(A.shape[-1])
    cuda = A.device.type == "cuda"
    if driver is None:
        driver = "gels" if cuda else "gelsy"
    if driver not in (("gels",) if cuda else ("gels", "gelsy", "gelsd", "gelss")):
        raise RuntimeError(f"linalg.lstsq: unsupported driver {driver!r} for {A.device}")
    b_is_1d = B.ndim == A.ndim - 1
    work_b = B.unsqueeze(-1) if b_is_1d else B
    dt_name = dtype_name(A.dtype)
    if dt_name not in ("float32", "float64", "complex64", "complex128") or B.dtype != A.dtype:
        raise RuntimeError("linalg.lstsq requires matching floating point or complex inputs")
    if B.device != A.device or work_b.ndim < 2 or work_b.shape[-2] != m:
        raise RuntimeError("linalg.lstsq: incompatible right hand side")

    real_dtype = "float64" if dt_name in ("float64", "complex128") else "float32"
    if m == 0 or n == 0:
        from jittor._core.var import device_scope_like
        batch = tuple(int(v) for v in A.shape[:-2])
        rhs = 1 if b_is_1d else int(B.shape[-1])
        sol_shape = batch + (n,) if b_is_1d else batch + (n, rhs)
        with device_scope_like(A, prefer_reference=True):
            sol = jt.zeros(sol_shape, dtype=A.dtype)
            res = jt.empty(batch + (0,), dtype=real_dtype)
            rank = jt.zeros(batch, dtype="int64")
            singular = jt.empty(batch + (0,), dtype=real_dtype)
        return _linalg_out("lstsq", out, _LstsqResult((sol, res, rank, singular)), A, B)

    from contextlib import nullcontext
    grad_ctx = nullcontext() if (A.requires_grad or B.requires_grad) else jt.no_grad()
    with grad_ctx, tensor_frontend(target.Var, like=A):
        if driver == "gels":
            # GELS assumes full rank. QR (or QR of A^H for the minimum-norm
            # wide system) does not discard small singular values via rcond.
            if m >= n:
                q, r = jt.linalg.qr(A)
                rhs = jt.matmul(q.transpose(-2, -1).conj(), work_b)
                sol = jt.linalg.solve_triangular(r, rhs, upper=True)
            else:
                q, r = jt.linalg.qr(A.transpose(-2, -1).conj())
                rhs = jt.linalg.solve_triangular(r.transpose(-2, -1).conj(), work_b, upper=False)
                sol = jt.matmul(q, rhs)
            rank = jt.empty((0,), dtype="int64")
            singular = jt.empty((0,), dtype=real_dtype)
        else:
            u, singular, vh = jt.linalg.svd(A)
            eps = np.finfo(real_dtype).eps
            cutoff = max(m, n) * eps if rcond is None else float(rcond)
            valid = singular > jt.max(singular, dim=-1, keepdims=True) * (eps if cutoff < 0 else cutoff)
            rank = jt.sum(valid.int64(), dim=-1).int64().reshape(tuple(A.shape[:-2]))
            safe_s = jt.where(valid, singular, jt.ones_like(singular))
            s_inv = jt.where(valid, 1.0 / safe_s, jt.zeros_like(singular))
            rhs = jt.matmul(u.transpose(-2, -1).conj(), work_b)
            sol = jt.matmul(vh.transpose(-2, -1).conj(), s_inv.unsqueeze(-1) * rhs)
            if driver == "gelsy":
                singular = jt.empty((0,), dtype=real_dtype)

        if m > n and driver != "gelsy" and (driver == "gels" or bool((rank == n).all().item())):
            diff = work_b - jt.matmul(A, sol)
            sq = diff.abs() ** 2 if dt_name.startswith("complex") else diff * diff
            res = jt.sum(sq, dim=-2)
        else:
            res = jt.empty((0,), dtype=real_dtype)
        if b_is_1d:
            sol = sol.squeeze(-1)
        return _linalg_out("lstsq", out, _LstsqResult((sol, res, rank, singular)), A, B)


def solve(A, B, *, left=True, out=None):
    """Solve ``A @ X = B`` or, with ``left=False``, ``X @ A = B``.

    ``X @ A = B`` is ``A^T @ X^T = B^T``, so the right-hand form reuses the
    native left solve on transposed operands.
    """
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("_linalg_solve_ex", out, inputs=(A, B))
    from . import (
        jt,
    )
    if left:
        result = jt.linalg.solve(A, B)
    else:
        result = jt.linalg.solve(
            A.transpose(-2, -1), B.transpose(-2, -1)).transpose(-2, -1)
    if out is not None:
        return _write_tensor_out(out, result, "_linalg_solve_ex", inputs=(A, B))
    return result


def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    """Solve a triangular linear system ``A @ X = B`` or ``X @ A = B``."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("linalg_solve_triangular", out, inputs=(A, B))
    from . import jt
    result = _run_in_frontend(
        jt.linalg.solve_triangular,
        A, B, upper=upper, left=left, unitriangular=unitriangular,
    )
    if out is not None:
        return _write_tensor_out(out, result, "linalg_solve_triangular", inputs=(A, B))
    return result


def _trace_impl(input):
    from . import (
        jt,
    )
    if input.ndim != 2:
        raise RuntimeError(f"trace: expected a matrix, but got tensor with dim {input.ndim}")
    if _canonical_dtype_name(input.dtype) == "bool":
        raise NotImplementedError('trace not implemented for Bool')
    size = min(int(input.shape[0]), int(input.shape[1]))
    if size == 0:
        return input.reshape((-1,))[:0].sum()
    if isinstance(input, jt.Var) and input.ndim == 2:
        from jittor._runtime.dispatch import backend_op, try_dispatch
        res = backend_op("shape")(input, 0, 0, 4)
        if res is not None:
            return res
        dispatched = try_dispatch("linalg.trace", input)
        if dispatched is not None:
            return dispatched
    return input.reindex([size], ["i0", "i0"]).sum()


def trace(input):
    """Return the sum of a tensor's main matrix diagonal."""
    from . import (
        _trace_impl,
    )
    return _trace_impl(input)


def _diag_embed_impl(input, offset=0, dim1=-2, dim2=-1):
    from . import (
        jt,
    )
    from jittor._core.var import device_scope_like
    if input.ndim < 1:
        raise RuntimeError("diag_embed: input must have at least 1 dimension")
    out_ndim = input.ndim + 1
    d1 = int(dim1) + out_ndim if int(dim1) < 0 else int(dim1)
    d2 = int(dim2) + out_ndim if int(dim2) < 0 else int(dim2)
    if not (0 <= d1 < out_ndim and 0 <= d2 < out_ndim) or d1 == d2:
        raise IndexError(f"diag_embed: invalid dim1={dim1}, dim2={dim2} for output rank {out_ndim}")
    off = int(offset)
    diag_len = int(input.shape[-1])
    mat_size = diag_len + abs(off)
    n_batch = input.ndim - 1
    out_shape = list(input.shape[:-1]) + [mat_size, mat_size]
    with device_scope_like(input, prefer_reference=True):
        if mat_size == 0 or diag_len == 0 or input.numel() == 0:
            dname = _canonical_dtype_name(input.dtype)
            if dname in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
                zero_anchor = input.reshape((-1,))[:0].sum().cast(input.dtype)
                out = zero_anchor.broadcast(tuple(out_shape))
            else:
                out = jt.zeros(tuple(out_shape), dtype=input.dtype)
        else:
            src_idx = [f"i{k}" for k in range(n_batch)] + [
                f"i{n_batch}" if off >= 0 else f"i{n_batch + 1}"
            ]
            overflow = (
                [f"i{n_batch}+{off}!=i{n_batch + 1}"]
                if off >= 0
                else [f"i{n_batch}!=i{n_batch + 1}+{-off}"]
            )
            out = input.reindex(out_shape, src_idx, overflow_conditions=overflow)
    if (d1, d2) != (out_ndim - 2, out_ndim - 1):
        perm = [None] * out_ndim
        perm[d1] = n_batch
        perm[d2] = n_batch + 1
        bi = 0
        for axis in range(out_ndim):
            if perm[axis] is None:
                perm[axis] = bi
                bi += 1
        out = out.permute(*perm)
    return out


def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    """Embed the final dimension of a tensor along a matrix diagonal."""
    from . import (
        _diag_embed_impl,
    )
    return _diag_embed_impl(input, offset=offset, dim1=dim1, dim2=dim2)


def _diagflat_impl(input, offset=0):
    from . import (
        _diag_embed_impl,
    )
    return _diag_embed_impl(input.reshape((-1,)), offset=offset)


def diagflat(input, offset=0):
    """Flatten an input and embed it along a matrix diagonal."""
    from . import (
        _diagflat_impl,
    )
    return _diagflat_impl(input, offset=offset)


def _mv_impl(input, vec, out=None):
    from . import (
        jt,
    )
    if out is not None:
        if not isinstance(out, jt.Var):
            raise TypeError(
                f"mv(): argument 'out' must be Tensor, not {type(out).__name__}"
            )
        _check_out_autograd("mv", out, input, vec)
    if input.dtype != vec.dtype:
        raise RuntimeError(f"expected scalar type {input.dtype} but found {vec.dtype}")
    if input.ndim != 2 or vec.ndim != 1:
        raise RuntimeError(
            "mv: expected a 2-D matrix and a 1-D vector, got "
            f"{input.ndim}-D and {vec.ndim}-D tensors")
    if input.shape[1] != vec.shape[0]:
        raise RuntimeError(
            "mv: size mismatch, matrix has %s columns but vector has %s elements"
            % (input.shape[1], vec.shape[0]))
    result = None
    _, VarCls, _ = _linalg_fast_ready()
    ti, tv = type(input), type(vec)
    if ti is VarCls and tv is VarCls:
        lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
        result = lp_op(input, vec, 0, 2)
    elif ti in (VarCls, jt.Var) and tv in (VarCls, jt.Var):
        lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
        result = _run_in_frontend_like(input, lp_op, input, vec, 0, 2)
    if result is None:
        if ti is jt.Var or tv is jt.Var:
            result = _run_in_frontend_like(input, jt.matmul, input, vec)
        else:
            result = jt.matmul(input, vec)
    if out is not None:
        return _finish_linalg_out("mv", out, result, (input, vec), exact_dtype=True)
    return result


def mv(input, vec, out=None):
    """Multiply a matrix by a vector, optionally writing into ``out``."""
    from . import (
        _mv_impl,
    )
    return _mv_impl(input, vec, out=out)


def _addmm_impl(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    from . import jt
    from ..tensor.method_api import _prepare_matmul_operands
    if input.ndim > 2:
        raise RuntimeError(f"self must be a matrix, got {input.ndim}-D tensor")
    if mat1.ndim != 2:
        raise RuntimeError(f"mat1 must be a matrix, got {mat1.ndim}-D tensor")
    if mat2.ndim != 2:
        raise RuntimeError(f"mat2 must be a matrix, got {mat2.ndim}-D tensor")
    if int(mat1.shape[1]) != int(mat2.shape[0]):
        raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")
    result_shape = (int(mat1.shape[0]), int(mat2.shape[1]))
    input_shape = tuple(int(v) for v in input.shape)
    padded = (1,) * (2 - len(input_shape)) + input_shape
    if any(dim not in (1, target) for dim, target in zip(padded, result_shape)):
        raise RuntimeError("The expanded size of the tensor must match the existing size")
    input, mat1, mat2 = _prepare_matmul_operands(input, mat1, mat2)
    if getattr(getattr(input, "device", None), "type", "cpu") == "cuda" and _canonical_dtype_name(input.dtype) in ("int8", "uint8", "int16", "int32", "int64", "bool"):
        raise NotImplementedError("addmm_cuda not implemented for integer dtype")
    if _canonical_dtype_name(input.dtype) == "bool":
        raise NotImplementedError('addmm_impl_cpu_ not implemented for Bool')
    def _attach_zero_grad(out_val, dep):
        if out is not None or jt.flags.no_grad or not isinstance(dep, jt.Var) or dep.is_stop_grad():
            return out_val
        class _ZeroGradEdge(jt.Function):
            def execute(self, val, src):
                self.src_shape = tuple(int(s) for s in src.shape)
                self.src_dtype = src.dtype
                copied = val.clone()
                copied.start_grad()
                return copied

            def grad(self, dout):
                return dout, dout.new_zeros(self.src_shape, dtype=self.src_dtype)

        return _ZeroGradEdge.apply(out_val, dep)

    if beta == 0:
        if alpha == 0:
            result = input.new_zeros(result_shape)
            result = _attach_zero_grad(result, mat1)
            result = _attach_zero_grad(result, mat2)
        else:
            result = jt.matmul(mat1, mat2)
            if alpha != 1:
                result = result * alpha
        result = _attach_zero_grad(result, input)
        if out is not None:
            return _finish_linalg_out("addmm", out, result, (input, mat1, mat2), exact_dtype=True)
        return result
    if alpha == 0:
        result = input if beta == 1 else input * beta
        if tuple(input.shape) != result_shape:
            result = result.broadcast(result_shape)
        result = _attach_zero_grad(result, mat1)
        result = _attach_zero_grad(result, mat2)
        if out is not None:
            return _finish_linalg_out("addmm", out, result, (input, mat1, mat2), exact_dtype=True)
        return result
    if out is None and type(alpha) in (int, float) and type(beta) in (int, float) and alpha == beta == 1:
        from jittor._runtime.dispatch import select_kernel
        kernel = select_kernel("addmm_training", mat1, mat2, input)
        if kernel is not None and input.ndim == 2:
            return kernel(mat1, mat2, input)
        kernel = select_kernel("nn.addmm", mat1, mat2, input)
        if kernel is not None and input.ndim == 2:
            return kernel(mat1, mat2, input)
    result = jt.matmul(mat1, mat2)
    if alpha != 1:
        result = result * alpha
    result = (input + result) if beta == 1 else (beta * input + result)
    if _canonical_dtype_name(result.dtype) != _canonical_dtype_name(input.dtype):
        result = result.cast(input.dtype)
    if out is not None:
        return _finish_linalg_out("addmm", out, result, (input, mat1, mat2), exact_dtype=True)
    return result


def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """Compute ``beta * input + alpha * (mat1 @ mat2)``."""
    from . import (
        _addmm_impl,
    )
    return _addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha, out=out)


def _mm_impl(input, mat2, out=None):
    from . import jt
    from ..tensor.method_api import _prepare_matmul_operands
    if input.ndim != 2 or mat2.ndim != 2:
        raise RuntimeError("self must be a matrix")
    if getattr(getattr(input, "device", None), "type", "cpu") == "cuda" and _canonical_dtype_name(input.dtype) in ("int8", "uint8", "int16", "int32", "int64", "bool"):
        raise NotImplementedError("mm_cuda not implemented for integer dtype")
    if int(input.shape[1]) != int(mat2.shape[0]):
        raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")
    if out is None:
        input, mat2 = _prepare_matmul_operands(input, mat2)
        result = jt.matmul(input, mat2)
        if _canonical_dtype_name(result.dtype) != _canonical_dtype_name(input.dtype):
            result = result.cast(input.dtype)
        return result
    from ...types import _dtype_to_str
    from ..core import _check_out_autograd
    if not isinstance(out, jt.Var):
        raise TypeError("mm: out must be a tensor")
    _check_out_autograd("mm", out, inputs=(input, mat2))
    if input.ndim != 2 or mat2.ndim != 2 or input.shape[1] != mat2.shape[0]:
        raise RuntimeError("mm: inputs must be compatible matrices")
    if input.device != mat2.device or out.device != input.device:
        raise RuntimeError("mm: all tensors must be on the same device")
    if _dtype_to_str(input.dtype) != _dtype_to_str(mat2.dtype):
        raise RuntimeError("mm: input dtypes must be the same")
    if _dtype_to_str(out.dtype) != _dtype_to_str(input.dtype):
        raise RuntimeError("mm: out dtype must match the inputs")
    target_shape = (int(input.shape[0]), int(mat2.shape[1]))
    if tuple(int(s) for s in out.shape) != target_shape:
        base_fn = getattr(out, "_storage_view_base_object", None)
        root = base_fn() if callable(base_fn) else None
        is_view = (root is not None and root is not out) or bool(
            getattr(out, "_has_view_provenance", lambda: False)()
        )
        if int(out.numel()) == 0 and not is_view:
            out.resize_(target_shape)
        else:
            # Resizing the storage of arbitrary Tensor aliases is not implemented.
            # Never silently replace/resize a destination view or broadcast a result.
            raise RuntimeError("mm: out must have the shape of the result (resizing is not supported)")
    # copy_ updates the destination's shared storage and returns the identical
    # holder, including views such as a row slice of a larger output tensor.
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        result = jt.matmul(input, mat2)
    return out.copy_(result)


def _mm_with_out_dtype(input, mat2, out_dtype, out):
    from . import jt
    from ...types import _dtype_to_str, dtype

    if not isinstance(out_dtype, dtype):
        raise TypeError("mm: out_dtype must be a torch.dtype")
    if input.device != mat2.device or (out is not None and out.device != input.device):
        raise RuntimeError("mm: all tensors must be on the same device")
    if input.device.type != "cuda":
        raise NotImplementedError("mm with out_dtype requires CUDA")
    if input.ndim != 2 or mat2.ndim != 2 or input.shape[1] != mat2.shape[0]:
        raise RuntimeError("mm: inputs must be compatible matrices")

    source = _dtype_to_str(input.dtype)
    target = _dtype_to_str(out_dtype)
    if source != _dtype_to_str(mat2.dtype):
        raise RuntimeError("mm: input dtypes must be the same")
    if target != source and (target != "float32" or source not in ("float16", "bfloat16")):
        raise RuntimeError("mm: out_dtype must match the inputs or widen half inputs to float32")
    if out is not None:
        if _dtype_to_str(out.dtype) != target:
            raise RuntimeError("mm: out_dtype must match the provided out tensor")
        if tuple(out.shape) != (input.shape[0], mat2.shape[1]):
            raise RuntimeError("mm: out must have the shape of the result")

    def multiply(left, right):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            if target != source:
                left = left.cast(target)
                right = right.cast(target)
            return jt.matmul(left, right)

    if not jt.flags.no_grad and (input.requires_grad or mat2.requires_grad):
        from ...autograd import Function

        class ForwardOnly(Function):
            @staticmethod
            def forward(ctx, left, right):
                return multiply(left, right)

            @staticmethod
            def backward(ctx, grad_output):
                raise RuntimeError("derivative for mm with out_dtype is not implemented")

        result = ForwardOnly.apply(input, mat2)
    else:
        result = multiply(input, mat2)
    if out is not None:
        return out.copy_(result)
    return result


def mm(input, mat2, dtype_or_out=None, *, out=None, out_dtype=None):
    """Multiply two matrices, with an optional CUDA output dtype."""
    from . import jt, _mm_impl

    if isinstance(dtype_or_out, jt.Var):
        if out is not None:
            raise TypeError("mm got multiple values for out")
        out = dtype_or_out
    elif dtype_or_out is not None:
        if out_dtype is not None:
            raise TypeError("mm got multiple values for out_dtype")
        out_dtype = dtype_or_out
    if out_dtype is None:
        return _mm_impl(input, mat2, out=out)
    return _mm_with_out_dtype(input, mat2, out_dtype, out)


def _kron_type_label(obj):
    import numpy as np
    if isinstance(obj, np.ndarray):
        return "numpy.ndarray"
    return type(obj).__name__


def _kron_device_label(tensor):
    if getattr(tensor, "_is_meta", False):
        return "meta"
    dev = getattr(tensor, "device", None)
    if dev is None:
        return None
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        if str(dev_type) == "cuda":
            return f"cuda:{getattr(dev, 'index', None) or 0}"
        return str(dev_type)
    return str(dev)


def _kron_check_devices(input, other, out=None):
    if not _same_device(input, other):
        in_meta = getattr(input, "_is_meta", False)
        other_meta = getattr(other, "_is_meta", False)
        if in_meta or other_meta:
            exp, got = (
                (_kron_device_label(input), _kron_device_label(other))
                if in_meta else
                (_kron_device_label(other), _kron_device_label(input))
            )
            raise RuntimeError(
                f"Tensor on device {got} is not on the expected device {exp}!"
            )
        d1, d2 = _kron_device_label(input), _kron_device_label(other)
        if d2.startswith("cuda") and not d1.startswith("cuda"):
            d1, d2 = d2, d1
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, {d1} and {d2}!"
        )
    if out is not None and not _same_device(input, out):
        if getattr(input, "_is_meta", False) or getattr(out, "_is_meta", False):
            raise RuntimeError(
                f"Attempting to copy from device {_kron_device_label(input)} to device {_kron_device_label(out)}, "
                "but cross-device copies are not allowed!"
            )
        d1, d2 = _kron_device_label(input), _kron_device_label(out)
        if d2.startswith("cuda") and not d1.startswith("cuda"):
            d1, d2 = d2, d1
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, {d1} and {d2}!"
        )


def _check_kron_arg_types(input, other, out=None):
    from . import jt
    if not isinstance(input, jt.Var):
        raise TypeError(
            "kron(): argument 'input' (position 1) must be Tensor, "
            f"not {_kron_type_label(input)}"
        )
    if not isinstance(other, jt.Var):
        raise TypeError(
            "kron(): argument 'other' (position 2) must be Tensor, "
            f"not {_kron_type_label(other)}"
        )
    if out is not None and not isinstance(out, jt.Var):
        raise TypeError(
            f"kron(): argument 'out' must be Tensor, not {_kron_type_label(out)}"
        )


def _kron_compute_and_write(input, other, out=None):
    from . import jt
    _, VarCls, _ = _linalg_fast_ready()
    ta, tb = type(input), type(other)
    result = None
    if input.ndim == 2 and other.ndim == 2:
        if ta is VarCls and tb is VarCls:
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = lp_op(input, other, 0, 1)
        elif ta in (VarCls, jt.Var) and tb in (VarCls, jt.Var):
            lp_op = _BACKEND_LINALG_PAIR if _BACKEND_LINALG_PAIR is not None else _get_backend_linalg_pair()
            result = _run_in_frontend_like(input, lp_op, input, other, 0, 1)

    if result is None:
        def _kron_view(x, y):
            nd = max(x.ndim, y.ndim)
            a2 = x.reshape((1,) * (nd - x.ndim) + tuple(x.shape))
            b2 = y.reshape((1,) * (nd - y.ndim) + tuple(y.shape))
            aex, bex, fin = [], [], []
            for i in range(nd):
                aex += [int(a2.shape[i]), 1]
                bex += [1, int(b2.shape[i])]
                fin.append(int(a2.shape[i]) * int(b2.shape[i]))
            return (a2.reshape(aex) * b2.reshape(bex)).reshape(fin)

        if ta is jt.Var or tb is jt.Var:
            result = _run_in_frontend_like(input, _kron_view, input, other)
        else:
            result = _kron_view(input, other)

    if out is not None:
        from jittor._core.dtypes import var_dtype_name
        from ...dtype_metadata import _torch_scalar_type_name
        from ..core import _write_tensor_out, can_cast
        if not can_cast(result.dtype, out.dtype):
            if getattr(out, "_is_meta", False):
                raise RuntimeError(
                    f"Attempting to cast from {result.dtype} to out tensor with dtype {out.dtype}, "
                    "but this can't be cast because it is not safe!"
                )
            raise RuntimeError(
                f"result type {_torch_scalar_type_name(var_dtype_name(result))} "
                f"can't be cast to the desired output type {_torch_scalar_type_name(var_dtype_name(out))}"
            )
        return _write_tensor_out(
            out, result, "mul", inputs=(input, other), exact_dtype=False
        )
    return result


def _kron_eager(input, other, *, out=None, _from_aten=False):
    """Non-dispatching eager implementation for aten.kron.* kernels."""
    _check_kron_arg_types(input, other, out=out)
    _kron_check_devices(input, other, out)
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("mul", out, inputs=(input, other))
    if _from_aten:
        from ..cuda.api import DisableTorchFunctionSubclass
        with DisableTorchFunctionSubclass():
            return _kron_compute_and_write(input, other, out=out)
    return _kron_compute_and_write(input, other, out=out)


def kron(input, other, *, out=None):
    """Compute the Kronecker product through broadcasted Jittor views."""
    from . import jt
    from ..._tf_fast import _PLAIN_ARG_TYPES, get_plain_arg_types
    plain = _PLAIN_ARG_TYPES or get_plain_arg_types()
    need_tf = (
        type(input) not in plain
        or type(other) not in plain
        or (out is not None and type(out) not in plain)
    )
    if need_tf:
        from ...context import get_install_context
        from ...wrapper_subclass import dispatch_torch_function
        kw = {} if out is None else {"out": out}
        pub_fn = getattr(get_install_context(jt).target_namespace, "kron", kron)
        handled, res = dispatch_torch_function(pub_fn, (input, other), kw)
        if handled:
            return res

    _check_kron_arg_types(input, other, out=out)
    if _active_threads or need_tf:
        from ...wrapper_subclass import dispatch_torch_dispatch
        kw = {} if out is None else {"out": out}
        handled, res = dispatch_torch_dispatch("kron", (input, other), kw)
        if handled:
            return res
    return _kron_eager(input, other, out=out)


def _make_kron_method():
    def kron(self, other):
        from . import jt
        from ..._tf_fast import _PLAIN_ARG_TYPES, get_plain_arg_types
        plain = _PLAIN_ARG_TYPES or get_plain_arg_types()
        need_tf = type(self) not in plain or type(other) not in plain
        if need_tf:
            from ...tensor_state import compatibility_owner
            from ...wrapper_subclass import dispatch_torch_function
            handled, res = dispatch_torch_function(
                compatibility_owner(jt).Tensor.kron, (self, other), {}
            )
            if handled:
                return res
        if not isinstance(other, jt.Var):
            raise TypeError(
                "kron(): argument 'other' (position 1) must be Tensor, "
                f"not {_kron_type_label(other)}"
            )
        if _active_threads or need_tf:
            from ...wrapper_subclass import dispatch_torch_dispatch
            handled, res = dispatch_torch_dispatch("kron", (self, other), {})
            if handled:
                return res
        return _kron_eager(self, other, out=None)

    kron.__qualname__ = "kron"
    return kron


_kron_method = _make_kron_method()


def vander(x, N=None, increasing=False):
    """torch.vander: columns are powers of the 1-D ``x``, highest power first.

    Powers come from repeated multiplication, as in Torch's cumulative-product
    implementation, so integer inputs stay integer and gradients stay exact.
    """
    import jittor as jt
    if x.ndim != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")
    n = int(x.shape[0]) if N is None else int(N)
    if n < 0:
        raise RuntimeError("N must be non-negative.")
    if n == 0:
        return jt.zeros((int(x.shape[0]), 0), dtype=x.dtype)
    columns = [jt.ones_like(x)]
    for _ in range(n - 1):
        columns.append(columns[-1] * x)
    if not increasing:
        columns.reverse()
    result = jt.stack(columns, dim=1)
    if _canonical_dtype_name(x.dtype) in ("int8", "uint8", "int16", "int32", "bool"):
        result = result.cast("int64")
    return result


def _check_square_matrices(input, op_name):
    shape = tuple(int(d) for d in input.shape)
    if len(shape) < 2:
        raise RuntimeError(
            f"{op_name}: The input tensor A must have at least 2 dimensions."
        )
    if shape[-2] != shape[-1]:
        raise RuntimeError(
            f"{op_name}: A must be batches of square matrices, "
            f"but they are {shape[-2]} by {shape[-1]} matrices"
        )


def eig(input, *, out=None):
    """torch.linalg.eig: native complex eigenvalues/vectors in the input's precision."""
    import jittor as jt
    import jittor.linalg as native_linalg
    _check_square_matrices(input, "linalg.eig")
    name = jt.core._checked_dtype_name(input.dtype)
    if name in ("int8", "uint8", "int16", "int32", "int64", "bool"):
        raise RuntimeError("Unknown Complex ScalarType for Int")
    if not name.startswith("complex"):
        input = input.cast("complex128" if name == "float64" else "complex64")
    return _linalg_out("eig", out, _EigResult(native_linalg.eig(input)), input)


def _real_spectrum(w):
    import jittor as jt
    return w.real if jt.core._checked_dtype_name(w.dtype).startswith("complex") else w


def _prepare_torch_eigh_input(input, uplo):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    is_cplx = dtype_name(input.dtype) in ("complex64", "complex128")

    class _TorchEighInput(jt.Function):
        def execute(self, x):
            self.is_cplx = is_cplx
            if uplo == "U":
                strict_up = jt.triu(x, diagonal=1).transpose(-2, -1)
                if is_cplx:
                    strict_up = strict_up.conj()
                mat = jt.triu(x, diagonal=0) + strict_up
            else:
                mat = jt.Var.copy(x)
                if not x.is_stop_grad():
                    mat.start_grad()
            return mat

        def grad(self, dout):
            adj = dout.transpose(-2, -1)
            if self.is_cplx:
                adj = adj.conj()
            return 0.5 * (dout + adj)

    return _TorchEighInput.apply(input)


def eigvalsh(input, UPLO="L", *, out=None):
    """torch.linalg.eigvalsh: real eigenvalues, also for a complex Hermitian input."""
    import jittor.linalg as native_linalg
    uplo = str(UPLO).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"torch.linalg.eigvalsh: expected UPLO to be 'L' or 'U', got {UPLO!r}")
    _check_square_matrices(input, "linalg.eigvalsh")
    if _canonical_dtype_name(input.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise NotImplementedError("linalg_eigh_cpu not implemented for integer dtype")
    _require_linalg_dtype(input, "eigvalsh")
    mat = _prepare_torch_eigh_input(input, uplo)
    w, _ = native_linalg.eigh(mat)
    return _linalg_out("eigvalsh", out, _real_spectrum(w), input)


def eigh(input, UPLO="L", *, out=None):
    """torch.linalg.eigh: (real eigenvalues, eigenvectors)."""
    import jittor.linalg as native_linalg
    uplo = str(UPLO).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"torch.linalg.eigh: expected UPLO to be 'L' or 'U', got {UPLO!r}")
    _check_square_matrices(input, "linalg.eigh")
    if _canonical_dtype_name(input.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise NotImplementedError("linalg_eigh_cpu not implemented for integer dtype")
    _require_linalg_dtype(input, "eigh")
    mat = _prepare_torch_eigh_input(input, uplo)
    w, v = native_linalg.eigh(mat)
    w = _real_spectrum(w)
    if out is not None:
        out_w, out_v = out
        if tuple(out_w.shape) != tuple(w.shape):
            out_w.resize_(w.shape)
        if tuple(out_v.shape) != tuple(v.shape):
            out_v.resize_(v.shape)
        out_w.copy_(w)
        out_v.copy_(v)
        return _EighOutResult((out_w, out_v))
    return _EighResult((w, v))


def _is_cholesky_linalg_error(exc):
    import numpy as np
    if isinstance(exc, np.linalg.LinAlgError):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc)
        return (
            "LinAlgError" in message
            or "positive definite" in message
            or "positive-definite" in message
        )
    return False


def cholesky(input, *, upper=False, out=None):
    """Torch-compatible eager cholesky with input-time value semantics."""
    import jittor as jt
    from ...tensor_state import compatibility_owner
    import jittor.linalg as native_linalg
    from jittor._core.dtypes import dtype_name
    if _canonical_dtype_name(input.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise RuntimeError(f"linalg.cholesky: Expected a floating point or complex tensor as input. Got {_canonical_dtype_name(input.dtype)}")
    if _canonical_dtype_name(input.dtype) in ("float16", "bfloat16"):
        raise NotImplementedError("cholesky_cpu not implemented for low precision dtype")

    if out is not None:
        if not isinstance(out, jt.Var):
            raise TypeError("cholesky(): argument 'out' must be Tensor")
        _check_out_autograd("linalg_cholesky_ex", out, input)
        check_inplace = getattr(out, "_check_inplace_autograd", None)
        if callable(check_inplace):
            check_inplace()
        if not _same_device(out, input):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(input.dtype):
            raise RuntimeError(
                f"linalg.cholesky: Expected out tensor to have dtype {input.dtype}, but got {out.dtype}"
            )

    linalg_err = compatibility_owner(jt)._C._LinAlgError
    try:
        L = native_linalg.cholesky(input)
        res = L.transpose(-2, -1) if upper else L
        if upper and dtype_name(res.dtype) in ("complex64", "complex128"):
            res = res.conj()
        # Torch's linalg API is eager. Materialize BEFORE touching `out` so a
        # factorization error never mutates `out`, and without detach() so the
        # result's autograd history remains live across later in-place writes.
        res.sync(False, False)
    except linalg_err:
        raise
    except Exception as exc:
        if _is_cholesky_linalg_error(exc):
            raise linalg_err(str(exc)) from exc
        raise

    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        out.copy_(res)
        out.sync(False, False)
        return out
    return res


def cholesky_inverse(input, upper=False, *, out=None):
    """``torch.cholesky_inverse(input, upper=False, *, out=None)``."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("cholesky_inverse", out, inputs=(input,))
    import jittor as jt
    from jittor._core.var import device_scope_like
    n = int(input.shape[-1])
    batch_shape = tuple(input.shape[:-2])
    with device_scope_like(input):
        eye = jt.init.eye(n, dtype=input.dtype).stop_grad()
        if batch_shape:
            eye = eye.reshape((1,) * len(batch_shape) + (n, n)).broadcast(batch_shape + (n, n))
    res = cholesky_solve(eye, input, upper=upper)
    if out is not None:
        return _write_tensor_out(out, res, "cholesky_inverse", inputs=(input,))
    return res


def pinv(input, rcond=None, hermitian=False, *, atol=None, rtol=None, out=None):
    """``torch.linalg.pinv`` with ``atol``, ``rtol``/``rcond``, ``hermitian``, and ``out``."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("linalg_pinv", out, inputs=(input,))
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    if input.ndim < 2:
        raise RuntimeError("linalg.pinv: expected a tensor with 2 or more dimensions of float, double, cfloat or cdouble types")
    _require_linalg_dtype(input, "pinv")
    if _canonical_dtype_name(input.dtype) in ("float16", "bfloat16"):
        raise RuntimeError("linalg.pinv: low precision dtypes are not supported")
    if rcond is not None and (atol is not None or rtol is not None):
        raise TypeError("torch.linalg.pinv: rcond cannot be combined with atol or rtol")
    dt = dtype_name(input.dtype)
    eps = float(np.finfo(np.float64 if dt in ("float64", "complex128") else np.float32).eps)
    m, n = int(input.shape[-2]), int(input.shape[-1])
    atol = 0.0 if atol is None else atol
    if rcond is not None:
        rtol = rcond
    if rtol is None:
        default = max(m, n) * eps
        if isinstance(atol, jt.Var):
            rtol = jt.where(atol > 0, 0.0, default)
        else:
            rtol = 0.0 if atol > 0 else default
    # Tensor tolerances broadcast over batches, not the singular-value axis.
    if isinstance(atol, jt.Var):
        atol = atol.unsqueeze(-1)
    if isinstance(rtol, jt.Var):
        rtol = rtol.unsqueeze(-1)

    with device_scope_like(input):
        is_complex = dt in ("complex64", "complex128")
        if hermitian:
            w, v = eigh(input, UPLO="L")
            abs_w = jt.abs(w)
            max_w = abs_w.max(dim=-1, keepdims=True)
            tol = jt.maximum(rtol * max_w, atol)
            w_inv = jt.ternary(abs_w > tol, 1.0 / jt.ternary(abs_w > tol, w, jt.ones_like(w)), jt.zeros_like(w))
            vh = v.transpose(-2, -1)
            if is_complex:
                vh = vh.conj()
                w_inv = w_inv.cast(dt)
            res = jt.matmul(v * w_inv.unsqueeze(-2), vh)
        else:
            u, s, vh = jt.linalg.svd(input, full_matrices=False)
            s_real = s.real if is_complex else s
            max_s = s_real.max(dim=-1, keepdims=True) if int(s_real.shape[-1]) > 0 else jt.zeros_like(s_real)
            tol = jt.maximum(rtol * max_s, atol)
            safe_s = jt.ternary(s_real > tol, s_real, jt.ones_like(s_real))
            s_inv = jt.ternary(s_real > tol, 1.0 / safe_s, jt.zeros_like(s_real))
            uh = u.transpose(-2, -1)
            v = vh.transpose(-2, -1)
            if is_complex:
                uh = uh.conj()
                v = v.conj()
                s_inv = s_inv.cast(dt)
            res = jt.matmul(v * s_inv.unsqueeze(-2), uh)
    if out is not None:
        return _write_tensor_out(out, res, "linalg_pinv", inputs=(input,))
    return res


def pinverse(input, rcond=1e-15):
    """Legacy ``torch.pinverse(input, rcond=1e-15)``."""
    return pinv(input, rtol=rcond)


def _convert_weight_to_int4pack_for_cpu(in_tensor, inner_k_tiles=None):
    """Pack int32 weights with values in ``[0, 15]`` of shape ``(N, K)`` into uint8 ``(N, K // 2)``."""
    import jittor as jt
    import numpy as np
    from jittor._core.var import device_scope_like
    if in_tensor.ndim != 2:
        raise ValueError(f"_convert_weight_to_int4pack_for_cpu expects 2D tensor, got {in_tensor.ndim}D")
    n, k = int(in_tensor.shape[0]), int(in_tensor.shape[1])
    if k % 2 != 0:
        raise ValueError(f"_convert_weight_to_int4pack_for_cpu requires even K, got {k}")
    arr = np.asarray(in_tensor.numpy(), dtype=np.int32)
    even = (arr[:, 0::2] & 0xF).astype(np.uint8)
    odd = (arr[:, 1::2] & 0xF).astype(np.uint8)
    packed = even | (odd << 4)
    with device_scope_like(in_tensor):
        return jt.array(packed)


def _weight_int4pack_mm_for_cpu(A, B, qGroupSize, qScaleAndZeros):
    """Dequantize int4-packed weights ``B`` and compute ``A @ W.T``."""
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    group_size = int(qGroupSize)
    packed = np.asarray(B.numpy(), dtype=np.uint8)
    n, half_k = packed.shape
    k = half_k * 2
    low = (packed & 0xF).astype(np.float32)
    high = ((packed >> 4) & 0xF).astype(np.float32)
    unpacked = np.empty((n, k), dtype=np.float32)
    unpacked[:, 0::2] = low
    unpacked[:, 1::2] = high
    num_groups = k // group_size
    sz = np.asarray(qScaleAndZeros.float32().numpy(), dtype=np.float32)
    # qScaleAndZeros has shape (K // qGroupSize, N, 2) -> transpose to (N, num_groups, 2)
    sz_t = np.transpose(sz, (1, 0, 2))
    scales = sz_t[:, :, 0:1]
    zeros = sz_t[:, :, 1:2]
    w_deq = (unpacked.reshape(n, num_groups, group_size) - 8.0) * scales + zeros
    w_deq = w_deq.reshape(n, k)
    out_dt = dtype_name(A.dtype)
    with device_scope_like(A):
        w_t = jt.array(w_deq)
        a_f32 = A.float32() if out_dt in ("bfloat16", "float16") else A
        if out_dt not in ("bfloat16", "float16"):
            w_t = w_t.cast(out_dt)
        res = jt.matmul(a_f32, w_t.transpose(0, 1))
        if dtype_name(res.dtype) != out_dt:
            res = res.cast(out_dt)
        return res


def _grouped_mm(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
    """``torch._grouped_mm`` supporting 3D batched and 2D jagged ``offs`` forms."""
    import jittor as jt
    from ...types import _dtype_to_str
    target_dt = _dtype_to_str(out_dtype) if out_dtype is not None else None
    a_ndim, b_ndim = int(mat_a.ndim), int(mat_b.ndim)
    if a_ndim == 3 and b_ndim == 3 and offs is None:
        out = jt.matmul(mat_a, mat_b)
        if bias is not None:
            out = out + bias.unsqueeze(1)
    elif offs is not None:
        ends = [int(v) for v in offs.numpy().reshape(-1).tolist()]
        starts = [0] + ends[:-1]
        if a_ndim == 2 and b_ndim == 3:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[s:e], mat_b[g])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.concat(parts, dim=0) if parts else jt.empty((0, int(mat_b.shape[-1])), dtype=mat_a.dtype)
        elif a_ndim == 3 and b_ndim == 2:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[g], mat_b[:, s:e])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.concat(parts, dim=-1) if parts else jt.empty((int(mat_a.shape[1]), 0), dtype=mat_a.dtype)
        elif a_ndim == 2 and b_ndim == 2:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[:, s:e], mat_b[s:e, :])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.stack(parts, dim=0) if parts else jt.empty((0, int(mat_a.shape[0]), int(mat_b.shape[1])), dtype=mat_a.dtype)
        else:
            raise ValueError(f"_grouped_mm unsupported ranks {a_ndim} and {b_ndim}")
    else:
        raise ValueError(f"_grouped_mm requires 3D inputs or offs, got {a_ndim}D and {b_ndim}D")
    if target_dt is not None:
        out = out.cast(target_dt)
    return out


def _weight_int8pack_mm(A, B, scales):
    """``torch._weight_int8pack_mm(A, B, scales)``: ``(A @ B.T) * scales``."""
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    out_dt = dtype_name(A.dtype)
    with device_scope_like(A):
        a_f32 = A.float32()
        b_f32 = B.float32()
        s_f32 = scales.float32()
        res = jt.matmul(a_f32, b_f32.transpose(0, 1)) * s_f32.reshape((1, -1))
        if dtype_name(res.dtype) != out_dt:
            res = res.cast(out_dt)
        return res


def _get_lu_factor_types():
    return _LUFactorResult, _LUFactorExResult


def _swap_lu_rows(matrix, row, pivots):
    # Each batch has its own permutation. Reindex keeps the pivot lookup on
    # the input device and scatters gradients back through the inverse swap.
    return matrix.reindex(matrix.shape, [
        "i0", f"i1 == {row} ? @e0(i0) : (i1 == @e0(i0) ? {row} : i1)", "i2",
    ], extras=[pivots])


def lu_factor_ex(A, *, pivot=True, check_errors=False, out=None):
    """Batched Gaussian elimination with one-based LAPACK pivots."""
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("linalg_lu_factor_ex", out, inputs=(A,), expected_len=3)
    from math import prod
    from . import jt
    from jittor._core.var import device_scope_like
    from ...tensor_state import compatibility_owner

    _, _ExResult = _get_lu_factor_types()
    if A.ndim < 2:
        raise RuntimeError("linalg.lu_factor_ex: expected a matrix or batch of matrices")
    if not (A.dtype.is_floating_point or A.dtype.is_complex):
        raise RuntimeError("linalg.lu_factor_ex requires floating point or complex inputs")
    if not pivot and A.device.type == "cpu":
        raise RuntimeError("linalg.lu_factor_ex: LU without pivoting is not implemented on CPU")
    batch = tuple(A.shape[:-2])
    m, n = A.shape[-2:]
    count, steps = prod(batch), min(m, n)
    torch = compatibility_owner(jt)
    from contextlib import nullcontext
    grad_ctx = nullcontext() if A.requires_grad else jt.no_grad()
    with grad_ctx, device_scope_like(A):
        mat = A.reshape((count, m, n))
        info = jt.zeros((count,), dtype="int32")
        pivots = []
        for i in range(steps if count else 0):
            if pivot:
                column = mat[:, i:, i]
                p = torch.argmax(column.abs(), dim=-1).int32().reshape((count,)) + i
                pivots.append(p + 1)
                mat = _swap_lu_rows(mat, i, p)
            diag = mat[:, i:i+1, i:i+1]
            zero = diag == 0
            info = jt.ternary((info == 0) & zero.reshape((count,)), i + 1, info)
            if i + 1 < m:
                factors = mat[:, i+1:, i:i+1] / jt.ternary(zero, jt.ones_like(diag), diag)
                pieces = []
                if i:
                    pieces.append(mat[:, i+1:, :i])
                pieces.append(factors)
                if i + 1 < n:
                    trailing = mat[:, i+1:, i+1:] - factors * mat[:, i:i+1, i+1:]
                    pieces.append(trailing)
                lower = jt.concat(pieces, dim=-1) if len(pieces) > 1 else factors
                mat = jt.concat((mat[:, :i+1], lower), dim=1)
        lu_var = mat.reshape(A.shape)
        pivot_shape = batch + (steps,)
        if not pivot:
            piv_var = (jt.arange(steps, dtype="int32") + 1).broadcast(pivot_shape)
        elif pivots:
            piv_var = jt.stack(pivots, dim=-1).reshape(pivot_shape)
        else:
            piv_var = jt.empty(pivot_shape, dtype="int32")
        info_var = info.reshape(batch)
        if check_errors and count and bool((info != 0).any().item()):
            raise RuntimeError("linalg.lu_factor_ex: U is exactly singular")
    if out is not None:
        out_lu, out_piv, out_info = out
        for dst, src in ((out_lu, lu_var), (out_piv, piv_var), (out_info, info_var)):
            if tuple(dst.shape) != tuple(src.shape):
                dst.assign(src.cast(dst.dtype))
            else:
                dst.copy_(src)
        return _LUFactorExOutResult((out_lu, out_piv, out_info))
    return _ExResult((lu_var, piv_var, info_var))


def lu_factor(A, *, pivot=True, out=None):
    """Batched partial-pivoting LU factorization matching ``torch.linalg.lu_factor``."""
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd("linalg_lu_factor_ex", out, inputs=(A,), expected_len=2)
    _Result, _ = _get_lu_factor_types()
    lu_var, piv_var, _ = lu_factor_ex(A, pivot=pivot, check_errors=True)
    if out is not None:
        out_lu, out_piv = out
        for dst, src in ((out_lu, lu_var), (out_piv, piv_var)):
            if tuple(dst.shape) != tuple(src.shape):
                dst.assign(src.cast(dst.dtype))
            else:
                dst.copy_(src)
        return _LUFactorOutResult((out_lu, out_piv))
    return _Result((lu_var, piv_var))


def lu_solve(LU, pivots, B, *, left=True, adjoint=False, out=None):
    """Solve using the packed triangular factors and their row permutation."""
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("linalg_lu_solve", out, inputs=(LU, pivots, B))
    import math
    import numpy as np
    from . import jt
    from jittor._core.var import device_scope_like

    if LU.ndim < 2 or LU.shape[-1] != LU.shape[-2] or B.ndim < 2:
        raise RuntimeError("linalg.lu_solve expects square LU factors and a matrix RHS")
    n = LU.shape[-1]
    if B.shape[-2 if left else -1] != n or tuple(pivots.shape) != tuple(LU.shape[:-1]):
        raise RuntimeError("linalg.lu_solve: incompatible RHS or pivots")
    if LU.dtype != B.dtype or LU.device != B.device or pivots.device != LU.device:
        raise RuntimeError("linalg.lu_solve: incompatible operand dtypes or devices")
    batch = tuple(np.broadcast_shapes(tuple(LU.shape[:-2]), tuple(B.shape[:-2])))
    count = math.prod(batch)
    with device_scope_like(B):
        # X A = B is A^H X^H = B^H. Handle both forms as left solves.
        rhs = B if left else B.transpose(-1, -2).conj()
        k = rhs.shape[-1]
        rhs = rhs.broadcast(batch + (n, k)).reshape((count, n, k))
        lu = LU.broadcast(batch + (n, n)).reshape((count, n, n))
        piv = pivots.broadcast(batch + (n,)).reshape((count, n)) - 1
        if n and count and k:
            if (left and not adjoint) or (not left and adjoint):
                for i in range(n):
                    rhs = _swap_lu_rows(rhs, i, piv[:, i])
                rhs = jt.linalg.solve_triangular(lu, rhs, upper=False, unitriangular=True)
                rhs = jt.linalg.solve_triangular(lu, rhs, upper=True)
            else:
                transposed = lu.transpose(-1, -2).conj()
                rhs = jt.linalg.solve_triangular(transposed, rhs, upper=False)
                rhs = jt.linalg.solve_triangular(transposed, rhs, upper=True, unitriangular=True)
                for i in reversed(range(n)):
                    rhs = _swap_lu_rows(rhs, i, piv[:, i])
        result = rhs.reshape(batch + (n, k))
        if not left:
            result = result.transpose(-1, -2).conj()
    if out is not None:
        return _write_tensor_out(out, result, "linalg_lu_solve", inputs=(LU, pivots, B))
    return result
