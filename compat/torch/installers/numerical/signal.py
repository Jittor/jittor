"""Torch numerical signal operations."""
import operator as _operator

_I0E_COEFF_A = (
    -4.41534164647933937950e-18, 3.33079451882223809783e-17,
    -2.43127984654795469359e-16, 1.71539128555513303061e-15,
    -1.16853328779934516808e-14, 7.67618549860493561688e-14,
    -4.85644678311192946090e-13, 2.95505266312963983461e-12,
    -1.72682629144155570723e-11, 9.67580903537323691224e-11,
    -5.18979560163526290666e-10, 2.65982372468238665035e-9,
    -1.30002500998624804212e-8,  6.04699502254191894932e-8,
    -2.67079385394061173391e-7,  1.11738753912010371815e-6,
    -4.41673835845875056359e-6,  1.64484480707288970893e-5,
    -5.75419501008210370398e-5,  1.88502885095841655729e-4,
    -5.76375574538582365885e-4,  1.63947561694133579842e-3,
    -4.32430999505057594430e-3,  1.05464603945949983183e-2,
    -2.37374148058994688156e-2,  4.93052842396707084878e-2,
    -9.49010970480476444210e-2,  1.71620901522208775349e-1,
    -3.04682672343198398683e-1,  6.76795274409476084995e-1,
)

_I0E_COEFF_B = (
    -7.23318048787475395456e-18, -4.83050448594418207126e-18,
    4.46562142029675999901e-17,  3.46122286769746109310e-17,
    -2.82762398051658348494e-16, -3.42548561967721913462e-16,
    1.77256013305652638360e-15,  3.81168066935262242075e-15,
    -9.55484669882830764870e-15, -4.15056934728722208663e-14,
    1.54008621752140982691e-14,  3.85277838274214270114e-13,
    7.18012445138366623367e-13,  -1.79417853150680611778e-12,
    -1.32158118404477131188e-11, -3.14991652796324136454e-11,
    1.18891471078464383424e-11,  4.94060238822496958910e-10,
    3.39623202570838634515e-9,   2.26666899049817806459e-8,
    2.04891858946906374183e-7,   2.89137052083475648297e-6,
    6.88975834691682398426e-5,   3.36911647825569408990e-3,
    8.04490411014108831608e-1,
)

_LIBM_FMA = None


def _get_fma64():
    global _LIBM_FMA
    if _LIBM_FMA is not None:
        return _LIBM_FMA
    import ctypes
    lib = ctypes.CDLL(None)
    fn = getattr(lib, "fma", None)
    if fn is not None:
        fn.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
        fn.restype = ctypes.c_double
        _LIBM_FMA = fn
    else:
        _LIBM_FMA = lambda a, b, c: a * b + c
    return _LIBM_FMA


def _aten_calc_i0(np, x_arr, is_f64):
    """Evaluate ATen's Cephes Chebyshev ``calc_i0`` in opmath precision."""
    import math
    tp = np.float64 if is_f64 else np.float32
    x = np.abs(np.asarray(x_arr, dtype=tp))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if not is_f64:
            ex = np.exp(x.astype(np.float64)).astype(np.float32)
            y_a = (x.astype(np.float64) * 0.5 - 2.0).astype(np.float32)
            b0 = np.full_like(x, np.float32(_I0E_COEFF_A[0]))
            b1 = np.zeros_like(x)
            b2 = np.zeros_like(x)
            for c in _I0E_COEFF_A[1:]:
                b2 = b1
                b1 = b0
                fma_v = (y_a.astype(np.float64) * b1.astype(np.float64) - b2.astype(np.float64)).astype(np.float32)
                b0 = fma_v + np.float32(c)
            res_a = (np.float32(0.5) * (b0 - b2)) * ex

            safe_x = np.where(x > np.float32(8.0), x, np.float32(16.0))
            y_b = np.float32(32.0) / safe_x - np.float32(2.0)
            b0 = np.full_like(x, np.float32(_I0E_COEFF_B[0]))
            b1 = np.zeros_like(x)
            b2 = np.zeros_like(x)
            for c in _I0E_COEFF_B[1:]:
                b2 = b1
                b1 = b0
                fma_v = (y_b.astype(np.float64) * b1.astype(np.float64) - b2.astype(np.float64)).astype(np.float32)
                b0 = fma_v + np.float32(c)
            res_b = ((np.float32(0.5) * (b0 - b2)) * ex) / np.sqrt(safe_x)
            return np.where(x <= np.float32(8.0), res_a, res_b).astype(np.float32)

        fma64 = _get_fma64()
        flat = x.reshape(-1)
        out = np.empty_like(flat)
        for idx in range(flat.size):
            xv = float(flat[idx])
            if math.isnan(xv):
                out[idx] = math.nan
                continue
            exv = math.inf if xv > 709.782712893384 else math.exp(xv)
            if xv <= 8.0:
                yv = fma64(0.5, xv, -2.0)
                b0 = _I0E_COEFF_A[0]
                b1 = 0.0
                b2 = 0.0
                for c in _I0E_COEFF_A[1:]:
                    b2 = b1
                    b1 = b0
                    b0 = fma64(yv, b1, -b2) + c
                out[idx] = (0.5 * (b0 - b2)) * exv
            elif math.isinf(xv):
                out[idx] = math.inf
            else:
                yv = 32.0 / xv - 2.0
                b0 = _I0E_COEFF_B[0]
                b1 = 0.0
                b2 = 0.0
                for c in _I0E_COEFF_B[1:]:
                    b2 = b1
                    b1 = b0
                    b0 = fma64(yv, b1, -b2) + c
                out[idx] = ((0.5 * (b0 - b2)) * exv) / math.sqrt(xv)
        return out.reshape(x.shape)


def _real_window_dtype(selected):
    if selected == "complex64":
        return "float32"
    if selected == "complex128":
        return "float64"
    return selected


def hann_window(window_length, periodic=True, *, dtype=None, device=None,
                requires_grad=False, **kwargs):
    """Create a Hann window matching ATen's in-dtype rounding semantics."""
    import math
    from . import (
        jt,
        np,
    )
    from ...tensor_state import compatibility_owner
    from ...types import _dtype_to_str
    owner = compatibility_owner(jt)
    selected = _dtype_to_str(dtype if dtype is not None else owner.get_default_dtype())
    if selected not in ("float16", "bfloat16", "float32", "float64",
                        "complex64", "complex128"):
        raise RuntimeError("hann_window requires a floating point or complex dtype")
    if isinstance(window_length, bool):
        raise TypeError("hann_window window_length must be an integer")
    try:
        length = _operator.index(window_length)
    except TypeError:
        raise TypeError("hann_window window_length must be an integer")
    if length < 0:
        raise RuntimeError(
            "hann_window requires non-negative window_length, got window_length=%d" % length)
    real_dt_str = _real_window_dtype(selected)
    real_dt = getattr(owner, real_dt_str)
    target_dt = getattr(owner, selected)
    if length <= 1:
        res = owner.ones((max(length, 0),), dtype=target_dt, device=device)
    else:
        denominator = float(length if periodic else (length - 1))
        idx = owner.arange(length, dtype=real_dt, device=device)
        step = owner.tensor(2.0 * math.pi / denominator, dtype=real_dt, device=device)
        half = owner.tensor(0.5, dtype=real_dt, device=device)
        res = half - (idx * step).cos() * half
        if selected != real_dt_str:
            res = res.to(dtype=target_dt)
    if requires_grad:
        res = res.requires_grad_(True)
    return res


def kaiser_window(window_length, periodic=True, beta=12.0, *, dtype=None,
                  device=None, requires_grad=False, **kwargs):
    """Create a Kaiser window matching ATen's opmath Cephes ``i0`` evaluation."""
    from . import (
        jt,
        np,
    )
    from ...tensor_state import compatibility_owner
    from ...types import _dtype_to_str
    owner = compatibility_owner(jt)
    selected = _dtype_to_str(dtype if dtype is not None else owner.get_default_dtype())
    if selected not in ("float16", "bfloat16", "float32", "float64",
                        "complex64", "complex128"):
        raise RuntimeError("kaiser_window requires a floating point or complex dtype")
    length = int(window_length)
    if length < 0:
        raise RuntimeError("kaiser_window requires non-negative window_length, got %d" % length)
    real_dt_str = _real_window_dtype(selected)
    is_f64 = real_dt_str == "float64"
    tp = np.float64 if is_f64 else np.float32
    if length <= 1:
        window = np.ones(max(length, 0), dtype=tp)
    else:
        n_pts = length + 1 if periodic else length
        alpha = tp((n_pts - 1) * 0.5)
        b = tp(float(beta))
        idx = np.arange(length, dtype=tp)
        ratio = (idx - alpha) / alpha
        if not is_f64:
            omr2 = np.abs((1.0 - ratio.astype(np.float64) * ratio.astype(np.float64)).astype(np.float32))
        else:
            fma64 = _get_fma64()
            omr2 = np.array([abs(float(fma64(-float(rv), float(rv), 1.0))) for rv in ratio], dtype=np.float64)
        rad = b * np.sqrt(omr2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            denom = _aten_calc_i0(np, np.array([b], dtype=tp), is_f64)[0]
            window = (_aten_calc_i0(np, rad, is_f64) / denom).astype(tp)
    op_dt = getattr(owner, "float64" if is_f64 else "float32")
    target_dt = getattr(owner, selected)
    res = owner.tensor(window, dtype=op_dt, device=device)
    if res.dtype != target_dt:
        res = res.to(dtype=target_dt)
    if requires_grad:
        res = res.requires_grad_(True)
    return res


def stft(input, n_fft, hop_length=None, win_length=None, window=None,
         center=True, pad_mode="reflect", normalized=False, onesided=None,
         return_complex=None):
    """Adapt Torch's STFT protocol to the shared native signal operation."""
    from jittor.fft import stft as native_stft
    if return_complex is None:
        raise RuntimeError(
            "stft requires the return_complex parameter for real inputs")
    return native_stft(
        input, n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=center, pad_mode=pad_mode,
        normalized=normalized, onesided=True if onesided is None else onesided,
        return_complex=return_complex,
    )


def istft(input, n_fft, hop_length=None, win_length=None, window=None,
          center=True, normalized=False, onesided=None, length=None,
          return_complex=False):
    """Adapt Torch's ISTFT protocol to the shared native signal operation."""
    from jittor.fft import istft as native_istft
    return native_istft(
        input, n_fft, hop_length=hop_length, win_length=win_length,
        window=window, center=center, normalized=normalized,
        onesided=onesided, length=length, return_complex=return_complex,
    )
def _prepare_fast_fft_ops(operations, context, tensor_type):
    """Snapshot canonical install-time FFT delegate & hook identities."""
    nat_ops = context.state.get("native_torch_operations")
    param_cls = getattr(getattr(context.target_namespace, "nn", None), "Parameter", None)
    orig_t_tf = tensor_type.__dict__.get("__torch_function__")
    orig_p_tf = param_cls.__dict__.get("__torch_function__") if param_cls is not None else None
    for key in ("fft.rfft", "fft.irfft"):
        op = operations.get(key)
        if op is not None:
            op._fast_fft_call = None
            op._fast_fft_bound = False
            canon_impl = nat_ops.get(key) if nat_ops is not None else None
            op._fast_fft_snapshot = (
                (canon_impl, tensor_type, param_cls, orig_t_tf, orig_p_tf)
                if canon_impl is not None else None
            )


def _bind_fast_fft_call(op, jittor_mod, tensor_type, context, state, implementation):
    """Lazily bind C++ cuFFT METH_FASTCALL dispatch only when canonical delegate & hooks match."""
    snap = getattr(op, "_fast_fft_snapshot", None)
    if snap is None:
        op._fast_fft_bound = True
        op._fast_fft_call = None
        return
    canon_impl, snap_tensor, param_cls, orig_t_tf, orig_p_tf = snap
    live_param = getattr(getattr(context.target_namespace, "nn", None), "Parameter", None)
    if (implementation is not canon_impl
            or tensor_type is not snap_tensor
            or live_param is not param_cls
            or tensor_type.__dict__.get("__torch_function__") is not orig_t_tf
            or (param_cls is not None and param_cls.__dict__.get("__torch_function__") is not orig_p_tf)):
        # Do not freeze an override or mutated hook as the canonical C++ shortcut.
        return
    op._fast_fft_bound = True
    op._fast_fft_call = None
    if not (getattr(jittor_mod.compiler, "has_cuda", False)
            and not getattr(jittor_mod.compiler, "has_rocm", False)):
        return
    from jittor._runtime.backend_libraries import get_library as _get_lib
    from jittor._runtime import dispatch as _jt_disp
    from jittor import fft as _jt_fft
    cufft_lib = _get_lib("cufft", load=True)
    builder = getattr(
        cufft_lib,
        "make_fast_rfft" if op._fast_op_kind == 13 else "make_fast_irfft",
        None,
    ) if cufft_lib is not None else None
    if builder is None:
        return
    op._fast_fft_call = builder(
        None, tensor_type, param_cls, state, canon_impl, _jt_disp, _jt_fft, orig_t_tf, orig_p_tf,
    )
