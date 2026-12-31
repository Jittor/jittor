"""Torch numerical signal operations."""
import operator as _operator

def hann_window(window_length, periodic=True, *, dtype=None, device=None,
                requires_grad=False, **kwargs):
    """Create a Hann window through the CPU NumPy signal owner."""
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
    if length <= 1:
        window = np.ones(max(length, 0), np.float64)
    else:
        denominator = length if periodic else (length - 1)
        index = np.arange(length, dtype=np.float64)
        window = 0.5 - 0.5 * np.cos(2.0 * np.pi * index / denominator)
    return owner.tensor(window, dtype=selected, device=device,
                        requires_grad=requires_grad)


def kaiser_window(window_length, periodic=True, beta=12.0, *, dtype=None,
                  device=None, requires_grad=False, **kwargs):
    """Create a Kaiser window through the CPU NumPy signal owner."""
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
    if length <= 1:
        window = np.ones(max(length, 0), np.float64)
    else:
        # Torch's periodic window is the symmetric window of `length + 1` points
        # with the duplicated last sample trimmed, the same convention
        # `hann_window` above follows.
        window = np.kaiser(length + 1 if periodic else length, float(beta))[:length]
    return owner.tensor(window, dtype=selected, device=device,
                        requires_grad=requires_grad)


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
