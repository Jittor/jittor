"""Short-time Fourier transforms built from native differentiable operations."""

import numbers

import jittor as jt
from jittor._core.dtypes import dtype_name

_REAL_DTYPES = ("float16", "bfloat16", "float32", "float64")
_COMPLEX_DTYPES = ("complex64", "complex128")
_ISTFT_OLA_CUDA = None


def _get_istft_overlap_add_cuda():
    global _ISTFT_OLA_CUDA
    if _ISTFT_OLA_CUDA is None:
        from jittor.backends.cuda.kernels.misc.istft_cuda import _istft_overlap_add_cuda
        _ISTFT_OLA_CUDA = _istft_overlap_add_cuda
    return _ISTFT_OLA_CUDA


def _positive_size(name, value):
    if not isinstance(value, numbers.Integral):
        raise TypeError("stft: {} must be an integer".format(name))
    if value <= 0:
        raise RuntimeError("stft: {} must be positive".format(name))
    return int(value)


def _promote_signal(input, window):
    """Use the wider component precision, retaining each operand's real/complex kind."""
    names = dtype_name(input.dtype), dtype_name(window.dtype)
    double = any(name in ("float64", "complex128") for name in names)

    def convert(value, name, what):
        if name in _REAL_DTYPES:
            target = "float64" if double else "float32"
        elif name in _COMPLEX_DTYPES:
            target = "complex128" if double else "complex64"
        else:
            raise RuntimeError(f"stft: expected a floating point or complex {what}, got {name}")
        return value if target == name else value.cast(target)

    return convert(input, names[0], "input"), convert(window, names[1], "window")


def stft(
    input,
    n_fft,
    hop_length=None,
    win_length=None,
    window=None,
    center=True,
    pad_mode="reflect",
    normalized=False,
    onesided=True,
    return_complex=True,
):
    """STFT with input/window gradients and matching complex precision.

    Frames and transforms stay in the native graph, on the input's device.
    """
    if not isinstance(input, jt.Var):
        raise TypeError("stft: input must be a tensor")
    if input.ndim not in (1, 2):
        raise RuntimeError("stft: expected a 1-D or 2-D input")
    n_fft = _positive_size("n_fft", n_fft)
    hop = _positive_size("hop_length", n_fft // 4 if hop_length is None else hop_length)
    width = _positive_size("win_length", n_fft if win_length is None else win_length)
    if width > n_fft:
        raise RuntimeError("stft: win_length must not exceed n_fft")
    if window is None:
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            window = jt.ones([width], dtype=input.dtype).stop_grad()
    elif not isinstance(window, jt.Var):
        raise TypeError("stft: window must be a tensor")
    elif window.ndim != 1 or window.shape[0] != width:
        raise RuntimeError("stft: window must be 1-D with win_length elements")
    input, window = _promote_signal(input, window)
    if onesided and any(dtype_name(x.dtype) in _COMPLEX_DTYPES for x in (input, window)):
        raise RuntimeError("Cannot have onesided output if window or input is complex")
    from jittor._runtime.dispatch import dispatch_context

    if dispatch_context(input)[:2] != dispatch_context(window)[:2]:
        raise RuntimeError("stft: input and window must use the same device")
    squeeze = input.ndim == 1
    samples = input.reshape((1, input.shape[0])) if squeeze else input
    if center:
        if pad_mode not in ("reflect", "constant", "replicate", "circular"):
            raise NotImplementedError("stft: unsupported pad_mode {}".format(pad_mode))
        padding = n_fft // 2
        if pad_mode == "reflect" and padding >= samples.shape[-1]:
            raise RuntimeError("stft: reflection padding must be less than input length")
        if pad_mode == "circular" and padding > samples.shape[-1]:
            raise RuntimeError("Padding value causes wrapping around more than once.")
        samples = jt.nn.pad(samples, (padding, padding), mode=pad_mode)
    if samples.shape[-1] < n_fft:
        raise RuntimeError("stft: n_fft must not exceed the padded input length")
    if width != n_fft:
        window = window.reindex([n_fft], ["i0-{}".format((n_fft - width) // 2)])
    count = 1 + (samples.shape[-1] - n_fft) // hop
    frames = samples.reindex([samples.shape[0], count, n_fft], ["i0", "i1*{}+i2".format(hop)])
    frames = frames * window.reshape((1, 1, n_fft))
    from . import fft, rfft

    transform = rfft if onesided else fft
    result = transform(frames, dim=-1, norm="ortho" if normalized else None)
    result = result.permute(0, 2, 1)
    if squeeze:
        result = result[0]
    return result if return_complex else jt.nn.view_as_real(result)


def istft(
    input,
    n_fft,
    hop_length=None,
    win_length=None,
    window=None,
    center=True,
    normalized=False,
    onesided=None,
    length=None,
    return_complex=False,
    *,
    _check_nola=False,
):
    """Inverse real STFT built from native differentiable operations.

    The Torch frontend requests an eager envelope check. Native calls avoid
    the corresponding scalar synchronization for CUDA graph capture.
    """
    if not isinstance(input, jt.Var):
        raise TypeError("istft: input must be a tensor")
    name = dtype_name(input.dtype)
    if name in _COMPLEX_DTYPES:
        if input.ndim not in (2, 3):
            raise RuntimeError("istft: expected a 2-D or 3-D complex input")
        spec = input
    else:
        if input.ndim not in (3, 4) or input.shape[-1] != 2:
            raise RuntimeError("istft: expected a 3-D or 4-D real input with last dimension 2")
        if name not in _REAL_DTYPES:
            raise RuntimeError("istft: expected floating point real and imaginary parts")
        spec = jt.nn.view_as_complex(input if name == "float64" else input.float32())

    n_fft = _positive_size("n_fft", n_fft)
    hop = _positive_size("hop_length", n_fft // 4 if hop_length is None else hop_length)
    width = _positive_size("win_length", n_fft if win_length is None else win_length)
    if width > n_fft:
        raise RuntimeError("istft: win_length must not exceed n_fft")
    if length is not None:
        if not isinstance(length, numbers.Integral) or length < 0:
            raise RuntimeError("istft: length must be a non-negative integer")
        length = int(length)

    squeeze = spec.ndim == 2
    if squeeze:
        spec = spec.reshape((1, spec.shape[0], spec.shape[1]))
    batch, n_freq, n_frames = spec.shape
    if onesided is None:
        onesided = n_freq != n_fft
    expected_freq = n_fft // 2 + 1 if onesided else n_fft
    if n_freq != expected_freq:
        raise RuntimeError(
            "istft: expected {} frequency bins for n_fft={} (onesided={}), got {}".format(
                expected_freq, n_fft, onesided, n_freq
            )
        )

    if window is None:
        from jittor._core.var import device_scope_like
        with device_scope_like(spec, prefer_reference=True):
            window = jt.ones([width], dtype="float32").stop_grad()
    elif not isinstance(window, jt.Var):
        raise TypeError("istft: window must be a tensor")
    elif window.ndim != 1 or window.shape[0] != width:
        raise RuntimeError("istft: window must be 1-D with win_length elements")
    spec, window = _promote_signal(spec, window)
    complex_window = dtype_name(window.dtype) in _COMPLEX_DTYPES
    if complex_window and not return_complex:
        raise RuntimeError("Complex windows are incompatible with return_complex=False")
    from jittor._runtime.dispatch import dispatch_context

    if dispatch_context(spec)[:2] != dispatch_context(window)[:2]:
        raise RuntimeError("istft: input and window must use the same device")
    if width != n_fft:
        window = window.reindex([n_fft], ["i0-{}".format((n_fft - width) // 2)])

    from . import ifft, irfft

    norm = "ortho" if normalized else None
    spec_t = spec.permute(0, 2, 1)
    if onesided:
        if return_complex:
            raise RuntimeError("istft: return_complex=True requires onesided=False")
        frames = irfft(spec_t, n=n_fft, dim=-1, norm=norm)
    else:
        frames = ifft(spec_t, n=n_fft, dim=-1, norm=norm)
        if not return_complex:
            frames = frames.real

    expected_len = n_fft + hop * (n_frames - 1)
    if center:
        start = n_fft // 2
        end = expected_len - n_fft // 2 if length is None else start + length
    else:
        start = 0
        end = expected_len if length is None else length

    slice_end = min(end, expected_len)
    if slice_end <= start:
        raise RuntimeError("istft: output length is non-positive")
    out_len = slice_end - start

    def overlap_add(value, shape, indexes):
        def reduce(part):
            return part.reindex_reduce("add", shape, indexes)

        if dtype_name(value.dtype) in _COMPLEX_DTYPES:
            parts = [reduce(value.real), reduce(value.imag)]
            return jt.nn.view_as_complex(jt.stack(parts, dim=-1))
        return reduce(value)

    def window_envelope():
        win_sq = (window * window).reshape((1, n_fft)).broadcast([n_frames, n_fft])
        return overlap_add(win_sq, [expected_len], [f"i0*{hop}+i1"])[start:slice_end]

    env_slice = None
    if _check_nola:
        env_slice = window_envelope()
        if env_slice.abs().min().item() < 1e-11:
            raise RuntimeError("istft: window overlap add min: 1")

    out_slice = None
    if dtype_name(window.dtype) == "float32":
        ola_cuda = _get_istft_overlap_add_cuda()
        if return_complex:
            fast = ola_cuda(jt.nn.view_as_real(frames), window, hop, start, out_len, True)
            out_slice = jt.nn.view_as_complex(fast) if fast is not None else None
        else:
            out_slice = ola_cuda(frames, window, hop, start, out_len, False)

    if out_slice is None:
        frames = frames * window.reshape((1, 1, n_fft))
        output = overlap_add(frames, [batch, expected_len], ["i0", f"i1*{hop}+i2"])
        if env_slice is None:
            env_slice = window_envelope()
        out_slice = output[:, start:slice_end] / env_slice.reshape((1, out_len))
    if end > expected_len:
        pad_right = end - expected_len
        out_slice = jt.nn.pad(out_slice, (0, pad_right))
    if squeeze:
        out_slice = out_slice[0]
    return out_slice
