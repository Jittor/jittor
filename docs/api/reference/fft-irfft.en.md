# jittor.fft.irfft

`jittor.fft.irfft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

Reconstruct a real signal from a one-sided spectrum. To invert [rfft](fft-rfft.en.md), use the same transform length and `norm` as the forward call. For a full spectrum, use [ifft](fft-ifft.en.md).

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | `jt.Var` | required | One-sided spectrum with zero frequency first, typically produced by `rfft`. |
| `n` | int or None | `None` | Positive output sample count N. For an input axis of length M the default is `2*(M-1)`. |
| `dim` | int | `-1` | Transform axis. Defaults to the last axis. |
| `norm` | str or None | `None` | `None` or `'backward'` divides by N. `'forward'` leaves the result unscaled and `'ortho'` divides by `sqrt(N)`. |

## Return value

Returns a real `jt.Var` of length N along the transform axis with other axes unchanged. A `complex64` spectrum gives `float32`. Pass a native complex tensor directly. If real and imaginary parts occupy a final axis of length 2 in a floating-point tensor, use `jt.nn.view_as_complex(pairs)` first to turn each pair into one complex element.

| Input bins M | Argument n | Output length | Last bin |
|---|---|---|---|
| 3 | Omitted | 4 | Nyquist frequency, no reflection needed |
| 3 | `5` | 5 | Positive frequency with a conjugate partner |
| 1 | `1` | 1 | DC only. Omitting n would imply an invalid length of 0. |

If M differs from `N//2 + 1`, the one-sided spectrum is trimmed or padded with trailing zeros before the negative frequencies are reconstructed by conjugate symmetry. The CPU path uses matrix operations to compute real samples. Eligible CUDA inputs can use cuFFT.

## Example

A five-sample signal has three one-sided bins. The default inverse gives four samples. Pass `n=5` explicitly to recover the original length.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([0, 1, -2, 3, 1], dtype=np.float32)
spectrum = jt.fft.rfft(jt.array(samples), norm="ortho")
short = jt.fft.irfft(spectrum, norm="ortho")
restored = jt.fft.irfft(spectrum, n=5, norm="ortho")
assert list(short.shape) == [4] and list(restored.shape) == [5]
assert str(restored.dtype) == "float32"
np.testing.assert_allclose(restored.numpy(), samples, atol=1e-5)
print(list(short.shape), list(restored.shape))
```
