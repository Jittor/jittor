# jittor.fft.rfft

`jittor.fft.rfft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

Compute the discrete Fourier transform of a real signal along one axis. Negative frequencies follow from the complex conjugates of the corresponding positive frequencies, so only zero and positive frequencies are stored. Use [fft](fft-fft.en.md) for a complex signal's full spectrum.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | `jt.Var` | required | Real signal. Use the full transform for complex signals. |
| `n` | int or None | `None` | Positive transform length N. Defaults to the selected axis length. Keep the first N entries if shorter, or append zeros if longer. |
| `dim` | int | `-1` | Transform axis. Defaults to the last axis. |
| `norm` | str or None | `None` | `None` or `'backward'` leaves the result unscaled. `'forward'` divides by N and `'ortho'` divides by `sqrt(N)`. |

## Return value

Returns a native complex `jt.Var` with `N//2 + 1` entries along the transform axis. Other axes remain unchanged. Inputs of shape `(B, 8)` and `(B, 9)` both give `(B, 5)` by default. FP32 input gives `complex64`. Read the real and imaginary parts with `y.real` and `y.imag`. Both have the same shape as `y`.

Bin 0 is the DC component, equal to the sum of the signal under default normalization. For even N the last bin is the Nyquist frequency and is theoretically real. For odd N the last bin can have a nonzero imaginary part. Use [rfftfreq](fft-rfftfreq.en.md) for frequency coordinates and keep N and the normalization mode for [irfft](fft-irfft.en.md).

The CPU path uses sine and cosine matrices whose element counts grow quadratically with N. Eligible CUDA inputs can use cuFFT.

## Example

This CPU example checks the complex coefficients of two real signals.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([[1, 2, 3, 4], [0, 1, 0, -1]], dtype=np.float32)
y = jt.fft.rfft(jt.array(samples))
assert list(y.shape) == [2, 3] and str(y.dtype) == "complex64"
actual = y.real.numpy() + 1j * y.imag.numpy()
np.testing.assert_allclose(actual, np.fft.rfft(samples), atol=1e-5)
np.testing.assert_allclose(actual[:, 0], [10, 0], atol=1e-5)
print(list(y.shape))
```
