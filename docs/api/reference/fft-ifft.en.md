# jittor.fft.ifft

`jittor.fft.ifft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

Recover a time-domain or spatial signal from a full spectrum. Typically, pass the result of [fft](fft-fft.en.md) with the same `norm`. If the spectrum has been centered, first call `jt.fft.ifftshift` along the same axes.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | `jt.Var` | required | Full spectrum with zero frequency first. Real values have an implicit zero imaginary part. |
| `n` | int or None | `None` | Positive transform length N. Defaults to the selected axis length. Keep the first N entries if shorter, or append zeros if longer. |
| `dim` | int | `-1` | Transform axis. Defaults to the last axis. |
| `norm` | str or None | `None` | `None` or `'backward'` divides by N. `'forward'` leaves the result unscaled and `'ortho'` divides by `sqrt(N)`. |

## Return value

Returns a native complex `jt.Var` of length N along `dim` with other axes unchanged. A `complex64` input produces `complex64` output. Read the two components with `y.real` and `y.imag`. Even a spectrum containing only real coefficients can produce nonzero imaginary samples.

The full spectrum of a real signal has conjugate symmetry. For the one-sided output of [rfft](fft-rfft.en.md), use [irfft](fft-irfft.en.md). Increasing `n` only appends zeros and cannot reconstruct missing conjugate bins.

The CPU path computes the inverse by matrix multiplication. Eligible CUDA inputs can use cuFFT. If the real and imaginary parts occupy a final axis of length two, first use `jt.nn.view_as_complex` to convert the pairs to a complex tensor, then choose the transform axis.

## Example

In a four-bin spectrum, only bin 1 has a nonzero coefficient, equal to 4. Default normalization divides by 4, giving the samples 1, i, −1 and −i.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
pairs = jt.array([[0., 0.], [4., 0.], [0., 0.], [0., 0.]])
spectrum = jt.nn.view_as_complex(pairs)
y = jt.fft.ifft(spectrum)
assert list(y.shape) == [4] and str(y.dtype) == "complex64"
np.testing.assert_allclose(y.real.numpy(), [1, 0, -1, 0], atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), [0, 1, 0, -1], atol=1e-5)
print(list(spectrum.shape), list(y.shape))
```
