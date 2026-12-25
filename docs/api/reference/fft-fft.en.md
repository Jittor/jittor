# jittor.fft.fft

`jittor.fft.fft(input, n=None, dim=-1, norm=None)`

<!-- implementation -->

Compute a discrete Fourier transform along one axis and retain the full spectrum. For real inputs where only nonnegative frequencies are needed, use [rfft](fft-rfft.en.md).

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | `jt.Var` | required | Real or complex signal. Each sequence along the selected axis is transformed independently. |
| `n` | int or None | `None` | Positive transform length N. Defaults to the selected axis length. Keep the first N entries if shorter, or append zeros if longer. |
| `dim` | int | `-1` | Transform axis. Defaults to the last axis. |
| `norm` | str or None | `None` | `None` or `'backward'` leaves the result unscaled. `'forward'` divides by N and `'ortho'` divides by `sqrt(N)`. |

## Return value

Returns a native complex `jt.Var` with N bins along `dim` and all other axes unchanged. FP32 or `complex64` input gives `complex64`. Read `y.real` and `y.imag` for two real tensors of the same shape. To place the two components on a new final axis, call `jt.nn.view_as_real(y)`.

Bin 0 is the DC component. For display in ascending order from negative to positive frequencies, move zero frequency with [fftshift](fft-fftshift.en.md). Pass the original output directly to [ifft](fft-ifft.en.md) with matching length, axis and normalization.

The CPU path multiplies by sine and cosine matrices whose sizes grow quadratically with N. Eligible CUDA inputs can use cuFFT. The function selects the computation path from its input.

## Example

Treat the two columns as separate signals and pad each from three samples to four along axis 0. The default `dim=-1` would transform each row, so set `dim=0` explicitly.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
samples = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
y = jt.fft.fft(jt.array(samples), n=4, dim=0, norm="ortho")
expected = np.fft.fft(samples, n=4, axis=0, norm="ortho")
assert list(y.shape) == [4, 2] and str(y.dtype) == "complex64"
np.testing.assert_allclose(y.real.numpy(), expected.real, atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), expected.imag, atol=1e-5)
print(list(y.shape))
```
