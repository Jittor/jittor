# jittor.fft.fftshift

`jittor.fft.fftshift(input, dim=None)`

<!-- implementation -->

Move zero frequency to the center of selected axes to inspect positive and negative frequencies in the full output of [fft](fft-fft.en.md). This operation circularly shifts elements and preserves their magnitudes without recomputing a Fourier transform.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input` | jt.Var or jt.nn.ComplexNumber | required | Frequency coordinates, a real tensor or a complex spectrum. New code can pass a native complex tensor directly. |
| `dim` | int, sequence of ints or None | `None` | Axes to shift. The default shifts every axis, including the batch axis. |

## Return value

The result has the same shape and precision as the input. For native tensors the function uses `jt.roll` on the current backend. For a legacy `jt.nn.ComplexNumber`, it shifts the two components separately and returns the same kind of object.

Each selected axis of length N rolls right by `N//2` positions. For even N, the Nyquist bin moves to index 0. For odd N, applying the shift twice does not restore the original order. Before an inverse transform, use `jt.fft.ifftshift` with the same `dim`.

For a batch of two-dimensional spectra of shape `(B, H, W)`, use `dim=(-2, -1)` to preserve sample order. Shifting the one-sided output of [rfft](fft-rfft.en.md) cannot recover the missing negative frequencies.

## Example

Each row holds frequency coordinates for a five-point sequence. Shifting only the last axis moves zero frequency from index 0 to index 2.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
freq = np.array([[0, 1, 2, -2, -1], [0, 2, 4, -4, -2]], dtype=np.float32)
shifted = jt.fft.fftshift(jt.array(freq), dim=-1)
restored = jt.fft.ifftshift(shifted, dim=-1)
assert list(shifted.shape) == [2, 5]
np.testing.assert_array_equal(shifted.numpy(), np.fft.fftshift(freq, axes=-1))
np.testing.assert_array_equal(restored.numpy(), freq)
print(shifted.numpy().tolist())
```
