# torch.fft.rfft

`torch.fft.rfft(*args, **kwargs)`

<!-- implementation -->

Compute the one-sided spectrum of a real signal along one axis. The negative frequencies follow from complex conjugation of the positive frequencies, so only `N//2 + 1` bins starting at zero are needed.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `n`, `dim` and `norm` in order. |
| `**kwargs` | Keyword arguments | None supplied | The names below are forwarded to [`jittor.fft.rfft`](fft-rfft.en.md). Passing `out` raises `TypeError`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real signal. For complex inputs, use [`fft`](torch-fft-fft.en.md) to retain the full spectrum. |
| `n` | int or None | `None` | Transform length N. Defaults to the size of the selected axis. Keep the first N entries for a shorter length or append zeros for a longer one. Specify a positive integer. |
| `dim` | int | `-1` | Transform axis, defaulting to the last one. Sequences along this axis are processed independently. |
| `norm` | str or None | `None` | `None` or `"backward"` leaves values unscaled, `"forward"` divides by N, and `"ortho"` divides by `sqrt(N)`. |

## Returns and frequency bins

Returns a complex tensor with size `N//2 + 1` along `dim` and other sizes unchanged. A `float32` input gives `complex64` and a `float64` input gives `complex128`. Use `.real` and `.imag` to inspect each bin's components.

- The first bin is the DC component. It equals the sample sum by default or the sample mean with `norm="forward"`. For even lengths the last bin is the Nyquist frequency with theoretically zero imaginary part. For odd lengths it can be complex.
- Lengths 6 and 7 both produce four bins. Keep the transform length N for [`rfftfreq`](torch-fft-rfftfreq.en.md) or reconstruction with [`irfft`](torch-fft-irfft.en.md).
- The general CPU path may also accept a complex input and return only the first part of its spectrum. Complex signals generally lack the conjugate symmetry needed to recover the missing bins.

## Example reading the mean and alternating component

The signal combines a constant 2 with an alternating component of amplitude 1. Dividing by four in the forward transform puts these values in bins 0 and 2.

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([3., 1., 3., 1.], device="cpu")
spectrum = torch.fft.rfft(x, norm="forward")
assert spectrum.sync().location() == "cpu"
assert tuple(spectrum.shape) == (3,) and spectrum.dtype == torch.complex64
np.testing.assert_allclose(spectrum.real.numpy(), [2., 0., 1.], atol=1e-5)
np.testing.assert_allclose(spectrum.imag.numpy(), 0., atol=1e-5)
print(tuple(spectrum.shape))
```

```text
(3,)
```
