# torch.fft.ifft

`torch.fft.ifft(*args, **kwargs)`

<!-- implementation -->

Recover a complex time-domain or spatial signal from its full spectrum. Usually paired with [`fft`](torch-fft-fft.en.md). If [`fftshift`](torch-fft-fftshift.en.md) moved the zero frequency, first apply `torch.fft.ifftshift` along the same axes.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `n`, `dim` and `norm` in order. |
| `**kwargs` | Keyword arguments | None supplied | The names below are forwarded to [`jittor.fft.ifft`](fft-ifft.en.md). Passing `out` raises `TypeError`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Full spectrum starting at zero frequency. Real inputs have an implicit zero imaginary part. |
| `n` | int or None | `None` | Transform length N. Defaults to the size of the selected axis. Keep the first N entries for a shorter length or append zeros for a longer one. Specify a positive integer. |
| `dim` | int | `-1` | Transform axis, defaulting to the last one. Sequences along this axis are processed independently. |
| `norm` | str or None | `None` | `None` or `"backward"` divides by N, `"forward"` leaves values unscaled, and `"ortho"` divides by `sqrt(N)`. |

## Returns and reconstruction

Returns a complex tensor with length N along the selected axis and all other sizes unchanged. A `float32` or `complex64` input produces `complex64`. A spectrum with zero imaginary components can still produce a signal with nonzero imaginary components.

Use the same length, axis and `norm` in both directions for reconstruction up to rounding error. The default applies all scaling to the inverse transform, while `"forward"` applies it to the forward transform. Both give a combined scale factor of `1/N`.

Real signals have conjugate pairs at opposite frequencies. If you only have a one-sided spectrum from [`rfft`](torch-fft-rfft.en.md), use [`irfft`](torch-fft-irfft.en.md) to supply the conjugate bins. Increasing `n` in `ifft` simply appends zeros.

## Example restoring two constant signals along axis zero

Each column contains only a DC component. The default normalization divides by the transform length of four, giving signals with constant values 2 and 3.

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

spectrum = torch.tensor([[8., 12.], [0., 0.], [0., 0.], [0., 0.]], device="cpu")
signal = torch.fft.ifft(spectrum, dim=0)
assert signal.sync().location() == "cpu" and tuple(signal.shape) == (4, 2)
assert signal.dtype == torch.complex64
np.testing.assert_allclose(signal.real.numpy(), [[2., 3.]] * 4, atol=1e-5)
np.testing.assert_allclose(signal.imag.numpy(), 0., atol=1e-5)
print(signal.real.tolist())
```

```text
[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 3.0]]
```
