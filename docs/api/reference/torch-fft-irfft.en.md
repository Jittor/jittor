# torch.fft.irfft

`torch.fft.irfft(*args, **kwargs)`

<!-- implementation -->

Recover a real signal from the one-sided spectrum produced by [`rfft`](torch-fft-rfft.en.md). For odd forward lengths, specify `n` explicitly to avoid reconstruction at an even length.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `n`, `dim` and `norm` in order. |
| `**kwargs` | Keyword arguments | None supplied | The names below are forwarded to [`jittor.fft.irfft`](fft-irfft.en.md). Passing `out` raises `TypeError`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | One-sided spectrum starting at zero frequency, typically complex. Real input implies zero imaginary parts. |
| `n` | int or None | `None` | Output sample count N. Defaults to `2*(M-1)` for M one-sided frequency bins. Specify a positive integer. |
| `dim` | int | `-1` | Transform axis, defaulting to the last one. Sequences along this axis are processed independently. |
| `norm` | str or None | `None` | `None` or `"backward"` divides by N, `"forward"` leaves values unscaled, and `"ortho"` divides by `sqrt(N)`. |

## Returns and length selection

Returns a real tensor with length N along the selected axis and other dimensions unchanged. Input dtype `complex64` yields `float32` and `complex128` yields `float64`. Use the same `dim` and `norm` as the forward transform.

| One-sided bins | `n` | Interpretation |
|---|---|---|
| 3 | Omitted | A four-point signal. The last bin is the Nyquist frequency. |
| 3 | `5` | A five-point signal. The last bin has a matching negative frequency and must be mirrored. |
| 1 | `1` | A single sample. Omitting the length infers zero and raises `RuntimeError`. |

If the number of bins differs from `N//2 + 1`, the spectrum is trimmed or zero-padded at the end before restoring negative frequencies by conjugate symmetry. The DC component and the Nyquist bin for even lengths should be real. For a full complex spectrum, use [`ifft`](torch-fft-ifft.en.md).

## Example preserving an odd sample count

Two three-point signals produce two bins each. The default inverse returns only two samples per row. Specifying length three restores both rows.

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([[0., 2., 1.], [3., -1., 4.]], device="cpu")
bins = torch.fft.rfft(x, norm="ortho")
short = torch.fft.irfft(bins, norm="ortho")
back = torch.fft.irfft(bins, n=3, norm="ortho")
assert tuple(short.shape) == (2, 2) and tuple(back.shape) == (2, 3)
assert back.sync().location() == "cpu" and back.dtype == torch.float32
np.testing.assert_allclose(back.numpy(), x.numpy(), atol=1e-5)
print(tuple(short.shape), tuple(back.shape))
```

```text
(2, 2) (2, 3)
```
