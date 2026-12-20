# torch.fft.fftshift

`torch.fft.fftshift(*args, **kwargs)`

<!-- implementation -->

Move the zero frequency of a full spectrum to the middle of the selected axes, placing negative frequencies first. When plotting [`fft`](torch-fft-fft.en.md) output, apply the same rearrangement to the frequency coordinates and coefficients.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input` followed by an optional `dim`. |
| `**kwargs` | Keyword arguments | None supplied | Pass the names below to [`jittor.fft.fftshift`](fft-fftshift.en.md) through the compatibility layer. The function does not accept `out`, `n` or `norm`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Frequency coordinates, a real tensor or a complex spectrum. |
| `dim` | int, tuple of ints or None | `None` | Axes to shift. Defaults to all axes. For a batch of two-dimensional spectra of shape `(B, H, W)`, use `(-2, -1)` to preserve batch order. |

## Returns and shift rules

Returns a tensor with the input shape and dtype. Each selected axis rolls independently to the right by `axis_length // 2` positions. The operation preserves the values and performs no Fourier transform or scaling.

| Length | Original frequency indices | Shifted indices |
|---|---|---|
| 4 | `[0, 1, -2, -1]` | `[-2, -1, 0, 1]` |
| 5 | `[0, 1, 2, -2, -1]` | `[-2, -1, 0, 1, 2]` |

For even lengths, index zero holds the Nyquist bin after shifting. For odd lengths, applying `fftshift` twice leaves the bins out of order. Call `torch.fft.ifftshift` with the same `dim` before [`ifft`](torch-fft-ifft.en.md). Rearranging a one-sided [`rfft`](torch-fft-rfft.en.md) spectrum cannot supply its missing negative frequencies.

## Example shifting both coordinates and coefficients

A four-point alternating signal concentrates its energy in the Nyquist bin. With a sample spacing of one, its shifted coordinate is `-0.5` at the first coefficient.

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([1., -1., 1., -1.], device="cpu")
freq = torch.fft.fftfreq(4, device="cpu")
centered = torch.fft.fftshift(torch.fft.fft(x), dim=-1)
axis = torch.fft.fftshift(freq, dim=-1)
assert centered.sync().location() == "cpu" and tuple(centered.shape) == (4,)
assert axis.tolist() == [-0.5, -0.25, 0., 0.25]
np.testing.assert_allclose(centered.real.numpy(), [4., 0., 0., 0.], atol=1e-5)
np.testing.assert_allclose(centered.imag.numpy(), 0., atol=1e-5)
print(axis.tolist())
```

```text
[-0.5, -0.25, 0.0, 0.25]
```
