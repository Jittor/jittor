# torch.fft.fft

`torch.fft.fft(*args, **kwargs)`

<!-- implementation -->

Compute the discrete Fourier transform along one axis and keep the complete spectrum, including positive and negative frequencies. For real signals with only nonnegative frequencies of interest, use [`rfft`](torch-fft-rfft.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `n`, `dim` and `norm` in order. |
| `**kwargs` | Keyword arguments | None supplied | The names below are forwarded to [`jittor.fft.fft`](fft-fft.en.md). Passing `out` raises `TypeError`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real or complex signal. Each row of a `(B, T)` tensor can represent one signal. |
| `n` | int or None | `None` | Transform length N. Defaults to the size of the selected axis. Keep the first N entries for a shorter length or append zeros for a longer one. Specify a positive integer. |
| `dim` | int | `-1` | Transform axis, defaulting to the last one. Sequences along this axis are processed independently. |
| `norm` | str or None | `None` | `None` or `"backward"` leaves values unscaled, `"forward"` divides by N, and `"ortho"` divides by `sqrt(N)`. |

## Returns, bin order and memory use

Returns a complex tensor with length N along the transform axis. Other dimensions stay unchanged. Inputs of dtype `float32` or `complex64` yield `complex64`. Inputs of dtype `float64` or `complex128` yield `complex128`. CPU `float16` and all `bfloat16` inputs are rejected. CUDA `float16` would require PyTorch `complex32`, which Jittor does not provide and therefore raises `NotImplementedError`. Read the components through `.real` and `.imag`.

Bin zero is the DC component. By default it equals the sum of the N samples after resizing. For length four the frequency indices are `[0, 1, -2, -1]`. Use [`fftshift`](torch-fft-fftshift.en.md) to center a display. To reconstruct the signal, pass the original spectrum to [`ifft`](torch-fft-ifft.en.md) with the same `norm`. `norm` accepts only `None`, `"backward"`, `"forward"`, or `"ortho"`. Other values raise `RuntimeError`.

The CPU implementation uses sine and cosine matrices with an entry count proportional to N squared. Account for this memory use with long sequences.

## Example showing phase from the second sample

Pad a two-sample signal to four points. With `norm="ortho"`, each coefficient is divided by two, giving `[1, -i, -1, i]`.

```python
from jittor.compat.shim import activate
activate()
import torch
import numpy as np

x = torch.tensor([0., 2.], dtype=torch.float32, device="cpu")
y = torch.fft.fft(input=x, n=4, norm="ortho")
assert y.sync().location() == "cpu" and tuple(y.shape) == (4,)
assert y.dtype == torch.complex64
np.testing.assert_allclose(y.real.numpy(), [1, 0, -1, 0], atol=1e-5)
np.testing.assert_allclose(y.imag.numpy(), [0, -1, 0, 1], atol=1e-5)
print(tuple(y.shape))
```

```text
(4,)
```
