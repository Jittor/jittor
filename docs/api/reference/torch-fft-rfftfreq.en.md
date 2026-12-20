# torch.fft.rfftfreq

`torch.fft.rfftfreq(*args, **kwargs)`

<!-- implementation -->

Generate a frequency coordinate for each output bin from [`rfft`](torch-fft-rfft.en.md). Only the transform length and sample spacing are needed. Spacing in seconds gives frequencies in hertz.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Accepts transform length `n` followed by sample spacing `d`. |
| `**kwargs` | Keyword arguments | None supplied | Accepts the names below. The compatibility layer handles `device` and forwards the remaining options to [`jittor.fft.rfftfreq`](fft-rfftfreq.en.md). Unknown keywords raise `TypeError`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `n` | int | Required | Positive sample count of the forward transform. Use its length after any padding or trimming. |
| `d` | float | `1.0` | Spacing between consecutive samples, usually positive. For a sampling rate of `fs`, pass `1/fs`. |
| `out` | Tensor or None | `None` | Keyword only. Output buffers are unsupported. Supplying a tensor raises `NotImplementedError` by default. |
| `dtype` | torch.dtype or None | `None` | Keyword only. Defaults to `torch.float32`. Accepts `torch.float16`, `torch.float32` or `torch.float64`. |
| `device` | str, torch.device or None | `None` | Keyword only. The compatibility layer uses this to select the device context for construction. Omit to follow the frontend defaults. |
| `requires_grad` | bool | `False` | Keyword only. Enable gradients on the result with `True`. NumPy generates the coordinates, so the result has no gradient path to the Python argument `d`. |

## Returns and bin spacing

Returns a one-dimensional real tensor of length `n//2 + 1`. Bin `k` has frequency `k/(n*d)`, independent of forward transform normalization. Given positive spacing, even lengths include the positive Nyquist frequency `1/(2*d)`. Odd lengths end below it.

## Example labeling a zero-padded signal

Take four samples at 12 samples per second and pad to six points. The frequency spacing is 2 Hz. Pass six to generate the coordinates for the four one-sided bins.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., 0., -1., 0.], device="cpu")
bins = torch.fft.rfft(x, n=6)
hz = torch.fft.rfftfreq(6, d=1/12, dtype=torch.float64, device="cpu")
assert hz.sync().location() == "cpu" and hz.dtype == torch.float64
assert tuple(hz.shape) == tuple(bins.shape) == (4,)
assert hz.tolist() == [0., 2., 4., 6.]
print(hz.tolist())
```

```text
[0.0, 2.0, 4.0, 6.0]
```
