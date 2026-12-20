# jittor.fft.rfftfreq

`jittor.fft.rfftfreq(n, d=1.0, *, out=None, dtype=None, device=None, requires_grad=False, **kwargs)`

<!-- implementation -->

Generate a frequency coordinate for each output bin of [rfft](fft-rfft.en.md). With the sample interval in seconds, coordinates are in hertz. For a sampling rate of `fs` Hz, pass `d=1/fs`.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `n` | int | required | Forward transform length. Use the sample count after padding or trimming. Passing the one-sided spectrum length gives the wrong grid. |
| `d` | float | `1.0` | Spacing between consecutive samples, usually positive. |
| `out` | jt.Var or None | `None` | Writing to a supplied buffer is unsupported. A non-None value raises `NotImplementedError` by default. |
| `dtype` | floating dtype or None | `None` | Defaults to `float32`. Also accepts `float16` and `float64`. |
| `device` | device identifier or None | `None` | A supplied device is ignored with a warning. Placement follows the current runtime settings. |
| `requires_grad` | bool | `False` | Calls `start_grad()` on the result when true. |
| `**kwargs` | additional keywords | none | Unknown keywords raise `TypeError`. |

Arguments from `out` onward are keyword-only. The function generates coordinates with NumPy on the host and creates a new real `jt.Var` at the requested precision. Enabling gradients on that tensor does not provide derivatives with respect to the Python argument `d`.

## Return value

Returns a one-dimensional tensor of shape `(n//2 + 1,)`. Entry k equals `k / (n*d)` for k from 0 to `n//2`. With positive d and even n, the last entry is the positive Nyquist frequency `1/(2*d)`. For odd n the last frequency is lower.

## Example

At eight samples per second, lengths 4 and 5 both give three frequency coordinates. Only the first grid reaches 4 Hz.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
even = jt.fft.rfftfreq(4, d=1 / 8)
odd = jt.fft.rfftfreq(5, d=1 / 8, dtype="float64")
assert list(even.shape) == list(odd.shape) == [3]
assert str(even.dtype) == "float32" and str(odd.dtype) == "float64"
np.testing.assert_allclose(even.numpy(), [0, 2, 4])
np.testing.assert_allclose(odd.numpy(), [0, 1.6, 3.2])
print(even.numpy().tolist(), odd.numpy().tolist())
```
