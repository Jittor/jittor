# jittor.Var

[Contents](index.en.md) · [中文](var.md)

Tensor methods for shape changes, copies and scalar access.

| What you need | Call | Result and constraints |
| --- | --- | --- |
| One number, such as mean loss | `x.item()` | Returns a Python scalar. The tensor must contain exactly one element, even if its shape is `(1, 1)`. |
| A batch of predictions | `x.numpy()` | Returns a NumPy array on the host with the same shape. GPU results must be transferred to the host. |
| A tensor for further computation | `x.sync()` | Executes the work needed for `x` and returns the tensor without converting it to NumPy. |

Reading values may wait for the device. During training, read the loss only when logging metrics. The [debugging example](../guides/debugging.en.md) uses `numpy()` to check every element and `item()` to read their sum.

:::{apilist} jittor.Var
:::
