# jittor.Var

[Contents](index.en.md) · [中文](var.md)

Tensor methods for shape changes, copies and scalar access.

| What you need | Call | Result and constraints |
| --- | --- | --- |
| One number, such as mean loss | `x.item()` | Returns a Python scalar. The tensor must contain exactly one element, even if its shape is `(1, 1)`. |
| A batch of predictions | `x.numpy()` | Returns a NumPy array on the host with the same shape. GPU results must be transferred to the host. |
| A tensor for further computation | `x.sync()` | Executes the work needed for `x` and returns the tensor without converting it to NumPy. |

Reading values may wait for the device. During training, read the loss only when logging metrics. The [debugging example](../guides/debugging.en.md) uses `numpy()` to check every element and `item()` to read their sum.

## Parameters and examples

| Task | API |
|---|---|
| Execute and read results | [`sync`](reference/var-sync.en.md) · [`item`](reference/var-item.en.md) · [`numpy`](reference/var-numpy.en.md) |
| Change shape | [`reshape`](reference/var-reshape.en.md) · [`view`](reference/var-view.en.md) · [`flatten`](reference/var-flatten.en.md) |
| Reorder axes | [`transpose`](reference/var-transpose.en.md) · [`permute`](reference/var-permute.en.md) |
| Add or remove singleton axes | [`unsqueeze`](reference/var-unsqueeze.en.md) · [`squeeze`](reference/var-squeeze.en.md) |
| Get contiguous storage | [`contiguous`](reference/var-contiguous.en.md) |
| Manage gradients | [`detach`](reference/var-detach.en.md) · [`stop_grad`](reference/var-stop-grad.en.md) · [`start_grad`](reference/var-start-grad.en.md) |
| Sum, product and mean | [`sum`](reference/var-sum.en.md) · [`mean`](reference/var-mean.en.md) |
| Extrema and indices | [`min`](reference/var-min.en.md) · [`max`](reference/var-max.en.md) · [`argmin`](reference/var-argmin.en.md) · [`argmax`](reference/var-argmax.en.md) |
| Variance and standard deviation | [`var`](reference/var-var.en.md) · [`std`](reference/var-std.en.md) |
| Conditions and counts | [`all`](reference/var-all.en.md) · [`any`](reference/var-any.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/var-sync.en
reference/var-item.en
reference/var-numpy.en
reference/var-reshape.en
reference/var-view.en
reference/var-flatten.en
reference/var-transpose.en
reference/var-permute.en
reference/var-unsqueeze.en
reference/var-squeeze.en
reference/var-contiguous.en
reference/var-detach.en
reference/var-stop-grad.en
reference/var-start-grad.en
reference/var-sum.en
reference/var-mean.en
reference/var-min.en
reference/var-max.en
reference/var-argmin.en
reference/var-argmax.en
reference/var-var.en
reference/var-std.en
reference/var-all.en
reference/var-any.en
```
-->

:::{apilist} jittor.Var
:::
