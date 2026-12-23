# core.api

[Contents](index.en.md) · [中文](core.md)

Create tensors, differentiate, save and load. The usual alias for jittor is jt.

These names are available on `jittor`. See also [tensor methods](var.en.md) and [operators](ops.en.md).

| Call | Arguments | Result and usage |
| --- | --- | --- |
| `jt.array(data, dtype=None)` | Pass a number, list, NumPy array or existing tensor as `data`. The `dtype` is inferred when omitted. | Returns a `Var`. For integer data that you want to differentiate, request a floating type such as `float32`. |
| `jt.reshape(x, *shape)` | Pass a tuple or individual dimensions with the same total element count. Use `-1` to infer one dimension. | Returns a tensor with the requested shape and the same element order. Noncontiguous input may require a copy. |
| `jt.grad(loss, targets, retain_graph=True)` | Differentiate the output `loss` with respect to `targets`, a tensor or list of tensors. Keep the graph to differentiate through it again. | Returns one gradient tensor for a single target or a list in target order. This does not update parameters. |

The [autodiff example](../notes/index.en.md) computes a loss and gradients from three input values. To update parameters, see [optimizers](optim.en.md).

## Parameters and examples

Use `arange` to specify the step and exclude the stop value. Use `linspace` for an exact number of points spanning both ends of an interval.

Try [fitting a line](../tutorials/least_squares.en.md) with a matrix and [filtering a signal](../tutorials/spectral_filtering.en.md) with the frequency axis.

See how [vector search](../tutorials/vector_search.en.md) combines matrix multiplication, top-k selection and indexed reads using the native API.

| Task | API |
|---|---|
| Create a tensor from data | [`array`](reference/array.en.md) |
| Fill a given shape | [`zeros`](reference/zeros.en.md) · [`ones`](reference/ones.en.md) · [`full`](reference/full.en.md) |
| Use an existing shape | [`zeros_like`](reference/zeros-like.en.md) · [`ones_like`](reference/ones-like.en.md) · [`full_like`](reference/full-like.en.md) |
| Choose a step or a sample count | [`arange`](reference/arange.en.md) · [`linspace`](reference/linspace.en.md) |
| Change the shape or axis order | [`reshape`](reference/reshape.en.md) · [`transpose`](reference/transpose.en.md) |
| Combine tensors | [`stack`](reference/stack.en.md) · [`concat`](reference/concat.en.md) |
| Locate a maximum | [`argmax`](reference/argmax.en.md) |
| Compute or control gradients | [`grad`](reference/grad.en.md) · [`no_grad`](reference/no-grad.en.md) · [`enable_grad`](reference/enable-grad.en.md) |
| Define a model | [`Module`](reference/module.en.md) |
| Matrix multiplication and tensor contraction | [`matmul`](reference/matmul.en.md) · [`bmm`](reference/bmm.en.md) · [`einsum`](reference/einsum.en.md) |
| Split along an axis | [`split`](reference/split.en.md) · [`chunk`](reference/chunk.en.md) |
| Repeat or expand an axis | [`expand`](reference/expand.en.md) · [`repeat`](reference/repeat.en.md) · [`repeat_interleave`](reference/repeat-interleave.en.md) |
| Find the highest or lowest scores | [`topk`](reference/topk.en.md) |
| Select entries or entire rows | [`index_select`](reference/index-select.en.md) · [`gather`](reference/gather.en.md) |
| Select or fill by condition | [`where`](reference/where.en.md) · [`masked_fill`](reference/masked-fill.en.md) |
| Sum, product and mean | [`sum`](reference/sum.en.md) · [`prod`](reference/prod.en.md) · [`mean`](reference/mean.en.md) |
| Extrema and indices | [`min`](reference/min.en.md) · [`max`](reference/max.en.md) · [`argmin`](reference/argmin.en.md) |
| Compare over multiple axes | [`amin`](reference/amin.en.md) · [`amax`](reference/amax.en.md) |
| Variance and standard deviation | [`var`](reference/var.en.md) · [`std`](reference/std.en.md) |
| Conditions and counts | [`all`](reference/all.en.md) · [`any`](reference/any.en.md) · [`count_nonzero`](reference/count-nonzero.en.md) |
| Log of a sum of exponentials | [`logsumexp`](reference/logsumexp.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/array.en
reference/zeros.en
reference/ones.en
reference/full.en
reference/zeros-like.en
reference/ones-like.en
reference/full-like.en
reference/arange.en
reference/linspace.en
reference/reshape.en
reference/transpose.en
reference/stack.en
reference/concat.en
reference/argmax.en
reference/grad.en
reference/no-grad.en
reference/enable-grad.en
reference/module.en
reference/matmul.en
reference/bmm.en
reference/einsum.en
reference/split.en
reference/chunk.en
reference/expand.en
reference/repeat.en
reference/repeat-interleave.en
reference/topk.en
reference/index-select.en
reference/gather.en
reference/where.en
reference/masked-fill.en
reference/sum.en
reference/prod.en
reference/mean.en
reference/min.en
reference/max.en
reference/argmin.en
reference/amin.en
reference/amax.en
reference/var.en
reference/std.en
reference/all.en
reference/any.en
reference/count-nonzero.en
reference/logsumexp.en
```
-->

Native `jt.Var` supports `weakref.ref` and `weakref.finalize`. Weak references track the Python
wrapper. Other views of the underlying storage can outlive it. Subclasses with `__slots__`
inherit the weak reference slot. When upgrading, remove any explicit `"__weakref__"`
entry from the subclass's `__slots__`.

:::{autopublicmodule} jittor
:::
