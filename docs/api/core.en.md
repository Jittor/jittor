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

Detailed reference: [jittor.array](reference/array.en.md) · [jittor.grad](reference/grad.en.md) · [jittor.no_grad](reference/no-grad.en.md) · [jittor.enable_grad](reference/enable-grad.en.md) · [jittor.Module](reference/module.en.md) · [jittor.argmax](reference/argmax.en.md) · [jittor.reshape](reference/reshape.en.md) · [jittor.transpose](reference/transpose.en.md) · [jittor.stack](reference/stack.en.md) · [jittor.concat](reference/concat.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/array.en
reference/grad.en
reference/no-grad.en
reference/enable-grad.en
reference/module.en
reference/argmax.en
reference/reshape.en
reference/transpose.en
reference/stack.en
reference/concat.en
```
-->

:::{autopublicmodule} jittor
:::
