# core.api

[返回目录](index.md) · [English](core.en.md)

创建张量、求导、保存和加载。通常用 jt 作为 jittor 的别名。

这里列出 `jittor` 下可直接调用的对象。另见[张量方法](var.md)和[底层算子](ops.md)。

| 调用 | 参数 | 返回值和用法 |
| --- | --- | --- |
| `jt.array(data, dtype=None)` | `data` 可以是数值、列表、NumPy 数组或已有张量。省略 `dtype` 时自动推断类型。 | 返回一个 `Var`。输入是整数但需要求导时，先指定浮点类型，如 `float32`。 |
| `jt.reshape(x, *shape)` | 目标形状可传元组或多个维度，元素总数必须不变。一个维度可以用 `-1` 自动推断。 | 返回指定形状的张量，元素顺序不变。非连续输入可能需要复制。 |
| `jt.grad(loss, targets, retain_graph=True)` | `loss` 是要求导的输出，`targets` 是一个张量或张量列表。需要再次对同一张图求导时保留计算图。 | 单个目标返回一个梯度张量，列表返回对应顺序的梯度列表。求导不会更新参数。 |

[自动微分示例](../notes/index.md)展示了如何从三个输入值算出损失和梯度。需要更新参数时，参见[优化器](optim.md)。

详细说明：[jittor.array](reference/array.md) · [jittor.grad](reference/grad.md) · [jittor.no_grad](reference/no-grad.md) · [jittor.enable_grad](reference/enable-grad.md) · [jittor.Module](reference/module.md) · [jittor.argmax](reference/argmax.md) · [jittor.reshape](reference/reshape.md) · [jittor.transpose](reference/transpose.md) · [jittor.stack](reference/stack.md) · [jittor.concat](reference/concat.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/array
reference/grad
reference/no-grad
reference/enable-grad
reference/module
reference/argmax
reference/reshape
reference/transpose
reference/stack
reference/concat
```
-->

:::{autopublicmodule} jittor
:::
