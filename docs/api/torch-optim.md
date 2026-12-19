# torch.optim

[返回目录](index.md) · [English](torch-optim.en.md)

优化器和学习率调度。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

| 接口 | 参数与返回值 |
| --- | --- |
| `SGD(params, lr=0.001, momentum=0)` | 返回优化器。`params` 通常来自 `model.parameters()`，`lr` 控制更新步长，`momentum` 控制保留多少历史更新方向。 |
| `optimizer.zero_grad(set_to_none=True)` | 默认把梯度设为 `None`。传入 `False` 会把已有梯度清零。 |
| `lr_scheduler.StepLR(optimizer, step_size, gamma=0.1)` | 返回调度器。若每轮训练结束后调用一次 `scheduler.step()`，每过 `step_size` 轮，各参数组的学习率乘以 `gamma`。用 `scheduler.get_last_lr()` 读取各组学习率列表。 |

原生 `optimizer.step(loss)` 可以同时求导和更新。兼容接口的常规顺序为清除旧梯度、调用 `loss.backward()`、调用 `optimizer.step()`。最后一步使用已累积的梯度更新参数，无需再传损失。

- 优化器：[SGD](reference/torch-sgd.md) · [Adam](reference/torch-adam.md) · [AdamW](reference/torch-adamw.md)
- 训练循环：[zero_grad](reference/torch-zero-grad.md) · [StepLR](reference/torch-step-lr.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-sgd
reference/torch-adam
reference/torch-adamw
reference/torch-zero-grad
reference/torch-step-lr
```
-->

:::{apilist} torch.optim
:::

## torch.optim.Optimizer

:::{apilist} torch.optim.Optimizer
:::

## torch.optim.lr_scheduler

:::{apilist} torch.optim.lr_scheduler
:::
