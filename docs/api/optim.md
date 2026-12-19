# jittor.optim

[返回目录](index.md) · [English](optim.en.md)

更新参数、清空梯度和调整学习率。

[快速开始](../getting-started/quickstart.md)用 `SGD` 训练线性模型。构造优化器时，`params` 接收模型参数，`lr` 指定学习率。下面的原生调用直接改变参数或梯度，返回值都是 `None`。

| 目的 | 调用 | 对梯度和参数的影响 |
| --- | --- | --- |
| 每批更新一次 | `optimizer.step(loss)` | 对本批损失求导，更新参数，然后清空梯度。 |
| 累积多批梯度 | `optimizer.backward(loss)` | 每批调用一次，将梯度加到已有梯度上，暂不更新参数。 |
| 使用已累积的梯度 | `optimizer.step()` | 更新参数并清空梯度。此时不要再传同一个损失，以免重复求导。 |
| 放弃未使用的梯度 | `optimizer.zero_grad()` | 只清空梯度，参数保持不变。 |

原生训练由优化器执行反向传播。只有[使用 Torch 兼容接口训练](../compatibility/torch.md)时才在损失张量上调用 `loss.backward()`。

- 优化器：[SGD](reference/sgd.md) · [Adam](reference/adam.md) · [AdamW](reference/adamw.md)
- 计算与更新：[backward](reference/optimizer-backward.md) · [clip_grad_norm](reference/optimizer-clip-grad-norm.md) · [step](reference/optimizer-step.md) · [zero_grad](reference/optimizer-zero-grad.md)
- 训练状态：[state_dict](reference/optimizer-state-dict.md) · [load_state_dict](reference/optimizer-load-state-dict.md)
- 学习率：[StepLR](reference/step-lr.md) · [MultiStepLR](reference/multi-step-lr.md) · [ExponentialLR](reference/exponential-lr.md) · [CosineAnnealingLR](reference/cosine-annealing-lr.md) · [LambdaLR](reference/lambda-lr.md)

[累积与裁剪梯度](../tutorials/gradient_accumulation.md) · [恢复学习率调度](../tutorials/schedule_resume.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/sgd
reference/adam
reference/adamw
reference/optimizer-backward
reference/optimizer-clip-grad-norm
reference/optimizer-step
reference/optimizer-zero-grad
reference/optimizer-state-dict
reference/optimizer-load-state-dict
reference/step-lr
reference/multi-step-lr
reference/exponential-lr
reference/cosine-annealing-lr
reference/lambda-lr
```
-->

:::{autopublicmodule} jittor.optim
:::

## jittor.optim.Optimizer

:::{apilist} jittor.optim.Optimizer
:::

## jittor.lr_scheduler

:::{autopublicmodule} jittor.lr_scheduler
:::
