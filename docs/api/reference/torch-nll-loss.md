# torch.nn.NLLLoss

`class torch.nn.NLLLoss(*args, **kwargs)`

<!-- implementation -->

从对数概率中选取目标类别对应的值，取负后按类别加权。常接在 `torch.nn.functional.log_softmax` 之后。若模型输出的是原始分数，可直接使用 [`CrossEntropyLoss`](torch-cross-entropy-loss.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次映射到 `weight`、`size_average` 和 `ignore_index`，多余位置参数会被忽略。第二个参数在计算时不受支持，建议只按位置传入权重。 |
| `**kwargs` | 关键字参数 | 无 | 保存选项，调用时转交给原生 [`jittor.nn.nll_loss`](nll-loss.md)。同名的位置参数会覆盖关键字值。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | Tensor 或 None | `None` | 与输入同设备的浮点类别权重，形状为 `(C,)`。默认每类权重为 1。 |
| `ignore_index` | int | `-100` | 忽略这个类别编号，常用于填充标签。用关键字指定。 |
| `reduction` | str | `'mean'` | 用关键字指定。`'none'` 返回逐位置损失，`'sum'` 求和，`'mean'` 求加权平均。 |

兼容层在构造时不检查全部选项。底层函数不接受 `size_average` 或 `reduce`，即使显式传 `None` 也会在调用模块时引发 `TypeError`。请用 `reduction` 控制归约。

## 调用与返回值

构造返回损失模块。`criterion(log_probs, target)` 返回张量。输入可为 `(C,)`、`(N, C)` 或 `(N, C, ...)`。去掉类别轴即为 `target` 和未归约损失的形状。目标用整数编号，建议用 `torch.int64`，除忽略值外都应位于 `[0, C)`。模块不会自动对输入取对数或做归一化。

标签为 `t` 的位置贡献 `-weight[t] * log_probs[t]`，忽略位置为零。求和与平均都返回单值张量。平均的分母为所有有效位置的目标权重之和，默认是有效位置数。若所有位置都被忽略或分母为零，应跳过该批次的平均计算。

## 示例：跳过填充标签

两个有效位置的目标概率是 `1/2` 和 `1/4`，权重是 1 和 2。先将概率取自然对数，平均损失应为 `(log(2) + 2 * log(4)) / 3`。

```python
from jittor.compat.shim import activate
activate()
import torch
import math

prob = torch.tensor([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]], device="cpu")
logp = torch.log(prob)
target = torch.tensor([0, 1, -1], dtype=torch.int64, device="cpu")
weight = torch.tensor([1., 2.], device="cpu")
terms = torch.nn.NLLLoss(weight=weight, ignore_index=-1, reduction="none")(logp, target)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist()[-1] == 0.
loss = torch.nn.NLLLoss(weight=weight, ignore_index=-1)(logp, target)
assert abs(loss.item() - (math.log(2) + 2 * math.log(4)) / 3) < 1e-5
print(round(loss.item(), 4))
```

```text
1.1552
```
