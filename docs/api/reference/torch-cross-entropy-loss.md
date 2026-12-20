# torch.nn.CrossEntropyLoss

`class torch.nn.CrossEntropyLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)`

<!-- implementation -->

衡量模型预测与目标类别分布的差异，适用于每个位置从 `C` 个互斥类别中选一个的任务。直接传入模型的原始分数（logits），模块在内部计算对数概率。若已得到对数概率和整数标签，可用 [`NLLLoss`](torch-nll-loss.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | Tensor 或 None | `None` | 形状 `(C,)` 的浮点类别权重，建议与输入同类型、同设备。默认为等权。模块把权重注册为缓冲区。 |
| `size_average` | bool 或 None | `None` | 旧式选项。启用归约时，`False` 表示求和，`True` 表示取平均。 |
| `ignore_index` | int | `-100` | 忽略等于此值的整数标签，常用于填充位置。概率目标不能指定非负忽略值。 |
| `reduce` | bool 或 None | `None` | 旧式选项。`False` 保留逐位置损失。只要任一旧式选项不为 `None`，两者就会覆盖 `reduction`，缺省项按 `True` 处理。 |
| `reduction` | str | `'mean'` | `'none'` 保留每个位置，`'sum'` 求和，`'mean'` 按目标类型选择分母。 |
| `label_smoothing` | float | `0.0` | 取值建议在 `[0, 1]`。设为 `s` 时，把目标分布 `q` 替换成 `(1-s)*q + s/C`，整数标签先按独热分布理解。 |

## 调用与返回值

构造返回损失模块。调用 `criterion(input, target)` 返回张量。`input` 形状可以是 `(C,)`、`(N, C)` 或 `(N, C, ...)`。批量输入的类别轴为第 1 轴，序列分数若按 `(N, T, C)` 存储，先用 `transpose(1, 2)` 调整。

| 目标 | 形状与取值 | 平均损失的分母 |
|---|---|---|
| 整数类别 | 去掉类别轴，使用 `torch.int64`。除忽略值外应在 `[0, C)`。 | 未忽略位置的目标类别权重之和，未指定权重时为有效位置数。标签平滑不改变此分母。 |
| 浮点概率 | 与输入同形状。每个位置的各项应非负且总和为 1，由调用者保证。 | 位置总数，即使设置了类别权重也一样。 |

每个位置的损失为 `-sum_c(weight[c] * q[c] * log_softmax(input)[c])`，忽略位置为零。`'none'` 返回去掉类别轴的形状，`'sum'` 和 `'mean'` 返回单值张量。全部标签都被忽略或有效权重之和为零时，平均损失可能为 `NaN`。与原生 [`jittor.nn.CrossEntropyLoss`](cross-entropy-loss.md) 相比，兼容层额外处理概率目标和标签平滑。

## 示例：相同类别的两种表示

两个位置的类别概率都是各一半。权重为 1 和 3 时，整数标签的平均分母是 4，浮点独热目标的分母是 2。示例还在整数标签末尾添加了一个填充位置。

```python
from jittor.compat.shim import activate
activate()
import torch
import math

scores = torch.tensor([[0., 0.], [0., 0.], [1., 2.]], device="cpu")
labels = torch.tensor([0, 1, -100], dtype=torch.int64, device="cpu")
probs = torch.tensor([[1., 0.], [0., 1.]], device="cpu")
weights = torch.tensor([1., 3.], device="cpu")
terms = torch.nn.CrossEntropyLoss(weight=weights, reduction="none")(scores, labels)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
assert terms.tolist()[-1] == 0.
criterion = torch.nn.CrossEntropyLoss(weight=weights)
hard = criterion(scores, labels).item()
soft = criterion(scores[:2], probs).item()
assert abs(hard - math.log(2)) < 1e-5
assert abs(soft - 2 * math.log(2)) < 1e-5
print(round(hard, 4), round(soft, 4))
```

```text
0.6931 1.3863
```
