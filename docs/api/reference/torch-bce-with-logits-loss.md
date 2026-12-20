# torch.nn.BCEWithLogitsLoss

`class torch.nn.BCEWithLogitsLoss(weight=None, pos_weight=None, size_average=True, reduction=None)`

<!-- implementation -->

对每个二元标签独立计算交叉熵，适合二分类和多标签分类。输入直接用模型的原始分数（logits），内部已合并 sigmoid 与二元交叉熵。若每个位置只选一个互斥类别，可用 [`CrossEntropyLoss`](torch-cross-entropy-loss.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | Tensor 或 None | `None` | 乘在完整逐元素损失上的权重，可以广播到输入形状。形状 `(N, C)` 的输入可用 `(N, 1)` 按样本加权。 |
| `pos_weight` | Tensor 或 None | `None` | 只缩放正标签项，默认系数为 1。对 `(N, C)` 输入用 `(C,)` 指定每类权重。对 `(N, C, H, W)` 输入可用 `(C, 1, 1)`。 |
| `size_average` | bool | `True` | 当 `reduction=None` 时，`True` 求平均，`False` 求和。 |
| `reduction` | str 或 None | `None` | 显式传入 `'none'`、`'sum'` 或 `'mean'` 会覆盖 `size_average`。 |

## 调用与返回值

构造返回损失模块。`criterion(logits, target)` 接受两个同形状浮点张量，返回张量。目标值应在 `[0, 1]`，允许软标签。形状不一致会引发 `ValueError`，例如 `(N,)` 与 `(N, 1)` 不能直接配对。权重建议与输入的类型和设备一致。

记 `p = sigmoid(x)`、目标值为 `y`、两个权重分别为 `w` 和 `a`。每项损失在数学上等于 `-w * (a * y * log(p) + (1-y) * log(1-p))`。未指定的权重按 1 处理。直接传入有限的原始分数可利用内部的稳定计算方式。

- `'none'` 返回与输入同形状的损失，`'sum'` 把所有元素相加，`'mean'` 把总和除以元素总数。因此设为零的权重仍占平均分母的一项。
- 兼容层沿用原生 [`jittor.nn.BCEWithLogitsLoss`](bce-with-logits.md) 的参数顺序，第二个位置是 `pos_weight`，没有 `reduce` 参数。建议用关键字指定权重与归约方式。

## 示例：分别加权正标签和整项损失

三个分数都为零，每个未加权损失都是 `log(2)`。前两项都有两倍的整项权重，只有第一项再乘正标签系数 3。第三项被置零，平均值仍除以 3。

```python
from jittor.compat.shim import activate
activate()
import torch
import math

scores = torch.tensor([0., 0., 0.], device="cpu")
labels = torch.tensor([1., 0., 1.], device="cpu")
w = torch.tensor([2., 2., 0.], device="cpu")
a = torch.tensor([3., 3., 3.], device="cpu")
terms = torch.nn.BCEWithLogitsLoss(weight=w, pos_weight=a, reduction="none")(scores, labels)
assert terms.sync().location() == "cpu" and tuple(terms.shape) == (3,)
for value, factor in zip(terms.tolist(), [6, 2, 0]):
    assert abs(value - factor * math.log(2)) < 1e-5
loss = torch.nn.BCEWithLogitsLoss(weight=w, pos_weight=a)(scores, labels)
assert abs(loss.item() - 8 * math.log(2) / 3) < 1e-5
print(round(loss.item(), 4))
```

```text
1.8484
```
