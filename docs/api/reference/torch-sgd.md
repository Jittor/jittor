# torch.optim.SGD

`class torch.optim.SGD(params, lr=0.001, momentum=0, dampening=0, weight_decay=0, nesterov=False, **kwargs)`

<!-- implementation -->

根据参数的梯度执行随机梯度下降。默认每步从参数中减去 `lr * grad`。启用动量后，过去的梯度也会影响当前步。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | Tensor 或参数组字典的可迭代对象 | 必填 | 传入 `model.parameters()`、`[p]` 或非空参数组列表。各组通过 `"params"` 指定参数，可单独设置 `"lr"` 等选项。同一参数不能跨组重复。 |
| `lr` | float | `0.001` | 学习率，控制沿更新方向移动的距离。 |
| `momentum` | float | `0` | 保留上一步动量的比例。为零时直接使用当前梯度。 |
| `dampening` | float | `0` | 从第二次动量更新起，将新梯度的贡献乘以 `1 - dampening`。未启用动量时无效。 |
| `weight_decay` | float | `0` | L2 惩罚系数。在计算动量前，给梯度加上 `weight_decay * p`。 |
| `nesterov` | bool | `False` | 启用 Nesterov 动量。建议搭配正的 `momentum` 和零 `dampening`。动量为零时无效。 |
| `**kwargs` | 关键字参数 | 无 | 仅支持下列额外选项。 |

## 额外关键字选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `maximize` | bool | `False` | 最大化目标函数。先取梯度的相反数，再加入权重衰减。 |
| `foreach` | bool 或 None | `None` | 控制多张量更新的选择。设为 `False` 且未显式启用融合时，逐个参数更新。 |
| `fused` | bool 或 None | `None` | 请求或禁用融合更新。实际使用取决于后端、数据类型和更新选项。和 `foreach` 同时设为 `True` 会引发 `RuntimeError`。 |

兼容层不接受 `differentiable` 关键字，即使传入 `False` 也会引发 `TypeError`。

## 返回值与更新规则

构造返回 `SGD` 优化器。调用 [`backward()`](torch-backward.md) 后，`optimizer.step()` 更新有梯度的可训练参数，保持其形状并返回 `None`。梯度会保留到显式调用 [`zero_grad()`](torch-zero-grad.md)。

用 `g` 表示处理过方向和权重衰减的梯度。启用动量时，每个参数第一次收到梯度时以 `v = g` 初始化动量。此后使用 `v = momentum * v + (1 - dampening) * g`。普通动量的更新方向是 `v`，Nesterov 的更新方向是 `g + momentum * v`。

## 示例：用两次更新观察动量

对 `p²` 最小化，初值为 2。第一步梯度为 4，更新后 `p = 1`。第二步梯度降至 2，动量仍为 `0.5 * 4 + 2 = 4`，因此第二步又减去 1。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.25, momentum=0.5)
values = []
for _ in range(2):
    optimizer.zero_grad()
    (p * p).sum().backward()
    optimizer.step()
    assert p.sync().location() == "cpu"
    values.append(p.item())

assert values == [1.0, 0.0]
print(values)
```

```text
[1.0, 0.0]
```
