# torch.optim.AdamW

`class torch.optim.AdamW(params, lr=0.001, *args, **kwargs)`

<!-- implementation -->

用 Adam 的自适应更新训练参数，并单独施加权重衰减。默认先将参数乘以 `1 - lr * weight_decay`，再减去自适应更新量。这样，衰减系数不会直接进入梯度的一阶和二阶矩。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | Tensor 或参数组字典的可迭代对象 | 必填 | 传入 `model.parameters()`、`[p]` 或非空参数组列表。每组用 `"params"` 列出参数，可覆盖学习率和权重衰减等设置。同一参数不能跨组重复。 |
| `lr` | float | `0.001` | 学习率，同时控制参数衰减和自适应更新的幅度。 |
| `*args` | 位置参数 | 无 | 在 `lr` 后依次接受 `betas`、`eps` 和 `weight_decay`，最多三个。 |
| `**kwargs` | 关键字参数 | 无 | 可按名称传入上述三个参数及下表中的其他选项。重复指定同一参数会引发 `TypeError`。 |

## 位置参数与关键字选项

前三项可按表中顺序传入，其余选项须使用关键字。与 Jittor 原生优化器相比，此接口把 `betas` 放在 `eps` 前面。

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `betas` | (float, float) | `(0.9, 0.999)` | 分别控制一阶矩和二阶矩保留历史值的比例，建议取值在 `[0, 1)`。 |
| `eps` | float | `1e-8` | 加在偏差校正后的二阶矩平方根上的正数，避免除以零。 |
| `weight_decay` | float | `0.01` | 独立衰减的系数。设为 `0` 可关闭衰减。 |
| `decoupled_weight_decay` | bool | `True` | 设为 `False` 时，按 [`Adam`](torch-adam.md) 的方式将权重衰减加入梯度。 |
| `maximize` | bool | `False` | 取目标函数梯度的相反数以最大化目标。FSDP 参数不支持 `True`。 |
| `foreach` | bool 或 None | `None` | 控制多张量更新的选择。若未显式启用融合，设为 `False` 可关闭该路径。 |
| `fused` | bool 或 None | `None` | 请求或禁用融合更新。实际执行取决于后端、数据类型和更新选项。 |
| `amsgrad` | bool | `False` | 不支持 AMSGrad，传 `True` 会引发 `NotImplementedError`。 |
| `capturable` | bool | `False` | 不支持用此选项启用图捕获，传 `True` 会引发 `NotImplementedError`。 |
| `differentiable` | bool | `False` | 不支持对更新过程求导，传 `True` 会引发 `NotImplementedError`。 |

## 返回值与优化器状态

构造返回 `AdamW` 优化器。调用 [`backward()`](torch-backward.md) 后，`optimizer.step()` 更新有梯度的可训练参数，保持其形状并返回 `None`。每个参数独立计步，`p.grad is None` 时跳过该参数的衰减和更新。

同一模型的权重和偏置可使用不同的衰减系数。例如，`[{"params": [weight]}, {"params": [bias], "weight_decay": 0.0}]` 让权重沿用默认衰减，偏置只做自适应更新。

## 示例：区分零梯度和缺失梯度

第一次更新时，`p` 收到全零梯度，两个矩也为零，因此只发生衰减。`q` 未参与损失计算，梯度为 `None`，数值不变。这里将衰减系数设为 `0.5`，方便观察变化。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
q = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.AdamW([p, q], lr=0.25, weight_decay=0.5)
optimizer.zero_grad()
(p * 0).sum().backward()
assert p.grad.item() == 0.0 and q.grad is None
optimizer.step()

assert p.sync().location() == "cpu"
assert p.item() == 1.75 and q.item() == 2.0
print(p.item(), q.item())
```

```text
1.75 2.0
```
