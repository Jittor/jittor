# torch.optim.Adam

`class torch.optim.Adam(params, lr=0.001, *args, **kwargs)`

<!-- implementation -->

根据梯度和梯度平方的指数移动平均，为每个参数元素调整更新幅度。若设置了权重衰减，默认会把 L2 惩罚项加到梯度中。要让权重衰减独立于梯度统计量，可用 [`AdamW`](torch-adamw.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | Tensor 或参数组字典的可迭代对象 | 必填 | 传入 `model.parameters()`、`[p]` 或非空参数组列表。每组用 `"params"` 列出参数，可覆盖学习率和权重衰减等设置。同一参数不能跨组重复。 |
| `lr` | float | `0.001` | 学习率，缩放经过归一化的更新量。 |
| `*args` | 位置参数 | 无 | 在 `lr` 后依次接受 `betas`、`eps` 和 `weight_decay`，最多三个。 |
| `**kwargs` | 关键字参数 | 无 | 可按名称传入上述三个参数及下表中的其他选项。重复指定同一参数会引发 `TypeError`。 |

## 位置参数与关键字选项

前三项可按表中顺序传入，其余选项须使用关键字。与 Jittor 原生优化器相比，此接口把 `betas` 放在 `eps` 前面。

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `betas` | (float, float) | `(0.9, 0.999)` | 分别控制一阶矩和二阶矩保留历史值的比例，建议取值在 `[0, 1)`。 |
| `eps` | float | `1e-8` | 加在偏差校正后的二阶矩平方根上的正数，避免除以零。 |
| `weight_decay` | float | `0` | 默认给梯度加上 `weight_decay * p`，再计算两个矩。 |
| `decoupled_weight_decay` | bool | `False` | 设为 `True` 时，单独将参数乘以 `1 - lr * weight_decay`。仍须指定非零系数才能产生衰减。 |
| `maximize` | bool | `False` | 取目标函数梯度的相反数以最大化目标。FSDP 参数不支持 `True`。 |
| `foreach` | bool 或 None | `None` | 控制多张量更新的选择。若未显式启用融合，设为 `False` 可关闭该路径。 |
| `fused` | bool 或 None | `None` | 请求或禁用融合更新。实际执行取决于后端、数据类型和更新选项。 |
| `amsgrad` | bool | `False` | 不支持 AMSGrad，传 `True` 会引发 `NotImplementedError`。 |
| `capturable` | bool | `False` | 不支持用此选项启用图捕获，传 `True` 会引发 `NotImplementedError`。 |
| `differentiable` | bool | `False` | 不支持对更新过程求导，传 `True` 会引发 `NotImplementedError`。 |

## 返回值与优化器状态

构造返回 `Adam` 优化器。调用 [`backward()`](torch-backward.md) 后，`optimizer.step()` 更新有梯度的可训练参数，保持其形状并返回 `None`。每个参数独立计步，`p.grad is None` 时该参数的步数和矩都保持不变。

对实数参数，设偏差校正后的一阶矩和二阶矩分别为 `m_hat` 和 `v_hat`，则每步减去 `lr * m_hat / (sqrt(v_hat) + eps)`。`optimizer.state[p]` 中的 `exp_avg` 和 `exp_avg_sq` 保存校正前的两个矩，形状与 `p` 相同。[`zero_grad()`](torch-zero-grad.md) 会清除梯度并保留这些统计量。

## 示例：比较不同大小的梯度

最小化两个元素的平方和。初始梯度是 `[2, -6]`。第一步校正后，`m_hat` 等于梯度，`v_hat` 等于梯度的平方。因此两个元素都向零移动约 `0.25`。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([1.0, -3.0], device="cpu", requires_grad=True)
optimizer = torch.optim.Adam([p], lr=0.25)
optimizer.zero_grad()
(p * p).sum().backward()
assert p.grad.tolist() == [2.0, -6.0]
optimizer.step()

assert p.sync().location() == "cpu"
values = p.detach().tolist()
assert abs(values[0] - 0.75) < 1e-6
assert abs(values[1] + 2.75) < 1e-6
print([round(v, 2) for v in values])
```

```text
[0.75, -2.75]
```
