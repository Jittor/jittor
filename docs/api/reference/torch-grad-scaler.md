# torch.amp.GradScaler

`class torch.amp.GradScaler(device='cuda', init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`

<!-- implementation -->

在反向传播前放大损失，减少低精度计算中小梯度下溢的风险。更新参数前再将梯度除以同一倍率。通常在训练循环外创建一个缩放器，让它根据连续多轮的梯度情况调节倍率。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `device` | str 或 torch.device | `'cuda'` | 缩放器使用的设备类型。CPU 训练传 `"cpu"`。该参数不会移动模型或输入。首个位置参数若为数值，兼容层会按旧签名将其解释为初始倍率。 |
| `init_scale` | float | `65536.0` | 初始倍率，建议使用正数。首次缩放张量时按 FP32 表示。 |
| `growth_factor` | float | `2.0` | 连续达到规定轮数后乘上的放大因子。启用时必须大于 1。 |
| `backoff_factor` | float | `0.5` | 遇到非有限梯度后乘上的缩小因子。建议取 0 到 1 之间的正数，启用时检查其小于 1。 |
| `growth_interval` | int | `2000` | 放大倍率前，梯度需连续保持有限值的更新轮数。使用正整数。 |
| `enabled` | bool | `True` | 关闭时 `scale` 原样返回输入，`step` 直接调用优化器，`get_scale()` 返回 `1.0`。 |

## 返回值与调用顺序

构造返回缩放器。前向精度由 [`torch.amp.autocast`](torch-autocast.md) 单独控制。

1. 用 `scaler.scale(loss).backward()` 累积放大后的梯度。零维 FP16 或 BF16 损失会先转成 FP32。累积多个小批次时保持倍率不变。
2. 如需裁剪或检查真实梯度，累积结束后先调用一次 `scaler.unscale_(optimizer)`。省略时由 `scaler.step(optimizer)` 自动还原。当前实现拒绝还原 FP16 梯度，建议保留 FP32 参数。
3. 对每个优化器调用一次 `scaler.step(optimizer)`。发现 NaN 或无穷大时跳过该优化器的更新。检查按优化器进行，普通缩放器不跨进程同步溢出状态。
4. 所有优化器处理完毕后调用一次 `scaler.update()`。任何一个优化器发现非有限梯度都会触发倍率回退并清零增长计数。即使跳过更新，也要在下一轮累积前自行清空梯度。

## 示例：核对一次 SGD 更新

参数初值为 2，平方损失的梯度为 4。放大 8 倍后得到 32，优化器使用还原后的梯度，以 0.25 的学习率把参数更新到 1。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32, device="cpu"))
opt = torch.optim.SGD([p], lr=0.25)
scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=1)
opt.zero_grad()
loss = (p * p).sum()
scaler.scale(loss).backward()
assert p.grad.item() == 32.0
scaler.unscale_(opt)
assert p.grad.item() == 4.0
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert scaler.get_scale() == 16.0
```
