# torch.optim.lr_scheduler.StepLR

`class torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1, verbose=False)`

<!-- implementation -->

每隔 `step_size` 次调度，将优化器各参数组的当前学习率乘以 `gamma`。常见用法是在每轮训练完成后调用一次 `scheduler.step()`。如果每个批次都调用，间隔就按批次数计算。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | torch.optim.Optimizer | 必填 | 被调度的优化器。调度器会直接更新各参数组的 `"lr"`。 |
| `step_size` | int | 必填 | 两次学习率变化之间的调度次数。请使用正整数，`0` 会在计算间隔时引发除零错误。 |
| `gamma` | float | `0.1` | 每次调整的乘数。设为 `0.5` 时学习率减半。 |
| `last_epoch` | int | `-1` | 初始化前的调度计数。使用非负值恢复时，每组必须已有 `"initial_lr"`，否则引发 `KeyError`。构造时计数会自动增加一次。 |
| `verbose` | bool | `False` | 兼容层保存此选项，设为 `True` 也不会打印学习率。 |

## 返回值与计数方式

构造返回 `StepLR` 调度器。默认构造完成后 `last_epoch` 为 `0`，学习率保持初值。每轮先用当前学习率执行 `optimizer.step()`，再调用 `scheduler.step()` 为下一轮设置学习率。该方法返回 `None`。用 `scheduler.get_last_lr()` 读取最近设置的学习率列表，顺序与 `optimizer.param_groups` 一致。

- `scheduler.step()` 将计数加一。新计数为 `step_size` 的正整数倍时，将各组当前学习率乘以 `gamma`。手动调整过的学习率也会参与后续调度。
- `scheduler.step(epoch)` 直接指定计数，按每组的 `initial_lr * gamma ** (epoch // step_size)` 重新计算，忽略当前学习率的临时调整。
- `scheduler.state_dict()` 不包含优化器，`scheduler.load_state_dict()` 也不会改写优化器中的学习率。恢复训练时请一并保存和恢复优化器状态。

## 示例：每两轮将学习率减半

用 [`SGD`](torch-sgd.md) 最小化 `p.sum()`。梯度恒为 1，因此可以通过最终参数值核对每一轮实际使用的学习率。第四轮结束后，调度器给出第五轮将使用的学习率。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([1.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.25)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
assert scheduler.last_epoch == 0
rates = []
for _ in range(4):
    rates.append(optimizer.param_groups[0]["lr"])
    optimizer.zero_grad()
    p.sum().backward()
    optimizer.step()
    scheduler.step()

assert p.sync().location() == "cpu"
assert rates == [0.25, 0.25, 0.125, 0.125]
assert p.item() == 0.25
assert scheduler.get_last_lr() == [0.0625]
print(rates)
print(scheduler.get_last_lr())
```

```text
[0.25, 0.25, 0.125, 0.125]
[0.0625]
```
