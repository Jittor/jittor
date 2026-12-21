# jittor.lr_scheduler.StepLR

`class jittor.lr_scheduler.StepLR(optimizer, step_size, gamma=0.1, last_epoch=-1)`

<!-- implementation -->

每隔固定轮数将各参数组的当前学习率乘以 `gamma`。如果每轮包含多个批次，先完成这一轮的所有 [SGD](sgd.md) 更新，再调用一次 `sched.step()`。新学习率从下一次优化器更新起生效。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | 必填 | 要调整学习率的优化器。 |
| `step_size` | int | 必填 | 以调度器调用次数计的间隔。请用正整数，零会在取模时引发 `ZeroDivisionError`。 |
| `gamma` | float | `0.1` | 每次调整的倍率。例如 `0.5` 将学习率减半。 |
| `last_epoch` | int | `-1` | 固定偏移量。负值使第一次调用跳过衰减，非负值参与下文的整除判断。 |

## 返回值与计数规则

构造返回 `StepLR` 实例，初始 `cur_epoch = 0`，不调用 `step()`。第 `n` 次调用从 `n = 1` 开始计数。

- `last_epoch < 0` 时，在 `n > 1` 且 `n` 能被 `step_size` 整除时衰减。即使 `step_size=1`，首次也保持原值。
- `last_epoch >= 0` 时，只要 `n + last_epoch` 能被 `step_size` 整除就衰减。没有补算以前的衰减。要从第一次调用起每次都衰减，可设 `step_size=1, last_epoch=0`。

`sched.get_lr()` 按组返回下一次调用将写入的学习率列表，不改变计数。`sched.step()` 写回这些值，再将 `cur_epoch` 加一，返回 `None`。各组有 `"lr"` 时更新组内值，其他组共享 `opt.lr`，共享值只缩放一次。手动调整和后来添加的组也会参与下一次计算。

## 示例：在第二轮结束后减半

两个参数的梯度均为 1。前两轮使用初始学习率，第三轮使用减半后的值。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD([{"params": [w]}, {"params": [b], "lr": 0.125}], lr=0.25)
sched = jt.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
assert sched.cur_epoch == 0
for expected in [(0.25, 0.125), (0.125, 0.0625), (0.125, 0.0625)]:
    opt.step((w + b).sum())
    assert sched.get_lr() == list(expected)
    sched.step()
    assert (opt.lr, opt.param_groups[1]["lr"]) == expected
assert sched.cur_epoch == 3 and sched.last_epoch == -1
assert w.sync().location() == b.sync().location() == "cpu"
assert (w.item(), b.item()) == (1.375, 0.6875)
print(w.item(), b.item())
```

输出为 `1.375 0.6875`。

## 断点恢复与兼容性

同时保存 `opt.state_dict()` 和 `sched.state_dict()`。调度器字典包含计数、偏移和配置，不含优化器。恢复模型后按相同顺序重建两者，先用 `opt.load_state_dict(...)` 恢复当前学习率，再用 `sched.load_state_dict(...)` 恢复计数。后者返回 `None`，不会重写学习率。

原生 `step()` 不接受显式轮次，也没有 `get_last_lr()`。Jittor 的 Torch 兼容层 `torch.optim.lr_scheduler.StepLR` 在构造时先走一步，支持 `step(epoch)`，默认配置下 `step_size=1` 从首次手动调用起就衰减。
