# jittor.lr_scheduler.ExponentialLR

`class jittor.lr_scheduler.ExponentialLR(optimizer, gamma, last_epoch=-1)`

<!-- implementation -->

按固定比例调整学习率。调度器根据初始学习率和当前轮次直接计算目标值。希望中途手动调整后能从新值继续衰减时，可用 [StepLR](step-lr.md) 并设 `step_size=1`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | 必填 | 提供参数组和初始学习率的优化器。 |
| `gamma` | float | 必填 | 相邻轮次之间的倍率。通常取 `0 < gamma < 1`，取 `1` 保持基准值，大于 `1` 时学习率增长。 |
| `last_epoch` | int | `-1` | 首次调用前的轮次。设为 `0` 可在第一次调用时就乘以 `gamma`。 |

## 返回值与步进

构造返回 `ExponentialLR` 实例，不调用 `step()`。`base_lrs` 按参数组顺序记录构造时的学习率，优先读取组内 `"lr"`，否则读取 `opt.lr`。它忽略 `"initial_lr"`。请先建好全部参数组，之后新增的组没有对应的基准，若仍共享全局学习率则随全局值变化。

`sched.step()` 先将 `last_epoch` 加一，再按 `base_lr * gamma ** last_epoch` 写回各组的学习率，返回 `None`。共享 `opt.lr` 的组只需写回一次。默认第一次调用到达轮次 0，写回基准值，第二次才乘以 `gamma`。

`sched.get_lr()` 返回按当前轮次计算的各组学习率列表，不递增轮次。默认构造后直接调用时指数是 `-1`，若 `gamma=0` 会引发 `ZeroDivisionError`。查看实际学习率可用 `[g.get("lr", opt.lr) for g in opt.param_groups]`。

## 示例：手动改动会被下一步覆盖

每次 [SGD](sgd.md) 更新后调用调度器。第二次步进前临时写入 `0.75`，调度器依然根据基准 `0.25` 算出 `0.125`。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.ExponentialLR(opt, gamma=0.5)
assert sched.last_epoch == -1 and sched.base_lrs == [0.25]
for t, expected in enumerate([0.25, 0.125, 0.0625]):
    opt.step(w.sum())
    if t == 1:
        opt.lr = 0.75
    sched.step()
    assert sched.last_epoch == t and opt.lr == expected
    print(t, opt.lr)
assert w.sync().location() == "cpu"
assert w.item() == 1.375
```

```text
0 0.25
1 0.125
2 0.0625
```

## 断点恢复与兼容性

分别保存 `opt.state_dict()` 和 `sched.state_dict()`。按原参数组顺序重建两者，先调用 `opt.load_state_dict(...)` 恢复当前值，再用 `sched.load_state_dict(...)` 恢复基准、倍率和轮次。后者返回 `None`，不改优化器。只从已经衰减的优化器和非负 `last_epoch` 重建会再次计入过去的衰减。

原生 `step()` 不接受显式轮次，也没有 `get_last_lr()`。Jittor 的 Torch 兼容层 `torch.optim.lr_scheduler.ExponentialLR` 在构造时步进，支持 `step(epoch)`，常规无参步进在轮次 0 之后按当前值乘以 `gamma`。
