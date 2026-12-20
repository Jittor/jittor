# jittor.lr_scheduler.CosineAnnealingLR

`class jittor.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min=0, last_epoch=-1)`

<!-- implementation -->

让学习率沿余弦曲线从各组的基准值平滑变化到 `eta_min`。若只想下降一次，安排训练在曲线到达最低点时结束。继续调用会使学习率回升。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | 必填 | 提供参数组和基准学习率的优化器。 |
| `T_max` | int | 必填 | 从轮次 0 到达 `eta_min` 的步数。小于等于 0 时引发 `ValueError`。 |
| `eta_min` | float | `0` | 各组共用的目标值。要实现退火，请设为不高于任何组的基准值。 |
| `last_epoch` | int | `-1` | 首次调用前的轮次。非负时优先采用每组的 `"initial_lr"` 作为基准。 |

## 返回值与曲线

构造返回 `CosineAnnealingLR` 实例，只记录 `base_lrs`，不步进。`sched.step()` 先将 `last_epoch` 加一，再写入各组的新值，返回 `None`。设更新后的轮次为 `t`，某组的基准为 `b`，则该组学习率为

`eta_min + (b - eta_min) * (1 + cos(pi * t / T_max)) / 2`。

默认首次调用到达 `t=0`，第 `T_max + 1` 次调用到达目标值，`t=2 * T_max` 时回到基准。`sched.get_lr()` 返回按当前 `last_epoch` 代入公式计算的列表，不步进。默认构造后立即查询会代入 `-1`。手动修改当前学习率不会改变已记录的基准。

各组默认以自己的 `"lr"` 或共享的 `opt.lr` 为基准。后来追加的组在更新时优先读取 `"initial_lr"`，缺失时读取该组当前学习率。需要不同曲线时请显式设置各组的 `"lr"`，共享 `opt.lr` 的组只能使用一个值，调度器取其中最大的候选值。

## 示例：经过最低点

每次 [SGD](sgd.md) 更新后打印轮次和下次更新的学习率。

```python
import math
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.CosineAnnealingLR(opt, T_max=2, eta_min=0.125)
assert sched.last_epoch == -1
for t, expected in enumerate([0.25, 0.1875, 0.125, 0.1875, 0.25]):
    opt.step(w.sum())
    sched.step()
    assert sched.last_epoch == t and math.isclose(opt.lr, expected)
    print(t, round(opt.lr, 4))
assert w.sync().location() == "cpu"
assert math.isclose(w.item(), 1.0)
```

```text
0 0.25
1 0.1875
2 0.125
3 0.1875
4 0.25
```

## 断点恢复与兼容性

保存优化器与调度器各自的 `state_dict()`。恢复时保持参数组顺序，先调用 `opt.load_state_dict(...)`，再用 `sched.load_state_dict(...)` 恢复基准与轮次。后者返回 `None`，不写回优化器。只用非负 `last_epoch` 重建时，请为各组提供原始 `"initial_lr"`，否则已经衰减的学习率会成为新基准。

原生 `step()` 不接受显式轮次，也没有 `get_last_lr()`。Jittor 的 Torch 兼容层 `torch.optim.lr_scheduler.CosineAnnealingLR` 构造时就步进，支持 `step(epoch)`。
