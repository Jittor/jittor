# jittor.lr_scheduler.MultiStepLR

`class jittor.lr_scheduler.MultiStepLR(optimizer, milestones=(), gamma=0.1, last_epoch=-1)`

<!-- implementation -->

在指定轮次将各参数组的当前学习率乘以 `gamma`。如果调整间隔不固定，用 `milestones` 列出轮次。如果间隔固定，也可以用 [StepLR](step-lr.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | 必填 | 要调整学习率的优化器。 |
| `milestones` | 整数可迭代对象 | `()` | 从 0 起算的轮次。构造时转成列表，顺序不影响结果。重复轮次只生效一次，空序列保持原学习率。 |
| `gamma` | float | `0.1` | 每个不同里程碑对应的倍率。 |
| `last_epoch` | int | `-1` | 首次调用前的轮次。非负值会启用首次更新时的补算。 |

## 返回值与步进

构造返回 `MultiStepLR` 实例，保持优化器原值。`sched.step()` 先将 `last_epoch` 加一，再按新轮次更新学习率，返回 `None`。默认首次调用到达轮次 0，因此里程碑 0 在这次调用时生效。若每轮结束后调用，则里程碑 1 在第二轮结束时生效。

常规步进时，命中里程碑就缩放一次。各组优先使用并更新自己的 `"lr"`，未设置的组共享 `opt.lr`，只对共享值缩放一次。后来加入的组和手动调整后的学习率从下一次步进起参与计算。

`sched.get_lr()` 返回按**当前** `last_epoch` 计算的各组学习率列表，不递增轮次、不写回。刚命中里程碑时调用它会再次算入倍率。查看训练实际使用的值请读 `[g.get("lr", opt.lr) for g in opt.param_groups]`。

## 示例：重复的里程碑

每轮更新一次参数，再打印调度器轮次和下一轮使用的学习率。轮次 1 只减半一次。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
opt = jt.optim.SGD([w], lr=0.25)
sched = jt.lr_scheduler.MultiStepLR(opt, milestones=[1, 1, 3], gamma=0.5)
assert sched.last_epoch == -1
for epoch, expected in enumerate([0.25, 0.125, 0.125, 0.0625]):
    opt.step(w.sum())
    sched.step()
    assert sched.last_epoch == epoch and opt.lr == expected
    print(epoch, opt.lr)
assert w.sync().location() == "cpu"
assert w.item() == 1.25
```

```text
0 0.25
1 0.125
2 0.125
3 0.0625
```

## 断点恢复与兼容性

如果优化器仍持有初始学习率，传入 `last_epoch=k`（`k >= 0`）后，第一次 `step()` 补算区间 `[0, k + 1]` 内所有不同的里程碑。例如 `k=2`、里程碑为 `[1, 1, 3]` 时，首次乘以 `gamma ** 2`。

若优化器已经衰减，保存它和调度器各自的 `state_dict()`。按原参数组顺序重建两者，先调用 `opt.load_state_dict(...)`，再调用 `sched.load_state_dict(...)`。后者恢复轮次和补算状态，返回 `None`，不改优化器。仅传入已完成轮次可能造成重复衰减。

原生 `step()` 不接受显式轮次，也没有 `get_last_lr()`。Jittor 的 Torch 兼容层 `torch.optim.lr_scheduler.MultiStepLR` 构造时就步进，支持 `step(epoch)`，且按里程碑重复次数累计倍率。
