# jittor.optim.LambdaLR

`class jittor.optim.LambdaLR(optimizer, lr_lambda, last_epoch=-1)`

<!-- implementation -->

用自定义函数控制学习率。给定轮次 `t`，函数返回相对于基准学习率的倍率。例如 `lambda t: 0.5 ** t` 每轮减半，`lambda t: 0.5` 则使学习率始终保持在基准的一半。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | `jt.optim.Optimizer` | 必填 | 要调度的原生优化器。请在构造调度器前设置好所有参数组。 |
| `lr_lambda` | 可调用对象、列表或元组 | 必填 | 单个函数供所有组共用，或按参数组顺序每组传一个函数。长度不符引发 `ValueError`，元素不可调用引发 `TypeError`。 |
| `last_epoch` | int | `-1` | 构造时自动步进前的轮次。传入非默认值时每组都必须有 `"initial_lr"`，否则引发 `KeyError`。 |

## 返回值与步进

构造返回 `LambdaLR` 实例。默认情况下，调度器保留各组已有的 `"initial_lr"`，缺失时用组内 `"lr"` 或 `opt.lr` 补齐，并按组顺序记录到 `base_lrs`。构造时立即调用一次 `step()`，因此首次训练使用轮次 0 的倍率。传入 `last_epoch=k` 则构造后已经到达 `k + 1`。

- `sched.step(epoch=None)` 默认将 `last_epoch` 加一。显式传入 `epoch` 会直接跳到该轮次。两种方式都将 `base_lrs[i] * lr_lambdas[i](last_epoch)` 写入第 `i` 组的 `"lr"`，返回 `None`。全局 `opt.lr` 保持原值。
- `sched.get_last_lr()` 返回最近写入的各组学习率列表的副本。`sched.get_lr()` 在当前轮次重新调用各函数并返回列表。若只需记录学习率，使用前者可以避免函数产生额外副作用。

## 示例：为两组设置不同的变化曲线

权重组每轮减半，偏置组只在轮次 0 使用一半的学习率。第一次 [SGD](sgd.md) 更新后显式跳到轮次 2，下一次无参步进就会到达轮次 3。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD([{"params": [w]}, {"params": [b], "lr": 0.125}], lr=0.25)
sched = jt.optim.LambdaLR(opt, [lambda t: 0.5 ** t, lambda t: 0.5 if t == 0 else 1.0])
assert sched.last_epoch == 0 and sched.get_last_lr() == [0.25, 0.0625]
opt.step((w + b).sum())
sched.step(epoch=2)
assert sched.get_last_lr() == [0.0625, 0.125]
opt.step((w + b).sum())
sched.step()
assert sched.last_epoch == 3 and sched.get_last_lr() == [0.03125, 0.125]
assert [g["lr"] for g in opt.param_groups] == sched.get_last_lr()
assert w.sync().location() == b.sync().location() == "cpu"
assert (w.item(), b.item()) == (1.6875, 0.8125)
print(w.item(), b.item())
```

输出为 `1.6875 0.8125`。

## 断点恢复与兼容性

分别保存 `opt.state_dict()` 和 `sched.state_dict()`。调度器字典不含优化器，也不保存普通函数或匿名函数的代码。对于有 `__dict__` 的可调用实例，它会深拷贝其中的属性。

按原分组和顺序重建优化器，使用相同函数构造调度器。构造会改写组内学习率，因此在构造完成后调用 `opt.load_state_dict(...)` 恢复实际值，再调用 `sched.load_state_dict(...)` 恢复轮次、基准和函数状态。后者返回 `None`，不会替你更新优化器。

原生入口是 `jt.optim.LambdaLR`。Jittor 的 Torch 兼容层 `torch.optim.lr_scheduler.LambdaLR` 还接受 `verbose`，并将第一组的学习率同步到 `opt.lr`。
