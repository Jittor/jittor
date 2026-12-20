---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 学习率调度与恢复训练：为什么要多检查一轮

恢复后第一轮的学习率看起来正确，下一轮却变了，这通常是因为只读回了优化器。用两个参数组训练直线模型，并行比较三条轨迹：不中断、完整恢复、仅恢复权重和优化器。你会看到为什么不能只比较恢复后的第一步。全程使用 CPU 和本地数据。

## 1. 为两组参数指定学习率

模型预测 wx + b。斜率 w 采用全局学习率 0.25，截距 b 单独指定 0.125。动量系数是 0.5。我们让 [StepLR](../../docs/api/reference/step-lr.md) 每两次调度调用把学习率减半。需要记录的是每组实际用到的值：优先读组里的 `lr`，未设置时才看 `opt.lr`。

```{code-cell} ipython3
import tempfile
from pathlib import Path
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
def build():
    slope, offset = jt.array([0.]), jt.array([0.])
    groups = [{"params": [slope]}, {"params": [offset], "lr": 0.125}]
    opt = jt.optim.SGD(groups, lr=0.25, momentum=0.5)
    schedule = jt.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return slope, offset, opt, schedule

def rates(opt):
    return [group.get("lr", opt.lr) for group in opt.param_groups]
```

## 2. 区分本轮使用的值与下轮的值

一轮有两个训练样本，每个样本更新一次参数，一轮结束时只推进一次调度器。这样一轮就是一个调度单位。如果把 `schedule.step()` 移入循环，就会每两次参数更新而非每两轮衰减一次。

```{code-cell} ipython3
def run_epoch(state):
    w, b, opt, schedule = state
    used = rates(opt)
    for x in (1., 2.):
        loss = 0.5 * (w * x + b - (2 * x + 1)) ** 2
        opt.step(loss.sum())
    schedule.step()
    return used, [w.sync().item(), b.sync().item()]

state = build()
for epoch in range(3):
    used, values = run_epoch(state)
    print(epoch + 1, used, rates(state[2]), values)
assert used == [0.125, 0.0625]
```

输出依次是轮次、本轮学习率、下一轮学习率、更新后的 w 和 b。比较第二行与第三行：第二轮开始时斜率的学习率还是 0.25，第三轮开始时才变成 0.125。

| 轮次 | 本轮使用 w / b | 轮末调度之后 |
|---|---|---|
| 1 | 0.25 / 0.125 | 0.25 / 0.125 |
| 2 | 0.25 / 0.125 | 0.125 / 0.0625 |
| 3 | 0.125 / 0.0625 | 0.125 / 0.0625 |

## 3. 在固定的时间点保存

第三轮的最后一次更新和调度都完成后再保存。权重决定现在的预测，优化器保存动量和当前学习率，调度器决定何时再次衰减。我们用临时文件完成一次真实的写入和读取；实际训练请使用持久目录。

```{code-cell} ipython3
def snapshot(state):
    w, b, opt, schedule = state
    return {"slope": w.numpy().copy(), "offset": b.numpy().copy(),
            "optimizer": opt.state_dict(), "scheduler": schedule.state_dict()}

with tempfile.TemporaryDirectory() as directory:
    path = str(Path(directory) / "epoch3.pkl")
    jt.save(snapshot(state), path)
    saved = jt.load(path)
```

## 4. 先重建对象，再恢复各自的状态

重建相同的参数组，顺序也要相同。用 `assign` 将数值写给优化器已经持有的参数，直接让局部变量指向新张量不会替换优化器里原来的对象。先构造两个对象，再加载优化器与调度器的字典。

```{code-cell} ipython3
def resume(saved, restore_schedule=True):
    w, b, opt, schedule = build()
    w.assign(jt.array(saved["slope"]))
    b.assign(jt.array(saved["offset"]))
    opt.load_state_dict(saved["optimizer"])
    if restore_schedule:
        schedule.load_state_dict(saved["scheduler"])
    return w, b, opt, schedule

resumed = resume(saved)
print(rates(resumed[2]), resumed[3].cur_epoch)
assert rates(resumed[2]) == rates(state[2])
assert resumed[3].cur_epoch == 3
```

## 5. 验证下一次衰减是否正确

去掉调度器状态再恢复一份，作为对照。两份恢复任务都从第四轮开始，均使用 0.125 和 0.0625。第四轮结束时，完整恢复的调度器知道这是第四次调用，新建的调度器却认为才调用了一次。

```{code-cell} ipython3
without_schedule = resume(saved, restore_schedule=False)
for epoch in (4, 5):
    expected_lr, expected = run_epoch(state)
    actual_lr, actual = run_epoch(resumed)
    other_lr, other = run_epoch(without_schedule)
    assert actual_lr == expected_lr
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    print(epoch, actual_lr, other_lr, actual)
assert actual_lr == [0.0625, 0.03125]
assert other_lr == [0.125, 0.0625]
assert not np.allclose(other, expected)
```

第五轮中，完整恢复使用 0.0625 和 0.03125，与连续运行的参数逐项一致。丢了调度状态的模型还在使用两倍的学习率。练习：把保存位置移到第二轮结束，先预测下一次差异出现在哪一轮，再修改断言复跑。

真实训练若使用随机数据增强、打乱顺序或 Dropout，还要恢复随机状态与数据进度。这里的例子按固定顺序使用两个点，刻意排除了这些变量。继续阅读[保存模型与优化器](checkpointing.md)。
