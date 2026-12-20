# jittor.amp.GradScaler.update

`jittor.amp.GradScaler.update(new_scale=None)`

<!-- implementation -->

根据本轮收集的梯度检查结果，决定下一轮的损失缩放倍率。每轮在所有优化器都完成 [`scaler.step(opt)`](scaler-step.md) 后调用一次，即使某个优化器因溢出跳过了更新也要调用。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `new_scale` | 数值、单元素 jt.Var 或 None | `None` | `None` 使用自动策略。传入数值时直接设置下一轮倍率，建议使用有限正数。传入张量时用 `.item()` 提取数值，可能触发同步。 |

## 返回值与状态变化

返回 `None`。启用时清除本轮各优化器的检查记录，之后可用 `scaler.get_scale()` 查看新的倍率。禁用时调用无效，`get_scale()` 始终返回 `1.0`。

| 情形 | 倍率 | 连续成功次数 |
|---|---|---|
| 自动调整，任一优化器检测到无穷大或 NaN | 乘以 `backoff_factor`，可低于 1 | 清零 |
| 自动调整，未检测到异常 | 保持不变。计数增加到 `growth_interval` 时乘以 `growth_factor`，若乘积在 FP32 中为非有限值则保留原倍率 | 加一，达到间隔时清零，即使倍率未能增大 |
| 显式传入 `new_scale` | 使用指定值，跳过本轮自动调整 | 保持不变 |

`update` 使用已记录的结果，不会自行检查梯度。在普通执行模式下，即使没有做过梯度检查，额外的自动调用也会推进计数。分批累积梯度时不要在两次求导之间调用，否则各批梯度的倍率可能不同。

## 示例：手动设置倍率后继续计数

设置连续两轮无异常就将倍率翻倍。第一轮后计数为 1。第二轮手动将倍率设为 4，计数仍为 1。第三轮触发自动增长，第四轮的无穷大梯度又使倍率减半。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
history = []
for weight, override in [(1.0, None), (1.0, 4.0), (1.0, None), (float("inf"), None)]:
    loss = (p * jt.array([weight], dtype="float32")).sum()
    opt.backward(scaler.scale(loss))
    scaler.step(opt)
    scaler.update(new_scale=override)
    state = scaler.state_dict()
    history.append((state["scale"], state["_growth_tracker"]))

assert p.sync().location() == "cpu"
assert p.item() == 1.25
assert history == [(8.0, 1), (4.0, 1), (8.0, 0), (4.0, 0)]
```

## 在图回放期间恢复状态

如果通过 `jt.capture_step` 捕获的训练步已经用到了这个缩放器，请在加载检查点或手动替换倍率之前，对对应的执行器调用 `run.invalidate()`。已捕获的图可能仍然持有旧的设备端状态。下一次运行会重新捕获。在新进程中恢复训练时，先加载缩放器，再捕获训练步。每步常规调用不带新倍率的 `update()` 不需要清除捕获。
