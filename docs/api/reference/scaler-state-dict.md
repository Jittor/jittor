# jittor.amp.GradScaler.state_dict

`jittor.amp.GradScaler.state_dict()`

<!-- implementation -->

读取[损失缩放器](grad-scaler.md)的当前倍率、调节策略和距离下次增长的进度。保存训练检查点时，在本轮 [`scaler.update()`](scaler-update.md) 之后读取，与模型和[优化器状态](optimizer-state-dict.md)一起保存。

## 参数

无。

## 返回值与保存时机

启用时返回一个新字典，包含以下五个 Python 数值。修改字典不会改变缩放器，后续训练也不会改写已返回的字典。若倍率和计数保存在设备上，读取时可能触发同步。

| 键 | 类型 | 含义 |
|---|---|---|
| `scale` | float | 当前损失倍率。在 `update()` 之后读取时，这是下一轮将使用的倍率。 |
| `growth_factor` | float | 到达增长间隔时使用的增长系数。 |
| `backoff_factor` | float | 检测到无穷大或 NaN 时使用的回退系数。 |
| `growth_interval` | int | 触发一次增长尝试所需的连续成功轮数。 |
| `_growth_tracker` | int | 已累计的连续成功次数。自动调整遇到非有限梯度或尝试增长后清零。 |

字典不包含参数、梯度、是否已还原梯度或本轮溢出标志。若在跳步之后、`update()` 之前保存，只会读到回退前的倍率，加载时也无法补做这次回退。读取字典本身不会调整倍率或清除检查结果。

禁用时返回 `{}`。启用的缩放器无法通过 [`load_state_dict`](scaler-load-state-dict.md) 加载空字典。

## 示例：保留增长前的快照

第一次成功更新后保存状态。第二次更新使倍率从 8 增至 16，并重置计数。第一份字典仍保留倍率 8 和计数 1。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
snapshots = []
for _ in range(2):
    opt.backward(scaler.scale((p * 2.0).sum()))
    scaler.step(opt)
    scaler.update()
    snapshots.append(scaler.state_dict())

assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert snapshots[0] == {
    "scale": 8.0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2,
    "_growth_tracker": 1,
}
assert snapshots[1]["scale"] == 16.0
assert snapshots[1]["_growth_tracker"] == 0
assert jt.amp.GradScaler(enabled=False).state_dict() == {}
```
