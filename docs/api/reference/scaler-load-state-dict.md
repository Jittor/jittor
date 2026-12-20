# jittor.amp.GradScaler.load_state_dict

`jittor.amp.GradScaler.load_state_dict(state_dict)`

<!-- implementation -->

从检查点恢复损失倍率、调节策略和连续成功次数。若只用旧倍率重新构造缩放器，增长计数会从零开始，下一次增长的时机会改变。要继续原来的调节进度，在恢复模型和[优化器](optimizer-load-state-dict.md)后、下一次 [`scale`](scaler-scale.md) 前调用此方法。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `state_dict` | dict | 必填 | 由启用的缩放器在 `update()` 后通过 [`state_dict()`](scaler-state-dict.md) 导出的完整字典。`scale`、`growth_factor` 和 `backoff_factor` 转为 float，`growth_interval` 和 `_growth_tracker` 转为 int。 |

## 返回值与状态变化

返回 `None`。加载成功时，上述五个值覆盖当前值，缩放器的启用状态保持不变。设备端缓存、本轮各优化器的溢出记录和梯度还原标记会被清除。加载操作不会修改优化器中的梯度，若在梯度累积中途加载，先前的梯度可能按错误的倍率还原。

- 启用时传入空字典会引发 `RuntimeError`。禁用的缩放器保存的是空字典，若要从此类检查点开始启用损失缩放，使用新缩放器的初始配置即可。
- 非空字典缺少必需键会引发 `KeyError`，部分字段可能已写入。保留全部五个键，包括带前导下划线的 `_growth_tracker`。
- 目标缩放器禁用时忽略加载请求，`get_scale()` 仍返回 `1.0`。

## 示例：恢复后再成功一次就增长

为单独观察缩放器，保留原参数和优化器，只在两轮之间重建缩放器。检查点记录了两轮增长间隔中的第一轮。恢复后再成功一次，倍率就从 8 乘以 3 变为 24。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_factor=3.0, growth_interval=2)
opt.backward(scaler.scale((p * 2.0).sum()))
scaler.step(opt)
scaler.update()
saved = scaler.state_dict()
assert saved["_growth_tracker"] == 1

restored = jt.amp.GradScaler()
result = restored.load_state_dict(saved)
assert result is None and restored.state_dict() == saved
opt.backward(restored.scale((p * 2.0).sum()))
restored.step(opt)
restored.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.0
assert restored.get_scale() == 24.0
assert restored.state_dict()["_growth_tracker"] == 0
```

## 在图回放期间恢复状态

如果通过 `jt.capture_step` 捕获的训练步已经用到了这个缩放器，请在加载检查点或手动替换倍率之前，对对应的执行器调用 `run.invalidate()`。已捕获的图可能仍然持有旧的设备端状态。下一次运行会重新捕获。在新进程中恢复训练时，先加载缩放器，再捕获训练步。每步常规调用不带新倍率的 `update()` 不需要清除捕获。
