# jittor.amp.GradScaler.step

`jittor.amp.GradScaler.step(optimizer, *args, **kwargs)`

<!-- implementation -->

对一个优化器执行梯度检查和参数更新。先用 `opt.backward(scaler.scale(loss))` 完成本轮所有求导，再调用 `scaler.step(opt)`。若梯度中出现无穷大或 NaN，这个优化器会跳过本轮更新。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | jt.optim.Optimizer | 必填 | 持有已累积梯度并负责更新参数的优化器。需要裁剪时，先用同一个缩放器和优化器调用 `scaler.unscale_(opt)`，再裁剪。 |
| `*args` | 位置参数 | 空元组 | 调用 `optimizer.step` 时按顺序转交。原生优化器通常省略，传入损失会触发第二次求导。 |
| `**kwargs` | 关键字参数 | 空字典 | 调用 `optimizer.step` 时按名称转交。可用名称由优化器决定，勿再次传入 `loss`。 |

## 返回值与跳步条件

若本轮尚未调用 [`unscale_`](scaler-unscale.md)，`step` 会自动调用它，在还原梯度前检查有限性。已手动还原时复用该次检查结果，之后对梯度的修改不会触发复查。

- 检查通过时，调用 [`optimizer.step(*args, **kwargs)`](optimizer-step.md) 并返回其结果。原生 SGD 和 Adam 成功时也返回 `None`，因此返回值无法区分是否跳步。
- 检查失败时，原生优化器的参数保持不变，异常梯度会被清空，返回 `None`。这样下一次求导不会累加到异常梯度上。普通执行模式下，缩放器调用优化器的 `zero_grad()` 完成清理。自定义优化器若未提供此方法，需要自行清理。
- 禁用缩放时直接调用优化器并返回结果，跳过检查和还原。

多个优化器共享一个缩放器时，分别调用一次 `step`，各自根据自己的梯度决定是否更新。倍率在所有优化器处理完后通过一次 [`scaler.update()`](scaler-update.md) 调整。

## 示例：一次溢出只跳过一个优化器

两个优化器分别管理 `p` 和 `q`。让 `p` 的梯度溢出，`q` 的梯度为 2。更新后 `p` 保持为 2，`q` 减少 0.5。下一轮的共享倍率从 8 降到 4。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
q = jt.array([3.0], dtype="float32")
opt_p = jt.optim.SGD([p], lr=0.25)
opt_q = jt.optim.SGD([q], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0)
bad = jt.array([float("inf")], dtype="float32")
opt_p.backward(scaler.scale((p * bad).sum()))
opt_q.backward(scaler.scale((q * 2.0).sum()))
scaler.step(opt_p)
scaler.step(opt_q)
assert p.sync().location() == q.sync().location() == "cpu"
assert (p.item(), q.item()) == (2.0, 2.5)
assert p.opt_grad(opt_p).item() == 0.0
assert scaler.get_scale() == 8.0
scaler.update()
assert scaler.get_scale() == 4.0
```
