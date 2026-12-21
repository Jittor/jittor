# jittor.optim.Optimizer.clip_grad_norm

`jittor.optim.Optimizer.clip_grad_norm(max_norm, norm_type=2)`

<!-- implementation -->

将所有参数组的梯度视为一个向量，用同一个系数缩小过大的梯度。这样能限制总范数，并保持各参数梯度之间的比例。先完成本轮所有 [`backward`](optimizer-backward.md)，再裁剪一次，最后调用 [`opt.step()`](optimizer-step.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_norm` | float 或 int | 必填 | 总范数上限，使用有限非负数。取 0 会将有限梯度缩为零。负数可能使梯度反向，接口不会替调用方检查下限。 |
| `norm_type` | int | `2` | `2` 表示所有元素平方和的平方根，`1` 表示所有元素绝对值之和。只支持这两种范数。 |

## 返回值与计算方式

返回 `None`。方法会改写优化器中的梯度，保留各梯度的形状和数据类型。参数值、动量和更新次数保持不变。要记录裁剪前的梯度，请在调用前读取 `p.opt_grad(opt).tolist()`。

对所有可训练参数中形状和设备匹配的实数梯度，设展平后拼接得到的向量范数为 `N`。每个梯度都乘以 `min(1, max_norm / (N + 1e-6))`。其中 `1e-6` 避免除零，也会让裁剪后的范数略小于上限。没有可用梯度或梯度刚清零且未被改写时，调用直接返回。

## 示例：两个参数组共用一个上限

参数 `w` 和 `b` 的梯度分别为 3 和 4。全局二范数为 5，上限为 2.5，因此两个梯度都约减半。学习率为 0.5，更新后 `w` 和 `b` 分别约为 1.25 和 3。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([4.0])
opt = jt.optim.Optimizer([{"params": [w]}, {"params": [b]}], lr=0.5)
opt.backward((3 * w + 4 * b).sum())
result = opt.clip_grad_norm(2.5)
assert result is None
gw = w.opt_grad(opt).item()
gb = b.opt_grad(opt).item()
assert abs(gw - 1.5) < 1e-6 and abs(gb - 2.0) < 1e-6
opt.step()
assert w.sync().location() == b.sync().location() == "cpu"
assert abs(w.item() - 1.25) < 1e-6 and abs(b.item() - 3.0) < 1e-6
print(round(gw, 4), round(gb, 4), round(w.item(), 4), round(b.item(), 4))
```

```text
1.5 2.0 1.25 3.0
```

## 常见问题

- 单独裁剪每个小批次会改变最后的梯度和。要限制整批的平均梯度，先按样本比例加权并累积，再裁剪。
- 使用[损失缩放](grad-scaler.md)时，全部反向传播完成后先调用一次 `scaler.unscale_(opt)`，再裁剪，然后调用 `scaler.step(opt)` 和 `scaler.update()`。对放大的梯度直接裁剪会让实际阈值过小。
- 裁剪无法修复 NaN 或无穷大。发现非有限梯度时先查损失和数值精度。裁剪只限制当前损失梯度，动量、权重衰减和自适应缩放仍会影响最终参数改变量。
