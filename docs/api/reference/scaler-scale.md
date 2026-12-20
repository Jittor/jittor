# jittor.amp.GradScaler.scale

`jittor.amp.GradScaler.scale(outputs)`

<!-- implementation -->

在[反向传播](optimizer-backward.md)前将损失乘以当前倍率 `S`。对参数 `p` 求导时，`S * loss` 的梯度也会放大 `S` 倍，减少 FP16 小梯度下溢的风险。训练日志应记录原损失，放大后的值随倍率变化。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `outputs` | jt.Var 或可迭代对象 | 必填 | 通常传入标量 FP32 损失。也可传入由浮点张量组成的列表、元组或生成器。保留张量的计算图，勿传 `loss.item()` 得到的 Python 数值。 |

## 返回值与精度

对浮点张量返回同形状、同类型的乘积，输入保持不变。列表和元组按元素递归缩放并保留容器类型。其他可迭代对象返回生成器，在取出各元素时才执行缩放，应在[调整倍率](scaler-update.md)前用完。启用时传入普通数值会引发 `ValueError`。禁用时原样返回 `outputs`。

默认倍率 65536 超过 FP16 的最大有限值 65504。普通执行模式下，倍率超过此上限且损失为 FP16 时会发出 `RuntimeWarning`。即使倍率较小，乘积仍可能溢出。建议用 FP32 计算损失，或先对有限损失调用 `loss.float32()`。已经溢出的数值无法通过转换类型恢复。

`scale` 不检查梯度，也不调整倍率。累积各小批次的梯度时使用同一倍率，最后调用一次 [`scaler.step(opt)`](scaler-step.md) 还原梯度并尝试更新参数。

## 示例：同时缩放两个损失

当 `p = 2` 时，两个损失 `p²` 和 `3p` 的梯度分别为 4 和 3。将两项都放大 8 倍再相加，得到的梯度为 56。更新时实际使用的梯度为 7。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.125)
scaler = jt.amp.GradScaler(init_scale=8.0)
losses = ((p * p).sum(), (3.0 * p).sum())
scaled = scaler.scale(losses)
assert isinstance(scaled, tuple)
assert [v.item() for v in scaled] == [32.0, 48.0]
opt.backward(scaled[0] + scaled[1])
assert p.opt_grad(opt).item() == 56.0
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert p.item() == 1.125
```
