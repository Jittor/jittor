# jittor.amp.GradScaler.unscale_

`jittor.amp.GradScaler.unscale_(optimizer)`

<!-- implementation -->

将优化器累积的梯度原地除以当前倍率 `S`，以便按真实梯度检查数值或[裁剪范数](optimizer-clip-grad-norm.md)。若无需在更新前处理梯度，可直接调用 [`scaler.step(opt)`](scaler-step.md)，它会自动完成这一步。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optimizer` | jt.optim.Optimizer | 必填 | 已通过 `optimizer.backward(scaler.scale(loss))` 累积梯度的优化器。同一轮的所有小批次应使用同一个缩放器和倍率。 |

## 返回值与副作用

返回 `None`。每个非空梯度张量在一次调用中只处理一次，保持原形状和数据类型。对 FP16 和 BF16 梯度，先转为 FP32 乘以倍率的倒数，再转回原类型。参数和倍率保持不变。禁用缩放时直接返回。

- 每轮对每个优化器在最后一次求导后调用一次。过早调用会让后续累积混用两种倍率。重复调用会再次除以 `S`。
- 方法在除法前检查梯度中是否有无穷大或 NaN，并按优化器记录结果。随后 `scaler.step(opt)` 会复用结果，跳过重复还原。若检查失败，`step` 会跳过参数更新并清空原生优化器的梯度。
- 检查范围仅覆盖传入的梯度。若除法本身或后续自定义梯度处理引入了非有限值，`step` 不会再次检查。不要用过小或为零的倍率。

## 示例：在还原梯度后裁剪

两个小批次分别贡献梯度 1 和 3，累积后的放大梯度为 `8 * (1 + 3) = 32`。先还原到 4，再将范数限制为 2。学习率为 0.25，参数从 2 降至约 1.5。裁剪时分母含一个很小的稳定项，因此用容差检查结果。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.25)
scaler = jt.amp.GradScaler(init_scale=8.0)
for weight in (1.0, 3.0):
    opt.backward(scaler.scale((p * weight).sum()))

assert p.opt_grad(opt).item() == 32.0
result = scaler.unscale_(opt)
assert result is None
assert p.opt_grad(opt).item() == 4.0
opt.clip_grad_norm(2.0)
assert abs(p.opt_grad(opt).item() - 2.0) < 1e-5
scaler.step(opt)
scaler.update()
assert p.sync().location() == "cpu"
assert abs(p.item() - 1.5) < 1e-5
```
