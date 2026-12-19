# jittor.amp.GradScaler

`class jittor.amp.GradScaler(init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`

<!-- implementation -->

FP16 反向传播时，很小的梯度可能下溢为零。`GradScaler` 在求导前把损失乘以缩放因子 `S`，使梯度也放大 `S` 倍，再在更新参数前将梯度除以 `S`。这样可以减少下溢，同时保持原本的学习率。若放大后的梯度出现无穷大或 NaN，就跳过该优化器的更新并调低下一轮的倍率。

缩放器只处理损失和梯度。哪些算子使用低精度由[混合精度设置](../amp.md)决定。BF16 的指数范围与 FP32 相同，通常无需损失缩放。每次训练创建一个缩放器，在迭代之间保留它。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `init_scale` | float | `2.0 ** 16` | 初始倍率，默认为 65536。选用有限正数。训练初期连续跳步时，可先检查损失精度，再尝试较小的倍率。 |
| `growth_factor` | float | `2.0` | 连续足够多轮梯度都有限时，倍率乘以此值。通常大于 1。 |
| `backoff_factor` | float | `0.5` | 遇到非有限梯度时，倍率乘以此值并重置连续成功次数。通常介于 0 和 1 之间。倍率可以降到 1 以下。 |
| `growth_interval` | int | `2000` | 增大倍率前需要连续通过检查的轮数，建议取正整数。每次自动 `update()` 计一轮。 |
| `enabled` | bool | `True` | 设为 `False` 时 `scale` 原样返回输入，`step` 直接调用优化器，`unscale_` 和 `update` 不执行缩放或检查。 |

## 返回值与训练顺序

构造调用返回 `GradScaler` 实例。下面的方法按一轮训练中的调用顺序排列。

### `scale(outputs)`

返回 `outputs * S`。传入浮点 `jt.Var` 时保持形状，建议传入标量 FP32 损失。列表、元组会逐项缩放并保留容器类型，其他可迭代对象返回生成器。启用时传入普通数值会引发 `ValueError`。

原生接口对 FP16 损失直接缩放可能溢出，因为默认倍率 65536 已经超过 FP16 的最大有限值 65504。优先用 FP32 计算损失，或对有限的损失调用 `opt.backward(scaler.scale(loss.float32()))`。如果损失在前向时已经溢出，事后转换类型无法恢复。

### `unscale_(optimizer)`

检查优化器中已放大的梯度是否有限，再将梯度原地除以 `S`，保留各梯度的形状和数据类型，返回 `None`。检查发生在除法之前。需要裁剪时在所有梯度累积完后调用一次 `scaler.unscale_(opt)`，然后 `opt.clip_grad_norm(1.0)`。重复调用会重复除以倍率。无需查看或裁剪真实梯度时可以省略此方法。

### `step(optimizer, *args, **kwargs)`

若尚未还原梯度，先自动调用 `unscale_`。检查通过后调用 `optimizer.step(*args, **kwargs)` 并返回其结果。出现非有限梯度时跳过该优化器的更新，调用其 `zero_grad()` 清除异常梯度并返回 `None`。原生 [SGD](sgd.md) 和 [Adam](adam.md) 成功更新也返回 `None`，因此无法用返回值判断是否跳步。

原生训练中调用 `scaler.step(opt)` 即可。损失已经在 `opt.backward(...)` 中求过导，不能再作为额外参数传给 `step`。

### `update(new_scale=None)`

为下一轮选择倍率，返回 `None`。如果本轮任一优化器检测到非有限梯度，缩小倍率并将连续成功次数清零。否则计数加一，到达 `growth_interval` 时尝试增大倍率并重新计数。新倍率若超出 FP32 有限范围则保留原倍率。传入数值或单元素 `jt.Var` 可直接指定下一轮的倍率。

- 多个小批次合为一次更新时，所有 `backward` 使用同一倍率，只在最后一次求导后进行还原、更新和调节倍率。
- 多个优化器共享一个缩放器时，分别调用 `scaler.step(opt)`，再统一调用一次 `scaler.update()`。各优化器独立判断是否跳步，因此倍率下降只能说明至少有一个优化器检测到了异常。

## 查询、调整与保存状态

| 方法 | 结果 |
|---|---|
| `is_enabled()`、`get_scale()` | 分别返回开关状态和当前倍率。禁用时倍率为 `1.0`。读取设备上的倍率可能触发同步。 |
| `get_growth_factor()`、`set_growth_factor(new_factor)` | 读取或设置增长系数。 |
| `get_backoff_factor()`、`set_backoff_factor(new_factor)` | 读取或设置回退系数。 |
| `get_growth_interval()`、`set_growth_interval(new_interval)` | 读取或设置增长间隔。 |
| `state_dict()` | 返回包含 `scale`、`growth_factor`、`backoff_factor`、`growth_interval` 和 `_growth_tracker` 的字典。禁用时返回 `{}`。 |
| `load_state_dict(state_dict)` | 恢复倍率、调节策略和连续成功次数，返回 `None`。启用时加载空字典会引发 `RuntimeError`。禁用时忽略加载。 |

在 `update()` 之后与模型、优化器一起保存状态。迁移 [Torch AMP](../torch-amp.md) 代码时注意，原生构造函数的首个参数是 `init_scale`，不接收设备名称。原生缩放器在跳步时清除梯度，Torch 兼容接口由调用者管理清梯度。

## 示例：跳过异常梯度并恢复更新

下面使用 CPU 和 FP32 单独验证缩放策略。定义损失 `p * c`，梯度就是 `c`。第二轮刻意令 `c` 为无穷大，其他轮次的梯度为 2。正常更新时 `p` 应减少 `0.125 * 2 = 0.25`，不受倍率变化的影响。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0], dtype="float32")
opt = jt.optim.SGD([p], lr=0.125)
scaler = jt.amp.GradScaler(init_scale=8.0, growth_interval=2)
history = []
for c in (2.0, float("inf"), 2.0, 2.0):
    loss = (p * jt.array([c], dtype="float32")).sum()
    opt.backward(scaler.scale(loss.float32()))
    scaler.step(opt)
    scaler.update()
    assert p.sync().location() == "cpu"
    history.append((p.item(), scaler.get_scale()))
    print(*history[-1])

assert history == [(1.75, 8.0), (1.75, 4.0), (1.5, 4.0), (1.25, 8.0)]
```

每行依次显示更新后的参数和下一轮倍率。第二轮参数保持 1.75，倍率从 8 降至 4。再连续成功两轮，倍率回升至 8。

```text
1.75 8.0
1.75 4.0
1.5 4.0
1.25 8.0
```
