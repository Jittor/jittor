# jittor.optim.AdamW

`class jittor.optim.AdamW(params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0, fused=None)`

<!-- implementation -->

AdamW 把权重衰减和梯度的自适应更新分开。它用损失梯度估计一阶矩和二阶矩，每次更新时直接把参数乘以 `1 - lr * weight_decay`，再减去自适应更新量。原生接口默认关闭衰减，需要时显式设置，例如 `jt.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | 参数序列或参数组序列 | 必填 | 使用非空的 `jt.Var` 列表、元组，或含 `"params"` 键的字典列表。每组可单独覆盖下列超参数。外层若是生成器，先转成列表。 |
| `lr` | float 或标量 jt.Var | 必填 | 基础学习率，同时控制自适应更新和参数衰减。即使为每组指定了学习率，也需传入全局值。 |
| `eps` | float | `1e-8` | 在二阶矩经过偏差修正并开平方后加上的正数，避免除零。数值越大，小梯度对应的更新量越小。 |
| `betas` | tuple[float, float] | `(0.9, 0.999)` | 一阶矩与二阶矩的衰减率，各取 `[0, 1)` 内的值。越接近 1，历史梯度的影响越持久。 |
| `weight_decay` | float | `0` | 解耦的权重衰减系数，通常取非负数。若要对偏置关闭衰减，可为偏置单设参数组并指定 `"weight_decay": 0`。 |
| `fused` | bool 或 None | `None` | 默认在设备、数据类型、布局和学习率等条件合适时尝试融合更新。`False` 关闭融合，`True` 请求融合。没有匹配的内核时使用通用实现。 |

## 更新公式

对实数参数 `p`，记本步累计的损失梯度为 `g`，`(β1, β2) = betas`。一阶矩 `m` 和二阶矩 `v` 初始为零。`t` 是该参数实际参与更新的次数，首次更新取 1。下列运算逐元素进行。

1. 更新一阶矩 `m = β1 * m_old + (1 - β1) * g`。
2. 更新二阶矩 `v = β2 * v_old + (1 - β2) * g²`。
3. 修正初始零值造成的偏差，得到 `m_hat = m / (1 - β1**t)` 和 `v_hat = v / (1 - β2**t)`。
4. 写回 `p * (1 - lr * weight_decay) - lr * m_hat / (sqrt(v_hat) + eps)`。

原生 [Adam](adam.md) 将衰减项加入梯度后再计算两个矩，且在二阶矩的偏差修正之前加 `eps`。即使关闭权重衰减，两者在梯度很小时也可能给出不同结果。

## 返回值与训练状态

构造调用返回 `AdamW` 实例。每组在构造时创建与参数形状、数据类型和设备相同的 `m` 和 `values` 缓冲，分别存放一阶矩和二阶矩。`group["param_steps"][i]` 记录第 `i` 个参数的更新次数。

- [`opt.step(loss)`](optimizer-step.md) 求导、更新参数与矩并清梯度，返回 `None`。若先调用多次 [`opt.backward(loss)`](optimizer-backward.md) 再调用一次 `opt.step()`，`opt.n_step` 会按求导次数增长，参与更新的参数只计一步。
- 普通单进程训练中，冻结的参数或整轮都没有可微路径的参数会跳过更新和衰减。实际算出的零梯度仍会参与矩更新和权重衰减。
- 续训时，除模型权重外也要保存 [`opt.state_dict()`](optimizer-state-dict.md)，并用 [`opt.load_state_dict(state)`](optimizer-load-state-dict.md) 恢复矩与计数。

## 示例：分清权重衰减和自适应更新

两个元素都从 2 开始，梯度为 `[1, 0]`。先衰减到 `2 * (1 - 0.5 * 0.25) = 1.75`。为便于手算，本例取 `eps = 1`。第一个元素的修正矩都为 1，还需减去 `0.5 / (1 + 1) = 0.25`。第二个元素只受衰减影响，两个矩都保持为零。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0, 2.0])
opt = jt.optim.AdamW(
    [p], lr=0.5, eps=1.0, betas=(0.5, 0.75), weight_decay=0.25
)
result = opt.step((p * jt.array([1.0, 0.0])).sum())
group = opt.param_groups[0]
m = group["m"][0]
v = group["values"][0]
assert result is None and group["param_steps"] == [1]
assert p.sync().location() == "cpu"
assert m.tolist() == [0.5, 0.0] and v.tolist() == [0.25, 0.0]
assert p.tolist() == [1.5, 1.75]
print(p.tolist(), m.tolist(), v.tolist())
```

```text
[1.5, 1.75] [0.5, 0.0] [0.25, 0.0]
```

## 常见问题

- 迁移 [Torch 优化器](../torch-optim.md) 代码时，显式传入 `lr` 和 `weight_decay`，并用关键字指定 `eps` 和 `betas`，避免位置参数顺序不同导致误传。
- 空的外层参数序列或跨组重复参数会引发 `ValueError`。同组重复参数会收到警告，应保证每个参数只出现一次。
- FP16 参数的矩也使用 FP16 存储，默认 `eps` 可能小到无法表示。遇到非有限值时，可先用 FP32 参数和状态作对照。
