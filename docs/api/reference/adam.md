# jittor.optim.Adam

`class jittor.optim.Adam(params, lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=0)`

<!-- implementation -->

Adam 为每个参数元素分别记录梯度的移动平均和梯度平方的移动平均。前者估计方向，后者衡量梯度大小，帮助不同尺度的参数使用同一个基础学习率。训练开始前创建 `opt = jt.optim.Adam(model.parameters(), lr=0.001)`，以后每批调用 `opt.step(loss)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | 参数序列或参数组序列 | 必填 | 非空的 `jt.Var` 列表或元组，或含 `"params"` 键的字典列表。组内可分别覆盖 `lr`、`eps`、`betas` 和 `weight_decay`。外层若为生成器，先转成列表。 |
| `lr` | float | 必填 | 基础学习率，整体缩放自适应更新量。即使已给每组指定学习率也要传入这个值。 |
| `eps` | float | `1e-8` | 加到二阶矩平方根上的正数，避免分母为零。增大它会减小更新量，对二阶矩很小的元素影响尤其明显。 |
| `betas` | tuple[float, float] | `(0.9, 0.999)` | 两个介于 `[0, 1)` 的衰减率，依次用于一阶矩和二阶矩。越接近 1，历史梯度影响越久。 |
| `weight_decay` | float | `0` | L2 正则化系数。在估计两个矩之前，把 `weight_decay * p` 加入梯度。若希望衰减与矩估计分开，使用 `jt.optim.AdamW`。 |

## 更新公式

对实数参数 `p`，设 `g` 为本步累计梯度，`(β1, β2) = betas`。一阶矩 `m` 和二阶矩 `v` 初始为零。`t` 从该参数实际参与的第一次更新开始计为 1。以下运算逐元素进行。

1. 合入正则项，`d = g + weight_decay * p`。
2. 更新一阶矩，`m = β1 * m_old + (1 - β1) * d`。
3. 更新二阶矩，`v = β2 * v_old + (1 - β2) * d²`。
4. 计算偏差修正后的步长 `a = lr * sqrt(1 - β2**t) / (1 - β1**t)`。
5. 写回 `p - a * m / (sqrt(v) + eps)`，保留参数形状和数据类型。

原生 Adam 在未做偏差修正的 `sqrt(v)` 上加 `eps`。[Torch 兼容接口](../torch-optim.md) 的分母对二阶矩先做偏差修正，再加 `eps`。因此即使设置相同，梯度很小时两者的更新也可能明显不同。迁移时请显式传入 `lr`，并用关键字传 `eps` 和 `betas`，避免位置顺序混淆。

## 返回值、属性与方法

构造调用返回 `Adam` 实例。`opt.lr`、`opt.eps`、`opt.betas` 和 `opt.weight_decay` 是组内没有显式设置时使用的值。`opt.param_groups` 中每组的状态与 `group["params"]` 按下标对应。

| 状态 | 含义 |
|---|---|
| `group["m"][i]` | 第 `i` 个参数的一阶矩，与参数具有相同形状、数据类型和设备。 |
| `group["values"][i]` | 同形状、同类型、同设备的二阶矩。两份状态在构造时就会初始化。 |
| `group["param_steps"][i]` | 用于偏差修正的参数更新次数。`opt.n_step` 则统计反向传播次数。 |

- [`opt.step(loss=None, retain_graph=False)`](optimizer-step.md) 更新参数和矩，清空梯度，返回 `None`。先做多次 `opt.backward(loss)` 再调用一次 `opt.step()` 时，参与更新的参数只计一步。
- `opt.add_param_group({"params": [p]})` 加入新参数，矩和更新次数从零开始，返回 `None`。一个参数不能同时放入多个组。
- `opt.state_dict()` 返回包含超参数、矩和计数的字典。恢复训练时先加载模型权重，再按相同分组和顺序构造优化器并调用 `opt.load_state_dict(state)`。仅加载模型权重会丢失 Adam 的历史信息。

## 示例：手算第一步

下面故意放大 `eps`，让它对分母的影响清晰可见。梯度是 `[1, -2]`，因此 `m = [0.5, -1]`，`v = [0.25, 1]`。第一步 `a = 0.75`，两个分母分别为 1 和 1.5，参数分别减少 0.375 和增加 0.5。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0, -2.0])
opt = jt.optim.Adam([p], lr=0.75, eps=0.5, betas=(0.5, 0.75))
opt.step((p * jt.array([1.0, -2.0])).sum())
group = opt.param_groups[0]
m = group["m"][0]
v = group["values"][0]
assert p.sync().location() == "cpu"
assert group["param_steps"] == [1]
assert m.tolist() == [0.5, -1.0]
assert v.tolist() == [0.25, 1.0]
assert p.tolist() == [1.625, -1.5]
print(p.tolist(), m.tolist(), v.tolist())
```

输出依次为更新后的参数、一阶矩和二阶矩。

```text
[1.625, -1.5] [0.5, -1.0] [0.25, 1.0]
```

## 常见问题

- 普通单进程训练中，本轮所有反向传播都未涉及的参数会跳过更新，参数计数保持不变。算出零梯度时仍会更新矩，历史动量可能继续改变参数。
- 直接使用 FP16 参数时，矩也保存在 FP16 中，默认的 `eps` 可能小到无法表示。遇到非有限值，先用 FP32 参数和状态作对照。[梯度缩放](grad-scaler.md) 作用在反向传播阶段，不能提高优化器状态的存储精度。
