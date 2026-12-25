# jittor.optim.SGD

`class jittor.optim.SGD(params, lr, momentum=0, weight_decay=0, dampening=0, nesterov=False, fused=None, torch_math=False, maximize=False)`

<!-- implementation -->

用随机梯度下降更新模型参数。最简单的调用是 `opt = jt.optim.SGD(model.parameters(), lr=0.01)`，每个批次计算损失后调用 `opt.step(loss)`。如果相邻批次的梯度方向变化很大，可以用 `momentum` 保留前几步的方向。请在训练循环外创建优化器，反复创建会丢失动量。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | 参数序列或参数组序列 | 必填 | 传入非空列表或元组，元素为要更新的 `jt.Var`，也可传入含 `"params"` 键的字典列表。不同组可使用不同的学习率等设置。 |
| `lr` | float | 必填 | 学习率，决定沿更新方向走多远。即使每组都设置了学习率，也需要提供全局值。 |
| `momentum` | float | `0` | 保留上一步动量的比例，通常在 `[0, 1)` 内。设为 `0` 暂停读写动量，重新启用时可以接着用原有缓冲。 |
| `weight_decay` | float | `0` | L2 正则化系数。在计算动量之前将 `weight_decay * p` 加到梯度上。需要排除偏置时可单独分组，设为 `0`。 |
| `dampening` | float | `0` | 从每个参数的第二次动量更新开始，新梯度的系数为 `1 - dampening`。关闭动量时无效。 |
| `nesterov` | bool | `False` | 使用 Nesterov 方向，常与正动量、零阻尼搭配。无动量时仍执行普通梯度下降。 |
| `fused` | bool 或 None | `None` | 默认根据后端、数据类型和布局自动选择融合内核。`False` 关闭融合，`True` 请求融合。`maximize=True` 时仅使用明确支持最大化的内核，包括 CPU 的 FP32、FP64 和 CUDA 的 FP32 内核。没有匹配内核时使用通用实现。 |
| `torch_math` | bool | `False` | 影响通用实现中 CUDA FP16 和 BF16 的舍入方式。设为 `True` 时用 FP32 做缩放加法后写回原精度。它不会打开 Torch 兼容模式。 |
| `maximize` | bool | `False` | 默认最小化损失。设为 `True` 时先将目标的梯度取反，再加入权重衰减，因此衰减仍使参数趋向零。 |

## 更新公式

设 `p` 是更新前的参数，`g` 是本步累计的损失梯度，`μ = momentum`。每个梯度和对应参数形状相同，以下计算逐元素进行。

1. 令 `d = g + weight_decay * p`。最大化时用 `-g` 代替 `g`。
2. 若 `μ = 0`，直接取方向 `u = d`。否则，参数第一次使用动量时取 `v = d`，以后取 `v = μ * v_old + (1 - dampening) * d`。
3. 有动量时，普通方向为 `u = v`，Nesterov 方向为 `u = d + μ * v`。用当前步刚算出的 `v`。
4. 写回 `p - lr * u`，保留参数的形状和数据类型。

## 返回值、属性与方法

构造调用返回 `SGD` 实例。`opt.lr` 是全局学习率，`opt.param_groups` 列出参数组。组内显式设置的 `"lr"` 优先。`group["values"][i]` 存放第 `i` 个参数的动量，初始为同形状、同类型、同设备的零张量。`group["momentum_initialized"][i]` 记录是否已经用过动量。

- [`opt.step(loss=None, retain_graph=False)`](optimizer-step.md) 更新参数并清空梯度，返回 `None`。需要累积梯度时，先多次调用 `opt.backward(loss)`，最后调用一次 `opt.step()`。
- `opt.add_param_group({"params": [p], "lr": 0.001})` 加入新参数并为它初始化动量，返回 `None`。
- `opt.state_dict()` 返回包含参数组及动量状态的字典。恢复时先加载模型权重，再按相同分组和顺序构造优化器，调用 `opt.load_state_dict(state)` 恢复优化器状态。

## 示例：两个参数组共享动量设置

设模型对输入 1 的输出是 `w + b`，本例直接最小化这个输出，方便核对每一步。两个梯度都是 1。第一步动量为 1，第二步为 `0.5 * 1 + 0.75 * 1 = 1.25`。偏置组的学习率只有权重组的一半。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.SGD(
    [{"params": [w]}, {"params": [b], "lr": 0.125}],
    lr=0.25, momentum=0.5, dampening=0.25,
)
for expected in [(1.75, 0.875), (1.4375, 0.71875)]:
    opt.step((w + b).sum())
    assert w.sync().location() == b.sync().location() == "cpu"
    assert (w.item(), b.item()) == expected
    print(w.item(), b.item())
```

输出的每一行依次是权重和偏置。

```text
1.75 0.875
1.4375 0.71875
```

## 常见问题

- 外层 `params` 要能取长度和按下标访问。若拿到生成器，先用 `list(...)`。空序列和跨组重复参数会引发 `ValueError`，同组重复会发出警告。
- 普通单进程训练中，某个参数在本轮所有反向传播中都没有可微路径时，SGD 跳过它及其衰减和动量。实际算出的零梯度仍可通过历史动量或衰减改变参数。
- 从 [Torch 优化器](../torch-optim.md) 迁移时，用关键字传 `weight_decay` 和 `dampening`，两者的位置顺序不同。原生接口由优化器负责求导和清梯度。需要按元素自适应调整更新幅度时，参阅 [Adam](adam.md)。
