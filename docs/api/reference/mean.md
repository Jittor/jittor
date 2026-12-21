# jittor.mean

`jittor.mean(x, *args, **kwargs)`

<!-- implementation -->

按组计算算术平均值。给图像特征做全局平均池化时，可一次归约两个空间轴，保留批次和通道。若要将每个位置减去所在组的均值，可以保留归约轴以便广播。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。整数观测可先转成浮点数，布尔输入的均值表示真值比例。 |
| `*args` | 位置参数 | 空元组 | 依次传入轴号或轴序列、是否保留归约轴。例如 `jt.mean(x, (2, 3), True)`。 |
| `**kwargs` | 关键字参数 | 空字典 | 单轴用 `dim`，多轴用 `dims`。`keepdims` 默认 `False`，兼容拼写为 `keepdim`。 |

## 重载和输出形状

返回 `jt.Var`。省略轴或使用 `dims=()` 时对所有元素取平均，默认得到标量。对形状 `(N, C, H, W)` 的输入，`dim=-1` 输出 `(N, C, H)`。`dims=(2, 3)` 输出 `(N, C)`，分母为 `H * W`。再传 `keepdims=True` 则输出 `(N, C, 1, 1)`。

另有底层重载 `jt.mean(x, dims_mask=..., keepdims_mask=...)`，分别用位掩码表示归约轴和保留的轴。常规调用请使用轴号。需要指定计算精度时可先转换 `x` 的类型。[torch.mean](torch-mean.md) 兼容接口另有 `dtype` 和 `out` 选项。

## 分母与梯度

空组的浮点均值为 `NaN`。对每个非空组，浮点输入的梯度等于该组上游梯度除以组内元素数。零填充也计入分母。若只求有效元素的平均值，用 [sum](sum.md) 汇总有效项，再除以有效项个数并处理个数为零的情况。

## 示例

每条样本有两个特征。保留最后一轴求均值，直接用原输入减去各行均值，再检查均值之和的梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 5.], [4., 6.]])
means = jt.mean(x, dim=-1, keepdim=True)
dx = jt.grad(means.sum(), x)
assert means.sync().location() == "cpu" and list(means.shape) == [2, 1]
assert means.tolist() == [[3.], [5.]]
assert (x - means).tolist() == [[-2., 2.], [-1., 1.]]
assert dx.tolist() == [[0.5, 0.5], [0.5, 0.5]]
assert jt.mean(x).item() == 4.
```
