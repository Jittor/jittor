# jittor.nn.MSELoss

`class jittor.nn.MSELoss(reduction='mean')`

<!-- implementation -->

用预测值与目标值之差的平方衡量回归误差。适用于预测坐标、像素强度等连续量。误差翻倍时，该项损失会变为原来的四倍，因此大误差对训练影响更大。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `reduction` | str | `'mean'` | `'none'` 返回每个元素的平方误差，`'sum'` 对全部元素求和，`'mean'` 对全部元素取算术平均。其他值在计算时触发 `ValueError`。 |

## 调用与返回

`criterion(output, target) → jt.Var`。用形状相同的浮点张量传入预测值和目标值。设差值 `d = output - target`，共有 `M` 个元素。对形状为 `(N, D)` 的输入，`M = N * D`。

| `reduction` | 返回值 | 对预测值的梯度 |
|---|---|---|
| `'none'` | 与输入同形状的逐元素平方 `d * d` | 每项对对应预测值的导数为 `2 * d` |
| `'sum'` | 只含一个值的张量，值为所有平方之和 | `2 * d` |
| `'mean'` | 只含一个值的张量，值为平方和除以 `M` | `2 * d / M` |

默认平均包含特征轴和空间轴。若每个样本预测两个坐标，先把两个坐标的平方误差相加、再对样本求平均，结果会是默认值的两倍。这种目标可写成 `nn.MSELoss(reduction='none')(output, target).sum(dim=1).mean()`。

## 示例

两个样本各有两个预测值，四个误差为 `1, -2, 0, 3`。平方和为 14，均值为 3.5。求平均后，每个位置的梯度等于误差乘以 `2/4`。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
output = jt.array([[2., 1.], [4., 5.]])
target = jt.array([[1., 3.], [4., 2.]])
terms = nn.MSELoss(reduction="none")(output, target)
loss = nn.MSELoss()(output, target).sync()
assert loss.location() == "cpu"
assert list(terms.shape) == [2, 2]
assert terms.tolist() == [[1., 4.], [0., 9.]]
assert nn.MSELoss(reduction="sum")(output, target).item() == 14.
assert loss.item() == 3.5
dx = jt.grad(loss, output)
assert dx.tolist() == [[0.5, -1.], [0., 1.5]]
print(loss.item(), dx.tolist())
```

预期输出

```text
3.5 [[0.5, -1.0], [0.0, 1.5]]
```

## 常见错误

- 每个样本只预测一个数时，`(N, 1)` 的预测值与 `(N,)` 的目标值在逐元素相减时可能广播为 `(N, N)`，每个预测都会和整批目标比较。先用 `target.reshape((-1, 1))` 对齐，并检查两边形状。
- 变长序列的填充位置也会计入默认分母。若要忽略填充，先取 `'none'`，按有效元素掩码求和，再除以有效元素数。掩码需覆盖全部特征，且有效元素数应大于零。
- 训练时用损失张量计算[梯度](grad.md)。`.item()` 取出的 Python 数值只适合记录和显示。
