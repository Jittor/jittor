# jittor.nn.ReLU

`class jittor.nn.ReLU(inplace=False)`

<!-- implementation -->

逐元素应用修正线性单元 `y = max(0, x)`。负值变为 0，正值保持不变。常放在两个[线性层](linear.md)之间引入非线性，让第二层能根据第一层的输出是否为正作出不同响应。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `inplace` | bool | `False` | 兼容参数。原生实现始终返回新张量，保留输入。传 `True` 时，前向调用会触发 `UserWarning`，同一进程对该参数只提醒一次。 |

## 调用与返回

`layer(x) → jt.Var`。可传入任意形状的浮点张量，例如 `(N, D)` 的特征矩阵或 `(N, C, H, W)` 的特征图。输出形状与输入一致，每个元素独立计算。层没有可学习参数或累计统计量，训练和评估使用相同的公式。

反向传播时，正输入位置的上游梯度原样传回，负输入位置的梯度为 0。函数在零点没有唯一导数，Jittor 在该处取梯度 0。如果某个单元对所有样本的输入都小于或等于 0，这条路径就无法为它提供梯度。需要为负值保留斜率时，可选用 [`nn.LeakyReLU`](../nn.md)。

## 示例

对输出求和后，每个位置的上游梯度都是 1。只有最后一个输入为正，因此只有它的梯度为 1。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.ReLU()
x = jt.array([-2.0, 0.0, 3.0])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [3]
assert y.tolist() == [0.0, 0.0, 3.0]
assert x.tolist() == [-2.0, 0.0, 3.0]
dx = jt.grad(y.sum(), x)
assert dx.tolist() == [0.0, 0.0, 1.0]
print(y.tolist(), dx.tolist())
```

输出依次为激活值和输入梯度。

```text
[0.0, 0.0, 3.0] [0.0, 0.0, 1.0]
```

如果下一层仍然读到了负数，检查是否使用了返回值。即使设置了 `inplace=True`，单独写 `layer(x)` 也不会改写 `x`。请写 `x = layer(x)` 或使用函数形式 `x = nn.relu(x)`。求导方式见 [jt.grad](grad.md)。
