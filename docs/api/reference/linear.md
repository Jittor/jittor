# jittor.nn.Linear

`class jittor.nn.Linear(in_features, out_features, bias=True)`

<!-- implementation -->

把输入最后一维的特征映射到新的特征空间。比如一批文本中，每个词有 768 个特征，要为每个词预测 10 个类别，就用 `nn.Linear(768, 10)`。它保留批量和序列长度，为每个位置输出 10 个分数。

每个位置使用同一组权重：`y = x @ weight.T + bias`。关闭偏置时只计算矩阵乘法。输出是分数，不会自动变成概率。

## 参数

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `in_features` | int | 必填 | 一个位置的输入特征数，应为正整数，必须等于 `x.shape[-1]`。它不是批量大小。 |
| `out_features` | int | 必填 | 每个位置要输出的特征数。用于分类时通常等于类别数。 |
| `bias` | bool | `True` | 每个输出特征是否额外学习一个偏移量。设为 `False` 时，层不创建偏置参数。 |

构造函数创建一个持有参数的层。把层保存在模型中，重复调用时复用同一组参数。不要在每次前向计算时重新创建它。

## 调用与返回

`layer(x) → jt.Var`。输入 `x` 是形状为 `(..., in_features)` 的张量。返回张量形状为 `(..., out_features)`，前面的维度不变。首次使用建议让输入和权重都使用 FP32。

| 输入 | 层 | 输出 | 含义 |
|---|---|---|---|
| `(32, 768)` | `Linear(768, 10)` | `(32, 10)` | 每条样本预测一次 |
| `(32, 128, 768)` | `Linear(768, 10)` | `(32, 128, 10)` | 每个词分别预测一次 |

若目标是**每句话**预测一次，第二种写法多保留了序列维度。先根据任务选出代表整句的向量，或沿序列维做考虑填充位置的汇总，再应用线性层。

## 可学习参数

- `weight`：形状 `(out_features, in_features)`，每一行对应一个输出特征。
- `bias`：形状 `(out_features,)`；禁用时属性值为 `None`。
- 构造时权重和启用的偏置都以 FP32 初始化，从以零为中心、半宽为 `1 / sqrt(in_features)` 的均匀分布取样。[初始化实现](https://github.com/Jittor/jittor/blob/7d2d4d3dd47607aea8d639d3e4d9ff5615679fc5/python/jittor/init/scaling.py#L16)

## 示例：验证所有位置共享权重

3 个样本，每个样本有 5 个位置，每个位置有 4 个输入特征。将全部输出相加作为求导目标。每个输入值都是 1，因此每个权重元素收到 `3 × 5 = 15` 份大小为 1 的贡献。这个结果不依赖随机初始化。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.Linear(4, 2, bias=False)
x = jt.ones((3, 5, 4))
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [3, 5, 2]
assert list(layer.weight.shape) == [2, 4]
assert layer.bias is None
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [[15.0] * 4, [15.0] * 4]
print(list(y.shape), dw.tolist())
```

输出：

```text
[3, 5, 2] [[15.0, 15.0, 15.0, 15.0], [15.0, 15.0, 15.0, 15.0]]
```

如果最后一维不匹配，先对照 `x.shape[-1]` 和 `layer.in_features`。例如给 `Linear(4, 2)` 输入 `(3, 4, 5)`，它读到的是 5 个特征。若实际特征轴在中间，应先交换轴；直接改变形状可能破坏每个位置的特征组合。

## 相关接口

已有权重并希望与其他层共享时，见[函数式接口](../functional.md)。把输出分数用于分类的步骤见[从坐标预测类别](../../tutorials/getting_started.md)。已有 PyTorch 模型可对照 [Torch 兼容层](../torch-nn.md)。
