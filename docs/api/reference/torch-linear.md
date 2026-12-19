# torch.nn.Linear

`class torch.nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)`

<!-- implementation -->

对输入最后一维的每个向量应用同一组权重和偏置。例如，`torch.nn.Linear(3, 2)` 能把一批序列中每个位置的三个特征变成两个分数。批大小和序列长度可以变化，特征数必须和建层时一致。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `in_features` | int | 必填 | 每个输入向量的特征数，应为正整数。当前初始化会用它计算分母，不能传 `0`。 |
| `out_features` | int | 必填 | 每个输出向量的特征数，也就是权重矩阵的行数。 |
| `bias` | bool | `True` | 给每个输出特征加一个可训练的偏置。设为 `False` 时只做矩阵乘法，`layer.bias` 为 `None`。 |
| `device` | str、torch.device 或 None | `None` | 参数所在的设备。省略时沿用当前设备设置。可显式传 `"cpu"`，并在相同设备上创建输入。 |
| `dtype` | torch.dtype 或 None | `None` | 参数类型。默认使用 `torch.get_default_dtype()`。常规浮点运算中，请让输入与权重类型一致。 |

## 返回值与形状

构造返回一个 `Linear` 模块。调用 `layer(x)` 返回 `torch.Tensor`，计算式为 `x @ layer.weight.T + layer.bias`。关闭偏置时省去加法。层本身没有激活函数。

| 输入 `x` | 输出 | 适用场景 |
|---|---|---|
| `(in_features,)` | `(out_features,)` | 单个样本 |
| `(B, in_features)` | `(B, out_features)` | 一批样本 |
| `(B, T, in_features)` | `(B, T, out_features)` | 每个位置独立变换，保留全部前导维度 |

## 权重与初始化

- `layer.weight` 形状为 `(out_features, in_features)`，第 `j` 行决定第 `j` 个输出。`layer.bias` 启用时形状为 `(out_features,)`，在所有前导维度上广播。
- 兼容层先用 Jittor 原生层以 `float32` 初始化参数，再转换到目标类型和设备。权重和偏置都从 `[-k, k]` 均匀采样，`k = 1 / sqrt(in_features)`。因此即使指定 `torch.float64`，初始随机值也只有单精度。跨框架对照时请加载同一份参数。
- `layer.reset_parameters()` 重新采样并写入现有参数。`layer.parameters()` 提供可交给优化器的参数。如果已有独立权重和偏置，可直接调用 `torch.nn.functional.linear(x, weight, bias)`。

## 示例：将两个位置的特征映射为分数

用 [`torch.tensor`](torch-tensor.md) 创建一个批次，手动设置权重，便于逐项核对。输入为 `(a, b, c)` 时，两个分数分别是 `a + b + 0.5` 和 `b - c - 1`。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(3, 2, device="cpu", dtype=torch.float32)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1., 1., 0.], [0., 1., -1.]], device="cpu"))
    layer.bias.copy_(torch.tensor([0.5, -1.0], device="cpu"))

x = torch.tensor([[[1., 2., 3.], [4., 1., 0.]]], device="cpu")
y = layer(x)
assert tuple(y.shape) == (1, 2, 2)
assert y.sync().location() == "cpu"
scores = y.detach().tolist()
assert scores == [[[3.5, -2.0], [5.5, 0.0]]]
y.sum().backward()
assert layer.bias.grad.tolist() == [2.0, 2.0]
print(scores)
print(layer.bias.grad.tolist())
```

```text
[[[3.5, -2.0], [5.5, 0.0]]]
[2.0, 2.0]
```

两个位置共用偏置，因此对所有输出求和再调用 [`backward()`](torch-backward.md)，每个偏置会收到两份梯度。若输入存成 `(B, C, T)`，应先用 `x.transpose(1, 2)` 把特征轴 `C` 移到最后。
