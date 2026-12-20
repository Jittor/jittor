# torch.nn.Dropout

`class torch.nn.Dropout(p=0.5, inplace=False, *a, **k)`

<!-- implementation -->

训练时随机将部分元素置零，并放大保留的元素，使其期望值不变。评估时直接使用输入值。常用于全连接层之间或序列特征上。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `p` | float | `0.5` | 每个元素被置零的概率，范围为 `[0, 1]`。 |
| `inplace` | bool | `False` | 训练且 p 大于 0 时是否将结果写回输入。需要保留输入或参与反向传播时建议关闭。 |
| `*a` | 额外位置参数 | 无 | 传给原生初始化方法。一般省略，避免与模式和原地更新选项混淆。 |
| `**k` | 额外关键字参数 | 无 | 转发给原生初始化方法。兼容层允许 `is_train` 指定初始模式，常规代码使用 `train()` 和 `eval()`。 |

## 调用与返回

`layer(x)` 返回形状与类型相同的张量，通常输入为浮点特征。训练时若 `0 < p < 1`，保留的元素乘以 `1/(1-p)`。每次调用重新采样，不能要求小张量恰好有指定比例的零。`p=0` 保留所有元素，`p=1` 在训练时将有限输入全部置零。

Torch 兼容层默认进入训练模式，第二个位置参数为 `inplace`。原生 [Dropout](dropout.md) 的第二个参数是 `is_train`，默认关闭训练。用 `torch.no_grad()` 只会关闭梯度记录，推理前还应调用 `model.eval()`。

## 示例

把丢弃概率设为 1，确定性地比较训练模式与评估模式。关闭原地写入后，原张量保持不变。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Dropout(p=1.0)
x = torch.tensor([[1., -2.]], device="cpu")
assert layer.training
with torch.no_grad():
    training = layer(x)
assert training.sync().location() == "cpu"
assert training.tolist() == [[0., 0.]]
layer.eval()
evaluation = layer(x)
assert evaluation.tolist() == x.tolist() == [[1., -2.]]
print(training.tolist(), evaluation.tolist())
```
