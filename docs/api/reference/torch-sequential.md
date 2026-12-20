# torch.nn.Sequential

`class torch.nn.Sequential(*args)`

<!-- implementation -->

按注册顺序串联模块。调用 `model(x)` 时，第一个模块处理 x，后续每个模块接收前一个模块的完整返回值。适合把线性层、激活函数等组合成固定的处理流程。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 模块或有序映射 | 无 | 可依次传入模块实例，或传入一个 `collections.OrderedDict` 为子模块命名。省略时创建空容器。 |

## 调用与返回

`model(x)` 返回最后一个模块的结果。空容器原样返回输入。相邻模块的形状、类型与设备要匹配。如果某一步返回元组，下一步会将元组作为一个参数接收。需要拆包、残差连接或分支时，可在自定义模块的 `forward` 中显式调度 [ModuleList](torch-module-list.md)。

兼容层沿用原生 [Sequential](sequential.md) 的容器实现，也接受列表或生成器。跨框架代码可以用 `torch.nn.Sequential(*layers)` 展开列表。默认子模块按 `0`、`1` 等编号，传入有序映射时保留自定义名称。切片会复用已有子模块，修改切片中某一层的权重也会影响原模型。

## 示例

第一层计算两个输入之差，第二层将负数截为零。通过名称检查注册的权重，通过切片读取激活之前的结果。

```python
from jittor.compat.shim import activate
activate()
import torch

from collections import OrderedDict

model = torch.nn.Sequential(OrderedDict([
    ("difference", torch.nn.Linear(2, 1, bias=False, device="cpu")),
    ("positive", torch.nn.ReLU()),
]))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1., -1.]], device="cpu"))
x = torch.tensor([[5., 2.], [1., 4.]], device="cpu")
y = model(x)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1)
assert "difference.weight" in model.state_dict()
assert model[:1](x).detach().tolist() == [[3.], [-3.]]
assert y.detach().tolist() == [[3.], [0.]]
print(y.detach().tolist())
```
