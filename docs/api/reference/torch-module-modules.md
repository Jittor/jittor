# torch.nn.Module.modules

`torch.nn.Module.modules() -> List`

<!-- implementation -->

按深度优先顺序列出当前模块以及模型树中的所有子模块。常用于统计某类层的数量、检查模式或逐层配置属性。

## 参数

无参数。只需直接子模块时可以用 `children()`。若需要模块路径或保留重复路径，使用 [`named_modules`](torch-module-named-modules.md)。

## 返回值与遍历顺序

兼容层沿用原生 [`jittor.Module.modules`](module-modules.md) 的实现，直接返回 Python 列表。列表的第一项是调用者自己，后面依次为各子树中的模块。可以直接用 `len` 和下标访问。若使用 `next`，先用 `iter(model.modules())` 取得迭代器。

- 共享的模块对象只出现一次，保留首次遇到的位置。两个独立的层即使权重相同也会分别出现。
- 列表中的对象与模型中的对象相同。替换子模块后应重新调用 `modules()` 取得当前结构。
- 参数和缓冲区属于张量，不单独占用模块条目。需要统计参数时用 [`parameters`](torch-module-parameters.md)。

## 示例：统计复用的线性层

模型在两个属性下引用同一个线性层。遍历结果包含根模块、内部容器和一个线性层。

```python
from jittor.compat.shim import activate
activate()
import torch

root = torch.nn.Module()
root.block = torch.nn.Module()
root.block.proj = torch.nn.Linear(2, 1, device="cpu")
root.shared = root.block.proj
layers = root.modules()
assert isinstance(layers, list) and len(layers) == 3
assert layers[0] is root and layers[1] is root.block
assert layers[2] is root.shared
assert layers[2].weight.numel() == 2
print(len(layers), layers[2].weight.numel())
```

```text
3 2
```
