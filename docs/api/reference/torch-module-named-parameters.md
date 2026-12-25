# torch.nn.Module.named_parameters

`torch.nn.Module.named_parameters(prefix='', recurse=True, remove_duplicate=True)`

<!-- implementation -->

按路径列出模型参数。可用名称筛选要冻结的层、设置优化器参数组或定位多个层共享的权重。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `prefix` | str | `''` | 非空时，自动在前缀和参数路径之间插入点。例如 `prefix="net"` 得到 `net.head.weight`。 |
| `recurse` | bool | `True` | 默认遍历子模块。设为 `False` 仅返回当前模块直接拥有的参数。 |
| `remove_duplicate` | bool | `True` | 默认按对象身份去重，只保留遇到的第一个名称。设为 `False` 列出共享参数的全部注册路径。 |

## 返回值与名称

返回产生 `(name, parameter)` 的迭代器。名称中的点分隔各级子模块和参数名。前缀只影响本次输出，不会重命名模块属性。若要按键查找，可用 `dict(model.named_parameters())`。

结果包含冻结的参数，不含缓冲区。对自定义模块，建议将权重声明为 `torch.nn.Parameter`。无需名称时可用 [`parameters`](torch-module-parameters.md)。[`state_dict`](torch-module-state-dict.md) 会保留共享参数的所有注册路径，因此键数可能更多。

## 示例：查找共享权重的两个名称

两个属性指向同一个线性层，默认只列出一个权重。关闭去重后两个路径仍指向同一个对象。

```python
from jittor.compat.shim import activate
activate()
import torch

root = torch.nn.Module()
root.left = torch.nn.Linear(2, 1, bias=False, device="cpu")
root.right = root.left
unique = dict(root.named_parameters(prefix="net"))
paths = dict(root.named_parameters(prefix="net", remove_duplicate=False))
assert list(unique) == ["net.left.weight"]
assert paths["net.left.weight"] is paths["net.right.weight"]
assert paths["net.left.weight"].numel() == 2
print(sorted(paths))
```

```text
['net.left.weight', 'net.right.weight']
```
