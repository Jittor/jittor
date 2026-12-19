# torch.nn.Module.named_modules

`torch.nn.Module.named_modules(memo=None, prefix='', remove_duplicate=True)`

<!-- implementation -->

遍历模块树中的路径和模块对象。用它可以定位需要修改的层，或确认多个名称是否指向同一子模块。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `memo` | set 或 None | `None` | 默认创建新的集合。开启去重时跳过集合中已有的模块对象，并将本次访问的对象加入集合。集合元素为模块本身。 |
| `prefix` | str | `''` | 根模块的输出名称。非空时子模块路径自动加上此前缀和一个点。 |
| `remove_duplicate` | bool | `True` | 默认同一个模块只报告首次遇到的路径。设为 `False` 时保留共享模块的各条路径，此时不使用 `memo`。 |

## 返回值与路径

返回产生 `(name, module)` 的迭代器，按深度优先顺序先访问父模块再访问子模块。默认根模块的名称为空字符串，嵌套属性路径如 `encoder.proj`。传入 `prefix="net"` 后对应的名称为 `net` 和 `net.encoder.proj`。前缀只影响输出的名称。

传入共享的 `memo` 可以在多次遍历中跳过已访问的对象。迭代器消耗完后需重新调用该方法。若只需要去重后的对象列表，可用 [`modules`](torch-module-modules.md)。参数路径则由 [`named_parameters`](torch-module-named-parameters.md) 提供。

## 示例：检查共享模块的两条路径

先通过 `memo` 记录去重后的访问结果，再关闭去重检查两个名称是否指向同一层。

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.first = torch.nn.Linear(1, 1, device="cpu")
model.second = model.first
seen = set()
unique = list(model.named_modules(memo=seen, prefix="net"))
assert [name for name, layer in unique] == ["net", "net.first"]
assert seen == {model, model.first}
paths = dict(model.named_modules(remove_duplicate=False))
assert paths[""] is model and paths["first"] is paths["second"]
assert sorted(paths) == ["", "first", "second"]
print(sorted(paths))
```

```text
['', 'first', 'second']
```
