# torch.nn.ModuleDict

`class torch.nn.ModuleDict(modules=None)`

<!-- implementation -->

用字符串名称注册一组子模块。多个任务共用一份输入特征、但各自需要不同预测头时，可以按任务名称选择要运行的模块。把容器作为父模块属性保存后，子模块参数会随父模块一起参与遍历和保存。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `modules` | 映射、键值对序列或 None | `None` | 初始模块集合。键为字符串名称，值为已经构造的模块。省略时创建空容器。 |

## 访问与更新

使用 `heads[name](x)` 调用选中的子模块。返回值、输入形状和类型要求由该模块决定。容器本身没有为多条分支定义统一的前向运算。需要按位置选层时可用 [ModuleList](torch-module-list.md)。

- `heads[name] = layer` 注册或替换一个模块。`update` 可批量添加名称和模块。已有键被替换后保留原顺序。
- 遍历容器得到名称。`keys()`、`values()` 和 `items()` 返回随容器内容变化的视图。使用 `del heads[name]` 删除，或用 `pop(name)` 取出并删除已有模块。
- 当前原生 `jittor.nn` 未提供同名类。Torch 兼容层通过模块属性保存子模块，建议使用非空、无点号且不与 `items`、`training` 等现有属性冲突的名称。读取不存在的普通键会抛出 `KeyError`。

## 示例

为同一个输入注册两个分支。添加新分支后，已有的键视图会包含它。按名称选用线性层时，结果只含一个分数。

```python
from jittor.compat.shim import activate
activate()
import torch

heads = torch.nn.ModuleDict({"features": torch.nn.Identity()})
names = heads.keys()
heads["score"] = torch.nn.Linear(2, 1, bias=False, device="cpu")
with torch.no_grad():
    heads["score"].weight.copy_(torch.tensor([[2., -1.]], device="cpu"))
x = torch.tensor([[5., 3.]], device="cpu")
y = heads["score"](x)
assert y.sync().location() == "cpu" and y.item() == 7.
assert list(names) == ["features", "score"]
assert heads["features"](x).tolist() == [[5., 3.]]
assert "score.weight" in heads.state_dict()
print(list(names), y.item())
```
