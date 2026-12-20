# jittor.Module.modules

`jittor.Module.modules() -> List`

<!-- implementation -->

获取当前模块及其所有后代的列表。可按类型筛选层，例如统计一个模型中有多少个不同的 Dropout 层，或检查每个归一化层的训练模式。

## 参数

无需参数。

## 返回值与遍历顺序

返回 Python 列表，首项为调用者自身。默认按深度优先顺序访问，先访问父模块，再依次访问它的子树。同一模块对象即使在多个属性下登记，列表中也只出现一次。叶子模块调用此方法会得到只含自身的列表。

| 要查找的对象 | 调用 |
|---|---|
| 仅下一层的子模块 | `model.children()` |
| 含根模块的全部模块及对应路径 | [model.named_modules()](module-named-modules.md) |
| 优化器所需的参数张量 | [model.parameters()](module-parameters.md) |

列表反映已经登记的结构。普通 Python 列表内的层不会自动成为子模块。需要批量保存子层时可使用 `jt.nn.ModuleList` 或 `jt.nn.Sequential`。模块遍历顺序不一定等于前向调用顺序，同一层也可能执行多次。

## 示例

两条路径指向同一个缩放层。遍历时只统计一次，实际计算时可以反复调用。另一个缩放层嵌套在子模块中。

```python
import jittor as jt

jt.flags.use_cuda = 0

class Scale(jt.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def execute(self, x):
        return x * self.factor

model = jt.Module()
model.first = Scale(2.)
model.again = model.first
model.block = jt.Module()
model.block.last = Scale(3.)
layers = model.modules()
assert layers[0] is model and len(layers) == 4
assert len(model.children()) == 2
assert [layer.factor for layer in layers if isinstance(layer, Scale)] == [2., 3.]
x = model.first(jt.array([1., 2.]))
out = model.block.last(model.again(x)).sync()
assert out.location() == "cpu" and out.tolist() == [12., 24.]
```
