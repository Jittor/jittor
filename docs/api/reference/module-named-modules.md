# jittor.Module.named_modules

`jittor.Module.named_modules()`

<!-- implementation -->

列出模块树中的每条模块路径及对应对象。可用 `dict(model.named_modules())` 按路径查找子层，再读取配置或切换该层的模式。

## 参数

无需参数。

## 返回值和路径

返回 `(name, module)` 列表。第一项为 `('', model)`，空字符串表示调用者自身。普通子模块按属性名生成路径，层级之间使用点号。`jt.nn.Sequential` 中按位置加入的层通常使用 `'0'`、`'1'` 等编号。从子模块重新调用此方法时，路径相对于该子模块。

当前原生实现按路径列出模块。两个属性指向同一子模块时，两个路径都可以出现，而且对象相同。如果要给每个对象做一次初始化或统计唯一模块数量，使用按对象去重的 [modules](module-modules.md)。

模块路径和参数路径有不同的终点。例如 `encoder.proj` 对应一个层，`encoder.proj.weight` 才是该层的权重，可用 [named_parameters](module-named-parameters.md) 查看。只需要直接子层的名称时使用 `named_children()`。

## 示例

从根模块按路径找到一个共享层，检查两条路径的对象身份和调用结果。然后从子树重新列出相对路径。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.encoder = jt.Module()
model.encoder.act = jt.nn.ReLU()
model.shared = model.encoder.act
paths = dict(model.named_modules())
assert paths[""] is model
assert paths["encoder.act"] is paths["shared"]
assert set(dict(model.encoder.named_modules())) == {"", "act"}
assert len(paths) == 4 and len(model.modules()) == 3
out = paths["encoder.act"](jt.array([-2., 0., 3.])).sync()
assert out.location() == "cpu" and out.tolist() == [0., 0., 3.]
```
