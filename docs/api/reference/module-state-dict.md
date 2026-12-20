# jittor.Module.state_dict

`jittor.Module.state_dict(to=None, recurse=True, destination=None, prefix='', keep_vars=None)`

<!-- implementation -->

按名称导出参数和持久缓冲区。默认结果方便检查当前模型或立即传给 [load_state_dict](module-load-state-dict.md)。若要在后续训练中保留某一步的数值，使用 `model.state_dict(to='numpy')` 取得独立数组。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `to` | str 或 None | `None` | 默认返回原生张量。`'numpy'` 导出 NumPy 数组，`'torch'` 通过 `torch.from_numpy` 转换，需可导入 `torch`。 |
| `recurse` | bool | `True` | 默认包含子模块。`False` 仅导出当前模块直接持有的参数和持久缓冲区。 |
| `destination` | 可更新的映射或 None | `None` | 指定后将状态写入该映射并返回它。已有同名键会被覆盖，其他键保留。 |
| `prefix` | str | `''` | 直接拼在每个键之前。若要用点分隔，请在前缀末尾写出点号，例如 `'encoder.'`。 |
| `keep_vars` | bool 或 None | `None` | 默认或 `True` 保留原张量。显式传 `False` 会先对普通张量调用 `detach()`，然后再执行 `to` 指定的转换。 |

## 返回值与快照

默认返回 `OrderedDict`。键是相对模块路径，例如 `block.weight`。共享参数在每个登记路径下都保留一项，而 [named_parameters](module-named-parameters.md) 只列出第一项。非持久缓冲区、预留的 `None`、训练模式和优化器状态不在默认导出内容中。

默认字典的值引用导出时的张量对象，原地更新可能改变读到的值。给模块属性重新绑定另一个张量时，旧字典仍持有原对象。`keep_vars=False` 切断求导关系，[detach](var-detach.md) 的结果仍可能共享存储。需要独立的原生张量时，可对各项调用 `v.detach().clone()`。

## 示例

分别保留默认字典和 NumPy 快照，再更新参数。另用前缀把本层状态加入已有的映射中。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.weight = jt.array([2., 3.])
model.register_buffer("center", jt.array([1., 1.]))
live = model.state_dict()
snapshot = model.state_dict(to="numpy")
assert live["weight"] is model.weight
model.weight.assign(jt.array([5., 7.]))
assert live["weight"].sync().location() == "cpu"
assert live["weight"].tolist() == [5., 7.]
assert snapshot["weight"].tolist() == [2., 3.]
entries = {"step": 4}
result = model.state_dict(destination=entries, prefix="encoder.", recurse=False)
assert result is entries and set(entries) == {"step", "encoder.weight", "encoder.center"}
```
