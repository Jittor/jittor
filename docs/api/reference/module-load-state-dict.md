# jittor.Module.load_state_dict

`jittor.Module.load_state_dict(params) -> None`

<!-- implementation -->

把已有状态映射中的数值载入当前模型。先创建结构匹配的模块，再按路径恢复参数和持久缓冲区。若输入是文件路径，请使用 `model.load(path)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `params` | 映射 | 必填 | 键为点号分隔的路径，例如 `'encoder.weight'` 或 `'layers.0.bias'`。值可为 `jt.Var`、NumPy 数组或列表。建议预先对齐目标张量的形状和类型。 |

## 返回值和匹配规则

返回 `None`。匹配项更新到当前模型已有的张量上。训练模式、模块结构以及参数之间的共享关系由目标模型决定。若多个键对应同一个权重，应确保数值一致，否则后加载的值可能覆盖先前的结果。

原生方法只接收 `params`，没有 `strict` 选项，也不会返回不匹配键列表。默认加载行为如下。

| 情况 | 处理 |
|---|---|
| 模型有该键，输入映射缺少它 | 保留模型现有值，可用于部分加载。 |
| 输入路径在模型中找不到 | 通常记录警告并跳过。以 `num_batches_tracked` 结尾的未知路径会直接跳过。 |
| 路径指向模块或普通非张量属性 | 不能当作张量写入，可能触发断言。 |
| 匹配张量形状不同 | 收集形状错误后抛出 `RuntimeError`。`num_batches_tracked` 的标量可载入形状 `(1,)` 的计数器。 |

加载可能已修改其他匹配项后才报告错误。需要完整匹配时，请在调用前检查键集合和形状。导出时加的 `prefix` 不会自动移除。要把 `encoder.weight` 加载到 `model.encoder`，传给该子模块的键应为 `weight`。

## 示例

模型先只恢复偏置，随后在确认键和形状完整匹配后，载入 [state_dict](module-state-dict.md) 生成的独立快照。

```python
import jittor as jt

jt.flags.use_cuda = 0

def make_model(scale, shift):
    model = jt.Module()
    model.block = jt.Module()
    model.block.weight = jt.array([scale])
    model.bias = jt.array([shift])
    return model

target = make_model(1., 0.)
assert target.load_state_dict({"bias": jt.array([2.])}) is None
assert target.bias.item() == 2. and target.block.weight.item() == 1.
state = make_model(3., 4.).state_dict(to="numpy")
expected = target.state_dict()
assert set(state) == set(expected)
assert all(tuple(state[k].shape) == tuple(expected[k].shape) for k in state)
target.load_state_dict(state)
out = (target.block.weight * 2 + target.bias).sync()
assert out.location() == "cpu" and out.item() == 10.
```
