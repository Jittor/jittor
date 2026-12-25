# jittor.Module.named_parameters

`jittor.Module.named_parameters(recurse=True) -> List[Tuple[str, jittor.jittor_core.Var]]`

<!-- implementation -->

列出每个参数及其相对路径。适合核对优化器分组、定位某一层的权重或检查共享参数有没有被重复计数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `recurse` | bool | `True` | 默认递归查找子模块，并把子模块路径加在参数名前。设为 `False` 只列当前模块直接拥有的参数。 |

## 返回值和路径

返回 `(name, parameter)` 二元组的列表，参数对象及顺序与 [parameters](module-parameters.md) 一致。路径相对调用者生成，例如 `model` 看到 `encoder.weight`，`model.encoder` 只看到 `weight`。调用不会改写张量自身的名称。

同一张量对象只保留遍历到的第一个路径。两个值相等但独立创建的张量仍是两个参数。若要核对检查点中的全部别名，使用 [state_dict](module-state-dict.md)。持久缓冲区也会出现在状态字典中，可通过 [named_buffers](module-named-buffers.md) 单独查看。

## 示例

输入和输出层共用一组权重。按参数名统计时只出现首次访问的路径，导出状态时两个路径都存在。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.encoder = jt.Module()
model.decoder = jt.Module()
model.encoder.weight = jt.array([2., 5.])
model.decoder.weight = model.encoder.weight
params = dict(model.named_parameters())
assert list(params) == ["encoder.weight"]
assert model.named_parameters(recurse=False) == []
assert dict(model.decoder.named_parameters())["weight"] is params["encoder.weight"]
assert set(model.state_dict()) == {"encoder.weight", "decoder.weight"}
weight = params["encoder.weight"].sync()
assert weight.location() == "cpu" and weight.tolist() == [2., 5.]
```
