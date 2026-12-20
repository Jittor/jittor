# jittor.nn.attention.cumulative_sequence_lengths

`jittor.nn.attention.cumulative_sequence_lengths(lengths, device=None, tensor_factory=None)`

<!-- implementation -->

把各条序列的长度转成从 0 开始的累计边界。将多条序列的词元首尾相接后，第 i 条序列占用区间 `[offsets[i], offsets[i+1])`。已有切片描述时可先调用 [sequence_lengths](attention-lengths.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `lengths` | 非负整数可迭代对象 | 必填 | 每条序列各自的词元数，按打包顺序排列。负长度会触发 `ValueError`。 |
| `device` | 设备描述或 None | `None` | 仅传给自定义构造函数。省略 `tensor_factory` 时，原生张量遵循当前设备设置，单独指定此参数不会切换设备。 |
| `tensor_factory` | 可调用对象或 None | `None` | 默认用 `jt.array`。自定义函数应接受 `factory(values, dtype="int32", device=device)`，其中 values 为累计边界列表。 |

## 返回值与缓存

B 条序列默认得到形状为 `(B+1,)`、类型为 `int32` 的 `jt.Var`。首项为 0，末项等于词元总数。空序列使相邻边界相等，整批为空时结果为 `[0]`。边界单位为词元，传给变长注意力前请核对末项与实际打包的词元数，并保证总数适合 `int32`。

自定义构造函数的返回值会直接作为结果。函数按长度、设备和构造函数身份缓存结果。重复调用可能得到同一个对象，请将它当作只读元数据。若需原地调整，先复制。

## 示例

第二条序列为空，因此第二个和第三个边界都是 2。后两个词元属于第三条序列。

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
lengths = (2, 0, 2)
offsets = attention.cumulative_sequence_lengths(lengths)
assert offsets.sync().location() == "cpu" and str(offsets.dtype) == "int32"
assert tuple(offsets.shape) == (4,)
bounds = offsets.tolist()
assert bounds == [0, 2, 2, 4]
tokens = [10, 11, 20, 21]
parts = [tokens[a:b] for a, b in zip(bounds, bounds[1:])]
assert parts == [[10, 11], [], [20, 21]]
print(bounds, parts)
```
