# jittor.nn.attention.sequence_lengths

`jittor.nn.attention.sequence_lengths(layout)`

<!-- implementation -->

把一批序列的起止位置转换为各自的长度。适合从已有切片描述中提取有效词元数，再为变长注意力构造边界。此函数只读取区间信息，不会访问或移动词元数据。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `layout` | 可迭代对象 | 必填 | 每项为 Python 切片或 `(start, stop)` 对。下标从 0 开始，包含起点、排除终点。 |

## 返回值与区间约束

返回 Python 整数元组，顺序与输入一致。第 i 项为 `stop - start`，相等的起止位置得到 0。空输入得到 `()`。

- 切片可省略起点，此时按 0 计算。必须给出终点，步长只能是 1 或省略。函数没有收到原数据，无法推断 `slice(3, None)` 的长度。
- 每项都须满足 `0 <= start <= stop`。负下标、逆序区间或非单位步长会触发 `ValueError`。
- 只逐项计算长度，不检查各区间之间是否有间隙、重叠或超出实际数据范围。调用 [cumulative_sequence_lengths](attention-cumulative-lengths.md) 得到的是这些序列紧密拼接后的偏移，原始起点不会保留。

## 示例

原数据在索引 2 和 3 处有间隙。分别取前两个词元、三个后续词元和一个空片段，核对打包后的长度与元素顺序。

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
layout = [slice(None, 2), (4, 7), slice(7, 7)]
lengths = attention.sequence_lengths(layout)
assert lengths == (2, 3, 0)
tokens = jt.array([10, 11, 0, 0, 20, 21, 22])
packed = jt.concat([tokens[:2], tokens[4:7]], dim=0)
assert packed.sync().location() == "cpu"
assert packed.shape[0] == sum(lengths)
assert packed.tolist() == [10, 11, 20, 21, 22]
print(lengths, packed.tolist())
```
