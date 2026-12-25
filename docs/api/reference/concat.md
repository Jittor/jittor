# jittor.concat

`jittor.concat(arr, dim=0)`

<!-- implementation -->

沿已有的轴把张量依次连接起来。比如把同一批样本的文本特征和图像特征合成一张特征表，或者把不同批次的预测收集成一张结果表。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `arr` | list, tuple | 必填 | 非空张量序列。通常各项维数相同，除拼接轴外的尺寸逐一相等。建议先统一设备和类型。 |
| `dim` | int | `0` | 拼接轴。二维表中 `0` 增加行，`1` 增加列；`-1` 表示最后一轴。 |

## 返回值

返回 `jt.Var`，拼接轴的长度等于输入沿该轴的长度之和。输入 `(2, 3)` 和 `(2, 5)` 沿轴 1 拼接得到 `(2, 8)`。不能沿轴 0 拼接它们，因为此时列数必须相同。

## 示例：合并两路特征

```python
import jittor as jt

jt.flags.use_cuda = 0
text = jt.array([[1., 2.], [3., 4.]])
image = jt.array([[5.], [6.]])
features = jt.concat([text, image], dim=1)
assert features.tolist() == [[1., 2., 5.], [3., 4., 6.]]
weights = jt.array([1., 2., 3.])
dt, di = jt.grad((features * weights).sum(), [text, image])
assert dt.tolist() == [[1., 2.], [1., 2.]]
assert di.tolist() == [[3.], [3.]]
print(list(features.shape))
```

权重的前两项作用于文本特征，最后一项作用于图像特征，梯度也在相同位置分开。即使形状相符，两路数据的行也必须指向同一个样本。如果想保留输入来源为新维度，应先确认形状完全相同，再使用 [stack](stack.md)。
