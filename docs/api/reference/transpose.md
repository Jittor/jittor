# jittor.transpose

`jittor.transpose(x, *dim)`

<!-- implementation -->

交换或重排张量的轴。数据加载器若返回 `(batch, height, width, channels)`，而卷积要求通道在前，应把最后一轴移动到第 1 轴。只改变形状会把不同像素的值混到一起。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，维数决定可用的轴号。 |
| `*dim` | int, tuple, list | 反转轴顺序 | 两个单独的整数表示交换两轴。一个序列表示完整排列，每个轴出现一次。负数从末尾数起，`-1` 为最后一轴。 |

## 返回值

返回新的 `jt.Var`，类型和元素总数不变。完整排列中，第 i 个数指出输出的第 i 轴取自输入的哪一轴。例如 `(0, 3, 1, 2)` 保留批量并把通道提到空间维之前。

## 示例：从通道在后到通道在前

```python
import jittor as jt

jt.flags.use_cuda = 0
image = jt.array([[[[1, 10], [2, 20], [3, 30]]]])
channels = jt.transpose(image, (0, 3, 1, 2))
assert list(channels.shape) == [1, 2, 1, 3]
assert channels.tolist() == [[[[1, 2, 3]], [[10, 20, 30]]]]
restored = jt.transpose(channels, (0, 2, 3, 1))
assert restored.tolist() == image.tolist()
swapped = jt.transpose(channels, -1, -2)
assert list(swapped.shape) == [1, 2, 3, 1]
print(channels.tolist())
```

输入有三个像素，每个像素有两个通道。输出的第一组数是三个像素的第一通道。注意，`transpose(x, 0, 1)` 和 `transpose(x, (0, 1))` 不等价：前者交换，后者给出二维输入的原顺序。若下一步需要合并维度，见 [reshape](reshape.md)。
