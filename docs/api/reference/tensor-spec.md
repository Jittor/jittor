# jittor.kernels.TensorSpec

`class jittor.kernels.TensorSpec(shape, dtype='float32')`

<!-- implementation -->

描述外部内核需要写入的一个新输出。将它放在 [triton_call](triton-call.md) 的输出指针位置，Jittor 会根据输入所在设备安排存储分配。创建描述对象本身可以在 CPU 上完成，不需要启动内核。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `shape` | 整数序列 | 必填 | 输出各轴的长度，按逻辑顺序给出。每一项都要是确定的非负整数。`-1`、布尔值和浮点数会引发 `ValueError`。 |
| `dtype` | 字符串或可转换成类型名的对象 | `'float32'` | 输出元素类型，例如 `'float16'`。要沿用输入类型可传 `x.dtype`。类型名转换成字符串保存，构造成功不能保证所选后端支持该类型。 |

## 返回值与分配时机

返回不可变的 `TensorSpec` 实例，`shape` 为元组，`dtype` 为字符串。它本身没有数据。调用外部内核时，每个描述对应一个独立的连续输出，内核应写满所有有效位置。形状决定元素总数，实际访问下标仍由内核计算。

若内核只写部分位置，Triton 接口可用 `InitializedOutput(initial)` 从已有连续张量复制初值。若推理时要直接复用已分配的输出缓冲区，可查阅 [外部内核指南](../../notes/runtime/external-kernels.md)中的 `BoundOutput`。

## 示例

假设每行有四个特征，内核同时输出一个同形矩阵和每行的统计量。两者的形状和精度可以分别设置。

```python
import jittor as jt
from jittor.kernels import TensorSpec

jt.flags.use_cuda = 0
x = jt.ones(3, 4, dtype="float16")
matrix = TensorSpec(x.shape, x.dtype)
row_stats = TensorSpec((x.shape[0],))
assert matrix.shape == (3, 4) and matrix.dtype == "float16"
assert row_stats.shape == (3,) and row_stats.dtype == "float32"
assert TensorSpec([3, 0]).shape == (3, 0)
try:
    TensorSpec((3, -1))
except ValueError as error:
    assert "nonnegative" in str(error)
else:
    raise AssertionError("Expected a concrete output shape")
print(matrix.shape, row_stats.shape)
```

预期输出为 `(3, 4) (3,)`。实际分配和写入多个输出的例子见 [triton_call](triton-call.md)。
