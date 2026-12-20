# jittor.array

`jittor.array(data, dtype=None)`

<!-- implementation -->

把 Python 数据、NumPy 数组或已有张量转成一个 `jt.Var`。例如，读入两条样本时，可以把特征矩阵转成 `float32` 参与计算，把含大整数的样本编号单独放进 `int64` 张量。一个张量的所有元素共用同一种类型。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `data` | 数值、list、tuple、NumPy 数值或 ndarray、jt.Var 等 | 必填 | 元素的实际值。嵌套序列的各行应等长。`range`、生成器、`map`、`filter`、`zip` 和张量的 `shape` 会先转成列表，迭代器会被一次性消耗。 |
| `dtype` | str、Jittor 类型转换函数、NanoString 或 None | `None` | 省略时根据输入推断。可指定 `"float32"`、`jt.float32`、`"int64"`、`"bool"` 等。传入已有张量时，显式指定类型会对它执行类型转换。 |

## 返回值与形状

返回一个 [jt.Var](../var.md)。`x.shape` 给出各维长度，`x.numel()` 给出元素总数，`x.dtype` 给出实际类型。默认设置下，以下输入会产生不同的形状或类型。

| `data` | 形状 | 类型 | 说明 |
|---|---|---|---|
| `3` | `()` | `int32` | 零维标量，有一个元素 |
| `[3]` | `(1,)` | `int32` | 长度为 1 的向量，可沿第 0 维索引 |
| `[[1, 2], [3, 4.5]]` | `(2, 2)` | `float32` | 整数和浮点数统一成浮点类型 |
| `np.zeros((2, 3), dtype=np.uint8)` | `(2, 3)` | `uint8` | 保留图像像素类型 |
| `np.array([1.5], dtype=np.float64)` | `(1,)` | `float32` | 默认对双精度输入进行转换 |

`jt.array((2, 3))` 的内容是两个整数，形状为 `(2,)`。要创建两行三列的全零矩阵，用 `jt.zeros((2, 3))`。读取单个元素用 `x.item()`，检查一组值用 `x.tolist()` 或 `x.numpy()`。读取数值会等待所需的计算完成。

## 精度与数据共享

- **大整数和双精度。** 默认开启 `auto_convert_64_to_32`，NumPy 的 `int64`、`float64` 数组会转为 `int32`、`float32`。Python 整数标量超过有符号 32 位范围时可推断成 `int64`，但放进列表后推断规则会变。需要精确保存编号或双精度数据时，在第一次构造时就传 `dtype`。转换后再加宽无法恢复丢失的位。
- **混合精度。** 非张量输入指定 `"bfloat16"` 时先按 `float32` 读入再转换。启用影响数组创建的[混合精度设置](../amp.md)时，多元素浮点结果还可能按当前策略转换。标量和单元素张量跳过这一步。
- **拷贝和梯度。** 默认从 NumPy 数组复制数据。对已有张量 `x` 调用 `jt.array(x)` 时，通常会得到共享存储的新张量，求导路径仍连着 `x`。需要独立存储时用 `x.clone()`，需要切断原来的求导路径时用 `x.detach()`。要同时满足两者，用 `x.detach().clone()`。

## 示例

分别检查标量的形状、样本编号能否完整读回，以及通过 `jt.array(x)` 计算平方和后能否对原始 `x` 求导。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
scalar = jt.array(3)
vector = jt.array([3])
assert list(scalar.shape) == []
assert list(vector.shape) == [1]

ids = np.array([2**32 + 1, 2**32 + 2], dtype=np.int64)
keys = jt.array(ids, dtype="int64").sync()
assert keys.location() == "cpu"
assert str(keys.dtype) == "int64"
assert keys.tolist() == ids.tolist()

x = jt.array([[1, 2], [3, 4]], dtype="float32")
y = jt.array(x)
dx = jt.grad((y * y).sum(), x).sync()
assert dx.location() == "cpu"
assert dx.tolist() == [[2.0, 4.0], [6.0, 8.0]]
print(keys.tolist(), dx.tolist())
```

程序会打印以下两组值。第二组等于 `2 * x`。

```text
[4294967297, 4294967298] [[2.0, 4.0], [6.0, 8.0]]
```

## 常见问题

**为什么整数特征不能直接求导？** [jt.grad](grad.md) 要求目标张量为浮点或复数类型。如果特征代表连续量，构造时就指定浮点类型，再用这个张量计算损失。标签和索引通常保持整数类型。

**为什么无法从长短不同的行构造矩阵？** 稠密矩阵的每一行都要有相同的列数。先补齐短行，并保留有效长度或掩码。已有一组形状相同的张量时，用 `jt.stack(xs, dim=0)` 增加批次维并保留各输入的求导路径。
