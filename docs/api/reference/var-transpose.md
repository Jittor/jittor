# jittor.Var.transpose

`jittor.Var.transpose(x, *dim)`

<!-- implementation -->

交换张量中的两个轴。例如批量矩阵 `x` 形状为 `(B, M, N)`，使用 `x.transpose(-2, -1)` 逐个转置矩阵，保留第 0 轴的批次。对应的函数调用是 [jt.transpose(x, -2, -1)](transpose.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.transpose(...)` 时自动传入。 |
| `*dim` | int、tuple 或 list | 反转全部轴 | 两个独立整数指定交换的轴。一整个序列指定完整排列。负轴号以最后一轴为 `-1`。 |

## 返回值与调用方式

返回调换轴后对应的 `jt.Var`，数据类型和元素总数不变。以形状 `(2, 3, 4)` 为例。

| 调用 | 输出形状 | 操作 |
|---|---|---|
| `x.transpose(0, 1)` | `(3, 2, 4)` | 交换前两轴 |
| `x.transpose(-2, -1)` | `(2, 4, 3)` | 交换最后两轴 |
| `x.transpose()` | `(4, 3, 2)` | 反转所有轴，批次轴也会移动 |
| `x.transpose((1, 2, 0))` | `(3, 4, 2)` | 按完整排列移动全部轴 |

同样的两轴交换两次会恢复原顺序。对复数矩阵，单纯交换轴保留元素的复数值，需要共轭转置时再调用 `.conj()`。若后续计算要求连续内存，可用 [contiguous](var-contiguous.md)。改变轴顺序后，重新解释形状无法替代逆转置。

## 示例

两条序列各有两个时间步和三个特征。将最后两轴交换得到每个特征随时间的值，再检查反向交换和无参数调用。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
features = x.transpose(-2, -1).sync()
assert features.location() == "cpu"
assert list(features.shape) == [2, 3, 2]
assert features.tolist()[1] == [[7, 10], [8, 11], [9, 12]]
assert features.transpose(1, 2).tolist() == x.tolist()
assert list(x.transpose().shape) == [3, 2, 2]
```
