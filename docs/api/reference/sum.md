# jittor.sum

`jittor.sum(x, *args, **kwargs)`

<!-- implementation -->

把全部元素或指定轴上的元素相加。常用于汇总每个样本的损失、统计掩码中有效位置的个数。方法形式 `x.sum(...)` 使用相同的归约规则。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 要相加的张量。布尔输入按真值个数求和。 |
| `*args` | 位置参数 | 空元组 | 依次指定一个轴号或一组轴号、是否保留归约轴。例如 `jt.sum(x, 1, True)`。 |
| `**kwargs` | 关键字参数 | 空字典 | 单轴用 `dim`，多轴用 `dims`。`keepdims` 默认 `False`，也接受 `keepdim`。同一选项只传一次。 |

## 调用形式与返回值

返回 `jt.Var`。省略轴或传 `dims=()` 时归约所有轴，负轴号从末尾计数。以形状为 `(B, T, D)` 的输入为例。

| 调用 | 输出形状 | 计算 |
|---|---|---|
| `jt.sum(x)` | `()` | 全部元素之和 |
| `jt.sum(x, dim=-1)` | `(B, T)` | 每个位置的特征之和 |
| `jt.sum(x, dims=(1, 2), keepdims=True)` | `(B, 1, 1)` | 每条样本的总和，保留两个归约轴 |

底层还有按位掩码指定轴的重载 `jt.sum(x, dims_mask=..., keepdims_mask=...)`，第 `i` 位对应第 `i` 轴。一般代码优先用轴号和布尔参数。

## 类型与梯度

空组的和是 0。普通布尔掩码求和得到 `int32` 计数。大整数求和时，先把输入转成 `int64` 可避免 32 位累加溢出。原生调用可写成 `jt.sum(x.int64())`，[torch.sum](torch-sum.md) 兼容接口还支持直接指定 `dtype` 和 `out`。

浮点输入的每个位置接收所属分组的上游梯度。若希望每项梯度再除以组内元素数，使用 [mean](mean.md)。

## 示例

每条样本包含两组二维特征。先对每条样本求和，再分别乘以 1 和 2，检查梯度是否按样本广播。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
totals = jt.sum(x, dims=(1, 2), keepdims=True)
loss = (totals.reshape(-1) * jt.array([1., 2.])).sum()
dx = jt.grad(loss, x)
assert totals.sync().location() == "cpu" and list(totals.shape) == [2, 1, 1]
assert totals.tolist() == [[[10.]], [[26.]]]
assert dx.tolist() == [[[1., 1.], [1., 1.]], [[2., 2.], [2., 2.]]]
assert jt.sum(x > 5).item() == 3
```
