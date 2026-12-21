# jittor.nn.CrossEntropyLoss

`class jittor.nn.CrossEntropyLoss(weight=None, ignore_index=-100, reduction='mean')`

<!-- implementation -->

对每个位置只有一个正确类别的分类任务，用模型给正确类别分配的概率衡量预测误差。将最后一层产生的原始分数（logits）直接交给损失层。若先做 softmax，损失层还会把那些概率当作分数再归一化一次。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `weight` | jt.Var 或 None | `None` | 形状 `(C,)` 的浮点类别权重。标签为 `c` 的位置使用 `weight[c]`，默认所有类别权重为 1。 |
| `ignore_index` | int 或 None | `-100` | 目标中等于此值的位置不计损失，也不参与平均。`None` 关闭忽略规则。原生函数 `nn.cross_entropy_loss` 的该参数默认是 `None`。 |
| `reduction` | str | `'mean'` | `'none'` 保留每个位置的加权损失，`'sum'` 将它们相加，`'mean'` 再除以有效位置的权重之和。 |

## 调用与返回

`criterion(output, target) → jt.Var`。`output` 是浮点分数，类别轴固定为第 1 轴，轴号从 0 开始。`target` 用 `int32` 或 `int64` 存储类别编号。除忽略值外，每个编号必须落在 `[0, C)` 内。

| 任务 | `output` | `target` 及 `'none'` 的返回形状 |
|---|---|---|
| 每个样本分类 | `(N, C)` | `(N,)` |
| 每个词元分类 | `(N, C, T)` | `(N, T)` |
| 每个像素分类 | `(N, C, H, W)` | `(N, H, W)` |

`'sum'` 和 `'mean'` 返回只含一个值的张量。训练时将它直接交给优化器，记录数值时再调用 `.item()`。

## 计算与梯度

对于一行分数 `z` 和标签 `t`，记 `m = max(z)`。先减去最大值再取指数，可避免大分数导致溢出。单行损失为 `w * (log(sum(exp(z - m))) - (z[t] - m))`，其中 `w` 为该标签对应的权重。被忽略的位置返回零，且不向分数传递梯度。

对有效行，求和模式下类别 `c` 的分数梯度为 `w * (softmax(z)[c] - 1[c == t])`，方括号内条件成立时指示值为 1，否则为 0。求平均时再除以全部有效权重之和。如果整批都被忽略或有效权重全为零，平均值出现 `0/0`。应在训练循环中跳过这样的批次。

## 示例

前两行的正确类别概率分别是 `1/2` 和 `1/4`，对应权重是 1 和 3。第三行被忽略。平均损失为 `(log(2) + 3 * log(4)) / 4`。

```python
import math
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
logits = jt.array([[0., 0.], [math.log(3.), 0.], [0., 0.]])
target = jt.array([0, 1, -100], dtype="int32")
weights = jt.array([1., 3.])
rows = nn.CrossEntropyLoss(weight=weights, reduction="none")(logits, target)
loss = nn.CrossEntropyLoss(weight=weights)(logits, target).sync()
assert loss.location() == "cpu"
assert list(rows.shape) == [3]
a, b, ignored = rows.tolist()
assert abs(a - math.log(2.)) < 1e-6
assert abs(b - 3. * math.log(4.)) < 1e-6
assert ignored == 0.
assert abs(loss.item() - (a + b) / 4.) < 1e-6
print(round(loss.item(), 5))
```

预期输出

```text
1.21301
```

## 常见错误

- [线性层](linear.md)通常给每个词元输出 `(N, T, C)`。调用前先用 `output.transpose(0, 2, 1)` 移动类别轴，直接改变形状会打乱每个词元对应的分数。
- 原生接口为每个位置读取一个整数编号。不要传独热矩阵或类别概率分布。越界编号可能在同步取值时才报错，检查数据中的填充编号是否与 `ignore_index` 一致。
