# jittor.argmax

`jittor.argmax(x, dim, keepdims=False, keepdim=None)`

<!-- implementation -->

找出每组数据中最大元素的位置和数值。例如分类器为一个批次输出 `(batch, classes)` 的分数时，沿类别轴求最大值就能同时拿到预测类别和该类别的原始分数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。每个待归约的切片需要至少一个元素。 |
| `dim` | int 或 None | 必填 | 指定要比较的轴。`-1` 表示最后一轴；显式传 `None` 比较展平后的所有元素。 |
| `keepdims` | bool | `False` | 设为真时保留归约轴，长度变成 1，便于和原输入广播。 |
| `keepdim` | bool 或 None | `None` | 兼容拼写。非空时覆盖 `keepdims`，建议只使用一个。 |

## 返回值与形状

结果是 `(indices, values)`，两个张量的形状相同。下标从零开始，沿指定轴计数。例如输入 `(2, 3)` 沿轴 1 归约后为 `(2,)`；保留维度后为 `(2, 1)`。沿轴 0 归约则是给每列选一行。

## 示例：分类与全局最大值

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0.1, 1.0, 0.2], [1.5, 0.5, 0.25]])
labels, best = jt.argmax(scores, -1, keepdims=True)
assert labels.tolist() == [[1], [0]]
assert best.tolist() == [[1.0], [1.5]]
index, value = jt.argmax(scores, None)
assert index.item() == 3 and value.item() == 1.5
print(labels.tolist(), best.tolist(), index.item())
```

第二行的第一项位于展平后下标 3，因此全局下标不能当作类别编号。分数也不是概率。只为取得类别下标时，不必先计算 softmax。

从 PyTorch 迁移时特别注意：[兼容前端](../torch.md)的 `torch.argmax` 只返回下标；原生写法需要解包。可参考[分类教程](../../tutorials/getting_started.md)。
