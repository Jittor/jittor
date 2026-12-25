# jittor.nn.Embedding

`class jittor.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, dtype='float32', max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None, _freeze=False, device=None)`

<!-- implementation -->

把词元、类别等离散编号映射为可学习的向量。词表有 `V` 行，每行 `D` 个特征。查询编号 `i` 直接取 `weight[i]`，同一编号在不同位置共享同一行。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `num_embeddings` | int | 必填 | 表的行数 `V`，应包括填充符等特殊编号。最大有效编号为 `V - 1`。 |
| `embedding_dim` | int | 必填 | 每行的特征数 `D`，也是输出新增的末轴长度。 |
| `padding_idx` | int 或 None | `None` | 该行不接收本次查表的梯度。允许 `[-V, V-1]`，负值加 `V` 后存储。 |
| `dtype` | str、数据类型或 None | `'float32'` | 新建表的浮点类型。`None` 按 FP32 处理。提供 `_weight` 时沿用传入表的类型。 |
| `max_norm` | float 或 None | `None` | 若设置，在查表前原地缩小范数超过上限的被查询行。 |
| `norm_type` | float | `2.0` | `max_norm` 使用的范数阶数。默认按欧氏长度计算。 |
| `scale_grad_by_freq` | bool | `False` | 反向传播时，将每行的梯度贡献除以该编号在本次输入中出现的次数。 |
| `sparse` | bool | `False` | 请求稀疏梯度。原生通用实现仍通过索引求导，不保证返回稀疏张量。 |
| `_weight` | jt.Var、类数组对象或 None | `None` | 传入形状 `(V, D)` 的完整表。传入 `jt.Var` 时直接复用，调用者需自行核对形状。 |
| `_freeze` | bool | `False` | 关闭表的梯度。传入共享的 `jt.Var` 时，该选项也影响原对象的梯度开关。 |
| `device` | 设备标识或 None | `None` | 兼容参数。原生构造函数未用它搬移表或选择设备。 |

## 调用与返回

`layer(x) → jt.Var`。用 `int32` 或 `int64` 的 `jt.Var` 传入编号，取值在 `[0, V)` 内。输入形状为 `(N, T)` 时，输出形状为 `(N, T, D)`，每个位置仍独立保留。输入为 `(N,)` 时得到 `(N, D)`。即使构造时用 `padding_idx=-1`，输入中也应使用归一化后的编号 `V - 1`。

编号用于寻址，梯度流向表中被读取的行。默认情况下，同一行被多次读取时，各次的梯度相加。打开 `scale_grad_by_freq` 后，前向值不变，反向使用这些贡献的平均值。

## 初始化与原地修改

新建表从标准正态分布取样，并将指定的填充行置零。若已有二维表，可用 `nn.Embedding.from_pretrained(table, freeze=False)` 复制 `jt.Var` 并继续训练，省略 `freeze` 时默认冻结。加载已有表会保留填充行的原值，因此屏蔽梯度并不保证输出是零向量。对变长序列求平均时，还要按有效位置计数。

`max_norm` 的缩放不参与求导，但会写回表。例如 `max_norm=1.0` 时，查询到的 `[3, 4]` 会变成 `[0.6, 0.8]`，未查询的行保持原样。冻结梯度也允许这次写回。若表必须保持不变，请保留 `max_norm=None`。

## 示例

表中第 0 行是非零的填充向量，第 1 行出现两次。对输出求和再求导，填充行和未查询的第 2 行梯度都为零，第 1 行每个元素的梯度为 2。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
table = jt.array([[8., 9.], [2., 3.], [4., 5.]])
layer = nn.Embedding.from_pretrained(table, freeze=False, padding_idx=0)
ids = jt.array([[1, 0, 1]], dtype="int32")
y = layer(ids).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 3, 2]
assert y.tolist() == [[[2., 3.], [8., 9.], [2., 3.]]]
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [[0., 0.], [2., 2.], [0., 0.]]
print(dw.tolist())
```

预期输出

```text
[[0.0, 0.0], [2.0, 2.0], [0.0, 0.0]]
```

## 相关接口

已有表且只需查表时，见[函数式接口](../functional.md)中的 `nn.embedding`。对每个位置预测类别时，可接[线性层](linear.md)。
