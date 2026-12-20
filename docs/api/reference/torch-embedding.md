# torch.nn.Embedding

`class torch.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None, _freeze=False, device=None, dtype=None)`

<!-- implementation -->

把离散编号映射成可学习的向量。输入是整数索引，一个编号选择权重表中的一行。常用于将词元序列变成后续网络可处理的浮点特征。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `num_embeddings` | int | 必填 | 表的行数 V，决定可用编号的范围。 |
| `embedding_dim` | int | 必填 | 每行的特征数 D。 |
| `padding_idx` | int 或 None | `None` | 填充行编号，可用负数从末尾指定。该行不从查表操作获得梯度。 |
| `max_norm` | float 或 None | `None` | 设置后，在前向查表时将被访问且超出上限的行缩放并写回权重。 |
| `norm_type` | float | `2.0` | 计算 `max_norm` 时所用的范数阶数，默认欧氏范数。 |
| `scale_grad_by_freq` | bool | `False` | 按当前输入中各编号出现次数的倒数缩放对应的梯度贡献。 |
| `sparse` | bool | `False` | 请求稀疏梯度。通用实现仍通过索引求导，不能依赖它返回稀疏梯度张量。 |
| `_weight` | Tensor 或 None | `None` | 已有的 `(V, D)` 权重表。提供时跳过随机初始化。 |
| `_freeze` | bool | `False` | 设为 `True` 关闭权重的梯度跟踪。 |
| `device` | str、torch.device 或 None | `None` | 权重所在设备。将索引放在同一设备上。 |
| `dtype` | torch.dtype 或 None | `None` | 权重类型。默认沿用给定权重的类型或 Torch 默认浮点类型。 |

## 调用与返回

`layer(ids)` 在索引形状的末尾增加长度 D 的轴。例如形状为 `(B, T)` 的 `torch.long` 张量得到 `(B, T, D)` 的浮点特征。输入编号应满足 `0 <= id < V`。

新建权重时填充行初始化为零。加载已有表后会读取该行的实际值，因此需要零填充时应检查表中对应行。与原生 [Embedding](embedding.md) 相比，此处第四个位置参数为 `max_norm`，原生接口的第四个参数为 `dtype`。迁移代码时建议按关键字传入这两个选项。

## 示例

索引 2 出现两次，所以对所有输出求和后它的梯度为两份 1。填充行 0 虽被访问，梯度仍为零。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Embedding(3, 2, padding_idx=0, device="cpu")
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0., 0.], [1., 2.], [3., 4.]], device="cpu"))
ids = torch.tensor([[2, 0, 2]], dtype=torch.long, device="cpu")
out = layer(ids)
assert out.sync().location() == "cpu" and tuple(out.shape) == (1, 3, 2)
assert out.detach().tolist() == [[[3., 4.], [0., 0.], [3., 4.]]]
out.sum().backward()
assert layer.weight.grad.tolist() == [[0., 0.], [0., 0.], [2., 2.]]
print(layer.weight.grad.tolist())
```
