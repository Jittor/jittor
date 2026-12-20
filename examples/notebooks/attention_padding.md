---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 让注意力忽略填充，逐条核对变长批次

把长度分别为 2 和 3 的两条序列放进一个批次。短序列的最后一项是填充值，即使它很大，也不应该改变真实位置的输出。我们用两种注意力接口完成同一件事，最后逐条去掉填充再运行一次，作为独立检查。

本课用 Jittor 的 Torch 兼容接口，在新的 CPU 进程或 Notebook 内核中运行。环境准备见[用 PyTorch API 写 Jittor](torch_compat.md)。如果还不熟悉多头张量的形状，先做[拆分与合并注意力头](torch_tensor_layout.md)。

## 从真实长度构造填充掩码

每个位置有四个特征。为了让错误容易被发现，填充向量的四个值都设成 8。掩码通过位置和长度比较得出。实际特征可能恰好为零，不能用数值判断它是否有效。

```{code-cell} ipython3
import numpy as np
from jittor.compat.shim import activate
activate()
import torch
from torch import nn
import torch.nn.functional as F

data = np.array([
    [[1, 0, 0, 2], [0, 1, 1, 0], [8, 8, 8, 8]],
    [[1, 1, 0, 0], [0, 2, 2, 0], [2, 0, 0, 1]],
], dtype=np.float32)
lengths = np.array([2, 3])
pad = np.arange(data.shape[1])[None, :] >= lengths[:, None]
x = torch.tensor(data, device="cpu")
blocked = torch.tensor(pad, dtype=torch.bool, device="cpu")
print(blocked.tolist())
```

第一行应为 `[False, False, True]`，第二行全部为 `False`。我们把这个张量叫作 `blocked`，提醒自己它标记的是需要排除的键。

## 让多头模块返回权重

两个头各处理两个特征。将 Q、K、V 的三个投影和最后的输出投影都设为单位矩阵，把偏置和随机丢弃关闭。这样可以把输入直接用于下一步的 NumPy 对照。训练真实模型时通常让这些投影参与学习。

```{code-cell} ipython3
batch, steps, channels = data.shape
heads = 2
width = channels // heads
layer = nn.MultiheadAttention(channels, heads, bias=False, batch_first=True,
                              dropout=0.0, device="cpu")
identity = torch.eye(channels, device="cpu")
with torch.no_grad():
    layer.in_proj_weight.copy_(torch.cat([identity] * 3, dim=0))
    layer.out_proj.weight.copy_(identity)
layer.eval()
with torch.no_grad():
    output, weights = layer(x, x, x, key_padding_mask=blocked,
                            need_weights=True, average_attn_weights=False)
assert tuple(output.shape) == (2, 3, 4)
assert tuple(weights.shape) == (2, 2, 3, 3)
print(weights[0, 0].numpy().round(3))
```

`batch_first=True` 让输入和输出按批次、位置、特征排列。`average_attn_weights=False` 保留头轴，权重形状为 `(批量, 头数, 查询数, 键数)`。打印出来的是第一条序列第一个头的权重，最后一列应该全为零。

## 用 NumPy 核对掩码作用在哪根轴

为每个头计算点积，除以每头宽度的平方根。把填充掩码展开成 `(B, 1, 1, S)`，这样每个头、每个查询都将相同的键排除在外。每条序列都至少有一个真实位置，保证每一行都能正常归一化。

```{code-cell} ipython3
split = data.reshape(batch, steps, heads, width).transpose(0, 2, 1, 3)
scores = split @ split.swapaxes(-1, -2) / np.sqrt(width)
scores = np.where(pad[:, None, None, :], -np.inf, scores)
mass = np.exp(scores - scores.max(-1, keepdims=True))
expected_weights = mass / mass.sum(-1, keepdims=True)
expected = (expected_weights @ split).transpose(0, 2, 1, 3).reshape(data.shape)
np.testing.assert_allclose(weights.numpy(), expected_weights, atol=1e-6)
np.testing.assert_allclose(output.numpy(), expected, atol=1e-6)
np.testing.assert_array_equal(weights.numpy()[0, :, :, 2], 0)
print(output.numpy()[0, 2].round(3))
```

为什么第一条序列最后一行的输出还有非零值？`key_padding_mask` 屏蔽的是键所在的列。最后一行的查询仍然能读取前两个有效值。若把这一行也拿来做平均，就会污染短序列的表示。

## 切换到函数接口时要反转布尔掩码

| 接口 | 掩码示例形状 | `True` 的含义 |
|---|---|---|
| `MultiheadAttention` 的 `key_padding_mask` | `(B, S)` | 屏蔽该键 |
| `scaled_dot_product_attention` 的 `attn_mask` | `(B, 1, 1, S)` | 允许读取该键 |

函数直接接收拆好头的数据。先交换位置轴和头轴，再用 `~blocked` 得到可见位置，最后合并各头。两种接口在这里应该产生完全相同的特征。

```{code-cell} ipython3
per_head = x.view(batch, steps, heads, width).transpose(1, 2)
allowed = (~blocked).view(batch, 1, 1, steps)
with torch.no_grad():
    per_head_output = F.scaled_dot_product_attention(
        per_head, per_head, per_head, attn_mask=allowed, dropout_p=0.0)
    merged = per_head_output.transpose(1, 2).reshape(batch, steps, channels)
np.testing.assert_allclose(merged.numpy(), expected, atol=1e-6)
print(tuple(allowed.shape), tuple(merged.shape))
```

这里只反转布尔掩码。浮点掩码会加到分数上，通常用 0 保留，用负无穷排除。它不适用上面的布尔取反。若还要禁止读取未来位置，可把布尔可见矩阵与[因果注意力掩码](causal_attention.md)取交集。

## 求平均时只统计有效查询

先把无效查询对应的输出置零，再除以各自的真实长度。若只置零再对长度为 3 的轴求平均，第一条序列会被额外乘以 2/3。

```{code-cell} ipython3
assert np.any(np.abs(output.numpy()[pad]) > 0)
clean = output.masked_fill(blocked.unsqueeze(-1), 0.0)
count = (~blocked).sum(dim=1, keepdim=True)
pooled = clean.sum(dim=1) / count
np.testing.assert_array_equal(clean.numpy()[pad], 0)
print(pooled.numpy().round(3))
```

`blocked.unsqueeze(-1)` 的形状为 `(2, 3, 1)`，最后一个轴会广播到四个特征。`keepdim=True` 让分母保持 `(2, 1)`，每一行都除以自己的有效长度。如果允许长度为零的输入，需要为它单独定义规则，避免除以零。

## 去掉填充后，结果应该相同

按原始长度逐条截取，再运行同一个模块。这时没有填充，既不需要掩码，也不需要手动修正平均值。我们分别核对每个有效位置和每条序列的汇总向量。

```{code-cell} ipython3
with torch.no_grad():
    for i, length in enumerate(lengths.tolist()):
        row = x[i:i + 1, :length]
        alone, _ = layer(row, row, row, need_weights=False)
        np.testing.assert_allclose(alone.numpy(), output.numpy()[i:i + 1, :length], atol=1e-6)
        np.testing.assert_allclose(alone.mean(dim=1).numpy(), pooled.numpy()[i:i + 1], atol=1e-6)
print("batched and unpadded results agree")
```

若逐位置输出不一致，先检查键的屏蔽方向、广播轴和随机丢弃。若只有汇总向量不同，检查是否遗漏了查询掩码或把填充也计入了分母。
