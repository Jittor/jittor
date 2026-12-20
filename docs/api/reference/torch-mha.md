# torch.nn.MultiheadAttention

`class torch.nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None, self_attention=False, encoder_decoder_attention=False)`

<!-- implementation -->

为输入学习查询、键、值和输出四组投影。可以让一个查询序列读取长度不同的源序列，也可以对同一段输入做自注意力。层内部负责拆分和合并注意力头，输入无需预先增加头轴。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `embed_dim` | int | 必填 | 查询和输出的特征宽度 E，须为正整数。 |
| `num_heads` | int | 必填 | 头数 H，须为 E 的正约数。每头宽度为 `E/H`。 |
| `dropout` | float | `0.0` | 训练时注意力权重的丢弃概率，范围为 `[0, 1]`。评估时关闭。 |
| `bias` | bool | `True` | 是否为输入和输出投影添加可学习偏置。 |
| `add_bias_kv` | bool | `False` | 在源序列末尾追加一对可学习的键和值。 |
| `add_zero_attn` | bool | `False` | 在源序列末尾追加一对全零的键和值。 |
| `kdim` | int / None | `None` | 键的输入宽度 K，默认等于 E。 |
| `vdim` | int / None | `None` | 值的输入宽度 V，默认等于 E。 |
| `batch_first` | bool | `False` | 对三维输入和输出，将批量轴放在序列轴之前。 |
| `device` | 设备描述或 None | `None` | 兼容层构造参数时使用的设备。输入应放在同一设备。 |
| `dtype` | torch.dtype / None | `None` | 参数浮点类型，默认采用 Torch 默认浮点类型。 |
| `self_attention` | bool | `False` | 记录自注意力标记。调用时仍须传入查询、键和值。 |
| `encoder_decoder_attention` | bool | `False` | 记录编码器与解码器注意力标记。输入来源仍由调用者选择。 |

## 权重与缩放

兼容层复用[原生多头注意力](attention-mha.md)的计算，构造时为新建参数应用 Torch 设备与类型设置。输入宽度相同时，`in_proj_weight` 形状为 `(3*E, E)`，沿第 0 轴依次存放查询、键和值的投影。若 K 或 V 与 E 不同，三组权重分别为 `(E, E)`、`(E, K)` 和 `(E, V)`。

各头将点积乘以 `1/sqrt(E/H)`，然后应用掩码并在源轴做 softmax。加权求和之前对权重应用 dropout。各头拼接成宽度 E，再经过 `out_proj`。评估时调用 `layer.eval()`，单独使用 `torch.no_grad()` 不会切换模式。

## 前向调用

`layer(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)`

建议直接调用模块以便执行钩子。Torch 前端将默认的 `forward` 调用转交给原生 `execute`。B 为批量大小，L 为查询长度，S 为源长度。三个张量的秩必须相同。自注意力可以写成 `layer(x, x, x)`。

| 布局 | 查询 | 键 | 值 | 输出 |
|---|---|---|---|---|
| 默认 | `(L, B, E)` | `(S, B, K)` | `(S, B, V)` | `(L, B, E)` |
| `batch_first=True` | `(B, L, E)` | `(B, S, K)` | `(B, S, V)` | `(B, L, E)` |
| 无批量轴 | `(L, E)` | `(S, K)` | `(S, V)` | `(L, E)` |

## 掩码与权重

- `key_padding_mask` 形状为 `(B, S)`，无批量时为 `(S,)`。它为该样本的所有查询屏蔽指定键，不会自动清零对应查询位置的输出。
- `attn_mask` 可为共享的 `(L, S)` 或逐头设置的 `(B*H, L, S)`，无批量时后者首轴长度为 H。两种掩码中，布尔值 **True 表示屏蔽**，与[缩放点积注意力函数](torch-sdpa.md)相反。浮点掩码加到分数上，用 0 保留、负无穷屏蔽。请求权重时，每行应至少保留一个可见键。
- 传入 `is_causal=True` 时还必须显式传入因果 `attn_mask`。如果 `need_weights=False` 且没有填充掩码，实现可能直接使用因果规则并忽略掩码的具体数值。自定义屏蔽规则时应关闭这一提示。

结果为 `(output, weights)`。默认权重在头之间取平均，形状为 `(B, L, S)`。设 `average_attn_weights=False` 后为 `(B, H, L, S)`。无批量输入去掉 B。每追加一对键值，权重末轴增加 1。训练时返回的是应用 dropout 后的权重，行和未必为 1。设 `need_weights=False` 时第二个结果为 `None`。

## 示例

两个头各读取两个特征。将中间的源位置标记为填充，剩下两个位置等权。将输入、输出投影设为恒等映射后，可以直接检查每头的权重以及拼接后的四个特征。

```python
from jittor.compat.shim import activate
activate()
import torch

import numpy as np

layer = torch.nn.MultiheadAttention(4, 2, bias=False, batch_first=True, device="cpu")
identity = torch.eye(4, device="cpu")
with torch.no_grad():
    layer.in_proj_weight.copy_(torch.cat([identity] * 3, dim=0))
    layer.out_proj.weight.copy_(identity)
layer.eval()
q = torch.zeros((1, 1, 4), device="cpu")
k = torch.zeros((1, 3, 4), device="cpu")
v = torch.tensor([[[1., 2., 3., 4.], [99., 99., 99., 99.],
                   [5., 6., 7., 8.]]], device="cpu")
padding = torch.tensor([[False, True, False]], device="cpu")
out, w = layer(q, k, v, key_padding_mask=padding, average_attn_weights=False)
assert out.sync().location() == "cpu" and tuple(out.shape) == (1, 1, 4)
assert tuple(w.shape) == (1, 2, 1, 3)
np.testing.assert_allclose(w.detach().numpy().reshape(2, 3), [[0.5, 0., 0.5]] * 2)
np.testing.assert_allclose(out.detach().numpy(), [[[3., 4., 5., 6.]]])
print(out.detach().tolist())
```
