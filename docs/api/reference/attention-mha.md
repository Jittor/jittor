# jittor.nn.attention.MultiheadAttention

`class jittor.nn.attention.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None, self_attention=False, encoder_decoder_attention=False)`

<!-- implementation -->

先将查询、键和值投影到相同的特征宽度，再拆成多个头。每个头独立计算注意力，最后拼接各头结果并应用输出投影。原生层可以处理自注意力，也可以让一条序列查询另一条序列。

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
| `device` | 设备描述或 None | `None` | 原生构造函数接收此参数，实际分配遵循当前设备设置。请在目标设备环境下建层。 |
| `dtype` | 类型或 None | `None` | 参数浮点类型，原生默认使用 FP32。 |
| `self_attention` | bool | `False` | 记录自注意力标记。调用时仍须传入查询、键和值。 |
| `encoder_decoder_attention` | bool | `False` | 记录编码器与解码器注意力标记。输入来源仍由调用者选择。 |

## 投影与缩放

当 K 和 V 都等于 E 时，`in_proj_weight` 按查询、键、值的顺序保存三个投影矩阵，形状为 `(3*E, E)`。宽度不同时使用独立的 `q_proj_weight`、`k_proj_weight`、`v_proj_weight`，形状依次为 `(E, E)`、`(E, K)`、`(E, V)`。输出投影 `out_proj.weight` 为 `(E, E)`。

每个头将查询和键的点积除以 `sqrt(E/H)`，再施加掩码，沿键轴做 softmax。训练时在这些权重上应用 dropout，之后才与值相乘。评估调用 `layer.eval()`。

## 调用方式

`layer(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)`

调用模块时，以上参数会传入 `execute`。B 为批量大小，L 为查询长度，S 为源长度。三个张量的秩必须相同。自注意力可以写成 `layer(x, x, x)`。

| 布局 | 查询 | 键 | 值 | 输出 |
|---|---|---|---|---|
| 默认 | `(L, B, E)` | `(S, B, K)` | `(S, B, V)` | `(L, B, E)` |
| `batch_first=True` | `(B, L, E)` | `(B, S, K)` | `(B, S, V)` | `(B, L, E)` |
| 无批量轴 | `(L, E)` | `(S, K)` | `(S, V)` | `(L, E)` |

## 掩码与权重

- `key_padding_mask` 形状为 `(B, S)`，无批量时为 `(S,)`。它为该样本的所有查询屏蔽指定键，不会自动清零对应查询位置的输出。
- `attn_mask` 可为共享的 `(L, S)` 或逐头设置的 `(B*H, L, S)`，无批量时后者首轴长度为 H。两种掩码中，布尔值 **True 表示屏蔽**，与[缩放点积注意力函数](attention-sdpa.md)相反。浮点掩码加到分数上，用 0 保留、负无穷屏蔽。请求权重时，每行应至少保留一个可见键。
- 传入 `is_causal=True` 时还必须显式传入因果 `attn_mask`。如果 `need_weights=False` 且没有填充掩码，实现可能直接使用因果规则并忽略掩码的具体数值。自定义屏蔽规则时应关闭这一提示。

结果为 `(output, weights)`。默认权重在头之间取平均，形状为 `(B, L, S)`。设 `average_attn_weights=False` 后为 `(B, H, L, S)`。无批量输入去掉 B。每追加一对键值，权重末轴增加 1。训练时返回的是应用 dropout 后的权重，行和未必为 1。设 `need_weights=False` 时第二个结果为 `None`。

## 示例

将四个投影都设为恒等映射，查询和键都为零。用上三角布尔掩码屏蔽未来，第一步只能读取第一个值，第二步对两个值求平均。

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
import numpy as np

layer = attention.MultiheadAttention(2, 1, bias=False)
identity = np.eye(2, dtype=np.float32)
layer.in_proj_weight.assign(jt.array(np.vstack([identity] * 3)))
layer.out_proj.weight.assign(jt.array(identity))
layer.eval()
q = jt.zeros((2, 1, 2))
v = jt.array([[[2., 4.]], [[6., 8.]]])
blocked = jt.array([[False, True], [False, False]])
out, weights = layer(q, q, v, attn_mask=blocked, is_causal=True)
assert out.sync().location() == "cpu"
assert tuple(out.shape) == (2, 1, 2) and tuple(weights.shape) == (1, 2, 2)
np.testing.assert_allclose(out.numpy(), [[[2., 4.]], [[4., 6.]]], atol=1e-6)
np.testing.assert_allclose(weights.numpy(), [[[1., 0.], [0.5, 0.5]]], atol=1e-6)
print(out.tolist())
```
