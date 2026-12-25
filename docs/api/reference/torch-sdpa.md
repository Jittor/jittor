# torch.nn.functional.scaled_dot_product_attention

`torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw)`

<!-- implementation -->

在已经投影并拆分为多个头的特征上计算注意力。常用于自行管理投影层或缓存键和值的模型。需要让模块管理投影并返回权重时，见 [torch.nn.MultiheadAttention](torch-mha.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `query` | torch.Tensor | 必填 | 查询，常用形状 `(B, Hq, L, D)`。L 为查询长度，D 为每头宽度。 |
| `key` | torch.Tensor | 必填 | 键，形状 `(B, Hkv, S, D)`。S 为源长度，末轴宽度须与查询相同。 |
| `value` | torch.Tensor | 必填 | 值，形状 `(B, Hkv, S, Dv)`。与键共享源长度，Dv 决定每头输出宽度。 |
| `attn_mask` | torch.Tensor / None | `None` | 可广播到 `(B, Hq, L, S)` 的掩码。布尔值 `True` 表示允许关注，浮点值加到缩放后的分数上。 |
| `dropout_p` | float | `0.0` | 注意力权重的丢弃概率，范围 `[0, 1]`。评估时显式传 0。 |
| `is_causal` | bool | `False` | 按左上角对齐的因果规则，让查询 i 只看到索引不超过 i 的键。 |
| `scale` | float / None | `None` | 点积的乘数，默认 `1/sqrt(D)`。显式传值会替代默认乘数。 |
| `enable_gqa` | bool | `False` | 启用分组查询注意力。推荐键和值使用相同的头数 Hkv，且 Hq 是 Hkv 的整数倍。 |
| `**kw` | 额外关键字 | 无 | 兼容层内部使用。常规调用请省略，未知关键字会触发 `TypeError`。 |

## 返回值与计算顺序

B 表示批量大小。建议让三个输入使用相同的浮点类型和设备。普通多头注意力使用 `Hq = Hkv`，分组查询可以让多个查询头共享一组键和值。返回单个形状为 `(B, Hq, L, Dv)` 的张量。将它交给输出投影前，可用 `out.transpose(1, 2).reshape(B, L, Hq*Dv)` 合并各头。

每个头独立计算 `Q @ K.transpose(-2, -1)`，乘以缩放因子并加入掩码，再沿最后一轴做 softmax。先对归一化权重应用 dropout，再与值向量相乘。函数不会读取调用模块的训练状态。在模块内可以写 `dropout_p=self.p if self.training else 0.0`。

## 掩码与兼容范围

- `(L, S)` 掩码在批量和头之间共享。布尔值 `True` 表示保留该键。若从多头注意力层取得 `(B, S)` 的布尔填充掩码，可用 `(~padding).reshape(B, 1, 1, S)` 转换。浮点掩码直接加到分数上，用 0 保留、负无穷屏蔽。
- 同时传入 `attn_mask` 和 `is_causal=True` 会抛出 `RuntimeError`。若要叠加填充与因果规则，请先合成一个显式掩码，保持 `is_causal=False`。L 与 S 不同时也按左上角对齐，单个查询不会自动对齐到缓存末尾。
- [原生函数](attention-sdpa.md) 的 `allow_reduced_precision` 不属于此兼容接口。兼容层可为支持的 BF16 融合计算选择较低精度的概率乘积。不同后端的浮点结果应使用容差比较。

## 示例

每头宽度为 4，默认点积乘数为 0.5。第一行的两个分数为 1 和 0，第二行只能读取值 4。将乘数改为 0 后，第一行的两个值等权。

```python
from jittor.compat.shim import activate
activate()
import torch

import math
import numpy as np
from torch.nn.functional import scaled_dot_product_attention

q = torch.tensor([[[[2., 0., 0., 0.], [2., 0., 0., 0.]]]], device="cpu")
k = torch.tensor([[[[1., 0., 0., 0.], [0., 0., 0., 0.]]]], device="cpu")
v = torch.tensor([[[[10.], [4.]]]], device="cpu")
keep = torch.tensor([[True, True], [False, True]], device="cpu")
y = scaled_dot_product_attention(q, k, v, attn_mask=keep)
uniform = scaled_dot_product_attention(q, k, v, attn_mask=keep, scale=0.0)
assert y.sync().location() == "cpu" and tuple(y.shape) == (1, 1, 2, 1)
expected = [4. + 6. / (1. + math.exp(-1.)), 4.]
np.testing.assert_allclose(y.numpy().reshape(-1), expected, atol=1e-5)
np.testing.assert_allclose(uniform.numpy().reshape(-1), [7., 4.], atol=1e-5)
print(uniform.tolist())
```
