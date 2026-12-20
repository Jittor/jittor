# jittor.nn.attention.scaled_dot_product_attention

`jittor.nn.attention.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, *, allow_reduced_precision=False)`

<!-- implementation -->

对已经分好头的查询、键和值计算缩放点积注意力。每个查询先与各个键比较，再用得到的权重对值向量求加权和。若需要可学习的投影、自动拆头和合并，使用 [MultiheadAttention](attention-mha.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `query` | jt.Var | 必填 | 查询，常用形状 `(B, Hq, L, D)`。L 为查询长度，D 为每头宽度。 |
| `key` | jt.Var | 必填 | 键，形状 `(B, Hkv, S, D)`。S 为源长度，末轴宽度须与查询相同。 |
| `value` | jt.Var | 必填 | 值，形状 `(B, Hkv, S, Dv)`。与键共享源长度，Dv 决定每头输出宽度。 |
| `attn_mask` | jt.Var / None | `None` | 可广播到 `(B, Hq, L, S)` 的掩码。布尔值 `True` 表示允许关注，浮点值加到缩放后的分数上。 |
| `dropout_p` | float | `0.0` | 注意力权重的丢弃概率，范围 `[0, 1]`。评估时显式传 0。 |
| `is_causal` | bool | `False` | 按左上角对齐的因果规则，让查询 i 只看到索引不超过 i 的键。 |
| `scale` | float / None | `None` | 点积的乘数，默认 `1/sqrt(D)`。显式传值会替代默认乘数。 |
| `enable_gqa` | bool | `False` | 启用分组查询注意力。推荐键和值使用相同的头数 Hkv，且 Hq 是 Hkv 的整数倍。 |
| `allow_reduced_precision` | bool | `False` | 仅限关键字。允许满足条件的 BF16 融合实现降低概率乘积的精度。通用计算路径的精度不受影响。 |

## 计算与返回

B 是批量大小。通常让三个输入的设备、浮点类型和头数相同。启用分组查询时，每个键值头服务连续的 `Hq/Hkv` 个查询头。通用实现可能显式重复键和值，需考虑额外存储。

计算先取 `scores = (Q @ K.transpose(-2, -1)) * scale`，施加掩码后沿源轴做 softmax，再对权重应用 dropout，最后乘以 V。仅返回形状为 `(B, Hq, L, Dv)` 的 `jt.Var`，类型与查询相同。函数没有训练模式开关，关闭求导也不会自动把 `dropout_p` 设为零。

## 掩码与因果顺序

- `(L, S)` 掩码供所有样本和头共用。每个样本有独立的可用键时，可将 `(B, S)` 的布尔保留标记整理为 `(B, 1, 1, S)`。从多头注意力层迁移布尔屏蔽标记时需取反。
- 浮点掩码通常与查询同类型，也可用 FP32。0 保留原分数，负无穷屏蔽位置。通用计算路径中，整行被屏蔽时该行输出为零。
- 原生接口可将显式掩码与因果限制叠加，只有两者都允许的位置才可见。[Torch 函数接口](torch-sdpa.md) 要求二选一。若 L 为 1 且 S 大于 1，左上对齐的因果规则只允许第一个键。使用带历史缓存的单步解码时，应按实际位置设置可见范围。

## 示例

查询和键都为零，所有可见位置的权重相等。第一行只能读取值 2，第二行能读取 2 和 6，第三行用显式掩码排除中间的 6。

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
q = jt.zeros((1, 1, 3, 2), dtype="float32")
v = jt.array([[[[2.], [6.], [10.]]]])
keep = jt.array([[True, True, True],
                 [True, True, True],
                 [True, False, True]])
out = attention.scaled_dot_product_attention(q, q, v, attn_mask=keep, is_causal=True)
assert out.sync().location() == "cpu"
assert tuple(out.shape) == (1, 1, 3, 1)
assert out.tolist() == [[[[2.], [4.], [6.]]]]
print(out.tolist())
```
