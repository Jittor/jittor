# jittor.nn.attention.scaled_dot_product_attention

`jittor.nn.attention.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, *, allow_reduced_precision=False)`

<!-- implementation -->

Compute scaled dot-product attention on queries, keys and values already split into heads. Each query compares against the keys, then uses the resulting weights to combine the value vectors. Use [MultiheadAttention](attention-mha.en.md) for learnable projections and automatic head splitting and merging.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `query` | jt.Var | required | Queries, typically `(B, Hq, L, D)`. L is the query length and D is the width per head. |
| `key` | jt.Var | required | Keys of shape `(B, Hkv, S, D)`. S is the source length. The final width must match the query. |
| `value` | jt.Var | required | Values of shape `(B, Hkv, S, Dv)`. The source length matches the keys and Dv sets the output width per head. |
| `attn_mask` | jt.Var / None | `None` | Mask broadcastable to `(B, Hq, L, S)`. Boolean `True` allows attention. Floating values add to the scaled scores. |
| `dropout_p` | float | `0.0` | Drop probability in `[0, 1]` for attention weights. Pass zero during evaluation. |
| `is_causal` | bool | `False` | Apply an upper-left aligned causal mask. Query i can see keys with indices at most i. |
| `scale` | float / None | `None` | Multiplier for dot products. An explicit value replaces the default `1/sqrt(D)`. |
| `enable_gqa` | bool | `False` | Enable grouped query attention. Use the same Hkv for keys and values and an integer multiple of Hkv for Hq. |
| `allow_reduced_precision` | bool | `False` | Keyword-only. Allow lower-precision probability products in eligible fused BF16 implementations. The math path keeps its usual precision. |

## Computation and return value

B is the batch size. Normally use the same device, floating dtype and head count for all three inputs. With grouped queries, each key-value head serves `Hq/Hkv` consecutive query heads. The general implementation can explicitly repeat keys and values, which requires extra storage.

First compute `scores = (Q @ K.transpose(-2, -1)) * scale`. Apply masks, take softmax along the source axis, apply dropout to the weights and multiply by V. The only result is a `jt.Var` of shape `(B, Hq, L, Dv)` with the query dtype. This function has no training-mode switch. Disabling gradient recording does not set `dropout_p` to zero.

## Masks and causal order

- A mask of shape `(L, S)` applies to every sample and head. For per-sample valid keys, reshape Boolean keep flags from `(B, S)` to `(B, 1, 1, S)`. Invert Boolean exclusion flags when moving them from a multi-head attention layer.
- Floating masks normally match the query dtype. FP32 is also accepted. Zero leaves a score unchanged and negative infinity blocks it. The math path returns zero for a fully masked row.
- Native attention can combine an explicit mask with the causal restriction. A key must pass both. The [Torch functional API](torch-sdpa.en.md) requires choosing one. If L is 1 and S exceeds 1, upper-left causal alignment allows only the first key. For a single decoding step with cached history, set visibility according to the actual positions.

## Example

Zero queries and keys make all visible weights equal. Row one can read only 2. Row two can read 2 and 6. The explicit mask excludes the middle value 6 from row three.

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
