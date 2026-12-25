# jittor.nn.attention.MultiheadAttention

`class jittor.nn.attention.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None, self_attention=False, encoder_decoder_attention=False)`

<!-- implementation -->

Project queries, keys and values to a common width and split them into heads. Each head computes its own attention. The module concatenates the results and applies an output projection. The native module handles both self-attention and queries over a different source sequence.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `embed_dim` | int | required | Positive feature width E for queries and output. |
| `num_heads` | int | required | Head count H, a positive divisor of E. Each head has width `E/H`. |
| `dropout` | float | `0.0` | Drop probability in `[0, 1]` on attention weights during training. Disabled in evaluation. |
| `bias` | bool | `True` | Learn biases for input and output projections. |
| `add_bias_kv` | bool | `False` | Append one learned key and value to the source sequence. |
| `add_zero_attn` | bool | `False` | Append a zero key and value to the source sequence. |
| `kdim` | int / None | `None` | Key input width K, defaulting to E. |
| `vdim` | int / None | `None` | Value input width V, defaulting to E. |
| `batch_first` | bool | `False` | Put the batch axis before the sequence axis for 3D inputs and outputs. |
| `device` | device or None | `None` | The native constructor accepts this argument but allocates under the active device settings. Construct the module in the intended device context. |
| `dtype` | dtype or None | `None` | Floating parameter dtype. Native initialization defaults to FP32. |
| `self_attention` | bool | `False` | Store a self-attention flag. The call still requires query, key and value. |
| `encoder_decoder_attention` | bool | `False` | Store an encoder-decoder attention flag. The caller still chooses the sources. |

## Projections and scaling

When K and V both equal E, `in_proj_weight` packs the query, key and value projection matrices in that order with shape `(3*E, E)`. With different widths the separate matrices `q_proj_weight`, `k_proj_weight` and `v_proj_weight` have shapes `(E, E)`, `(E, K)` and `(E, V)`. The output projection `out_proj.weight` has shape `(E, E)`.

Each head divides query-key dot products by `sqrt(E/H)`, applies masks and takes softmax over keys. During training dropout acts on these weights before multiplication by the values. For evaluation call `layer.eval()`.

## Calling the module

`layer(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)`

Calling the module invokes `execute` with these arguments. B counts samples, L counts query positions and S counts source positions. Pass three tensors of the same rank. For self-attention use `layer(x, x, x)`.

| Layout | Query | Key | Value | Output |
|---|---|---|---|---|
| Default | `(L, B, E)` | `(S, B, K)` | `(S, B, V)` | `(L, B, E)` |
| `batch_first=True` | `(B, L, E)` | `(B, S, K)` | `(B, S, V)` | `(B, L, E)` |
| Unbatched | `(L, E)` | `(S, K)` | `(S, V)` | `(L, E)` |

## Masks and weights

- `key_padding_mask` has shape `(B, S)` or `(S,)` without a batch. It masks keys for every query of the sample. It does not zero the corresponding query outputs.
- `attn_mask` has shape `(L, S)` for a shared mask or `(B*H, L, S)` for per-head masks. Unbatched inputs use H for the leading size. In both masks, Boolean **True blocks** a position, the opposite of [scaled dot-product attention](attention-sdpa.en.md). Floating masks add to scores. Use zero for allowed entries and negative infinity for excluded ones. Leave at least one key visible per row when requesting weights.
- `is_causal=True` requires an explicit causal `attn_mask`. With `need_weights=False` and no padding mask, the implementation can use the causal rule directly and ignore the mask values. Keep the hint false for custom patterns.

The result is `(output, weights)`. By default weights are averaged across heads and have shape `(B, L, S)`. With `average_attn_weights=False`, the shape is `(B, H, L, S)`. Unbatched inputs drop B. Each optional extra key-value pair extends the last axis by one. Returned weights include any training dropout, so their rows need not sum to one. With `need_weights=False`, the second result is `None`.

## Example

Set all four projections to the identity and use zero queries and keys. A Boolean upper-triangular mask excludes future positions. The first step reads only the first value and the second averages both values.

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
