# torch.nn.functional.scaled_dot_product_attention

`torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw)`

<!-- implementation -->

Compute attention on features that have already been projected and split into heads. This is useful for models that manage their own projections or cache keys and values. For a module with learned projections and optional weights, see [torch.nn.MultiheadAttention](torch-mha.en.md).

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `query` | torch.Tensor | required | Queries, typically `(B, Hq, L, D)`. L is the query length and D is the width per head. |
| `key` | torch.Tensor | required | Keys of shape `(B, Hkv, S, D)`. S is the source length. The final width must match the query. |
| `value` | torch.Tensor | required | Values of shape `(B, Hkv, S, Dv)`. The source length matches the keys and Dv sets the output width per head. |
| `attn_mask` | torch.Tensor / None | `None` | Mask broadcastable to `(B, Hq, L, S)`. Boolean `True` allows attention. Floating values add to the scaled scores. |
| `dropout_p` | float | `0.0` | Drop probability in `[0, 1]` for attention weights. Pass zero during evaluation. |
| `is_causal` | bool | `False` | Apply an upper-left aligned causal mask. Query i can see keys with indices at most i. |
| `scale` | float / None | `None` | Multiplier for dot products. An explicit value replaces the default `1/sqrt(D)`. |
| `enable_gqa` | bool | `False` | Enable grouped query attention. Use the same Hkv for keys and values and an integer multiple of Hkv for Hq. |
| `**kw` | extra keywords | none | Reserved for the compatibility layer. Omit in ordinary calls. Unknown keywords raise `TypeError`. |

## Return value and computation

B denotes batch size. Use the same floating dtype and device for all three inputs. Ordinary multi-head attention uses `Hq = Hkv`. Grouped queries let several query heads share keys and values. The function returns one tensor of shape `(B, Hq, L, Dv)`. Before an output projection, merge the heads with `out.transpose(1, 2).reshape(B, L, Hq*Dv)`.

Each head computes `Q @ K.transpose(-2, -1)`, scales the scores, applies the mask and takes softmax along the final axis. Dropout acts on normalized weights before multiplication by the values. The function does not read the enclosing module's training state. Inside a module, use `dropout_p=self.p if self.training else 0.0`.

## Masks and compatibility

- A mask of shape `(L, S)` is shared across samples and heads. Boolean `True` keeps a key. For a Boolean padding mask of shape `(B, S)` from a multi-head attention layer, use `(~padding).reshape(B, 1, 1, S)`. Floating masks add directly to scores. Zero keeps a position and negative infinity blocks it.
- Combining `attn_mask` with `is_causal=True` raises `RuntimeError`. To apply both padding and causal rules, combine them in an explicit mask and keep `is_causal=False`. Causal alignment starts at the upper left even when L differs from S. A single query does not automatically align with the end of a cache.
- The [native function](attention-sdpa.en.md) exposes `allow_reduced_precision`, which this interface rejects. The compatibility layer can choose lower-precision probability products in eligible fused BF16 operations. Compare floating-point results across backends with a tolerance.

## Example

A head width of 4 gives a default dot-product multiplier of 0.5. The first row has scores 1 and 0. The second can read only the value 4. Setting the multiplier to zero gives equal weights in the first row.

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
