# torch.nn.MultiheadAttention

`class torch.nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False, device=None, dtype=None, self_attention=False, encoder_decoder_attention=False)`

<!-- implementation -->

Learn query, key, value and output projections. Queries can read a source sequence of a different length or attend to the same input sequence. The module splits and merges heads internally, so inputs need no explicit head axis.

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
| `device` | device or None | `None` | Device for parameter creation in the compatibility layer. Use the same device for inputs. |
| `dtype` | torch.dtype / None | `None` | Floating parameter dtype. Uses the Torch default floating dtype when omitted. |
| `self_attention` | bool | `False` | Store a self-attention flag. The call still requires query, key and value. |
| `encoder_decoder_attention` | bool | `False` | Store an encoder-decoder attention flag. The caller still chooses the sources. |

## Weights and scaling

The compatibility layer uses the [native multi-head attention](attention-mha.en.md) computation and applies Torch device and dtype settings to newly created parameters. With equal input widths, `in_proj_weight` has shape `(3*E, E)` and stores the query, key and value projections in that order along axis 0. If K or V differs from E, the three weights have shapes `(E, E)`, `(E, K)` and `(E, V)`.

Each head scales dot products by `1/sqrt(E/H)`, applies masks and takes softmax over the source axis. Dropout acts on these weights before the weighted sum. The concatenated width-E result passes through `out_proj`. Call `layer.eval()` for evaluation. Using `torch.no_grad()` alone leaves the mode unchanged.

## Forward call

`layer(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)`

Call the module directly to run its hooks. The Torch frontend forwards the default `forward` call to native `execute`. B counts samples, L counts query positions and S counts source positions. Pass three tensors of the same rank. For self-attention use `layer(x, x, x)`.

| Layout | Query | Key | Value | Output |
|---|---|---|---|---|
| Default | `(L, B, E)` | `(S, B, K)` | `(S, B, V)` | `(L, B, E)` |
| `batch_first=True` | `(B, L, E)` | `(B, S, K)` | `(B, S, V)` | `(B, L, E)` |
| Unbatched | `(L, E)` | `(S, K)` | `(S, V)` | `(L, E)` |

## Masks and weights

- `key_padding_mask` has shape `(B, S)` or `(S,)` without a batch. It masks keys for every query of the sample. It does not zero the corresponding query outputs.
- `attn_mask` has shape `(L, S)` for a shared mask or `(B*H, L, S)` for per-head masks. Unbatched inputs use H for the leading size. In both masks, Boolean **True blocks** a position, the opposite of [scaled dot-product attention](torch-sdpa.en.md). Floating masks add to scores. Use zero for allowed entries and negative infinity for excluded ones. Leave at least one key visible per row when requesting weights.
- `is_causal=True` requires an explicit causal `attn_mask`. With `need_weights=False` and no padding mask, the implementation can use the causal rule directly and ignore the mask values. Keep the hint false for custom patterns.

The result is `(output, weights)`. By default weights are averaged across heads and have shape `(B, L, S)`. With `average_attn_weights=False`, the shape is `(B, H, L, S)`. Unbatched inputs drop B. Each optional extra key-value pair extends the last axis by one. Returned weights include any training dropout, so their rows need not sum to one. With `need_weights=False`, the second result is `None`.

## Example

Each of two heads reads two features. Mark the middle source position as padding to give the other two positions equal weight. Identity input and output projections make the per-head weights and the four concatenated features easy to verify.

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
