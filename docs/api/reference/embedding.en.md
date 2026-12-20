# jittor.nn.Embedding

`class jittor.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, dtype='float32', max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None, _freeze=False, device=None)`

<!-- implementation -->

Map discrete IDs such as tokens or categories to learned vectors. The table has `V` rows with `D` features each. Looking up ID `i` reads `weight[i]`. Every occurrence of an ID shares the same row.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `num_embeddings` | int | required | Row count `V`, including special IDs such as padding. The highest valid ID is `V - 1`. |
| `embedding_dim` | int | required | Features per row `D`, also the size of the new last axis. |
| `padding_idx` | int or None | `None` | Suppress the lookup gradient for this row. Values in `[-V, V-1]` are accepted. Negative values are stored after adding `V`. |
| `dtype` | str, dtype or None | `'float32'` | Floating type of a new table. `None` selects FP32. An existing `_weight` keeps its dtype. |
| `max_norm` | float or None | `None` | Before lookup, shrink requested rows in place if their norms exceed this limit. |
| `norm_type` | float | `2.0` | Order of the norm for `max_norm`. The default uses Euclidean length. |
| `scale_grad_by_freq` | bool | `False` | Divide each row's gradient contributions by its frequency in this input. |
| `sparse` | bool | `False` | Request sparse gradients. The generic native path differentiates through indexing and does not guarantee a sparse tensor. |
| `_weight` | jt.Var, array-like or None | `None` | Supply a complete `(V, D)` table. A `jt.Var` is reused directly. Check its shape before passing it. |
| `_freeze` | bool | `False` | Disable table gradients. With a shared `jt.Var`, this setting also affects the original object's gradient tracking. |
| `device` | device identifier or None | `None` | Accepted for compatibility. The native constructor does not use it to move or place the table. |

## Inputs and output

`layer(x) → jt.Var`. Supply an `int32` or `int64` `jt.Var` of IDs in `[0, V)`. An input of shape `(N, T)` gives `(N, T, D)`, preserving every position. An input of shape `(N,)` gives `(N, D)`. Even with `padding_idx=-1`, use the normalized ID `V - 1` in the input.

IDs select rows. Gradients flow to the selected weights. By default, repeated lookups of a row add their gradient contributions. With `scale_grad_by_freq` enabled, the forward values stay the same and the backward pass averages these contributions.

## Initialization and in-place updates

A new table starts with standard normal samples and zeros in the designated padding row. To copy a two-dimensional `jt.Var` and continue training, use `nn.Embedding.from_pretrained(table, freeze=False)`. The default is frozen. Supplying a table preserves the stored padding values, so a padding lookup can return a nonzero vector. When averaging variable-length sequences, count only valid positions.

The rescaling for `max_norm` writes back to the table outside gradient tracking. For example, with `max_norm=1.0`, a requested row `[3, 4]` becomes `[0.6, 0.8]` while unrequested rows stay untouched. Even a frozen table can change this way. Keep `max_norm=None` for a read-only table.

## Example

Row zero stores a nonzero padding vector. Row one appears twice. Differentiating the sum of all outputs gives zero gradients for padding and the unused row two, and a gradient of two for every element of row one.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
table = jt.array([[8., 9.], [2., 3.], [4., 5.]])
layer = nn.Embedding.from_pretrained(table, freeze=False, padding_idx=0)
ids = jt.array([[1, 0, 1]], dtype="int32")
y = layer(ids).sync()
assert y.location() == "cpu"
assert list(y.shape) == [1, 3, 2]
assert y.tolist() == [[[2., 3.], [8., 9.], [2., 3.]]]
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [[0., 0.], [2., 2.], [0., 0.]]
print(dw.tolist())
```

Expected output

```text
[[0.0, 0.0], [2.0, 2.0], [0.0, 0.0]]
```

## See also

For a lookup with an existing table, see `nn.embedding` in the [functional interface](../functional.en.md). Add a [linear layer](linear.en.md) to predict classes at each position.
