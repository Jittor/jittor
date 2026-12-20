# torch.nn.Embedding

`class torch.nn.Embedding(num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None, _freeze=False, device=None, dtype=None)`

<!-- implementation -->

Map discrete IDs to learnable vectors. Each integer index selects a row of a weight table. For example, a sequence of token IDs becomes floating-point features for later layers.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `num_embeddings` | int | required | Number of rows V, determining the valid IDs. |
| `embedding_dim` | int | required | Features D per row. |
| `padding_idx` | int or None | `None` | Padding row. Negative values count from the end. Lookups contribute no gradients to this row. |
| `max_norm` | float or None | `None` | During the forward pass, rescale accessed rows that exceed the limit and write them back to the weight table. |
| `norm_type` | float | `2.0` | Norm order for `max_norm`. Defaults to the Euclidean norm. |
| `scale_grad_by_freq` | bool | `False` | Scale each gradient contribution by the reciprocal of that ID's count in the current input. |
| `sparse` | bool | `False` | Requests sparse gradients. The generic implementation differentiates through indexing and does not guarantee a sparse gradient tensor. |
| `_weight` | Tensor or None | `None` | Existing `(V, D)` weight table. Supplying it skips random initialization. |
| `_freeze` | bool | `False` | Disable gradient tracking on the weight when true. |
| `device` | str, torch.device or None | `None` | Device for the table. Put indices on the same device. |
| `dtype` | torch.dtype or None | `None` | Weight dtype. Defaults to the supplied table's dtype or the Torch default floating dtype. |

## Inputs and output

`layer(ids)` appends an axis of length D to the index shape. A `torch.long` input of shape `(B, T)` gives floating-point features of shape `(B, T, D)`. Input IDs should satisfy `0 <= id < V`.

A new table starts with zeros in the padding row. An existing table returns its stored row values, so inspect that row if you require zero padding. The fourth positional argument here is `max_norm`. Native [Embedding](embedding.en.md) places `dtype` fourth. Pass these options by keyword when porting code.

## Example

ID 2 appears twice, so summing every output gives two unit gradient contributions to its row. Padding row 0 is also read but receives zero gradient.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Embedding(3, 2, padding_idx=0, device="cpu")
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0., 0.], [1., 2.], [3., 4.]], device="cpu"))
ids = torch.tensor([[2, 0, 2]], dtype=torch.long, device="cpu")
out = layer(ids)
assert out.sync().location() == "cpu" and tuple(out.shape) == (1, 3, 2)
assert out.detach().tolist() == [[[3., 4.], [0., 0.], [3., 4.]]]
out.sum().backward()
assert layer.weight.grad.tolist() == [[0., 0.], [0., 0.], [2., 2.]]
print(layer.weight.grad.tolist())
```
