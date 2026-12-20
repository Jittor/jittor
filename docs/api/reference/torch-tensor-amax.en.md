# torch.Tensor.amax

`torch.Tensor.amax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return just the maximum value of each slice. Multiple axes can be reduced together, for example to find the largest pixel response in each image. The method `x.amax(dim=d)` shares its implementation with [`torch.amax(x, dim=d)`](torch-amax.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor to compare. Supplied automatically by `x` in `x.amax()`. Pass it explicitly for `torch.Tensor.amax(x)`. |
| `dim` | int, sequence of ints or None | `None` | Reduce all entries by default. Supports negative axes and multiple axes in a tuple or list. |
| `keepdim` | bool | `False` | Remove reduced axes by default. Set to `True` to retain them with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when non-`None`. The result still contains values alone. |
| `axis` | int, sequence of ints or None | `None` | Overrides `dim` when non-`None`. |

## Returns and ties

Returns one tensor, a scalar by default. For shape `(B, H, W)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` with `keepdim=True`. Every reduced axis must be nonempty. This method has no `dtype` or `out` parameter.

For differentiable floating-point inputs, if r entries tie for the finite maximum in a group, those entries share the upstream gradient equally. Other entries receive zero. For a selected index as well as the value along one axis, see [`x.max(dim=d)`](torch-tensor-max.en.md). For both extrema, see [`aminmax`](torch-tensor-aminmax.en.md).

## Example finding a peak over two spatial axes

Two tied peaks in the first image each receive half the gradient. The single peak in the second image receives the full gradient.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[[5., 1.], [2., 5.]], [[1., 4.], [2., 3.]]],
                 device="cpu", requires_grad=True)
peaks = x.amax(dim=(1, 2), keepdim=True)
assert peaks.sync().location() == "cpu" and tuple(peaks.shape) == (2, 1, 1)
assert peaks.detach().tolist() == [[[5.]], [[4.]]]
peaks.sum().backward()
assert x.grad.tolist() == [[[0.5, 0.], [0., 0.5]], [[0., 1.], [0., 0.]]]
print(x.grad.tolist())
```

```text
[[[0.5, 0.0], [0.0, 0.5]], [[0.0, 1.0], [0.0, 0.0]]]
```
