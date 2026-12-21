# torch.Tensor.amin

`torch.Tensor.amin(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

Return just the minimum value of each slice. Multiple axes can be reduced together, for example to find the lowest reading over time and channels for each record. The method `x.amin(dim=d)` shares its implementation with [`torch.amin(x, dim=d)`](torch-amin.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Real-valued tensor to compare. Supplied automatically by `x` in `x.amin()`. Pass it explicitly for `torch.Tensor.amin(x)`. |
| `dim` | int, sequence of ints or None | `None` | Reduce all entries by default. Supports negative axes and multiple axes in a tuple or list. |
| `keepdim` | bool | `False` | Remove reduced axes by default. Set to `True` to retain them with size one. |
| `keepdims` | bool or None | `None` | Overrides `keepdim` when non-`None`. The result still contains values alone. |
| `axis` | int, sequence of ints or None | `None` | Overrides `dim` when non-`None`. |

## Returns and ties

Returns one tensor, a scalar by default. For shape `(B, H, W)`, `dim=(1, 2)` gives `(B,)` or `(B, 1, 1)` with `keepdim=True`. Every reduced axis must be nonempty. This method has no `dtype` or `out` parameter.

For differentiable floating-point inputs, if r entries tie for the finite minimum in a group, those entries share the upstream gradient equally. Other entries receive zero. For a selected index as well as the value along one axis, see [`x.min(dim=d)`](torch-tensor-min.en.md). For both extrema, see [`aminmax`](torch-tensor-aminmax.en.md).

## Example finding the lowest reading per row

Sum the two row minima. The first row has two tied minima sharing the gradient. The second has a single minimum receiving the entire gradient.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3., 1.], [5., 2., 4.]], device="cpu", requires_grad=True)
low = x.amin(dim=1)
assert low.sync().location() == "cpu" and tuple(low.shape) == (2,)
assert low.detach().tolist() == [1., 2.]
low.sum().backward()
assert x.grad.tolist() == [[0.5, 0., 0.5], [0., 1., 0.]]
print(x.grad.tolist())
```

```text
[[0.5, 0.0, 0.5], [0.0, 1.0, 0.0]]
```
