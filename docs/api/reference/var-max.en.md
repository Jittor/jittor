# jittor.Var.max

`jittor.Var.max(dim: int, keepdims: bool=False)`

<!-- implementation -->

Find the largest value in each group. For classifier scores of shape `(B, C)`, `x.max(dim=1)` gives the highest score per sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `dim` | int | required for the single-axis overload | Axis along which to find the maximum. Negative indices count from the end. |
| `keepdims` | bool | `False` | Keep the reduced axis with size one. |

The signature above shows the single-axis overload. Call `x.max()` to compare all elements or `x.max(dims=(1, 2))` to reduce several axes together. The method receives the input tensor automatically.

## Return value and gradients

Returns a single `jt.Var` containing the maximum values. For locations as well, use [argmax](var-argmax.en.md) and unpack indices first, values second. Reduced axes disappear by default. A full reduction gives a scalar of shape `()`. Reducing an axis of length zero raises an error because no maximum exists.

For floating-point inputs, the backward pass splits each group's upstream gradient equally among positions tied for the maximum.

## Example

The first row has two tied maxima and the second has one maximum. Differentiating the sum of row maxima gives 0.5 at each tied position.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 4., 4.], [3., 2., 1.]])
best = x.max(dim=1, keepdims=True)
assert best.sync().location() == "cpu"
assert tuple(best.shape) == (2, 1) and best.tolist() == [[4.], [3.]]
dx = jt.grad(best.sum(), x)
assert dx.tolist() == [[0., 0.5, 0.5], [1., 0., 0.]]
print(best.tolist(), dx.tolist())
```
