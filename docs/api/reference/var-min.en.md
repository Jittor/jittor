# jittor.Var.min

`jittor.Var.min(dim: int, keepdims: bool=False)`

<!-- implementation -->

Find the smallest value in each group. If rows represent candidates and columns represent tasks, `cost.min(0)` gives the lowest cost for each task.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `dim` | int | required for the single-axis overload | Axis along which to find the minimum. Negative indices count from the end. |
| `keepdims` | bool | `False` | Keep the reduced axis with size one. |

The signature above shows the single-axis overload. Call `x.min()` to compare all elements or `x.min(dims=(1, 2))` to reduce several axes together. The method receives the input tensor automatically.

## Return value and gradients

Returns a single `jt.Var` containing the minimum values. For locations as well, use [argmin](var-argmin.en.md) and unpack indices first, values second. Reduced axes disappear by default. A full reduction gives a scalar of shape `()`. Reducing an axis of length zero raises an error because no minimum exists.

For floating-point inputs, the backward pass splits each group's upstream gradient equally among positions tied for the minimum.

## Example

Find the minimum in each column and subtract it to measure how much more each candidate costs. Keep axis 0 so the result broadcasts across rows.

```python
import jittor as jt

jt.flags.use_cuda = 0
cost = jt.array([[4., 2., 9.], [1., 5., 7.]])
lowest = cost.min(0, keepdims=True)
assert lowest.sync().location() == "cpu"
assert tuple(lowest.shape) == (1, 3)
assert lowest.tolist() == [[1., 2., 7.]]
assert (cost - lowest).tolist() == [[3., 0., 2.], [0., 3., 0.]]
assert tuple(cost.min().shape) == () and cost.min().item() == 1.
print(lowest.tolist())
```
