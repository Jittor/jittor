# jittor.Var.argmin

`jittor.Var.argmin(x, dim: int, keepdims: bool = False, keepdim=None)`

<!-- implementation -->

Find the index and value of each minimum. When each row stores distances from a query to several candidates, searching across columns gives the closest candidate and its distance.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.argmin(...)`. |
| `dim` | int | required | One axis to search. Negative indices count from the end. |
| `keepdims` | bool | `False` | Keep the reduced axis at size one in both outputs. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a Boolean. Use one spelling. |

## Return values and indices

Unpack with `indices, values = x.argmin(dim)`. The first result holds zero-based `int32` indices. The second holds the corresponding minimum values in the input dtype. Both tensors have the same shape. Reducing the final axis of a `(B, C)` tensor gives `(B,)` by default or `(B, 1)` with the axis retained.

Indices count along the selected axis. On the CPU, ties between finite minimum values select the first occurrence. A specified axis outside the valid range or of length zero raises `IndexError`. For values alone use [min](var-min.en.md).

For a global search use [flatten](var-flatten.en.md) first, as in `x.flatten().argmin(0)`. The current `argmin` implementation has no automatic flattening for `dim=None`.

## Example

Select the closest candidate for each of two queries, then check the overall minimum distance using its flat index.

```python
import jittor as jt

jt.flags.use_cuda = 0
distances = jt.array([[7., 3., 4.], [6., 5., 1.]])
ids, values = distances.argmin(dim=1)
assert ids.sync().location() == "cpu"
assert tuple(ids.shape) == tuple(values.shape) == (2,)
assert ids.tolist() == [1, 2] and values.tolist() == [3., 1.]
index, value = distances.flatten().argmin(0)
assert index.item() == 5 and value.item() == 1.
print(ids.tolist(), values.tolist())
```
