# jittor.Var.unsqueeze

`jittor.Var.unsqueeze(x, dim)`

<!-- implementation -->

Insert an axis of length one at a specified position. Add a batch axis to an individual sample or turn sample weights of shape `(N,)` into `(N, 1)` for row-wise multiplication with `(N, D)` features.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor supplied automatically by `x.unsqueeze(dim)`. |
| `dim` | int | Required | Position of the new axis in the result. For input rank `D`, valid indices range from `-D-1` through `D` inclusive. |

## Return value and broadcasting

Returns a `jt.Var` with one additional axis. `x.unsqueeze(0)` inserts a leading axis and `x.unsqueeze(-1)` appends one. Negative indices refer to the output rank. A scalar becomes a length-one vector. Out-of-range indices raise `IndexError`.

Inserting an axis preserves the element count and order. Subsequent operations apply broadcasting rules. For example, reshaping two length-three vectors into `(3, 1)` and `(1, 3)` before multiplying gives a `(3, 3)` outer product. To remove the inserted axis, call [squeeze](var-squeeze.en.md) with the corresponding index.

## Example

Turn one scale per sample into a column vector so all three features in a row receive the same scale.

```python
import jittor as jt

jt.flags.use_cuda = 0
features = jt.array([[1., 2., 3.], [4., 6., 8.]])
scale = jt.array([2., 0.5])
column = scale.unsqueeze(-1)
assert list(column.shape) == [2, 1]
scaled = (features * column).sync()
assert scaled.location() == "cpu"
assert scaled.tolist() == [[2., 4., 6.], [2., 3., 4.]]
assert column.squeeze(-1).tolist() == scale.tolist()
assert scale.unsqueeze(0).tolist() == [[2., 0.5]]
```
