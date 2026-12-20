# jittor.expand

`jittor.expand(x, *shape)`

<!-- implementation -->

Broadcast values along singleton axes. For example, share one row of biases across multiple samples. `shape` specifies the final lengths. To tile an existing sequence of several elements as a unit, use [repeat](repeat.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor. Existing axes align with the target shape from the right. |
| `*shape` | int, tuple or list | Target shape | Pass sizes separately or as one complete shape. Use `-1` to retain the length of a corresponding input axis. |

## Return value and constraints

Returns the broadcast `jt.Var`. Supply at least as many dimensions as the input. Add leading axes of explicit length or expand existing singleton axes. Keep the lengths of existing axes larger than one. Use `-1` only where an input axis already exists.

For example, `jt.expand(x, -1, 3)` turns `(2, 1)` into `(2, 3)`. For a length-three vector, `jt.expand(x, 2, -1)` gives two rows. To change the direction of broadcasting, insert an axis in the desired position with [unsqueeze](var-unsqueeze.en.md).

The result acts as a view and multiple logical positions can refer to the same storage location. Call `.clone()` before writing independent values. Backpropagation sums gradients over the expanded axes.

## Example

Two samples share one bias row. Weight the positions before summing to see that the bias gradient equals the column sums of the weights.

```python
import jittor as jt

jt.flags.use_cuda = 0
bias = jt.array([[1., 2., 3.]])
rows = jt.expand(bias, 2, -1)
weights = jt.array([[1., 2., 3.], [4., 5., 6.]])
db = jt.grad((rows * weights).sum(), bias)
assert rows.sync().location() == "cpu"
assert rows.tolist() == [[1., 2., 3.], [1., 2., 3.]]
assert db.tolist() == [[5., 7., 9.]]
```
