# jittor.ones

`jittor.ones(*shape, dtype='float32')`

<!-- implementation -->

Create a tensor of ones. Use it to initialize a scale per feature or append a constant feature to each sample. A boolean tensor of ones is also useful as a mask with every entry initially valid.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*shape` | int, integer sequence or tensor shape | Empty tuple | Pass separate positional dimensions such as `2, 3` or a single argument such as `(2, 3)`, `[2, 3]` or `x.shape`. |
| `dtype` | str or Jittor cast function | `'float32'` | Output type. Use `dtype='int32'` for integer ones or `dtype='bool'` for `True`. |

## Return value and usage notes

Returns a new `jt.Var`. `jt.ones(())` creates a scalar, `jt.ones(1)` creates a length-one vector and `jt.ones(2, 0)` creates an empty matrix. Negative dimensions raise `RuntimeError`. The native implementation also accepts a type after the shape, as in `jt.ones(3, 'int32')`.

- `jt.ones(3, 3)` fills all nine entries with ones. To create an identity matrix with ones only on the diagonal, use `jt.init.eye((3, 3))`.
- `jt.ones(x.shape)` still defaults to `float32`. To inherit both shape and dtype from `x`, use [ones_like](ones-like.en.md).

## Example

Append a constant column to two samples with two features each. Concatenating along axis 1 requires a column of shape `(2, 1)` to match the rank of the original matrix.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 3.], [4., 5.]])
column = jt.ones(x.shape[0], 1).sync()
assert column.location() == "cpu"
assert list(column.shape) == [2, 1]
augmented = jt.concat([x, column], dim=1)
assert augmented.tolist() == [[2., 3., 1.], [4., 5., 1.]]
mask = jt.ones((2,), dtype="bool")
assert str(mask.dtype) == "bool" and mask.tolist() == [True, True]
```
