# jittor.full

`jittor.full(shape, val, dtype='float32')`

<!-- implementation -->

Create a tensor filled with a single constant. For example, fill unlabeled positions with a class index of `-100` or initialize each sample weight to `0.5`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `shape` | int, integer sequence or tensor shape | Required | A single integer gives the vector length. Pass a multidimensional shape as one argument such as `(2, 3)` or `[2, 3]`. |
| `val` | Number or bool | Required | Scalar shared by all elements. It can also be supplied as `val=...`. |
| `dtype` | str or Jittor cast function | `'float32'` | Output data type. Pass it as the third positional argument or with `dtype=...`. |

## Return value and type conversion

Returns a new `jt.Var` of shape `shape`. `jt.full(3, 2)` returns a vector containing three copies of `2.0`. To create two rows and three columns, write `jt.full((2, 3), val)`. An empty shape `()` gives a scalar. Shapes containing zero give empty tensors. Negative dimensions raise `RuntimeError`.

The result defaults to `float32` even for integer `val`. Specify an integer dtype for class indices. For `'int32'`, finite in-range fractional values are truncated toward zero. Use [array](array.en.md) for distinct values at different positions. Use [full_like](full-like.en.md) to inherit the shape and dtype of another tensor.

## Example

Create padding labels for two sequences of length three. Check the default floating-point type and an explicit integer type, then set a uniform initial weight per position.

```python
import jittor as jt

jt.flags.use_cuda = 0
default = jt.full(3, -100)
assert str(default.dtype) == "float32" and default.tolist() == [-100.] * 3
labels = jt.full((2, 3), val=-100, dtype="int32").sync()
assert labels.location() == "cpu"
assert str(labels.dtype) == "int32"
assert labels.tolist() == [[-100, -100, -100], [-100, -100, -100]]
weights = jt.full(labels.shape, 0.5)
assert weights.sum().item() == 3.
```
