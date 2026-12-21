# jittor.full_like

`jittor.full_like(x, val, dtype=None) -> jittor.jittor_core.Var`

<!-- implementation -->

Create a constant tensor shaped like an existing tensor. This works well for padding values or weights when the batch size or sequence length varies with the input.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Reference tensor supplying the shape and default dtype. |
| `val` | Number or bool | Required | Scalar to fill each position, converted to the result dtype. |
| `dtype` | str, Jittor cast function or None | `None` | Defaults to `x.dtype`. An override changes only the new tensor's type. |

## Return value and boundaries

Returns a new `jt.Var` with exactly the shape of `x`. Scalars stay scalar and empty axes are preserved. Construction uses the reference tensor's device information. The native signature has no `device` argument. The original values remain unchanged and do not determine the new values.

- With an `int32` reference, `jt.full_like(x, 0.5)` fills each position with integer zero. Use `dtype='float32'` to keep the fraction.
- A nonzero fill value becomes `True` for a boolean reference. Specify an integer type to create class labels with a mask's shape.
- To choose a shape directly, use [full](full.en.md), which defaults to `float32`.

## Example

Create an initial weight for each integer ID. The first call inherits the integer dtype. The second explicitly chooses floating point to retain `0.5`.

```python
import jittor as jt

jt.flags.use_cuda = 0
ids = jt.array([[5, 3], [2, 8]], dtype="int32")
inherited = jt.full_like(ids, 0.5)
assert str(inherited.dtype) == "int32"
assert inherited.tolist() == [[0, 0], [0, 0]]
weights = jt.full_like(ids, 0.5, dtype="float32").sync()
assert weights.location() == "cpu" and str(weights.dtype) == "float32"
assert weights.tolist() == [[0.5, 0.5], [0.5, 0.5]]
assert ids.tolist() == [[5, 3], [2, 8]]
```
