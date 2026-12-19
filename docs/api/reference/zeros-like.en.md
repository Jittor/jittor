# jittor.zeros_like

`jittor.zeros_like(x, dtype=None) -> jittor.jittor_core.Var`

<!-- implementation -->

Create zeros with the same shape as a reference tensor. Use this to initialize an accumulator for a dynamic batch or replace invalid entries with zeros in a conditional selection.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Reference tensor. All axis lengths are preserved, including axes of size 1 or 0. |
| `dtype` | str, Jittor cast function or None | `None` | Defaults to `x.dtype`. Specify a type such as `'float32'`, `'int32'` or `'bool'` to override it. |

## Return value and usage notes

Returns a new `jt.Var` with the reference shape. The function calls [zeros](zeros.en.md) in the reference's device context. The native interface has no `device` argument. Passing only `x.shape` to `jt.zeros` uses that function's `float32` default.

`zeros_like` does not read the values of the reference tensor. Even an infinite input yields zero at that position. Computing `x * 0` can produce `NaN` when infinity is multiplied by zero. Calling this function leaves `x` and any accumulated optimizer gradients unchanged.

## Example

A reading of `-1` indicates missing data. Create matching zeros and use `jt.ternary` to replace missing readings. Also initialize a floating-point accumulator for later calculations.

```python
import jittor as jt

jt.flags.use_cuda = 0
readings = jt.array([[3, -1], [-1, 5]], dtype="int32")
zeros = jt.zeros_like(readings).sync()
assert zeros.location() == "cpu" and str(zeros.dtype) == "int32"
clean = jt.ternary(readings >= 0, readings, zeros)
assert clean.tolist() == [[3, 0], [0, 5]]
assert readings.tolist() == [[3, -1], [-1, 5]]
total = jt.zeros_like(readings, dtype="float32")
assert str(total.dtype) == "float32" and total.sum().item() == 0.
```
