# jittor.Var.permute

`jittor.Var.permute(x, *dim)`

<!-- implementation -->

Reorder axes in the specified order. For example, `x.permute((2, 0, 1))` converts one image from `(height, width, channels)` to `(channels, height, width)`. Each entry in the tuple identifies the input axis used for that output position.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Original tensor, supplied automatically by `x.permute(...)`. |
| `*dim` | int, tuple or list | Reverse all axes | Prefer one tuple or list for a full permutation. Two separate integers swap two axes. Negative indices count from the end. |

## Return value and permutation rules

Returns a `jt.Var` preserving dtype and element count. A complete permutation must contain each input axis exactly once. An out-of-range axis raises `IndexError`. Missing or repeated axes raise `RuntimeError`. Backpropagation applies the inverse permutation to restore gradient positions.

Native `permute` and [transpose](var-transpose.en.md) are bound to the same function. Take particular care with matrices. `x.permute((0, 1))` preserves the original order while `x.permute(0, 1)` swaps the two axes. For rank three and above, a full permutation can also be supplied as separate integers, for example `x.permute(2, 0, 1)`.

## Example

Move the time axis from last to first. Build the inverse permutation by finding each original axis in the new order. If you later merge axes, [reshape](var-reshape.en.md) can handle a noncontiguous layout.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [10, 20, 30]]])
order = (2, 0, 1)
by_time = x.permute(order).sync()
assert by_time.location() == "cpu" and list(by_time.shape) == [3, 1, 2]
assert by_time.tolist() == [[[1, 10]], [[2, 20]], [[3, 30]]]
inverse = tuple(order.index(i) for i in range(x.ndim))
assert by_time.permute(inverse).tolist() == x.tolist()
matrix = x.squeeze(0)
assert matrix.permute((0, 1)).tolist() == matrix.tolist()
assert matrix.permute(0, 1).tolist() == [[1, 10], [2, 20], [3, 30]]
```
