# jittor.Var.view

`jittor.Var.view(x, *shape)`

<!-- implementation -->

View the same elements with a shape compatible with the current storage strides. This can split a feature axis into smaller axes. For example, turning `(B, T, 12)` into `(B, T, 3, 4)` gives each token three groups of four features.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Source tensor, passed automatically when calling `x.view(...)`. |
| `*shape` | int, tuple or list | Target shape | Pass dimensions separately or as one sequence. Keep the element count unchanged and use at most one `-1` to infer a length. |

## Return value and storage

Returns a `jt.Var` view preserving dtype and logical element order. A view can share storage with its source. Use `.clone()` for independent edits. Backpropagation maps each element's gradient back to the input shape.

Contiguous inputs generally allow direct splitting and merging of axes. For a noncontiguous input, even a matching element count may require merging incompatible storage strides. In this case `view` reports an incompatible shape. Call [contiguous](var-contiguous.en.md) first or use [reshape](var-reshape.en.md) to handle layout automatically.

## Example

Split four features at each position into two groups. Move the group axis before the position axis with [permute](var-permute.en.md), then flatten each group.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1, 2, 3, 4], [5, 6, 7, 8]])
grouped = x.view(2, 2, -1).sync()
assert grouped.location() == "cpu"
assert list(grouped.shape) == [2, 2, 2]
assert grouped.tolist()[1] == [[5, 6], [7, 8]]
rows = grouped.permute((1, 0, 2)).contiguous().view(2, 4)
assert rows.tolist() == [[1, 2, 5, 6], [3, 4, 7, 8]]
```
