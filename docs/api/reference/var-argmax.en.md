# jittor.Var.argmax

`jittor.Var.argmax(x: jittor.jittor_core.Var, dim: int, keepdims: bool = False, keepdim=None)`

<!-- implementation -->

Get both the index and the score of each maximum. When each row holds a sample's class scores, search the final axis to select a class directly.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor, supplied automatically in `x.argmax(...)`. |
| `dim` | int or None | required | One axis to search. Negative indices count from the end. Passing `None` explicitly flattens the input first. |
| `keepdims` | bool | `False` | Keep the reduced axis at size one in both outputs. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a Boolean. Use one spelling. |

## Return values and indices

Unpack with `indices, values = x.argmax(dim)`. The first result holds zero-based `int32` indices. The second holds the corresponding maximum values in the input dtype. Both tensors have the same shape. Reducing the final axis of a `(B, C)` tensor gives `(B,)` by default or `(B, 1)` with the axis retained.

Indices count along the selected axis. On the CPU, ties between finite maximum values select the first occurrence. A specified axis outside the valid range or of length zero raises `IndexError`. For values alone use [max](var-max.en.md).

`x.argmax(None)` returns the position in the flattened tensor and its value. Both results are scalars by default or shape `(1,)` with `keepdims=True` because all original axes have already been merged.

## Example

The first row has a tie and the second contains the highest score in the batch. Compare within-row class indices with the global flat index.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[5., 5., 2.], [1., 9., 3.]])
labels, scores = x.argmax(-1, keepdims=True)
assert labels.sync().location() == "cpu" and str(labels.dtype) == "int32"
assert tuple(labels.shape) == tuple(scores.shape) == (2, 1)
assert labels.tolist() == [[0], [1]] and scores.tolist() == [[5.], [9.]]
index, value = x.argmax(None)
assert tuple(index.shape) == tuple(value.shape) == ()
assert index.item() == 4 and value.item() == 9.
print(labels.tolist(), index.item())
```
