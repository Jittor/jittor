# jittor.argmax

`jittor.argmax(x, dim, keepdims=False, keepdim=None)`

<!-- implementation -->

Find both the position and the value of the maximum in each slice. For a classifier producing scores of shape `(batch, classes)`, reduce the class dimension to get a predicted label and its raw score per example.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor. Each slice being reduced needs at least one entry. |
| `dim` | int or None | required | Axis along which entries compete. Use `-1` for the last axis or pass `None` explicitly for a flattened search. |
| `keepdims` | bool | `False` | Keep the reduced axis with length one so values broadcast against the original tensor. |
| `keepdim` | bool or None | `None` | Alternative spelling. A value other than None overrides `keepdims`. Use only one spelling. |

## Return value and shape

The result is `(indices, values)`. Both tensors have the same shape. Indices are zero-based along the requested axis. Reducing axis 1 of a `(2, 3)` tensor gives shape `(2,)`, or `(2, 1)` with dimensions kept. Reducing axis 0 would select a row for each column.

## Example: classify rows and find a global maximum

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0.1, 1.0, 0.2], [1.5, 0.5, 0.25]])
labels, best = jt.argmax(scores, -1, keepdims=True)
assert labels.tolist() == [[1], [0]]
assert best.tolist() == [[1.0], [1.5]]
index, value = jt.argmax(scores, None)
assert index.item() == 3 and value.item() == 1.5
print(labels.tolist(), best.tolist(), index.item())
```

The first entry of row two has flat index 3, so the global index cannot serve as a class label. The scores are not probabilities. If you only need the class index, there is no need to compute softmax first.

When porting code, [the Torch frontend](../torch.en.md) returns only indices from `torch.argmax`. Unpack both results when using the native API. See the [classification tutorial](../../tutorials/getting_started.en.md).
