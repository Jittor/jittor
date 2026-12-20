# jittor.concat

`jittor.concat(arr, dim=0)`

<!-- implementation -->

Join tensors in sequence along an existing axis. You might combine text and image features for the same samples, or collect predictions from different batches into one result table.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `arr` | list, tuple | required | Nonempty sequence of tensors. Normally the ranks must match, and all dimensions except the concatenation axis must have equal sizes. Use a common dtype and device when possible. |
| `dim` | int | `0` | Concatenation axis. For a matrix, `0` adds rows and `1` adds columns. Use `-1` for the last axis. |

## Result

Returns a `jt.Var` whose extent along the selected axis is the sum of input extents. Joining `(2, 3)` and `(2, 5)` along axis 1 produces `(2, 8)`. Joining those matrices along axis 0 would require equal column counts.

## Example: combine two feature sources

```python
import jittor as jt

jt.flags.use_cuda = 0
text = jt.array([[1., 2.], [3., 4.]])
image = jt.array([[5.], [6.]])
features = jt.concat([text, image], dim=1)
assert features.tolist() == [[1., 2., 5.], [3., 4., 6.]]
weights = jt.array([1., 2., 3.])
dt, di = jt.grad((features * weights).sum(), [text, image])
assert dt.tolist() == [[1., 2.], [1., 2.]]
assert di.tolist() == [[3.], [3.]]
print(list(features.shape))
```

The first two weights apply to text features and the last to image features. Gradients split at the same boundary. Even when shapes match, corresponding rows must refer to the same sample. To retain source identity as a new dimension, make the shapes identical and use [stack](stack.en.md).
