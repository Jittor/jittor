# jittor.Var.flatten

`jittor.Var.flatten(input, start_dim=0, end_dim=-1)`

<!-- implementation -->

Merge consecutive axes into one. `x.flatten()` produces one vector of all elements. `x.flatten(1)` preserves axis 0, a common way to turn each sample of convolution output into a feature vector.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Input tensor. Calling `x.flatten(...)` supplies `x` as `input` automatically. |
| `start_dim` | int | `0` | First axis to merge. Negative indices count from the end. |
| `end_dim` | int | `-1` | Last axis to merge, inclusive. Defaults to the final axis. |

## Return value and range

Returns a `jt.Var`. The merged length is the product of the selected axis lengths. Other axes retain their order. For shape `(N, C, H, W)`, `x.flatten(2)` gives `(N, C, H * W)` and `x.flatten(1, 2)` gives `(N, C * H, W)`.

After resolving negative indices against the input rank, the starting axis must be at or before the ending axis. A reversed range raises `ValueError`. A scalar flattens to a length-one vector by default. The operation uses [reshape](var-reshape.en.md), so noncontiguous inputs may require a copy. To merge nonadjacent axes, reorder them with [permute](var-permute.en.md) first.

## Example

Flatten two feature maps independently, keeping batch and channel axes. Compare this with flattening from the channel axis.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]])
maps = x.flatten(start_dim=2, end_dim=-1).sync()
assert maps.location() == "cpu"
assert list(maps.shape) == [1, 2, 4]
assert maps.tolist() == [[[1, 2, 3, 4], [5, 6, 7, 8]]]
assert x.flatten(1).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
assert x.flatten().tolist() == list(range(1, 9))
```
