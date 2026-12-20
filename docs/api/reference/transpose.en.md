# jittor.transpose

`jittor.transpose(x, *dim)`

<!-- implementation -->

Swap or reorder axes. When a loader returns `(batch, height, width, channels)` and a convolution expects channels first, move the last axis to position 1. Changing only the shape would mix values from different pixels.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor. Its rank determines the available axes. |
| `*dim` | int, tuple, list | reverse axis order | Two separate integer arguments swap two axes. A single sequence gives the complete permutation, using each axis once. Negative indices count from the end, with `-1` denoting the last axis. |

## Result

Returns a `jt.Var` with unchanged dtype and element count. In a full permutation, entry i identifies the input axis used for output axis i. For example, `(0, 3, 1, 2)` preserves the batch and moves channels ahead of the spatial dimensions.

## Example: channels last to channels first

```python
import jittor as jt

jt.flags.use_cuda = 0
image = jt.array([[[[1, 10], [2, 20], [3, 30]]]])
channels = jt.transpose(image, (0, 3, 1, 2))
assert list(channels.shape) == [1, 2, 1, 3]
assert channels.tolist() == [[[[1, 2, 3]], [[10, 20, 30]]]]
restored = jt.transpose(channels, (0, 2, 3, 1))
assert restored.tolist() == image.tolist()
swapped = jt.transpose(channels, -1, -2)
assert list(swapped.shape) == [1, 2, 3, 1]
print(channels.tolist())
```

Each of three pixels has two channels. The first output plane contains the first channel of all three pixels. Note that `transpose(x, 0, 1)` swaps axes, while `transpose(x, (0, 1))` gives the original order of a matrix. To collapse axes afterwards, see [reshape](reshape.en.md).
