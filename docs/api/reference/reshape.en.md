# jittor.reshape

`jittor.reshape(x, *shape)`

<!-- implementation -->

Reinterpret a sequence of elements using a new shape. When passing image features from a convolution to a dense layer, keep the batch axis and collapse the channel and spatial axes. To change axis order, use [transpose](transpose.en.md) first.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input. The order of elements follows its logical layout. |
| `*shape` | int, tuple, list | target shape | Pass the sizes separately or as a single sequence. The total number of elements must match. Use `-1` for at most one size when the other sizes determine it uniquely. |

## Result and storage

Returns a `jt.Var`. Contiguous inputs can reuse storage. The implementation makes a non-contiguous input contiguous first, which can allocate and copy data. Do not assume either sharing or copying. Gradients are mapped back to the input shape.

## Example: swap axes before flattening

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3.], [4., 5., 6.]])
rows = jt.reshape(x, 3, -1)
columns = jt.reshape(jt.transpose(x), (3, 2))
assert rows.tolist() == [[1., 2.], [3., 4.], [5., 6.]]
assert columns.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
dx = jt.grad(columns.sum(), x)
assert dx.tolist() == [[1., 1., 1.], [1., 1., 1.]]
print(rows.tolist(), columns.tolist())
```

Both results have shape `(3, 2)`. Reshaping directly starts with `[1, 2]`; transposing first starts with `[1, 4]`. Confusing the two can leave a model runnable while silently changing which features it consumes.

For example, `(32, 64, 7, 7)` becomes `(32, 3136)`. Use `x.shape[0]` for the current batch size so the last, smaller batch also reshapes correctly.
