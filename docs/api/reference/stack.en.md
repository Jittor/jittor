# jittor.stack

`jittor.stack(x, dim=0)`

<!-- implementation -->

Join tensors of equal shape along a **new axis**. A list of images of shape `(C, H, W)` becomes a batch whose first index selects the image. To join two batches that already have a batch axis, use [concat](concat.en.md).

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | list, tuple | required | Nonempty sequence of tensors. All shapes must match. Sequence order determines positions on the new axis. |
| `dim` | int | `0` | Position of the inserted axis in the result. Use `0` for the first axis or `-1` for the last. Nonnegative positions range from 0 to n for rank n inputs. |

## Result

Returns a `jt.Var`. For K matrices of shape `(A, B)`, `dim=0` produces `(K, A, B)` and `dim=1` produces `(A, K, B)`. Even one matrix gains an axis.

## Example: pair coordinates

Three points are represented by separate horizontal and vertical coordinate vectors. Inserting the last axis puts the two coordinates of a point in the same row.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3.])
y = jt.array([4., 5., 6.])
points = jt.stack([x, y], dim=-1)
assert points.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
dx, dy = jt.grad((points ** 2).sum(), [x, y])
assert dx.tolist() == [2., 4., 6.]
assert dy.tolist() == [8., 10., 12.]
print(points.tolist())
```

Each input receives the gradient of its slice on the inserted axis. For variable lengths, pad first and keep the lengths, or [concatenate](concat.en.md) and keep offsets. Stacking does not add padding.
