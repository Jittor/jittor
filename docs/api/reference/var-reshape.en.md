# jittor.Var.reshape

`jittor.Var.reshape(x, *shape)`

<!-- implementation -->

Regroup elements into a new shape while preserving their logical order. `x.reshape(2, -1)` is equivalent to [jt.reshape(x, 2, -1)](reshape.en.md). Method syntax makes it convenient to continue after selecting data or reordering axes.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | The receiver of `x.reshape(...)`, supplied automatically as the first argument. |
| `*shape` | int, tuple or list | Target shape | Pass dimensions separately or in a single sequence. Use one `-1` for a length to infer. |

## Return value and inference

Returns a `jt.Var` with the requested shape, preserving dtype and element count. For a nonempty input the product of the specified lengths must divide the element count exactly. A single element can become a scalar with `x.reshape(())`. For empty tensors, specify lengths explicitly when possible, for example `(0, 6)`.

`reshape` calls [view](var-view.en.md) on contiguous inputs. For noncontiguous inputs it first calls [contiguous](var-contiguous.en.md), which may copy data. Use `.clone()` explicitly for independent storage. Backpropagation restores the input shape.

## Example

Group two channels by time step. First reorder `(batch, channels, time)` into `(batch, time, channels)`, then make one row per time step. Finally restore the three axes using the actual batch size.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [10, 20, 30]], [[4, 5, 6], [40, 50, 60]]])
steps = x.transpose(1, 2)
rows = steps.reshape(-1, 2).sync()
assert rows.location() == "cpu"
assert rows.tolist() == [[1, 10], [2, 20], [3, 30], [4, 40], [5, 50], [6, 60]]
restored = rows.reshape((x.shape[0], -1, 2))
assert restored.tolist() == steps.tolist()
```
