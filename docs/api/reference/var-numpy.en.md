# jittor.Var.numpy

`jittor.Var.numpy()`

<!-- implementation -->

Copy a whole tensor into a NumPy array in host memory. Use the result for plotting, analysis with NumPy or a snapshot you can edit independently.

## Parameters

This method takes no arguments.

## Return value and shape

Returns a `numpy.ndarray` with the same shape as the tensor. A zero-dimensional tensor produces an array of shape `()`. For a noncontiguous view, the array follows the logical element order of the view and can have different storage strides. The array normally uses the corresponding NumPy dtype. Jittor converts `bfloat16` to `float32`.

The array has its own storage. Editing it leaves the original tensor unchanged. Jittor does not track NumPy operations for automatic differentiation. Reading the array preserves the gradient settings of the original tensor. Importing the edited array with [`jt.array`](array.en.md) creates a tensor with no gradient path back to the original computation.

## Choosing how to read a result

- `x.numpy()` and `x.fetch_sync()` use the same implementation. The call runs pending computation, waits for the result and transfers data from the device as needed. Allow enough host memory for the entire array.
- `x.data` can expose an array view that shares storage. Use `x.numpy()` when you need a copy you can safely edit.
- For a single summary statistic, reduce the tensor first and read the result with [`item()`](var-item.en.md). To run the computation and continue working with the tensor, use [`sync()`](var-sync.en.md).

## Example

Save a two-dimensional array of predictions, edit its first value and read the same position in the original tensor.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32") * 2
snapshot = scores.numpy()
assert scores.sync().location() == "cpu"
assert isinstance(snapshot, np.ndarray)
assert snapshot.shape == (2, 2) and snapshot.dtype == np.float32
np.testing.assert_array_equal(snapshot, [[2, 4], [6, 8]])
snapshot[0, 0] = -1
assert scores[0, 0].item() == 2.0
print(snapshot.tolist(), scores[0, 0].item())
```

```text
[[-1.0, 4.0], [6.0, 8.0]] 2.0
```
