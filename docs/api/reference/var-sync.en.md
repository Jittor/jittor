# jittor.Var.sync

`jittor.Var.sync(device_sync=False, weak_sync=True)`

<!-- implementation -->

Ask the executor to compute this tensor and its dependencies. Under lazy execution, use `y.sync()` to ensure that work has been submitted up to a particular result or to narrow down which expression triggers a compilation error.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `device_sync` | bool | `False` | If `True`, also wait for work to finish on every device used by the batch before returning. By default, accelerator work may continue after the call returns. |
| `weak_sync` | bool | `True` | Allow the executor to include other pending tensors created earlier. Set to `False` to narrow the scope of execution. All dependencies required by this tensor still run. |

## Returns and side effects

Returns the same `jt.Var` object with its dtype and gradient connections intact. Fixed shapes stay the same. For a data-dependent output size, execution resolves the actual shape. Computing the result can allocate storage. The call does not require an extra copy of the result in Python.

## When to synchronize

- To read a result, call [`y.item()`](var-item.en.md) for a single value or [`y.numpy()`](var-numpy.en.md) for a copy of the whole array. Both wait for the result as needed.
- For device timing, call `jt.sync_all(device_sync=True)` before starting the timer to finish earlier work. Call `y.sync(device_sync=True)` before stopping the timer to wait for the result of interest. For steady-state timing, warm up with matching inputs first to exclude compilation.
- For a chain of operations, synchronizing the final result usually suffices. Synchronizing each intermediate result limits the executor’s opportunities to fuse operations across steps.

## Example

Compute the elementwise squares, then sum the computed tensor and differentiate. The gradient for input `[2, 3]` is still `2 * x`.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([2.0, 3.0])
y = x * x
ready = y.sync(device_sync=True, weak_sync=False)
assert ready is y
assert ready.location() == "cpu"
assert list(ready.shape) == [2]
dx = jt.grad(ready.sum(), x)
assert y.tolist() == [4.0, 9.0]
assert dx.tolist() == [4.0, 6.0]
print(y.tolist(), dx.tolist())
```

```text
[4.0, 9.0] [4.0, 6.0]
```
