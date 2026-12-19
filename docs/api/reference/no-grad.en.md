# jittor.no_grad

`class jittor.no_grad(**jt_flags)`

<!-- implementation -->

Temporarily stop recording operations for backward while constructing a computation. Use this for validation, predictions, or metrics that will never contribute to a loss. The previous settings are restored on exit.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `**jt_flags` | Runtime keyword arguments | No extra options | Optional scoped runtime flags. Normally leave them empty. This context always sets `no_grad` to 1. |

## Return value and scope

Returns a context manager. Entering it does not change the gradient flags of existing tensors. Leaving it cannot reconnect a newly computed result to the earlier graph. Recompute a prediction with gradient recording enabled if it should contribute to a training loss.

Calling `model.eval()` changes the behavior of layers such as dropout and batch normalization. The no-grad scope controls gradient recording for new computations. Use both when evaluating, then call `model.train()` before training again. To freeze one parameter without disabling gradients elsewhere, see [stop_grad](var-stop-grad.en.md).

## Example: separate a metric from the loss

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3.])
with jt.no_grad():
    metric = (x ** 2).mean()
    assert metric.is_stop_grad()
assert not x.is_stop_grad()

loss = (x ** 2).sum()
dx = jt.grad(loss, x)
assert dx.tolist() == [2., 4., 6.]
print(round(metric.item(), 4), dx.tolist())
```

The metric is approximately 4.6667. Using the same input inside the scope did not prevent differentiation of the later sum of squares. To record just one calculation inside an inference routine, see [enable_grad](enable-grad.en.md).
