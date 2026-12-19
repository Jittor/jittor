# Debug a Jittor program

[Contents](index.en.md) · [中文](debugging.md)

Reduce the problem to one input and one step. Record the Jittor version, input shape, dtype and device. When a CUDA issue disappears on CPU, preserve the original shape and precision on the failing device.

## Find the operation that failed

Jittor can build a graph and execute it later when a result is read. An error at `item()` may originate earlier. Insert `sync()` after a suspect step and enable synchronous execution in a local scope.

```python
import jittor as jt
import numpy as np

x = jt.array([[1.0, 2.0]])
with jt.flag_scope(sync_run=1):
    y = (x * x).sync()
    print(jt.__version__, y.shape, y.dtype, y.device)
    assert np.isfinite(y.numpy()).all()
    assert y.sum().item() == 5
```

Substitute the suspect expression for `x * x`. If values are already nonfinite, move the check earlier. At the first failure inspect divisors, logarithm inputs, index bounds and casts. Remove extra synchronization and host reads after debugging.

## Find the first nonfinite value

If the loss has become NaN, inspecting it after each update will tell you **when** the problem happened. To find **where**, replay the failing batch with the weights from before that update. First check the inputs, then the model output and finally the loss. When one boundary is finite and the next is not, move the probe between those two points.

In this example the input contains counts. Zero is a valid count, but its natural logarithm is not finite. The helper reports the first affected element, including its row and column.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
def check(name, value):
    host = value.sync().numpy()
    bad = np.argwhere(~np.isfinite(host))
    if len(bad):
        index = tuple(int(n) for n in bad[0])
        raise FloatingPointError(f"{name}{index}: {host[index]}")
    return value

x = check("input", jt.array([[1., 2.], [3., 0.]]))
try:
    check("log", jt.log(x))
except FloatingPointError as exc:
    print(exc)
    assert "log(1, 1)" in str(exc)
else:
    raise AssertionError("The zero input must be diagnosed")

counts = check("log1p", jt.log1p(x))
assert counts.numpy()[1, 1] == 0
```

The diagnostic should print `log(1, 1): -inf`. Here we choose `log1p` because the intended transform of a count c is log(1+c). This changes the calculation. If the input represents probabilities, investigate why a probability became zero or use a loss that accepts logits. Replacing every logarithm with `log1p` would change the objective.

For a large activation, check a reduction of a finite-value mask first. Transfer the entire array only at a suspect layer. Reading arrays inside every forward pass can change execution timing and memory use.

## Check a single weight update

A finite loss does not establish that a particular parameter is learning. Save a copy of its initial value. In native Jittor inspect the optimizer’s gradient **after backward and before step**, then compare it with the actual change.

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
weight = jt.array([1., -2.])
optimizer = jt.optim.SGD([weight], lr=0.125)
before = weight.numpy().copy()

loss = (weight ** 2).sum()
optimizer.backward(loss)
gradient = weight.opt_grad(optimizer).numpy().copy()
assert np.isfinite(gradient).all()
optimizer.step()

after = weight.sync().numpy()
np.testing.assert_allclose(after, before - 0.125 * gradient)
print("gradient:", gradient.tolist(), "change:", (after - before).tolist())
```

The gradient is `[2, -4]`, and the change is `[-0.25, 0.5]`. Plain SGD subtracts the learning rate times the gradient. Momentum, weight decay, clipping and adaptive optimizers change that relationship. In those cases, compare one update with a known reference using identical optimizer state.

| Observation | What to inspect |
| --- | --- |
| No gradient is available | Check that the optimizer owns the actual parameter object. Replacing a variable after creating the optimizer can leave it pointing at an old value. |
| Gradient is zero | Check `is_stop_grad()`, scopes such as [no_grad](../api/reference/no-grad.en.md), a detached branch, a saturated activation, and whether the loss depends on the chosen output. |
| Gradient is finite but the parameter has not changed | Inspect the group learning rate and parameter dtype. With AMP, check whether a different gradient caused the step to be skipped. A very small update may round away. |
| The first update matches but later ones diverge | Compare optimizer moments, scheduler progress, random state, data order and training mode. See [resuming a schedule](../tutorials/schedule_resume.en.md). |

## Isolate a device-specific failure

Keep the failing shape, dtype and input values. Save a CPU comparison starting from the same weights. On an accelerator, wait for completion at a diagnostic boundary with `jt.sync_all(True)`, then inspect `location()` before reading results. A logical device name alone cannot prove where a result was materialized. Compare the first different intermediate tensor and its gradient, rather than only a final metric.

When reporting a problem, include the small input, the expected and actual arrays, the first full error message, package version, compiler, backend and whether it still reproduces on the second run. Remove extra synchronization before benchmarking.

## Other symptoms

| Symptom | Next step |
| --- | --- |
| Import or compilation failure | Start at the first compiler error. Check the [toolchain](../getting-started/installation.en.md) and cache permissions. |
| Parameters do not change | Check whether the loss depends on the parameter, gradient tracking is enabled and the optimizer ran. With FP16 inspect [gradient scaling](mixed-precision.en.md). |
| Slow or stalled execution | Separate compilation, computation and waiting. Capture a step with [jt.profile](../performance/profiling.en.md). In distributed programs check the first exception on each rank. |
| Out of memory | Distinguish a one-step peak from gradual growth with [memory diagnostics](../performance/memory-optimization.en.md). |
