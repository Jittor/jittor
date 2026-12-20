# jittor.enable_grad

`class jittor.enable_grad(**jt_flags)`

<!-- implementation -->

Re-enable gradient recording for new operations inside a scope where recording was disabled. For example, during inference you might differentiate a score with respect to the input to measure sensitivity.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `**jt_flags` | Runtime keyword arguments | No extra options | Optional scoped runtime settings. This context sets `no_grad` to 0 while active. |

## Return value and requirements

Returns a context manager that restores the outer settings when it exits. It does not reconstruct operations skipped earlier or unfreeze parameters marked with `stop_grad()`. For an input that no longer tracks gradients, decide whether to use [start_grad](var-start-grad.en.md) to differentiate from its current value.

## Example: record a single step

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([-2., 3.])
with jt.no_grad():
    preview = x * x
    with jt.enable_grad():
        score = (x * x).sum()
        dx = jt.grad(score, x)
    summary = x + 1

assert preview.is_stop_grad() and summary.is_stop_grad()
assert dx.tolist() == [-4., 6.]
assert not (x + 1).is_stop_grad()
print(dx.tolist())
```

Recompute `x * x` in the inner scope. Summing the earlier `preview` cannot recover its gradient path to x. The two surrounding computations do not track gradients, and recording resumes after the outer [no_grad](no-grad.en.md) scope ends.
