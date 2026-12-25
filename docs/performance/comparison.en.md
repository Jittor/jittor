# Compare two implementations

[Contents](index.en.md) · [中文](comparison.md)

Check that both implementations agree on outputs and gradients before applying the [same timing method](benchmarking.en.md). Compare the linear function with explicit matrix multiplication.

```python
import numpy as np
import jittor as jt

x = jt.array([[1.0, 2.0], [2.0, 1.0]])
w = jt.array([[3.0, 4.0], [1.0, 2.0]])
b = jt.array([0.5, 1.0])
a = jt.nn.linear(x, w, b)
c = x @ w.transpose(0, 1) + b
np.testing.assert_allclose(a.numpy(), c.numpy(), rtol=1e-5, atol=1e-6)
ga = jt.grad(a.sum(), w)
gc = jt.grad(c.sum(), w)
np.testing.assert_allclose(ga.numpy(), gc.numpy(), rtol=1e-5, atol=1e-6)
print(a[0, 0].item())
```

The top left value is `11.5`. Repeat with representative data on the target device, matching weights, batch size, precision, threads and warmup. For lower precision choose task-specific tolerances and inspect loss across steps. Include forward, backward and updates when comparing training speed. Read results outside the timed region.
