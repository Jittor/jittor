# Comparing floating-point results

[Contents](../index.en.md) · [中文](numerics-contract.md)

Parallel sums group elements differently and fused operations change when results are rounded. Small differences need not indicate a bug. Check shapes, types and finiteness, then use absolute and relative tolerances together.

```python
import numpy as np
import jittor as jt

values = np.linspace(-2, 2, 129, dtype=np.float32)
x = jt.array(values)
y = jt.exp(x).numpy()
ref = np.exp(values.astype(np.float64))
assert y.shape == ref.shape and np.isfinite(y).all()
np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-7)
print(np.max(np.abs(y - ref)))
```

Each absolute error must be at most `atol + rtol × abs(ref)`. Near zero, `atol` dominates. These tolerances apply to this example. Training comparisons should also cover gradients and updates.

Keep the default strict CUDA math policy while debugging. Fast math may change behavior for tiny or special values. For NaNs or infinities, inspect divisors, logarithm inputs, gradient overflow and the first nonfinite intermediate. See [FP32 precision](float32-precision-policy.en.md).
