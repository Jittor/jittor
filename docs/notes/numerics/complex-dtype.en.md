# Complex tensors

[Contents](../index.en.md) · [中文](complex-dtype.md)

A `complex64` value has two FP32 components. A `complex128` value has two FP64 components. Check magnitudes and conjugates to verify that both components survive conversion.

```python
import numpy as np
import jittor as jt

a = np.array([3+4j, 1-1j], dtype=np.complex64)
x = jt.array(a)
assert str(x.dtype) == "complex64"
np.testing.assert_allclose(jt.conj(x).numpy(), a.conj())
np.testing.assert_allclose(jt.abs(x).numpy(), np.abs(a))
print(jt.abs(x).tolist())
```

The first magnitude is 5 and the conjugate is 3−4i. Casting to a real dtype loses the imaginary part. To change layouts, keep both real and imaginary components.

Complex data works with basic arithmetic, conjugation, magnitudes and selected [linear algebra](../../api/linalg.en.md) operations. Do not assume all real operations apply. For example, complex numbers have no natural total ordering. Use a real loss and check required gradients when training.
