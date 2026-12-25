# FP32 inputs and internal precision

[Contents](../index.en.md) · [中文](float32-precision-policy.md)

A tensor can remain FP32 while a matrix product uses reduced precision internally. To investigate differences, fix inputs, devices and seeds, produce a full precision reference, then relax one option at a time.

| Setting | Scope | Default |
| --- | --- | --- |
| `float32_matmul_precision` | FP32 matrix products | `highest` |
| `float32_cudnn_precision` | cuDNN convolutions and recurrent layers | `high` |

`highest` requests full FP32. `high` permits TF32 and `medium` permits lower precision computation. Hardware, matrix sizes and library algorithms determine the implementation. Neither setting converts weights to FP16.

```python
import jittor as jt

with jt.flag_scope(use_cuda=1):
    x = jt.ones((32, 32), dtype="float32")
    with jt.flag_scope(float32_matmul_precision="highest"):
        y = (x @ x).sync()
    assert str(y.device).startswith("cuda")
    assert y[0, 0].item() == 32
    print(y.dtype)
```

Synchronize before leaving the scope so deferred work sees the chosen setting. Ones make the result easy to check but do not measure rounding differences. For training see [mixed precision](../../guides/mixed-precision.en.md).
