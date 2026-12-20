# Attention and memory use

[Contents](../index.en.md) · [中文](efficient-attention.md)

Queries Q select information, keys K determine scores and values V carry the data to combine. A common layout is batch, heads, sequence and features per head. Equal scores below give the mean of the two value vectors at both positions.

```python
import numpy as np
import jittor as jt
from jittor.nn import scaled_dot_product_attention

with jt.flag_scope(use_cuda=1):
    q = jt.zeros((1, 1, 2, 8))
    k = jt.zeros((1, 1, 2, 8))
    v = jt.arange(16).float32().reshape((1, 1, 2, 8))
    y = scaled_dot_product_attention(q, k, v, dropout_p=0.0).sync()
    assert str(y.device).startswith("cuda")
    expected = np.broadcast_to(np.arange(4, 12), (1, 1, 2, 8))
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-6)
    print(y.shape)
```

## Longer sequences

A dense implementation may store a score for every query-key pair. Doubling both lengths quadruples that count. Fused implementations process tiles to reduce intermediate storage. The example checks the result without requiring a particular kernel.

The optional CUTLASS path has partial support. It requires an SM80 or later GPU, CUDA tools, upstream attention headers and CUTLASS. If you have these trees, point `JITTOR_EFFICIENT_ATTN_SRC` and `JITTOR_CUTLASS_PATH` to the respective directories. Ordinary calls need neither setting.

FlashAttention is another option. Check precision, head width, masking and gradient needs, then [profile](../../performance/profiling.en.md) to identify the executed kernel. Pass zero dropout for inference.
