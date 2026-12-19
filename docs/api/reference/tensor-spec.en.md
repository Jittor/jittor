# jittor.kernels.TensorSpec

`class jittor.kernels.TensorSpec(shape, dtype='float32')`

<!-- implementation -->

Describe one fresh output of an external kernel. Put the specification in the output pointer position of [triton_call](triton-call.en.md). Jittor allocates the result on the device indicated by the inputs. You can construct the specification on the CPU without launching a kernel.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `shape` | Sequence of integers | Required | Sizes of the output axes in logical order. Each size must be a concrete nonnegative integer. A value of `-1`, a Boolean or a floating-point size raises `ValueError`. |
| `dtype` | String or object convertible to a dtype name | `'float32'` | Element type such as `'float16'`. Pass `x.dtype` to keep the input type. The name is stored as a string. Constructing it does not check backend support. |

## Return value and allocation

Returns an immutable `TensorSpec` with a tuple `shape` and a string `dtype`. It holds no tensor data. Each specification passed to a kernel requests a distinct contiguous output. The kernel must write every valid position. The shape determines the number of elements while the kernel computes the actual offsets.

For a partial write, Triton calls can use `InitializedOutput(initial)` to copy initial values from a contiguous tensor. For inference that reuses existing output storage, see `BoundOutput` in the [external kernel guide](../../notes/runtime/external-kernels.en.md).

## Example

Assume four features per row. A kernel can return a transformed matrix and a statistic per row. Give each output its own shape and precision.

```python
import jittor as jt
from jittor.kernels import TensorSpec

jt.flags.use_cuda = 0
x = jt.ones(3, 4, dtype="float16")
matrix = TensorSpec(x.shape, x.dtype)
row_stats = TensorSpec((x.shape[0],))
assert matrix.shape == (3, 4) and matrix.dtype == "float16"
assert row_stats.shape == (3,) and row_stats.dtype == "float32"
assert TensorSpec([3, 0]).shape == (3, 0)
try:
    TensorSpec((3, -1))
except ValueError as error:
    assert "nonnegative" in str(error)
else:
    raise AssertionError("Expected a concrete output shape")
print(matrix.shape, row_stats.shape)
```

Expect `(3, 4) (3,)`. See [triton_call](triton-call.en.md) for a launch that allocates and writes multiple outputs.
