# jittor.kernels.triton_call

`jittor.kernels.triton_call(kernel, *args, grid, **kwargs)`

<!-- implementation -->

Run a Triton kernel on the Jittor CUDA compute stream and attach its outputs to the graph. This requires Linux, NVIDIA CUDA and Triton. Run from a Python file or a notebook that exposes the source of decorated functions to the compiler.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `kernel` | Triton kernel | Required | A function decorated with `@triton.jit` or `@triton.autotune`. Pass the function itself and supply the grid separately. |
| `*args` | Positional arguments | As declared by the kernel | Supply tensors, scalars and output specifications in parameter order. Put a [TensorSpec](tensor-spec.en.md) at each fresh output pointer and declare at least one output. Use the same CUDA device for all tensors. |
| `grid` | Integer, tuple or callable | Required keyword | Number of program instances along one to three dimensions. Pass `(programs,)` or a function returning the grid from the metadata. The kernel determines the amount of work per instance. |
| `**kwargs` | Keyword arguments | None supplied | Kernel constants and compilation options such as `BLOCK=128` or `num_warps=4`. Pass tensors positionally. Changing a compile-time constant can trigger compilation. |

## Return value and layout

One regular output gives a `jt.Var`. Multiple outputs give a tuple in output argument order. With lazy execution the kernel may still be pending when the function returns. Use `sync()` to wait before inspecting results on the host.

For linear pointer arithmetic, check that the input is contiguous. Materialize strided slices with `contiguous()` or implement explicit stride arithmetic. Regular outputs have no guaranteed initial value. Mask loads and stores on a partial final tile.

## Example with two outputs

Use five elements and blocks of four. Only the first position of the last block is valid. Return both the negated values and their squares.

<!-- example-device: cuda-triton -->
```python
import jittor as jt
import triton
import triton.language as tl
from jittor.kernels import TensorSpec, triton_call

@triton.jit
def two_results(X, Negative, Square, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    value = tl.load(X + i, mask=valid, other=0.0)
    tl.store(Negative + i, -value, mask=valid)
    tl.store(Square + i, value * value, mask=valid)

with jt.flag_scope(use_cuda=1):
    x = jt.array([-2., -1., 0., 1., 3.])
    out = TensorSpec(x.shape, x.dtype)
    negative, square = triton_call(
        two_results, x, out, out, N=x.numel(), BLOCK=4,
        grid=lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),),
    )
    assert negative.sync().location() == square.sync().location() == "device"
    assert negative.tolist() == [2., 1., 0., -1., -3.]
    assert square.tolist() == [4., 1., 0., 1., 9.]
    print(square.tolist())
```

`out` describes a shape and dtype. Reusing it requests two independent output tensors. To train through a kernel, supply its backward computation with `jt.Function`. See [biased ReLU and broadcast gradients](../../tutorials/triton_bias_relu.en.md).
