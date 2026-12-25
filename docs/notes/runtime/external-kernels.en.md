# CUDA operations with Triton and TileLang

[Contents](../index.en.md) · [中文](external-kernels.md)

On Linux with CUDA, connect an external kernel to the Jittor graph using `jittor.kernels`. Jittor allocates results from `TensorSpec` and schedules input dependencies and streams. Run each example as a Python file so the compiler can inspect its source.

Start with the [Triton exercise](../../tutorials/triton_bias_relu.en.md) to compare a masked launch with a NumPy reference and check a broadcast bias gradient. You can download the CPU reference separately.

## Triton addition and backward

When installing from source, replace the final `.` with `".[triton]"` (Triton 3.9.0, Python 3.11–3.15). For 257 elements we launch three programs processing 128 elements each. Only one element in the last program is valid, so mask both loads and stores. `jt.Function.grad` returns a gradient for each input.

```python
import jittor as jt
import triton
import triton.language as tl
from jittor.kernels import TensorSpec, triton_call

@triton.jit
def add(X, Y, O, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < N, 0) + tl.load(Y + i, i < N, 0)
    tl.store(O + i, value, i < N)

class Add(jt.Function):
    def execute(self, x, y):
        return triton_call(add, x, y, TensorSpec(x.shape, x.dtype),
                           N=x.numel(), BLOCK=128,
                           grid=((x.numel() + 127) // 128,))

    def grad(self, dout):
        return dout, dout

with jt.flag_scope(use_cuda=1):
    x = jt.ones((257,))
    y = jt.ones((257,))
    z = Add()(x, y).sync()
    assert str(z.device).startswith("cuda")
    dx = jt.grad(z.sum(), x)
    assert z.sum().item() == 514 and dx.sum().item() == 257
    print(z.shape, dx.shape)
```

## TileLang with Jittor-owned output

When installing from source, replace the final `.` with `".[tilelang]"` (TileLang 0.1.15, Python 3.10 or newer). The compiler depends on PyTorch, so use an environment separate from the Torch shim. `out_idx=[]` passes an output buffer whose shape and dtype must match `C`.

With uv, select `tilelang` separately from the `cuda12`, `cu124`, `cu126`, `cu128`, `cu129`, `cu13` and `cu130` extras. PyTorch, a dependency of TileLang, has its own CUDA toolkit requirements. Use separate environments to test different CUDA combinations.

```python
import jittor as jt
import tilelang
import tilelang.language as T
from jittor.kernels import TensorSpec, tilelang_call

@T.prim_func
def add_tile(A: T.Tensor((256,), "float32"),
             B: T.Tensor((256,), "float32"),
             C: T.Tensor((256,), "float32")):
    with T.Kernel(2, threads=128) as block:
        for i in T.Parallel(128):
            index = block * 128 + i
            C[index] = A[index] + B[index]

kernel = tilelang.compile(add_tile, out_idx=[], target="cuda",
                          execution_backend="tvm_ffi")
with jt.flag_scope(use_cuda=1):
    x, y = jt.ones((256,)), jt.ones((256,))
    z = tilelang_call(kernel, x, y, TensorSpec((256,)))
    z.sync()
    assert str(z.device).startswith("cuda")
    assert z.sum().item() == 512
    print(z.shape)
```

## Port your kernel

- Put `TensorSpec` at the output pointer position. Keep tensors on one device. Ensure contiguous inputs for linear addressing or pass explicit strides.
- Write every ordinary output without overwriting inputs. See `BoundOutput` for inference buffer reuse. Define a backward rule for training.
- Use `prepare_triton_call` for repeated launches with fixed configuration. Recheck specialization and outputs when input layout or alignment changes.
