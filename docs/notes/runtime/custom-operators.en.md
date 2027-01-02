# Custom operator developer guide

[Contents](../index.en.md) · [中文](custom-operators.md)

When built-in operators cannot express an algorithm efficiently, Jittor offers layered extension points ranging from declarative reindexing and inline C++/CUDA code to in-process NVRTC kernels and multi-file native extensions. This guide explains how to choose a layer, write kernels with the `jt.code` family, wire up autograd, and uphold Jittor's fusion, multi-backend, and graph-capture safety contracts.

## Choosing the right layer

| Layer / API | Best for | Fusion & autograd | Compilation & portability |
| --- | --- | --- | --- |
| Native ops / `jt.reindex` / `jt.reindex_reduce` | Elementwise math, broadcasting, custom index mappings, and many-to-one reductions (custom conv, pooling, gather/scatter) | Fuses into `FusedOp`; automatic 1st-order and higher-order derivatives | Standard JIT; portable across CPU, CUDA, ROCm, ACL, and Corex |
| `jt.code` | Inline C++/CUDA/ROCm/ACL algorithms, explicit-output in-place writes, dynamic dim-0 shapes, and runtime `data` scalars | Opaque fusion barrier (`OpType::other`); supports `cpu_grad_src` / `cuda_grad_src` (including single-kernel `multi_grad`) or `jt.Function` | Uses in-process Auto-NVRTC when eligible and falls back to `g++` / `nvcc` otherwise; supports explicit `backend=` provenance |
| `jt.compile_code` | Repeated hot-path launches of inline C++/CUDA code; pre-interns source into a zero-copy `CompiledCodeHandle` and replaces `DataMap` dicts with `scalar_names` | Same graph semantics as `jt.code`; caches compiled entry slots for forward and backward, supports `multi_grad=True` | Same backend and NVRTC / `nvcc` paths as `jt.code` |
| `jt.compile_cuda_kernel` | Pure-device `extern "C" __global__` CUDA kernels requiring guaranteed in-process NVRTC compilation, zero `nvcc` subprocesses, and CUDA Graph compatibility | Launches via `CudaLaunchOp` (opaque node); integrates with autograd through a Python `grad_fn` | Linux CUDA only; in-process NVRTC with disk-cached CUBIN/PTX, typed scalars (`i32`/`i64`/`f32`/`f64`/`bool`, etc.), and explicit `params` ordering |
| `triton_call` / `tilelang_call` | Block-tiled shared-memory pipelines and Tensor Core kernels; see [Triton and TileLang](external-kernels.en.md) | External kernel node (opaque); define backward via `jt.Function` | Uses Triton / TileLang compilers (Linux CUDA) |
| `jt.compile_custom_op` / `jt.compile_custom_ops` | Multi-file C++/CUDA extensions, external C++ library bindings, or custom `Op` subclasses with `.jit.cc` templates (see [JIT operator source contract](../../development/runtime/jit-operator-source.en.md)) | Full native `Op` capabilities (`OpType` for fusion, custom `grad` / `grads`) | Builds cached shared libraries via `g++` / `nvcc`; supports `extra_flags`, `cuda_flags`, and `backend` registration |
| `jt.numpy_code` | Rapid prototyping or CPU-side SciPy / linear-algebra callbacks | Host Python callback (opaque, not for hot GPU loops); optional `backward` callback list | Host CPU only; device tensors synchronize and copy to host |

Rules of thumb:

- **Stay in native ops, `jt.reindex`, or `jt.reindex_reduce` whenever possible.** You get automatic `FusedOp` fusion, higher-order derivatives, and cross-backend portability for free.
- **Drop to inline kernels or GPU DSLs when the algorithm genuinely needs shared memory, warp primitives, custom scans, or explicit in-place updates.** Prefer `jt.compile_code` (CPU/GPU) or `jt.compile_cuda_kernel` (pure CUDA NVRTC) on hot paths, and [Triton / TileLang](external-kernels.en.md) for block-level GPU schedules.
- **Reserve `jt.compile_custom_ops` for multi-file native extensions, external library links, or custom `Op` metadata.**

## Writing custom algorithms with `jt.code`

`jt.code` accepts three calling forms:

- **Single output**: `jt.code(shape, dtype, inputs=[], cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Var`
- **Multi-output**: `jt.code(shapes, dtypes, inputs=[], cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Tuple[Var, ...]`
- **Explicit output (in-place write)**: `jt.code(inputs, outputs, cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Tuple[Var, ...]`

### Built-in symbols and macros

Inside `cpu_src`, `cuda_src`, and their matching `*_header` and `*_grad_src` strings, Jittor defines symbols indexed by input and output position:

| Symbol / macro | Meaning |
| --- | --- |
| `in{i}`, `out{i}`, `out` | `Var*` pointers for inputs and outputs; `out` aliases `out0` (e.g., `in0->num`, `out0->set_shape(...)`) |
| `in{i}_p`, `out{i}_p`, `out_p` | `__restrict__` element pointers of type `in{i}_type*` / `out{i}_type*` |
| `in{i}_shape{d}`, `out{i}_shape{d}` | Extent of dimension `d`, typed as `index_t` |
| `in{i}_stride{d}`, `out{i}_stride{d}` | Row-major stride; the innermost stride is `1` and outer strides are computed by `@PRECALC` |
| `in{i}_type`, `out{i}_type` | Element C++ type of the tensor |
| `@in{i}(d0, d1, ...)`, `@out{i}(...)`, `@out(...)` | Row-major multi-dimensional element indexing |
| `@alias(name, in0)` | Aliases `in0` or `out0` along with `name_p`, `name_shape{d}`, `name_stride{d}`, `name_type`, and `@name(...)` |
| `@ARGS_DEF` / `@ARGS` | Packs all input/output pointers and shape extents (plus a trailing dummy arg) for CUDA `__global__` declarations and launches |
| `@PRECALC` | Emits non-innermost stride declarations inside CUDA `__global__` kernels (already emitted automatically in host `CodeOp::jit_run()`) |

In `cuda_src`, leading `__global__` and `__device__` definitions are automatically lifted to file scope, while the remaining statements form the host launch body inside `CodeOp::jit_run()`.

### Common patterns

**CPU loop with `@alias`:**

```python
import jittor as jt

with jt.flag_scope(use_cuda=0):
    x = jt.array([3.0, 1.0, 2.0])
    y = jt.code(
        x.shape,
        x.dtype,
        [x],
        cpu_header="#include <algorithm>\n@alias(a, in0)\n@alias(b, out)",
        cpu_src="""
            for (int i = 0; i < a_shape0; ++i)
                @b(i) = @a(i);
            std::sort(&@b(0), &@b(a_shape0));
        """,
    )
```

**CUDA 1D and 2D kernels:**

```python
import jittor as jt

with jt.flag_scope(use_cuda=1):
    # 1D grid-stride kernel
    x = jt.arange(1024, dtype="float32")
    y = jt.code(
        x.shape,
        x.dtype,
        [x],
        cuda_src="""
            __global__ static void scale_1d(@ARGS_DEF) {
                @PRECALC
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                int stride = blockDim.x * gridDim.x;
                for (; i < in0_shape0; i += stride)
                    @out(i) = @in0(i) * (in0_type)2.0f + (in0_type)1.0f;
            }
            scale_1d<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
        """,
    )

    # 2D dim3 kernel
    a = jt.ones((64, 96), dtype="float32")
    b = jt.ones((64, 96), dtype="float32") * 3.0
    z = jt.code(
        a.shape,
        a.dtype,
        [a, b],
        cuda_src="""
            __global__ static void fuse_2d(@ARGS_DEF) {
                @PRECALC
                int i = blockIdx.y * blockDim.y + threadIdx.y;
                int j = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < in0_shape0 && j < in0_shape1)
                    @out(i, j) = @in0(i, j) * @in1(i, j) + @in0(i, j);
            }
            fuse_2d<<<dim3((in0_shape1 + 15) / 16, (in0_shape0 + 15) / 16), dim3(16, 16)>>>(@ARGS);
        """,
    )
```

**Multiple outputs:**

```python
a = jt.array([3.0, 2.0, 1.0])
mn, mx = jt.code(
    [(1,), (1,)],
    [a.dtype, a.dtype],
    [a],
    cpu_header="#include <algorithm>",
    cpu_src="""
        @out0(0) = @out1(0) = @in0(0);
        for (int i = 1; i < in0_shape0; ++i) {
            @out0(0) = std::min(@out0(0), @in0(i));
            @out1(0) = std::max(@out1(0), @in0(i));
        }
    """,
)
```

**Explicit-output in-place update:** Pass existing output `Var`s as the second argument. No new buffer is allocated, writes are tracked in the computation graph, and untouched elements keep their previous values (outputs must own writable contiguous storage matching their shape, such as buffers from `jt.array(np.zeros(...))` or `jt.empty(...)`, not unmaterialized broadcast views):

```python
import numpy as np
import jittor as jt

cache = jt.array(np.zeros((4, 8), dtype="float32"))
row = jt.array(np.ones((8,), dtype="float32"))
with jt.flag_scope(use_cuda=0):
    jt.code(
        [row],
        [cache],
        cpu_src="""
            for (int i = 0; i < in0_shape0; ++i)
                @out0(2, i) = @in0(i);
        """,
    )
# cache[2] is now 1 while the other rows remain 0; later readers see the update
```

**Dynamic shape (negative dim-0 bound + `set_shape`):** Only **dimension 0** may be negative to declare an upper-bound capacity; remaining dimensions must be non-negative. Call `set_shape` before returning to commit the actual output shape (not supported in the explicit-output form):

```python
a = jt.array([5, -4, 3, -2, 1])
with jt.flag_scope(use_cuda=0):
    pos, neg = jt.code(
        [(-5,), (-5,)],
        [a.dtype, a.dtype],
        [a],
        cpu_src="""
            int n_pos = 0, n_neg = 0;
            for (int i = 0; i < in0_shape0; ++i) {
                if (@in0(i) > 0) @out0(n_pos++) = @in0(i);
                else @out1(n_neg++) = @in0(i);
            }
            out0->set_shape({n_pos});
            out1->set_shape({n_neg});
        """,
    )
```

### Runtime parameters, compiled handles, and compiler flags

**Avoid Python f-string interpolation of runtime values or tensor sizes into `cpu_src` / `cuda_src`.** Every distinct source string produces a distinct JIT cache key and triggers a fresh compilation.

Choose one of these three parameter-passing mechanisms instead:

1. **`jt.code(..., data={...})`**: Best for general use. `data` is stored on the C++ side as `unordered_map<string, double>`; cast values explicitly to the required type (e.g., `(float)data["scale"]`, `(int)data["k"]`, or `data.at("scale")`). Changing values in `data` does not recompile the kernel.

2. **`jt.compile_code(..., scalar_names=(...))`**: Best for repeated hot-path launches. Source is interned once into a reusable `CompiledCodeHandle` that caches compiled entry slots by signature and passes runtime scalars via `scalars=(...)` without Python string copying, source hashing, or `DataMap` allocation. Each C identifier in `scalar_names` is injected as `const double <name> = scalar_args[i];` at the start of the host body (and any backward bodies); forward them as explicit kernel arguments on CUDA:

```python
import jittor as jt

affine_k = jt.compile_code(
    cpu_src="""
        for (index_t i = 0; i < in0->num; ++i)
            out0_p[i] = (out0_type)((float)alpha * (float)in0_p[i] + (float)beta);
    """,
    cuda_src="""
        __global__ static void affine_fwd_k(
            const in0_type* __restrict__ x,
            out0_type* __restrict__ y,
            int64_t n,
            float a,
            float b
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = (out0_type)(a * (float)x[i] + b);
        }
        int64_t n = in0->num;
        if (n > 0)
            affine_fwd_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)alpha, (float)beta);
    """,
    scalar_names=("alpha", "beta"),
)

with jt.flag_scope(use_cuda=1):
    x = jt.arange(512, dtype="float32")
    y1 = affine_k(x.shape, x.dtype, [x], scalars=(1.5, -0.25))
    y2 = affine_k(x.shape, x.dtype, [x], scalars=(-2.0, 0.5))
```

3. **`jt.compile_cuda_kernel`**: Compiles a pure-device `extern "C" __global__` CUDA kernel in-process via NVRTC into a disk-cached CUBIN/PTX and launches it directly via `CudaLaunchOp`—zero `nvcc` subprocesses, zero Python launch callbacks, typed scalars (`i32`/`u32`/`f32`/`bool`/`i64`/`u64`/`f64`), and optional custom `params` ordering. By default (`prelude=True`), typedefs such as `int64_t`, `index_t`, `float16`, and `bfloat16` are pre-declared:

```python
import jittor as jt

saxpy_k = jt.compile_cuda_kernel(
    source=r"""
    extern "C" __global__ void saxpy_nvrtc(
        const float* __restrict__ x,
        const float* __restrict__ y,
        float* __restrict__ out,
        int64_t n,
        float alpha
    ) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) out[i] = alpha * x[i] + y[i];
    }
    """,
    name="saxpy_nvrtc",
    scalar_types=("i64", "f32"),
)

with jt.flag_scope(use_cuda=1):
    x = jt.ones((4096,), dtype="float32")
    y = jt.ones((4096,), dtype="float32") * 2.0
    n = int(x.numel())
    out = saxpy_k(
        grid=((n + 255) // 256,),
        block=(256,),
        inputs=[x, y],
        outputs=(x.shape, x.dtype),
        scalars=(n, 2.5),
    )
```

If your kernel parameter list does not follow the default `(inputs..., outputs..., scalars...)` order, pass `params=[("out", 0), ("in", 0), ("i64", n)]` at launch (supporting `"in"`, `"out"`, `"null"`, and any scalar type tag).

**Compiler flags (`compile_options`):** Attach `compile_options` to the output `Var` to pass preprocessor definitions or include paths to `g++` / `nvcc`. `FLAGS:` entries are hashed into the `CodeOp` JIT key so distinct flag sets remain isolated:

```python
out = jt.code(
    x.shape,
    x.dtype,
    [x],
    cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i) * (in0_type)MY_SCALE;",
)
out.compile_options = {"FLAGS: -DMY_SCALE=4 -I/path/to/include ": 1}
```

For multi-file native extensions, use `jt.compile_custom_op(header, source, op_name)` or `jt.compile_custom_ops(filenames, extra_flags="", cuda_flags="")`; see the [JIT operator source contract](../../development/runtime/jit-operator-source.en.md) for companion `.jit.cc` templates and KernelIR rules. For quick CPU-side NumPy or SciPy prototypes, use `jt.numpy_code(shape, dtype, inputs, forward[, backward])`.

## Autograd and backward contracts

### Per-input gradient sources

Pass `cpu_grad_src` / `cuda_grad_src` lists aligned with `inputs` (use `""` for inputs that do not require gradients). Each gradient source receives built-in aliases:

- `@in0(...)`, `@in1(...)`, ...: original forward inputs;
- `@dout(...)`: incoming gradient of the differentiated output;
- `@pout(...)`: the differentiated forward output itself (with `@pout0(...)`, `@pout1(...)`, ... available for all forward outputs);
- `@out(...)` / `@out0(...)`: output buffer for the gradient with respect to input `v_index` (matching that input's shape and dtype).

User `data` entries and `jt.compile_code` `scalars` are forwarded automatically to the backward `CodeOp`:

```python
with jt.flag_scope(use_cuda=0):
    x = jt.array([1.0, 2.0, 3.0])
    y = jt.code(
        x.shape,
        x.dtype,
        [x],
        cpu_header="#include <cmath>",
        cpu_src="""
            for (int i = 0; i < in0_shape0; ++i)
                @out(i) = std::exp(@in0(i));
        """,
        cpu_grad_src=["""
            for (int i = 0; i < in0_shape0; ++i)
                @out(i) = @dout(i) * @pout(i);
        """],
    )
    dx = jt.grad(y.sum(), x)
```

### Single-kernel multi-input backward (`multi_grad`)

By default, `jt.code` launches one backward `CodeOp` per differentiable input. When computing gradients for multiple inputs shares loads or intermediate values, pass `data={"multi_grad": 1, ...}` (or `jt.compile_code(..., multi_grad=True)`) and provide a single backward kernel in `cpu_grad_src[0]` / `cuda_grad_src[0]` that writes `@out0(...)`, `@out1(...)`, ... in one launch.

Common control keys:

| `data` control key | Behavior |
| --- | --- |
| `"multi_grad": 1` | Enables single-kernel multi-input backward (`CodeOp::grads`) |
| `"multi_grad_output": k` | Selects which forward output index `k` (default `0`) binds to `@dout` and `@pout` |
| `"multi_grad_input_count": m` | Computes gradients only for the first `m` inputs (default: all inputs) |
| `"multi_grad_read_inputs_mask"` / `"multi_grad_read_outputs_mask"` | Optional integer bitmasks declaring which forward inputs/outputs the backward actually reads, avoiding pinning unneeded tensors; when the input mask is a strict subset, kept inputs are exposed as `@pin{i}` |

`multi_grad*` control keys are stripped from `data` before the backward kernel runs, while user keys (such as `"scale"`) are preserved:

```python
with jt.flag_scope(use_cuda=0):
    a = jt.array([1.0, 2.0, 3.0])
    b = jt.array([4.0, 5.0, 6.0])
    c = jt.code(
        a.shape,
        a.dtype,
        [a, b],
        cpu_src="""
            for (int i = 0; i < in0_shape0; ++i)
                @out(i) = data.at("scale") * @in0(i) * @in1(i);
        """,
        cpu_grad_src=["""
            for (int i = 0; i < in0_shape0; ++i) {
                @out0(i) = data.at("scale") * @dout(i) * @in1(i);
                @out1(i) = data.at("scale") * @dout(i) * @in0(i);
            }
        """],
        data={"scale": 2.5, "multi_grad": 1, "multi_grad_output": 0},
    )
    ga, gb = jt.grad(c.sum(), [a, b])
```

### Second-order and higher-order derivatives

The backward op built from `cpu_grad_src` / `cuda_grad_src` is opaque user source, and Jittor has no symbolic rule describing how that backward code varies with its inputs. Differentiating a `jt.code` gradient a second time (for a Hessian or gradient penalty) therefore raises `RuntimeError` (`jt.code: cannot differentiate a jt.code gradient again`) instead of silently returning `0`.

When higher-order derivatives are needed, wrap the forward `jt.code` (or `jt.compile_code`) in a `jt.Function` whose `grad()` method is written with **differentiable Jittor ops** (or another differentiable `jt.Function`). With `jt.compile_cuda_kernel`, pass a differentiable Python `grad_fn(saved_inputs, saved_outputs, *grad_outputs)` in the same way:

```python
import jittor as jt

class Cube(jt.Function):
    def execute(self, x):
        self.save_vars = x
        return jt.code(
            x.shape,
            x.dtype,
            [x],
            cpu_src="""
                for (int i = 0; i < in0_shape0; ++i)
                    @out(i) = @in0(i) * @in0(i) * @in0(i);
            """,
        )

    def grad(self, dout):
        x = self.save_vars
        return dout * 3.0 * x * x

with jt.flag_scope(use_cuda=0):
    x = jt.array([2.0, -1.5])
    y = Cube()(x)
    dy = jt.grad(y.sum(), x)     # 3 * x^2
    d2y = jt.grad(dy.sum(), x)   # 6 * x
```

## Performance, fusion, multi-backend, and safety contracts

### `CodeOp` is an opaque fusion barrier

`CodeOp` keeps the default `OpType::other` (`FusionRole::kOpaque`). `FusedOp` cannot merge surrounding elementwise, broadcast, or reduction ops into a `CodeOp`, so every `jt.code` boundary forces a round trip through global memory.

Avoid wrapping simple elementwise or reduction formulas in `jt.code`—native ops, `jt.reindex`, and `jt.reindex_reduce` let `FusedOp` fuse neighboring work into one kernel. Use custom kernels when algorithmic gains (shared-memory tiling, warp reductions, custom scans, stateful updates) outweigh the fusion barrier.

### Auto-NVRTC fast path vs. `nvcc` fallback and `jt.compile_cuda_kernel`

On Linux CUDA builds with `use_nvrtc=1` (outside profiling, kernel search, and CUDA Graph recording), `jt.code` and `jt.compile_code` transparently attempt in-process Auto-NVRTC compilation before falling back to `nvcc`:

- **Eligible for Auto-NVRTC**:
  1. A single kernel launch using `@ARGS_DEF` / `@ARGS` (supporting 1D/2D/3D `dim3` grids/blocks and optional shared memory);
  2. A flat all-`float32` single-output launch (`const int64_t n = out0->num; if (n) k<<<(n + B - 1) / B, B>>>(in0_p, ..., out0_p, n, data["a"], ...);` with empty `cuda_header` and standard math policy).
- **Triggers silent `nvcc` fallback**: `compile_options` containing `FLAGS:`, or source using `#include`, `cub::`, CUDA libraries (`cublas`/`cudnn`/`curand`/`cusparse`), runtime CUDA API calls (`cudaMemcpy`, `cudaMalloc`, `cudaStream`, etc.), dynamic `set_shape`, `printf(`, C++ `template`, `std::vector`/`std::string`, `jittor::`, or multiple launches in one `cuda_src`.
- **Use `jt.compile_cuda_kernel` for guaranteed in-process NVRTC**: it always compiles pure-device `extern "C" __global__` code in-process to disk-cached CUBIN/PTX and launches via `CudaLaunchOp`—with no `nvcc` subprocess, no silent fallback, and full compatibility with the async worker and CUDA Graph capture.

### Multi-backend source provenance (`backend=`)

`jt.code(..., backend=...)` and `jt.compile_code(..., backend=...)` accept `""`, `"cuda"`, `"rocm"`, `"acl"`, or `"corex"`; unknown values are rejected at construction.

- `backend` tags **which accelerator SDK the device source targets** (for example, Ascend ACL SDK code must specify `backend="acl"`; comment-based heuristics were removed). **It does not change the active execution device.**
- The marker enters the JIT cache key, propagates automatically to both single- and multi-output gradient `CodeOp`s, and rejects mismatched accelerator targets before launch. `cpu_src` remains independent.
- See [Operator registration, dispatch and fallback](../../development/runtime/operator-dispatch.en.md) for full backend dispatch and fallback rules.

### Explicit RNG contract (`uses_rng`)

Whenever custom host or device code reads or advances RNG state (such as a custom PRNG, `curand`, or `host_engine`), pass `data={"uses_rng": 1}` explicitly:

```python
out = jt.code(
    x.shape,
    x.dtype,
    [x],
    cuda_src=rng_kernel_src,
    data={"uses_rng": 1},
)
```

This records the op as stochastic with the runtime so graph-capture and replay guards (`jt.graph_replay`, `jt.capture_step`) never replay frozen random outputs. See [Static graph replay and training-step capture](../../development/runtime/static-graph-replay.en.md) for replay guard behavior.

> **Compatibility note**: when `"uses_rng"` is omitted from `data`, `CodeOp` currently retains a deprecated fallback scan for legacy RNG source markers (`curand`, `host_engine`, `DropoutOpRunner`, `MultinomialOpRunner`, `reserve_acl_random`) and emits a one-time warning so existing external callers continue to work safely (scheduled for removal in the next major release). Prefer passing `data={"uses_rng": 1}` explicitly (or `data={"uses_rng": 0}` to opt out if a non-RNG kernel merely mentions those tokens in comments).

### Explicit-output aliasing and contiguity rules

- Every `CodeOp` output buffer must be contiguous (`output->is_contiguous()`). In the explicit-output form `jt.code(inputs, outputs, ...)`, each output `Var` must own writable contiguous storage matching its shape; broadcast views and strided views backed by smaller storage cannot be written.
- **Disjoint aliasing rule**: because a `jt.code` call executes as a single launch, an input and an explicit output may alias the same `Var` **only on strictly disjoint regions**—no thread may read a region that another thread writes in the same launch, or cross-thread read-write races will occur.
- With `jt.compile_cuda_kernel`, non-contiguous inputs are automatically made contiguous before launch, and outputs are always freshly allocated from their `(shape, dtype)` specs.
