# 自定义算子开发指南

[返回目录](../index.md) · [English](custom-operators.en.md)

当内置算子组合无法高效表达目标算法时，Jittor 提供了从声明式索引重排、内联 C++/CUDA 源码、进程内 NVRTC 内核，到多文件原生 C++ 扩展的分层接口。本页说明各层的选型边界、`jt.code` 家族的写法、自动求导契约，以及融合、多后端和图捕获下的安全规则。

## 什么时候该用哪一层？

| 层次 / 接口 | 适用场景 | 融合与自动求导 | 编译路径与跨后端 |
| --- | --- | --- | --- |
| 原生算子 / `jt.reindex` / `jt.reindex_reduce` | 逐元素运算、广播、自定义坐标映射与多对一归约（如自定义卷积、池化、gather/scatter） | 可并入 `FusedOp` 融合；自动支持一阶与高阶求导 | 标准 JIT；天然跨 CPU / CUDA / ROCm / ACL / Corex 可移植 |
| `jt.code` | 中低频调用的内联 C++/CUDA/ROCm/ACL 算法、显式输出原地写入、首维动态形状、运行时 `data` 参数 | 不透明融合边界（`OpType::other`）；支持 `cpu_grad_src` / `cuda_grad_src`（含 `multi_grad` 单 kernel 反向）或配合 `jt.Function` | 满足条件时自动走进程内 NVRTC，否则透明回退到 `g++` / `nvcc`；可通过 `backend=` 声明加速后端源码归属 |
| `jt.compile_code` | 热路径重复发射的内联 C++/CUDA 算子；预先驻留源码并返回零拷贝 `CompiledCodeHandle`，配合 `scalar_names` 省去字符串拷贝与 `DataMap` 字典分配 | 与 `jt.code` 相同的图语义；缓存前向/反向编译入口槽位，支持 `multi_grad=True` | 与 `jt.code` 相同的执行后端与 NVRTC / `nvcc` 路径 |
| `jt.compile_cuda_kernel` | 纯设备端 `extern "C" __global__` CUDA 内核，需要确定性的进程内 NVRTC 编译、零 `nvcc` 子进程与 CUDA Graph 兼容 | 通过 `CudaLaunchOp` 发射（不透明节点）；通过 Python `grad_fn` 接入自动求导 | 仅 Linux CUDA；进程内 NVRTC 编译并磁盘缓存 CUBIN/PTX，支持类型化标量（`i32`/`i64`/`f32`/`f64`/`bool` 等）与 `params` 参数重排 |
| `triton_call` / `tilelang_call` | 块级分块、共享内存流水线、Tensor Core 融合算子，见 [Triton / TileLang](external-kernels.md) | 外部内核节点（不透明）；通过 `jt.Function` 定义反向传播 | 依赖 Triton / TileLang 编译器（Linux CUDA） |
| `jt.compile_custom_op` / `jt.compile_custom_ops` | 多文件 C++/CUDA 扩展、第三方原生库绑定，或需要自定义 `Op` 子类与 `.jit.cc` 模板（见[JIT 算子源码契约](../../development/runtime/jit-operator-source.md)） | 完整原生 `Op` 能力，可声明 `OpType` 参与融合并实现 `grad` / `grads` | 由 `g++` / `nvcc` 构建共享库并按输入签名缓存；支持 `extra_flags`、`cuda_flags` 与 `backend` 注册 |
| `jt.numpy_code` | 快速原型验证、CPU 侧 SciPy / 数值库回调集成 | 宿主 Python 回调（不透明，不适合热循环）；通过可选 `backward` 回调列表定义反向 | 仅 CPU 宿主执行；设备张量会在执行时同步并拷回主机 |

选型原则：

- **能用原生算子、`jt.reindex` 或 `jt.reindex_reduce` 表达的计算优先留在声明式层**，既能与周围算子自动融合，又能免费获得高阶求导和跨后端移植性。
- **需要共享内存、warp 级原语、自定义扫描或显式原地更新时，再下沉到内联核函数或 DSL**：频繁发射选 `jt.compile_code`（跨 CPU/GPU）或 `jt.compile_cuda_kernel`（纯 CUDA NVRTC），复杂分块矩阵/注意力算子选 [Triton / TileLang](external-kernels.md)。
- **只有需要多翻译单元、外部 C++ 库链接或自定义 `Op` 元数据时，才使用 `jt.compile_custom_ops`**。

## 使用 `jt.code` 编写自定义算法

`jt.code` 提供三种调用形式：

- **单输出**：`jt.code(shape, dtype, inputs=[], cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Var`
- **多输出**：`jt.code(shapes, dtypes, inputs=[], cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Tuple[Var, ...]`
- **显式输出（原地写入）**：`jt.code(inputs, outputs, cpu_src="", ..., cuda_src="", ..., data={}, backend="") -> Tuple[Var, ...]`

### 内置符号与宏

在 `cpu_src`、`cuda_src` 及其对应的 `*_header`、`*_grad_src` 中，Jittor 会按输入/输出序号注入以下符号与宏：

| 符号 / 宏 | 含义 |
| --- | --- |
| `in{i}`、`out{i}`、`out` | 输入与输出对应的 `Var*` 指针；`out` 是 `out0` 的别名（例如 `in0->num`、`out0->set_shape(...)`） |
| `in{i}_p`、`out{i}_p`、`out_p` | 带 `__restrict__` 的数据指针，类型为 `in{i}_type*` / `out{i}_type*` |
| `in{i}_shape{d}`、`out{i}_shape{d}` | 第 `d` 维长度，类型为 `index_t` |
| `in{i}_stride{d}`、`out{i}_stride{d}` | 行优先步幅；最内维恒为 `1`，其余维度由 `@PRECALC` 计算 |
| `in{i}_type`、`out{i}_type` | 对应张量元素的 C++ 类型 |
| `@in{i}(d0, d1, ...)`、`@out{i}(...)`、`@out(...)` | 按行优先多维坐标读写元素 |
| `@alias(name, in0)` | 为 `in0` 或 `out0` 等建立别名，同步映射 `name_p`、`name_shape{d}`、`name_stride{d}`、`name_type` 与 `@name(...)` |
| `@ARGS_DEF` / `@ARGS` | 用于 CUDA `__global__` 声明与调用，打包全部输入/输出的指针与各维形状（尾部含占位参数） |
| `@PRECALC` | 在 CUDA `__global__` 体内展开非最内维的 stride 计算；宿主侧 `CodeOp::jit_run` 已自动调用 |

在 `cuda_src` 中，位于开头的 `__global__` / `__device__` 函数定义会被自动提升到编译单元顶层，剩余语句作为宿主侧发射代码放进 `CodeOp::jit_run()`。

### 常见写法示例

**CPU 循环与 `@alias`：**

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

**CUDA 1D 与 2D 内核：**

```python
import jittor as jt

with jt.flag_scope(use_cuda=1):
    # 1D grid-stride 内核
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

    # 2D dim3 内核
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

**多输出：**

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

**显式输出原地更新：** 直接将已有输出 `Var` 作为第二个参数传入，不分配新缓冲区，写入会进入计算图依赖，未写区域保持原值（注意输出必须是拥有独立可写连续存储的张量，例如由 `jt.array(np.zeros(...))` 或 `jt.empty(...)` 创建，而非未物化的广播视图）：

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
# cache[2] 已更新为 1，其余行仍为 0；后续读取 cache 的算子可见此次写入
```

**动态形状（首维负上界 + `set_shape`）：** 只有**第 0 维**允许声明负值表示最大容量，其余维度必须非负；内核执行结束前调用 `set_shape` 收缩为真实形状（显式输出形式不支持动态形状）：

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

### 运行时参数、预编译句柄与编译选项

**不要用 Python f-string 把运行时数值或张量尺寸直接插值进 `cpu_src` / `cuda_src`。** 每次插值产生不同的源码字符串，都会生成新的 JIT 缓存键并触发完整重编译。

按调用频次和目标后端，有三种更干净的参数传递方式：

1. **`jt.code(..., data={...})`**：适合普通调用。`data` 在 C++ 侧的类型为 `unordered_map<string, double>`，所有值按 `double` 存储；在内核中使用前请显式转换为目标类型（如 `(float)data["scale"]`、`(int)data["k"]` 或 `data.at("scale")`）。修改 `data` 的数值不会触发重编译。

2. **`jt.compile_code(..., scalar_names=(...))`**：适合热路径重复发射。源码只驻留一次，返回的 `CompiledCodeHandle` 按签名缓存编译入口槽位；每次调用通过 `scalars=(...)` 传参，省去 Python 字符串拷贝、源码哈希与 `DataMap` 字典分配。`scalar_names` 中的合法 C 标识符会在宿主启动体（以及各反向源码）开头注入为 `const double <name> = scalar_args[i];`，在 CUDA 内核中作为显式参数传入即可：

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

3. **`jt.compile_cuda_kernel`**：纯设备端 CUDA `extern "C" __global__` 内核，在进程内直接经 NVRTC 编译为磁盘缓存的 CUBIN/PTX，经 `CudaLaunchOp` 原生发射（零 `nvcc` 子进程、零 Python 回调、支持类型化标量 `i32`/`u32`/`f32`/`bool`/`i64`/`u64`/`f64` 以及 `params` 自定义参数顺序）。默认 `prelude=True` 自动提供 `int64_t`、`index_t`、`float16`、`bfloat16` 等类型定义：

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

如果内核形参顺序不是默认的 `(inputs..., outputs..., scalars...)`，可在调用时通过 `params=[("out", 0), ("in", 0), ("i64", n)]` 显式排列参数（支持 `"in"`、`"out"`、`"null"` 与任意标量类型标签）。

**自定义编译选项：** 给返回张量设置 `compile_options` 可向 `g++` / `nvcc` 追加宏定义或头文件搜索路径。Jittor 会把 `FLAGS:` 字符串哈希进 JIT 缓存键，不同选项不会互相污染：

```python
out = jt.code(
    x.shape,
    x.dtype,
    [x],
    cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i) * (in0_type)MY_SCALE;",
)
out.compile_options = {"FLAGS: -DMY_SCALE=4 -I/path/to/include ": 1}
```

对于需要独立多文件构建的原生扩展，使用 `jt.compile_custom_op(header, source, op_name)` 或 `jt.compile_custom_ops(filenames, extra_flags="", cuda_flags="")`，文件组织与 `.jit.cc` 模板规则见[JIT 算子源码契约](../../development/runtime/jit-operator-source.md)。需要快速在 CPU 上接入 NumPy / SciPy 逻辑时，可使用 `jt.numpy_code(shape, dtype, inputs, forward[, backward])`。

## 自动求导与反向契约

### 逐输入反向源码

给 `jt.code` 或 `jt.compile_code` 传入 `cpu_grad_src` / `cuda_grad_src` 列表（按 `inputs` 下标对齐，无需梯度的输入填 `""`），即可为每个输入定义反向计算。反向源码中自动提供以下别名：

- `@in0(...)`、`@in1(...)` 等：前向输入；
- `@dout(...)`：当前被求导输出传回的梯度；
- `@pout(...)`：当前被求导的前向输出本身（多输出时可用 `@pout0(...)`、`@pout1(...)` 访问全部前向输出）；
- `@out(...)` / `@out0(...)`：对应输入 `v_index` 的输出梯度（形状和 dtype 自动匹配该输入）。

用户传入的 `data` 键以及 `jt.compile_code` 的 `scalars` 会自动透传到反向算子中：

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

### 单 kernel 多输入反向（`multi_grad`）

默认情况下，`jt.code` 会对每个需要梯度的输入分别构造并启动一次反向 `CodeOp`。当多个输入的梯度共享读取或中间计算时，可通过 `data={"multi_grad": 1, ...}`（或 `jt.compile_code(..., multi_grad=True)`）启用单 kernel 多输入反向：此时只需在 `cpu_grad_src[0]` / `cuda_grad_src[0]` 中编写一个内核，一次写出 `@out0(...)`、`@out1(...)` 等全部输入梯度。

常用控制键：

| `data` 控制键 | 作用 |
| --- | --- |
| `"multi_grad": 1` | 启用单 kernel 多输入反向（走 `CodeOp::grads`） |
| `"multi_grad_output": k` | 指定哪个前向输出下标 `k`（默认 `0`）绑定为 `@dout` 与 `@pout` |
| `"multi_grad_input_count": m` | 只为前 `m` 个输入生成梯度（默认全部输入） |
| `"multi_grad_read_inputs_mask"` / `"multi_grad_read_outputs_mask"` | 可选整数位掩码，声明反向实际读取的前向输入/输出集合，避免不必要地保留前向张量；当输入掩码为真子集时，保留的前向输入以 `@pin{i}` 访问 |

`multi_grad*` 控制键在进入反向内核前会自动从 `data` 中剥离，普通用户参数（例如 `"scale"`）仍会保留：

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

### 二阶导数与高阶求导

经由 `cpu_grad_src` / `cuda_grad_src` 生成的反向 `CodeOp` 本身是一段用户自定义源码，Jittor 没有关于“这段反向代码如何再随输入变化”的符号求导规则。因此，直接对 `jt.code` 的一阶梯度再次求导（例如 Hessian、梯度惩罚项）会**显式报错**（`RuntimeError: jt.code: cannot differentiate a jt.code gradient again`），而不是静默返回 `0`。

需要高阶导数时，将前向 `jt.code`（或 `jt.compile_code`）包在 `jt.Function` 中，并在 `grad()` 中用**可微的 Jittor 算子**（或另一个同样可微的 `jt.Function`）写出反向；使用 `jt.compile_cuda_kernel` 时同理，通过 `grad_fn(saved_inputs, saved_outputs, *grad_outputs)` 返回可微表达式即可：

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

## 性能、融合、多后端与安全契约

### `CodeOp` 是不透明融合边界

`CodeOp` 使用默认的 `OpType::other`（`FusionRole::kOpaque`）。`FusedOp` 不会把前后的逐元素、广播或归约算子合并进 `CodeOp`，这意味着每次进入和离开 `jt.code` 都会产生一次全局内存落盘。

因此，不要把简单的逐元素算式写进 `jt.code`——直接用原生表达式或 `jt.reindex` / `jt.reindex_reduce` 可以让编译器将其与相邻算子融合成单个核函数。只有当算法收益（共享内存复用、warp 归约、定制扫描或状态更新）高于一次全局内存往返时，自定义核函数才划算。

### 自动 NVRTC 快路径、`nvcc` 回退与 `jt.compile_cuda_kernel`

在 Linux CUDA 构建下，当 `use_nvrtc=1`（且未启用 profiler、核函数搜索或 CUDA Graph 录制）时，`jt.code` 与 `jt.compile_code` 会透明尝试进程内 Auto-NVRTC 编译，命中时省去 `nvcc` 子进程开销：

- **可命中 Auto-NVRTC 的写法**：
  1. 使用 `@ARGS_DEF` / `@ARGS` 的单次内核发射（支持 1D/2D/3D `dim3` 与可选动态共享内存）；
  2. 全 `float32` 单输出的平铺发射模式（`const int64_t n = out0->num; if (n) k<<<(n + B - 1) / B, B>>>(in0_p, ..., out0_p, n, data["a"], ...);`，空 `cuda_header` 且为标准数学策略）。
- **会静默回退到 `nvcc` 的情况**：设置了 `compile_options` 中的 `FLAGS:`，或源码包含 `#include`、`cub::`、CUDA 数学/加速库（`cublas`/`cudnn`/`curand`/`cusparse`）、CUDA Runtime API（`cudaMemcpy`/`cudaMalloc`/`cudaStream` 等）、动态形状 `set_shape`、`printf(`、`template`、`std::vector`/`std::string`、`jittor::` 或多条内核发射语句。
- **需要确定性进程内 NVRTC 时使用 `jt.compile_cuda_kernel`**：它始终通过进程内 NVRTC 编译为磁盘缓存的 CUBIN/PTX 并经 `CudaLaunchOp` 发射，不存在静默回退，且兼容异步执行线程与 CUDA Graph 捕获。

### 多后端源码归属（`backend=`）

`jt.code(..., backend=...)` 与 `jt.compile_code(..., backend=...)` 接受 `""`、`"cuda"`、`"rocm"`、`"acl"` 或 `"corex"`，非法值会在构造期立即报错。

- `backend` 声明的是**设备端源码的归属 SDK**（例如昇腾 ACL SDK 代码必须显式标记 `backend="acl"`，框架已移除基于注释关键字的自动猜测），**它不会切换当前执行设备**。
- 该标记会进入 JIT 缓存键，自动被普通与 `multi_grad` 反向算子继承，并在实际执行后端与源码归属不匹配时在发射前拒绝执行。`cpu_src` 保持独立。
- 完整的后端注册、分派与回退约定见[算子注册、分派与后端回退](../../development/runtime/operator-dispatch.md)。

### 显式 RNG 契约（`uses_rng`）

只要自定义 C++ 或设备端代码读取或推进了主机/设备 RNG 状态（例如自定义 PRNG、`curand` 或 `host_engine`），就必须显式传入 `data={"uses_rng": 1}`：

```python
out = jt.code(
    x.shape,
    x.dtype,
    [x],
    cuda_src=rng_kernel_src,
    data={"uses_rng": 1},
)
```

该标记会向运行时登记此次随机操作，使静态图捕获与重放护栏（`jt.graph_replay`、`jt.capture_step`）知晓该节点具有随机性，避免静默重放过期的随机数结果。图捕获与重放护栏细节见[静态图回放与训练步捕获](../../development/runtime/static-graph-replay.md)。

> **兼容性说明**：若未在 `data` 中传入 `"uses_rng"`，为兼容既有外部代码，`CodeOp` 目前仍保留对源码历史 RNG 标记（`curand`、`host_engine`、`DropoutOpRunner`、`MultinomialOpRunner`、`reserve_acl_random`）的兼容检测并输出一次弃用警告（计划在下次大版本更新中移除该隐式默认行为）；建议显式传入 `data={"uses_rng": 1}`（若源码注释中仅偶发提及这些关键字且算子本身不使用随机数，可显式传入 `data={"uses_rng": 0}` 关闭检测与警告）。

### 显式输出别名与连续性规则

- `CodeOp` 要求所有输出缓冲区满足连续存储（`output->is_contiguous()`）。在显式输出形式 `jt.code(inputs, outputs, ...)` 中，每个输出 `Var` 都必须拥有与自身形状匹配的可写连续存储，不能传入广播视图或底层存储小于视图形状的步幅视图。
- **不重叠别名规则**：`jt.code` 对应单次发射；仅当读取区域与写入区域严格不重叠时，输入与显式输出才允许指向同一个 `Var`。禁止在同一次发射中由一个线程读取另一个线程正在写入的区域，否则会产生跨线程读写数据竞争。
- 使用 `jt.compile_cuda_kernel` 时，非连续输入会在发射前自动转换为连续布局，所有输出均按 `outputs` 规格新分配独立缓冲区。
