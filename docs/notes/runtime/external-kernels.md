# 用 Triton 和 TileLang 编写 CUDA 算子

[返回目录](../index.md) · [English](external-kernels.en.md)

在 Linux CUDA 环境中使用 `jittor.kernels`，把外部内核接入 Jittor 计算图。Jittor 根据 `TensorSpec` 创建结果张量，安排输入依赖和执行流。以下两个示例分别保存为 Python 文件运行，编译器需要读取函数源码。

可以先做 [Triton 练习](../../tutorials/triton_bias_relu.md)，用 NumPy 核对尾块掩码和广播偏置的梯度。没有显卡也可以单独下载 CPU 对照版本。

## Triton：逐元素加法与反向传播

从源码安装时将安装命令末尾的 `.` 换成 `".[triton]"`（Triton 3.9.0，Python 3.11–3.15）。257 个元素需要三个程序实例，每个实例最多处理 128 个元素。最后一块只有一个有效元素，加载和写回都要检查下标。`jt.Function.grad` 返回两个输入各自的梯度。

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

## TileLang：由 Jittor 分配输出

从源码安装时将安装命令末尾的 `.` 换成 `".[tilelang]"`（TileLang 0.1.15，需要 Python 3.10 或更高版本）。编译器依赖 PyTorch，使用独立于 Torch 兼容入口的环境。`out_idx=[]` 表示传入输出缓冲区，形状和类型必须与 `C` 的声明一致。

用 uv 安装时，请单独选择 `tilelang`，不要在同一环境中再选 `cuda12`、`cu124`、`cu126`、`cu128`、`cu129`、`cu13` 或 `cu130`。TileLang 依赖的 PyTorch 对 CUDA 工具包有自己的版本要求。如需测试不同的 CUDA 组合，请分别创建环境。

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

## 移植自己的内核

- `TensorSpec` 放在输出指针的位置。同一次调用的张量必须在同一设备上。按线性地址访问时先保证输入连续，或者显式传入步幅。
- 普通输出必须完整写入，不能覆盖输入。推理中需要复用缓冲区时查看 `BoundOutput`。训练需要自行定义反向传播。
- `prepare_triton_call` 适合重复发射固定配置的内核。改变输入布局或对齐条件后，重新核对编译参数和结果。
