# jittor.kernels.triton_call

`jittor.kernels.triton_call(kernel, *args, grid, **kwargs)`

<!-- implementation -->

在 Jittor 的 CUDA 计算流上运行 Triton 内核，并将输出接入计算图。需要 Linux、NVIDIA CUDA 设备和 Triton。请从 Python 文件或能提供函数源码的 Notebook 启动，方便 Triton 读取被装饰的函数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `kernel` | Triton 内核 | 必填 | 用 `@triton.jit` 或 `@triton.autotune` 装饰的函数。传入函数对象，网格通过 `grid` 指定。 |
| `*args` | 位置参数 | 按内核声明 | 按形参顺序传入张量、标量和输出描述。把 [TensorSpec](tensor-spec.md) 放在输出指针对应的位置，至少要声明一个输出。同次调用的张量应在同一个 CUDA 设备上。 |
| `grid` | 整数、元组或可调用对象 | 必填，限关键字 | 指定一至三维的程序实例数量。可传 `(programs,)` 或根据元参数返回网格的函数。每个程序处理多少元素取决于内核实现。 |
| `**kwargs` | 关键字参数 | 无 | 传入内核常量和编译选项，例如 `BLOCK=128` 或 `num_warps=4`。张量请按位置传入。改变编译期常量可能触发重新编译。 |

## 返回值与布局

若只声明一个普通输出，返回一个 `jt.Var`。声明多个时，返回按输出参数出现顺序排列的元组。在延迟执行模式下，调用返回时内核可能尚未执行。需要在主机上检查结果前可用 `sync()` 等待。

内核按线性地址读取时，先确认输入连续。传入带步长的切片时，可先用 `contiguous()` 整理，或在内核中显式按步长寻址。普通输出没有初值保证。对部分有效的尾块，读取和写入都需要掩码。

## 示例：一次调用返回两个结果

使用 5 个元素和宽度为 4 的块。最后一个块只有第一个位置有效。两个输出分别保存原值的相反数和平方。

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

`out` 只描述形状和类型，重复使用会请求两个独立的输出张量。若要参与训练，使用 `jt.Function` 明确给出反向计算。参见[带偏置的 ReLU 与广播梯度](../../tutorials/triton_bias_relu.md)。
