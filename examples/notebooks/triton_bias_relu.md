---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 用 Triton 写一个带偏置的 ReLU，并验证反向传播

假设模型对矩阵的每列加一个偏置，再把负值截断为零。我们把这两步写进一个 Triton 内核，接到 Jittor 计算图上。一个小例子就能检查三个容易出错的地方，包括尾块越界、广播轴和偏置梯度。

CPU 版使用 NumPy 和原生 Jittor 验证数学公式和分块方式。CUDA 版还需要 Linux、NVIDIA 显卡、CUDA 工具链和 Triton。请使用新进程或新内核。可先读[自定义算子](custom_op.md)，了解 `jt.Function` 的调用方式。

在仓库根目录从源码安装 Jittor 时，选择 `.[triton]` 扩展依赖即可安装该版本指定的 Triton。本课使用 Triton 3.9.0。CPU 版只需 Jittor 和 NumPy。

## 建立独立对照

对第 i 行、第 j 列，`y[i, j] = max(x[i, j] + b[j], 0)`。x 有 5 行、53 列，偏置只有 53 项。反向传播时，同一列的五行都会影响同一个偏置。设上游梯度为 g，在和为零的位置选择导数为零。

- 输入梯度等于 g 乘以正值位置的掩码，形状仍为 `(5, 53)`。
- 偏置梯度把输入梯度沿行求和，形状为 `(53,)`。

```{code-cell} ipython3
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
rng = np.random.default_rng(17)
values = rng.normal(size=(5, 53)).astype(np.float32)
bias = rng.uniform(-0.5, 0.5, size=53).astype(np.float32)
upstream = rng.normal(size=values.shape).astype(np.float32)
values[0, 0] = -bias[0]
pre = values + bias
expected = np.maximum(pre, 0)
dx_ref = np.where(pre > 0, upstream, 0)
db_ref = dx_ref.sum(axis=0)
print(expected.shape, dx_ref.shape, db_ref.shape)
```

代码把左上角强制设为恰好抵消偏置的值，专门检查零点。上游梯度也有正有负，能识别把掩码本身误当作梯度的实现。

## 用原生算子验证数学公式

构造一个标量损失 `sum(y × upstream)`，它对 y 的梯度就是指定的上游张量。检查每个输出的形状和所有元素。先确认同步后的存储位置，再把值读回主机比较。

```{code-cell} ipython3
def check(y, dx, db, location):
    for actual, reference in ((y, expected), (dx, dx_ref), (db, db_ref)):
        assert actual.sync().location() == location
        assert tuple(actual.shape) == reference.shape
        np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-5, atol=1e-6)
    print(location, "forward and gradients agree")

x = jt.array(values)
b = jt.array(bias)
y = jt.nn.relu(x + b)
dx, db = jt.grad((y * jt.array(upstream)).sum(), [x, b])
check(y, dx, db, "cpu")
```

## 计算最后一块的有效长度

把连续的矩阵按行展平成 265 项。每个 Triton 程序实例处理 128 个位置。前两块分别负责下标 0 到 127、128 到 255，最后一块只负责 256 到 264。对正长度 n，用整数向上取整计算实例数。

```{code-cell} ipython3
def tile_counts(n, block):
    programs = (n + block - 1) // block
    valid_last = n - (programs - 1) * block
    return programs, valid_last

assert tile_counts(256, 128) == (2, 128)
assert tile_counts(265, 128) == (3, 9)
print(tile_counts(values.size, 128))
```

长度为 256 时最后一块有 128 个有效位置。只用余数计算最后一块的长度会在这里得到零。

## 在 CUDA 上实现一次读写

下面三步需要 Triton。`tl.program_id(0)` 选择当前块，`tl.arange` 生成块内下标。线性位置除以列数的余数就是列号，因此从 `B + index % C` 加载偏置。输入、偏置和输出指针都使用相同的有效位置掩码。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

import triton
import triton.language as tl
from jittor.kernels import TensorSpec, triton_call

@triton.jit
def bias_relu(X, B, Y, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    x = tl.load(X + index, mask=mask, other=0.0)
    b = tl.load(B + index % C, mask=mask, other=0.0)
    tl.store(Y + index, tl.maximum(x + b, 0.0), mask=mask)
```

## 把内核接到自动求导图上

`TensorSpec` 在输出指针的位置描述结果。Jittor 负责分配张量并把输入依赖接到图中。这里按线性地址读取连续数据，先显式保证输入连续。若你的输入来自转置或带步长的切片，这一步可能需要复制。

输出大于零的位置恰好是加偏置后为正的位置。因此只需保存输出即可恢复反向掩码。`grad` 的返回顺序与 `execute` 的两个输入对应。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

class BiasRelu(jt.Function):
    def execute(self, x, b):
        if x.ndim != 2 or tuple(b.shape) != (x.shape[1],) or x.numel() == 0:
            raise ValueError("Expected a nonempty matrix and a bias per column")
        if str(x.dtype) != "float32" or str(b.dtype) != "float32":
            raise TypeError("Expected float32 inputs")
        block = 128
        programs, _ = tile_counts(x.numel(), block)
        self.output = triton_call(
            bias_relu, x.contiguous(), b.contiguous(), TensorSpec(x.shape, x.dtype),
            N=x.numel(), C=x.shape[1], BLOCK=block, grid=(programs,),
        )
        return self.output

    def grad(self, dy):
        dx = dy * (self.output > 0).float32()
        return dx, dx.sum(0)
```

## 用相同的输入检查 CUDA 结果

在 CUDA 作用域中重新创建输入。输出、输入梯度和偏置梯度都需要位于设备上，并与第一步的 NumPy 结果一致。若只有偏置梯度错误，先检查求和轴。若只在长度不是 128 的倍数时失败，优先检查尾块。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    x = jt.array(values)
    b = jt.array(bias)
    y = BiasRelu()(x, b)
    dx, db = jt.grad((y * jt.array(upstream)).sum(), [x, b])
    check(y, dx, db, "device")
```

这个对照只验证正确性。若要判断合并操作是否能加速模型，还需要测量真实输入，分开记录首次编译和重复执行的时间，同时考虑连续化输入带来的额外成本。
