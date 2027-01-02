# 核心概念

[返回目录](../index.md) · [English](index.en.md)

在 Jittor 里，一行 Python 可以先描述**要算什么**，等真正需要数据时再完成计算。理解这点，可以解释为什么第一次运行慢、为什么错误有时出现在打印结果时，以及为什么逐行计时会得出奇怪的结果。

## 从一行表达式到一张图

```python
import jittor as jt

x = jt.array([1.0, 2.0, 3.0])
y = x * x + 1
loss = y.sum()
dx = jt.grad(loss, x)
assert loss.item() == 17
assert dx.tolist() == [2.0, 4.0, 6.0]
print(loss.item(), dx.tolist())
```

`x` 是一个 `Var`，包含形状、数据类型、设备和计算依赖。乘法的两个输入都来自 `x`。逐元素加一后，三个结果是 2、5、10。`sum` 将它们合成一个标量。

反向传播从 `loss` 以梯度 1 开始。加一不改变梯度，乘法的两条路径各贡献一次 `x`，合起来就是 `2x`。`jt.grad` 给出一个新的张量，尚未更新任何参数。训练时由[优化器](../api/optim.md)使用梯度更新参数。

## 各层如何配合

| 层次 | 这个例子中发生了什么 |
| --- | --- |
| Python 接口 | 把表达式分解为乘法、加法和归约。Torch 兼容层将另一套接口映射到同一个核心。 |
| 计算图与自动微分 | 记录依赖，反向遍历图以组合各条路径的导数。 |
| 调度与编译 | 选择可以一起运行的操作。例如乘法和加法有机会合并，避免为平方结果单独读写内存。已有的内核可以复用，新内核按需编译。 |
| 设备与内存 | 在选定设备上安排存储和计算。`item()` 和 `tolist()` 要把结果交给 Python，因此需要等待。 |

## 继续阅读

- 在哪里计算 · [张量与设备](device-placement.md) · [查看运行状态](runtime/runtime-introspection.md)
- 何时发生计算 · [延迟执行与同步](runtime/pipelined-execution.md) · [CUDA 缓存](runtime/cuda-library-plan-caches.md)
- 如何比较数值 · [FP32](numerics/float32-precision-policy.md) · [浮点误差](numerics/numerics-contract.md) · [复数](numerics/complex-dtype.md)
- 如何扩展计算 · [自定义算子](runtime/custom-operators.md) · [Triton / TileLang](runtime/external-kernels.md) · [注意力](runtime/efficient-attention.md) · [源码架构图](../development/architecture-overview.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

device-placement
runtime/pipelined-execution
runtime/runtime-introspection
numerics/float32-precision-policy
numerics/numerics-contract
numerics/complex-dtype
runtime/cuda-library-plan-caches
runtime/efficient-attention
runtime/custom-operators
runtime/external-kernels
```
-->
