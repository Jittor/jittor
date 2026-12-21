# jittor.kernels

[返回目录](index.md) · [English](kernels.en.md)

将外部内核接入计算图。

## 选择输出存储和调用方式

内核写入新张量时，先用 [TensorSpec](reference/tensor-spec.md) 描述输出。再用 [triton_call](reference/triton-call.md) 指定哪些位置是输出，以及要启动多少个程序实例。

| 任务 | 接口 | 需要确认的条件 |
|---|---|---|
| 写入全新的输出 | `TensorSpec` | 内核要写满所有有效位置。 |
| 先保留一份初值，再更新其中一部分 | `InitializedOutput` | 输入需要连续。内核在新副本上写入。 |
| 推理时复用已分配的输出 | `BoundOutput` | 使用连续的 CUDA 存储，并关闭梯度记录。 |
| 重复执行固定配置的推理内核 | `prepare_triton_call` | 设备、形状、标量参数和网格应符合预先准备的配置。 |

[带偏置的 ReLU 教程](../tutorials/triton_bias_relu.md)演示前向计算以及输入和偏置的梯度。Triton 和 TileLang 的安装方式见[外部内核指南](../notes/runtime/external-kernels.md)。

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/tensor-spec
reference/triton-call
```
-->

:::{apilist} jittor.kernels
:::
