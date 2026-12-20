# 使用指南

[返回目录](../index.md) · [English](index.en.md)

先在单个设备上跑通[训练示例](../getting-started/quickstart.md)，再根据你的程序选择下面的任务。

## 设备与配置

[平台支持表](hardware/platform-support.md) · [使用限制与替代方案](known-limitations.md) · [环境变量](environment.md)

选择设备时，先确认具体型号、精度和需要的算子。 [CPU / CUDA](../getting-started/installation.md) · [Ascend 910B](hardware/ascend-910b.md) · [Ascend 310P](hardware/ascend-310p.md) · [ROCm](hardware/rocm.md) · [Corex](hardware/corex.md)

## 训练模型

| 想解决的问题 | 选择 | 改变了什么 |
| --- | --- | --- |
| 减少部分计算的带宽开销 | [混合精度](mixed-precision.md) | 部分计算使用 FP16 或 BF16 |
| 在多张卡上处理不同样本 | [DDP / MPI](distributed/distributed-training.md) | 每个进程处理一部分数据并同步梯度 |
| Adam 状态占用过大 | [ZeRO-1](distributed/native-zero-optimizer.md) | 分摊优化器状态 |
| 每张卡放不下完整参数 | [FSDP](distributed/native-fsdp.md) | 分片保存参数，计算前按需收集 |
| 单个线性层过大 | [张量并行](distributed/native-tensor-parallel.md) | 按特征拆分层 |
| 保存或恢复分布式训练 | [分片检查点](distributed/native-sharded-checkpoint.md) | 分开存储张量和元数据 |

## 诊断与扩展

- [调试与数值排查](debugging.md) · [分析耗时和显存](../performance/index.md)
- [在 C++ 中运行 Python 模型](cpp-console.md) · [编译 Torch 扩展](../compatibility/cpp-extensions.md)
- [Triton / TileLang](../notes/runtime/external-kernels.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

hardware/platform-support
known-limitations
hardware/ascend-910b
hardware/ascend-310p
hardware/rocm
hardware/corex
mixed-precision
distributed/distributed-training
distributed/native-zero-optimizer
distributed/native-fsdp
distributed/native-tensor-parallel
distributed/native-sharded-checkpoint
debugging
cpp-console
environment
```
-->
