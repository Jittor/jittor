# 平台与功能支持

[返回目录](../index.md) · [English](platform-support.en.md)

从操作系统、设备和任务三项一起判断。**完全支持**指表中指定组合的常规功能可以直接使用。**部分支持**指只有部分功能可用，或该组合缺少完整验证。**不支持**指当前实现明确没有这一功能。

## 设备选择

| 设备与环境 | 支持程度 | 适用范围与限制 |
| --- | --- | --- |
| [CPU](../../getting-started/installation.md) · Linux x86-64 · Python 3.11 | 完全支持 | FP32 张量、自动微分、常用网络层和单机训练，需要 C++ 与 OpenMP。 |
| [NVIDIA CUDA](../../getting-started/installation.md) · GeForce RTX 4090 · Linux x86-64 · CUDA 12.2 | 完全支持 | 常用张量运算和单卡 FP32 训练。多卡另需 NCCL，低精度依赖 GPU 型号。 |
| 其他未经验证的 NVIDIA 型号、CUDA 13 或 Linux ARM64 | 部分支持 | 在目标 GPU 上核对驱动与工具链，并验证应用所需的算子和扩展。 |
| [Ascend 910B](ascend-910b.md) · CANN 9 | 部分支持 | 单卡 ACL 算子和部分训练任务。多卡 HCCL、其他型号和精度组合需分别确认。 |
| [Ascend 310P](ascend-310p.md) / 950PR | 部分支持 | 按型号检查推理、精度和算子。310P 矩阵计算尤其需要注意舍入误差。 |
| [AMD ROCm](rocm.md) | 部分支持 | 原生 HIP 设备计算、hipBLAS、rocPRIM 与 hipRAND；SDK 提供对应开发库时支持可选 MIOpen、hipFFT、rocSOLVER 与 RCCL 集成。 |
| [天数智芯 Corex](corex.md) | 部分支持 | 可检查 SDK 路径。设备计算与训练需要另行确认。 |

## 其他系统与 Python 版本

Linux x86-64 和 Python 3.11 是本指南的默认环境。以下组合按部分支持处理。

| 环境 | 使用建议 |
| --- | --- |
| macOS Intel | 用 Clang 与 libomp 运行 CPU 示例。 |
| macOS Apple Silicon | 先检查本机 CPU 编译器和依赖，CUDA 示例不适用。 |
| Windows x86-64 | 在 MSVC 开发环境中先运行 CPU 示例。Linux 命令行示例需要调整。 |
| Python 3.7–3.10 / 3.12–3.13 | 核心包的最低版本为 3.7，扩展和第三方库可能要求更高版本。新环境建议使用 3.11。 |

用[安装页](../../getting-started/installation.md)的样例核对输出设备与数值。对现有模型，再选一个真实输入检查前向、梯度和一次更新。
