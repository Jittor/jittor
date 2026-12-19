# Jittor 文档

[English](index.en.md)

在 Python 中搭建模型，计算梯度，在 CPU 或加速器上训练。Jittor 把张量运算组成计算图，合并可以一起执行的操作，按需编译并缓存计算内核。

## 第一次使用

1. [安装 Jittor](getting-started/installation.md)，选择 CPU 或 NVIDIA GPU，检查第一笔计算的位置和结果。
2. [训练一个线性模型](getting-started/quickstart.md)，用四个样本学会预测，再用新输入检查模型。
3. [动手做教程](tutorials/index.md)，学习加载数据、保存模型或使用已有的 PyTorch 代码。

## 按任务查找

| 目标 | 入口 |
| --- | --- |
| 配置设备、选择精度、扩展到多卡 | [使用指南](guides/index.md) · [平台支持](guides/hardware/platform-support.md) |
| 迁移已有模型或 C++ 扩展 | [Torch](compatibility/index.md) |
| 定位报错、运行慢或显存不足 | [调试](guides/debugging.md) · [性能分析](performance/index.md) |
| 查函数、参数和环境变量 | [API](api/index.md) · [环境变量](guides/environment.md) |
| 理解计算图、自动微分和 JIT | [核心概念](notes/index.md) |
| 参与开发或查阅版本变化 | [开发与维护](development/index.md) · [项目资料](project/index.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

getting-started/index
tutorials/index
guides/index
compatibility/index
performance/index
api/index
notes/index
development/index
project/index
```
-->
