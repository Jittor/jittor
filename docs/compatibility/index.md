# Torch 兼容接口

[返回目录](../index.md) · [English](index.en.md)

`jittor-compat` 把 Torch 风格的调用交给 Jittor 的计算图和设备后端。迁移项目时，先选与你的代码相符的入口，再用一个固定输入比较输出、梯度和参数更新。

| 项目依赖 | 支持程度 | 从这里开始 |
| --- | --- | --- |
| `torch.Tensor`, `nn.Linear`, `optim.SGD` | 完全支持下例 CPU 训练流程 | [Python 训练脚本](torch.md) |
| `import torch` | 支持进程内激活和独立环境部署 | [安装与导入](torch-shim.md) |
| `torch.nn.functional`, `torch.linalg`, `torch.fft`, `torch.autograd` | 部分支持，按函数、类型和设备区分 | [函数与方法索引](../api/torch.md) |
| `torch.autocast`, `torch.amp.GradScaler` | 部分支持 | [CUDA 混合精度训练](../guides/mixed-precision.md) |
| `torch.compile`, `torch.profiler` | 部分支持 | [图回放与分析](torch.md) |
| `torch.distributed`, DDP, FSDP | 部分支持，按通信后端与分片策略区分 | [分布式接口](../api/torch-distributed.md) |
| `torch.utils.cpp_extension`, ATen, c10 | 部分支持源码重编译 | [C++ 和 CUDA 扩展](cpp-extensions.md) |
| `libtorch.so` 二进制接口 | 不支持直接替换 | [迁移现有扩展](cpp-extensions.md) |
| Triton, TileLang | 部分支持，原生 CUDA 路径 | [自定义内核](../notes/runtime/external-kernels.md) |

使用 Transformers、vLLM 等库时，在 [JittorEcosystem](https://github.com/JittorEcosystem) 中查找对应项目，按其版本组合安装。第三方库可能依赖私有 API 或专用内核。

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

torch-shim
torch
cpp-extensions
```
-->
