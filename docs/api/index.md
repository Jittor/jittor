# API 参考

[返回目录](../index.md) · [English](index.en.md)

按 Python 名称查找函数、类和方法。`core.api` 是原生顶层接口的目录名，实际导入的包名是 `jittor`。第一次写训练脚本可先读[快速开始](../getting-started/quickstart.md)。

签名取自安装包。部分 C++ 接口仅列一种重载，省略号表示可变参数或由运行环境决定的默认值。方法通过对象调用，实例参数由 Python 传入。

## Jittor

| 入口 | 相关模块 | 用途 |
| --- | --- | --- |
| [core.api](core.md) | `jittor` | 创建张量、求导、保存和加载。通常用 jt 作为 jittor 的别名 |
| [jittor.Var](var.md) | `jittor.Var` | 对单个张量调用的方法。区别形状变化、数据复制和读取标量 |
| [jittor.ops](ops.md) | `jittor.ops` | 底层算子。一般优先使用 jittor 顶层封装 |
| [jittor.nn](nn.md) | `jittor.nn`, `jittor.Module` | 构造网络层与管理模型状态 |
| [jittor.nn.functional](functional.md) | `jittor.nn.functional` | 以函数形式调用神经网络运算 |
| [jittor.nn.attention](nn-attention.md) | `jittor.nn.attention` | 计算注意力，处理变长序列 |
| [jittor.models](models.md) | `jittor.models` | 按模型家族构建视觉网络 |
| [jittor.optim](optim.md) | `jittor.optim`, `jittor.optim.Optimizer`, `jittor.lr_scheduler` | 更新参数、清空梯度和调整学习率 |
| [jittor.init](init.md) | `jittor.init` | 按形状、激活函数和概率分布初始化权重 |
| [jittor.autograd](autograd.md) | `jittor.autograd` | 求方向导数、控制求导和重算 |
| [jittor.amp](amp.md) | `jittor.amp`, `jittor.amp.GradScaler` | 混合精度训练中的损失缩放 |
| [jittor.dataset](dataset.md) | `jittor.dataset`, `jittor.dataset.Dataset` | 读取样本，组织批次，管理加载进程 |
| [jittor.transform](transform.md) | `jittor.transform` | 裁剪、增强与标准化图像 |
| [jittor.linalg](linalg.md) | `jittor.linalg` | 解线性方程、分解矩阵和计算范数 |
| [jittor.fft](fft.md) | `jittor.fft` | 时域与频域之间的变换 |
| [jittor.distributions](distributions.md) | `jittor.distributions` | 定义分布、计算概率和采样 |
| [jittor.sparse](sparse.md) | `jittor.sparse` | 稀疏矩阵与稀疏卷积 |
| [jittor.loss3d](loss3d.md) | `jittor.loss3d` | 比较两组点云 |
| [jittor.distributed](distributed.md) | `jittor.distributed`, `jittor.distributed.fsdp`, `jittor.distributed.tensor_parallel`, `jittor.distributed.checkpoint` | 进程通信、参数切分与保存训练状态 |
| [jittor.profiling](profiling.md) | `jittor.profiling` | 记录耗时和内存分配 |
| [jittor.kernels](kernels.md) | `jittor.kernels` | 将外部内核接入计算图 |
| [jittor.contrib](contrib.md) | `jittor.contrib`, `jittor.misc`, `jittor.pool`, `jittor.serialization` | 索引、池化和兼容辅助函数 |

## Torch 兼容接口

| 入口 | 相关模块 | 用途 |
| --- | --- | --- |
| [torch](torch.md) | `torch` | 兼容层的张量构造、运算和诊断 |
| [torch.Tensor](torch-tensor.md) | `torch.Tensor` | 兼容张量的方法和存储接口 |
| [torch.nn](torch-nn.md) | `torch.nn`, `torch.nn.Module` | 网络层、模型参数和钩子 |
| [torch.nn.functional](torch-functional.md) | `torch.nn.functional`, `torch.nn.init`, `torch.nn.utils` | 函数式网络运算、初始化和权重工具 |
| [torch.optim](torch-optim.md) | `torch.optim`, `torch.optim.Optimizer`, `torch.optim.lr_scheduler` | 优化器和学习率调度 |
| [torch.utils.data](torch-data.md) | `torch.utils.data` | 数据集、采样和批量加载 |
| [torch.autograd](torch-autograd.md) | `torch.autograd`, `torch.utils.checkpoint` | 反向传播与激活重算 |
| [torch.amp](torch-amp.md) | `torch.amp`, `torch.amp.GradScaler` | 自动精度选择与损失缩放 |
| [torch.cuda](torch-cuda.md) | `torch.cuda` | 查询设备、执行流与显存 |
| [torch.distributed](torch-distributed.md) | `torch.distributed` | 进程组与集体通信 |
| [torch.linalg](torch-math.md) | `torch.linalg`, `torch.fft`, `torch.special`, `torch.distributions` | 线性代数、频域、特殊函数和概率 |
| [torch.profiler](torch-profiler.md) | `torch.profiler` | 性能记录和时间线 |
| [torch.library](torch-library.md) | `torch.library`, `torch.utils.cpp_extension` | 注册自定义算子和编译扩展 |

<!-- sphinx-only
:::{autosummary}
jittor
jittor.contrib
jittor.dataset
jittor.distributions
jittor.init
jittor.linalg
jittor.loss3d
jittor.lr_scheduler
jittor.models
jittor.nn
jittor.nn.attention
jittor.optim
jittor.transform
:::
-->

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

core
var
ops
nn
functional
nn-attention
models
optim
init
autograd
amp
dataset
transform
linalg
fft
distributions
sparse
loss3d
distributed
profiling
kernels
contrib
torch
torch-tensor
torch-nn
torch-functional
torch-optim
torch-data
torch-autograd
torch-amp
torch-cuda
torch-distributed
torch-math
torch-profiler
torch-library
```
-->
