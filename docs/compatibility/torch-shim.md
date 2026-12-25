# 安装与导入 Torch 兼容包

[返回目录](index.md) · [English](torch-shim.en.md)

在独立环境安装配套版本。真实 PyTorch 与兼容前端都提供 `torch` 模块，做对照时分别使用两个环境。

先按[安装指南](../getting-started/installation.md)安装主包，留在同一份源码的根目录，再执行下面一行。

```bash
python -m pip install ./compat
```

用同一解释器安装版本匹配的核心包和兼容包。兼容 wheel 在自己的目录里提供 `torch` 入口，用只含一行相对路径的 `jittor_compat_entry.pth` 将该目录追加到搜索路径。在同一虚拟环境的标准安装目录中，已安装的真实 PyTorch 优先。单独安装兼容包时，直接 `import torch` 会选择 Jittor。若使用 `pip --target` 并只设置 `PYTHONPATH`，Python 不会自动处理该目录中的 `.pth`，请使用下方的显式激活方式。

两种运行时共存时，每个需要兼容前端的新进程都应在首次导入 Torch 或依赖 Torch 的库前调用 `activate()`。要切回真实 PyTorch，请启动全新进程并直接导入。安装和卸载两个 wheel 的顺序不会改变它们各自拥有的文件。

## 能修改脚本时

在任何依赖 Torch 的库之前调用 `activate()`。它对当前进程生效。已经导入 PyTorch 的 notebook 需要先重启内核。

```python
from jittor.compat.shim import activate
activate()
import torch

print(torch.__file__)
assert torch.ones(3).sum().item() == 3
```

## 程序启动时直接导入 torch

仅在独立环境需要环境级入口、第三方 stub 和元数据时运行下列命令。部署会先检查文件归属，若已有分发占用目标文件则拒绝写入。手动部署生成的文件独立于 wheel，卸载 wheel 不会自动清除它们。

```bash
jittor-torch-shim
jittor-torch-shim --check
```

升级后用 `--check` 检查部署情况。需要与真实 PyTorch 共用解释器时，请使用未做环境级部署的新环境。

环境变量 `JITTOR_TORCH_SHIM=1` 可选择 Torch 模式，但不会把未安装的包放上 Python 搜索路径。先安装正确的兼容包，再使用环境变量；仅设置它不能修复 `ModuleNotFoundError`。

## 可选的 torch_xla 模拟层

`jittor-compat` 随包提供一个 `torch_xla` 客户端模拟层，使按 PyTorch/XLA 客户端 API 编写的程序可以运行在 Jittor 上。由于 `torch_xla` 一旦可导入就会让 Transformers 与 Accelerate 默认进入 XLA 分支（除非显式设置 `USE_TORCH_XLA=0`），`jittor-torch-shim` **默认不部署** `torch_xla` stub，让常规 CUDA/CPU 用户无需设置 `USE_TORCH_XLA=0`。

确实需要运行 PyTorch/XLA 客户端程序时，显式带上 `--with-xla` 部署即可：

```bash
jittor-torch-shim --with-xla
jittor-torch-shim --with-xla --check
```

它不是 XLA：`distributed.xla_multiprocessing.spawn` 按可见 CUDA 设备为每个进程分配一张卡，`core.xla_model` 把设备、序号和 rendezvous 调用映射到 Jittor 的 CUDA/CPU 设备，集合通信通过 rendezvous 目录做文件交换。没有 TPU、没有 XLA 编译、没有 SPMD 分片，也不支持 XLA FSDP。若已部署 `--with-xla` 但要跑原生 CUDA 任务，仍需设置 `USE_TORCH_XLA=0`。

通过 `torch_xla.distributed.xla_multiprocessing.spawn` 启动工作进程，`nprocs` 不得超过本进程可见的 CUDA 设备数；纯 CPU 主机只支持单进程：

```python
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp


def worker(rank):
    device = xm.xla_device()
    print(rank, device)


xmp.spawn(worker, nprocs=1)
```

## 缓存与项目扩展

兼容引导默认保留进程原有的 `HOME`、`XDG_CACHE_HOME`、`PIP_CACHE_DIR` 和 `TMPDIR`（不再为了保持真实主目录而设置 `JITTOR_TORCH_KEEP_HOME=1`），并在未显式指定 `JITTOR_HOME` 时默认复用用户级 Jittor 编译缓存以及 `JITTOR_SHARED_CACHE` 共享缓存；单进程默认不加载 MPI/NCCL，且自动识别 `CUDA_HOME` / `CUDA_PATH` 下的 `nvcc`（无需手工重复设置 `JT_BUILD_NVCC_PATH` 或 `JT_BUILD_USE_MPI=0` / `JT_BUILD_USE_NCCL=0`）。

- 需要按项目隔离沙盒主目录与临时目录时，显式设置 `JITTOR_TORCH_ISOLATE_HOME=1`（或传入 `activate(local_home=True)`）。
- 需要固定兼容运行时位置时，可在启动应用前设置 `JITTOR_TORCH_RUNTIME_ROOT`（默认位于 `${XDG_CACHE_HOME:-~/.cache}/jittor/torch-shim/`）。
- 兼容引导默认不会在 `import torch` / `activate()` 时自动编译当前工作目录下的源码扩展（不再需要设置 `JITTOR_TORCH_SKIP_EXT_BUILD=1`）；需要自动构建项目扩展时，显式设置 `JITTOR_TORCH_AUTO_BUILD_EXT=1` 或传入 `activate(build_extensions=True)`。这并不意味着任意 PyTorch 二进制扩展都能直接加载；遇到构建失败时，应保留编译器输出并核对集成仓库的扩展要求。

## 下游适配器

按 [JittorEcosystem](https://github.com/JittorEcosystem) 中目标仓库的安装说明添加所需集成。每个仓库单独维护版本限制与芯片支持；安装一个适配器不会自动证明该库的所有功能受支持。

适配器通过 `jittor.module_patches` 和 `jittor.external_backends` 入口注册补丁或扩展发现策略。新增集成与公共机制的归属见[兼容原则](../development/compatibility/principles.md)，实现组织见[分层架构](../development/compatibility/torch-architecture.md)。

## 排查导入问题

| 现象 | 先检查 |
| --- | --- |
| 找不到 `jittor.compat` | 当前解释器是否安装了 `jittor-compat`，而不是只设置核心的 `PYTHONPATH`。 |
| `import torch` 得到另一套运行时 | 解释器、虚拟环境和包安装位置是否一致；是否已经导入真实 PyTorch。 |
| 部署后缺少子模块 | 运行 `jittor-torch-shim --check`，查看缺失或不一致的文件。 |
| 下游库版本被拒绝 | 使用集成仓库声明支持的版本，不要绕过版本检查。 |

Python 代码中的 `torch.__version__` 可能反映 Jittor 版本；不能据此认定已安装某版原生 PyTorch。部署助手会打印用于检查入口与 Torch API 版本的命令。
