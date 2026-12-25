# 安装与导入 Torch 兼容包

[返回目录](index.md) · [English](torch-shim.en.md)

在独立环境安装配套版本。真实 PyTorch 与兼容前端都提供 `torch` 模块，做对照时分别使用两个环境。

先按[安装指南](../getting-started/installation.md)安装主包，留在同一份源码的根目录，再执行下面一行。

```bash
python -m pip install ./compat
```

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

在专用虚拟环境中运行下列命令，安装入口并检查文件。升级兼容包后再次执行。

```bash
jittor-torch-shim
jittor-torch-shim --check
```

新进程可以直接 `import torch`。一般不需要设置 `JITTOR_TORCH_SHIM`。若提示找不到模块，请先确认解释器与安装位置一致。部署时仅在程序需要 `torch_xla` 客户端接口时添加 `--with-xla`。该接口使用 CPU 或 CUDA，不提供 TPU、XLA 编译器或 SPMD 分片。
