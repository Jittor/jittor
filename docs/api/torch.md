# torch

[返回目录](index.md) · [English](torch.en.md)

兼容层的张量构造、运算和诊断。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

| 创建张量 | 参数与返回值 |
| --- | --- |
| `torch.tensor(data, dtype=None, device=None)` | 从数值或嵌套序列创建张量。传入已有张量时会复制数据并断开原有的求导关系。 |
| `torch.as_tensor(data)` | 输入已是兼容张量，且无需转换类型或设备时，可直接返回原张量。需要独立修改数据时请先复制。 |

原生代码常用 `jt.array` 创建 `jt.Var`。兼容接口中，`torch.tensor` 默认不跟踪梯度。要对浮点输入本身求导，创建时指定 `requires_grad=True`。仅训练模型参数时，输入无需开启求导。

详细说明：[torch.tensor](reference/torch-tensor.md)

[no_grad](reference/torch-no-grad.md) · [enable_grad](reference/torch-enable-grad.md) · [inference_mode](reference/torch-inference-mode.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-tensor
reference/torch-no-grad
reference/torch-enable-grad
reference/torch-inference-mode
```
-->

:::{apilist} torch
:::
