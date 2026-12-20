---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 让依赖 Torch 的第三方库使用 Jittor

一个库在加载时就可能定义继承 `torch.nn.Module` 的类。此时 Python 已经选好了父类。要让库用 Jittor 的兼容接口，应在加载库之前激活兼容包。若内核已经加载原版 PyTorch，请先重启。

这篇教程只用 CPU。先[安装兼容包](../../docs/compatibility/torch-shim.md)。我们用本地的模拟库演示导入顺序、构造模型和一次真实的参数更新。这样可以单独验证前端切换，不需要下载权重。真实库还可能依赖专用内核和私有接口，需按版本分别验证。

```{code-cell} ipython3
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
```

## 1. 一个「第三方库」

下面这段源码**原样**就是一个典型第三方库的样子。注意它做的事：模块级 `import torch`，
用 `nn.Module` 定义模型，用 `torch.optim` 训练，用 `F.cross_entropy` 算损失。

把它当作「从 pip 装进来的、你无法修改的包」。

```{code-cell} ipython3
LIB_SOURCE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyNet(nn.Module):
    def __init__(self, in_dim=4, out_dim=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


def make_optimizer(model, lr=0.1):
    return torch.optim.SGD(model.parameters(), lr=lr)


def train_step(model, optimizer, x, y):
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    return float(loss)
'''
print("库的源码 %d 字符，里面写着 import torch" % len(LIB_SOURCE))
```

## 2. 在加载库之前激活

`activate()` 对当前进程生效。`torch.__torch_version__` 表示兼容的目标 API 版本。仅凭模块文件路径无法判断实际运行了哪些算子。

```{code-cell} ipython3
from jittor.compat.shim import activate
activate()
import torch as torch_now

print("Jittor:", jt.__version__)
print("Target API:", torch_now.__torch_version__)
```

## 3. 检查导入和参数更新

再次调用 `activate()` 不应替换已有的模块对象。先检验这一点。

```{code-cell} ipython3
activate()
import torch
assert torch is torch_now
```

现在把**同一段源码**执行一遍。

```{code-cell} ipython3
import types

lib = types.ModuleType("third_party_lib")
exec(compile(LIB_SOURCE, "<third_party_lib>", "exec"), lib.__dict__)

print("库拿到的 torch 版本:", lib.torch.__version__)

model = lib.TinyNet()
optimizer = lib.make_optimizer(model)

# 关键证据：库创建的参数到底是什么类型
param = model.fc.weight
print("\n库创建出来的参数类型:", type(param).__module__ + "." + type(param).__name__)
print("它是 Jittor 的 Var 吗:", isinstance(param, jt.Var))
```

检查库引用的模块是否就是前面激活的模块。再保存一份参数副本，训练后比较数值。仅看类型名无法判断权重有没有被更新。

```{code-cell} ipython3
rng = np.random.RandomState(0)
x = lib.torch.tensor(rng.randn(32, 4).astype("float32"))
y = lib.torch.tensor(rng.randint(0, 2, 32))

before = model.fc.weight.numpy().copy()
for step in range(60):
    loss = lib.train_step(model, optimizer, x, y)
after = model.fc.weight.numpy()

print("60 步之后损失: %.4f" % loss)
print("权重更新了吗:", not bool(np.allclose(before, after)))
print("权重变化量:", float(np.abs(after - before).max()))
assert lib.torch is torch_now
assert np.isfinite(loss) and not np.allclose(before, after)
```

## 4. 从小实验迁移到实际项目

优先从小配置、大致相同的计算路径开始。把第三方库导入后再激活，旧类可能仍然引用原有类型。最直接的排查办法是重启进程，按本课顺序导入。

| 任务 | 先验证什么 | 进一步检查 |
| --- | --- | --- |
| Transformers 文本生成 | 固定输入和权重，比较一次前向的输出和形状 | KV 缓存、生成循环、所选注意力实现 |
| Diffusers 图像生成 | 固定初始噪声、时间步和条件，比较一步去噪 | 调度器、精度、显存与目标分辨率 |
| PEFT、微调 | 冻结基础模型，只更新目标参数 | 比较一步训练前后的适配器权重，参见 [LoRA](lora.md) |
| MMCV 等含二进制扩展的库 | 检查是否有 Python 或可重新编译的实现 | 已链接 PyTorch 的动态库不能直接替换，参见 [C++ 扩展](../../docs/compatibility/cpp-extensions.md) |

版本组合、可用设备和下游专用适配由 [JittorEcosystem](https://github.com/JittorEcosystem) 的各项目维护。单独核对实际使用的模型与功能，不能由一个小网络推断整个库可用。

## 5. 如何比较迁移前后的结果

在两个独立环境中使用同一份输入和权重，先关掉 Dropout 比较推理输出。核对形状和类型，再记录最大绝对误差。训练还要比较各层梯度和一次参数更新。若前向有差异，从首个结果不一致的层开始排查。

练习：将本课的 `TinyNet` 放到原版 PyTorch 环境里，载入同一份权重和输入。先比较每个样本的两个分数，再比较一步 SGD 后的权重。比较前不要分别随机初始化模型。
