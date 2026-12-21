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

# 用 PyTorch API 写 Jittor

如果你手上已经有一份 PyTorch 代码，**不必先把它翻译成 Jittor 的写法**。Jittor 提供了
一层 Torch 兼容前端：激活之后，`import torch` 拿到的就是 Jittor 的实现，`.py` 文件里
的 `torch`、`torch.nn`、`torch.optim` 照常工作，算子跑在 Jittor 的运行时上。

这一篇讲清楚三件事：**怎么激活**、**激活之后什么变了**、**哪些写法必须改**。
全部内容 CPU 就能跑完，不需要显卡。

## 1. 激活：必须在 import torch 之前

兼容层是**显式启动**的，因为普通的 `import jittor as jt` 必须保持原生行为、不占用
`torch` 这个名字。

```{code-cell} ipython3
import jittor as jt

jt.flags.use_cuda = 0            # 先运行 CPU 对照，后面单独启用 CUDA

from jittor.compat.shim import activate
activate()                       # 第一次激活会部署并编译兼容层，稍慢

import torch
print("torch 来自:", type(torch).__module__ + "." + type(torch).__name__)
print("torch.__version__       =", torch.__version__, "(Jittor 发行版本)")
print("torch.__torch_version__ =", getattr(torch, "__torch_version__", "unknown"), "(模拟的目标 PyTorch API 级别)")
```

激活有两种等价方式，选一种即可：

```{code-block} bash
# 方式一：在代码里激活（上面用的就是这种），适合 notebook 和单个脚本
#   from jittor.compat.shim import activate; activate()

# 方式二：把它装成当前环境里的 torch，之后所有进程都不用改代码
jittor-torch-shim              # 部署到当前环境
jittor-torch-shim --check      # 校验已部署的文件

# 或者用环境变量激活
JITTOR_TORCH_SHIM=1 python train.py
```

部署入口会影响整个 Python 环境；`activate()` 则只影响当前进程。务必在导入 Torch 和依赖它的库之前完成选择。

## 2. 张量、模型、自动求导

激活之后，你已经会的那套写法直接可用。

```{code-cell} ipython3
import torch.nn as nn

x = torch.randn(4, 3)
print("x:", tuple(x.shape), x.dtype)

lin = nn.Linear(3, 2)
print("前向:", tuple(lin(x).shape))

seq = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1))
print("Sequential:", tuple(seq(x).shape))
```

自动求导也是 PyTorch 的语义：`loss.backward()` 累积梯度，`opt.zero_grad()` 清空，
`opt.step()` 更新。**注意这里和原生 Jittor 不同**——原生写法是 `optim.step(loss)`
一步完成。

```{code-cell} ipython3
model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

xt = torch.randn(8, 1)
loss = ((model(xt)) ** 2).mean()
loss.backward()

print("梯度已就位:", model[0].weight.grad is not None)
opt.zero_grad()
print("zero_grad 之后:", model[0].weight.grad is None or bool((model[0].weight.grad == 0).all()))
```

## 3. 训练一个模型

把上面拼起来就是一个完整的 PyTorch 训练循环——和你原来写的一模一样。

```{code-cell} ipython3
import torch

torch.manual_seed(0)

model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.1)

losses = []
for step in range(200):
    xb = torch.rand(32, 1)
    yb = 3.0 * xb + 2.0                 # y = 3x + 2
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(xb), yb)
    loss.backward()
    opt.step()
    losses.append(float(loss.item()))

print("step   0 loss =", round(losses[0], 4))
print("step 199 loss =", round(losses[-1], 4))
assert losses[-1] < losses[0], "训练没有让损失下降，请检查上面的代码"
```

## 4. 在 CUDA 上运行

前面几步在 CPU 上训练。下面几步需要 CUDA，第一步还要求设备支持 BF16。将模型和数据都放到 GPU，确认中间结果的设备。自动混合精度在前向时选择计算类型，反向和更新在作用域外执行。BF16 通常不用缩放梯度；FP16 的写法参见[混合精度训练](../../docs/guides/mixed-precision.md)。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

assert torch.cuda.is_available()
model = model.cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
opt.zero_grad()
inputs = torch.rand(64, 1, device="cuda")
target = torch.rand(64, 1, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    prediction = model(inputs)
assert prediction.is_cuda
loss = nn.functional.mse_loss(prediction.float(), target)
loss.backward()
opt.step()
print("AMP loss:", loss.item())
```

更新后，用同一批输入做一次推理。这里 `eval()` 选择推理行为，`no_grad()` 关闭梯度记录。模型的输出仍然位于 GPU，只有读取结果时才需要主机等待。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

model.eval()
with torch.no_grad():
    scores = model(inputs)
assert scores.is_cuda and scores.shape == target.shape
print(scores[:3].cpu())
```

在 CUDA 上运行形状稳定的步骤函数（推理步或包含反向与优化器更新的完整训练步）时，还可以用 `torch.compile(step_fn, mode="reduce-overhead")` 走 Jittor 2.0 的整步图捕获（`StepCapture` + 共享设备图显存池），减少逐算子 Python 派发开销：

```{code-cell} ipython3
:tags: [cuda, skip-execution]

import torch
import torch.nn as nn

mlp = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).cuda().eval()
x_cuda = torch.randn(32, 256, device="cuda")

# 包装步骤函数会返回 StepCapture runner（暴露 .stats / .invalidate()）；
# 直接包装 nn.Module 则返回与 PyTorch 一致的 OptimizedModule 包装器。
def infer_step(x):
    return mlp(x)

compiled_step = torch.compile(infer_step, mode="reduce-overhead")

with torch.no_grad():
    for _ in range(6):
        torch.compiler.cudagraph_mark_step_begin()
        y_cuda = compiled_step(x_cuda)
torch.cuda.synchronize()
print("compiled_step stats:", compiled_step.stats)
compiled_step.invalidate()
```

第三方库如何选择兼容前端，见
[使用第三方库](torch_ecosystem.md)。

## 5. 哪些写法必须改

激活解决的是**名字和语义**，不是所有差异。迁移时按这份清单检查：

| 你原来的写法 | 在 Jittor 兼容层下 |
| --- | --- |
| `import torch`（无激活） | 先激活或使用专门部署的环境。若环境中没有任何实现，直接导入会失败 |
| `optimizer.step()` 前手写 `zero_grad()`/`backward()` | **保持原样**，兼容层就是 PyTorch 语义 |
| 混用原生 `jt.xxx` 与 `torch.xxx` | 尽量别混：两套前端的 Tensor/Module 类型是分开的 |
| 依赖 PyTorch 版本号判断 | `torch.__version__` 默认报告已安装的 Jittor 版本（可用 `torch.compat_report_torch_api_version(True)` 切换）；查询模拟的 PyTorch API 级别请用 `torch.__torch_version__` / `torch.version.__version__` |

原生写法的对照版见 [模型定义与训练](example.md)：那边是 `execute` + `optim.step(loss)`，
这边是 `forward` + `zero_grad/backward/step`。

## 接下来

* [把已有 PyTorch 脚本迁到 Jittor](torch_compat_migration.md)：同一份模型的两种写法并排对照，
  以及迁移时真正会绊倒你的几处。
* 回到 [教程总目录](README.md) 选择其它主题。
