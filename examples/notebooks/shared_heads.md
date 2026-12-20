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

# 用共享特征训练两个预测头

一个输入需要同时预测两个数。两项任务共用一个特征层，各有独立的输出层。如何确认两个任务都能更新共享权重？本课用 Torch 兼容接口搭建一个可以手算的模型，先检查中间梯度，再验证优化器实际改了哪些权重。

在新进程或新内核中执行。环境准备见[用 PyTorch API 写 Jittor](torch_compat.md)。模型和输入都在 CPU 上。若还不熟悉反向传播，可以先读[多分支模型的梯度](gradient_branches.md)。

## 给预测头取名，让模型能找到所有参数

`project` 将两个输入映射为四个数。`F.glu` 把它们分成前后两半，用后一半控制前一半能通过多少。两个输出头分别使用同一组特征，`ModuleDict` 为它们保留独立的名称和参数。

```{code-cell} ipython3
import numpy as np
from jittor.compat.shim import activate
activate()
import torch
from torch import nn
import torch.nn.functional as F

class GatedHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(2, 4, bias=False, device="cpu")
        self.heads = nn.ModuleDict({
            key: nn.Linear(2, 1, bias=False, device="cpu")
            for key in ("sum", "difference")
        })

    def forward(self, x):
        pairs = self.project(x)
        h = F.glu(pairs, dim=-1)
        outputs = {key: layer(h) for key, layer in self.heads.items()}
        return outputs, h, pairs

model = GatedHeads()
names = set(dict(model.named_parameters()))
assert names == {"project.weight", "heads.sum.weight", "heads.difference.weight"}
print(sorted(names))
```

打印的三个名称对应共享投影和两个输出头。每次推导式循环都创建一个新的 `Linear`。如果把同一层对象放在两个键下，两个任务会共享那一层的权重。固定串联的层可以用 `Sequential`，按编号逐个调用可用 `ModuleList`，按任务名称查找则适合 `ModuleDict`。

## 把门的初值设成 0.5

输入为 `[2, 4]`。共享投影前两行复制输入，后两行输出零。把前半记作 a，后半记作 b，`glu` 的输出为 `a × sigmoid(b)`。由于 `sigmoid(0) = 0.5`，共享特征应为 `[1, 2]`。

```{code-cell} ipython3
def matrix(values):
    return torch.tensor(values, dtype=torch.float32, device="cpu")

with torch.no_grad():
    model.project.weight.copy_(matrix([[1, 0], [0, 1], [0, 0], [0, 0]]))
    model.heads["sum"].weight.copy_(matrix([[1, 1]]))
    model.heads["difference"].weight.copy_(matrix([[1, -1]]))

x = matrix([[2, 4]])
model.train()
outputs, h, pairs = model(x)
assert tuple(pairs.shape) == (1, 4) and tuple(h.shape) == (1, 2)
np.testing.assert_allclose(pairs.detach().numpy(), [[2, 4, 0, 0]])
np.testing.assert_allclose(h.detach().numpy(), [[1, 2]])
assert outputs["sum"].item() == 3 and outputs["difference"].item() == -1
print({k: v.item() for k, v in outputs.items()})
```

求和头给出 `1 + 2 = 3`，求差头给出 `1 − 2 = −1`。两个头的输入宽度都是 2。更换特征宽度时，记得把投影的输出宽度设成它的两倍，保证沿拆分轴可以平分。

## 先分别计算两个头的梯度，再相加

目标分别是 4 和 1，求差任务的损失权重为 0.5。每个头只输出一个数，因此均方误差就是这一个差值的平方。总损失为 `(3 − 4)² + 0.5 × (−1 − 1)² = 3`。

| 来源 | 对输出分数的导数 | 乘以对应权重后，对特征 h 的梯度 |
|---|---|---|
| `sum` | `2 × (3 − 4) = −2` | `[-2, -2]` |
| `difference` | `0.5 × 2 × (−1 − 1) = −2` | `[-2, 2]` |
| 两项相加 | | `[-4, 0]` |

```{code-cell} ipython3
def objective(values):
    main = F.mse_loss(values["sum"], matrix([[4]]))
    aux = F.mse_loss(values["difference"], matrix([[1]]))
    return main + 0.5 * aux

opt = torch.optim.SGD(model.parameters(), lr=0.01)
opt.zero_grad()
h.retain_grad()
pairs.retain_grad()
loss = objective(outputs)
assert loss.item() == 3
loss.backward()
np.testing.assert_allclose(h.grad.numpy(), [[-4, 0]], atol=1e-6)
np.testing.assert_allclose(pairs.grad.numpy(), [[-2, 0, -2, 0]], atol=1e-6)
print(h.grad.tolist(), pairs.grad.tolist())
```

第二个特征的梯度恰好为零。两个任务在这个位置的贡献相互抵消。如果看到梯度为零，先分别计算各分支的贡献，再判断是否断开了梯度路径。

入口处的梯度也能手算。前半部分乘以门值 0.5，得到 `[-2, 0]`。后半部分还要乘以 a 和 sigmoid 在 0 处的导数 0.25，得到 `[-2, 0]`。按原顺序合起来就是 `pairs.grad`。

## 确认参数真的按这个梯度更新

线性层每一行的权重梯度，等于该行输出的梯度乘以输入向量。例如第一行是 `−2 × [2, 4] = [-4, -8]`。保留更新前的独立数组，用学习率 0.01 手算一步 SGD。

```{code-cell} ipython3
expected = np.array([[-4, -8], [0, 0], [-4, -8], [0, 0]])
np.testing.assert_allclose(model.project.weight.grad.numpy(), expected, atol=1e-6)
before = model.project.weight.detach().numpy().copy()
opt.step()
after = model.project.weight.detach().numpy()
np.testing.assert_allclose(after, before - 0.01 * expected, atol=1e-6)
print(after.round(4))
```

第一行从 `[1, 0]` 更新到 `[1.04, 0.08]`，第三行从全零变成 `[0.04, 0.08]`。后者会在下一次前向传播里改变门值。第二行和第四行在这一步没有变化。

## 重新计算，检查门值和损失

调用 `step()` 后，用同一个输入重新执行前向。再用独立的切片和 sigmoid 表达式检查 `F.glu` 的计算。

```{code-cell} ipython3
model.eval()
with torch.no_grad():
    updated, features, raw = model(x)
    new_loss = objective(updated).item()
    mask = torch.sigmoid(raw[:, 2:])
    check = raw[:, :2] * mask
    np.testing.assert_allclose(check.numpy(), features.numpy(), atol=1e-6)
assert new_loss < 3
assert not model.heads["sum"].training
print("gate", mask.tolist(), "loss", round(new_loss, 4))
```

第一个门从 0.5 升至约 0.599，第二个门仍为 0.5。这组固定数据的损失降至约 1.2641。真实任务中要在独立验证集上分别记录每个头的指标。调整辅助任务权重时，观察主任务指标以及共享层的梯度变化，避免只根据总损失判断。
