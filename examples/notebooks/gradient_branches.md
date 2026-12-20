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

# 检查多分支模型的梯度和参数快照

一个共享特征同时交给主任务和辅助任务。辅助任务的损失要不要更新前面的特征层？本课把计算缩小到两个数，手算一次梯度，再分别试用 `clone` 和 `detach`。你会看到，两次前向损失完全相同，反向更新却可以不同。

本课使用 CPU 和 Jittor 的 Torch 兼容层。先阅读[自动求导](autograd_details.md)掌握链式法则，再按[Torch 接口教程](torch_compat.md)准备环境，在新进程或新内核里执行。

## 先把两个分支的梯度加起来

输入 `x = [1, -2]`，特征 `h = 2x = [2, -4]`。主损失是特征的平方和，辅助损失是所有特征之和乘 3。两条分支在特征处汇合，分别贡献 `2h` 和 `[3, 3]`，相加得到 `[7, -5]`。回到输入时还要乘 2。

`x` 是参与求导的叶子张量。为了同时读出中间结果 `h` 的梯度，在反向传播前调用 `h.retain_grad()`。真实模型里可只给正在排查的特征加上这一步，避免保存所有中间梯度。

```{code-cell} ipython3
import numpy as np
from jittor.compat.shim import activate
activate()
import torch

def separate_leaf():
    return torch.tensor([1., -2.], device="cpu", requires_grad=True)

x = separate_leaf()
h = 2 * x
h.retain_grad()
main = (h ** 2).sum()
aux = (3 * h).sum()
(main + aux).backward()
assert x.grad.sync().location() == h.grad.sync().location() == "cpu"
np.testing.assert_allclose(h.grad.numpy(), [7, -5])
np.testing.assert_allclose(x.grad.numpy(), [14, -10])
print(h.grad.tolist(), x.grad.tolist())
```

输出应依次为 `[7, -5]` 和 `[14, -10]`。如果第一次接触梯度保留，注意区分保存某个中间张量的梯度和保存整张计算图。本课每次都重新做前向计算。

## 保持损失值不变，改变辅助分支的梯度

仅替换辅助分支的输入。每次都用相同初值创建新叶子，避免第一次的梯度累加到第二次。主分支始终读取原特征。

```{code-cell} ipython3
def run_branch(mode):
    x = separate_leaf()
    h = 2 * x
    h.retain_grad()
    branch = {"clone": h.clone, "detach": h.detach}[mode]()
    loss = (h ** 2).sum() + (3 * branch).sum()
    loss.backward()
    return loss.item(), h.grad.tolist(), x.grad.tolist()

copied = run_branch("clone")
blocked = run_branch("detach")
assert copied == (14., [7., -5.], [14., -10.])
assert blocked == (14., [4., -8.], [8., -16.])
print(copied, blocked)
```

| 辅助输入 | 总损失 | `h.grad` | `x.grad` |
|---|---|---|---|
| `h.clone()` | 14 | `[7, -5]` | `[14, -10]` |
| `h.detach()` | 14 | `[4, -8]` | `[8, -16]` |

主损失是 20，辅助项是 −6。这里故意选了简单的线性辅助项，方便核对每个导数。`clone()` 复制数值，并保留返回原特征的梯度路径。`detach()` 使辅助分支把输入当成常量。若辅助分支还有自己的参数，它仍可以从辅助损失学习。

## 修改缓存之前先确认是否共享存储

`detach()` 断开梯度后仍然共享存储。下面用一个新张量演示原地写入。为保存写入前的值，先分离、复制并用 Jittor 的 `sync()` 等待副本完成。当前兼容层中，若复制尚未执行就通过另一个分离视图改写原数据，延迟读取的副本可能读到新值。

```{code-cell} ipython3
original = torch.tensor([2., -4.], device="cpu")
shared = original.detach()
snapshot = original.detach().clone().sync()
shared[0] = 8
assert original.tolist() == [8., -4.]
assert snapshot.tolist() == [2., -4.]
print(original.tolist(), snapshot.tolist())
```

原张量变成了 `[8, -4]`，已经完成的快照仍然是 `[2, -4]`。这一步只用于明确写入前后的边界。正常前向计算不需要每次复制都同步。训练中还要避免原地修改反向传播需要的值。

## 从当前特征重新开始求导

假设要固定特征提取器，只研究辅助损失对特征本身有多敏感。可以分离后复制一份特征，再用 `requires_grad_()` 让它成为新图的求导起点。

```{code-cell} ipython3
x = separate_leaf()
h = 2 * x
leaf = h.detach().clone().requires_grad_()
assert leaf.is_leaf and leaf.requires_grad
(3 * leaf).sum().backward()
np.testing.assert_array_equal(leaf.grad.numpy(), [3., 3.])
assert x.grad is None
print(leaf.grad.tolist(), x.grad)
```

新叶子的梯度是 `[3, 3]`，原输入的 `grad` 是 `None`。这里原输入与新损失没有梯度连接。若已计算出的梯度数值为零，含义可能完全不同，例如平方函数在零点处导数就是零。

## 只记录指标时关闭梯度记录

只为日志计算的指标通常不参与优化。用 `no_grad()` 限定计算范围，保留真正的训练损失及其求导路径。读一个标量时用 `item()`，读整组梯度时可以分离后转到 CPU，再转成 NumPy。

```{code-cell} ipython3
x = separate_leaf()
loss = (2 * x).sum()
with torch.no_grad():
    metric = (x ** 2).sum()
assert not metric.requires_grad
loss.backward()
value = metric.item()
gradient = x.grad.detach().cpu().numpy()
assert value == 5.0
np.testing.assert_array_equal(gradient, [2., 2.])
print(value, gradient.tolist())
```

指标值为 5，输入梯度为 `[2, 2]`。需要排查真实模型时，先选择一处共享特征，分别记录每个分支单独参与时的梯度，再用同一批输入核对两者之和。注意固定随机增强和丢弃掩码，保持每次前向计算一致。
