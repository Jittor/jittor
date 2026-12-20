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

# 小批量训练：累积梯度再裁剪

当显存放不下整批样本时，可以分几次前向和反向，最后只更新一次。难点在最后一批往往更小。下面用七个点验证两种累积方式，并检查裁剪后的权重能否与整批训练对上。只需 CPU 和 NumPy。先读[自动求导](autograd_details.md)会更容易理解。

## 1. 设计能手算的参考值

模型只有一个参数 w，预测值是 wx，目标为 2x。单个样本的损失是平方误差的一半，因此对 w 的梯度为 (wx − 2x)x。每次比较都用新建的参数和优化器，从 w = 0 出发。

```{code-cell} ipython3
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3., 4., 5., 6., 7.])
y = 2 * x

def new_run():
    w = jt.array([0.])
    return w, jt.optim.SGD([w], lr=0.1)

def errors(w, inputs, targets):
    return 0.5 * (w * inputs - targets) ** 2
```

输入从 1 到 7，平方和是 140。初始梯度的均值应该是 −2 × 140 / 7 = −40。调用 `backward` 把梯度写入优化器，但先不更新参数。

```{code-cell} ipython3
full, full_opt = new_run()
full_opt.backward(errors(full, x, y).mean())
reference = full.opt_grad(full_opt).item()
assert reference == -40.0
print("full gradient:", reference)
```

## 2. 为什么平均三个均值会出错

把七个样本切成 3、3、1 三批。如果直接将每一批的平均损失除以 3，前六个样本各占 1/9，最后一个样本单独占 1/3。这个样本又恰好有最大的梯度。

```{code-cell} ipython3
batches = [(x[i:i+3], y[i:i+3]) for i in range(0, len(x), 3)]
wrong, wrong_opt = new_run()
for inputs, targets in batches:
    wrong_opt.backward(errors(wrong, inputs, targets).mean() / len(batches))
wrong_gradient = wrong.opt_grad(wrong_opt).item()
assert not np.isclose(wrong_gradient, reference)
print("mean of means:", round(wrong_gradient, 4))
```

得到约 −52.8889。代码没有报错，但优化目标已经改变。只有各批的分母相同时，平均各批均值才等于整批均值。

## 3. 让每个样本的权重相同

每批先求和，再除以这一轮更新所含样本的总数。三次 `backward` 之后，梯度依次为 −4、−26 和 −40。第一批贡献 −2 × (1 + 4 + 9) / 7，最后一个样本贡献 −14。此时 w 仍应为零。

```{code-cell} ipython3
w, opt = new_run()
total = sum(len(inputs) for inputs, _ in batches)
for inputs, targets in batches:
    opt.backward(errors(w, inputs, targets).sum() / total)
    print(len(inputs), round(w.opt_grad(opt).item(), 4))
np.testing.assert_allclose(w.opt_grad(opt).item(), reference, rtol=1e-6)
assert w.item() == 0
```

分类任务如果忽略了某些标签，分母要按损失函数实际采用的有效数量或权重之和计算。对于变长序列，按词平均和按句平均通常也不相同。

## 4. 先累积，再裁剪，最后更新

这里仅有一个参数，二范数就是梯度的绝对值。限制为 5 后，梯度约为 −5，学习率 0.1 使参数变为 0.5。多参数时，[裁剪](../../docs/api/reference/optimizer-clip-grad-norm.md)按整体范数计算统一缩放系数。裁剪是非线性操作，分批裁剪会改变最后的和。

```{code-cell} ipython3
for param, optimizer in [(full, full_opt), (w, opt)]:
    optimizer.clip_grad_norm(5.0)
    np.testing.assert_allclose(param.opt_grad(optimizer).item(), -5.0, atol=1e-5)
    optimizer.step()
    param.sync()
    assert param.opt_grad(optimizer).item() == 0
np.testing.assert_allclose(w.item(), full.item(), atol=1e-6)
np.testing.assert_allclose(w.item(), 0.5, atol=1e-6)
print("weight:", w.item())
```

这里调用不带损失的 `step()`，否则会再次求导。原生 SGD 更新后清零梯度。使用损失缩放时，先完成整个累积窗口，再取消缩放、裁剪和更新，参见[混合精度](../../docs/guides/mixed-precision.md)。

## 5. 别丢掉最后一次更新

现在改为每两批更新一次。第一个窗口有六个样本，第二个窗口只有一个。每个窗口重新计算分母。演示中只保留小数据；处理长数据流时一次只缓存一个窗口的输入，不要积攒整轮的计算图。

```{code-cell} ipython3
def train_epoch(weight, optimizer, batches, group_size):
    updates = 0
    for start in range(0, len(batches), group_size):
        window = batches[start:start+group_size]
        count = sum(len(bx) for bx, _ in window)
        for bx, by in window:
            optimizer.backward(errors(weight, bx, by).sum() / count)
        optimizer.clip_grad_norm(5.0)
        optimizer.step()
        updates += 1
    return updates

w, opt = new_run()
updates = train_epoch(w, opt, batches, 2)
assert updates == 2
np.testing.assert_allclose(w.sync().item(), 1., atol=1e-5)
print("after two updates:", w.item())
```

这里做了两次更新，最终权重为 1，不能再与上面只走一步的 0.5 比较。练习：将窗口大小改成 3，预测应该执行几次更新和得到什么权重。再尝试加入 BatchNorm，思考每个小批次单独计算的统计量为何会破坏整批等价性。
