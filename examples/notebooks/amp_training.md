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

# 混合精度训练：从 FP32 对照到溢出恢复

将训练循环改成混合精度时，损失下降并不能说明梯度的量级正确。我们将一个批次拆成两份，对同一组权重完成一次更新，然后让一个梯度故意溢出。前四个单元只需 CPU。最后一个单元需要 NVIDIA GPU，打开真实的 FP16 矩阵乘法，比较输出类型、梯度和权重。

## 1. 从完全相同的参数出发

输入是四行二维坐标，目标是第一列的两倍减去第二列。线性层只有两个权重，起点都是 0。我们不用随机初始化的结果，以免把不同的起点误当作精度差异。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
inputs = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]], dtype=np.float32)
labels = np.array([[2.], [-1.], [1.], [3.]], dtype=np.float32)

def make_state():
    model = nn.Linear(2, 1, bias=False)
    model.weight.assign(jt.zeros((1, 2)))
    opt = jt.optim.SGD(model.parameters(), lr=0.25)
    return model, opt
```

## 2. 算出 FP32 参考梯度

只把前向计算放进精度作用域。先转回 FP32 再计算误差平方，避免平方在 FP16 中发生溢出。第一个模型使用完整批次，均方误差为 (4 + 1 + 1 + 9) / 4 = 3.75。求导后先记录原始梯度，再把二范数限制在 1 以内。

```{code-cell} ipython3
def forward(model, x, y, level):
    with jt.flag_scope(auto_mixed_precision_level=level):
        out = model(x)
    return out, (out.float32() - y) ** 2

def reference_step():
    model, opt = make_state()
    out, errors = forward(model, jt.array(inputs), jt.array(labels), 0)
    opt.backward(errors.mean())
    gradient = model.weight.opt_grad(opt).numpy().copy()
    opt.clip_grad_norm(1.0)
    opt.step()
    return errors.mean().item(), gradient, model.weight.numpy().copy()

loss, gradient, expected = reference_step()
np.testing.assert_allclose(gradient, [[-3., 1.5]])
print(loss, gradient.tolist(), expected.tolist())
```

原始梯度为 `[-3, 1.5]`。裁剪后方向不变，学习率是 0.25，因此第一次更新后的权重约为 `[0.22361, -0.11180]`。保留这两个对照值，后面就能把求导错误和更新错误分开。

## 3. 每个更新窗口只取消一次缩放

同一窗口的所有小批次用同一个倍率。每份损失先对本批样本求和，再除以窗口总样本数，最后用 [scale](../../docs/api/reference/scaler-scale.md) 放大。这样第二次反向传播会把同一尺度的梯度累加到第一次的结果上。

窗口结束后先 [unscale_](../../docs/api/reference/scaler-unscale.md)，再裁剪。否则将放大 128 倍的梯度裁到 1 后再缩回去，等效阈值只有 1/128。`scaler.step(opt)` 检查这一步能否执行，`update()` 决定下次倍率。实际训练应在循环外创建并复用 scaler；这里每次调用函数都是新的对照实验。

```{code-cell} ipython3
def accumulated_step(level, location):
    model, opt = make_state()
    scaler = jt.amp.GradScaler(init_scale=128.0, growth_interval=2)
    for part in (slice(0, 2), slice(2, 4)):
        out, errors = forward(model, jt.array(inputs[part]), jt.array(labels[part]), level)
        opt.backward(scaler.scale(errors.sum() / len(inputs)))
    out.sync()
    assert out.location() == location
    scaled = model.weight.opt_grad(opt).numpy().copy()
    scaler.unscale_(opt)
    plain = model.weight.opt_grad(opt).numpy().copy()
    np.testing.assert_allclose(scaled, 128 * plain)
    opt.clip_grad_norm(1.0)
    scaler.step(opt)
    scaler.update()
    model.weight.sync()
    assert model.weight.location() == location
    return str(out.dtype), plain, model.weight.numpy().copy()

dtype, plain, result = accumulated_step(0, "cpu")
np.testing.assert_allclose(plain, gradient)
np.testing.assert_allclose(result, expected)
print(dtype, result.tolist())
```

这一步在 CPU 上使用 FP32，只验证缩放、累积和更新顺序。读取中间梯度会等待计算完成，正式训练不要在每一步都把整个权重复制到主机。

## 4. 跳过异常更新后要能继续训练

把一个无穷大系数直接注入损失，模拟一个非有限梯度，不必等待训练碰巧溢出。初始倍率为 8，连续两次正常更新后增长。每个元组记录更新后的权重和下一步使用的倍率。

```{code-cell} ipython3
def overflow_recovery():
    weight = jt.array([1.])
    opt = jt.optim.SGD([weight], lr=0.125)
    scaler = jt.amp.GradScaler(init_scale=8., growth_interval=2)
    history = []
    for coefficient in (float("inf"), 1., 1.):
        opt.backward(scaler.scale((weight * coefficient).sum()))
        scaler.step(opt)
        scaler.update()
        history.append((weight.sync().item(), scaler.get_scale()))
    return history

history = overflow_recovery()
print(history)
assert history == [(1., 4.), (0.875, 4.), (0.75, 8.)]
```

第一个权重保持 1，倍率降为 4；随后两步分别更新到 0.875 和 0.75，倍率恢复为 8。若权重一直不变，先看未缩放的前向输出是否已经出现非有限值。缩放无法修复前向溢出。

## 5. 在 CUDA 上比较 FP16 与 FP32

选择 CUDA 下载版时，从头运行即可。下面在创建参数之前启用 CUDA，禁止后端回退，并要求实际存储位于设备上。等级 5 用于这里的线性层，不能据此假定每个算子都输出 FP16。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

assert jt.compiler.is_cuda and jt.get_device_count() > 0
from jittor._runtime.fallback import forbid_backend_fallbacks
with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
    dtype, gpu_grad, gpu_weight = accumulated_step(5, "device")
    assert dtype == "float16"
    np.testing.assert_allclose(gpu_grad, gradient, rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(gpu_weight, expected, rtol=2e-3, atol=1e-4)
    print(dtype, gpu_weight.tolist())
```

这些输入只有小整数，适合先检验流程。换成带小数的输入，观察误差变化，重新计算参考梯度后再设容差。要把这个过程用于已有模型，请看[混合精度指南](../../docs/guides/mixed-precision.md)和[小批量累积](gradient_accumulation.md)。
