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

# 从整段推理到逐步解码，检查因果注意力

给模型一句话的前半段，它在预测下一个词时能不能看到后面的答案？用五个位置、两个注意力头，分别检查前向输出、梯度和逐步解码。最后还会看到一个常见错误，单个查询读取历史缓存时，直接打开因果选项可能只读到第一个位置。

前六步只需要 CPU 和 NumPy。最后一格在 CUDA 上复核同一组计算。若还不熟悉查询、键和值，可以先看[从零实现 Transformer](transformer.md)。

## 先画出每个查询允许读取的位置

把查询、键和值分别记为 Q、K、V。形状都是 `(1, 2, 5, 4)`，四根轴依次表示批次、注意力头、位置和每头特征。点积会把两个长度轴放在一起，得到 `(1, 2, 5, 5)` 的分数。最后两根轴中，行表示正在提问的位置，列表示可供选择的键。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
sdpa = attention.scaled_dot_product_attention
rng = np.random.default_rng(42)
q_data, k_data, v_data = [
    rng.normal(size=(1, 2, 5, 4)).astype(np.float32) for _ in range(3)
]
allowed = np.tri(5, dtype=bool)
print(allowed.astype(int))
```

下三角里的 1 表示可见。第 0 行只能读第 0 列。第 2 行能读第 0、1、2 列。这里把当前词也放在可见范围内，语言模型训练时通常把标签向后错开一个位置。掩码不会代替标签错位。

## 用 NumPy 算出权重和输出

每对查询和键先做点积，再除以每头宽度的平方根，这里是 2。不可见的分数填成负无穷，取指数后权重自然为零。为避免指数溢出，在每行内先减去最大值。这段对照计算假定每行至少有一个可见位置。

```{code-cell} ipython3
def reference(q, k, v, visible):
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    scores = np.where(visible, scores, -np.inf)
    mass = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = mass / mass.sum(axis=-1, keepdims=True)
    return weights @ v, weights

expected, weights = reference(q_data, k_data, v_data, allowed)
np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-6)
np.testing.assert_array_equal(weights[..., ~allowed], 0)
np.testing.assert_allclose(expected[:, :, 0], v_data[:, :, 0])
print(weights[0, 0].round(3))
```

每行沿最后一轴求和应得到 1。第一行的唯一权重必然是 1，因此第一个输出应该与第一个值向量完全一致。这个检查只用到可见位置，无需记住随机数。

## 核对两种因果写法

原生 `scaled_dot_product_attention` 提供 `is_causal=True`。也可以传入一个可广播到分数形状的布尔矩阵，`True` 表示允许读取。这里同一张矩阵供两个头共用。推理时显式把 `dropout_p` 设为零。

```{code-cell} ipython3
q, k, v = [jt.array(a) for a in (q_data, k_data, v_data)]
full = sdpa(q, k, v, dropout_p=0.0, is_causal=True)
explicit = sdpa(q, k, v, attn_mask=jt.array(allowed), dropout_p=0.0)
assert full.sync().location() == "cpu"
np.testing.assert_allclose(full.numpy(), expected, rtol=1e-5, atol=1e-6)
np.testing.assert_allclose(explicit.numpy(), expected, rtol=1e-5, atol=1e-6)
print(tuple(full.shape))
```

输出形状为 `(1, 2, 5, 4)`，位置数来自查询，末轴宽度来自值。两种调用都要与独立参考值逐项一致。注意 [Torch 多头注意力模块](attention_padding.md)使用的布尔屏蔽约定不同。

## 改动未来位置，再检查反向传播

把最后两个位置的值都加 100。若前面三个输出有变化，就说明有未来信息泄漏。我们还要求后面的输出确实发生变化，排除改动根本没有生效的情况。

现在只对前三行输出求和。固定 Q 和 K 时，每个值向量的梯度，就是前三行中相应列的权重之和，重复到各个特征上。后两列权重和应为零。

```{code-cell} ipython3
changed = v_data.copy()
changed[:, :, 3:] += 100
trial = sdpa(q, k, jt.array(changed), is_causal=True).numpy()
np.testing.assert_allclose(trial[:, :, :3], expected[:, :, :3], atol=1e-6)
assert np.max(np.abs(trial[:, :, 3:] - expected[:, :, 3:])) > 1
grad_v = jt.grad(full[:, :, :3].sum(), v)
grad_ref = weights[:, :, :3].sum(axis=2)[..., None] * np.ones_like(v_data)
np.testing.assert_allclose(grad_v.numpy(), grad_ref, rtol=1e-5, atol=1e-6)
np.testing.assert_array_equal(grad_v.numpy()[:, :, 3:], 0)
print(grad_v.numpy()[0, 0, :, 0].round(3))
```

打印第一头第一个特征的梯度。最后两个数应为零，前三个数加起来应接近 3，因为选中的每行权重之和是 1。这里的检查专门针对 V。

## 逐步解码时，历史缓存已经限制了可见范围

在第 i 步，查询只有一行，键和值只保留前 `i + 1` 项。这里用切片模拟已经写好的历史缓存，省略实际模型里产生投影和追加缓存的开销。由于输入中没有未来的键，全部历史都可见。

```{code-cell} ipython3
def prefix_decode(q, k, v):
    pieces = []
    for i in range(q.shape[2]):
        out = sdpa(q[:, :, i:i + 1], k[:, :, :i + 1], v[:, :, :i + 1],
                   dropout_p=0.0, is_causal=False)
        pieces.append(out)
    return jt.concat(pieces, dim=2)

with jt.no_grad():
    decoded = prefix_decode(q, k, v)
    top_left = sdpa(q[:, :, -1:], k, v, is_causal=True)
np.testing.assert_allclose(decoded.numpy(), expected, rtol=1e-5, atol=1e-6)
np.testing.assert_allclose(top_left.numpy(), v_data[:, :, :1], atol=1e-6)
assert not np.allclose(top_left.numpy(), expected[:, :, -1:])
print("prefix decoding agrees")
```

重点看最后一次调用。查询长度为 1，键长度为 5，默认因果规则按左上角对齐。局部查询编号为 0，只能读取键 0，所以 `top_left` 等于第一个值向量。它无法复现完整推理的最后一行。只有一个查询且缓存只含已知位置时，使用 `is_causal=False` 即可。

## 一次解码两个位置时，用实际位置构造掩码

假设前三个词已经处理完，一次追加位置 3 和 4。两个查询共享五个键，位置 3 仍然不能看位置 4。用实际查询编号和键编号比较，得到完整掩码的最后两行。

```{code-cell} ipython3
positions = np.arange(5)
last_two = positions[-2:, None] >= positions[None, :]
with jt.no_grad():
    chunk = sdpa(q[:, :, -2:], k, v, attn_mask=jt.array(last_two))
np.testing.assert_allclose(chunk.numpy(), expected[:, :, -2:], rtol=1e-5, atol=1e-6)
print(last_two.astype(int))
```

打印结果第一行的末项为 0，第二行全为 1。对批内有效长度不同的序列，还要把可见矩阵和每个样本的有效键掩码取交集。

## 在 CUDA 上复核同一组输入

在设备作用域内重新创建输入，检查前向与梯度结果的驻留位置，再与同一份参考值对照。不同内核的浮点求和次序可能不同，因此允许小量误差。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    q_gpu, k_gpu, v_gpu = [jt.array(a) for a in (q_data, k_data, v_data)]
    out_gpu = sdpa(q_gpu, k_gpu, v_gpu, is_causal=True, dropout_p=0.0)
    grad_gpu = jt.grad(out_gpu[:, :, :3].sum(), v_gpu)
    assert out_gpu.sync().location() == grad_gpu.sync().location() == "device"
    np.testing.assert_allclose(out_gpu.numpy(), expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_gpu.numpy(), grad_ref, rtol=1e-4, atol=1e-5)
    print("CUDA forward and gradient agree")
```
