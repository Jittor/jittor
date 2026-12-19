# 混合精度训练

[返回目录](index.md) · [English](mixed-precision.en.md)

先用 FP32 跑通一个小批次，保存损失和参数更新量。混合精度让矩阵乘法等计算使用更小的数据类型，模型参数和敏感的归约仍可保留 FP32。能节省多少显存取决于中间张量占比，速度取决于设备、矩阵尺寸和转换开销。

| 类型 | 适合什么场景 | 梯度缩放 |
| --- | --- | --- |
| FP32 | 建立参考结果，排查数值误差 | 无需 |
| FP16 | 支持半精度矩阵乘法的 GPU，数值较小的梯度容易下溢 | 通常开启 |
| BF16 | 设备和算子均支持时，指数范围接近 FP32，有效位较少 | 通常关闭 |

[运行完整训练示例](../tutorials/amp_training.md) · [原生缩放器](../api/amp.md) · [Torch 自动混合精度](../api/reference/torch-autocast.md)

## 一次参数更新中，哪些东西变了？

常规 FP32 训练时，权重、前向中间结果和梯度都可以用单精度表示。混合精度让一部分前向运算使用更窄的类型。若把所有权重直接转成 FP16，即使损失没有溢出，足够小的更新也可能在写回时被舍入掉。建议先在精度作用域外创建模型和优化器。

以一个大小为 0.00001 的梯度为例。把损失乘以 128，反向传播中对应的贡献变成 0.00128。优化器更新前再除以 128，就回到本来的量级。这能保护较小的中间梯度，但无法找回已经在前向中溢出的数值。

### 怎样选择原生精度策略

| 等级 | 影响 | 适合什么时候用 |
| --- | --- | --- |
| 0 | 不自动优先选用 FP16，仍尊重显式的类型转换。 | 建立对照、排查误差。 |
| 4 | 部分计算优先使用 FP16，某些敏感运算仍保留较高精度。 | 在一个小批次上与 FP32 比较。 |
| 5 | 在等级 4 基础上，作用域内创建的部分数组也优先使用 FP16。 | 下方线性层示例。先在作用域外创建 FP32 权重。 |
| 6 | 将低精度偏好扩展到更多操作，包括部分归约。 | 先确认中间结果和精度满足要求，再尝试。 |

这些策略影响的是构造运算时的精度选择。只看输出类型，不能判断矩阵乘法内部用什么类型累加。可以用[逐算子实验](../tutorials/mixed_precision.md)观察哪些输出发生了变化。等级数字更大不代表一步训练一定更快。

## 原生 Jittor：保留 FP32 权重

在 CUDA 上训练线性层，让输出逐步接近零。将精度设置限制在前向计算，在作用域外转回 FP32 计算损失。示例的初始缩放系数适用于这个小模型。

```python
import jittor as jt

jt.flags.use_cuda = 1
jt.set_global_seed(0)
model = jt.nn.Linear(8, 4)
x = jt.ones((16, 8))
opt = jt.optim.SGD(model.parameters(), lr=0.01)
scaler = jt.amp.GradScaler(init_scale=128.0)
losses = []
for step in range(3):
    with jt.flag_scope(auto_mixed_precision_level=5):
        out = model(x)
    loss = (out.float32() ** 2).mean()
    opt.backward(scaler.scale(loss))
    scaler.step(opt)
    scaler.update()
    losses.append(loss.item())
assert str(out.sync().device).startswith("cuda")
assert str(out.dtype) == "float16" and str(model.weight.dtype) == "float32"
assert losses[-1] < losses[0]
print(losses, scaler.get_scale())
```

`scale` 先放大损失，让小梯度更容易表示。`step` 把梯度除回原来的量级，发现无穷或 NaN 时跳过更新。`update` 根据这一步的结果调整下一次缩放系数。若要裁剪梯度，在反向后调用一次 `scaler.unscale_(opt)`，再裁剪，再执行 `step`。

## Torch 兼容接口

在安装了[兼容包](../compatibility/torch-shim.md)的新进程里运行。`autocast` 选择算子精度，反向传播放在作用域之外。

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Linear(8, 4).cuda()
x = torch.ones((16, 8), device="cuda")
opt = torch.optim.SGD(model.parameters(), lr=0.01)
scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
opt.zero_grad()
with torch.autocast("cuda", dtype=torch.float16):
    out = model(x)
loss = out.float().square().mean()
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
assert out.is_cuda and out.dtype == torch.float16
print(loss.item(), scaler.get_scale())
```

## 损失不下降时

先关闭混合精度并使用同一批数据。若 FP32 正常，检查前向输出是否已经溢出。FP16 最大有限值为 65504，在半精度下计算大平方和可能先溢出，事后转换无法恢复。把敏感运算移到 FP32。若前向正常而缩放系数连续下降，检查梯度和学习率，并尝试较小的初始缩放系数。保存训练进度时一并保存 `scaler.state_dict()`，恢复时调用 `load_state_dict()`。
