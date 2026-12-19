# 混合精度训练

[返回目录](index.md) · [English](mixed-precision.en.md)

先用 FP32 跑通一个小批次，保存损失和参数更新量。混合精度让矩阵乘法等计算使用更小的数据类型，模型参数和敏感的归约仍可保留 FP32。能节省多少显存取决于中间张量占比，速度取决于设备、矩阵尺寸和转换开销。

| 类型 | 适合什么场景 | 梯度缩放 |
| --- | --- | --- |
| FP32 | 建立参考结果，排查数值误差 | 无需 |
| FP16 | 支持半精度矩阵乘法的 GPU，数值较小的梯度容易下溢 | 通常开启 |
| BF16 | 设备和算子均支持时，指数范围接近 FP32，有效位较少 | 通常关闭 |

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
