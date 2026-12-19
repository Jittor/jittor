# 快速开始：用 CPU 或 CUDA 训练线性模型

[返回目录](index.md) · [English](quickstart.en.md)

给模型四对样本 `(0, 1)`、`(1, 3)`、`(2, 5)`、`(3, 7)`，让它学习 `y = 2x + 1`。用训练时没见过的 `x = 4` 测试，预测值应接近 9。完成[安装](installation.md)后，选下面一段完整程序运行即可。

## CPU

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
jt.set_global_seed(0)
x = jt.array([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
model = nn.Linear(1, 1)
optimizer = jt.optim.SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimizer.step(loss)

prediction = model(jt.array([[4.0]])).sync()
assert str(prediction.device) == "cpu"
value = prediction.item()
print(prediction.device, value)
assert abs(value - 9.0) < 0.1
```

## NVIDIA GPU (CUDA)

在创建张量和模型前启用 CUDA。程序会检查输出的设备和数值，缺少可用 GPU 时会停在第一条断言。

```python
import jittor as jt
from jittor import nn

assert jt.has_cuda and jt.get_device_count() > 0
jt.flags.use_cuda = 1
jt.set_global_seed(0)
x = jt.array([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
model = nn.Linear(1, 1)
optimizer = jt.optim.SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimizer.step(loss)

prediction = model(jt.array([[4.0]])).sync()
assert str(prediction.device).startswith("cuda")
value = prediction.item()
print(prediction.device, value)
assert abs(value - 9.0) < 0.1
```

## 一次训练更新做了什么

1. `x` 的形状为 `(4, 1)`，每行一个样本，每个样本一个特征。`nn.Linear(1, 1)` 用一个权重和一个偏置计算预测值。
2. 预测值与目标相减，平方后取平均值，得到标量损失。误差越小，模型越接近目标。
3. 原生 `optimizer.step(loss)` 计算梯度并更新参数。Torch 兼容接口把这两步拆成 `loss.backward()` 和 `optimizer.step()`。
4. `sync()` 执行得到预测所需的计算，`item()` 读取一个标量。批量预测时用 `numpy()` 读取整个数组。每次读取都可能等待设备，训练时可以隔几步再打印损失。

尝试把目标换成 `3 * x - 2`，并把最后一条断言中的期望值改成 10。继续学习[自动微分](../notes/index.md)、[混合精度](../guides/mixed-precision.md)或[多卡训练](../guides/distributed/distributed-training.md)。
