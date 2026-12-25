# 迁移 Python 训练脚本

[返回目录](index.md) · [English](torch.en.md)

先在[独立环境](torch-shim.md)用固定输入运行最小训练循环。示例按 Torch 习惯分开清梯度、反向和更新。使用环境级入口时可以省略前两行。

```python
from jittor.compat.shim import activate
activate()
import torch

torch.manual_seed(0)
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
for step in range(100):
    optimizer.zero_grad()
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    optimizer.step()
with torch.no_grad():
    value = model(torch.tensor([[4.0]])).item()
print(value)
assert abs(value - 9.0) < 0.1
```

## 核对迁移结果

1. 在两个环境中加载同一组权重和输入。不同框架的随机数序列可能不同，仅使用相同种子无法保证权重一致。
2. 先使用 `eval()` 和 `no_grad()` 比较输出。再切回 `train()`，比较损失、各参数的 `.grad` 和更新后权重。
3. 移到 CUDA 时，同时移动模型和输入，再构造优化器。引入[混合精度](../guides/mixed-precision.md)后重新检查误差。

## 图回放与性能分析

`torch.compile(model)` 默认返回原模型。选择 `reduce-overhead`、`max-autotune` 模式或开启 `triton.cudagraphs` 选项才会请求回放。暂不支持 `fullgraph=True` 和自定义编译后端。

固定形状的 CUDA 推理可尝试 `torch.compile(model, mode="reduce-overhead")` 配合 `no_grad()`。训练时把前向、反向和更新放在同一个训练步函数中。Jittor 使用设备图捕获和回放，数据依赖的 Python 分支、读取标量或改变形状可能阻止捕获。先检查普通执行结果，再测预热后的延迟。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.ones(32)
with torch.profiler.profile(record_shapes=True) as p:
    with torch.profiler.record_function("sum_squares"):
        result = (x * x).sum().item()
assert result == 32
print(p.key_averages().table(row_limit=5))
```

`record_function` 为区间命名，`key_averages()` 按事件聚合。设备时间依赖 CUPTI。参见[性能分析](../performance/profiling.md)和 [Torch 接口索引](../api/torch.md)。
