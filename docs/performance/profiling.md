# 用 jt.profile 分析一步计算

[返回目录](index.md) · [English](profiling.en.md)

先在分析区间之外预热，再记录一次与实际程序相同的计算。下面的例子在 CPU 上运行，生成摘要和时间线文件。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.ones((128, 128))
def step():
    return (x @ x).mean()

step().sync()
with jt.profile(device=False, memory=True) as prof:
    loss = step()
print(prof.summary())
prof.export_chrome_trace("step.json")
assert loss.item() == 128
```

在 Perfetto 中打开 `step.json`，查看主机线程和算子的时间顺序。`device=False` 关闭设备计时，保留主机记录。分析 NVIDIA GPU 时启用 CUDA，改用 `jt.profile()`，并检查 CUPTI 是否可用。没有 GPU 时间时，主机发射耗时无法说明内核运行了多久。

## 阅读摘要

| 耗时项 | 含义与处理 |
| --- | --- |
| Python | 构图和 Python 工作。检查循环、数据准备和频繁创建的小对象。 |
| JIT | 内核查找与编译。检查是否持续出现新形状或精度。 |
| 设备等待 | 检查频繁读取标量或转成 NumPy 的位置。 |
| 设备内核 | 按耗时排序，先查看占比最大的算子和输入形状。 |

默认在区间前后同步。若使用 `sync=False`，需要自己确保要观察的计算已经执行。`stacks=True` 可帮助追溯 Python 调用点。`jt.profile_scope` 适合单独测量算子，可能重复执行并引入同步。比较优化前后速度时关闭分析工具。
