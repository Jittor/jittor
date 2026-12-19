# 调试 Jittor 程序

[返回目录](index.md) · [English](debugging.en.md)

先把问题缩小到一个输入和一步计算。记录 Jittor 版本、输入的形状、数据类型和设备。CPU 上数值正确但 CUDA 上失败时，在原设备上保留相同的形状与精度。

## 定位报错的算子

Jittor 可以先构建计算图，稍后在读取结果时执行。报错指向 `item()` 时，错误也可能来自之前的运算。在可疑步骤后加 `sync()`，用局部作用域开启同步执行。

```python
import jittor as jt
import numpy as np

x = jt.array([[1.0, 2.0]])
with jt.flag_scope(sync_run=1):
    y = (x * x).sync()
    print(jt.__version__, y.shape, y.dtype, y.device)
    assert np.isfinite(y.numpy()).all()
    assert y.sum().item() == 5
```

把 `x * x` 换成可疑的计算。若中间值已出现 NaN 或无穷值，逐步向前移动检查点。找到第一处异常后检查除数、对数输入、索引范围和精度转换。诊断结束后移除额外的同步和主机读取。

## 找到第一个非有限值

损失变成 NaN 后，逐步打印损失可以知道**哪一步**出了问题。要定位到**哪一层**，请从这一步更新前的权重出发，重新输入同一批数据。先检查输入、模型输出和损失。如果前一处正常、后一处异常，再到两处之间加检查点。

下面的数据表示计数。零是有效的计数，但零的自然对数不是有限值。这个函数会指出第一个异常元素的行号和列号。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
def check(name, value):
    host = value.sync().numpy()
    bad = np.argwhere(~np.isfinite(host))
    if len(bad):
        index = tuple(int(n) for n in bad[0])
        raise FloatingPointError(f"{name}{index}: {host[index]}")
    return value

x = check("input", jt.array([[1., 2.], [3., 0.]]))
try:
    check("log", jt.log(x))
except FloatingPointError as exc:
    print(exc)
    assert "log(1, 1)" in str(exc)
else:
    raise AssertionError("The zero input must be diagnosed")

counts = check("log1p", jt.log1p(x))
assert counts.numpy()[1, 1] == 0
```

程序应打印 `log(1, 1): -inf`。这里选用 `log1p`，是因为对计数 c 希望计算 log(1+c)。两种函数的含义不同。若输入是概率，应检查它为什么变成零，或者直接用接收原始分数的损失函数。把所有对数都换成 `log1p` 会改变训练目标。

中间张量很大时，可以先在设备上判断元素是否有限，将布尔结果归约成一个标量。缩小到可疑层后再把数组读到主机。每层都读完整数组会改变执行时机和内存占用。

## 核对一次参数更新

损失是有限数，不代表某个参数真的在学习。先保存它的初始值。原生接口应在**反向传播之后、参数更新之前**读取优化器里的梯度，再与实际变化量比较。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
weight = jt.array([1., -2.])
optimizer = jt.optim.SGD([weight], lr=0.125)
before = weight.numpy().copy()

loss = (weight ** 2).sum()
optimizer.backward(loss)
gradient = weight.opt_grad(optimizer).numpy().copy()
assert np.isfinite(gradient).all()
optimizer.step()

after = weight.sync().numpy()
np.testing.assert_allclose(after, before - 0.125 * gradient)
print("gradient:", gradient.tolist(), "change:", (after - before).tolist())
```

这里的梯度是 `[2, -4]`，参数变化量是 `[-0.25, 0.5]`。普通 SGD 从参数中减去学习率与梯度的乘积。使用动量、权重衰减、梯度裁剪或自适应优化器时，公式会变化，需要用相同的优化器状态对照一次更新。

| 看到的现象 | 检查什么 |
| --- | --- |
| 取不到梯度 | 确认优化器持有的就是当前参数对象。创建优化器后替换变量，可能导致优化器仍指向旧对象。 |
| 梯度是零 | 检查 `is_stop_grad()`、[no_grad](../api/reference/no-grad.md) 作用域、分支是否被分离、激活函数是否饱和，以及损失是否真的依赖该输出。 |
| 梯度有限但参数没变 | 检查参数组学习率和权重精度。使用 AMP 时，同一优化器里的其他非有限梯度也可能使本步跳过。过小的更新还可能被舍入掉。 |
| 第一步一致，后续开始偏离 | 逐项比较优化器动量、学习率进度、随机状态、数据顺序和训练模式。见[恢复调度器](../tutorials/schedule_resume.md)。 |

## 只在加速卡上出错时

保留失败输入的形状、类型和数值，从相同权重出发做一次 CPU 对照。在加速卡上，用 `jt.sync_all(True)` 等待当前工作完成，再在读取数值前检查 `location()`。仅凭逻辑设备名不能确认结果的实际存放位置。逐层找出第一个有差异的张量，再比较该层的梯度。

向项目反馈时，请提供最小输入、预期值和实际值、第一条完整报错、框架版本、编译器、设备后端，以及第二次运行是否仍能复现。测性能之前记得移除额外的同步。

## 其他症状

| 现象 | 下一步 |
| --- | --- |
| 导入或首次编译失败 | 从第一条编译器错误开始，核对[工具链](../getting-started/installation.md)和缓存目录的写权限。 |
| 梯度不更新 | 检查参数是否参与损失计算、是否关闭求导、是否调用了优化器。使用 FP16 时检查[梯度缩放](mixed-precision.md)。 |
| 程序运行慢或卡住 | 先区分编译、计算和等待。用 [jt.profile](../performance/profiling.md) 捕获一步。分布式程序另查各进程的第一条异常。 |
| 显存不足 | 从[显存诊断](../performance/memory-optimization.md)区分单步峰值和逐步增长。 |
