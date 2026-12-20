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

# 设备与驻留：数据到底在哪

这一章回答一个看起来简单、实际最容易出错的问题：**我的张量现在在 CPU 还是在显卡上？**

这一课使用小矩阵观察数据的位置。前四段和最后一段只需 CPU，中间几段需要一张 NVIDIA GPU。每次观察时分清：下一次运算会在哪里执行？现在数据分配在哪里？把结果交给 Python 有什么开销？

## 选择新运算使用的设备

`use_cuda` 控制原生计算使用的后端。`flag_scope` 可以临时修改它，退出后恢复原来的设置。

```{code-cell} ipython3
import jittor as jt

print("当前 use_cuda =", jt.flags.use_cuda)
with jt.flag_scope(use_cuda=0):
    a = jt.ones((4, 4))
    a.sync()
    print("标志关闭时新建的张量：", a.location())
```

设备可见并不表示已经启用。默认配置下 `use_cuda` 为 0。若代码由别的程序调用，先查看实际配置。下面明确指定 CPU，再检查同步后的存储。

```{code-cell} ipython3
with jt.flag_scope(use_cuda=0):
    cpu_var = jt.ones((100, 100))
    cpu_var.sync()
    print("显式关闭后：", cpu_var.location())
```

## 三个不同的问题，三个不同的接口

关于「在哪」有三个接口，它们回答的**不是同一个问题**：

| 接口 | 回答 | 典型值 |
| --- | --- | --- |
| `location()` | 存储**当前实际**在哪 | `"none"` / `"cpu"` / `"device"` / `"disk"` |
| `device` | torch 风格的拼写 | `"cpu"` / `"cuda:N"` |
| `device_id` | 设备**索引**，不含种类 | `0`、`3` |

最常见的误用是拿 `device_id` 判断张量在不在显卡上。它只是索引：一个已经被复制回
主机的张量，`device_id` 仍然保留它来自哪张卡。

```{code-cell} ipython3
with jt.flag_scope(use_cuda=0):
    v = jt.ones((8, 8))
    v.sync()
    print("location =", v.location(), " device =", v.device, " device_id =", v.device_id)
```

## 惰性：还没算出来的张量没有「在哪」

Jittor 的计算是异步的。一个刚构造、还没被实体化的张量**没有存储**，所以它的
`location()` 是 `"none"`——这不是错误，是一个真实的第三种状态。

```{code-cell} ipython3
with jt.flag_scope(use_cuda=0):
    lazy = jt.ones((64, 64))
    print("Before:", lazy.location())
    lazy.sync()
    assert lazy.location() == "cpu"
    print("After:", lazy.location())
```

`device` 表示逻辑设备，不能单靠它证明存储已经分配。要判断实际存放位置，先调用 `sync()`，再读取 `location()`。

## 在设备之间搬运

```{code-cell} ipython3
:tags: [cuda, skip-execution]

assert jt.compiler.is_cuda and jt.get_device_count() > 0
with jt.flag_scope(use_cuda=1):
    a = jt.ones((128, 128)).sync()
    b = a.cpu().cuda(0).sync()
    c = a.cpu().to("cuda:0").sync()
    assert a.location() == b.location() == c.location() == "device"
    print(a.device, b.device, c.device)

```

使用当前进程可见的设备编号。上例中的 0 表示第一张可见的卡。`cpu()` 和 `cuda()` 都返回张量，请接收返回值。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    g = jt.ones((512, 512)).sync()
    h = g.cpu().sync()
    assert h.location() == "cpu" and g.location() == "device"
    print(h.location(), g.location())

```

源张量和主机副本可以同时存在。判断是否还在 GPU 上，应检查原张量的 `location()`。

## 读取不会移走源张量

`numpy()` 要把结果交给主机。读取时 Python 可能等待设备，拷贝的字节数也很重要。用一个含有一千万个 FP32 元素的张量，检查读取前后 GPU 上的原始分配。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    x = jt.ones((10_000_000,)).sync()
    before = x.location()
    host = x.numpy()
    assert before == x.location() == "device"
    assert host.nbytes == 40_000_000 and host[0] == 1
    print(before, x.location(), host.nbytes)

```

如果只需要记录总和，在设备上先归约，再取一个标量。对比把整个数组交给 NumPy，返回给主机的数据少得多。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    y = jt.ones((1024, 1024)).sync()
    total = y.sum().item()
    assert total == 1024 * 1024 and y.location() == "device"
    print(total, y.location())
```

需要主机上的 Jittor 张量时调用 `x.cpu()`，需要 NumPy 数组则调用 `x.numpy()`。不要在训练的每一步都读取大张量。

## 显存：释放了为什么 `nvidia-smi` 不降

Jittor 用缓存分配器。释放一个张量后显存回到**它自己的池子**，不还给驱动，所以
`nvidia-smi` 的读数不会下降。这是设计，不是泄漏。

```{code-cell} ipython3
:tags: [cuda, skip-execution]

with jt.flag_scope(use_cuda=1):
    big = jt.ones((16, 1024, 1024)).sync()
    assert big.location() == "device"
    jt.sync_all(True)
    del big
    jt.clean()

```

另外，CUDA context 本身固定占用几百 MiB，只要进程活着就不释放——任何框架都一样。
判断有没有泄漏，要看**重复分配是否持续上涨**，而不是看单次释放后的绝对值。

## 自己验证的方法

不要靠猜。这几条随时可以自己测：

```{code-cell} ipython3
with jt.flag_scope(use_cuda=0):
    probe = jt.ones((16, 16))
    probe.sync()
    checks = {
        "location": probe.location(),
        "device": probe.device,
        "device_id": probe.device_id,
        "全局标志": jt.flags.use_cuda,
    }
    for key, value in checks.items():
        print("%-10s %s" % (key, value))
```

试着把最后一段放到 CUDA 作用域内，对比计算前后的位置。若显存仍在增长，请继续阅读[性能与显存](profiler.md)，区分仍被引用的张量与内存池保留的空间。
