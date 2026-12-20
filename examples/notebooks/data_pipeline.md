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

# 数据加载与预处理：把数据喂进模型

从 64 个二维点开始，检查一条样本如何变成模型接收的一批张量。接着改变读取顺序和工作进程数，最后对 RGB 图片做预处理。可以在 CPU 上完成全部步骤，无需下载数据。多进程部分需要支持启动工作进程的环境。

## 1. 最小可跑的数据管道

一个数据集就是一个类：继承 `jt.dataset.Dataset`，实现 `__getitem__` 返回第 `index` 条样本，
再告诉它一共有多少条、怎么分批。

```{code-cell} ipython3
import time

import numpy as np
import jittor as jt

jt.flags.use_cuda = 0

# 造一批假数据：2 维特征，标签由特征之和的正负决定
rng = np.random.default_rng(0)
N = 64
features = rng.normal(size=(N, 2)).astype("float32")
labels = (features.sum(axis=1) > 0).astype("float32").reshape(N, 1)


class Blobs(jt.dataset.Dataset):
    def __init__(self):
        super().__init__()            # 分批相关的属性都在这里
        self.set_attrs(total_len=N)   # 声明样本总数
        self.features = features
        self.labels = labels

    def __getitem__(self, index):
        return self.features[index], self.labels[index]
```

每行有两个坐标。坐标和为正时标签是 1，否则是 0。取一个样本会得到形状为 `(2,)` 的特征和形状为 `(1,)` 的标签。调用 `super().__init__()` 初始化分批选项，再用 `set_attrs(total_len=N)` 声明样本数。

标签保留长度为 1 的轴，合批后得到一列，适合与模型输出的单列数值逐项比较。原生合批也能处理 `jt.Var` 和 Python 整数、浮点数。若返回标量标签，合批后标签形状会变成 `(N,)`。此时和 `(N, 1)` 的预测直接相减，会广播出 `(N, N)` 个差值。先确认损失函数需要哪种形状。

## 2. 取批：`DataLoader`

```{code-cell} ipython3
dataset = Blobs()
loader = jt.dataset.DataLoader(dataset, batch_size=16)
assert loader is dataset and loader.total_len == 64 and len(loader) == 4

print("样本总数:", loader.total_len)
print("批次数  :", len(loader))

for step, (x, y) in enumerate(loader):
    assert tuple(x.shape) == (16, 2) and tuple(y.shape) == (16, 1)
    print("第 %d 批: x%s y%s" % (step, tuple(x.shape), tuple(y.shape)))
```

输出应包含四批，每批特征为 `(16, 2)`，标签为 `(16, 1)`。默认合批先按字段堆叠 NumPy 数组，再转成 `jt.Var`。

`jt.dataset.DataLoader` 调用当前数据集的 `set_attrs`，返回同一个对象。再次对原数据集设置验证批量也会改变训练批量。要保留两份配置，应创建两个实例。

以下是原生 `Dataset` 的常用属性。

| 键 | 含义 | 默认 |
| --- | --- | --- |
| `batch_size` | 每批多少条 | 16 |
| `shuffle` | 每个 epoch 打乱顺序 | `False` |
| `drop_last` | 丢掉最后不足一批的样本 | `False` |
| `num_workers` | 后台取数的进程数 | 0 |
| `total_len` | 样本总数 | `None` |
| `keep_numpy_array` | 批直接给 numpy，不转 `jt.Var` | `False` |
| `stop_grad` | 数据不参与求导 | `True` |
| `endless` | 取完不停止，反复循环 | `False` |

## 3. `len(loader)` 到底是几

这是最容易记错的一个数字。看四种组合：

```{code-cell} ipython3
ds = Blobs()
for batch_size, drop_last in [(16, False), (16, True), (10, False), (10, True)]:
    ds.set_attrs(batch_size=batch_size, drop_last=drop_last)
    print("batch_size=%-3d drop_last=%-5s -> len = %d"
          % (batch_size, drop_last, len(ds)))
```

64 条样本、每批 16 条，`len` 是 **4**——这是**批次数**，不是样本数。`drop_last=True` 会丢掉
装不满的那一批：每批 10 条时 64 条装成 6 整批 + 剩 4 条，所以 `len` 从 7 变成 6。

如果模型要求固定批量，可以丢弃尾批。统计验证指标时通常保留所有样本。

### 重写 `__len__` 会改变什么

有些从 PyTorch 迁来的数据集实现了返回样本数的 `__len__`。原生加载器就是数据集本身，所以 Python 会优先调用子类的方法。

```{code-cell} ipython3
class TorchStyleBlobs(jt.dataset.Dataset):
    def __init__(self):
        super().__init__()
        self.features = features
        self.labels = labels

    def __len__(self):
        return N                       # PyTorch 习惯：返回样本数

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


torch_style = TorchStyleBlobs().set_attrs(batch_size=16)
print("len(loader)     :", len(torch_style), "  <- 你自己定义的：样本数")
print("total_len       :", torch_style.total_len, "（还没迭代过，是 None）")

for _ in torch_style:                  # 迭代一次，Jittor 才把 total_len 推出来
    break
print("迭代后 total_len:", torch_style.total_len)
print("真正的批次数    :", torch_style.__batch_len__())
```

第一次迭代时，Jittor 会从这里的 `__len__` 推断出 `total_len=64`。进度条如果预期 64 步、实际只跑了 4 步，检查它用的是样本数还是批次数。这个例子里，在样本总数确定后，`__batch_len__()` 返回 4。

## 4. 打乱与并行取数

设置 `shuffle=True` 后，每次开始迭代都会重新生成取样顺序。下面先打印两个批次中的标签。不同样本可能有相同的标签，想精确核对顺序时，需要同时返回样本编号。

```{code-cell} ipython3
shuffled = jt.dataset.DataLoader(Blobs(), batch_size=16, shuffle=True)

def first_batch_labels(loader):
    for _, y in loader:
        return [int(v) for v in y.reshape(-1).numpy()]
    return []

epoch1 = first_batch_labels(shuffled)
epoch2 = first_batch_labels(shuffled)
print("第一轮第一批标签:", epoch1)
print("第二轮第一批标签:", epoch2)
print("两轮顺序相同?", epoch1 == epoch2)
```

关掉打乱后，用固定数据比较单进程和两个工作进程。逐批核对特征和标签，避免仅比较总数时遗漏位置错配。

```{code-cell} ipython3
serial = jt.dataset.DataLoader(Blobs(), batch_size=16, shuffle=False, num_workers=0)
parallel = jt.dataset.DataLoader(Blobs(), batch_size=16, shuffle=False, num_workers=2)

def check_batches(loader):
    sums = []
    for i, (x, y) in enumerate(loader):
        section = slice(i * 16, (i + 1) * 16)
        np.testing.assert_array_equal(x.numpy(), features[section])
        np.testing.assert_array_equal(y.numpy(), labels[section])
        sums.append(int(y.numpy().sum()))
    assert len(sums) == 4
    return sums

serial_sums = check_batches(serial)
assert check_batches(parallel) == serial_sums
print(serial_sums)
```

这两种配置读取的是确定性样本。若 `__getitem__` 包含随机裁剪等操作，不同进程下同一张图的内容可能有差异。遇到加载错误时，先设 `num_workers=0`，在当前进程单独检查出错的索引、输入和变换。多进程需要启动和通信时间，适合在确认数据正确后再尝试。原生工作进程可以跨轮次复用，`pin_memory` 选项在这条加载路径上不会启用锁页传输。

## 5. 预处理图片

使用 Pillow 生成一张 RGB 图片。先缩放，再转换数值范围，最后逐通道标准化。

```{code-cell} ipython3
from PIL import Image
from jittor import transform

# 32x32 的彩色图，在内存里造，不读文件
picture = Image.fromarray((rng.random((32, 32, 3)) * 255).astype("uint8"))

preprocess = transform.Compose([
    transform.Resize((16, 16)),          # 几何变换吃 PIL 图
    transform.ToTensor(),                # 转成 CHW float32、值域 [0, 1]
    transform.ImageNormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

sample = preprocess(picture)
assert sample.shape == (3, 16, 16) and sample.dtype == np.float32
assert -1 <= sample.min() <= sample.max() <= 1
print("类型:", type(sample).__name__)     # 注意：numpy，不是 jt.Var
print("形状:", sample.shape)              # CHW，不是 HWC
print("范围: %.3f .. %.3f" % (sample.min(), sample.max()))
```

对于这里的 8 位 PIL RGB 图片，`ToTensor()` 生成形状为 `(3, 16, 16)` 的 FP32 NumPy 数组，像素范围为 `[0, 1]`。每个通道减 0.5 再除以 0.5，就得到 `[-1, 1]` 范围内的数值。具体极值取决于缩放后的像素。

如果直接传入三维 NumPy 数组，`ToTensor()` 保留原来的轴顺序。对通道在最后的数组，应先把通道轴移到第一维，或先构造 PIL 图片。

### 在读取样本时预处理

把变换放进 `__getitem__`。加载器合批时会增加批次轴，这里四张图得到 `(4, 3, 16, 16)` 的特征张量和 `(4, 1)` 的标签张量。

```{code-cell} ipython3
N_IMG = 8
pictures = [Image.fromarray((rng.random((32, 32, 3)) * 255).astype("uint8"))
            for _ in range(N_IMG)]


class ImageBlobs(jt.dataset.Dataset):
    def __init__(self):
        super().__init__()
        self.set_attrs(total_len=N_IMG)
        self.pictures = pictures
        self.labels = labels[:N_IMG]
        self.preprocess = transform.Compose([
            transform.Resize((16, 16)),
            transform.ToTensor(),
            transform.ImageNormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __getitem__(self, index):
        return self.preprocess(self.pictures[index]), self.labels[index]


image_loader = jt.dataset.DataLoader(ImageBlobs(), batch_size=4)
for x, y in image_loader:
    assert tuple(x.shape) == (4, 3, 16, 16) and tuple(y.shape) == (4, 1)
    print("一批图像:", tuple(x.shape), x.dtype, " 标签:", tuple(y.shape))
```

## 6. 取数也会是瓶颈

每条样本增加短暂等待，模拟文件读取延迟。先检查两种配置得到的结果，再考虑实际训练中是否值得增加工作进程。

```{code-cell} ipython3
class SlowBlobs(jt.dataset.Dataset):
    def __init__(self, delay):
        super().__init__()
        self.set_attrs(total_len=N)
        self.delay = delay

    def __getitem__(self, index):
        time.sleep(self.delay)         # 模拟读盘 / 解码
        return features[index], labels[index]


def one_epoch(loader):
    return [int(y.reshape(-1).sum()) for _, y in loader]


serial = jt.dataset.DataLoader(SlowBlobs(0.02), batch_size=8, num_workers=0)
parallel = jt.dataset.DataLoader(SlowBlobs(0.02), batch_size=8, num_workers=2)

expected = one_epoch(serial)
assert len(expected) == 8 and one_epoch(parallel) == expected
print(expected)
```

### 如何测量加载速度

记录第一次迭代的启动时间，再跨多个完整轮次统计处理的样本数，用总样本数除以总耗时。预取可以在计时开始前准备好一批数据，最快的一批不能代表持续吞吐量。保持样本、批量和变换相同，把模拟延迟改为零再测一遍，可以估计有多少等待能与其他操作重叠。最终仍要观察实际训练每秒处理的样本数。

**练习**　把图片批量改为 3，预测每批的形状。再让数据集额外返回样本编号，打开打乱并保留最后一批，检查一轮是否恰好覆盖 8 张图片。

接下来可以[从分类目录加载图片](image_classification.md)，或学习[给变长序列补位并检查梯度](variable_length_batches.md)。
