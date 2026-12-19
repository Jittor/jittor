# jittor.dataset.Dataset

`class jittor.dataset.Dataset(batch_size=16, shuffle=False, drop_last=False, num_workers=0, buffer_size=512*1024*1024, stop_grad=True, keep_numpy_array=False, endless=False, collate_fn=None, worker_init_fn=None, pin_memory=False, persistent_workers=_PERSISTENT_WORKERS_UNSET, seed=1)`

<!-- implementation -->

定义一次怎样读取一条样本，然后直接按批次遍历数据。子类在构造时调用 `super().__init__()`，设置样本总数 `total_len`，并实现 `__getitem__(self, index)`。例如五条样本按每批两条读取，`ds[3]` 取第四条样本，`for batch in ds` 则依次取到三批数据。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `batch_size` | int | `16` | 每批的样本数，取正整数。分布式运行时表示所有进程合计的目标批量。 |
| `shuffle` | bool | `False` | 默认按索引顺序取样。设为 `True` 时用数据集自己的随机数生成器打乱索引。配置 `sampler` 后以采样器为准。 |
| `drop_last` | bool | `False` | 默认保留不足一批的尾部样本。设为 `True` 时丢弃这一批，样本总数小于批量时会得到零批。 |
| `num_workers` | int | `0` | `0` 表示在当前进程加载。正整数指定加载数据的子进程数，每个进程负责整批样本。 |
| `buffer_size` | int | `512*1024*1024` | 每个工作进程的传输缓冲区字节数，默认 512 MiB。需容纳序列化后的批次，多个进程分别占用缓冲空间。 |
| `stop_grad` | bool | `True` | 将 NumPy 数组转成张量时默认调用 `stop_grad()`。若要对浮点输入求导，可设为 `False`。已是 `jt.Var` 的数据通过 `to_jittor` 时保持原有状态。 |
| `keep_numpy_array` | bool | `False` | 设为 `True` 时跳过最后的张量转换，保留合批函数的结果。仍然会执行合批。 |
| `endless` | bool | `False` | 默认每次遍历一轮。设为 `True` 后会连续迭代，请在训练循环中设置停止条件，确保每轮至少有一批。 |
| `collate_fn` | callable 或 None | `None` | 用 `collate_fn(samples)` 代替默认合批逻辑。输入是一批原始样本组成的列表，返回值随后交给 `to_jittor`。可在这里补齐变长序列。 |
| `worker_init_fn` | callable 或 None | `None` | 工作进程设置好随机种子后调用 `worker_init_fn(worker_id)`。每个新进程执行一次，单进程加载时不调用。 |
| `pin_memory` | bool | `False` | 兼容参数。当前加载器使用普通主机内存，传 `True` 会报告该选项被忽略。 |
| `persistent_workers` | bool 或省略 | `_PERSISTENT_WORKERS_UNSET` | 签名中的内部标记表示省略。默认复用工作进程，实际属性为 `True`。显式传 `False` 会报告选项被忽略，仍然复用进程。 |
| `seed` | int | `1` | 用于初始化打乱索引的生成器，也用于派生工作进程的种子。为复现顺序，请使用相同的非负种子和轮次编号。 |

## 返回值与批次形状

构造返回数据集实例。`ds[i]` 调用子类的取样方法。遍历时先取出一组样本，再按字段合批，最后转换数组。设本批实际有 `B` 条样本，默认行为如下。

| 一条样本中的字段 | 合批并转换后的结果 |
|---|---|
| 形状为 `(C, H, W)` 的 NumPy 数组或 `jt.Var` | 沿新轴堆叠成 `(B, C, H, W)`，各样本形状必须一致 |
| 普通 Python 整数标签，值在有符号 32 位范围内 | 形状 `(B,)` 的 `int32` 张量 |
| Python 浮点数 | 形状 `(B,)` 的 `float32` 张量 |
| 字典 | 保留键，逐字段递归合批 |
| 元组或列表 | 按位置分别合批，默认转换后得到字段列表，可用 `for x, y in ds` 解包 |

若单条特征是 `[1, 2]` 这样的 Python 列表，合批时会把两个位置当成独立字段。想要 `(B, 2)` 矩阵，请在 `__getitem__` 中返回形状 `(2,)` 的 NumPy 数组。变长列表会按最短一项截断，变长数组无法直接堆叠，应先用 `collate_fn` 补齐。

## 属性与方法

- `ds.set_attrs(total_len=N, batch_size=b, ...)` 修改已有属性，重置工作进程并返回 `ds`。`total_len` 放在这里设置，构造函数不接受这个参数。原生 `jittor.dataset.DataLoader(ds, batch_size=b)` 也会直接修改并返回同一个实例。
- `ds.total_len` 是样本总数。基类 `len(ds)` 是按该总数计算的批次数，保留尾批时为 `(N + b - 1) // b`，丢弃尾批时为 `N // b`。`ds.sampler` 可提供单个索引的序列。若采样数量改变，开始迭代后用 `ds.batch_len` 查看实际批次数。
- `ds.set_epoch(epoch)` 接收非负整数，重置工作进程并按 `seed` 和 `epoch` 重新设置打乱顺序，返回 `ds`。对顺序敏感时用 `num_workers=0`，在每轮开始前显式调用此方法。单进程 `endless=True` 会在同一次迭代中重复使用索引表。
- `ds.collate_batch(samples)` 合并样本。`ds.to_jittor(batch)` 递归转换其中的数组。`ds.display_worker_status()` 显示活跃工作进程的耗时和缓冲情况。`ds.reset()` 释放工作进程，下次迭代时按需重建。

## 示例

每条样本含两个特征和一个类别标签。先检查单条数据，再检查默认尾批的内容，最后打开 `drop_last`。

```python
import numpy as np
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class Points(Dataset):
    def __init__(self):
        super().__init__(batch_size=2)
        self.set_attrs(total_len=5)

    def __getitem__(self, i):
        return np.array([i, i * i], dtype=np.float32), i % 2

points = Points()
assert points[3][0].tolist() == [3.0, 9.0]
assert points.total_len == 5 and len(points) == 3
sizes = []
for features, labels in points:
    assert features.sync().location() == "cpu"
    assert features.is_stop_grad()
    assert list(features.shape) == [labels.shape[0], 2]
    sizes.append(labels.shape[0])
assert sizes == [2, 2, 1]
assert features.tolist() == [[4.0, 16.0]]
assert labels.tolist() == [0]
points.set_attrs(drop_last=True)
assert len(points) == 2
print(sizes, len(points))
```

程序打印 `[2, 2, 1] 2`。前面的列表是三批各自的样本数，最后的数字是丢弃尾批后的批次数。

## 常见问题

**为什么关掉打乱后，仍然偶尔看到批次换序？** 多进程加载按批次完成顺序交付。固定种子控制采样索引，进程完成的先后仍可能变化。逐条核对预测和样本时使用 `num_workers=0`，或把样本编号一同返回。

**分布式运行时为什么出现重复样本？** 全局批量必须至少等于进程数 `W`。每个进程取 `ceil(batch_size / W)` 个样本，不足时用这一全局批次的最后一个样本补齐。评估时保留样本编号以排除补齐项。即使丢弃尾批，全局批量不能被 `W` 整除时，完整批次也可能被补齐。参阅[分布式接口](../distributed.md)。
