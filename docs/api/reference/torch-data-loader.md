# torch.utils.data.DataLoader

`class torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None, num_workers=0, collate_fn=None, pin_memory=False, drop_last=False, timeout=0, worker_init_fn=None, multiprocessing_context=None, generator=None, *, prefetch_factor=None, persistent_workers=False, pin_memory_device="", in_order=True)`

<!-- implementation -->

从数据集逐条取样或按批读取。对可索引的数据集，采样器决定读取顺序，合批函数决定一批数据的结构。加载器单独保存这些设置，原始数据集可以在训练和评估时使用不同的批大小。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dataset` | 可索引数据集或可迭代数据集 | 必填 | 例如 [`Dataset`](torch-dataset.md) 子类、[`TensorDataset`](torch-tensor-dataset.md) 或 `IterableDataset`。默认索引采样需要知道样本总数。 |
| `batch_size` | int 或 None | `1` | 每批的样本数，取正整数。`None` 关闭自动合批，每次返回一条样本。 |
| `shuffle` | bool 或 None | `None` | 默认顺序访问索引。设为 `True` 时每次遍历重新打乱索引。 |
| `sampler` | 索引的可迭代对象或 None | `None` | 逐个指定样本索引，可改变顺序、重复或跳过样本。不可同时设置 `shuffle=True`。 |
| `batch_sampler` | 索引组的可迭代对象或 None | `None` | 每次给出一整批索引，例如 `[[2, 0], [1]]`。此时请将 `batch_size`、`shuffle`、`sampler` 和 `drop_last` 保持为默认值。 |
| `num_workers` | int | `0` | `0` 在当前线程取样和合批。正整数请求后台加载，实际执行方式受数据和平台限制。 |
| `collate_fn` | 可调用对象或 None | `None` | 自动合批时接收样本列表，默认用 [`default_collate`](torch-default-collate.md)。关闭自动合批时接收单条样本，默认用 `default_convert` 递归将 NumPy 数值数组和标量转为张量。 |
| `pin_memory` | bool | `False` | 当前仅保存此设置，加载器不会据此将数据复制到页锁定内存。 |
| `drop_last` | bool | `False` | 设为 `True` 时丢弃不足一批的尾部样本。与 `batch_size=None` 互斥。 |
| `timeout` | int 或 float | `0` | 等待后台批次的超时秒数。`0` 不设置批次超时，串行路径不使用该选项。 |
| `worker_init_fn` | 可调用对象或 None | `None` | 初始化工作单元时调用 `worker_init_fn(worker_id)`，编号从零开始。`num_workers=0` 时不调用。 |
| `multiprocessing_context` | 字符串、上下文对象或 None | `None` | 指定进程启动方式或上下文时，`num_workers` 必须大于零。 |
| `generator` | torch.Generator 或 None | `None` | 指定后用于生成工作单元的基础种子并控制内置随机采样器。 |
| `prefetch_factor` | int 或 None | `None` | 启用后台预取时，每个工作单元预取的批次数，`num_workers` 为正时默认为 `2`，为零时不得指定。 |
| `persistent_workers` | bool | `False` | 请求跨轮复用工作进程。是否可复用取决于实际加载方式及前一轮是否完整读完。 |
| `pin_memory_device` | 字符串 | `""` | 已弃用。指定非空值并启用 `pin_memory` 时，开始迭代会发出警告。 |
| `in_order` | bool | `True` | 设为 `False` 时允许工作进程按完成顺序返回批次。 |

## 返回值与批次数

返回独立的可迭代加载器。原生 [`jittor.dataset.DataLoader`](data-loader.md) 则调用 [`dataset.set_attrs`](dataset.md) 修改并返回原数据集。

- 默认合批时，形状为 `(D,)` 的样本张量组成 `(B, D)`。默认的 `batch_size=1` 仍会增加批次维度，`batch_size=None` 保留 `(D,)`。
- 对可索引数据集，读取部分批次后，`len(iter(loader))` 仍为总批次数。若采样器提供 `M` 个索引、每批 `b` 条，保留尾批时 `len(loader)` 为 `(M + b - 1) // b`，丢弃尾批时为 `M // b`。关闭自动合批后长度为 `M`。
- 传入 `batch_sampler` 时，`loader.batch_size` 显示为 `None`，仍会自动合批，批次数等于 `len(batch_sampler)`。若对应的采样器或数据流没有长度，仍可迭代，但调用 `len(loader)` 可能引发 `TypeError`。
- 上表中互斥的采样和合批设置会在构造时引发 `ValueError`。普通 `IterableDataset` 按迭代顺序提供数据，不接受 `shuffle=True`、`sampler` 或 `batch_sampler`。若多个工作单元各自读取同一个流，请在数据集内按 `torch.utils.data.get_worker_info()` 分片，避免重复读取。

## 后台加载限制

`num_workers>0` 不保证启动指定数量的独立进程。符合平台和序列化条件时，默认上下文或 `"spawn"` 可使用独立的 CPU 进程。通过进程传输的张量需位于 CPU、存储连续且不要求梯度。线程或串行回退路径每次读取一批，分别保存各工作单元的 Python、NumPy 和 Torch CPU 随机状态。调试自定义取样、合批或梯度行为时可先设 `num_workers=0`。

## 示例：检查尾批和未合批的样本

同一份数据先按每批两条读取，再逐条读取。第一种方式下，最后一个张量仍保留长度为一的批次轴。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader

records = [3, 5, 8]
loader = DataLoader(records, batch_size=2, num_workers=0)
batches = list(loader)
assert len(loader) == 2
assert all(b.sync().location() == "cpu" for b in batches)
assert tuple(batches[-1].shape) == (1,)
values = [b.tolist() for b in batches]
assert values == [[3, 5], [8]]
single = DataLoader(records, batch_size=None, num_workers=0)
assert list(single) == [3, 5, 8]
print(values)
```

```text
[[3, 5], [8]]
```
