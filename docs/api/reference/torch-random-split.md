# torch.utils.data.random_split

`torch.utils.data.random_split(dataset, lengths, generator=None)`

<!-- implementation -->

将数据集的全部位置随机排列一次，按指定长度依次切分。各部分的索引互不重叠。函数只使用位置，不读取标签，也不会按类别分层或按用户分组。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dataset` | 有长度的可索引数据集或序列 | 必填 | `len(dataset)` 应为样本总数 `N`。原生 [`jittor.dataset.Dataset`](dataset.md) 的基类长度表示批次数，直接传入可能只切分前面一部分样本。 |
| `lengths` | 整数序列或比例序列 | 必填 | 指定每部分的样本数，总和应为 `N`。也可传入范围为 `[0, 1]` 且总和为 `1` 的比例。 |
| `generator` | torch.Generator 或 None | `None` | 传给 `torch.randperm` 生成随机排列。省略时使用默认随机状态，可在调用前设置 `torch.manual_seed`。 |

## 返回值与取整

返回由 [`Subset`](torch-subset.md) 对象组成的列表，顺序与 `lengths` 一致。每个子集的 `.dataset` 指向同一个数据源，`.indices` 保存它分到的原始位置。若要跨运行复用完全相同的划分，可保存这几份索引并用 `Subset` 重建。

1. 对非空序列，若总和 `s` 满足 `math.isclose(s, 1)` 且 `s <= 1`，按比例处理。因此 `[1]` 表示全部样本。每部分先取 `floor(N * fraction)`，剩余样本从第一部分起依次循环分配，每次加一。最终长度为零的部分会触发警告。
2. 其他情况按样本数处理。总和不等于 `N` 时引发 `ValueError`。即使总和正确，浮点计数如 `[7.0, 3.0]` 也会引发 `TypeError`。兼容层明确拒绝负整数长度，引发 `ValueError`。

## 示例：复现带余数的划分

十条记录按 `[0.33, 0.33, 0.34]` 划分，向下取整得到 `[3, 3, 3]`，余下的一条分给第一部分。使用两个同种子的新生成器核对索引。连续使用同一个生成器会推进它的状态。

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import random_split

records = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], device="cpu")
assert records.sync().location() == "cpu"
fractions = [0.33, 0.33, 0.34]
parts = random_split(records, fractions, generator=torch.Generator().manual_seed(7))
again = random_split(records, fractions, generator=torch.Generator().manual_seed(7))
assert [p.indices for p in parts] == [p.indices for p in again]
assert sorted(i for p in parts for i in p.indices) == list(range(10))
sizes = [len(p) for p in parts]
assert sizes == [4, 3, 3]
print(sizes)
```

```text
[4, 3, 3]
```
