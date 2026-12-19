# jittor.dataset.Dataset.set_epoch

`jittor.dataset.Dataset.set_epoch(epoch)`

<!-- implementation -->

在每轮遍历前设置轮次编号，用数据集的 `seed` 和该编号重新初始化打乱索引的随机数生成器。恢复训练时，给定相同的种子、轮次、样本数和批次配置，可重放这一轮的取样索引。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `epoch` | int 或 np.integer | 必填 | 非负轮次编号，可从 `0` 开始。负数引发 `ValueError`，布尔值、浮点数和其他非整数引发 `TypeError`。 |

## 返回值与副作用

返回原数据集。方法先重置工作进程，将 `epoch_id` 设为 `int(epoch)`，再用 `np.random.SeedSequence([seed, epoch_id])` 创建新的打乱生成器。下次启动工作进程时，进程种子还会考虑分布式进程编号和工作进程编号。

## 复现取样顺序

- 使用 `shuffle=True` 并保留 `sampler=None`。配置了采样器后由它决定索引，此方法不会调用采样器的同名方法。分布式运行时所有进程应使用相同的种子和轮次，以便从同一份全局索引表中分配样本。
- 普通有限遍历不会自动增加 `epoch_id`。直接再次遍历会继续使用已经前进的随机数生成器。要从头重放，请在新一轮开始前再次调用 `set_epoch`。单进程 `endless=True` 在一次迭代中复用索引表。
- 若需按顺序比较每一批，请用 `num_workers=0`。多个工作进程可能按不同顺序交付批次。此方法也不重置主进程中随机变换使用的全局随机数状态。

## 示例

按轮次读取全部样本编号。中间读取另一轮后，再次指定第 4 轮即可重放该轮顺序。

```python
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class SampleIDs(Dataset):
    def __getitem__(self, i):
        return i

ds = SampleIDs(batch_size=3, shuffle=True, seed=7, num_workers=0)
ds.set_attrs(total_len=8)

def order(epoch):
    assert ds.set_epoch(epoch) is ds
    batches = list(ds)
    assert batches[0].sync().location() == "cpu"
    return [i for batch in batches for i in batch.tolist()]

original = order(4)
assert sorted(original) == list(range(8))
assert sorted(order(5)) == list(range(8))
assert order(4) == original and ds.epoch_id == 4
```
