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

# 用 Torch 接口拆分和合并注意力头

两个张量的形状都是 `(2, 2, 3, 2)`，第一个注意力头收到的数值却不一样。问题出在哪里？这一课用连续的整数表示特征，逐步追踪它们在 `view`、`transpose` 和 `reshape` 之后的位置。最后把多个头的计算结果还原成原来的序列。

使用 Jittor 的 Torch 兼容接口，在新进程或新内核中从第一格开始执行。环境准备见[用 PyTorch API 写 Jittor](torch_compat.md)。所有步骤均可在 CPU 上完成。

## 让每个元素都有一个容易追踪的编号

输入有两条序列，每条三个时间步，每步四个特征。记批量大小为 B、时间步数为 T、头数为 H、每个头的宽度为 D。输入最后一维为 `H × D = 4`。

```{code-cell} ipython3
import numpy as np
from jittor.compat.shim import activate

activate()
import torch

batch, steps, heads, width = 2, 3, 2, 2
x = torch.arange(24, dtype=torch.float32, device="cpu").reshape(batch, steps, heads * width)
assert x.sync().location() == "cpu"
print(x[0].tolist())
```

只看第一条序列。时间步 0 的特征是 0 到 3，时间步 1 是 4 到 7，时间步 2 是 8 到 11。每一步的前两个数都应该交给头 0。

## 先拆特征轴

`view` 将最后一维拆成头数和头宽，得到 `(B, T, H, D)`。这个例子里新旧张量的第一个元素位于同一地址，拆分不会复制数据。

```{code-cell} ipython3
split = x.view(batch, steps, heads, width)
assert tuple(split.shape) == (2, 3, 2, 2)
assert split.data_ptr() == x.data_ptr()
np.testing.assert_array_equal(split[0, 1].numpy(), [[4, 5], [6, 7]])
print(tuple(split.stride()))
```

步长为 `(12, 4, 2, 1)`。沿时间轴前进一步，存储位置增加四个元素。沿头轴前进一步，只增加两个元素。步长以元素为单位。

## 交换轴和直接重塑的结果有什么差别？

要让同一个头看到所有时间步，把时间轴和头轴对调，得到 `(B, H, T, D)`。同时构造一个直接重塑的对照。先看形状，再检查头 0 的三个时间步。

```{code-cell} ipython3
by_head = split.transpose(1, 2)
wrong = x.reshape(batch, heads, steps, width)
assert tuple(by_head.shape) == tuple(wrong.shape) == (2, 2, 3, 2)
assert by_head.data_ptr() == x.data_ptr()
assert not by_head.is_contiguous()
np.testing.assert_array_equal(by_head[0, 0].numpy(), [[0, 1], [4, 5], [8, 9]])
np.testing.assert_array_equal(wrong[0, 0].numpy(), [[0, 1], [2, 3], [4, 5]])
print(by_head[0, 0].tolist(), wrong[0, 0].tolist())
print(tuple(by_head.stride()))
```

正确结果是 `[[0, 1], [4, 5], [8, 9]]`。直接重塑得到 `[[0, 1], [2, 3], [4, 5]]`，把第一个时间步里属于头 1 的数据也拿来了。两种结果都能通过形状检查。迁移复杂模型时，最好同时检查一个已知位置的值。

## 把批次和头合并成一个轴

有些计算希望输入是 `(B × H, T, D)`。交换轴后的步长为 `(12, 2, 4, 1)`。从同一个样本的头 0 到头 1，首元素偏移增加 2。从第一个样本的头 1 到下一个样本的头 0，偏移增加 10。合并后的第一维无法用一个固定步长表示这两种移动。

```{code-cell} ipython3
try:
    by_head.view(batch * heads, steps, width)
except RuntimeError as error:
    assert "stride" in str(error)
else:
    raise AssertionError("Expected incompatible strides")

packed = by_head.contiguous()
rows = packed.view(batch * heads, steps, width)
automatic = by_head.reshape(batch * heads, steps, width)
assert packed.is_contiguous()
assert packed.data_ptr() != by_head.data_ptr()
assert rows.data_ptr() == packed.data_ptr()
np.testing.assert_array_equal(rows.numpy(), automatic.numpy())
print(tuple(rows.shape), tuple(packed.stride()))
```

第一种写法用 `view` 检查是否可以共享存储，这里预期抛出步长不兼容的异常。第二种写法先用 `contiguous` 按当前逻辑顺序排好数据，再用 `view` 合并。第三种直接用 `reshape`，允许它在需要时复制。若只需要交换轴，不必提前把每个中间结果都转为连续存储。

## 把各个头的结果合回去

用每个元素加 1 模拟对各个头分别处理。先把批次和头重新拆开，再把时间轴移回第 1 维，最后合并头数和头宽。正确的结果应该等于原始输入逐项加 1。

```{code-cell} ipython3
adjusted = rows + 1
out = adjusted.view(batch, heads, steps, width).transpose(1, 2)
merged = out.reshape(batch, steps, heads * width)
np.testing.assert_array_equal(merged.numpy(), x.numpy() + 1)
print(merged[0, 1].tolist())
```

第一条序列第二个时间步的结果应为 `[5, 6, 7, 8]`。整体校验还保证了第二条序列的内容没有混进第一条。

## 需要独立修改时显式复制

最后用一个更小的例子检查存储关系。通过 `view` 修改第 2 行第 1 列的值，原张量对应位置也会改变。修改之前用 `clone` 保存的独立副本则保留原值。

```{code-cell} ipython3
base = torch.arange(6, dtype=torch.float32, device="cpu")
view = base.view(2, 3)
copy = view.clone()
view[1, 0] = -9
assert base.tolist() == [0., 1., 2., -9., 4., 5.]
assert copy[1, 0].item() == 3
print(base.tolist(), copy.tolist())
```

**如何选择**　需要交换轴时选 `transpose` 或 `permute`。必须共享同一块存储时用 `view`，允许复制时用 `reshape`。需要独立存储时用 `clone`。输入已经满足连续性要求时，`contiguous` 可以直接返回原对象。继续阅读[从零实现 Transformer](transformer.md)，观察注意力计算前后这些操作分别在哪里出现。
