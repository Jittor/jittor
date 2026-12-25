# torch.Tensor.argmax

`torch.Tensor.argmax(input, dim=None, keepdim=False, keepdims=None, axis=None)`

<!-- implementation -->

返回分数最高的位置，例如从分类分数中取出预测类别编号。方法 `x.argmax(dim=d)` 与 [`torch.argmax(x, dim=d)`](torch-argmax.md) 使用同一实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 由调用方法的张量 `x` 自动传入。通过类调用 `torch.Tensor.argmax(x)` 时显式传入。 |
| `dim` | int 或 None | `None` | 默认先展平所有元素。指定单个轴时，返回沿该轴的局部位置。负数从末轴算起。 |
| `keepdim` | bool | `False` | 保留被归约的轴，长度改为 1。省略 `dim` 时，非标量输入的每一轴都保留为 1。 |
| `keepdims` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdim`。 |
| `axis` | int 或 None | `None` | 非 `None` 时覆盖 `dim`。 |

## 返回值与形状

返回 `torch.int64` 索引张量，编号从零开始。原生 [`jittor.argmax`](argmax.md) 返回 `(indices, values)`，此方法只给出索引。若要同时得到最大值，请用 [`x.max(dim=d)`](torch-tensor-max.md)，解包顺序为 `(values, indices)`。当前不支持 `out`。

形状为 `(R, C)` 时，`dim=0` 得到每列的行号，形状为 `(C,)`。`dim=1` 得到每行的列号，形状为 `(R,)`。全局归约得到一个展平索引 i，可用 `divmod(i, C)` 还原行列号。标量输入选择轴 0 或 -1 时得到标量索引 0。

CPU 上若有多个相同的有限最大值，返回首次出现的位置。轴越界或被选轴为空时引发 `IndexError`。

## 示例：保留轴以便取回分数

每行一个样本，类别编号保留为单列。用这些编号交给 [`gather`](torch-gather.md) 得到对应得分。

```python
from jittor.compat.shim import activate
activate()
import torch

scores = torch.tensor([[1., 2., 7.], [5., 3., 4.]], device="cpu")
labels = scores.argmax(dim=-1, keepdim=True)
assert labels.sync().location() == "cpu" and labels.dtype == torch.int64
assert tuple(labels.shape) == (2, 1) and labels.tolist() == [[2], [0]]
selected = torch.gather(scores, 1, labels)
assert selected.tolist() == [[7.], [5.]]
print(labels.tolist(), selected.tolist())
```

```text
[[2], [0]] [[7.0], [5.0]]
```
