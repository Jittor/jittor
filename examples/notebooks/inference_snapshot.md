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

# 保存推理快照，恢复后核对预测

验证集分数创下新高时，怎么把那一刻的模型留下来？我们用一个只有两个输入的回归器，先保存状态，再故意修改权重，最后创建一个全新模型，检查它能否复现原先的预测。整个练习在 CPU 上完成，使用临时目录，无需下载模型。

本课关注推理。若需要从同一次参数更新继续训练，还要恢复优化器、学习率进度等状态，参见[检查点与断点续训](checkpointing.md)。

## 先区分三类状态

假设训练集两个特征的均值是 1 和 2。模型先减去这两个数，再做线性变换。均值不需要优化，却会影响推理结果。我们还想知道这个模型被调用了几次，但重新启动时这个计数可以从零开始。

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0

class CenteredRegressor(jt.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(2, 1)
        self.dropout = nn.Dropout(p=1.0)
        self.register_buffer("center", jt.zeros(2).stop_grad())
        self.register_buffer("calls", jt.zeros(1, dtype="int32"), persistent=False)

    def execute(self, x):
        self.calls.assign(self.calls + 1)
        return self.head(self.dropout(x - self.center))

model = CenteredRegressor()
model.center.assign(jt.array([1., 2.]))
model.head.weight.assign(jt.array([[2., -1.]]))
model.head.bias.assign(jt.array([0.5]))
x = jt.array([[3., 2.], [1., 1.]])
```

这里给线性层手工设置权重和偏置，使输出能用纸笔核对。随机丢弃概率设为 1，目的是让训练模式和评估模式的差别一眼可见。正常训练需要保留有效特征，请勿照搬这个概率。

## 列出优化器和存档分别能看到什么

```{code-cell} ipython3
parameters = dict(model.named_parameters())
buffers = dict(model.named_buffers())
assert set(parameters) == {"head.weight", "head.bias"}
assert set(buffers) == {"center", "calls"}
assert set(model.state_dict()) == {"center", "head.weight", "head.bias"}
print(sorted(parameters), sorted(buffers), sorted(model.state_dict()))
```

| 名称 | 用途 | `parameters()` | `state_dict()` |
|---|---|---|---|
| `head.weight`, `head.bias` | 可学习的参数 | 包含 | 包含 |
| `center` | 持久缓冲区，保存预处理均值 | 不包含 | 包含 |
| `calls` | 非持久缓冲区，统计本次运行的调用次数 | 不包含 | 不包含 |

`named_parameters()` 和 `named_buffers()` 能帮你定位每一项。`head.weight` 中的点号把子模块名和参数名分开。给张量调用 `stop_grad()` 只控制求导。如果希望某个张量成为缓冲区，请用 `register_buffer` 明确登记。

## 确定要复现的是哪次输出

训练模式下，所有特征都被丢弃，输出只剩偏置 0.5。评估模式下，第一条样本减去均值后是 `[2, 0]`，因此输出为 `2 × 2 − 0 + 0.5 = 4.5`。第二条样本变成 `[0, -1]`，输出为 1.5。

```{code-cell} ipython3
model.train()
training = model(x).numpy()
model.eval()
with jt.no_grad():
    reference = model(x).numpy()
np.testing.assert_allclose(training, [[0.5], [0.5]])
np.testing.assert_allclose(reference, [[4.5], [1.5]])
assert not model.dropout.training and model.calls.item() == 2
print(training.ravel(), reference.ravel())
```

`eval()` 切换层的行为，`no_grad()` 关闭当前计算的梯度记录。恢复模型时要重新选择运行模式。两次调用后，计数器应为 2。

## 验证保存的数值不会跟着训练变化

先保留默认状态字典，再导出 NumPy 数组。用 `assign` 把偏置加大 10，模拟保存后发生的一次参数更新。先预测哪份字典里仍能读到 0.5。

```{code-cell} ipython3
current = model.state_dict()
snapshot = model.state_dict(to="numpy")
assert current["head.bias"] is model.head.bias
model.head.bias.assign(jt.array([10.5]))
assert current["head.bias"].item() == 10.5
assert snapshot["head.bias"].item() == 0.5
with jt.no_grad():
    changed = model(x).numpy()
np.testing.assert_allclose(changed, reference + 10)
print(current["head.bias"].item(), snapshot["head.bias"].item())
```

默认字典里的偏置与模型持有的是同一个张量，读数已经是 10.5。导出的数组仍然是 0.5。对于要保留的最佳模型，可以在分数改善时生成独立快照。导出到主机有同步和复制成本，无需在每个训练步骤执行。

## 加载之前检查键名、形状和类型

原生 `load_state_dict` 允许只加载部分状态。若只恢复线性层，新的模型仍使用零均值。这样的模型可以执行，但给出的预测与原来不同。本课要求完整恢复，因此先检查全部状态，再进行写入。

```{code-cell} ipython3
def load_exact(model, arrays):
    expected = model.state_dict(to="numpy")
    missing = set(expected) - set(arrays)
    extra = set(arrays) - set(expected)
    if missing or extra:
        raise ValueError(f"Missing: {sorted(missing)}, unexpected: {sorted(extra)}")
    for key, template in expected.items():
        actual = arrays[key]
        if actual.shape != template.shape or actual.dtype != template.dtype:
            raise ValueError(f"{key}: expected {template.shape}, {template.dtype}")
    model.load_state_dict(arrays)

restored = CenteredRegressor()
incomplete = {k: v for k, v in snapshot.items() if k != "center"}
try:
    load_exact(restored, incomplete)
except ValueError as error:
    assert "center" in str(error)
    print(error)
else:
    raise AssertionError("An incomplete snapshot was accepted")
```

这一次应打印缺少 `center` 的提示。`load_exact` 是本课定义的检查函数，只用于普通数值数组。它会检查模型当前的结构，不能自动判断预处理的特征顺序是否改变。保存实际模型时应同时记录特征名称、顺序和训练时的预处理方式。

## 从磁盘读回快照，比较同一批输入

用 NumPy 的 `npz` 文件把每个名称对应的数组存起来。这里的模型结构由 Python 类定义，文件只保存数组。换成自己的数据时，把临时路径替换成需要长期保留的路径。

```{code-cell} ipython3
with TemporaryDirectory() as folder:
    path = Path(folder) / "regressor.npz"
    np.savez(path, **snapshot)
    with np.load(path, allow_pickle=False) as archive:
        load_exact(restored, dict(archive))

assert restored.calls.item() == 0
restored.eval()
with jt.no_grad():
    prediction = restored(x).numpy()
np.testing.assert_allclose(prediction, reference, atol=1e-6)
assert restored.calls.item() == 1
print(prediction.ravel(), restored.calls.item())
```

最后应看到预测 `[4.5, 1.5]` 和计数 1。恢复了旧模型的预测，计数则从新模型的第一次调用开始。部署前也可以固定一小批样本，比较保存前和加载后的输出，这样还能发现忘记切换评估模式、遗漏预处理等问题。
