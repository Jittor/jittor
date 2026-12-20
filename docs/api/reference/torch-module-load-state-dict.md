# torch.nn.Module.load_state_dict

`torch.nn.Module.load_state_dict(state_dict, strict=True, assign=False)`

<!-- implementation -->

把检查点中的参数和持久缓冲区加载到现有模块。通常先按相同结构创建模型，再传入 [`state_dict`](torch-module-state-dict.md) 导出的映射。若只迁移部分层，可放宽键名检查并核对返回的差异。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `state_dict` | 名称到张量的映射 | 必填 | 键是相对当前模块的完整路径，例如 `head.weight`。加载子模块时使用该子模块自己的路径。 |
| `strict` | bool | `True` | 默认缺少键或出现多余键会引发 `RuntimeError`。设为 `False` 时只加载匹配的条目，并返回差异。 |
| `assign` | bool | `False` | 默认将数值复制到现有张量，普通参数和缓冲区保留目标类型及设备。设为 `True` 时可将检查点张量重新绑定到模块属性，参数对象可能改变。 |

## 返回值与错误

成功时返回具名元组 `(missing_keys, unexpected_keys)`。前者列出模型需要但映射中缺少的键，后者列出映射提供但模型没有的键。完全匹配时两者均为空列表。兼容层的常规检查会容许缺失的 `num_batches_tracked` 计数器。

- 即使设置 `strict=False`，同名张量的形状不一致仍会引发 `RuntimeError`。替换分类头时，先移除尺寸变化的权重与偏置条目，再检查返回值。
- 普通参数沿用目标模块的 `requires_grad`。使用 `assign=True` 时，建议在加载后创建优化器，以免它仍持有旧参数。
- 加载不会切换训练模式。推理前可调用 [`eval`](torch-module-eval.md)。

## 示例：只加载权重并检查两类键名差异

初始偏置设为 1。传入的权重生效，缺失的偏置保留原值，多余的键被列出。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(2, 1, device="cpu")
with torch.no_grad():
    layer.bias.fill_(1.)
state = {"weight": torch.tensor([[2., 3.]], device="cpu"),
         "old": torch.tensor([0.], device="cpu")}
report = layer.load_state_dict(state, strict=False)
assert report.missing_keys == ["bias"]
assert report.unexpected_keys == ["old"]
x = torch.tensor([[4., 2.]], device="cpu")
assert layer(x).item() == 15.
print(report.missing_keys, report.unexpected_keys)
```

```text
['bias'] ['old']
```
