# torch.nn.Module.state_dict

`torch.nn.Module.state_dict(to=None, recurse=True, destination=None, prefix='', keep_vars=None)`

<!-- implementation -->

收集参数和持久缓冲区，用于检查模型状态或交给 [`load_state_dict`](torch-module-load-state-dict.md) 恢复权重。这个方法在内存中建立映射，写入文件需要另行保存。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `to` | str 或 None | `None` | 原生扩展选项。默认返回张量。`'numpy'` 逐项调用 `.numpy()`，`'torch'` 经 NumPy 再调用当前环境的 `torch.from_numpy`。 |
| `recurse` | bool | `True` | 包含所有子模块。设为 `False` 仅收集当前模块直接持有的状态。 |
| `destination` | 可变映射或 None | `None` | 提供映射时更新并返回它，同名条目会被覆盖，其他条目保留。第一个位置参数是 `to`，建议使用 `destination=`。 |
| `prefix` | str | `''` | 原样拼接到每个键的开头。需要分隔点时请写 `prefix="net."`。 |
| `keep_vars` | bool 或 None | `None` | 在默认张量输出下，`None` 和 `True` 保留模块中的原张量。显式 `False` 对已初始化的张量调用 `detach()`。 |

## 返回值与快照

默认返回有序字典。键由模块路径和本地名称组成，例如 `head.weight`。同一个权重通过多个路径注册时，每个路径都有条目。非持久缓冲区、值为 `None` 的占位项以及训练模式标志均不包含在内。

兼容层沿用原生 [`jittor.Module.state_dict`](module-state-dict.md) 的默认值。直接保留返回的映射时，参数的后续原地更新可能改变其中的数值。即使 `keep_vars=False`，分离梯度也可能共享存储。要保留独立快照，可逐项使用 `v.detach().clone()`。导出钩子可能调整映射内容。

## 示例：为检查点加前缀并复制权重

先保存一份权重副本，再原地修改模块。默认映射反映新值，副本保留旧值。

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(2, 1, bias=False, device="cpu")
with torch.no_grad():
    layer.weight.fill_(2.)
live = layer.state_dict(prefix="head.")
assert live["head.weight"] is layer.weight
saved = {k: v.detach().clone() for k, v in live.items()}
assert saved["head.weight"].sync().location() == "cpu"
with torch.no_grad():
    layer.weight.fill_(5.)
assert live["head.weight"].detach().tolist() == [[5., 5.]]
assert saved["head.weight"].tolist() == [[2., 2.]]
print(saved["head.weight"].tolist())
```

```text
[[2.0, 2.0]]
```
