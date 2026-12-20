# torch.nn.Module.register_buffer

`torch.nn.Module.register_buffer(key, value=None, persistent=True, **kwargs)`

<!-- implementation -->

给模块注册一个具名张量，用于保存需要随模块管理的状态。例如，归一化层可把运行均值注册为缓冲区。缓冲区不会出现在 [`parameters`](torch-module-parameters.md) 中。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `key` | str | 必填 | 当前模块上的属性名。建议使用不含点的独立名称，避免覆盖已有属性。当前关键字为 `key`，不接受 `name=` 代替它。 |
| `value` | Tensor 或 None | `None` | 需要保存的张量对象。传 `None` 时保留属性名，暂时没有可导出的张量。 |
| `persistent` | bool | `True` | 默认写入 [`state_dict`](torch-module-state-dict.md)。设为 `False` 适用于可重新生成的缓存。 |
| `**kwargs` | 关键字参数 | 无 | 当 `value` 为 `None` 或省略时，可用 `tensor=` 提供张量。同时传入非空 `value` 和 `tensor` 或传入未知关键字会引发 `TypeError`。 |

## 返回值与注册方式

当前兼容层沿用原生 [`jittor.Module.register_buffer`](module-register-buffer.md) 的返回值，返回注册的张量本身或 `None`。注册后可通过 `module.key` 形式的属性访问，并在 [`named_buffers`](torch-module-named-buffers.md) 中找到有值的缓冲区。

注册信息按属性名称维护。为该属性重新赋予普通张量后，名称仍属于缓冲区。`persistent=False` 只控制状态导出，不能用来关闭梯度。对固定数据，创建张量时请保持 `requires_grad=False`。

## 示例：先预留位置，再提供偏移量

先注册空的偏移量，之后按已知的特征数写入向量。向量可以随模型保存，参数集合仍为空。

```python
from jittor.compat.shim import activate
activate()
import torch

block = torch.nn.Module()
assert block.register_buffer("offset") is None
assert "offset" not in block.state_dict()
block.offset = torch.tensor([1., -2.], device="cpu")
assert dict(block.named_buffers())["offset"] is block.offset
assert len(block.parameters()) == 0
assert block.state_dict()["offset"].tolist() == [1., -2.]
x = torch.tensor([3., 5.], device="cpu")
assert (x + block.offset).tolist() == [4., 3.]
print((x + block.offset).tolist())
```

```text
[4.0, 3.0]
```
