# torch.amp.autocast

`class torch.amp.autocast(device_type, dtype=None, enabled=True, cache_enabled=None)`

<!-- implementation -->

为指定设备类型上的前向计算选择混合精度。矩阵乘法等操作可使用低精度，模型参数仍可保留为 FP32。训练时通常只在作用域内计算模型输出和损失，退出后再做反向传播。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `device_type` | str | 必填 | 传设备类型字符串，如 `"cpu"` 或 `"cuda"`。支持 ACL 的构建还接受 `"npu"`。可从输入读取 `x.device.type`。 |
| `dtype` | torch.dtype 或 None | `None` | 省略时采用该设备类型当前配置的精度。CPU 初始为 `torch.bfloat16`，CUDA 初始为 `torch.float16`。 |
| `enabled` | bool | `True` | 设为 `False` 可在嵌套范围内暂时关闭该设备类型的自动转换。已经得到的低精度结果如需转回 FP32，请显式调用 `.float()`。 |
| `cache_enabled` | bool 或 None | `None` | 省略时继承当前缓存标志。兼容层记录和恢复该标志，当前实现按操作转换输入，没有低精度权重缓存。 |

## 返回值与精度边界

返回上下文管理器，也可用作装饰器，例如 `@torch.amp.autocast("cpu")`。退出后恢复之前的开关、目标类型和缓存标志。查询 CPU 开关请显式写 `torch.is_autocast_enabled("cpu")`，无参数形式查询 CUDA。

兼容层使用 Jittor 的全局混合精度设置，各设备共享同一设置，逐算子的转换规则与 PyTorch 有差异。接受 `"cuda"` 的构建也可能只有 CPU，进入作用域不会把张量移到 GPU。请按实际输入设备选择参数，并核对关键算子的输出类型。需要缩放损失时另用 [`torch.amp.GradScaler`](torch-grad-scaler.md)。

## 示例：比较两种精度的矩阵乘法

使用能精确表示的小整数作为浮点输入，比较相同矩阵在内外两层作用域中的乘积。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device="cpu")
with torch.amp.autocast("cpu", dtype=torch.bfloat16):
    low = x @ x
    assert low.dtype == torch.bfloat16
    with torch.amp.autocast("cpu", enabled=False):
        full = x @ x
        assert full.dtype == torch.float32
    assert torch.is_autocast_enabled("cpu")
assert not torch.is_autocast_enabled("cpu")
assert low.sync().location() == "cpu"
assert low.float().tolist() == full.tolist() == [[7., 10.], [15., 22.]]
```
