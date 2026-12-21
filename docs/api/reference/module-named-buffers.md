# jittor.Module.named_buffers

`jittor.Module.named_buffers(recurse=True)`

<!-- implementation -->

列出已登记的缓冲区及其路径。可用于核对归一化的运行统计量、检查掩码类型，或确认临时缓冲区是否随模型一起移动。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `recurse` | bool | `True` | 默认递归访问子模块，并为子模块中的缓冲区添加路径。设为 `False` 只列出本层缓冲区。 |

## 返回值与筛选

返回 `(name, buffer)` 列表，第二项为当前张量对象。名称以调用者为根，各层之间用点号连接。对同一张量对象只返回首次遇到的缓冲区路径。以 `None` 占位的名称要在赋值为张量后才出现在列表中。

| 模块属性 | `named_buffers()` | `state_dict()` |
|---|---|---|
| 普通参数 | 不列出 | 保存 |
| 持久缓冲区 | 列出 | 保存 |
| 非持久缓冲区 | 列出 | 省略 |

用 [register_buffer](module-register-buffer.md) 指定持久性。单独对参数调用 `stop_grad()` 只会改变梯度设置，参数仍由 [named_parameters](module-named-parameters.md) 列出。

## 示例

根模块记录步数，子模块保存均值和临时偏移量。两种递归范围返回不同的路径，临时偏移量参与计算但不会写进检查点。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.register_buffer("steps", jt.array([7]))
model.block = jt.Module()
model.block.register_buffer("mean", jt.array([3., 4.]))
model.block.register_buffer("offset", jt.array([1., 2.]), persistent=False)
buffers = dict(model.named_buffers())
assert set(buffers) == {"steps", "block.mean", "block.offset"}
assert set(dict(model.named_buffers(recurse=False))) == {"steps"}
assert set(model.state_dict()) == {"steps", "block.mean"}
value = (buffers["block.mean"] + buffers["block.offset"]).sync()
assert value.location() == "cpu" and value.tolist() == [4., 6.]
```
