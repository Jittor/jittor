# jittor.Var.sync

`jittor.Var.sync(device_sync=False, weak_sync=True)`

<!-- implementation -->

让执行器计算当前张量及其依赖，返回后仍可继续用这个张量做运算。在延迟执行模式下，可用 `y.sync()` 确定某一步已经提交执行，或定位哪段计算触发了编译错误。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `device_sync` | bool | `False` | 设为 `True` 时，返回前还会等待本批计算使用的各个设备完成工作。默认允许加速器上的计算在返回后继续执行。 |
| `weak_sync` | bool | `True` | 允许执行器顺带处理较早创建、仍待执行的其他张量。设为 `False` 可缩小本次执行范围，当前张量所需的全部依赖仍会执行。 |

## 返回值与副作用

返回调用方法的 `jt.Var` 对象本身，保留数据类型和梯度关系。固定形状保持不变。若输出大小取决于数据，执行后才能确定实际形状。计算结果可能需要分配存储空间，调用本身无需额外复制一份结果到 Python。

## 何时需要同步

- 只想读取结果时，直接用 [`y.item()`](var-item.md) 读单个值，或用 [`y.numpy()`](var-numpy.md) 复制整个数组。这两个方法都会在需要时等待结果。
- 测量设备执行耗时时，在计时前用 `jt.sync_all(device_sync=True)` 等待先前工作结束，在计时结束前用 `y.sync(device_sync=True)` 等待目标结果。若要计算稳态耗时，先用相同规格的输入预热，避免计入首次编译。
- 连续计算多个中间结果时，通常只需同步最终关心的结果。逐步同步会限制执行器跨步骤融合算子的机会。

## 示例

先执行逐元素平方，再对已经得到的张量求和并求导。输入 `[2, 3]` 的梯度仍为 `2 * x`。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([2.0, 3.0])
y = x * x
ready = y.sync(device_sync=True, weak_sync=False)
assert ready is y
assert ready.location() == "cpu"
assert list(ready.shape) == [2]
dx = jt.grad(ready.sum(), x)
assert y.tolist() == [4.0, 9.0]
assert dx.tolist() == [4.0, 6.0]
print(y.tolist(), dx.tolist())
```

```text
[4.0, 9.0] [4.0, 6.0]
```
