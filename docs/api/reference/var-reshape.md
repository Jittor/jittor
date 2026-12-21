# jittor.Var.reshape

`jittor.Var.reshape(x, *shape)`

<!-- implementation -->

保持元素的逻辑顺序，按新的维度分组。`x.reshape(2, -1)` 等价于 [jt.reshape(x, 2, -1)](reshape.md)。方法形式适合在取样或重排轴后继续处理结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 调用 `x.reshape(...)` 的对象，自动作为首个参数传入。 |
| `*shape` | int、tuple 或 list | 目标形状 | 各维长度可以分开传入，也可以组成一个序列。可用一个 `-1` 表示待推断的长度。 |

## 返回值与推断规则

返回目标形状的 `jt.Var`，保持数据类型和元素总数。非空输入的元素数必须能被其他维长度之积整除。只有一个元素时可用 `x.reshape(())` 得到标量。空张量不需要推断时建议明确给出各维长度，例如 `(0, 6)`。

`reshape` 在连续输入上调用 [view](var-view.md)，非连续输入则先调用 [contiguous](var-contiguous.md)。这可能产生一次复制。需要独立存储时请显式使用 `.clone()`。反向传播会恢复输入形状。

## 示例

按时间步整理两组通道。先将 `(批量, 通道, 时间)` 改为 `(批量, 时间, 通道)`，再将所有时间步排成行。最后根据当前批量恢复三维结构。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1, 2, 3], [10, 20, 30]], [[4, 5, 6], [40, 50, 60]]])
steps = x.transpose(1, 2)
rows = steps.reshape(-1, 2).sync()
assert rows.location() == "cpu"
assert rows.tolist() == [[1, 10], [2, 20], [3, 30], [4, 40], [5, 50], [6, 60]]
restored = rows.reshape((x.shape[0], -1, 2))
assert restored.tolist() == steps.tolist()
```
