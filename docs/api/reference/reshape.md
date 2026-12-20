# jittor.reshape

`jittor.reshape(x, *shape)`

<!-- implementation -->

用新的形状解释相同顺序的元素。图像特征从卷积层进入全连接层前，通常保留批量，合并通道和空间维度。若要改变维度的顺序，请先用 [transpose](transpose.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入。读取元素的顺序以输入的逻辑布局为准。 |
| `*shape` | int, tuple, list | 目标形状 | 单独传各维或传一个形状序列。目标元素个数必须相同。最多一维用 `-1` 从元素总数推断，其他维必须能唯一确定它。 |

## 返回值和内存

返回一个新的 `jt.Var`。连续输入通常可以复用底层存储。当前实现会先将非连续输入转换为连续布局，因此这一步可能分配并复制数据。不要依赖它一定复制或一定共享。反向传播按元素对应关系恢复输入形状。

## 示例：先交换轴，再展平

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3.], [4., 5., 6.]])
rows = jt.reshape(x, 3, -1)
columns = jt.reshape(jt.transpose(x), (3, 2))
assert rows.tolist() == [[1., 2.], [3., 4.], [5., 6.]]
assert columns.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
dx = jt.grad(columns.sum(), x)
assert dx.tolist() == [[1., 1., 1.], [1., 1., 1.]]
print(rows.tolist(), columns.tolist())
```

两种结果形状都是 `(3, 2)`。直接改变形状得到第一行 `[1, 2]`，转置后则是 `[1, 4]`。训练中若把两个操作混淆，模型可能仍能运行，却读到了错误的特征。

例如 `(32, 64, 7, 7)` 可合并为 `(32, 3136)`。用 `x.shape[0]` 保留当前批量，避免把最后一个较小的批次错误地重排。
