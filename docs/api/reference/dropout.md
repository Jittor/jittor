# jittor.nn.Dropout

`class jittor.nn.Dropout(p=0.5, is_train=False, inplace=False)`

<!-- implementation -->

训练时随机把部分输入元素置零，减少模型对个别特征的依赖。**原生 `nn.Dropout()` 默认处于评估模式**。训练前调用 `layer.train()`，或构造时传入 `is_train=True`。若它是模型的子层，可以统一调用 `model.train()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `p` | float | `0.5` | 每个元素被置零的概率，范围为 `[0, 1]`。超出范围时构造函数抛出 `jt.JittorValueError`。 |
| `is_train` | bool | `False` | 初始模式。`True` 启用训练行为，`False` 直接返回输入。 |
| `inplace` | bool | `False` | 训练且 `p > 0` 时，设为 `True` 会用 `input.assign(out)` 将结果写回输入，返回同一个 `jt.Var` 对象。 |

## 调用与返回

`layer(input) → jt.Var`。输入可以是任意形状的浮点张量，输出保持其形状和数据类型。层没有可学习参数或累计统计量。

- 训练且 `0 < p < 1` 时，每次调用都随机采样逐元素掩码。被丢弃的元素变为 0，其余元素乘以 `1 / (1 - p)`。例如 `p=0.2` 时，保留的值放大到 1.25 倍，使每个输出的期望等于输入值。单次调用中实际丢弃的比例会波动。
- 训练且 `p=1` 时，有限输入全部变为 0。评估模式或 `p=0` 时，直接返回原输入对象，无需再乘保留概率。
- 反向传播沿用前向掩码。被丢弃位置的梯度为 0，保留位置的梯度按相同比例放大。

## 示例

对全 1 输入，`p=0.5` 时训练输出只能是 0 或 2。输出之和对输入的梯度恰好也等于这个掩码乘以 2，因此可验证梯度而无需固定随机种子。

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.Dropout(p=0.5)
x = jt.ones((2, 4))
assert layer(x) is x
layer.train()
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 4]
assert all(v in (0.0, 2.0) for row in y.tolist() for v in row)
dx = jt.grad(y.sum(), x)
assert dx.tolist() == y.tolist()
layer.eval()
assert layer(x) is x
print(layer(x).tolist())
```

切换回评估模式后，输出如下。

```text
[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
```

## 使用注意

如果推理结果仍然随机，确认已调用 `model.eval()`。`jt.no_grad()` 只关闭梯度记录，不会改变层的训练模式。两者的区别见 [Module](module.md)。

若残差分支还要读取原输入，请保留 `inplace=False`。指向同一个对象的其他 Python 变量也会看到写回后的值。`assign` 的行为不保证复用底层存储。
