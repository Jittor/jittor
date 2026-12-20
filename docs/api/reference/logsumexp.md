# jittor.logsumexp

`jittor.logsumexp(x, dim, keepdims=False, keepdim=False)`

<!-- implementation -->

计算指定轴上指数和的自然对数。常用于把分类分数转换成对数概率，或把多个互斥事件的对数概率合并成一个事件的对数概率。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 浮点输入。用作分类分数时可以是任意有限实数。 |
| `dim` | int, tuple, list | 必填 | 一个或多个归约轴。`-1` 指最后一轴。若要把全部位置视作一组，可以先展平再对轴 0 操作。 |
| `keepdims` | bool | `False` | 保留归约轴并把长度设为 1，便于与原张量广播。 |
| `keepdim` | bool | `False` | 另一种拼写。两个选项只要有一个为真就会保留维度。 |

## 返回值与数值稳定性

返回 `jt.Var`。对 `(B, T, C)` 的输入按最后一轴归约，默认输出形状为 `(B, T)`。指定 `keepdims=True` 后为 `(B, T, 1)`。

设一组有限数的最大值为 m，可改写为 `m + log(sum(exp(x − m)))`。这样每个指数都不大于 1。若要直接得到每个类别的对数概率，可以使用 `jt.nn.log_softmax`，避免用两个很大的数相减。

## 示例

两组输入都包含两个相等的数，输出应该比每组的原值大 `log(2)`。第二组从很小的对数值开始。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1000., 1000.], [-1000., -1000.]])
y = jt.logsumexp(x, -1, keepdims=True)
assert y.sync().location() == "cpu" and tuple(y.shape) == (2, 1)
np.testing.assert_allclose(y.numpy(), np.array([[1000.], [-1000.]]) + np.log(2),
                           rtol=0, atol=5e-5)
assert np.isfinite(y.numpy()).all()
print(y.numpy().round(3))
```

进一步练习见[选择分类损失函数](../../tutorials/choosing_a_loss.md)。
