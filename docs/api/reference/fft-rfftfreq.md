# jittor.fft.rfftfreq

`jittor.fft.rfftfreq(n, d=1.0, *, out=None, dtype=None, device=None, requires_grad=False, **kwargs)`

<!-- implementation -->

生成与 [rfft](fft-rfft.md) 输出逐项对应的频率坐标。若采样间隔以秒为单位，结果单位为赫兹。采样率为 `fs` Hz 时，传入 `d=1/fs`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `n` | int | 必填 | 正变换长度。使用补零或截短后的采样点数，不能传单边频谱的长度。 |
| `d` | float | `1.0` | 相邻采样点之间的间隔，通常为正数。 |
| `out` | jt.Var 或 None | `None` | 不支持写入现有张量，传入非空值默认抛出 `NotImplementedError`。 |
| `dtype` | 浮点类型或 None | `None` | 默认 `float32`，也可指定 `float16` 或 `float64`。 |
| `device` | 设备标识或 None | `None` | 指定设备时发出警告并忽略该值。张量按当前运行环境创建。 |
| `requires_grad` | bool | `False` | 为 `True` 时对结果调用 `start_grad()`。 |
| `**kwargs` | 额外关键字 | 无 | 未识别的关键字会触发 `TypeError`。 |

从 `out` 起的参数只能按关键字传入。函数先用 NumPy 在主机上生成坐标，再按指定精度创建新的实数 `jt.Var`。开启梯度只作用于结果张量，无法借此对 Python 参数 `d` 求导。

## 返回值

返回形状为 `(n//2 + 1,)` 的一维张量。第 k 项为 `k / (n*d)`，k 从 0 到 `n//2`。当 d 为正且 n 为偶数时，最后一项为正的奈奎斯特频率 `1/(2*d)`。n 为奇数时，最后一项低于这个频率。

## 示例

每秒采样 8 次。取 4 个点和 5 个点都会得到 3 个频率坐标，但只有前者覆盖 4 Hz。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
even = jt.fft.rfftfreq(4, d=1 / 8)
odd = jt.fft.rfftfreq(5, d=1 / 8, dtype="float64")
assert list(even.shape) == list(odd.shape) == [3]
assert str(even.dtype) == "float32" and str(odd.dtype) == "float64"
np.testing.assert_allclose(even.numpy(), [0, 2, 4])
np.testing.assert_allclose(odd.numpy(), [0, 1.6, 3.2])
print(even.numpy().tolist(), odd.numpy().tolist())
```
