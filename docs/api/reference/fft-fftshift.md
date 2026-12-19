# jittor.fft.fftshift

`jittor.fft.fftshift(input, dim=None)`

<!-- implementation -->

把完整频谱中的零频分量移到所选轴的中央，便于查看 [fft](fft-fft.md) 输出的正负频率。该操作只循环移动元素，不重新计算傅里叶变换，也不改变幅值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var 或 jt.nn.ComplexNumber | 必填 | 频率坐标、实数张量或复数频谱。新代码可直接传入原生复数张量。 |
| `dim` | int、整数序列或 None | `None` | 指定要移动的轴。默认移动所有轴，包括批量轴。 |

## 返回值

返回与输入形状、精度相同的结果。对原生张量，函数通过当前后端的 `jt.roll` 移动元素。若传入旧版 `jt.nn.ComplexNumber`，函数分别移动实部和虚部并返回同类对象。

长度为 N 的每个选定轴向右循环移动 `N//2` 个位置。N 为偶数时，奈奎斯特频点移到索引 0。N 为奇数时，连续调用两次无法恢复原顺序。逆变换前应使用 `jt.fft.ifftshift` 并保持相同的 `dim`。

对形状为 `(B, H, W)` 的一批二维频谱，使用 `dim=(-2, -1)` 可以保留样本顺序。若只有 [rfft](fft-rfft.md) 的单边频谱，移动元素无法恢复缺失的负频率。

## 示例

两行分别代表两条五点序列的频率坐标。只沿最后一轴移动，零频从索引 0 移到索引 2。

```python
import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
freq = np.array([[0, 1, 2, -2, -1], [0, 2, 4, -4, -2]], dtype=np.float32)
shifted = jt.fft.fftshift(jt.array(freq), dim=-1)
restored = jt.fft.ifftshift(shifted, dim=-1)
assert list(shifted.shape) == [2, 5]
np.testing.assert_array_equal(shifted.numpy(), np.fft.fftshift(freq, axes=-1))
np.testing.assert_array_equal(restored.numpy(), freq)
print(shifted.numpy().tolist())
```
