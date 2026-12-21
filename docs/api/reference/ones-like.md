# jittor.ones_like

`jittor.ones_like(x)`

<!-- implementation -->

创建与已有张量形状和类型一致的全一张量。例如，把一批得分对应的权重全部初始化为 1，让每个位置对加权和的贡献保持不变。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 参考张量。新张量使用 `x.shape` 和 `x.dtype`，各位置的原值不参与计算。 |

## 返回值与类型

返回新的 `jt.Var`。浮点参考张量得到浮点 1，整数参考张量得到整数 1，布尔参考张量得到 `True`。标量输入得到零维标量，空张量保持原来的空形状。

函数在参考张量的设备上下文中调用 [ones](ones.md)。原生 `jt.ones_like` 只接受 `x`，传入 `dtype` 或 `device` 会引发 `TypeError`。若想为整数输入生成浮点权重，请用 `jt.full_like(x, 1, dtype='float32')`，详见 [full_like](full-like.md)。

## 常见问题

将原有布尔掩码传给此函数，会得到所有位置均为真的新掩码。原来为假的位置也会变为真。若要保留原有的真假分布，请用 `x.clone()`。生成全一张量也不会修改 `x`。

## 示例

根据整数得分建立等权张量，检查加权和。再给原有掩码创建一个全部有效的新掩码。

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([4, 0, 7], dtype="int32")
weights = jt.ones_like(scores).sync()
assert weights.location() == "cpu"
assert str(weights.dtype) == "int32" and weights.tolist() == [1, 1, 1]
assert (scores * weights).sum().item() == 11
mask = scores > 0
all_valid = jt.ones_like(mask)
assert str(all_valid.dtype) == "bool"
assert all_valid.tolist() == [True, True, True]
assert mask.tolist() == [True, False, True]
```
