# torch.linalg.cholesky_ex

`torch.linalg.cholesky_ex(input, *, upper=False, check_errors=False, out=None)`

<!-- implementation -->

对实对称正定矩阵或复 Hermitian 正定矩阵做 Cholesky 分解，并为每个矩阵返回状态码。批量处理协方差矩阵时，可先检查状态，再使用分解成功的三角因子。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 形状 `(..., n, n)` 的浮点或复数方阵。矩阵应对称或共轭对称。非方阵会引发 `RuntimeError`。 |
| `upper` | bool | `False` | 仅限关键字。默认使用下三角部分并返回下三角因子。设为 `True` 时改用上三角部分并返回上三角因子。 |
| `check_errors` | bool | `False` | 仅限关键字。默认用状态码报告非正定矩阵。设为 `True` 时检查整批状态，任一矩阵分解失败都会引发异常。 |
| `out` | 两个 Tensor 组成的元组或 None | `None` | 仅限关键字。按 `(因子, 状态码)` 提供两个输出张量。兼容层按需调整形状并复制结果，返回的字段引用这两个张量。 |

## 返回值与状态码

返回具名元组 `(L, info)`，可以按字段访问或直接解包。原生 `jittor.linalg.cholesky_ex` 返回普通二元组。下文的 `H` 表示共轭转置，实数时等同于转置。

- `L` 与输入同形状。默认有 `input = L @ L.mH`。若 `upper=True`，字段名仍为 `L`，其中保存上三角因子 `U`，满足 `input = U.mH @ U`。
- `info` 为不求梯度的 `int32` 张量，形状 `input.shape[:-2]`，单个矩阵对应标量。`0` 表示分解成功，正整数 `j` 表示第一个未通过正定性检查的顺序主子矩阵阶数为 `j`，从 1 开始。
- 分解失败时不要使用对应的因子。若要知道批次中哪些矩阵失败，保留 `check_errors=False` 并逐项检查 `info`。该检查不验证上下两个三角部分是否一致。

## 示例：区分批次中成功与失败的矩阵

第一个矩阵可以分解。第二个矩阵左上角元素为正，但二阶行列式为负，因此状态码为 2。

```python
from jittor.compat.shim import activate
activate()
import torch

A = torch.tensor([[[4., 2.], [2., 2.]],
                  [[1., 2.], [2., 1.]]], device="cpu")
result = torch.linalg.cholesky_ex(A)
assert result.L.sync().location() == result.info.sync().location() == "cpu"
assert tuple(result.L.shape) == (2, 2, 2)
assert result.info.dtype == torch.int32 and result.info.tolist() == [0, 2]
L = result.L[0]
assert L.tolist() == [[2., 0.], [1., 1.]]
assert (L @ L.T).tolist() == A[0].tolist()
print(result.info.tolist(), L.tolist())
```

```text
[0, 2] [[2.0, 0.0], [1.0, 1.0]]
```
