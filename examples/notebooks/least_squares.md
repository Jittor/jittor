---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 用 QR 分解拟合一条直线

有五次观测，想用一条直线描述输入和读数的关系。两次观测通常可以确定一条直线，多出来的观测却可能和它对不上。该选哪条线？这一课用最小二乘拟合，检查解是否合理，再用同一套分解同时拟合两组读数。

这里使用 CPU、NumPy 和 Jittor。全程只处理很小的矩阵。先熟悉[张量的形状和矩阵乘法](basics.md)会更容易理解。

## 把斜率和截距放进一个向量

令预测值为 `slope × t + intercept`。把输入 `t` 排成第一列，第二列全填 1，得到设计矩阵 `A`。每一行对应一次观测。把斜率和截距按顺序放进两行一列的 `w`，五次预测就是 `A @ w`。

```{code-cell} ipython3
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
t = np.array([-2, -1, 0, 1, 2], dtype=np.float32)
readings = np.array([-2.8, -1.2, 1., 2.8, 5.2], dtype=np.float32)
design = np.column_stack([t, np.ones_like(t)])
a = jt.array(design)
b = jt.array(readings[:, None])
print(tuple(a.shape), tuple(b.shape))
```

`A` 的形状是 `(5, 2)`，观测列 `b` 的形状是 `(5, 1)`。五个方程只有两个待求参数。最小二乘选择使 `A @ w - b` 的各项平方和最小的解。给 `b` 留一个列轴，稍后就能增加更多观测列。

## 把矩阵拆成正交列和三角矩阵

精简 QR 分解得到 `A = Q @ R`。`Q` 有两列，长度都是 1，彼此垂直。因此 `Q.T @ Q` 等于二阶单位阵。`R` 是两行两列的上三角矩阵。用重构和正交性这两个条件检查分解。

```{code-cell} ipython3
q, r = jt.linalg.qr(a, mode="reduced")
qt = q.transpose(0, 1)
assert tuple(q.shape) == (5, 2) and tuple(r.shape) == (2, 2)
np.testing.assert_allclose((q @ r).numpy(), design, atol=1e-6)
np.testing.assert_allclose((qt @ q).numpy(), np.eye(2), atol=1e-6)
print(tuple(q.shape), tuple(r.shape))
```

不同实现得到的 `Q` 和 `R` 个别元素可能符号相反。将 `Q` 的一列和 `R` 的对应行同时变号，乘积依然相同。直接比较分解矩阵的单个元素会把这种合法差异当成错误。

## 只解一个二阶三角方程组

直线能表达的预测都落在 `Q` 的两列张成的平面里。`Q.T @ b` 给出观测在这个平面内的坐标。垂直于平面的那部分无论如何调整参数都拟合不了。因此只需让 `R @ w = Q.T @ b`。

```{code-cell} ipython3
rhs = qt @ b
coefficients = jt.linalg.solve_triangular(r, rhs, upper=True)
assert tuple(coefficients.shape) == (2, 1)
reference = np.linalg.lstsq(design, readings, rcond=None)[0]
np.testing.assert_allclose(coefficients.numpy().ravel(), reference, atol=1e-5)
np.testing.assert_allclose(reference, [2, 1], atol=1e-6)
print(coefficients.numpy().ravel().round(4))
```

`upper=True` 表示使用上三角部分。输出应为斜率 2、截距 1，与独立的 NumPy 最小二乘结果一致。这里可以直接调用三角方程求解器，无需显式计算逆矩阵。

## 用残差判断是否还有改进空间

这里把观测减预测定义为残差。如果拟合已达到最小二乘解，残差与设计矩阵每一列的内积都应接近零。否则沿对应列的方向调整预测，还能减小平方误差。

```{code-cell} ipython3
fitted = a @ coefficients
residual = b - fitted
orthogonality = a.transpose(0, 1) @ residual
mse = (residual ** 2).mean()
np.testing.assert_allclose(orthogonality.numpy(), np.zeros((2, 1)), atol=1e-5)
np.testing.assert_allclose(mse.item(), 0.032, atol=1e-6)
print(residual.numpy().ravel().round(3), round(mse.item(), 4))
```

五个残差约为 `[0.2, -0.2, 0, -0.2, 0.2]`。它们的均方值为 `4 × 0.2² / 5 = 0.032`。残差非零和拟合已经最优可以同时成立。

## 同一批输入，同时拟合两个传感器

第二个传感器使用相同的采样时刻，读数遵循另一条直线。只增加观测矩阵的列数，`A` 没有改变，可以复用 `Q` 和 `R`。返回矩阵的每一列都是一个传感器的斜率和截距。

```{code-cell} ipython3
second = 0.5 * t - 2
targets = jt.array(np.column_stack([readings, second]))
both = jt.linalg.solve_triangular(r, qt @ targets, upper=True)
new_rows = jt.array([[0.0, 1.0], [1.5, 1.0]])
predictions = new_rows @ both
np.testing.assert_allclose(both.numpy(), [[2, 0.5], [1, -2]], atol=1e-5)
np.testing.assert_allclose(predictions.numpy(), [[1, -2], [4, -1.25]], atol=1e-5)
print(predictions.numpy().round(3))
```

预测矩阵的行对应两个新时刻，列对应两个传感器。`t=0` 时得到 `[1, -2]`，正好是两个截距。新输入也要补上值为 1 的列。

## 哪些输入没有唯一解？

如果所有观测都发生在 `t=1`，设计矩阵两列完全相同。观测只能确定斜率与截距的和，无法把两者分开。用奇异值检查有几列提供了独立的信息。

```{code-cell} ipython3
def numerical_rank(matrix):
    singular = jt.linalg.svdvals(matrix).numpy()
    threshold = np.finfo(np.float32).eps * max(matrix.shape) * singular.max()
    return int((singular > threshold).sum())

bad = jt.array(np.column_stack([np.ones_like(t), np.ones_like(t)]))
assert numerical_rank(a) == 2
assert numerical_rank(bad) == 1
print(numerical_rank(a), numerical_rank(bad))
```

原矩阵的数值秩是 2，重复列矩阵的数值秩是 1。这个阈值以 FP32 舍入精度和矩阵大小为依据，真实数据还要考虑测量误差。使用三角求解前先检查列是否独立。若两列完全相同，需要补充不同输入的观测，或修改模型，才能分别解释两个参数。
