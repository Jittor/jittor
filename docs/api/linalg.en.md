# jittor.linalg

[Contents](index.en.md) · [中文](linalg.md)

Solve systems, factor matrices and compute norms.

Try the native tutorial to [fit a line with QR](../tutorials/least_squares.en.md).

| Task | API |
|---|---|
| Solve a square system | [`jittor.linalg.solve`](reference/linalg-solve.en.md) |
| Solve with a triangular coefficient matrix | [`jittor.linalg.solve_triangular`](reference/linalg-solve-triangular.en.md) |
| Factor a symmetric positive definite matrix | [`jittor.linalg.cholesky`](reference/linalg-cholesky.en.md) |
| Build an orthonormal basis for least squares | [`jittor.linalg.qr`](reference/linalg-qr.en.md) |
| Inspect singular values and principal directions | [`jittor.linalg.svd`](reference/linalg-svd.en.md) |
| Measure vector length along an axis | [`jittor.linalg.vector_norm`](reference/linalg-vector-norm.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/linalg-solve.en
reference/linalg-solve-triangular.en
reference/linalg-cholesky.en
reference/linalg-qr.en
reference/linalg-svd.en
reference/linalg-vector-norm.en
```
-->

:::{autopublicmodule} jittor.linalg
:::
