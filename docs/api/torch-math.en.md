# torch.linalg

[Contents](index.en.md) · [中文](torch-math.md)

Linear algebra, transforms, special functions and probability.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

Try the native tutorial to [fit a line with QR](../tutorials/least_squares.en.md). Check the argument and return conventions below before porting the example.

| Task | API |
|---|---|
| Solve a square system | [`torch.linalg.solve`](reference/torch-linalg-solve.en.md) |
| Fit observations and inspect residuals, rank and singular values | [`torch.linalg.lstsq`](reference/torch-linalg-lstsq.en.md) |
| Check the status of each factorization in a batch | [`torch.linalg.cholesky_ex`](reference/torch-linalg-cholesky-ex.en.md) |
| Estimate numerical rank from singular or eigenvalues | [`torch.linalg.matrix_rank`](reference/torch-linalg-matrix-rank.en.md) |
| Inspect singular values and principal directions | [`torch.linalg.svd`](reference/torch-linalg-svd.en.md) |
| Measure vector length along an axis | [`torch.linalg.vector_norm`](reference/torch-linalg-vector-norm.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-linalg-solve.en
reference/torch-linalg-lstsq.en
reference/torch-linalg-cholesky-ex.en
reference/torch-linalg-matrix-rank.en
reference/torch-linalg-svd.en
reference/torch-linalg-vector-norm.en
```
-->

:::{apilist} torch.linalg
:::

## torch.fft

Try the native tutorial to [locate and filter interference](../tutorials/spectral_filtering.en.md). Check the argument and return conventions below before porting the example.

| Task | API |
|---|---|
| Transform a real signal into a one-sided complex spectrum | [`torch.fft.rfft`](reference/torch-fft-rfft.en.md) |
| Construct bin frequencies from the sampling interval | [`torch.fft.rfftfreq`](reference/torch-fft-rfftfreq.en.md) |
| Restore an odd or even number of samples by specifying the length | [`torch.fft.irfft`](reference/torch-fft-irfft.en.md) |
| Compute the full spectrum including negative frequencies | [`torch.fft.fft`](reference/torch-fft-fft.en.md) |
| Invert a full complex spectrum | [`torch.fft.ifft`](reference/torch-fft-ifft.en.md) |
| Center the zero-frequency bin for display | [`torch.fft.fftshift`](reference/torch-fft-fftshift.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-fft-rfft.en
reference/torch-fft-rfftfreq.en
reference/torch-fft-irfft.en
reference/torch-fft-fft.en
reference/torch-fft-ifft.en
reference/torch-fft-fftshift.en
```
-->

:::{apilist} torch.fft
:::

## torch.special

:::{apilist} torch.special
:::

## torch.distributions

:::{apilist} torch.distributions
:::
