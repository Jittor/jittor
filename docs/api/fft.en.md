# jittor.fft

[Contents](index.en.md) · [中文](fft.md)

Transform between time and frequency domains.

Try the native tutorial to [locate and filter interference](../tutorials/spectral_filtering.en.md).

| Task | API |
|---|---|
| Transform a real signal into a one-sided complex spectrum | [`jittor.fft.rfft`](reference/fft-rfft.en.md) |
| Construct bin frequencies from the sampling interval | [`jittor.fft.rfftfreq`](reference/fft-rfftfreq.en.md) |
| Restore an odd or even number of samples by specifying the length | [`jittor.fft.irfft`](reference/fft-irfft.en.md) |
| Compute the full spectrum including negative frequencies | [`jittor.fft.fft`](reference/fft-fft.en.md) |
| Invert a full complex spectrum | [`jittor.fft.ifft`](reference/fft-ifft.en.md) |
| Center the zero-frequency bin for display | [`jittor.fft.fftshift`](reference/fft-fftshift.en.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/fft-rfft.en
reference/fft-rfftfreq.en
reference/fft-irfft.en
reference/fft-fft.en
reference/fft-ifft.en
reference/fft-fftshift.en
```
-->

:::{apilist} jittor.fft
:::
