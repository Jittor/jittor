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

# 用实数傅里叶变换定位和滤除干扰

假设传感器每秒读数 63 次，信号中混入周期性的干扰。怎样确定它的频率，再把它去掉？本课自己生成一段信号，所以我们知道原始波形，可以直接量出处理前后的误差。使用 CPU 即可，最后一节用 Matplotlib 绘图。

## 先确定采样间隔和记录长度

主信号是振幅 1.25、频率 5 Hz 的正弦波。叠加振幅 0.3、频率 17 Hz 的余弦波来模拟干扰。每个采样点相隔 `1/63` 秒，63 个采样点覆盖一秒。用从 0 开始的采样编号除以采样率，最后一个点落在 `62/63` 秒，避免把下一段的第一个点重复算进来。

```{code-cell} ipython3
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
sample_rate = 63.0
n = 63
seconds = np.arange(n) / sample_rate
signal = 1.25 * np.sin(2 * np.pi * 5 * seconds)
interference = 0.3 * np.cos(2 * np.pi * 17 * seconds)
samples = (signal + interference).astype(np.float32)
x = jt.array(samples)
print(n, n / sample_rate, "seconds")
```

频率间隔为 `sample_rate / n`，这里恰好为 1 Hz。两种波形都在这一秒内完成整数个周期，后面可以在频谱中准确读到峰值。

## 检查单边频谱的横轴和复数值

实信号的正频率与负频率互为共轭。`rfft` 只保留从零开始的一侧，长度为 `n // 2 + 1`。每一项都是复数，实部和虚部一起决定该频率的振幅与相位。`rfftfreq` 的 `d` 参数是采样间隔，单位用秒时，得到的频率单位就是赫兹。

```{code-cell} ipython3
spectrum = jt.fft.rfft(x)
frequencies = jt.fft.rfftfreq(n, d=1 / sample_rate)
assert tuple(spectrum.shape) == tuple(frequencies.shape) == (32,)
assert str(spectrum.dtype) == "complex64"
actual = spectrum.real.numpy() + 1j * spectrum.imag.numpy()
np.testing.assert_allclose(actual, np.fft.rfft(samples), atol=3e-4)
np.testing.assert_allclose(frequencies.numpy(), np.arange(32), atol=1e-5)
print(frequencies.numpy()[:8])
```

单边频谱有 32 项，对应 0 到 31 Hz。代码分别检查了复数系数和频率坐标。若谱峰位置正确但换算出的赫兹数错误，先检查有没有把每秒采样次数误填成采样间隔。

## 从频谱读出振幅

默认正向变换没有除以 `n`。先将复数模长除以 `n`，再把成对频率的贡献合并。零频项没有配对，不乘 2。如果采样数是偶数，最后一项位于采样率的一半，也不乘 2。这里长度为奇数，最后一项仍有负频率对应项。

```{code-cell} ipython3
def one_sided_amplitude(coefficients, length):
    magnitude = np.hypot(coefficients.real.numpy(), coefficients.imag.numpy())
    result = magnitude / length
    stop = -1 if length % 2 == 0 else None
    result[1:stop] *= 2
    return result

amplitude = one_sided_amplitude(spectrum, n)
peaks = np.argsort(amplitude)[-2:][::-1]
np.testing.assert_array_equal(peaks, [5, 17])
np.testing.assert_allclose(amplitude[peaks], [1.25, 0.3], atol=1e-5)
for index in peaks:
    print(round(float(frequencies.numpy()[index]), 2), "Hz", round(float(amplitude[index]), 3))
```

两个峰值应为 `5 Hz / 1.25` 和 `17 Hz / 0.3`。这套换算适用于这里的归一化和整周期信号。若频率落在两个频点之间，能量会散到邻近频点，直接读最高的一项通常会低估振幅。

## 保留原始长度，先做一次往返检查

先不改频谱，直接做逆变换。62 和 63 个采样点的单边频谱长度都是 32，仅凭这个长度无法判断原序列的奇偶性。`irfft` 省略长度时默认按偶数长度恢复。

```{code-cell} ipython3
wrong_length = jt.fft.irfft(spectrum)
restored = jt.fft.irfft(spectrum, n=n)
assert tuple(wrong_length.shape) == (62,)
assert tuple(restored.shape) == (63,)
np.testing.assert_allclose(restored.numpy(), samples, atol=3e-5)
print(tuple(wrong_length.shape), tuple(restored.shape))
```

打印结果为 `(62,) (63,)`。逆变换时传入原始长度，就能逐点还原输入。若正向指定了 `norm`，逆向也要使用一致的设置。

## 保留低频，并检查重建误差

已知有用信号位于 5 Hz，干扰位于 17 Hz，所以本例选择保留不超过 10 Hz 的系数。将掩码直接乘到复数频谱上，可以保留通过频率的相位。只用振幅做逆变换会丢失这部分信息。

```{code-cell} ipython3
keep = (frequencies <= 10).float32()
cleaned = jt.fft.irfft(spectrum * keep, n=n)
before = float(np.mean((samples - signal) ** 2))
after = float(np.mean((cleaned.numpy() - signal) ** 2))
np.testing.assert_allclose(before, 0.3 ** 2 / 2, atol=1e-6)
np.testing.assert_allclose(cleaned.numpy(), signal, atol=3e-5)
assert after < 1e-8
print("MSE", round(before, 4), round(after, 8))
```

处理前的误差来自振幅为 0.3 的余弦波，均方误差为 `0.3² / 2 = 0.045`。处理后误差应接近零。这是理想条件下的合成示例。真实信号和干扰可能占据相同的频段，突然切掉高频还可能在突变附近产生振铃。应用前先确认有用信号的频率范围。

## 同时观察时域和频域

上图比较原始读数和滤波结果，下图画出滤波之前的频谱，并用竖线标出截止频率。观察 5 Hz 的峰在竖线左侧，17 Hz 的峰在右侧。

```{code-cell} ipython3
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), constrained_layout=True)
axes[0].plot(seconds, samples, label="observed", color="0.6")
axes[0].plot(seconds, cleaned.numpy(), label="filtered", color="teal")
axes[0].set(xlabel="Time (s)", ylabel="Value")
axes[0].legend()
axes[1].stem(frequencies.numpy(), amplitude)
axes[1].axvline(10, linestyle="--", color="teal", label="10 Hz cutoff")
axes[1].set(xlabel="Frequency (Hz)", ylabel="Amplitude")
axes[1].legend()
plt.show()
```

**练习**　保持采样率不变，把记录长度改成 126 点。频率间隔变为 0.5 Hz，单边频谱应有 64 项，两座峰的索引变成 10 和 34。对应的赫兹数和振幅保持不变。这次省略逆变换的长度也会得到 126 点，记得更新相应断言。
