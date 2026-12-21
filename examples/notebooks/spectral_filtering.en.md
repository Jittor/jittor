# Find and remove interference with a real Fourier transform

A sensor records 63 samples per second and picks up periodic interference. How can you identify its frequency and remove it? Generate a signal with a known clean waveform, so you can measure the error before and after filtering. The lesson runs on a CPU and uses Matplotlib for the final plot.

## Start with the sampling interval and record length

The desired signal is a 5 Hz sine wave with amplitude 1.25. Add a 17 Hz cosine wave with amplitude 0.3 as interference. Samples are spaced `1/63` second apart, so 63 samples cover one second. Dividing zero-based indices by the sample rate puts the final sample at `62/63` second and keeps the start of the next record out of this one.

<!-- cell:1 -->

The spacing between frequency bins is `sample_rate / n`, exactly 1 Hz here. Both waveforms complete a whole number of cycles in the record, allowing us to read the peaks directly.

## Inspect the frequency axis and complex coefficients

Positive and negative frequency coefficients of a real signal form complex conjugate pairs. `rfft` keeps one side, starting at zero, with length `n // 2 + 1`. Each complex coefficient carries amplitude and phase through its real and imaginary parts. Pass the sampling interval in seconds as `d` to `rfftfreq` to obtain frequencies in hertz.

<!-- cell:2 -->

The one-sided spectrum has 32 entries, from 0 through 31 Hz. Check the complex coefficients and the frequency coordinates separately. If the peak indices are right but the displayed frequencies are wrong, check whether the sample rate was passed instead of the sample interval.

## Recover amplitudes from the spectrum

The default forward transform does not divide by `n`. Divide the coefficient magnitudes by `n` and combine the two sides of each frequency pair. Do not double the zero-frequency term. For an even sample count, the last bin is at half the sampling rate and also stands alone. With an odd length, the last bin still has a negative-frequency partner.

<!-- cell:3 -->

Expect peaks at 5 Hz with amplitude 1.25 and 17 Hz with amplitude 0.3. This conversion assumes the chosen normalization and a whole number of cycles. A tone between bins spreads energy to nearby bins, so the tallest bin alone will typically underestimate its amplitude.

## Save the original length and check a round trip

Invert the spectrum before changing anything. Both 62 and 63 input samples produce 32 bins. The bin count alone cannot tell you which length was used. Without an explicit length, `irfft` assumes an even input length.

<!-- cell:4 -->

The shapes are `(62,) (63,)`. Passing the original length restores the samples point by point. If you set `norm` on the forward transform, use the same setting on the inverse.

## Keep low frequencies and check the reconstruction error

The desired signal lies at 5 Hz and the interference at 17 Hz, so retain frequencies up to 10 Hz. Multiplying the complex spectrum by the mask preserves the phases of retained components. Inverting magnitudes alone would lose that information.

<!-- cell:5 -->

The original error is the added cosine wave of amplitude 0.3, with mean square `0.3² / 2 = 0.045`. After filtering, the error should be close to zero under these ideal conditions. Real signals and interference can occupy the same band. A sharp cutoff can also cause ringing near abrupt changes. Check the useful signal’s frequency range before applying the filter.

## Inspect the time and frequency views together

The upper plot compares the observations and filtered signal. The lower plot shows the unfiltered spectrum and marks the cutoff. Look for the 5 Hz peak to the left of the line and the 17 Hz peak to its right.

<!-- cell:6 -->

**Exercise** Keep the sample rate fixed and extend the record to 126 samples. The frequency spacing becomes 0.5 Hz and the one-sided spectrum has 64 entries. The peaks move to indices 10 and 34, while their frequencies and amplitudes stay the same. The default inverse length is now 126. Update the assertions accordingly.
