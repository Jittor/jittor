# Accumulate gradients across uneven batches before clipping

When a full batch does not fit in memory, run several forward and backward passes before a single update. The last batch is often smaller. Use seven points to check two accumulation rules and compare the clipped update against a full batch. This lesson needs only a CPU and NumPy. Start with [automatic differentiation](autograd_details.en.md) if gradients are new to you.

## 1. Set up a reference you can check by hand

The model has one weight w. It predicts wx for a target of 2x. Half the squared error gives a derivative of (wx − 2x)x with respect to w. Each comparison starts from zero with a fresh parameter and optimizer.

<!-- cell:1 -->

The inputs 1 through 7 have squared sum 140. The initial mean gradient should be −2 × 140 / 7 = −40. Use `backward` to store the gradient in the optimizer without changing the weight.

<!-- cell:2 -->

## 2. Why averaging three means fails

Split the seven observations into batches of 3, 3 and 1. Dividing each batch mean by three assigns a weight of 1/9 to each of the first six observations and 1/3 to the last one. The last point also has the largest gradient.

<!-- cell:3 -->

The gradient is about −52.8889. The program runs but optimizes a different objective. Averaging the means is equivalent to the full mean when their denominators match.

## 3. Give every observation equal weight

Sum within each batch and divide by the total number of observations contributing to this update. The accumulated gradients should be −4, −26 and −40. The first batch contributes −2 × (1 + 4 + 9) / 7, and the last point adds −14. The weight should still be zero.

<!-- cell:4 -->

If a loss ignores some labels, use its actual denominator, which may be a count of valid targets or a sum of weights. For variable-length sequences, averaging per token usually differs from averaging per sentence.

## 4. Clip the accumulated gradient, then update

For one parameter the L2 norm is the absolute gradient. A limit of five changes the gradient to approximately −5, so a learning rate of 0.1 moves the weight to 0.5. With multiple parameters, [clipping](../../docs/api/reference/optimizer-clip-grad-norm.en.md) computes one scale factor from the combined norm. Clipping is nonlinear, so clipping each partial gradient changes the sum.

<!-- cell:5 -->

Call `step()` without a loss to avoid another backward pass. Native SGD clears gradients after the update. When using loss scaling, finish the entire accumulation window before unscaling, clipping and stepping. See [mixed precision](../../docs/guides/mixed-precision.en.md).

## 5. Keep the final partial update

Now update every two batches. The first window contains six observations and the second just one. Recompute the denominator for each window. This example holds a tiny dataset in memory; with a stream, buffer one window of inputs at a time and avoid retaining an epoch of computation graphs.

<!-- cell:6 -->

Two updates give a final weight of 1. Comparing that to 0.5 after just one update would be misleading. Try a window of three batches and predict the update count and weight. Then consider why BatchNorm statistics computed on smaller batches can prevent equivalence with a full batch.
