# Mixed precision: verify an update and recover from overflow

A falling loss does not prove that gradients have the right scale. Split one batch in two, apply a single update, then deliberately overflow a gradient. The first four cells need only a CPU. The last cell uses FP16 matrix multiplication on an NVIDIA GPU and checks the dtype, gradients and weights against a reference.

## 1. Start from identical parameters

Each row contains two coordinates. The target is twice the first coordinate minus the second. Both weights of a linear layer start at zero. Replacing the random initialization keeps the starting point identical in each experiment.

<!-- cell:1 -->

## 2. Establish a reference in FP32

Limit the precision policy to the forward pass. Cast the prediction back to FP32 before squaring errors so the square does not overflow in FP16. The first model uses the full batch. Its mean squared error is (4 + 1 + 1 + 9) / 4 = 3.75. Record the gradient before limiting its L2 norm to one.

<!-- cell:2 -->

The gradient is `[-3, 1.5]`. Clipping preserves direction. With a learning rate of 0.25, the new weights should be approximately `[0.22361, -0.11180]`. Keeping both reference values helps distinguish an incorrect gradient from an incorrect update.

## 3. Unscale once per update window

Keep the scale constant within an update window. Sum each batch's errors, divide by the number of examples in the entire window, then [scale the loss](../../docs/api/reference/scaler-scale.en.md). The two backward passes now accumulate gradients in the same units.

At the end of the window, [unscale](../../docs/api/reference/scaler-unscale.en.md) before clipping. Clipping a gradient scaled by 128 to a limit of one and then unscaling would impose a limit of only 1/128. The scaler decides whether to step and then updates the scale. In a training job create one scaler outside the loop. Each call here is a fresh experiment.

<!-- cell:3 -->

This CPU run stays in FP32 to isolate the order of operations. Reading intermediate gradients waits for execution. Avoid copying entire weight tensors to the host every step in production.

## 4. Check recovery after a skipped update

Inject an infinite coefficient into the loss to produce a nonfinite gradient on demand. The scale starts at eight and grows after two successful steps. Each pair records the resulting weight and the scale for the next step.

<!-- cell:4 -->

The first weight remains at one while the scale falls to four. The next two updates reach 0.875 and 0.75 and the scale returns to eight. If weights stop changing, inspect the unscaled forward output first. Loss scaling cannot repair an overflow in the forward pass.

## 5. Compare FP16 and FP32 on CUDA

Run the CUDA edition from the first cell. The final exercise selects CUDA before creating parameters, forbids backend fallback and checks device storage. Level 5 is used for this linear layer. Other operations need not return FP16.

<!-- cell:5 -->

The small integer inputs make this a good first test. Try fractional inputs and compare errors after recomputing the reference gradient. Continue with the [mixed precision guide](../../docs/guides/mixed-precision.en.md) and [gradient accumulation](gradient_accumulation.en.md).
