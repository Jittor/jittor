# Batch variable-length sequences and ignore padding during training

One sensor reports three measurements and another reports one. Combining them in a matrix requires two extra positions. If a sensor can actually report zero, how do we distinguish a real zero from a padded one?

Customize batching in a native `Dataset`, train a pointwise calibration model, then check both the gradients and the error over the entire dataset. Read [Building a data pipeline](data_pipeline.en.md) first if you are new to datasets. All steps run on a CPU.

## Keep individual samples at their original lengths

Each row represents one sensor. `__getitem__` returns a single one-dimensional array. This example rejects empty sequences to avoid an all-empty batch and division by zero. If empty sequences are meaningful to your task, decide how to handle them explicitly.

<!-- cell:1 -->

The first two shapes, `(3,)` and `(1,)`, cannot be stacked directly. The required padding depends on which other samples are selected for the batch.

## Build a mask from lengths

`collate_fn` receives a list of samples. Pad shorter rows on the right up to the longest row in this batch. Position `j` of row `i` is valid when `j < lengths[i]`. The function returns two NumPy arrays of the same shape, which the iterator converts to tensors.

<!-- cell:2 -->

The first entry of row one and the last two entries of row two all contain zero. Their masks are 1, 0 and 0. A mask derived from `x != 0` would discard a valid measurement. FP32 mask values are convenient for multiplying the pointwise errors.

## Check the loss by hand and inspect the backward pass

Set the calibration target to `2x + 1`. Start with a prediction of zero everywhere. The four valid targets are 1, 3, 5 and −1, so the mean squared error is `(1 + 9 + 25 + 1) / 4 = 9`. Zero out padded errors before dividing by the valid count. Calling `mean()` after masking would still divide by six and incorrectly give six.

<!-- cell:3 -->

The gradient of each prediction is `2 × (prediction − target) × mask / valid count`. The real zero reading has gradient −0.5. Both padded positions have zero gradient, so they make no contribution to parameter updates even though their computed targets also equal one.

## Learn the slope and offset

Fit the calibration rule with two scalars. Each update uses the mean error over valid readings in the current batch. Both parameters start at zero and should approach two and one respectively.

<!-- cell:4 -->

This model treats each position independently. In a self-attention model also mask padded keys during attention, or padding can affect the representations of valid positions. See [Build a Transformer from scratch](transformer.en.md).

## Verify the overall error against the unpadded data

Freeze the parameters after training and iterate again. The three batches contain four, six and one valid readings. Averaging three batch means would give the last reading a third of the weight. To give every reading equal weight, accumulate the sum of squared errors and the total number of readings.

<!-- cell:5 -->

Expect three batch shapes and 11 valid readings. Finally concatenate the original sequences in NumPy and independently compute the same error. This also catches a missing final partial batch.

**Exercise** Keep the fitted parameters fixed. Change the batch size to three only for the final evaluation and adjust the shape assertion. Expect `(3, 3)` and `(2, 4)`. The count should stay the same and the overall error should agree within floating-point tolerance.
