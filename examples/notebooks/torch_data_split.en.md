# Split and reuse training and validation data with the Torch API

When validation metrics change during migration, first check whether both programs read the same samples. Use 11 numbered records to check splitting, shuffling, partial batches and standardization. Then verify the validation data with a native Jittor loader.

This CPU lesson uses Jittor’s Torch compatibility package. Follow [Using the PyTorch API with Jittor](torch_compat.en.md) to prepare your environment. Start a fresh process or kernel and activate the compatibility layer before importing `torch`.

## Keep IDs, features and targets together

Record `i` has feature `10i + 5` and target `i` modulo two. That lets us verify each field independently from the ID even after shuffling. Keep the ID for auditing and leave it out of the model inputs.

<!-- cell:1 -->

`TensorDataset` aligns tensors along dimension zero. The output `11 [35.0]` means there are 11 examples and example three has one feature with value 35. Check the lengths explicitly before construction to catch a missing row.

## Use a separate generator for the split

Choose eight records for training and keep three for validation. Constructing a fresh generator with the same seed on each call reproduces the indices in this environment. Reusing the same generator advances its state.

<!-- cell:2 -->

The checks compare the order across runs, verify every index occurs exactly once and confirm the two sets are disjoint. Random splitting does not enforce class balance. Group records by user when users repeat, and split chronologically when forecasting.

## Save the actual indices for future runs

A different framework or version may generate a different permutation from the same seed. Save the actual split as JSON and restore it with `Subset` so that you can check the split independently of the model.

<!-- cell:3 -->

The demonstration uses a temporary file that is removed at the end of the block. For training, persist the split alongside the dataset version. IDs equal row positions here. If the data can be reordered, save stable IDs and map them back to current positions when loading.

## Shuffle only training data and check every batch by ID

The split decides membership. `DataLoader` shuffling decides the order within a split. Give the training loader its own generator and keep validation in the saved order. Leave `num_workers=0` at its default while debugging so assertions run in the current process.

<!-- cell:4 -->

Expect `11 8 3 [3, 3, 2] [2, 1]`. Eight training samples at three per batch give `len(train_loader) == 3`. The size of the last batch cannot tell you the dataset size. We collect all features for inspection here. For a large dataset, accumulate statistics incrementally.

## Fit normalization on training data only

Split before estimating statistics. Including validation features in the mean leaks validation information even when labels are unused. Keeping shape `(1, 1)` allows the same statistics to broadcast across different batch sizes.

<!-- cell:5 -->

The normalized training features should have mean close to zero. Validation features need not. Instead, the check uses training statistics to invert the transform and recover the original validation features.

## Check the same batches with the native API

Pass the saved validation IDs and standardized features to a native `TensorDataset` with the same batch size and order. We already verified that `x_val` follows the saved ID order, so a row-by-row comparison is valid.

<!-- cell:6 -->

The final output is `3 2 2`. In the Torch API `len(val)` counts samples and `len(val_loader)` counts batches. The native `TensorDataset` batches its own samples, so `len(native)` counts batches and `native.total_len` counts samples. Check the number of updates per epoch before migrating a step-based learning rate schedule.
