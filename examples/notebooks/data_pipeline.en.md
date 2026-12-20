# Building a data pipeline

A model consumes batches. Your files, labels, and image transforms usually describe one example at a time. Start with 64 two-dimensional points and follow one example through indexing, collation, and batching. Then use the same design for RGB images. This tutorial runs on CPU with NumPy, Pillow, and [Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html). All the data is generated in memory. The multiprocessing section requires an environment where worker processes can start.

## Define one example

<!-- cell:1 -->

Each row of `features` holds two coordinates. The label is 1 when their sum is positive and 0 otherwise. Asking for sample `i` returns a feature vector of shape `(2,)` and a label array of shape `(1,)`. That last dimension is deliberate. Stacking the label arrays yields a column of targets, which fits a model that predicts one number per row.

Initialize the base `Dataset` so it owns the batching attributes, then set `total_len` to the number of examples. Implement `__getitem__` for one index. Native collation can handle NumPy arrays, Vars, and ordinary numeric scalars. Choose the sample representation according to the batch shape and dtype the model expects.

## Inspect a batch before training

<!-- cell:2 -->

The default loader stacks corresponding fields and returns Vars. Sixteen samples give `x.shape == (16, 2)` and `y.shape == (16, 1)` when written as tuples. Inspect both in the first batch of a new pipeline. If you return a scalar label instead, it batches into a vector. Pairing that vector with a column of predictions can broadcast a pointwise loss into a whole matrix of comparisons.

`jt.dataset.DataLoader` applies the loader attributes to the dataset and returns that same object. Two calls on one dataset change a single configuration. Create separate instances when training and validation need different batch sizes or ordering. For a NumPy consumer, the `keep_numpy_array` attribute lets the batch stay in NumPy.

<!-- cell:3 -->

With this dataset, `len(loader)` counts batches. A size of 16 divides 64 evenly, giving four batches either way. A size of ten gives six full batches plus a last batch of four. The default keeps the smaller batch. Set `drop_last=True` when every step requires the same batch size, and account for the omitted samples in your metrics.

<!-- cell:4 -->

The second class defines its own `__len__` and returns the sample count. Python now calls that method for `len(loader)` because the loader is the dataset itself. On iteration Jittor can infer `total_len` from the override. The cell then reports the actual batch count with `__batch_len__()`. When a progress bar expects 64 steps and finishes after four, check which definition of length it used.

## Change the order and the number of workers

<!-- cell:5 -->

Starting a fresh iteration with `shuffle=True` draws a new order. This example displays labels from the first batch. Labels repeat, so matching label values alone cannot identify individual samples. To inspect the permutation exactly, return the sample index as a third field.

<!-- cell:6 -->

The worker comparison turns shuffling off. One loader fetches samples in the parent process and another uses two workers. The assertions check features and labels against the original arrays before comparing label sums. With random augmentation, individual images can vary across workers. If a worker fails, retry the same sample with `num_workers=0` to inspect its index, input, and transform in one process. Worker startup and communication have a cost, especially when each sample is already resident in memory. Native workers can persist across epochs. The `pin_memory` option does not supply pinned transfers in this pipeline.

## Transform an image before collation

<!-- cell:7 -->

Resize the generated PIL image while it is still an image. For this byte-valued RGB input, `ToTensor()` produces a float32 NumPy array in channel-first order with values scaled to the interval from 0 to 1. Applying `ImageNormalize` with mean and standard deviation 0.5 per channel then maps that interval to −1 through 1. The actual extrema depend on the pixels that survive resizing. Check the three axes in order, starting with channels, then height and width. For a three-dimensional NumPy input, `ToTensor()` preserves the axis order. Move the channel axis to the front explicitly or start from a PIL image.

<!-- cell:8 -->

Putting this composition inside `__getitem__` gives the worker a whole sample to prepare. Collation adds the leading batch dimension, so four images produce a Var with shape `(4, 3, 16, 16)` and labels with shape `(4, 1)`. If you find height in the channel position, inspect a single transformed sample before changing the model.

## Locate a slow input stage

<!-- cell:9 -->

Here each sample waits briefly to simulate reading or decoding. Compare the batch results before timing anything. For a throughput measurement, count completed samples across several whole epochs and divide by elapsed time. Record worker startup separately. Prefetch can prepare a batch before your timer starts, so the fastest single batch measures little about the sustained rate. Repeat the experiment with the delay removed to estimate how much work workers could overlap in this example.

**Try it.** Change the image batch size to three and predict every batch shape. Then return the sample index and verify that a shuffled epoch visits all eight images once when the final batch is kept. Continue with [image classification from folders](image_classification.en.md) or [padding variable-length sequences](variable_length_batches.en.md).
