# Migrate a PyTorch training script to Jittor

How much of a training script needs to change when Jittor runs the Torch API? Use a tiny CPU classifier to find out. You'll exercise the model, loader, loss, and serialization code, then transfer weights between a Torch-style network and a native Jittor network. The examples generate all their data and store the sample checkpoint in memory. Start in a fresh interpreter with NumPy, Jittor, and the matching Torch compatibility package. [Set up the Torch frontend](torch_compat.en.md)

## Establish a numerical reference

The first cell computes the same matrix product through both frontends. Multiplying each row by a column of ones sums that row, so the expected output is a column containing 3 and 7. This small case lets you check both paths against a result you can calculate by hand.

<!-- cell:1 -->

<!-- cell:2 -->

The second cell asks how the Torch frontend classifies a native variable and shows which version metadata it publishes. Sharing a numerical runtime lets the two frontends perform the same matrix product. Each frontend also has its own Python types, module conventions, and optimizer interfaces. Keep one set of conventions inside each model.

## Exercise the parts of the script you already have

First look up the names used by a typical training script. A successful lookup tells you the name exists. The next two cells exercise the behavior of the actual calls.

<!-- cell:3 -->

<!-- cell:4 -->

The model turns a batch of four eight-feature inputs into `(4, 3)` logits. The `no_grad()` context disables gradient tracking for this forward pass. The calls to `eval()` and `train()` change the module's training mode, which layers such as dropout consult. These controls can be used together when evaluating a model. The output also shows how to read a scalar with `item()` and inspect a tensor's dtype and device.

<!-- cell:5 -->

With 20 examples and a batch size of eight, the loader produces batches of 8, 8, and 4. Cross-entropy takes one integer class index per example and one logit per class. Backpropagation here uses a fresh forward call outside the earlier `no_grad()` context. The last lines save the state dictionary to a buffer, rewind it, and read the dictionary back. Inspect its keys before attempting to load it into another model.

## Check the boundaries between frontends

- **Import order.** Activate before any package imports Torch. A Python alias such as `import jittor as torch` still exposes native Jittor operations.
- **Device.** The native examples choose the global device flag before creating variables. Torch-style code uses placement calls such as `tensor.to(device)`. Check that inputs, targets, and parameters belong on the intended device. [Device placement](device_placement.en.md)
- **Optimization.** Use `zero_grad()`, `loss.backward()`, and `step()` in a Torch-style loop. The native loop below passes its loss directly to `optim.step(loss)`.
- **Random inputs.** Use the frontend's seed function for repeated runs. For a numerical comparison across implementations, supply identical input arrays and load the same starting weights.

One operator illustrates why you should inspect the *value returned* by a familiar name. Find the largest entry in the row `[1, 3, 2]` and the index where it occurs.

<!-- cell:6 -->

Native `argmax(dim=1)` gives the index followed by the value. Torch's `argmax` gives the index alone, and its `max(dim=1)` gives the value followed by the index. An attempted `.numpy()` on the native pair fails because the pair must first be unpacked.

## Verify both directions of a weight transfer

Start with two equivalent sequential networks. Both number their layers in registration order, so their weight and bias names match. The cell writes a recognizable constant into the source and reads a destination weight after loading.

<!-- cell:7 -->

Try the reverse direction with a different constant. Changing the value makes it easy to tell which copy you loaded.

<!-- cell:8 -->

Now compare the sequential model with a native model that names its layers `fc1` and `fc2`. Both have compatible layer dimensions, yet keys such as `fc1.weight` and `0.weight` refer to the corresponding layer under different names.

<!-- cell:9 -->

<!-- cell:10 -->

The Torch-style module's default strict load reports the missing and unexpected keys. In the reverse experiment, the native load can return normally after reporting unmatched names. The before-and-after comparison shows the first weight stayed as it was. For an actual migration, build an explicit mapping, check every destination shape, compare loaded tensors with their source values, and run both networks on one saved batch. [Checkpoints and resuming training](checkpointing.en.md)

## Interpret the training loop measurements

The last cell warms up each loop, then trains with the same synthetic dataset and model dimensions. It prints elapsed time and the final loss for each run.

<!-- cell:11 -->

Treat these numbers as observations about the two loops on your machine. Both loops reuse their inputs and synchronize at the boundaries. To measure a migration's effect on your own workload, first match starting weights, data placement, and outputs. Warm up both paths, synchronize at the boundaries, and time repeated runs of the same work.

As a final exercise, rename the sequential checkpoint's `0` and `2` prefixes to `fc1` and `fc2`. Load it into `NativeMLP` and compare all three logits for a fixed example. This checks the mapping end to end.
