# Split and merge attention heads with the Torch API

Two tensors both have shape `(2, 2, 3, 2)`, yet the first attention head receives different values. Why? Label features with consecutive integers and track them through `view`, `transpose` and `reshape`. Finally merge the outputs of several heads into a sequence again.

Use Jittor’s Torch API in a fresh process or kernel and start with the first cell. For setup, see [Using the PyTorch API with Jittor](torch_compat.en.md). All steps run on a CPU.

## Give each element a recognizable ID

There are two sequences, three time steps per sequence and four features per step. Write B for batch size, T for the step count, H for the number of heads and D for the width per head. The input’s last dimension is `H × D = 4`.

<!-- cell:1 -->

Focus on the first sequence. Step zero contains features zero through three, step one has four through seven and step two has eight through eleven. The first two values at every step belong to head zero.

## Split the feature axis first

Use `view` to split the last dimension into heads and width, giving `(B, T, H, D)`. The original and reshaped tensors start at the same address in this example. The split does not copy the data.

<!-- cell:2 -->

The strides are `(12, 4, 2, 1)`. Moving one step along time advances by four stored elements. Moving one step along the head axis advances by two. Strides are in units of elements.

## How does swapping axes differ from reshaping directly?

Swap the time and head axes to get `(B, H, T, D)`, grouping all steps for a given head. Construct a second tensor by reshaping directly. Compare the shapes and then inspect the three steps of head zero.

<!-- cell:3 -->

The correct sequence is `[[0, 1], [4, 5], [8, 9]]`. The direct reshape gives `[[0, 1], [2, 3], [4, 5]]`, accidentally taking the first step of head one. Both pass a shape check. When migrating a model, also inspect values at a known position.

## Combine the batch and head axes

Some operations expect `(B × H, T, D)`. The transposed strides are `(12, 2, 4, 1)`. The first element advances by two from head zero to head one within a sample. It advances by ten from head one of the first sample to head zero of the next. One constant stride cannot represent both moves along the merged dimension.

<!-- cell:4 -->

The first `view` checks whether sharing storage is possible and raises the expected stride error. The second approach uses `contiguous` to arrange the data in its current logical order before combining dimensions with `view`. The third uses `reshape`, which may copy when necessary. If you only need to swap axes, you can postpone making a contiguous copy.

## Merge the head outputs

Simulate per-head processing by adding one to every value. Separate batch and heads, restore time to dimension one and then merge heads with width. The final tensor should equal the input plus one element by element.

<!-- cell:5 -->

The second step of the first sequence should contain `[5, 6, 7, 8]`. Checking the complete result also catches mixing data between sequences.

## Make an explicit copy for independent edits

Use a smaller example to check sharing. Writing to the first column of the second row through `view` also changes the original tensor. An independent `clone` made before the edit retains the old value.

<!-- cell:6 -->

**Choosing an operation** Use `transpose` or `permute` to reorder axes. Use `view` when sharing is required and `reshape` when copying is acceptable. Choose `clone` when you need independent storage. If the tensor is already contiguous, `contiguous` may return the original object. See where these operations appear in [Build a Transformer from scratch](transformer.en.md).
