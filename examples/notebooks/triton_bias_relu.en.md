# Write a biased ReLU in Triton and check its gradients

Add a separate bias to each column of a matrix and replace negative values with zero. Put both operations in one Triton kernel and connect it to Jittor’s computation graph. One small example tests three common sources of errors, covering partial tiles, the broadcast axis and the bias gradient.

The CPU edition verifies the math and tile sizes with NumPy and native Jittor. The CUDA edition additionally requires Linux, an NVIDIA GPU, a CUDA toolchain and Triton. Use a fresh process or notebook kernel. Start with [custom operators](custom_op.en.md) for background on `jt.Function`.

When installing Jittor from the repository root, use the `.[triton]` extra to include the Triton version selected by this checkout. This exercise uses Triton 3.9.0. The CPU edition needs only Jittor and NumPy.

## Build an independent reference

At row i and column j, `y[i, j] = max(x[i, j] + b[j], 0)`. The input has five rows and 53 columns, while the bias contains just 53 values. All five rows contribute to the same bias in a given column. Call the upstream gradient g and use derivative zero where the sum equals zero.

- The input gradient multiplies g by the positive mask and keeps shape `(5, 53)`.
- The bias gradient sums the input gradient over rows and has shape `(53,)`.

<!-- cell:1 -->

Set the top-left entry to exactly cancel its bias and exercise the zero case. Positive and negative upstream values help catch implementations that mistakenly return only the mask.

## Check the math with native operators

The scalar loss `sum(y × upstream)` has exactly the requested derivative with respect to y. Check every shape and element. Verify the synchronized storage location before reading the values back to the host.

<!-- cell:2 -->

## Find the valid length of the last tile

View the contiguous matrix as 265 values in row-major order. Each Triton program handles 128 positions. The first two programs cover indices zero through 127 and 128 through 255. Only indices 256 through 264 are valid in the last program. For positive n, round up the number of programs using integer arithmetic.

<!-- cell:3 -->

At length 256, the last tile has 128 valid positions. Using only the remainder would give zero in that case.

## Implement the CUDA kernel

The remaining three steps require Triton. `tl.program_id(0)` selects the tile and `tl.arange` generates offsets within it. The column number is the linear index modulo the column count, so the bias comes from `B + index % C`. Use the same valid-position mask for all loads and stores.

<!-- cell:4 -->

## Connect the kernel to automatic differentiation

A `TensorSpec` in the output pointer position describes the result. Jittor allocates the tensor and tracks input dependencies. The kernel uses linear offsets, so make both inputs contiguous first. Transposed or strided inputs may require a copy.

The output is positive exactly where the biased input was positive, so saving the output suffices to recover the backward mask. Return the gradients in the same order as the two inputs of `execute`.

<!-- cell:5 -->

## Check the CUDA results on the same inputs

Create the inputs again in a CUDA scope. The output and both gradients must reside on the device and match the NumPy reference. If only the bias gradient is wrong, check the summation axis. If only lengths that are not multiples of 128 fail, inspect the final tile first.

<!-- cell:6 -->

These checks establish correctness. To evaluate performance, measure your actual inputs, separate the first compilation from repeated execution and account for any copies needed to make inputs contiguous.
