# Build a convolution from meta-operators

A convolution needs to answer two indexing questions. Which input pixel belongs to this window, and which entries should contribute to the same output value? You will express those choices in Jittor, compare the result with `nn.Conv2d`, and find the window coordinates in the generated CPU kernel. The examples require Jittor and NumPy and generate all their inputs locally. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Read, transform, and accumulate

![Reindexing, elementwise operations, and reductions form the building blocks for layers and models](figs/mop.svg)

A **reindex** maps each output position to an input position. Several output positions can read the same input, as happens when broadcasting a vector across the rows of a matrix. An **elementwise operation** transforms values at corresponding positions. A **reindex-reduce** maps contributions to output positions and combines the values that land in the same position. A sum over channels is one example. Composing these operations leaves the indexing and arithmetic visible to the compiler and to automatic differentiation.

Start with matrix multiplication. For `A` of shape `(n, m)` and `B` of shape `(m, k)`, imagine all the products `A[i, j] * B[j, t]` arranged on a grid of shape `(n, m, k)`. Broadcasting repeats each entry of `A` across `t` and each entry of `B` across `i`. Summing over `j`, axis 1, leaves a grid of shape `(n, k)`.

<!-- cell:2 -->

For these inputs the result should have shape `(3, 5)`. The printed maximum absolute difference checks all 15 entries against `jt.matmul`. A zero means every entry matched in this run. Other floating-point implementations can use a different accumulation order.

## Describe a sliding window

Our image layout is `(batch, height, width, channels)`, or NHWC. The weights have layout `(kernel height, kernel width, input channels, output channels)`. We use a stride of one and include only windows that fit completely inside the input. As in `nn.Conv2d`, the window and weights are multiplied in matching order without reversing the weights.

<!-- cell:3 -->

The seven logical axes describe a batch, output row, output column, kernel row, kernel column, input channel, and output channel. Read `i1+i3` aloud as “the top of the window plus the row within it.” The same rule gives the column `i2+i4`. Each weight is shared across batches and output locations. Summing axes 3, 4, and 5 collects the entire window into one number per output channel.

<!-- cell:4 -->

For an 8 × 8 image and a 3 × 3 kernel, the window can start at six rows and six columns. Two images and four output channels therefore produce `(2, 6, 6, 4)`. To debug an indexing error, start at output row and column zero. For channel zero, the first product should use the top-left pixel and the top-left weight for that channel.

## Test the values and derivatives

Give the built-in convolution exactly the same image and weights. Its input layout is NCHW, and its weight layout puts output and input channels first. Zero the bias so both layers compute the same expression, then restore the reference output to NHWC before subtracting.

<!-- cell:5 -->

The assertion permits a maximum absolute error below `1e-4` on this small example. If it fails, inspect the transpositions, the bias, and the axes of the reduction. Swapping two equal-sized axes can preserve the shape while changing almost every value.

<!-- cell:6 -->

A pixel may contribute to several overlapping windows. During differentiation, its gradient receives a sum of contributions from those windows. A shared filter weight likewise receives contributions from many locations. The example differentiates a scalar sum and checks that both resulting gradient arrays have the expected shapes and contain nonzero values. For a stronger test of a variant, compare the gradients with those of a reference on the same inputs.

## Find the window in the generated code

The following optional interactive cell displays the installed `reindex` documentation. Consult it when changing the index expressions or handling coordinates outside the input.

<!-- cell:7 -->

Imagine executing the seven-axis expression literally. Materializing the expanded pixels alone would require `Kh * Kw * C` entries per output value. A fused loop can read one pixel and one weight, multiply them, and accumulate directly into an output. Inspect the compiled operator to see whether that happened for this graph.

<!-- cell:8 -->

The report entry contains `reindex`, a binary multiply, and a reduction in the same key. The cell temporarily requests shape specialization. It inspects the particular kernel generated for these inputs. The source path in that entry lets you trace the high-level window expressions one step further.

<!-- cell:9 -->

Locate the macros for the row and column offsets, the multiply, and the reduction. These correspond to the three operations in the Python definition.

<!-- cell:10 -->

The final experiment uses eight 32 × 32 images, 16 input channels, and 64 output channels. Both timed functions fetch a result after warming up. Record your CPU configuration and available acceleration libraries before interpreting their relative times. The advantage of the indexing formulation is that you can change the window itself while retaining differentiation and the opportunity for fusion.

**Try it.** Use a rectangular 2 × 3 kernel. Predict both output dimensions, change the reference kernel size to match, and repeat the numerical comparison. Distinct height and width make axis swaps easier to spot. For kernels that need native C++ or CUDA, continue to [Custom operators](custom_op.en.md).
