# Write a custom operator and its backward pass

You will compile a short CPU loop, give a second kernel a derivative, and check that an optimizer can use it to move a parameter. The main examples need Jittor, NumPy, and a working C++ compiler. They use small arrays with known answers. The final two examples cover optional CUDA and native C++ extensions. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Declare the shape before writing the loop

First consider whether existing tensor operations can express the computation. Their derivatives are already available, and Jittor can fuse compatible operations. Reach for `jt.code` when you want a native implementation. You provide an output shape and dtype, the input tensors in order, and source for the backend on which the operator will execute.

<!-- cell:2 -->

The input has shape `(8,)`. Jittor supplies the typed input pointer `in0_p`, output pointer `out0_p`, and first input dimension `in0_shape0`. The CPU loop visits each of the eight positions and adds five. Reading the output requests execution, so this is also where a new kernel may incur compilation time. The NumPy comparison checks every position. If compilation fails on an identifier such as `in0_num`, check the generated names. For this one-dimensional loop the length is `in0_shape0`. For a matrix the first dimension alone counts only the rows.

<!-- cell:3 -->

The two-output example builds a `(2, 3)` matrix and declares one shape and dtype for each result. The flat offset `i * in0_shape1 + j` accounts for the column position in row `i`. The kernel writes double the input to `out0_p` and its negative to `out1_p`. Unpack the results in that same order and compare each with an independent expression.

## Give the operator a derivative

Suppose a training loss includes the sum of `3 * v`. Increasing either entry of `v` by one increases the sum by three, so the gradient should be `[3, 3]` at `[1, 2]`. Predict the forward output and compare the reported gradient with that derivative.

<!-- cell:4 -->

Jittor can see the graph edges around `jt.code`, but the supplied forward source defines no derivative for the edge through the kernel. The resulting zero gradient in this example would prevent a parameter upstream of this path from receiving its contribution to the loss gradient. Test derivatives explicitly as soon as a kernel participates in training.

<!-- cell:5 -->

`Square.execute` saves the input needed during differentiation. Its `grad` method receives the derivative of the loss with respect to the output, then multiplies it elementwise by the local derivative `2 * x`. For the sum used here the incoming derivative is one at every position. Checking `[1, 4, 9]` and `[2, 4, 6]` verifies both directions. For a multi-input function return the input derivatives in argument order.

<!-- cell:6 -->

The layer has a single trainable weight `w`. For the sample value 2 its scalar objective is `(2w)²`, with minimum at zero. The test compares the weight and objective before and after 20 optimizer steps. This example uses one element even though the sample has shape `(1, 1)`. The `Square` loop shown above visits only `in0_shape0` entries. Extend its indexing before trying it on a general matrix, then test a non-square shape such as `(2, 3)` so a partially written output is easy to detect.

## Supply a CUDA implementation

The next optional cell defines a doubling operation with separate CPU and CUDA sources. Defining the Python function alone does not compile or run the CUDA kernel. To exercise that path, use a CUDA-enabled installation, select CUDA, call the function on a nonempty vector, and fetch the output for comparison with twice the input.

<!-- cell:7 -->

The GPU launch covers `in0->num` elements using blocks of 256 threads. Rounding the block count up can create threads beyond the final element, so each thread checks its index. A vector of length 257 exercises this boundary. The launch-error check catches invalid launch configurations. Fetching the result also waits for execution and lets you check individual values. The CPU branch here assumes a vector.

## Define a full C++ operator

For control over output creation, native state, and code specialization, `jt.compile_custom_op` accepts a C++ declaration and implementation. The following optional example compiles a generator with no input tensors. `create_output` declares its output, and `jit_prepare` binds the C++ type `T` to the requested dtype. Here `warp=False` tells the compiler helper that the strings already supply their own includes and namespace wrapper.

<!-- cell:8 -->

The CPU branch writes the flat index. The CUDA branch deliberately negates it to make backend selection visible. Requesting `(3, 4, 5)` yields 60 entries, so the CPU sequence ends at 59 and the CUDA sequence at −59. The following optional cell invokes the compiled operator and checks its flattened result, including the CUDA branch when available. Check the allocation before `numpy()` returns a host array that you can slice and print.

<!-- cell:9 -->

**Try it.** Return to `Square` and differentiate a *weighted* sum of its outputs. Choose different weights for each element and calculate the expected gradient by hand. This check catches a backward rule that returns `2 * x` but forgets to multiply by the incoming `grad_output`. For more on how Jittor combines the surrounding derivatives, continue to [Automatic differentiation](autograd_details.en.md).
