# Choose a mixed-precision level by measuring its effects

Suppose a training step spends most of its time multiplying matrices. You would like to use half precision there, but the step also evaluates exponentials and accumulates many small contributions to its loss. Which parts of the calculation will actually change? You will build a table of output dtypes, locate a concrete overflow boundary, and compare two short training runs with identical starting conditions. All examples use CPU and locally generated inputs. They require Jittor and NumPy. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Inspect the graph one operation at a time

`jt.flags.auto_mixed_precision_level` selects a policy that influences operations as you construct a graph. `amp_reg` exposes the underlying bit mask. Use a fresh session with the default level for this notebook. Each experiment resets the level to zero in a `finally` block. In an application that already uses a precision policy, save its previous setting and restore it when leaving a temporary experiment.

<!-- cell:2 -->

Read across one row at a time. The probes include creation from float32 NumPy data, an elementwise multiply, a reduction, `exp`, `log`, and five common layer operations. The matrix products use 8 × 8 matrices. The convolution and batch normalization take a batch of two 8 × 8 images with three channels. In the printed table, `f16` and `f32` abbreviate the output dtypes. A layer can perform several internal operations, so its output dtype answers only what precision reaches the next layer.

Use level 0 as the reference. At level 4, look for half-precision outputs from matrix multiplication, convolution, batch normalization, the linear layer, and `log` for these inputs. At level 5 the effects extend to array creation, elementwise multiplication, summation, and softmax in the probe. Compare `exp` across levels 5 and 6. It is one of the last operations in this group to give up float32 range. Repeating the probe with your own model's operand dtypes is more informative than assuming every call with the same function name produces the same dtype.

## Find the first overflowing exponential

<!-- cell:3 -->

The largest finite IEEE float16 value is 65,504. Its natural logarithm is about 11.09, so `exp(11.5)` already exceeds the finite output range. Floating-point range matters even when the input itself fits easily in half precision.

<!-- cell:4 -->

The four inputs span this boundary. Check the last two entries in each row and match any infinities to the `exp` dtype in your table. The assertions require all four outputs to be finite at level 4 and at least one to overflow at level 6. If an unrelated model begins producing infinite losses, a similar probe just before and after a suspect operation can locate where the first nonfinite value appears.

<!-- cell:5 -->

Softmax gives a different result on similarly large logits. Subtracting a row's largest finite logit from every entry leaves the probabilities unchanged. It also makes the largest input to the exponential zero, so its exponential is one. Inspect the four probabilities at each level and check that the largest logit still receives the largest probability. Stable softmax needs finite inputs. If a preceding matrix product already overflowed, inspect that product before drawing conclusions from this experiment.

## Compare the parameter updates

<!-- cell:6 -->

The model maps 16 features to 64 hidden units and then to eight outputs. Both runs use the same 32 input-target pairs and reset the random seed for initialization. Parameters and data are created at the default level before the policy is set for the forward passes. The function records eight losses, the first weight matrix's dtype, and the final model output dtype. This setup lets you distinguish the precision used to store an updated weight from the precision of an activation.

For the level-4 run, the checks require float32 weights, float16 model output, a decreasing loss from the first to the final step, and a trajectory close to the full-precision reference. Keeping weights in float32 allows small optimizer updates to accumulate. Near a weight of one, adding `0.0001` to a float16 weight can round back to one. The same increment can change a float32 weight. Matching a short trajectory on this problem is a starting point for deciding what tolerances and validation metrics to use in a longer run.

## Apply the policy to your workload

Start with level 0 to establish reference values. Try level 4 when matrix or convolution kernels dominate, then compare intermediate dtypes, losses, and task-level quality. Levels 5 and 6 warrant additional range checks. In particular, inspect the inputs to exponentials and the outputs of long reductions. The CPU examples establish dtype and numerical behavior for these graphs. Measure memory and steady-state time on the actual training device to determine the performance effect. [Profiling](profiler.en.md)

If you enter through the Torch compatibility layer, read the warning for a `torch.autocast` region requesting `bfloat16`. On this path an all-float32 region can compute in float16, while existing bfloat16 operands can change that choice. The two formats have different exponent ranges. Check the dtypes and range of the operation your port depends on. [Running Torch ecosystem code](torch_ecosystem.en.md)

**Try it.** Add inputs `11.0`, `11.05`, and `11.1` to the exponential probe. Predict which outputs remain finite at level 6. Then increase the number of optimizer steps with all other settings fixed and find the largest loss difference between the float32 and level-4 runs.
