# Defining and training a model

Fit the curve $y=x^2$ using a network that sees only pairs of inputs and targets. You will trace the shapes through two linear layers, inspect the parameters given to the optimizer, and check how closely the trained network follows the curve. The lesson uses NumPy, [Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html), and CPU-generated data. [Working with Vars and operators](basics.en.md) covers the tensor operations used here.

## Map one input feature to one prediction

<!-- cell:1 -->

Define the layers as attributes in the constructor of an `nn.Module`. Put the computation in `execute`, which Jittor calls when you write `model(x)`. Each row of the input carries one feature. For a batch of three, the first linear layer changes `(3, 1)` to `(3, 16)`. The tanh activation acts on each entry and preserves that shape. The final linear layer returns `(3, 1)`, one prediction per example.

Why include the activation? Composing two affine functions gives another affine function. An affine function has a constant slope, while the slope of a square changes across the interval. Applying tanh to the hidden units gives the second layer nonlinear features it can combine to approximate that curvature.

## Check what the optimizer can update

<!-- cell:2 -->

Expect two weights and two biases. The first weight has shape `(16, 1)` and the second has shape `(1, 16)`. The activation has no trainable entries. Use `named_parameters()` to trace a tensor back to its layer, `parameters()` to supply the optimizer, and `state_dict()` to collect named state for a checkpoint.

<!-- cell:3 -->

A forward computation can use a layer even when traversal of the model misses it. This example iterates through a regular Python list, so those layers participate in predictions. Inspect the printed parameter names. Only the head appears, which means an optimizer built from this model's parameter list would leave both list entries at their original values.

<!-- cell:4 -->

`nn.ModuleList` gives the hidden layers registered names and still allows a Python loop in `execute`. Use `nn.Sequential` when the intended operation is to pass each layer's output directly to the next. After changing the architecture, inspect the names again before constructing an optimizer.

## Choose a target and a loss

<!-- cell:5 -->

The input and target are both float32 columns with 64 rows. Matching their shapes ensures the squared error compares each prediction with the target from the same row. Mean squared error averages those differences after squaring them, producing a single objective for Adam to minimize. Setting seeds lets the next experiment start from the same model and use the same examples.

<!-- cell:6 -->

At each step, recompute predictions with the current parameters. `optimizer.step(loss)` differentiates that loss, applies the Adam update, and clears the accumulated gradients for the next step. The logged loss describes the forward pass that supplied this update. To measure the effect of the very last update, run the forward calculation once more. The first evaluation can take longer while Jittor compiles the operators.

## Expose the gradient calculation

<!-- cell:7 -->

A second training run uses the same initialization, data, learning rate, and number of steps. It spells out the boundary between clearing accumulated gradients, computing fresh ones with `optimizer.backward(loss_b)`, and applying them with `optimizer.step()`. This gives you a place to inspect the gradients before the update. The final comparison checks that both loops produced the same last forward loss within the stated tolerance. If you intend to accumulate several microbatches, keep the gradients between their backward calls and step once after the group.

## Examine predictions in the units of the target

<!-- cell:8 -->

Call `model.eval()` to select evaluation behavior for layers that depend on mode, such as dropout. Use `jt.no_grad()` when evaluating predictions so the computation does not retain gradient history for training. Return to `model.train()` before resuming training.

The maximum absolute error answers a concrete question about the least accurate prediction in these 64 rows. Correlation measures whether predictions track the variation of the targets. Even a systematically rescaled curve could correlate well, so also inspect the prediction-target pairs and their error. These results cover the training inputs.

**Try it.** Evaluate a new grid of evenly spaced points from −1 to 1. Compare the predictions at opposite inputs, where the square should have equal values. Where is the error largest? Use [Automatic differentiation](autograd_details.en.md) to examine an update in detail or [Saving and resuming training](checkpointing.en.md) to keep the fitted model.
