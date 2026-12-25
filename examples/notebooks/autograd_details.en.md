# Automatic differentiation in a training loop

If a model parameter barely changes, inspect its gradient before changing the learning rate. In this lesson you will calculate a gradient by hand, reproduce it with `jt.grad`, and inspect the gradient an optimizer uses. You will also accumulate small batches and modify a gradient with a hook. The examples run on CPU with NumPy and [Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html).

## Differentiate a known function

<!-- cell:1 -->

The sum of the squares of 1, 2, and 3 is 14. Changing just the second input affects only the second square, whose derivative is twice that input. Applying the same reasoning to all three inputs gives `[2, 4, 6]`. The returned gradient is itself a Var with the shape of the input.

<!-- cell:2 -->

For a vector-valued expression, `jt.grad` sums the contributions of the output elements. For example, differentiating the vector of elementwise squares gives the gradient of the **sum** of those squares. If you want the influence of one chosen output on every input, select that output first. Repeating the calculation for each output gives the rows of a Jacobian.

## Trace a missing gradient

<!-- cell:3 -->

Both products have value 6 before summation. One uses `stop_grad()` to stop differentiation through the product. The other uses `detach()` to get a Var disconnected from the earlier history. When there is no remaining path from loss to target, native `jt.grad` can warn and return a zero gradient. A surprisingly flat gradient therefore deserves a connectivity check, especially if the derivative of a small example should be nonzero.

<!-- cell:4 -->

The no-gradient scope applies to the operations performed inside it. The numerical result survives leaving the scope, while its connection for differentiation has been suppressed. To obtain the original derivative, compute the product again with gradient recording enabled. Use this distinction when separating an inference metric from a training loss.

## Choose whether to reuse a graph

<!-- cell:5 -->

Native `jt.grad` defaults to `retain_graph=True`. Both calls can differentiate the same expression, giving the same answer. This matters when you want several derivative queries for one forward pass.

<!-- cell:6 -->

Passing `retain_graph=False` lets the backward pass release history. Trying to differentiate through the released graph again can raise the error shown here. For a new training step, recompute the loss from the current parameter values. Keeping a graph across updates also consumes memory and ties the objective to an earlier forward computation.

## Inspect the gradient used by an optimizer

<!-- cell:7 -->

A linear layer maps a `(2, 2)` batch to `(2, 1)`. Its weight has shape `(1, 2)`, so its gradient should have two components. Native Jittor provides a functional interface through `jt.grad` and an optimizer interface through `opt_grad`. Looking up `weight.grad` on a native Var produces a diagnostic that points to the optimizer interface.

<!-- cell:8 -->

First compute the loss, then ask the optimizer to run backward. Only then does a fresh optimizer have gradients to return for its parameters. Inspect `model.weight.opt_grad(optimizer)` before taking the step. Use the same optimizer instance that ran backward. A newly constructed optimizer over the same model has separate buffers.

<!-- cell:9 -->

Without a parameter update between backward calls, the same batch gives the same gradient. Two backward calls in one accumulation period therefore produce twice the single-call result. The NumPy copies freeze the observations so that later operations cannot change the values being compared. Use `zero_grad()` when you want to discard an accumulation and start a new one. The standard optimizer step also clears gradients after it updates the parameters.

<!-- cell:10 -->

Here four contributions come from the same small batch, making the scaling easy to check. Each computes one quarter of a mean loss, so summing their gradients recovers the gradient of the original mean. The same reasoning applies to splitting a batch into equally sized pieces. For uneven pieces and a per-example mean loss, weight each piece by its fraction of the total example count. Apply the parameter update after the last piece.

## Differentiate a gradient and inspect a hook

<!-- cell:11 -->

For the cubic at 3, the first derivative is $3z^2=27$ and the second is $6z=18$. Keeping the first derivative as a Var lets the second derivative follow its dependence on the original input. Converting it into a Python number between the two calls would discard that connection.

<!-- cell:12 -->

A hook sees the gradient arriving at the Var where you registered it. Returning twice that gradient changes what propagates to earlier inputs. Returning `None` lets it pass unchanged. In the second case, the hook on the squared vector sees ones from the sum, and the square's own derivative then multiplies those ones by twice the input.

**Try it.** For the first example, replace the sum with a mean. Predict how every gradient changes before rerunning the cell. Then use a hook to inspect the gradient arriving at the vector of squares. Continue with [Defining and training a model](example.en.md) to see where the optimizer update fits in a full training run.
