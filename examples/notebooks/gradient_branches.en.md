# Inspect gradients and snapshots in a branched model

A shared feature feeds a main objective and an auxiliary task. Should the auxiliary loss update the earlier feature layer? Work through two numbers by hand and then try `clone` and `detach`. The forward losses can be identical even when the backward updates differ.

Use a CPU and Jittor’s Torch compatibility layer. Review the chain rule in [automatic differentiation](autograd_details.en.md), then set up the [Torch API](torch_compat.en.md) and run in a fresh process or kernel.

## Start by adding the gradients of two branches

Start with `x = [1, -2]` and features `h = 2x = [2, -4]`. The main loss sums the squared features. The auxiliary loss sums the features and multiplies by three. Their contributions at the shared features are `2h` and `[3, 3]`, giving `[7, -5]`. Multiply by two again when propagating back to the input.

The input `x` is a leaf tensor requiring gradients. Call `h.retain_grad()` before the backward pass to inspect the intermediate gradient as well. In a real model retain only the gradients you plan to inspect to limit memory use.

<!-- cell:1 -->

Expect `[7, -5]` followed by `[14, -10]`. Retaining an intermediate gradient and retaining the graph for repeated differentiation are separate options. Each experiment here uses a fresh forward pass.

## Keep the loss value and change the auxiliary gradient

Change only the input of the auxiliary branch. Use a new leaf with the same values each time so gradients from one trial cannot accumulate into the next. The main branch always reads the original features.

<!-- cell:2 -->

| Auxiliary input | Total loss | `h.grad` | `x.grad` |
|---|---|---|---|
| `h.clone()` | 14 | `[7, -5]` | `[14, -10]` |
| `h.detach()` | 14 | `[4, -8]` | `[8, -16]` |

The main loss is 20 and the auxiliary term is −6. The linear auxiliary term makes the derivatives easy to check. `clone()` copies values and keeps a gradient path back to the features. `detach()` makes the auxiliary branch treat the input as a constant. Parameters inside that branch can still learn from the auxiliary loss.

## Check storage sharing before editing a cache

`detach()` still shares storage after the gradient path is cut. Use a fresh tensor to demonstrate an in-place write. To save the pre-write values, detach, clone and wait for the copy with Jittor’s `sync()`. In the current compatibility layer, writing through another detached view before a pending copy executes can make the copy read the modified values.

<!-- cell:3 -->

The original now reads `[8, -4]` while the completed snapshot still reads `[2, -4]`. This synchronization establishes the boundary before a write. Ordinary forward computation does not require synchronizing every copy. Also avoid overwriting values needed for a backward pass.

## Start a new gradient path at the current features

Suppose you want to hold the feature extractor fixed and study the sensitivity of the auxiliary loss to its input. Detach and copy the features, then use `requires_grad_()` to start a new gradient path at the copy.

<!-- cell:4 -->

The new leaf receives `[3, 3]` and the original input has `grad` equal to `None`. The input is disconnected from this loss. A computed gradient containing zeros can mean something else, such as the derivative of a square at zero.

## Turn off gradient recording for metrics

A metric computed for logging usually does not participate in optimization. Limit `no_grad()` to that part of the computation and keep the training loss differentiable. Read one scalar with `item()` or detach a gradient, move it to the CPU and read it as a NumPy array.

<!-- cell:5 -->

The metric is five and the input gradient is `[2, 2]`. To investigate a real model, choose a shared feature, record each branch’s gradient separately and compare their sum with the joint gradient on the same batch. Hold random augmentation and dropout masks fixed so the forward computations match.
