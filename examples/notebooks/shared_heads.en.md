# Train two prediction heads on shared features

One input needs two predictions. The tasks share a feature layer but have separate output layers. How can you check that both update the shared weights? Build a small model with Jittor’s Torch API, work out the intermediate gradients and verify which weights the optimizer changes.

Run in a fresh process or kernel. See [Using the PyTorch API with Jittor](torch_compat.en.md) for setup. The model and inputs use the CPU. If you are new to backward passes, start with [gradients in a branched model](gradient_branches.en.md).

## Name the heads and check parameter registration

`project` maps two inputs to four values. `F.glu` splits them in half and uses the second half to control how much of the first passes through. Both heads read the same features. `ModuleDict` gives the heads distinct names and parameters.

<!-- cell:1 -->

The three names correspond to the shared projection and the two heads. Each iteration constructs a new `Linear`. Storing the same layer under two keys would tie their weights. Use `Sequential` for a fixed chain, `ModuleList` for indexed access and `ModuleDict` for named tasks.

## Initialize the gates to 0.5

The input is `[2, 4]`. The first two rows of the projection copy the input and the last two produce zeros. Denote the halves by a and b. The GLU output is `a × sigmoid(b)`. Since `sigmoid(0) = 0.5`, the shared features should be `[1, 2]`.

<!-- cell:2 -->

The sum head gives `1 + 2 = 3` and the difference head gives `1 − 2 = −1`. Both heads take two features. If you change the feature width, make the projection output twice as wide so the split is even.

## Compute each head’s gradient and add the contributions

The targets are four and one. Weight the difference task by 0.5. Each head produces one number, so its mean squared error is simply its squared error. The total is `(3 − 4)² + 0.5 × (−1 − 1)² = 3`.

| Source | Derivative with respect to the score | Gradient with respect to features h after multiplying by the head weights |
|---|---|---|
| `sum` | `2 × (3 − 4) = −2` | `[-2, -2]` |
| `difference` | `0.5 × 2 × (−1 − 1) = −2` | `[-2, 2]` |
| Total | | `[-4, 0]` |

<!-- cell:3 -->

The second feature has zero gradient because the contributions cancel. If a gradient is zero, inspect each branch before concluding that a path was disconnected.

At the GLU input, multiplying by the gate value 0.5 gives `[-2, 0]` for the first half. For the second, multiply the upstream gradient by a and by 0.25, the sigmoid derivative at zero. This gives `[-2, 0]` as well. Concatenate the halves in their original order to obtain `pairs.grad`.

## Check the actual parameter update

Each row of the weight gradient equals the derivative for that output multiplied by the input vector. For example, the first row is `−2 × [2, 4] = [-4, -8]`. Save an independent array of the initial weights and calculate one SGD update with learning rate 0.01.

<!-- cell:4 -->

The first row changes from `[1, 0]` to `[1.04, 0.08]` and the third from zeros to `[0.04, 0.08]`. The latter will change the gate on the next pass. The second and fourth rows stay fixed on this step.

## Recompute the gates and loss

After `step()`, run a fresh forward pass on the same input. Use explicit slicing and sigmoid to check the result of `F.glu` independently.

<!-- cell:5 -->

The first gate rises from 0.5 to about 0.599 while the second stays at 0.5. The loss on this fixed input falls to about 1.2641. For real tasks, track each head’s metrics on independent validation data. When changing the auxiliary weight, inspect the primary metric and shared gradient as well as the total loss.
