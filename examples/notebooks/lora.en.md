# Fine-tune a network with low-rank adapters

Suppose you have a trained network and want to adapt it to a related task. With full fine-tuning, Adam tracks two moment estimates for every parameter it updates. Low-rank adaptation (LoRA) freezes the original weights and trains two smaller matrices per selected layer. Here you'll build that layer, check which weights actually change, and measure how the choice of rank affects a new regression task.

The notebook runs on CPU with Jittor and NumPy. It generates its own training data and pretrains a small network locally. The final cell also uses Jittor's matching Torch compatibility package. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Start from the pretrained prediction

For a linear layer with weight $W$ of shape $(d_{out}, d_{in})$, choose a rank $r$, a matrix $A$ of shape $(r, d_{in})$, and a matrix $B$ of shape $(d_{out}, r)$. The effective weight is $W + (\alpha/r)BA$. The product has the same shape as $W$, while its two factors contain only $r(d_{in}+d_{out})$ trainable entries.

For a batch stored in rows, the adapter first projects the inputs down to $r$ features and then back up to the output width. In the cell below, eight inputs of width 64 pass through a rank-four branch with intermediate shape `(8, 4)`. Set $B$ to zero so this branch initially contributes zero for every input. A random $A$ gives $B$ a signal to learn from on the first backward pass.

<!-- cell:2 -->

The equality check compares the wrapped layer with the original layer on the same input. Its target is the original layer's **output**. The scaling factor is 2 here and also applies to the update when you later merge the weights.

## Count trainable parameters and test the freeze

<!-- cell:3 -->

A dense 64-by-64 layer has 4,096 weight entries and 64 biases. The rank-four adapter trains 512 entries. Both the base weight and bias have stopped gradients, and the optimizer receives only parameters returned by `trainable`.

<!-- cell:4 -->

A NumPy copy preserves the values from before the optimizer step. The printed comparisons check that the base weight and bias stayed exactly equal and that the zero-initialized factor moved. If the loss changes but you suspect accidental full fine-tuning, repeat these checks after one update. A parameter count alone cannot identify which weights changed.

## Adapt a model to a rotated target

Each batch contains 32-dimensional input vectors. The source target is the input multiplied by a fixed matrix. The new task rotates two coordinates of that output through 45 degrees. Pretrain the `32 → 64 → 32` network on the source, then save its weights and reserve 512 target examples for evaluation.

<!-- cell:5 -->

<!-- cell:6 -->

The unmodified network's mean squared error on the target is the cost of doing nothing. Keep those evaluation inputs and targets fixed while you train on fresh batches. Otherwise, differences between evaluation batches could obscure the effect of the adapter.

<!-- cell:7 -->

Both linear layers now have rank-four adapters. Each layer trains $4(32+64)=384$ entries, giving 768 trainable parameters in total. Compare the adapted model's evaluation loss with the frozen baseline. The printed ratio divides the baseline loss by the adapted loss, so a value above one means the adapter improved the fit.

## Choose a rank for this task

Each run below starts from the same pretrained base weights and uses the same held-out evaluation batch. The training batches and initial adapter factors are sampled anew. Read the parameter count and the evaluation error together.

<!-- cell:8 -->

<!-- cell:9 -->

Rank one trains 192 parameters across the two layers. The first assertion asks for at least a twentyfold reduction in error relative to the frozen baseline, with a strict inequality. The second allows the rank-16 error to exceed the rank-one error by up to 0.001. It does not require a uniformly improving curve. Here the change to the target map is confined to a two-dimensional plane. A small rank that works for this rotation may be insufficient for a task that changes many independent directions.

## Merge an adapter for inference

After training, compute the dense update once, add it to the base weight, and retain the bias. The replacement is an ordinary linear layer. Capture reference predictions before replacing the layers and compare them on the same inputs afterward.

<!-- cell:10 -->

Reordering floating-point matrix products can change the last few digits, so the comparison uses a tolerance. If it fails, check the order of $B$ and $A$, the scaling factor, and the bias. Merging removes the two extra projections from subsequent forward passes. If several tasks share a base model, storing their factors separately lets you switch tasks without storing a full copy of the merged network for each one.

## Recognize the same construction in Torch-style code

<!-- cell:11 -->

In the Torch frontend, `requires_grad_(False)` freezes the base and `nn.Parameter` registers the factors. The adapter's `forward` implements the same two projections as the native `execute`. This cell reports trainable entries divided by **all entries in the wrapped layer**, including the adapter. The earlier native percentage used the original dense layer as its denominator.

To extend the experiment, apply independent rotations to several pairs of output coordinates. Retrain from the same base, repeat the rank sweep, and find the smallest rank that achieves your chosen held-out error. For a transformer, attention projections provide a natural place to try the same layer wrapper. [Build a transformer](transformer.en.md)
