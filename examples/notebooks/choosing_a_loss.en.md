# Choose a loss for classification, tagging or regression

A photo shows a red bird. Your model produces three scores. For a species classifier the scores compete. For the tags “bird”, “car” and “red”, the first and third answers can both be true. The same output tensor can require different target formats, losses and prediction rules.

Run the lesson on a CPU. Verify the losses by hand and with NumPy, then compare gradients for small and large errors. Start with [your first training run](getting_started.en.md) if training loops are new to you.

| Model question | Model output | Target | Starting point |
|---|---|---|---|
| Which single class fits each image? | `(N, C)` raw scores | `(N,)` integer class IDs | `nn.CrossEntropyLoss` |
| Which tags apply? | `(N, C)` raw scores | `(N, C)` floats | `nn.BCEWithLogitsLoss` |
| What is the value? | `(N, 1)` | `(N, 1)` floats | `nn.MSELoss` or `nn.L1Loss` |

## Compare the target formats

`N` is the batch size and `C` is the number of classes. Raw scores, or logits, can be any finite real numbers. The two single-class targets are zero and one. In the multi-label targets, tags zero and two both apply to the first image.

<!-- cell:1 -->

## Single-class predictions depend on relative scores

Cross entropy takes raw scores and computes the negative log probability of the target class. Set `reduction="none"` to inspect each image. For the first row `[2, -1, 2]`, subtract two from every score and exponentiate. The target probability is `1 / (2 + exp(-3))`.

<!-- cell:2 -->

Expect about `[0.7177, 0.0949]`. Two classes tie for the top score on the first image, leaving substantial uncertainty. Adding ten to every score preserves relative differences and the loss. Pass linear outputs directly to cross entropy for training. At inference choose a maximum along the class axis.

## Make a separate decision for every tag

Binary cross entropy has a target for each position. `BCEWithLogitsLoss` handles the sigmoid internally and takes raw scores. A probability threshold of 0.5 is equivalent to a score threshold of zero. Verify each term with NumPy’s `logaddexp` to avoid directly exponentiating large scores.

<!-- cell:3 -->

The loss retains shape `(2, 3)`. Adding ten to every score turns negative scores positive and increases the loss for absent tags. For one binary decision, scores and targets can both have shape `(N, 1)`. If the input already contains probabilities, use `nn.BCELoss`.

## What goes in the denominator after weighting?

Use weights one, three and two. For the single-class task, the selected weights are one and three, giving a denominator of four. For tagging, `pos_weight` scales only positive terms. The default mean still divides by all six positions.

<!-- cell:4 -->

The two results are about 0.2506 and 0.2836. These values answer different questions, so comparing their magnitudes cannot tell you which objective is better. Inspect individual terms and targets before checking the denominator.

## Check regression shapes before looking at outliers

Each example has one prediction. Subtracting a `(2,)` target from a `(2, 1)` prediction broadcasts to four differences. Reshape the target into a column to compare corresponding pairs only. The two errors are 0.5 and five.

<!-- cell:5 -->

The three columns show squared error, absolute error and smooth L1. Let `d` denote absolute error. With `beta=1`, smooth L1 uses `d² / 2` for `d < 1` and `d - 0.5` above that range. The second row has a squared error of 25.

## Compare one backward pass

Average each column and differentiate with respect to the two predictions. Both predictions exceed the targets, giving positive gradients. A gradient descent step would move the predictions down.

<!-- cell:6 -->

Squared error gives gradients of 0.5 and five, so the larger error receives a stronger correction. Absolute error gives 0.5 for both. Smooth L1 keeps the large-error gradient at 0.5 and reduces the small-error gradient to 0.25. To exclude padding, continue with [variable-length batches](variable_length_batches.en.md).
