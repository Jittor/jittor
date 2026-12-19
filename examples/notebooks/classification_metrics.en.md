# From classification scores to a confusion matrix and F1

A classifier gets four out of seven examples right but never recognizes the third class. Overall accuracy alone gives little guidance on where to look for problems. Use the Torch API to turn fixed model scores into predictions, a confusion matrix and per-class metrics. Finally check that changing the batch size leaves evaluation unchanged.

This CPU lesson uses NumPy and Jittor’s Torch compatibility package. Start a fresh Python process or notebook kernel. See [Using the PyTorch API with Jittor](torch_compat.en.md) for setup.

## Fix the inputs and check a row by hand

Each row represents an image and each column holds a raw class score. Each image has one correct class, indexed from zero. For example, the fourth image has scores `[1, 4, 0]`. Its prediction is class one, while the true label is zero.

<!-- cell:1 -->

Expect predictions of shape `(7, 3)` and labels of shape `(7,)`. An extra singleton axis on the labels can turn the comparison into a `(7, 7)` matrix. Check shapes before counting matches.

## Find the winning index along the class axis

`argmax(dim=1)` picks a winning class for each example. You can skip softmax when only the class index matters because it preserves score order mathematically. To retrieve the winning score too, use `torch.max(scores, dim=1)` for both `values` and `indices`.

<!-- cell:2 -->

The result is `[0, 0, 0, 1, 1, 0, 0]`. Class two never appears. The next step distinguishes a missing class in the validation set from a class the model never predicts.

## Accumulate counts and divide once

A batch size of three gives batches of three, three and one. Count correct predictions and add one to the cell for each pair of true and predicted classes. `np.add.at` handles repeated indices correctly, including three increments of the same cell in the first batch.

<!-- cell:3 -->

The batch accuracies are one, one third and zero. Their unweighted average is about 0.444, giving the final image a third of the weight. Accuracy over individual images is `4 / 7 ≈ 0.571`. We read small arrays into NumPy for inspection. On large datasets, accumulate counts on the device first to reduce synchronization.

## Read rows and columns separately

<!-- cell:4 -->

| True class | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---|---|---|
| 0 | 3 | 1 | 0 |
| 1 | 1 | 1 | 0 |
| 2 | 1 | 0 | 0 |

The last row confirms one example of class two. The model labeled it as class zero. The empty last column means the model never predicted class two. Inspect that image, verify label mapping and preprocessing, then check the training count for the class.

## Compute precision and recall for each class

Let TP be the true positive count on the diagonal. Precision divides TP by the column total, the number of predictions for that class. Recall divides TP by the row total, the number of true examples of that class. Compute F1 directly as `2 × TP / (row total + column total)`.

If a class is never predicted, its precision denominator is zero. This example assigns zero to an undefined ratio and includes the class in the average. State that convention when reporting results.

<!-- cell:5 -->

The columns show true count, predicted count, precision, recall and F1. Class zero has five predictions, three of them correct, giving precision 0.6. There are four true examples of this class, so recall is 0.75.

## What do macro and weighted averages tell you?

Macro F1 gives equal weight to each class. Weighted F1 gives more influence to classes with more true examples. Evaluate with four other batch sizes and compare the complete confusion matrix.

<!-- cell:6 -->

Expect accuracy 0.571, macro F1 0.389 and weighted F1 0.524. For tasks where rare classes matter, inspect per-class recall and support as well. One example of class two is too little to tell how common this mistake is. See [splitting and reusing data](torch_data_split.en.md) for setting up separate training and validation sets.
