# Train your first classifier on two clusters of points

Predict which cluster a point belongs to from its two coordinates. Generate data locally, train a classifier, evaluate it on new points, and reload its weights for inference. You only need a CPU. Follow the [installation guide](../../docs/getting-started/installation.en.md) for Jittor 2.0 and run the cells in order in a fresh process. The seed keeps the initial weights comparable when you experiment with learning rates.

<!-- cell:1 -->

## 1. Turn individual samples into batches

Each point is a noisy observation around either `(-1, -1)` or `(1, 1)`. Its label is the integer 0 or 1. Different random seeds keep evaluation data separate from training data. The dataset returns one point and label per index. Native Dataset iteration assembles batches automatically. Shuffle the training set, but keep validation order stable so you can inspect individual errors.

<!-- cell:2 -->

The first batch has 16 rows with two coordinates each. Its labels form a vector of length 16. The 128 training examples form eight batches, so `len(train)` returns 8.

## 2. Produce one score per class

A linear layer maps two coordinates to eight features. ReLU clips negative values to zero. A second layer assigns two scores. The input width counts coordinates; the output width counts classes. Adding a third class changes the output layer and data generation, not the coordinate count.

Construct the layers once so calls share parameters. Define the computation in `execute` and invoke the model as `model(x)`.

<!-- cell:3 -->

## 3. Measure accuracy on held-out points

Measure a baseline before training. Native `jt.argmax` returns both the indices and values of the largest entries. Taking indices along dimension 1 chooses a class for each example. Dimension 0 would select one example for each class.

`eval()` selects evaluation behavior; `no_grad()` avoids building a backward graph. Dividing the total number of correct predictions by the number of examples gives smaller final batches the right weight.

<!-- cell:4 -->

## 4. Update the weights

Cross entropy takes raw scores and integer labels. It handles normalization, so do not apply softmax first. Native `optimizer.step(loss)` computes gradients and updates weights. Call `train()` at the start of each epoch to leave evaluation mode. This example reads loss after every batch. For larger workloads, read less often to reduce synchronization.

<!-- cell:5 -->

After 40 updates, at least 95% of validation points should be classified correctly. The clusters are well separated. If accuracy starts high by chance, also check whether loss decreases.

## 5. Reload and predict

Load the weights into a new instance. Compare the scores as well as the predicted labels: different scores can yield the same class. The temporary directory is removed automatically. Choose a persistent path in an application. To resume training, also save the [optimizer and training progress](checkpointing.en.md).

<!-- cell:6 -->

## 6. Experiment

- Increase noise from 0.3 to 1.0 and restart from the first cell. Replace the low-noise accuracy assertion with a measurement. Why might a larger model struggle to reach 95% when the clusters overlap?
- Change the batch size to 8. Predict how the first batch shape, checks and number of updates per epoch change.
- Continue with [data loading](data_pipeline.en.md) and [residual networks](resnet_training.en.md) to work with images.
