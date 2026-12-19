# Freeze a feature extractor, then fine-tune with parameter groups

Suppose you have a feature extractor and want to adapt it to a new prediction task. First train a new output layer, then fine-tune the existing features at a lower learning rate. Instead of downloading a pretrained model, start with an identity matrix. This makes it possible to check exactly which weights changed and by how much. This CPU lesson builds on [models and training](example.en.md).

## 1. Start from known weights

Each input has two features. The feature layer initially passes them through unchanged. The head must learn to combine them with weights `[2, -1]`. The four examples are positive and negative unit vectors along each axis. The head starts at zero, so all predictions are zero and the mean squared error is (4 + 1 + 4 + 1) / 4.

<!-- cell:1 -->

## 2. Choose the right control

| Goal | Operation | Scope |
|---|---|---|
| Evaluate a model | `model.eval()` | Switch the behavior of modules and their children, for example disabling dropout. Does not freeze parameters. |
| Skip recording a calculation | `with jt.no_grad():` | Applies to new work inside the scope, useful for inference. |
| Freeze a parameter | `p.stop_grad()` | Changes gradient tracking for the tensor. Calling train() does not unfreeze it. |

This model only contains linear layers, so switching modes does not change its forward formula. Compare the prediction and weight gradient flags. A temporary no-grad scope leaves the weights’ tracking state intact.

<!-- cell:2 -->

## 3. Train the head alone

Freeze each feature parameter. Calling `train()` on the model also changes its children. To preserve running statistics in a pretrained backbone with BatchNorm, call `eval()` on that backbone **after** setting the model to training mode. Here SGD receives only head parameters.

<!-- cell:3 -->

On these data, each update halves the distance from the head weights to the target. Two updates give `[1.5, -0.75]` and a loss of 0.15625. Comparing every entry with the frozen snapshot verifies what the loss curve cannot tell you.

## 4. Include the features in the next backward pass

Call [start_grad](../../docs/api/reference/var-start-grad.en.md) before the next forward pass. Use 0.01 for the features and 0.1 for the head. The first stage used SGD without momentum, so there is no momentum history to lose. Rebuilding Adam would reset its moments; plan the transfer of its state separately.

<!-- cell:4 -->

Read gradients between `backward` and `step`. The feature weights should equal the previous weights minus 0.01 times the gradient. That formula applies to this SGD configuration without momentum or weight decay. The new loss is approximately 0.11852.

## 5. Evaluate and experiment

<!-- cell:5 -->

The first two predictions should be about 1.565 and −0.782. Change only the feature learning rate and update the equation checking the step. For a real pretrained model choose rates on a separate validation set. Continue with [scheduling and resuming](schedule_resume.en.md).
