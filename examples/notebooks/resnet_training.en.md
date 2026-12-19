# Train a residual network and measure what the shortcut changes

What difference can a single addition make to an image classifier? Build two six-block convolutional networks, give them the same training examples in the same order, and follow their validation accuracy over eight epochs. Then restore the trained classifier in a fresh model and check that its predictions survive the trip.

You need Jittor and NumPy. The notebook selects CPU and generates all its images locally. If you have a working Jittor CUDA installation, you can select it in the first cell. Keep the device the same for both models. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Make a validation set you can recognize

Each image contains a noisy geometric pattern such as a horizontal stripe, a square or a diagonal. The label is an integer from zero through five. A batch has shape `(batch, 1, 16, 16)`. The singleton channel is important because the first convolution expects grayscale images in channels-first layout.

<!-- cell:2 -->

Read the two label counts. The 128 training images and 64 validation images come from the same generator with different seeds. This lets us ask whether a model recognizes *new examples* of the six patterns. Uniform random guessing has expected accuracy of one sixth, even if the class counts in either small sample differ.

## Give the network a switch

The stem produces eight feature maps. Each block applies two padded convolutions with BatchNorm. Padding and constant channel width keep the input and the second convolution's output the same shape. That makes elementwise addition possible without a projection.

<!-- cell:3 -->

Trace one feature through the block. With the shortcut enabled, the block can pass a positive input through by learning a correction near zero. Both versions apply a final ReLU. After the last block, averaging over height and width yields eight numbers per image. The linear layer converts those numbers into six logits.

## Read a learning curve for each model

Train with Adam and cross-entropy on raw logits. The training function resets the model seed and builds each epoch's permutation from the epoch number. Each comparison therefore gets the same initialization procedure and minibatch order.

<!-- cell:4 -->

The evaluation helper switches to `eval()` before scoring. BatchNorm then uses its accumulated means and variances. The call to `train()` afterwards allows the next minibatch to update those statistics. Both the training and validation accuracies in the history measure predictions using evaluation mode.

<!-- cell:5 -->

Read across each row to see whether improvement lasts through later epochs. Read down the last column to compare the shortcut and plain networks at equal training budgets. A single validation example changes accuracy by about 1.6 percentage points here. The checks use broad thresholds, including a final advantage of more than 15 percentage points and a dip in the plain network's middle epochs. These are properties to inspect for the supplied configuration.

<!-- cell:6 -->

## Measure gradients before explaining accuracy

One possible explanation for a residual network's advantage is that a larger training signal reaches the input. Test a specific prediction of that explanation. For fresh networks of increasing depth, differentiate the loss with respect to the input and take the norm over the entire batch.

<!-- cell:7 -->

Compare the norms within each depth. A plain network can have a *larger* input gradient even when its validation curve at depth six is worse. BatchNorm affects gradient scale, and this probe samples untrained networks on random inputs. To study what happens during learning, repeat the measurement at several epochs on a fixed minibatch.

## Restore the classifier

Save the trained state and load it into a fresh instance with the same architecture. Inspect the names containing `running`. The running means and variances participate in every evaluation forward pass even though the optimizer learns the convolution weights separately.

<!-- cell:8 -->

The strongest check here compares the full arrays of validation logits within floating-point tolerance. Equal accuracy alone could hide a change in confidence or even different mistakes. If the logit check fails, inspect the BatchNorm state and confirm that both forward passes ran in evaluation mode.

## Recognize the same block in the Torch API

The last cell expresses a smaller residual classifier using Jittor's Torch-compatible frontend. It reuses a batch of 16 images and takes 20 optimizer steps. Follow `forward`, the addition, and `AdaptiveAvgPool2d(1)` through to the loss. The final gradient check asks whether the stem convolution participated in backpropagation.

<!-- cell:9 -->

Try depths two and six with several paired seeds. Record the final accuracy *difference* for each pair, keeping the validation set fixed. To resume training across sessions, save the optimizer state as well as the model. [Checkpointing](checkpointing.en.md)
