# Classify an image with a Vision Transformer

What does a Transformer read when its input is a picture? You will turn a grid of pixels into a sequence of patches, add a token whose job is to summarize the image, and train a small classifier. After training, you will inspect how its last attention layer mixes patch information and check which tensors you need to restore its predictions.

You need Jittor and NumPy. The code selects CPU and generates the images locally. The [Transformer tutorial](transformer.en.md) covers the attention calculation in isolation.

<!-- cell:1 -->

## Give the model an image task

Generate 128 training images and 64 validation images. The six classes have patterns such as stripes, crosses and diagonals. Each image is grayscale with shape `(1, 16, 16)`. Independent seeds give the two sets different examples. A uniform random classifier has expected accuracy of one sixth. The same generator appears in the [residual network tutorial](resnet_training.en.md).

<!-- cell:2 -->

## Read sixteen patches and one class token

A convolution with kernel size four and stride four visits each non-overlapping four-by-four patch exactly once. Its 32 filters implement a learned linear projection of each patch with a bias. For a batch of two images the convolution produces `(2, 32, 4, 4)`. Flatten the grid in a consistent order and move width to the last axis to get `(2, 16, 32)`.

<!-- cell:3 -->

Prepending the class token gives each sequence 17 positions. Every image starts with the same learned class vector. Its representation can become specific to an image as successive attention layers mix in patch information. Add a vector for each position so the model can distinguish the locations of similar-looking patches.

## Check the attention axes

A linear layer projects the token sequence into queries, keys and values. Each of four heads gets eight features. For `nn.bmm`, combine the image and head axes into a single batch axis. Each resulting matrix represents a separate head acting on one image.

<!-- cell:4 -->

The returned attention weights have shape `(batch, heads, tokens, tokens)`. In each row, a query distributes its weight over the keys. Summing the last axis should give one. Follow the inverse reshape and transpose after the weighted sum to see how the features for one patch are brought together again.

<!-- cell:5 -->

Both sublayers normalize their input before applying attention or the feed-forward network, then add a residual connection. After the last block, the classifier reads only position zero. Four images should produce a `(4, 6)` logit array. Accidentally applying the head to every token would introduce an extra axis and change the prediction task.

## Train the classifier and compare position tables

AdamW trains the network for ten epochs. Each epoch processes four shuffled minibatches and ends by scoring both sets in evaluation mode. Look at the training and validation rows together, especially when an accuracy changes sharply between adjacent epochs.

<!-- cell:6 -->

<!-- cell:7 -->

The first run starts with a small random position table. The second uses sine and cosine values determined by the token index. Compare the two validation curves, keeping the data, update count and optimizer settings fixed.

<!-- cell:8 -->

Initialization and trainability are separate choices. To run a *fixed* sinusoidal comparison, ensure the sinusoidal tensor has gradients stopped before optimization. You can check this experimentally by saving a copy of its values before the first update and comparing them after the last. With only 64 validation images, report differences as counts of correctly classified examples as well as percentages.

## Inspect the class token's last attention row

Run four validation images through the trained embedding and all but the last block. Ask the last attention layer for its weights and select query zero. Averaging across the heads leaves a table of shape `(4, 17)`.

<!-- cell:9 -->

Entry zero measures attention to the class token itself. Entries one through sixteen follow the four-by-four patch grid. Compare the smallest and largest entries with the uniform value of 1/17. A nearly uniform average can hide different preferences across individual heads. Moreover, a weight controls the mixing of a value vector at one layer. The final prediction also depends on the values, residual connections and later operations.

## Recover the same logits

The patch filters and linear weights are only part of the classifier state. The learned class token and position table are module attributes that also affect the logits. Inspect their names in the saved state, load a fresh model, and compare the entire output on the validation set.

<!-- cell:10 -->

The final example uses the Torch-compatible frontend to create the patch convolution and run multihead attention in batch-first layout. It returns attention weights averaged across heads. This small forward pass lets you check the patch count, output width and probability normalization independently of a training run.

<!-- cell:11 -->

For an exercise, keep the attention weights for each head separately and reshape the 16 patch entries into a spatial grid. Compare two examples of the same class. Then cover a high-weight patch, recompute the predicted-class logit, and compare its change with covering a low-weight patch. This gives you a direct measurement of how the prediction responds to the perturbation.
