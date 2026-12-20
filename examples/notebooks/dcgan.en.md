# Generate four shapes with a deep convolutional GAN

A generator that draws a convincing horizontal bar every time has learned only part of a dataset containing bars, squares and crosses. In this tutorial you will build a DCGAN, calculate its spatial dimensions, and measure both the quality and the variety of its samples. The main experiment creates its training data locally and runs on CPU with Jittor and NumPy. Matplotlib displays the results. Familiarity with the two optimizer updates in a GAN will help. [Conditional GAN](conditional_gan.en.md) · [Install Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Start with a distribution you can measure

The four clean 16 by 16 templates are a horizontal bar, a vertical bar, a square and a cross. Each real sample is a uniformly selected template with Gaussian pixel noise. A batch has shape `(B, 1, 16, 16)`. Inspect the extrema in the first batch. Values just outside −1 and +1 come from the added noise.

<!-- cell:1 -->

## Turn noise into spatial features

A linear layer maps each 16-dimensional noise vector to 512 numbers. Reshape them to 32 channels on a 4 by 4 grid. Two transposed convolutions double the side length successively while reducing the channel count to 16 and then 8. A final convolution combines those channels into one grayscale image. The hidden stages use batch normalization and ReLU. The output uses tanh to match the template intensities.

<!-- cell:2 -->

For dilation one, the transposed convolution has output size $(H-1)s-2p+k+o$, where $s$ is stride, $p$ padding, $k$ kernel width and $o$ output padding. With a four-pixel kernel, stride two and padding one, this reduces to $2H$. Predict each result before running the three cases below. In the last case, removing the padding produces a 34-pixel side from a 16-pixel input.

<!-- cell:3 -->

## Turn an image into one score

The discriminator uses stride-two convolutions to reduce each side from 16 to 8 and then 4. A kernel covering that last 4 by 4 grid produces a single logit per example. Leaky ReLU passes a gradient for negative hidden activations. Batch normalization is applied in the second hidden stage. The final logits go straight into binary cross-entropy with logits.

<!-- cell:4 -->

Compare the two printed weight shapes. The ordinary convolution stores output channels first, while this transposed convolution stores input channels first. This matters when writing an initializer or importing weights.

<!-- cell:5 -->

## Train and read the discriminator probe

Each iteration trains the discriminator on real and detached generated batches. A fresh generator pass then aims for positive discriminator logits. The function resets both random seeds and builds new networks on each call. The first run uses a learning rate of 0.002 for both Adam optimizers. Its elapsed time can include first-use compilation. [JIT and asynchronous execution](jit_and_async.en.md)

<!-- cell:6 -->

<!-- cell:7 -->

Read the printed “accuracy” with care. The probe pairs one real and one generated image by batch index. It counts a success only if the real score is positive **and** the generated score is negative. For independently random signs with equal probabilities its expected value is 0.25. A low value could mean that either type of image usually gets the wrong sign. To distinguish those cases, take the mean of each comparison separately.

## Check the generated shapes

For each generated image, compute mean squared pixel error against each template. Count an image as recognizable when its best error is below 0.3. Count distinct template labels among those recognizable samples to measure coverage. Also check what fraction of images contain both a dark pixel below −0.5 and a bright one above +0.5.

<!-- cell:8 -->

The assertions require at least half of the 128 samples to be recognizable, at least two shapes to be represented, and every sample to pass the contrast check. Even if these pass, one shape could dominate. A histogram of recognized labels would reveal that imbalance. The top row below shows the templates in order. Each bottom image comes from independently drawn noise and can match any of the four.

<!-- cell:9 -->

## Change the discriminator learning rate

<!-- cell:10 -->

The second run lowers the discriminator learning rate to 0.0003 and ends after 100 steps, while the baseline runs for 200. Inspect the loss, paired sign check, recognition count and coverage together. A low generator loss says that the current discriminator is easy to fool. For a controlled comparison of learning rates, run both settings for 100 steps with the same seed before drawing conclusions.

## Extend the generator to MNIST

The optional MNIST cell may download data. It constructs the loader and checks the larger generator's output shape. An additional upsampling stage takes a 4 by 4 starting grid to 32 by 32. This cell does not train the MNIST model.

<!-- cell:11 -->

To complete the exercise, add the corresponding discriminator downsampling stage. With the existing 16-pixel discriminator, a 32-pixel input leaves a spatial score map which the final reshape flattens into the batch. Verify that a batch of two images gives exactly two logits before using it in the training loop. For a different way to train and inspect a convolutional generator, try [WGAN with a gradient penalty](wgan_gp.en.md).
