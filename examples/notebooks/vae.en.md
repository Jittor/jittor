# Reconstruct and sample images with a variational autoencoder

A decoder can reproduce every training shape and still draw poor images when you give it random inputs. A variational autoencoder (VAE) addresses this by teaching an encoder where to place examples in the same latent space you will sample from later. You will train on four shapes, vary the weight of the prior, and measure the difference between reconstructing an image and generating a new one.

The examples use Jittor, NumPy and Matplotlib. The data are synthetic and the code selects CPU. A little familiarity with dense layers and Gaussian noise is enough to follow the experiment. [Install Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Encode images as distributions

Each 16 by 16 image contains a horizontal bar, a vertical bar, a square or a cross with added pixel noise. The sampler returns labels so you can check the result later. Training itself uses only the images.

<!-- cell:1 -->

Flatten each image to a row of 256 pixels. The encoder returns two rows of 16 values per image, a mean vector and a vector of log variances. Together they specify a diagonal Gaussian distribution for that input. A sampled latent point goes to a decoder whose final tanh predicts a flat image in the range of the clean template.

<!-- cell:2 -->

## Measure the distance to the prior

We would like to draw new latent points from a standard normal distribution. During training the KL divergence measures how far each encoder distribution departs from that prior. If one coordinate has mean $m$ and log variance $v$, its contribution is $(m^2+\exp(v)-1-v)/2$. Sum these contributions across latent coordinates, then average across examples. Substituting zero for both $m$ and $v$ gives zero, as expected for a unit normal.

<!-- cell:3 -->

The second calculation checks the formula by drawing points from the encoder distribution and averaging the difference between their log densities under that distribution and the prior. The printed results should be close. The estimate has sampling noise, while the closed form is deterministic for given means and log variances.

## Sample a latent point and keep gradients

Draw standard normal noise independently for every coordinate. Multiply it by the standard deviation and add the mean. The standard deviation is `exp(0.5 * logvar)`, since exponentiating the log variance directly would give the variance. This *reparameterization* makes the sampled point a differentiable expression in the two encoder outputs. The reconstruction error can therefore train both encoder heads.

<!-- cell:4 -->

## Train and evaluate two uses of the decoder

A single Adam optimizer owns both networks. It minimizes mean squared pixel reconstruction error plus $\beta$ times the KL divergence. Pixel error is averaged over all 256 pixels, while the KL term sums over latent dimensions. Keep those reduction conventions in mind when choosing a weight or changing the image size.

<!-- cell:5 -->

The evaluation function takes two routes through the model. For reconstruction it decodes the encoder **mean** for each fresh image, removing the variation from drawing a latent point. It measures pixel error and asks whether the closest clean template has the input's label. For generation it bypasses the encoder, draws 128 points from the standard normal prior, and compares the decoded images with all four templates.

<!-- cell:6 -->

<!-- cell:7 -->

Read the prior histogram together with the median distance. Only images within a mean squared error of 0.3 of a template enter the histogram. If the four counts sum to 40, the other 88 samples missed the threshold. Even if every image is recognized, concentration in a single bin would show that the model rarely draws the other shapes.

## Vary the cost of encoding information

<!-- cell:8 -->

Each row trains a fresh model from the same seed. At zero KL weight, the encoder is free to organize its latent points wherever reconstruction is easiest. A low reconstruction error alongside a high prior-sample distance suggests that the standard normal visits regions the decoder seldom saw in training. With a very large weight, the encoder may give almost every input the same distribution. Look for KL near zero together with poor reconstruction and little variety. This is *posterior collapse*. Between these extremes, compare the number of recognizable samples from each class at a reconstruction quality you can accept.

## Inspect individual samples and paths

<!-- cell:9 -->

Read the top two rows by column. The first is the noisy input and the second its reconstruction. Each image in the third row comes from an independent prior draw. Examine whether each has one coherent shape and whether the row shows variety.

<!-- cell:10 -->

This grid decodes eight points on a straight line between two prior draws. Identify where a bar first becomes a cross or a square fades out. An intermediate image can blend two shapes even though the dataset contains only the four templates. Repeat with the means of two known input classes as endpoints to see a transition you can identify at both ends.

## Check the reparameterization in the PyTorch API

The final cell activates Jittor's PyTorch compatibility layer and computes both loss terms for a fresh pair of networks. After backpropagation, inspect whether the mean head received a gradient. To isolate the contribution of reconstruction to that gradient, repeat with the KL weight set to zero. [Using the PyTorch API](torch_compat.en.md)

<!-- cell:11 -->
