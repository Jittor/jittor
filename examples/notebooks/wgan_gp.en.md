# Train a Wasserstein GAN with a gradient penalty

How do you tell whether a GAN's discriminator is giving the generator useful feedback? A Wasserstein GAN trains a *critic* that assigns a real-valued score to each image. You will measure the gap between its scores for real and generated images, test what happens when its gradients grow unchecked, and compare that gap with the shapes the generator actually draws.

The CPU experiment creates the same four noisy templates used in DCGAN. You need Jittor and NumPy, with Matplotlib for the image grid. No dataset download is required. [DCGAN](dcgan.en.md) · [Install Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Score real and generated images

<!-- cell:1 -->

The generator maps a batch of 16-dimensional noise vectors to grayscale images of shape `(B, 1, 16, 16)`. Its transposed convolutions double the spatial resolution twice. The critic downsamples each image twice and returns one unrestricted score. Its convolutions operate independently on each example. Batch normalization inside the critic would couple one image's score to the other images in its batch, complicating the per-image gradient calculation below.

<!-- cell:2 -->

Define the score gap as the average real score minus the average generated score. The critic aims to increase that gap. The generator aims to raise the scores of its generated images. Adding the same constant to all scores leaves the gap unchanged, so a single image's raw score has no fixed reference level.

<!-- cell:3 -->

The Wasserstein-1 distance can be expressed as the largest population score gap over all 1-Lipschitz critics. A learned critic and two finite batches give an estimate. A negative value tells you that generated examples scored higher on average in this measurement. A small value alone cannot distinguish a good generator from an untrained critic.

## Measure the critic's sensitivity

An unconstrained critic could widen a positive gap by multiplying all scores by ten. WGAN-GP limits that incentive by penalizing the critic wherever its input gradient norm differs from one along sampled line segments. Draw one mixing coefficient per real/fake pair, shaped `(B, 1, 1, 1)`, so every pixel in an interpolated image uses the same coefficient. Summing the independent scores before differentiating gives one gradient image per example. Flatten only the channel and spatial axes, then calculate the Euclidean norm per image.

<!-- cell:4 -->

The first comparison holds the generator's learned parameters fixed. Read both the norm and the gap as the critic trains with penalty weight zero or ten. If an unpenalized critic's gap grows rapidly while the generator stays fixed, the change reflects the critic's behavior. The penalty pulls sampled norms toward one. A mean near one on these points gives a local diagnostic and does not establish a global bound.

## Keep the interpolation differentiable

<!-- cell:5 -->

Compare the printed norms when `stop_grad()` is applied at two different positions. During critic training, detach the generated image so the generator sits outside that update. Keep the interpolated image available to `jt.grad`, which needs the derivative with respect to its pixels. If the reported norm stays near zero, check this placement before tuning the penalty weight. A penalty that has become constant can still add a large number to the displayed loss.

## Train the two networks and inspect the samples

The critic minimizes the negative score gap plus ten times the mean squared deviation of the gradient norms from one. Each outer iteration gives it three updates on fresh batches. The generator then minimizes the negative mean critic score on newly generated images. The score in that final calculation must remain connected to the generator.

<!-- cell:6 -->

<!-- cell:7 -->

The diagnostic compares each generated image with all four templates. The median of the smallest mean squared errors measures typical resemblance. An image is counted as recognized if that minimum is below 0.3. Inspect the counts for each shape alongside the total. For example, many recognized images and only a handful of squares indicate uneven coverage even if the median error looks good.

<!-- cell:8 -->

These checks combine a positive sampled gap, a gradient norm near one, and recognizable images from at least two modes. The recognition measurement draws 128 fresh samples, so its counts can differ from those printed during training. Inspect the images for partial or distorted shapes that a single cutoff obscures.

<!-- cell:9 -->

## Slow down the critic

Reduce only the critic learning rate by a factor of ten and repeat the experiment with the same training length, seeds and generator settings.

<!-- cell:10 -->

<!-- cell:11 -->

The assertions capture the intended comparison for this run. If the slower critic reverses the score ordering, look at its template counts before interpreting the magnitude of its gap. Even an uninformative critic can have a mean input gradient near one. As an exercise, change the number of critic updates while keeping the slower learning rate. Compare both the resulting score ordering and the frequencies of recognizable shapes.

## Differentiate through the penalty using the PyTorch API

The last example activates Jittor's PyTorch compatibility layer and performs an isolated penalty update. The mixed input requires gradients, and `create_graph=True` retains the operations that produced its input gradient. Backpropagating the penalty then differentiates that gradient with respect to critic weights. The final comparison checks whether the first parameter tensor's absolute sum changed after the update. [Using the PyTorch API](torch_compat.en.md)

<!-- cell:12 -->
