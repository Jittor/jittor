# Learn a diffusion sampler on two Gaussian clusters

Start with points drawn from a standard normal distribution and turn them into two small clouds centered at $(-2,-2)$ and $(2,2)$. A denoising diffusion probabilistic model (DDPM) learns this transformation by predicting noise at many different noise levels. Working in two coordinates makes the experiment easy to inspect. You can measure how often the sampler visits each cloud and how closely it reproduces the spread within them.

The notebook runs on CPU with Jittor and NumPy. All training data are generated locally. Familiarity with minibatch optimization and independent Gaussian noise will help. [Install Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Describe the clean data

<!-- cell:1 -->

Each draw selects a center with equal probability and then adds Gaussian noise with standard deviation 0.3 per coordinate. One minibatch has shape `(B, 2)`. The whole distribution has mean zero in each coordinate, although very few individual points lie near the origin. Its coordinate standard deviation is about two because it includes the separation between the clouds.

<!-- cell:2 -->

## Create a noisy example at any time

The schedule has 100 noise increments. At index $t$, let $\beta_t$ denote the variance of the new noise, $\alpha_t=1-\beta_t$, and $\bar\alpha_t$ the product of the alphas through that index. For a clean point $x$ and a standard normal draw $\epsilon$, the noisy point has the following direct construction.

$$
x_t=\sqrt{\bar\alpha_t}\,x+\sqrt{1-\bar\alpha_t}\,\epsilon .
$$

This lets training jump to any chosen index in one operation. Compare the printed signal and noise coefficients near the beginning and end of the schedule. At index zero the first small noise increment has already been applied. At index 99 the original point has very little influence, motivating a standard normal starting distribution for generation.

<!-- cell:3 -->

## Predict the noise given the time

The same observed coordinates can result from a slightly perturbed clean point or a heavily corrupted point from the other cloud. The time tells the model how to weigh these possibilities. Sines and cosines at 16 frequencies encode each integer time as 32 features. Combining them with two coordinates gives 34 inputs per example. The output has two coordinates, matching the noise that was drawn.

<!-- cell:4 -->

<!-- cell:5 -->

Training draws fresh clean points, times and Gaussian noise in each batch. Indexing the schedule with a vector of times returns one coefficient per example. Reshaping those values to `(B, 1)` lets them broadcast across both coordinates. The target is the exact noise used to create that noisy example. Its mean squared prediction error supplies the entire training loss. The printed final value is from one minibatch and can fluctuate.

## Reverse the schedule and measure the distribution

The sampler starts with normal noise. At each time it predicts the added noise, uses the schedule to compute a reverse-transition mean, then samples around that mean with standard deviation $\sqrt{\beta_t}$. The last update returns its mean directly. Generating new points takes one model evaluation per time index.

<!-- cell:6 -->

The reference row comes from fresh draws of the known distribution collected at the start. Use the numbers together. Mode fractions near one half suggest both clusters are represented. The mean distance to the nearest center should resemble that of the reference data, about 0.38 for these two-dimensional clouds. A much smaller distance suggests points are packed too tightly around their centers. The reported spread averages the standard deviations of the two coordinates across the *whole* sample.

## Remove one ingredient at a time

<!-- cell:7 -->

First reuse the trained model while dropping all fresh noise from the reverse updates. The starting points are still random. Examine the fraction in the less frequent cloud and the change in overall spread. This experiment checks for one cloud becoming dominant even as the average distance to the closest center decreases. Its threshold describes the behavior sought in this run. Deterministic diffusion samplers designed with different transition formulas need separate evaluation.

<!-- cell:8 -->

Next train a network that receives only the noisy coordinates. It must use one rule at every noise level. Compare the final training error and nearest-center distance with the time-aware model. A point halfway between the clouds still gets assigned a nearest center, so apparently balanced class counts can coexist with samples far from either cloud.

<!-- cell:9 -->

Use the summary table to trace a discrepancy back to its source. A change to the sampler leaves the trained noise predictor and its reported loss intact. A change to the predictor can raise the loss even when the mode fractions look reasonable. If an assertion changes after modifying the seed, inspect the printed measurements and repeat across draws to see which aspect of the distribution moved.

## Perform one update using the PyTorch API

The last cell activates Jittor's compatibility layer and trains a smaller predictor for one step. Follow the shape of the time embedding through concatenation and check that the first linear layer received gradients. For a further experiment, change the sampling probabilities of the two clean clusters. Predict the new mean and expected mode fractions, then compare the generated points with a fresh reference batch. [Using the PyTorch API](torch_compat.en.md)

<!-- cell:10 -->
