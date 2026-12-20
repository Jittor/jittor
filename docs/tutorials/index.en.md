# Tutorials

[Home](../index.en.md) · [中文](index.md)

Start with a classifier that you can train on a CPU. Each lesson includes a Notebook and a Python script sharing the same code. Complete the [installation](../getting-started/installation.en.md) first. Use a fresh kernel for each lesson. For plots install Matplotlib; for Torch examples install the [compatibility package](../compatibility/torch-shim.en.md).

Run the CPU version first. Optional GPU, interactive and network exercises appear alongside the runnable steps. The Notebook presents them as reading cells so you can run the rest in one pass.

For lessons with a CUDA download, choose that edition to run the GPU exercises as well. The CPU edition leaves those exercises as reading cells.

## From data to predictions

- [Train your first classifier on two clusters of points](getting_started.en.md)
- [Working with Vars and operators](basics.en.md)
- [Finding out where a tensor lives](device_placement.en.md)
- [Defining and training a model](example.en.md)
- [Automatic differentiation in a training loop](autograd_details.en.md)
- [Saving a checkpoint and resuming training](checkpointing.en.md)
- [Save an inference snapshot and verify the restored predictions](inference_snapshot.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

getting_started.en
basics.en
device_placement.en
example.en
autograd_details.en
checkpointing.en
inference_snapshot.en
```
-->

## Prepare and batch your data

- [Building a data pipeline](data_pipeline.en.md)
- [Train a classifier on your own images](image_classification.en.md)
- [Batch variable-length sequences and ignore padding during training](variable_length_batches.en.md)
- [Split and reuse training and validation data with the Torch API](torch_data_split.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

data_pipeline.en
image_classification.en
variable_length_batches.en
torch_data_split.en
```
-->

## Control the training loop

- [Choose a loss for classification, tagging or regression](choosing_a_loss.en.md)
- [Accumulate gradients across uneven batches before clipping](gradient_accumulation.en.md)
- [Freeze a feature extractor, then fine-tune with parameter groups](fine_tuning.en.md)
- [Resume a learning-rate schedule and check the next decay](schedule_resume.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

choosing_a_loss.en
gradient_accumulation.en
fine_tuning.en
schedule_resume.en
```
-->

## Precision, performance and extensions

- [Choose a mixed-precision level by measuring its effects](mixed_precision.en.md)
- [Mixed precision: verify an update and recover from overflow](amp_training.en.md)
- [Measure a training step on CPU or GPU](profiler.en.md)
- [When does Jittor execute an expression?](jit_and_async.en.md)
- [Build a convolution from meta-operators](meta_op.en.md)
- [Write a custom operator and its backward pass](custom_op.en.md)
- [Write a biased ReLU in Triton and check its gradients](triton_bias_relu.en.md) (the CUDA edition also needs Triton)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

mixed_precision.en
amp_training.en
profiler.en
jit_and_async.en
meta_op.en
custom_op.en
triton_bias_relu.en
```
-->

## Numerical computing and signal processing

- [Fit a line with QR decomposition](least_squares.en.md)
- [Find nearest vectors by cosine similarity and check a blockwise search](vector_search.en.md)
- [Find and remove interference with a real Fourier transform](spectral_filtering.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

least_squares.en
vector_search.en
spectral_filtering.en
```
-->

## Vision and sequences

- [Train a residual network and measure what the shortcut changes](resnet_training.en.md)
- [How far can a recurrent network remember?](rnn.en.md)
- [Carry GRU and LSTM states across sequence chunks](recurrent_states.en.md)
- [Build a Transformer encoder from tensor operations](transformer.en.md)
- [Check causal attention from a full sequence to incremental decoding](causal_attention.en.md)
- [Classify an image with a Vision Transformer](vit_training.en.md)
- [Train a tiny GPT and check its key/value cache](gpt2_training.en.md)
- [Fine-tune a network with low-rank adapters](lora.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

resnet_training.en
rnn.en
recurrent_states.en
transformer.en
causal_attention.en
vit_training.en
gpt2_training.en
lora.en
```
-->

## Generative models

- [Train a conditional GAN to draw a requested column](conditional_gan.en.md)
- [Generate four shapes with a deep convolutional GAN](dcgan.en.md)
- [Train a Wasserstein GAN with a gradient penalty](wgan_gp.en.md)
- [Reconstruct and sample images with a variational autoencoder](vae.en.md)
- [Learn a diffusion sampler on two Gaussian clusters](diffusion.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

conditional_gan.en
dcgan.en
wgan_gp.en
vae.en
diffusion.en
```
-->

## Migrate a Torch project

- [Train a model with the PyTorch API on Jittor](torch_compat.en.md)
- [Split and merge attention heads with the Torch API](torch_tensor_layout.en.md)
- [Mask padding in attention and check each sequence separately](attention_padding.en.md)
- [From classification scores to a confusion matrix and F1](classification_metrics.en.md)
- [Inspect gradients and snapshots in a branched model](gradient_branches.en.md)
- [Train two prediction heads on shared features](shared_heads.en.md)
- [Migrate a PyTorch training script to Jittor](torch_compat_migration.en.md)
- [Run a Torch-based library on Jittor](torch_ecosystem.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

torch_compat.en
torch_tensor_layout.en
attention_padding.en
classification_metrics.en
gradient_branches.en
shared_heads.en
torch_compat_migration.en
torch_ecosystem.en
```
-->
