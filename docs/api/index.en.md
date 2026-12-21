# API reference

[Contents](../index.en.md) · [中文](index.md)

Find functions, classes and methods by Python name. `core.api` labels the top-level reference. The import name is `jittor`. For a first training script see the [quickstart](../getting-started/quickstart.en.md).

Signatures come from the installation. A C++ entry may show only one overload. An ellipsis indicates variable arguments or a runtime default. Python supplies the instance for bound methods.

## Jittor

| Reference | Included | Purpose |
| --- | --- | --- |
| [core.api](core.en.md) | `jittor` | Create tensors, differentiate, save and load. The usual alias for jittor is jt |
| [jittor.Var](var.en.md) | `jittor.Var` | Tensor methods for shape changes, copies and scalar access |
| [jittor.ops](ops.en.md) | `jittor.ops` | Low-level operations. Prefer the jittor wrappers for everyday use |
| [jittor.nn](nn.en.md) | `jittor.nn`, `jittor.Module` | Create layers and manage model state |
| [jittor.nn.functional](functional.en.md) | `jittor.nn.functional` | Use neural network operations as functions |
| [jittor.nn.attention](nn-attention.en.md) | `jittor.nn.attention` | Compute attention and handle variable-length sequences |
| [jittor.models](models.en.md) | `jittor.models` | Build vision networks by model family |
| [jittor.optim](optim.en.md) | `jittor.optim`, `jittor.optim.Optimizer`, `jittor.lr_scheduler` | Update parameters, clear gradients and schedule learning rates |
| [jittor.init](init.en.md) | `jittor.init` | Initialize weights by shape, activation and distribution |
| [jittor.autograd](autograd.en.md) | `jittor.autograd` | Compute directional derivatives and control recomputation |
| [jittor.amp](amp.en.md) | `jittor.amp`, `jittor.amp.GradScaler` | Scale the loss in mixed precision training |
| [jittor.dataset](dataset.en.md) | `jittor.dataset`, `jittor.dataset.Dataset` | Read examples, assemble batches and manage workers |
| [jittor.transform](transform.en.md) | `jittor.transform` | Crop, augment and normalize images |
| [jittor.linalg](linalg.en.md) | `jittor.linalg` | Solve systems, factor matrices and compute norms |
| [jittor.fft](fft.en.md) | `jittor.fft` | Transform between time and frequency domains |
| [jittor.distributions](distributions.en.md) | `jittor.distributions` | Define distributions, evaluate probabilities and sample |
| [jittor.sparse](sparse.en.md) | `jittor.sparse` | Sparse matrices and sparse convolutions |
| [jittor.loss3d](loss3d.en.md) | `jittor.loss3d` | Compare point clouds |
| [jittor.distributed](distributed.en.md) | `jittor.distributed`, `jittor.distributed.fsdp`, `jittor.distributed.tensor_parallel`, `jittor.distributed.checkpoint` | Communicate between ranks, shard parameters and save training state |
| [jittor.profiling](profiling.en.md) | `jittor.profiling` | Record timings and memory allocations |
| [jittor.kernels](kernels.en.md) | `jittor.kernels` | Connect external kernels to the graph |
| [jittor.contrib](contrib.en.md) | `jittor.contrib`, `jittor.misc`, `jittor.pool`, `jittor.serialization` | Indexing, pooling and compatibility helpers |

## Torch compatibility

| Reference | Included | Purpose |
| --- | --- | --- |
| [torch](torch.en.md) | `torch` | Tensor construction, operations and diagnostics in the compatibility layer |
| [torch.Tensor](torch-tensor.en.md) | `torch.Tensor` | Compatible tensor methods and storage interfaces |
| [torch.nn](torch-nn.en.md) | `torch.nn`, `torch.nn.Module` | Layers, model parameters and hooks |
| [torch.nn.functional](torch-functional.en.md) | `torch.nn.functional`, `torch.nn.init`, `torch.nn.utils` | Functional layers, initialization and weight utilities |
| [torch.optim](torch-optim.en.md) | `torch.optim`, `torch.optim.Optimizer`, `torch.optim.lr_scheduler` | Optimizers and learning rate schedules |
| [torch.utils.data](torch-data.en.md) | `torch.utils.data` | Datasets, sampling and batch loading |
| [torch.autograd](torch-autograd.en.md) | `torch.autograd`, `torch.utils.checkpoint` | Backpropagation and activation recomputation |
| [torch.amp](torch-amp.en.md) | `torch.amp`, `torch.amp.GradScaler` | Autocast and loss scaling |
| [torch.cuda](torch-cuda.en.md) | `torch.cuda` | Inspect devices, streams and memory |
| [torch.distributed](torch-distributed.en.md) | `torch.distributed` | Process groups and collectives |
| [torch.linalg](torch-math.en.md) | `torch.linalg`, `torch.fft`, `torch.special`, `torch.distributions` | Linear algebra, transforms, special functions and probability |
| [torch.profiler](torch-profiler.en.md) | `torch.profiler` | Capture performance events and timelines |
| [torch.library](torch-library.en.md) | `torch.library`, `torch.utils.cpp_extension` | Register operators and build extensions |

<!-- sphinx-only
:::{autosummary}
jittor
jittor.contrib
jittor.dataset
jittor.distributions
jittor.init
jittor.linalg
jittor.loss3d
jittor.lr_scheduler
jittor.models
jittor.nn
jittor.nn.attention
jittor.optim
jittor.transform
:::
-->

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

core.en
var.en
ops.en
nn.en
functional.en
nn-attention.en
models.en
optim.en
init.en
autograd.en
amp.en
dataset.en
transform.en
linalg.en
fft.en
distributions.en
sparse.en
loss3d.en
distributed.en
profiling.en
kernels.en
contrib.en
torch.en
torch-tensor.en
torch-nn.en
torch-functional.en
torch-optim.en
torch-data.en
torch-autograd.en
torch-amp.en
torch-cuda.en
torch-distributed.en
torch-math.en
torch-profiler.en
torch-library.en
```
-->
