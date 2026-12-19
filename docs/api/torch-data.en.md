# torch.utils.data

[Contents](index.en.md) · [中文](torch-data.md)

Datasets, sampling and batch loading.

These entries are provided by [Jittor’s Torch compatibility layer](../compatibility/torch.en.md). Support is partial. Arguments, devices and execution can differ from PyTorch.

Start with [splitting and reusing validation data](../tutorials/torch_data_split.en.md) to check ordering and the last batch. For the native API, see [jittor.dataset](dataset.en.md).

| API | Task |
|---|---|
| [`Dataset`](reference/torch-dataset.en.md) | Define an indexable dataset |
| [`TensorDataset`](reference/torch-tensor-dataset.en.md) | Pair features with targets |
| [`random_split`](reference/torch-random-split.en.md) | Draw disjoint random subsets |
| [`Subset`](reference/torch-subset.en.md) | Restore a split from saved indices |
| [`DataLoader`](reference/torch-data-loader.en.md) | Sample sequentially or randomly and form batches |
| [`default_collate`](reference/torch-default-collate.en.md) | Collate a batch by field |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-dataset.en
reference/torch-tensor-dataset.en
reference/torch-random-split.en
reference/torch-subset.en
reference/torch-data-loader.en
reference/torch-default-collate.en
```
-->

:::{apilist} torch.utils.data
:::
