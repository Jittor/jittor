# jittor.dataset

[Contents](index.en.md) · [中文](dataset.md)

A native `Dataset` reads individual examples and assembles batches. Implement `__getitem__` to return one example, then iterate over the dataset to get batches of tensors.

## From five examples to three parameter updates

Generate five points on the line from the [quickstart](../getting-started/quickstart.en.md). Each input and label has shape `(1,)`. By default the last incomplete batch is kept, so each epoch yields two inputs of shape `(2, 1)` and one of shape `(1, 1)`.

```python
import numpy as np
import jittor as jt
from jittor.dataset import Dataset

class Line(Dataset):
    def __getitem__(self, index):
        x = np.array([index], dtype=np.float32)
        return x, 2 * x + 1

jt.flags.use_cuda = 0
data = Line().set_attrs(total_len=5, batch_size=2)
model = jt.nn.Linear(1, 1)
opt = jt.optim.SGD(model.parameters(), lr=0.01)
sizes = []
for x, y in data:
    sizes.append(x.shape[0])
    loss = ((model(x) - y) ** 2).mean()
    opt.step(loss)
jt.sync_all(True)
assert sizes == [2, 2, 1] and len(data) == 3
print(sizes)
```

`total_len` counts examples; `len(data)` counts batches. `set_attrs` modifies and returns the dataset. For fixed batch sizes, `drop_last=True` leaves two batches here. Use `shuffle=True` to change training order, and keep the original order for validation. Start with the default `num_workers=0` to check inputs and labels before increasing the worker count.

## Datasets and loading utilities

Practice [batching variable-length sequences](../tutorials/variable_length_batches.en.md) or [train an image classifier](../tutorials/image_classification.en.md).

| API | Task |
|---|---|
| [`Dataset`](reference/dataset.en.md) | Define a sample and iterate over batches |
| [`Dataset.set_attrs`](reference/dataset-set-attrs.en.md) | Configure sample count, batch size and loading |
| [`Dataset.set_epoch`](reference/dataset-set-epoch.en.md) | Recreate the shuffle order for an epoch |
| [`Dataset.collate_batch`](reference/dataset-collate-batch.en.md) | Combine fields or customize padding |
| [`DataLoader`](reference/data-loader.en.md) | Configure an existing dataset in place |
| [`TensorDataset`](reference/tensor-dataset.en.md) | Pair existing tensors by their leading dimension |
| [`ImageFolder`](reference/image-folder.en.md) | Read labeled images from class directories |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/dataset.en
reference/dataset-set-attrs.en
reference/dataset-set-epoch.en
reference/dataset-collate-batch.en
reference/data-loader.en
reference/tensor-dataset.en
reference/image-folder.en
```
-->

:::{autopublicmodule} jittor.dataset
:::

## jittor.dataset.Dataset

:::{apilist} jittor.dataset.Dataset
:::
