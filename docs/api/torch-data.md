# torch.utils.data

[返回目录](index.md) · [English](torch-data.en.md)

数据集、采样和批量加载。

以下列出 Jittor 的 [Torch 兼容层](../compatibility/torch.md) 提供的入口。整体为部分支持，参数、设备和执行方式可能与 PyTorch 不同。

从[划分和复用验证集](../tutorials/torch_data_split.md)开始，检查样本顺序和最后一批。使用原生接口时请查阅 [jittor.dataset](dataset.md)。

| 接口 | 用途 |
|---|---|
| [`Dataset`](reference/torch-dataset.md) | 定义按索引读取的样本 |
| [`TensorDataset`](reference/torch-tensor-dataset.md) | 配对特征和标签 |
| [`random_split`](reference/torch-random-split.md) | 随机分成互不重叠的子集 |
| [`Subset`](reference/torch-subset.md) | 根据保存的索引恢复划分 |
| [`DataLoader`](reference/torch-data-loader.md) | 按顺序或随机取样并分批 |
| [`default_collate`](reference/torch-default-collate.md) | 按字段合并一批样本 |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/torch-dataset
reference/torch-tensor-dataset
reference/torch-random-split
reference/torch-subset
reference/torch-data-loader
reference/torch-default-collate
```
-->

:::{apilist} torch.utils.data
:::
