# jittor.transform

[返回目录](index.md) · [English](transform.en.md)

裁剪、增强与标准化图像。

从 [PNG 文件到模型输入](../tutorials/image_classification.md)，先确定输入格式与通道顺序，再组合几何变换、数值转换和标准化。

| 接口 | 用途 |
|---|---|
| [`Compose`](reference/transform-compose.md) | 按指定顺序串联变换 |
| [`Resize`](reference/transform-resize.md) | 设置输出高度与宽度 |
| [`CenterCrop`](reference/transform-center-crop.md) | 从图像中心截取固定区域 |
| [`RandomHorizontalFlip`](reference/transform-random-horizontal-flip.md) | 按概率左右翻转训练图片 |
| [`ToTensor`](reference/transform-to-tensor.md) | 把 8 位 PIL RGB 图片转成 CHW 数组 |
| [`ImageNormalize`](reference/transform-image-normalize.md) | 按通道减均值、除以标准差 |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/transform-compose
reference/transform-resize
reference/transform-center-crop
reference/transform-random-horizontal-flip
reference/transform-to-tensor
reference/transform-image-normalize
```
-->

:::{autopublicmodule} jittor.transform
:::
