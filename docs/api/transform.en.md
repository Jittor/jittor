# jittor.transform

[Contents](index.en.md) · [中文](transform.md)

Crop, augment and normalize images.

Follow a [PNG file into a classifier](../tutorials/image_classification.en.md). Check the input format and channel order before composing geometry, conversion and normalization.

| API | Task |
|---|---|
| [`Compose`](reference/transform-compose.en.md) | Apply transforms in order |
| [`Resize`](reference/transform-resize.en.md) | Set the output height and width |
| [`CenterCrop`](reference/transform-center-crop.en.md) | Take a fixed crop from the center |
| [`RandomHorizontalFlip`](reference/transform-random-horizontal-flip.en.md) | Flip training images with a given probability |
| [`ToTensor`](reference/transform-to-tensor.en.md) | Convert an 8-bit PIL RGB image to a CHW array |
| [`ImageNormalize`](reference/transform-image-normalize.en.md) | Subtract channel means and divide by standard deviations |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/transform-compose.en
reference/transform-resize.en
reference/transform-center-crop.en
reference/transform-random-horizontal-flip.en
reference/transform-to-tensor.en
reference/transform-image-normalize.en
```
-->

:::{autopublicmodule} jittor.transform
:::
