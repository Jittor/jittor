---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 用自己的图片训练分类器

手头有按类别分好的图片，怎么知道送进模型的是哪一张、标签是否正确？这一课在磁盘上生成 12 张 PNG，读回其中一个像素，再完成训练、验证和单图推理。你可以在 CPU 上运行全部步骤，无需下载数据。

如果刚开始接触训练循环，先完成[第一次训练](getting_started.md)。这里刻意选用纯色图。只要看红蓝两个通道，就能判断模型有没有学会这个任务。

## 先按用途分开文件，再按类别分目录

每张图的相对路径由三部分组成。例如 `train/blue/0.png` 属于训练集，类别是 `blue`。验证集用不同的亮度，避免把训练图片复制到验证集。故意让原图的宽高不同，稍后检查能否组成批次。

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import jittor as jt
from jittor import nn, transform
from jittor.dataset import ImageFolder

jt.flags.use_cuda = 0
jt.set_global_seed(17)
workspace = TemporaryDirectory()
root = Path(workspace.name)
for split, intensities in [("train", [165, 185, 205, 225]), ("val", [175, 215])]:
    for name in ["red", "blue"]:
        folder = root / split / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, value in enumerate(intensities):
            rgb = (value, 30, 20) if name == "red" else (20, 30, value)
            Image.new("RGB", (11 + i, 7 + i), rgb).save(folder / f"{i}.png")
print(sorted(str(p.relative_to(root)) for p in root.glob("val/*/*.png")))
```

使用自己的数据时，跳过生成色块的循环，把 `root` 指向包含 `train` 和 `val` 的目录。图片直接放在各自的类别目录下。同一段视频的相邻帧或同一对象的多张照片应一起划入同一个集合，否则很容易高估模型对新对象的识别能力。

## 用一个像素检查整条预处理流程

`ImageFolder` 按目录名排序后分配类别编号。代码先写了 `red`，排在前面的却是 `blue`。训练集和验证集各自建立映射，某一边缺少类别时，同一个编号可能表示不同的类别。先核对映射，再查看第一个样本。

三个变换按顺序执行。`Resize((8, 12))` 指定高 8、宽 12。`ToTensor` 把 PIL 的 RGB 图片变成通道在前的 FP32 数组并除以 255。最后每个通道都减 0.5 再除以 0.5，因此原始像素 `p` 应得到 `p / 127.5 - 1`。

```{code-cell} ipython3
preprocess = transform.Compose([
    transform.Resize((8, 12)),
    transform.ToTensor(),
    transform.ImageNormalize(mean=[0.5] * 3, std=[0.5] * 3),
])
train = ImageFolder(str(root / "train"), transform=preprocess)
val = ImageFolder(str(root / "val"), transform=preprocess)
assert train.class_to_idx == val.class_to_idx == {"blue": 0, "red": 1}
image, label = train[0]
assert label == 0 and image.shape == (3, 8, 12) and image.dtype == np.float32
expected = np.array([20, 30, 165]) / 127.5 - 1
np.testing.assert_allclose(image[:, 0, 0], expected, atol=1e-6)
print(train.classes, image.shape, image[:, 0, 0].round(3))
```

首个像素约为 `[-0.843, -0.765, 0.294]`。如果蓝色通道排在最前面，检查读取库的通道顺序。如果三个数都接近 −1，检查是否重复除以了 255。使用预训练模型时应沿用它训练时的尺寸、均值和标准差。

## 检查最后一批

单张图是 `(C, H, W)` 的 NumPy 数组。遍历数据集时，Jittor 把样本合并为 `(N, C, H, W)` 张量。把验证批量设为 3，观察第 4 张图去了哪里。

```{code-cell} ipython3
train.set_attrs(batch_size=4, shuffle=True)
val.set_attrs(batch_size=3, shuffle=False)
sizes = []
for images, labels in val:
    assert tuple(images.shape[1:]) == (3, 8, 12)
    sizes.append(int(labels.shape[0]))
    print(tuple(images.shape), labels.numpy().tolist())
assert sizes == [3, 1]
```

两批标签应分别为 `[0, 0, 1]` 和 `[1]`。最后一批仍有批次轴。验证时保留这批，否则这里恰好会少评估一半红色图片。

## 让模型从平均颜色学会分类

对高度和宽度求平均，每张图就变成三个数。线性层为两个类别各给一个分数，交叉熵直接接收这些分数和整数标签。八轮中每轮有两批，共更新 16 次。

```{code-cell} ipython3
classifier = nn.Linear(3, len(train.classes))
opt = jt.optim.SGD(classifier.parameters(), lr=0.4)

def predict(images):
    return classifier(images.mean((2, 3)))

classifier.train()
for epoch in range(8):
    for images, labels in train:
        loss = nn.cross_entropy_loss(predict(images), labels)
        opt.step(loss)
print(round(loss.item(), 4))
```

这一步丢掉了所有空间信息。对于颜色相似、形状不同的对象，可以保留数据加载部分，改用[残差网络](resnet_training.md)学习局部特征。

## 按图片数统计正确率

`eval()` 切换模型的运行模式，`no_grad()` 在评估期间关闭梯度记录。分别累加正确数和图片数，最后只除一次。假如第一批全对、第二批全错，真实正确率是 3/4，直接平均两批的正确率却只有 1/2。

```{code-cell} ipython3
classifier.eval()
correct = total = 0
with jt.no_grad():
    for images, labels in val:
        predicted = predict(images).numpy().argmax(axis=1)
        correct += int((predicted == labels.numpy()).sum())
        total += len(predicted)
print(f"{correct}/{total} = {correct / total:.0%}")
assert correct == total == 4
```

应看到 `4/4 = 100%`。这只是对这四个色块的检查。换成自己的数据时，先调整类别映射、样本数和像素断言，再记录模型对独立验证集的表现。

## 拿一张新图推理

单图推理也要转成 RGB 并复用验证预处理。`x[None, ...]` 补回长度为 1 的批次轴。分数最大的列号对应训练时的类别表，部署时记得把这张表和模型权重一起保存。

```{code-cell} ipython3
with Image.open(root / "val" / "red" / "0.png") as file:
    x = preprocess(file.convert("RGB"))
with jt.no_grad():
    scores = predict(jt.array(x[None, ...])).numpy()
name = train.classes[int(scores[0].argmax())]
assert scores.shape == (1, 2) and name == "red"
print(name)
workspace.cleanup()
```

应打印 `red`。最后一行清理本课创建的临时目录。练习时可换一张蓝色图片并修改对应断言，再尝试只对训练集加入随机变换。每次修改后都用同一张验证图片检查推理结果。
