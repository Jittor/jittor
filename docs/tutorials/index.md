# 动手教程

[返回首页](../index.md) · [English](index.en.md)

先训练一个分类器，再选择感兴趣的方向。每一课都有 Notebook 和 Python 脚本，两者使用同一份代码。开始前请[安装框架](../getting-started/installation.md)。每篇单独启动一个 Python 进程或新的 Notebook 内核。画图需要 Matplotlib，包含 Torch 示例的课程还需要[兼容包](../compatibility/torch-shim.md)。

建议先运行 CPU 版。需要显卡、交互或联网的选做步骤会在正文中单独标出，Notebook 将它们保留为阅读单元，方便从头一次运行到底。

提供 CUDA 下载的课程可以直接运行 GPU 练习。只想在 CPU 上学习时，选择 CPU 版即可，选做的 GPU 步骤会保留在讲解中。

## 从数据到预测

- [第一次训练：从坐标预测类别](getting_started.md)
- [算子与 Var](basics.md)
- [设备与驻留：数据到底在哪](device_placement.md)
- [模型定义与训练](example.md)
- [自动求导：梯度是怎么来的](autograd_details.md)
- [检查点与断点续训](checkpointing.md)
- [保存推理快照，恢复后核对预测](inference_snapshot.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

getting_started
basics
device_placement
example
autograd_details
checkpointing
inference_snapshot
```
-->

## 数据准备与批量加载

- [数据加载与预处理：把数据喂进模型](data_pipeline.md)
- [用自己的图片训练分类器](image_classification.md)
- [把变长序列放进同一批，训练时忽略补位](variable_length_batches.md)
- [用 Torch 接口划分并复用训练集和验证集](torch_data_split.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

data_pipeline
image_classification
variable_length_batches
torch_data_split
```
-->

## 控制训练过程

- [分类、标签与回归任务怎么选损失函数](choosing_a_loss.md)
- [小批量训练：累积梯度再裁剪](gradient_accumulation.md)
- [冻结特征层，再分组微调](fine_tuning.md)
- [学习率调度与恢复训练：为什么要多检查一轮](schedule_resume.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

choosing_a_loss
gradient_accumulation
fine_tuning
schedule_resume
```
-->

## 精度、性能与扩展

- [混合精度：一个整数控制整张图](mixed_precision.md)
- [混合精度训练：从 FP32 对照到溢出恢复](amp_training.md)
- [性能与显存：先测量，再优化](profiler.md)
- [JIT、算子融合与异步执行](jit_and_async.md)
- [元算子：用三个算子拼出卷积](meta_op.md)
- [自定义算子：从几行源码到完整的 Op](custom_op.md)
- [用 Triton 写一个带偏置的 ReLU，并验证反向传播](triton_bias_relu.md)（CUDA 版另需 Triton）

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

mixed_precision
amp_training
profiler
jit_and_async
meta_op
custom_op
triton_bias_relu
```
-->

## 数值计算与信号处理

- [用 QR 分解拟合一条直线](least_squares.md)
- [用余弦相似度检索向量，再分块核对结果](vector_search.md)
- [用实数傅里叶变换定位和滤除干扰](spectral_filtering.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

least_squares
vector_search
spectral_filtering
```
-->

## 视觉和序列建模

- [训练一个残差网络：一个能读的对照实验](resnet_training.md)
- [循环网络：为什么普通 RNN 记不住，LSTM 能记住](rnn.md)
- [分段处理序列，正确传递 GRU 和 LSTM 状态](recurrent_states.md)
- [从零实现 Transformer](transformer.md)
- [从整段推理到逐步解码，检查因果注意力](causal_attention.md)
- [训练一个视觉 Transformer](vit_training.md)
- [训练一个 GPT 风格语言模型](gpt2_training.md)
- [LoRA：只训练一个低秩增量](lora.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

resnet_training
rnn
recurrent_states
transformer
causal_attention
vit_training
gpt2_training
lora
```
-->

## 生成模型

- [条件生成对抗网络（Conditional GAN）](conditional_gan.md)
- [深度卷积生成对抗网络（DCGAN）](dcgan.md)
- [WGAN-GP：把「判别器有多强」换成一个能读的数字](wgan_gp.md)
- [变分自编码器（VAE）：重建得好，不等于能生成](vae.md)
- [从零实现扩散模型](diffusion.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

conditional_gan
dcgan
wgan_gp
vae
diffusion
```
-->

## 用 Torch 接口迁移模型

- [用 PyTorch API 写 Jittor](torch_compat.md)
- [用 Torch 接口拆分和合并注意力头](torch_tensor_layout.md)
- [让注意力忽略填充，逐条核对变长批次](attention_padding.md)
- [从分类分数算到混淆矩阵和 F1](classification_metrics.md)
- [检查多分支模型的梯度和参数快照](gradient_branches.md)
- [用共享特征训练两个预测头](shared_heads.md)
- [把已有 PyTorch 脚本迁到 Jittor](torch_compat_migration.md)
- [把真实的生态库跑在 Jittor 上](torch_ecosystem.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

torch_compat
torch_tensor_layout
attention_padding
classification_metrics
gradient_branches
shared_heads
torch_compat_migration
torch_ecosystem
```
-->
