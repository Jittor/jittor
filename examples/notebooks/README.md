# Jittor 教程

[在线阅读与下载](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/tutorials/index.html) · [English](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/tutorials/index.en.html)

这里维护教程正文和示例代码。每篇都是 **MyST Markdown**，由 Jupytext 生成
notebook；**生成物（`.ipynb`）不进仓库**，一律写到仓库之外。

下面是一条有顺序的学习路径。每篇都注明它教什么、需要什么前置、是否需要显卡。

---

## 从哪开始

**只有一个入口**：[第一次训练：从坐标预测类别](getting_started.md)。
它从安装讲到训练，全程 CPU 可跑完，不需要任何深度学习背景。

跑完这一篇之后，按你的背景选一条主线：

* **继续用原生 Jittor**（默认）→ 走下面的「第一线：原生 Jittor」。
* **手上已有 PyTorch 代码** → 从「第二线：PyTorch 兼容」开始，先核对数据、模型输出和梯度，再迁移完整训练脚本。

两条线可以都走，但**先走完一条**再换，混着读容易把两套设备模型和优化器语义记串。

---

## 第一线：原生 Jittor

### 一、基础

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [算子与 Var](basics.md) | 两个核心概念；异步计算与 `sync` | 否 |
| [用 QR 分解拟合直线](least_squares.md) | 验证最小二乘解，检查残差和数值秩 | 否 |
| [向量检索与分块搜索](vector_search.md) | 归一化向量，用 topk 和 gather 保留相似度与数据库编号 | 否 |
| [频谱分析与滤波](spectral_filtering.md) | 找出干扰频率，用原始长度还原信号 | 否 |
| [设备与驻留](device_placement.md) | 数据到底在哪；全局 `use_cuda` 与 per-tensor 的差异；**读一个设备张量会把它搬走** | 部分小节需要 |
| [模型定义与训练](example.md) | `Module`、参数、优化器、完整训练循环 | 否 |
| [分类、标签与回归任务怎么选损失函数](choosing_a_loss.md) | 检查标签形状、权重和损失梯度 | 否 |
| [数据加载与预处理](data_pipeline.md) | 定义样本，检查批次数、读取顺序和预处理结果 | 否 |
| [用自己的图片训练分类器](image_classification.md) | 读取分类目录，检查像素值、训练并预测单张图片 | 否 |
| [变长序列合批](variable_length_batches.md) | 自定义补齐和掩码，核对梯度和整轮误差 | 否 |
| [检查点与断点续训](checkpointing.md) | 训练状态包含哪些部分；为什么只存权重会静默毁掉续训；`load_state_dict` 为什么不报错 | 否 |
| [保存和核对推理快照](inference_snapshot.md) | 区分参数、持久缓冲区和临时计数器，在新模型上还原预测 | 否 |
| [学习率调度与恢复](schedule_resume.md) | 两组参数的实际学习率、调度时机和恢复后的第二轮 | 否 |

**建议按上面的顺序读。**「设备与驻留」放在训练之前是有意的：Jittor 的设备模型与
PyTorch 不同，不先弄清楚，后面的性能问题会归因到错误的地方。

### 二、执行与求导机制

这两篇讲 Jittor 内部怎么跑：一篇是执行（先建图、后融合、异步），一篇是求导。它们解释的
是 Jittor 与 PyTorch 在语义上的几处关键差异——读懂之后再写训练循环，能省掉很多
「结果对不上但又不报错」的排查。

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [JIT、算子融合与异步执行](jit_and_async.md) | 惰性图是怎么执行的；一串小算子如何被融合成一个核；打断融合的代价；编译缓存命中什么 | 否 |
| [自动求导](autograd_details.md) | `jt.grad` 把梯度当返回值；什么时候会静默拿到全 0；梯度存在优化器里；累加与 `zero_grad` | 否 |
| [累积梯度与裁剪](gradient_accumulation.md) | 不等长小批次的权重、裁剪时机与最后一个窗口 | 否 |
| [冻结特征层，再分组微调](fine_tuning.md) | 区分 eval、no_grad 与冻结，并核对两组参数的更新量 | 否 |

### 三、扩展 Jittor

想理解它为什么能这样表达算子、或者想加一个自己的算子，读这两篇。

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [元算子](meta_op.md) | 用三个元算子拼出卷积——Jittor 的算子表达方式；**与 `nn.Conv2d` 对拍并看融合后的内核** | 否 |
| [自定义 C++ 与 CUDA 算子](custom_op.md) | 三条路怎么选；`jt.code` 的内核源码；**为什么反向必须自己写**；双后端写法 | 部分小节需要 |
| [用 Triton 实现带偏置的 ReLU](triton_bias_relu.md) | 检查分块和掩码，用 NumPy 对照输入与偏置的梯度 | CPU 可做对照，完整内核需要 NVIDIA CUDA 和 Triton 3.9.0 |

### 四、训练实战

按从简到繁排列。每篇都是可以跑起来的完整模型。

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [残差网络训练](resnet_training.md) | 完整的分类训练流程（划分、逐 epoch 评估、`eval()` 模式）；**残差 vs 普通卷积的对照实验**；一个与教科书预期相反的读数 | 否（约 2.5 分钟） |
| [循环网络](rnn.md) | 隐藏状态与 BPTT；**普通 RNN 与 LSTM 在长依赖上的实测差距**；截断 BPTT 剪断了什么 | 否（小规模） |
| [分段处理序列](recurrent_states.md) | 传递 GRU 和 LSTM 状态，在样本调序后核对输出 | 否 |
| [从零实现 Transformer](transformer.md) | 注意力的实现细节；**缩放系数与因果掩码的实测**；在一个已知满分的复制任务上训练到 1.000 | 否（小规模） |
| [因果注意力与逐步解码](causal_attention.md) | 用前向和梯度检查未来信息泄漏，核对缓存对应的实际位置 | CPU 可完成，另有 CUDA 对照 |
| [视觉 Transformer 训练](vit_training.md) | patch embedding、class token 与位置编码；**可学习位置 vs 正弦的对照**；注意力图为什么不能过度解读 | 否（小规模） |
| [训练 GPT 风格语言模型](gpt2_training.md) | 因果掩码与权重共享；**KV 缓存的正确性检验与两种长度上的开销量** | 否（小规模） |
| [从零实现去噪扩散模型](diffusion.md) | DDPM 的前向与反向；**两次消融给出两种失败方式，且各骗过一个指标** | 否（小规模） |
| [LoRA 参数高效微调](lora.md) | 只训练低秩增量；冻结、恒等初始化、合并回权重三个性质都要实测；**rank 阶梯与它的前提** | 否（小规模） |

`rnn.md` 是这一组里唯一处理**变长输入**的一篇，也是唯一把「为什么这个结构不行」当成
主线的一篇：它用一个能测的记忆任务，把「普通 RNN 学不会长依赖」从经验说法变成一个
可以复现的数字；`transformer.md` 接着给出绕开这条路的方法。

### 五、性能

模型跑通之后再读这两篇。先正确，再快。

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [性能分析器](profiler.md) | 找出时间花在哪个算子上 | 否 |
| [混合精度](mixed_precision.md) | 用**一个整数**控制整张图的精度策略；十个算子的实测 dtype 表；为什么 `exp` 被单独留住；与 `autocast` 的关系 | 部分小节需要 |
| [混合精度训练与恢复](amp_training.md) | 用完整批次核对累积、取消缩放和裁剪，观察非有限梯度跳步与恢复 | 最后一步需要 CUDA |

### 六、生成模型

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [条件生成对抗网络](conditional_gan.md) | 条件是怎么接进生成器和判别器的；**原生 Jittor 与 PyTorch 兼容两种写法**；怎么用指标检验条件真的生效 | 否 |
| [深度卷积生成对抗网络](dcgan.md) | 用卷积替换全连接；`ConvTranspose` 的尺寸与权重布局；**判别器强弱的对照实验**；模式塌缩怎么发现 | 否 |
| [WGAN-GP](wgan_gp.md) | 把「判别器有多强」换成一个能读的距离估计；Lipschitz 约束与梯度惩罚；**一个会把惩罚悄悄变成常数的写法陷阱** | 否 |
| [变分自编码器](vae.md) | 重参数化技巧；KL 项的闭式解；β 阶梯上的三种失败方式；**为什么「重建得好」会选错模型** | 否 |

这四篇不需要显卡、不需要下载数据。`conditional_gan.md` 同时站在两条线的交叉点上：前半段是
原生 Jittor，后半段用 PyTorch 兼容层把同一个模型再写一遍——想快速看清两种 API 的差别，
这一篇是最短的入口。`dcgan.md` 是它的续篇：把网络换成真正的卷积结构，并用一次对照实验说明
判别器过强和过弱分别会发生什么。`wgan_gp.md` 再往前一步，换掉损失函数本身，让训练的好坏
第一次有一个能读的数；`vae.md` 走另一条路（似然下界），重点在「怎么判断它学会了」。
**`dcgan.md` 和 `wgan_gp.md` 明显更重**（CPU 上各约五分钟，大半是卷积算子的即时编译）；
`vae.md` 是纯 MLP，一分钟以内。

配套的可运行 Web 示例在 [`examples/gan/`](../gan/README.md)。

---

## 第二线：PyTorch 兼容

这条路讲的是「不重写代码」：激活兼容层之后，PyTorch 的 API 由 Jittor 实现。

| 教程 | 教什么 | 需要显卡 |
| --- | --- | --- |
| [用 PyTorch API 写 Jittor](torch_compat.md) | 怎么激活；激活后张量/模型/自动求导怎么用；设备与混合精度 | 部分小节需要 |
| [拆分和合并注意力头](torch_tensor_layout.md) | 检查元素顺序、步长、视图与副本 | 否 |
| [注意力与变长批次](attention_padding.md) | 核对键掩码、查询掩码和有效长度，比较批量与逐条推理 | 否 |
| [划分与复用数据集](torch_data_split.md) | 保存划分、检查样本对应关系、复用训练集统计量 | 否 |
| [混淆矩阵和 F1](classification_metrics.md) | 从分类分数计算逐类指标，避免尾批引入偏差 | 否 |
| [多分支模型的梯度和快照](gradient_branches.md) | 观察中间梯度，控制反向传播并保存独立副本 | 否 |
| [用共享特征训练两个预测头](shared_heads.md) | 用 ModuleDict 保存多个预测头，手算 GLU 和两项损失的共享梯度 | 否 |
| [把已有 PyTorch 脚本迁到 Jittor](torch_compat_migration.md) | 同一计算两种写法的数值对照；哪些**不用改**；跨前端存档的静默陷阱；兼容层的实测开销 | 否 |
| [把真实的生态库跑在 Jittor 上](torch_ecosystem.md) | 以第三方库为例，核对依赖版本和运行结果 | 否 |

建议先激活兼容层，用同一组样本编号检查数据加载，再对照迁移前后的预测和训练过程。依赖第三方库时，先检查对应库的版本与支持范围。

原生写法与兼容写法的对照速记：

| | 原生 Jittor | PyTorch 兼容层 |
| --- | --- | --- |
| 前向方法名 | `execute` | `forward` |
| 训练一步 | `optim.step(loss)` | `zero_grad()` / `backward()` / `step()` |
| 设备 | 全局 `jt.flags.use_cuda` | 全局，或按 PyTorch 语义 `.cuda()` |
| 入口 | `import jittor as jt` | 先 `activate()` 再 `import torch` |

支持范围和已知限制见 [Torch 兼容指南](../../docs/compatibility/torch.md)。

---

## 在本地打开

### 1. 装教程工具链

```bash
python -m pip install -r requirements/examples.txt
```

### 2. 把 Markdown 源生成 notebook

生成物写到仓库之外，避免在工作区留下 `.ipynb`：

```bash
STATE="${JITTOR_LAB_ROOT:-../jittor-lab}/_state/notebooks"
mkdir -p "$STATE"

# 只生成一篇
python -m jupytext --to ipynb \
  --output "$STATE/getting_started.ipynb" examples/notebooks/getting_started.md

# 或者一次生成全部（保留目录结构）
cp -R examples/notebooks/. "$STATE/"
find "$STATE" -type f -name '*.md' ! -name README.md ! -name '*.en.md' -print0 \
  | xargs -0 -n1 python -m jupytext --to ipynb
```

### 3. 启动 Jupyter

```bash
python -m notebook --ServerApp.root_dir="$STATE"
```

在浏览器里打开刚生成的 `.ipynb` 即可。第一次执行代码单元会比之后慢——那是 Jittor 在
即时编译算子；第二次就快了。

### 4. 离线校验（维护者）

生成、静态契约与离线 CPU 冒烟一次跑完：

```bash
python -m nox -s tutorials
```

---

## 写教程的约定

每课的中文 MyST 文件包含所有可执行代码。对应的 `.en.md` 文件维护英文讲解，使用独立一行的 `<!-- cell:1 -->` 等标记按顺序引用同一批单元。在 `docs/tutorials/` 配对登记课程入口，并加入两种语言的课程目录。网站构建会校验引用，生成中英文网页、Notebook 和 Python 脚本。用 Jupytext 直接导出时只选中文 MyST 源文件，英文版从网站下载。


notebook 单元格用这些执行标签：

- `network`：需要下载数据或其它远程资源。
- `cuda`：需要或显式启用 CUDA。
- `gan`：属于 GAN 工作流。
- `long-running`：训练或其它昂贵操作。
- `interactive`：产生交互式或帮助类输出，不适合冒烟运行。
- `skip-execution`：不纳入仓库维护的 CPU 冒烟测试。

带 `network`/`cuda`/`long-running` 的单元格**必须同时带 `skip-execution`**；带
`skip-execution` 的单元格**必须**给出一个原因标签。

生成的 notebook 不得带有已保存的输出或执行计数。MyST 源里不得出现机器相关的
缓存、home 或环境路径。

**新增一篇教程时，必须同时把它加进上面的学习路径。**
`tests/integration/test_notebooks.py` 会检查这一点：目录里有而路径里没有的教程会让
门禁变红。一篇没人知道该在什么时候读的教程，和一篇不存在的教程价值相同。
