# jittor.nn.attention

[返回目录](index.md) · [English](nn-attention.en.md)

## 选择注意力接口

| 手头的数据 | 接口 | 完成的操作 |
|---|---|---|
| 尚未拆头的序列特征 | [MultiheadAttention](reference/attention-mha.md) | 用可学习的参数投影输入，拆分注意力头，再合并输出。可返回注意力权重。 |
| 已投影的查询、键和值 | [scaled_dot_product_attention](reference/attention-sdpa.md) | 每个头独立计算查询与键的分数，对值向量加权求和。 |
| 一组位置区间 | [sequence_lengths](reference/attention-lengths.md) | 计算各区间的长度。 |
| 每条序列的长度 | [cumulative_sequence_lengths](reference/attention-cumulative-lengths.md) | 生成从零开始的累积偏移量，用于在打包数据中定位各条序列。 |

## 对照结果前先核对掩码

布尔掩码中的 `True` 在多头模块中表示屏蔽，在缩放点积函数中表示允许读取。浮点掩码会加到分数上，通常用零保留某个位置，用负无穷屏蔽。

[因果注意力教程](../tutorials/causal_attention.md)将整段推理与使用历史键值的单步、双步解码进行比较。使用 Torch 兼容接口时，可以通过[变长批次教程](../tutorials/attention_padding.md)检查有效位置与去除填充后逐条计算的结果是否一致。

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/attention-mha
reference/attention-sdpa
reference/attention-lengths
reference/attention-cumulative-lengths
```
-->

:::{autopublicmodule} jittor.nn.attention
:::
