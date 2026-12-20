# jittor.nn.attention

[Contents](index.en.md) · [中文](nn-attention.md)

## Choose an attention interface

| What you have | Entry point | What it does |
|---|---|---|
| A sequence of embeddings | [MultiheadAttention](reference/attention-mha.en.md) | Applies learned projections, splits heads and merges the outputs. Can return the attention weights. |
| Projected queries, keys and values | [scaled_dot_product_attention](reference/attention-sdpa.en.md) | Computes weighted sums over keys for each head. |
| A list of ranges | [sequence_lengths](reference/attention-lengths.en.md) | Calculates a length for each interval. |
| A list of lengths | [cumulative_sequence_lengths](reference/attention-cumulative-lengths.en.md) | Produces offsets beginning with zero for packed sequences. |

## Check the mask before comparing the results

For a Boolean mask, `True` blocks a key in the multi-head module and allows a key in the scaled dot-product function. A floating mask is added to the scores. For example, use zero for an allowed entry and negative infinity for a blocked entry.

The [causal decoding lesson](../tutorials/causal_attention.en.md) compares a full pass with one or two queries over cached keys. For the Torch compatibility layer, see [padded batches](../tutorials/attention_padding.en.md) to compare valid positions against unpadded inputs.

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/attention-mha.en
reference/attention-sdpa.en
reference/attention-lengths.en
reference/attention-cumulative-lengths.en
```
-->

:::{autopublicmodule} jittor.nn.attention
:::
