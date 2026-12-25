# Mask padding in attention and check each sequence separately

Batch two sequences of lengths two and three. The last entry of the shorter one is padding. Even a large value there should leave the real positions unchanged. Use two attention interfaces to do the same job, then remove the padding and run each example separately to check the result.

Run Jittor’s Torch compatibility layer in a fresh CPU process or notebook kernel. See [Using the PyTorch API with Jittor](torch_compat.en.md) for setup. To review multi-head tensor layouts, start with [splitting and merging attention heads](torch_tensor_layout.en.md).

## Build a padding mask from lengths

Each position has four features. Set all four padding values to eight so errors are easy to spot. Compare each position with the true length to construct the mask. Zero can occur in real features, so a value alone cannot tell you whether a position is valid.

<!-- cell:1 -->

The first row should be `[False, False, True]` and the second all `False`. The name `blocked` reminds us that it marks keys to exclude.

## Ask the multi-head module for attention weights

Use two heads of two features each. Set all three Q, K and V projections and the output projection to identity matrices, and disable bias and dropout. This lets us feed the inputs directly into the NumPy reference below. In a trained model these projections are usually learned.

<!-- cell:2 -->

With `batch_first=True` the input and output use batch, position and feature order. Setting `average_attn_weights=False` keeps the head axis, so the weights have shape `(batch, heads, queries, keys)`. The printed weights are for the first head of the first example. Its final column should contain only zeros.

## Check the masked axis with NumPy

Compute dot products for each head and divide by the square root of the head width. Expand the mask to `(B, 1, 1, S)` so all heads and all queries in each sequence exclude the same keys. Both sequences have at least one real position, giving every row a valid normalization denominator.

<!-- cell:3 -->

Why is the last output row of the first sequence nonzero? `key_padding_mask` excludes columns corresponding to padded keys. The query in the last row can still read the two valid values. Including that row in a mean would distort the shorter sequence’s representation.

## Reverse the Boolean convention for the functional API

| Interface | Example mask shape | `True` means |
|---|---|---|
| `MultiheadAttention` with `key_padding_mask` | `(B, S)` | Block this key |
| `scaled_dot_product_attention` with `attn_mask` | `(B, 1, 1, S)` | Allow this key |

The function expects separate heads. Swap the position and head axes, invert `blocked` with `~blocked` to mark visible keys and merge the heads afterward. These two paths should produce matching features.

<!-- cell:4 -->

Invert only Boolean masks. Floating masks are additive, commonly using zero to keep a score and negative infinity to exclude it. Boolean inversion does not apply to them. To hide future positions too, intersect the visibility mask with a [causal mask](causal_attention.en.md).

## Pool valid query rows only

Set padded query outputs to zero and divide by each sequence’s actual length. Zeroing those rows and averaging over the full length of three would still scale the first example by two thirds.

<!-- cell:5 -->

`blocked.unsqueeze(-1)` has shape `(2, 3, 1)`, with the final axis broadcast across all four features. `keepdim=True` keeps the denominator at `(2, 1)` so each row uses its own length. If empty sequences are allowed, define a separate rule for them before dividing.

## Compare with the same inputs without padding

Slice each example to its true length and run the same module again. No padding remains, so no mask or special averaging is required. Compare the valid positions first and then the pooled vectors.

<!-- cell:6 -->

When individual positions differ, inspect key visibility, broadcast axes and dropout. When only the pooled result differs, check the query mask and the denominator.
