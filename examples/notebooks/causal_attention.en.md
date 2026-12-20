# Check causal attention from a full sequence to incremental decoding

Can a model see a later answer while predicting the next token? Use five positions and two attention heads to check the outputs, gradients and incremental decoding. You will also see why a single query reading cached history may attend only to the first position when the causal flag is enabled.

The first six steps run on a CPU with NumPy and Jittor. The last cell repeats the main checks on CUDA. For background on queries, keys and values, see [Build a Transformer from scratch](transformer.en.md).

## Start with the positions each query can read

Write Q, K and V for queries, keys and values. Each has shape `(1, 2, 5, 4)` for batch, heads, positions and features per head. Dot products pair the two position axes, giving scores of shape `(1, 2, 5, 5)`. In the last two axes a row identifies the querying position and a column identifies a key.

<!-- cell:1 -->

A one in the lower triangle means visible. Row zero reads only column zero. Row two reads columns zero through two. A position can read its own token. For next-token training, shift the targets by one position as well. A causal mask does not shift the targets for you.

## Compute the weights and output with NumPy

Take the dot product for each query and key, then divide by the square root of the head width, which is two here. Negative infinity gives invisible positions zero mass after exponentiation. Subtract the row maximum first to avoid overflow. This reference assumes that every row has at least one visible key.

<!-- cell:2 -->

Every row should sum to one along the last axis. The only visible key in the first row must have weight one, so the first output equals the first value vector. This check follows from visibility alone and works regardless of the random values.

## Compare two ways of expressing causality

The native `scaled_dot_product_attention` function accepts `is_causal=True`. Alternatively, pass a Boolean matrix broadcastable to the score shape. Here `True` allows access. Both heads share this matrix. Set `dropout_p` to zero for inference.

<!-- cell:3 -->

The output shape is `(1, 2, 5, 4)`. Its position count comes from the queries and its final width comes from the values. Both calls should agree element by element with the reference. The [Torch multi-head attention module](attention_padding.en.md) uses a different Boolean mask convention.

## Change future values and check the backward pass

Add 100 to the last two value vectors. If any of the first three outputs change, future information has leaked. Check that later outputs actually change too, so the experiment cannot pass simply because the perturbation had no effect.

Sum only the first three output rows. With Q and K fixed, the gradient of each value vector is the sum of its column in the first three weight rows, repeated over all features. The last two columns must contribute zero.

<!-- cell:4 -->

Inspect the gradient of the first feature in the first head. The last two values should be zero. The first three should add up to about three because each selected row contributes one. This check specifically covers V.

## Decode one step at a time using only the available prefix

At step i there is one query row and only the first `i + 1` keys and values. Slices simulate an existing cache, omitting projection and cache updates. With no future keys present, the query may read the entire prefix.

<!-- cell:5 -->

Look at the last call. One query and five keys form a one-by-five score matrix. The default causal rule aligns the upper left corners. The local query index is zero, so `top_left` reads only key zero and equals the first value vector. This differs from the final row of the full pass. With one query and only valid history in the cache, use `is_causal=False`.

## Use absolute positions to decode two rows at once

Suppose three tokens have been processed and positions three and four are added together. Both queries share five keys, but position three still cannot see position four. Comparing absolute query and key positions reconstructs the last two rows of the full mask.

<!-- cell:6 -->

The first printed row ends in zero and the second contains only ones. For batches with unequal sequence lengths, intersect this visibility matrix with the valid keys for each example.

## Repeat the check on CUDA

Recreate the inputs in the device scope. Verify the residency of both output and gradient before comparing to the same reference. The tolerance allows small differences in floating-point accumulation order between kernels.

<!-- cell:7 -->
