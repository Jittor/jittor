# Train a tiny GPT and check its key/value cache

Given the prefix `3, 9, 3, 9`, can a model predict the next number without seeing it? Train a two-layer, GPT-style language model on alternating pairs, then generate tokens one at a time. You will implement two ways to generate from the same prompt, compare their logits, and time them at two output lengths.

You need Jittor and NumPy. All data comes from a local random generator, and the first cell selects CPU. If the query, key and value projections are new to you, start with the [Transformer encoder](transformer.en.md).

<!-- cell:1 -->

## Prevent the model from reading its answer

During training, position zero reads the first token and predicts the second. Position one reads the first two tokens and predicts the third. We compute all these predictions in one forward pass, which puts some of the correct answers inside the input tensor. The attention mask enforces what each position would know during generation.

<!-- cell:2 -->

Read the matrix one row at a time. Each query can assign probability to its own position and earlier ones. The cells above the diagonal correspond to future keys and receive zero probability after softmax. The allowed probabilities still sum to one. Adding the negative mask to the scores *before* normalization keeps both properties intact.

## Store the part of attention that can be reused

Causal attention leaves each past token's representation independent of later tokens. During generation, its previously computed keys and values therefore remain valid. Keep a separate pair of tensors for each layer. Within each tensor the axes are `(batch × heads, past positions, head width)`.

<!-- cell:3 -->

The first call with an empty cache processes the whole prompt and uses the usual causal mask. Subsequent calls in this example contain one new token each. Its query can see every available key, including its own, because there are no future keys yet. The square mask in this implementation supports prompt processing and single-token extensions. Extending an existing cache with several new tokens at once would require a rectangular mask aligned with the cached prefix.

## Tie the output projection to the embeddings

Each block adds causal attention and a feed-forward transformation through residual connections. The model uses learned absolute positions, so the position of a new token must be the number of preceding tokens, even if this call contains only one. The `offset` argument carries that information across calls. Position indices must stay within the configured context of 64.

<!-- cell:4 -->

The final projection scores each vocabulary entry with the corresponding row of the input embedding matrix. This shares the parameters that read and score a token. The token and position embeddings start with standard deviation 0.02. Check the *initial* cross-entropy against the loss of a nearly uniform distribution, about 2.77 for a vocabulary of 16. An unexpectedly large initial loss is a reason to inspect the embedding scale and the logits.

## Predict a continuation with a known rule

Draw 32 pairs of tokens and repeat each pair six times. Slicing off the last token gives inputs of shape `(32, 11)`. Slicing off the first gives labels of the same shape, one time step ahead. The second member of a newly drawn pair is random given the first. After seeing both, one can predict every remaining token by copying the one two places back in the completed sequence.

<!-- cell:5 -->

<!-- cell:6 -->

Inspect the first prediction separately from the remaining ten. The assertion checks all the predictable positions on the batch used for training. A small loss and exact predictions there establish that the model fits these examples. To check whether it generalizes the alternating rule, generate evaluation pairs that were absent from the training batch and repeat the position-by-position comparison.

## Generate from a prompt

Both implementations take the highest-scoring next token, append it, and repeat. In native Jittor the first component of the `argmax` result contains the index. The uncached version reevaluates the growing sequence. The cached version processes the prompt once and advances the absolute position for each new token.

<!-- cell:7 -->

Compare the two lists and look for the expected alternation. Equal greedy choices are a first check. Two score vectors can still choose the same winner while disagreeing on its margin over the alternatives.

## Measure cost and numerical agreement

<!-- cell:8 -->

Read the last column as cached milliseconds divided by uncached milliseconds. A value below one means the cached generator finished sooner. Each measurement includes a warm-up followed by repeated, synchronized timings. Generating more tokens gives the uncached path a longer prefix to recompute. The cached path still reads an expanding history, stores it, and concatenates tensors. Use the actual measurements on your device for both lengths.

<!-- cell:9 -->

The final numerical check computes logits at the last position in two ways. One pass processes the complete sequence. The other fills the cache with everything except the last token, then processes that token at its absolute offset. Comparing all 16 logits within tolerance catches errors invisible to greedy decoding. If the check fails, inspect the offset, the sequence axis used for concatenation and the layer owning each cache.

## Recognize the causal mask in the Torch API

The final example applies a square subsequent mask to an encoder stack in Jittor's Torch-compatible frontend. Inspect the diagonal and the prohibited upper triangle alongside the mask you built earlier. The input here contains feature vectors and the output retains their shape.

<!-- cell:10 -->

As a follow-up, compare the cached and uncached logits at *every* generation step and record the first divergent position. Repeating that comparison with prompts of several lengths exercises both the initial prompt pass and the change to single-token decoding.
