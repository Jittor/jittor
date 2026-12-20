# Build a Transformer encoder from tensor operations

A Transformer can mix information from two distant sequence positions in one attention layer. You will implement that layer, inspect the weights assigned to each position, and assemble a two-block encoder that learns to copy integer tokens. Because you know the correct output at every position, you can check both individual tokens and whole sequences.

The notebook runs on CPU using Jittor and NumPy. It generates random integer sequences locally. Familiarity with matrix multiplication and a basic training loop is enough to start. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Turn dot products into a distribution

Think of one query as asking which keys are relevant to its output. The dot product scores each candidate key. With independent, zero-mean, unit-variance components, a dot product across 64 components has standard deviation eight. Applying softmax to scores this far apart can put nearly all the weight on one position. Dividing by the square root of the head dimension controls that scale.

<!-- cell:2 -->

Compare the standard deviation before and after scaling, then compare the largest probability. The maximum is taken across all four queries, so it describes the most concentrated individual weight in this sample. The value 0.25 corresponds to distributing a query's attention equally among four keys.

<!-- cell:3 -->

The score tensor has axes `(batch, head, query position, key position)`. Softmax over the last axis makes every query's weights sum to one. The final matrix multiplication takes a weighted average of the value vectors, yielding one output per query. This example uses the same vectors as queries, keys and values.

## Decide which positions can see one another

An encoder may read the entire input. For next-token generation, each query can read only the prefix through its own position. Inspect the four-by-four causal mask separately so its effect is visible.

<!-- cell:4 -->

Rows index queries and columns index keys. Row zero should be concentrated on column zero. The last row may spread over all four columns. Adding a large negative number to prohibited scores before softmax makes their weights approach zero while the allowed weights still sum to one. Multiplying prohibited scores by zero would give them a finite score that could attract probability.

## Learn projections for several heads

A single linear map produces three projections for every token. Split the feature axis into equal heads, apply attention independently, then restore token order and join the head features. The output projection lets the layer combine what the heads found.

<!-- cell:5 -->

For width 32 and four heads, each head gets eight features. If you change these settings, the width must remain divisible by the head count. Confirm that an input of shape `(2, 6, 32)` returns the same shape before adding a residual connection.

## Represent order and build the encoder

Without a mask or position signal, permuting the input tokens permutes their self-attention outputs in the same way. Add a fixed vector to each embedding so that the representation can also depend on its position. Here sine and cosine at several frequencies fill the two halves of an even-width vector.

<!-- cell:6 -->

The table has a leading singleton axis for broadcasting across the batch. It is computed up to a chosen maximum length. Slicing selects the first few positions for shorter sequences. To accept longer inputs, use the sinusoidal formula to build a longer table.

<!-- cell:7 -->

Each block normalizes its input before attention and again before the feed-forward network. Each sublayer adds its output to its input. Attention mixes positions, while the feed-forward network applies the same nonlinear transformation independently to each position. Finally, a linear head produces one score per vocabulary entry at each position.

## Score the copy task two ways

The target sequence equals the input sequence. Draw a fixed evaluation batch with a separate seed and measure the untrained model first. A uniform guess is right about one time in twelve. The model's realized accuracy on this finite batch can differ from that value.

<!-- cell:8 -->

<!-- cell:9 -->

The training logits have shape `(32, 8, 12)`. Flatten the first two axes to obtain one row per token, and flatten the target in the same order. The encoder uses unrestricted self-attention for this task. Its input already provides the correct token at each position, so copying checks the embedding-to-logit path without requiring long-distance reasoning.

<!-- cell:10 -->

Whole-sequence accuracy requires eight correct decisions together. If loss falls but accuracy looks implausible, verify that `argmax` runs over the vocabulary dimension and that you use the index component of Jittor's result. Inspect the printed input and prediction for a systematic one-position shift.

## Use a packaged attention layer

The final example expresses the residual block with Jittor's Torch-compatible `MultiheadAttention`. Setting `batch_first=True` gives it the same layout as the manual implementation. The square-output loss lets you verify that gradients reach its combined projection.

<!-- cell:11 -->

To make order matter, change the target to the previous token and exclude the first position from scoring. Compare results with and without positional information. For examples of other targets, see [image classification with patch tokens](vit_training.en.md) and [causal next-token prediction](gpt2_training.en.md).
