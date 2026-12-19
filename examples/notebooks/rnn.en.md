# How far can a recurrent network remember?

Imagine reading a stream of measurements. One arrives with a flag that means “remember this value.” More measurements follow, and only at the end do you have to report it. You will build a recurrent neural network (RNN) and a long short-term memory network (LSTM), measure how gradients travel through each, and train them on this recall problem.

The examples generate their inputs locally and select CPU. You need Jittor, NumPy and Matplotlib for the gradient plot. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

<!-- cell:1 -->

## Identify the time axis

Feed seven time steps for two examples into an RNN with three input features and five hidden features. Under the default layout, the output has shape `(7, 2, 5)`. The final state has shape `(1, 2, 5)` because this unidirectional module has one layer.

<!-- cell:2 -->

With `batch_first=True`, the output swaps its first two axes. The LSTM's final hidden and cell states keep their layer-first layout. A quick diagnostic is to use different sizes for batch and time so that swapping them shows up in a printed shape.

## Reconstruct the recurrence and follow its gradient

At each time step, project the current input and the previous hidden state into the same space, add both biases, and apply tanh. Reusing the built-in RNN's weights isolates this calculation from initialization differences.

<!-- cell:3 -->

The maximum absolute difference compares the manual final state with the built-in one. Next, make the final output sum the objective. Its gradient with respect to the *first* input measures how sensitive that output is to a change many steps earlier. Backpropagation multiplies the derivatives of successive steps, so repeated small factors can attenuate the signal.

<!-- cell:4 -->

<!-- cell:5 -->

Read down the columns of the table to compare architectures at one length. Read across a row to see how rapidly the signal changes from five to fifty steps. Each vertical interval on the logarithmic plot represents a multiplicative change. These measurements describe specific initializations. The next experiment tests whether a network can actually learn a dependency.

## Give the network a memory cell

An LSTM carries a hidden state and a cell state. In one affine projection it computes the input gate, forget gate, candidate value and output gate. The forget gate scales the previous cell state, and the input gate controls how much of the new candidate gets added. A forget gate close to one can preserve a value through many steps. The output gate controls how much of that memory appears in the hidden state.

<!-- cell:6 -->

Compare the entire hidden sequence and both final states. If the shapes agree but the numerical comparisons fail, check the order of the four chunks and the axis you split. Only the candidate uses tanh before the cell update.

## Learn to retrieve a marked measurement

Each training example has shape `(T, 2)`. The first feature is a random value in the interval from −1 to 1 and the second is a flag. Exactly one position is flagged. The other positions contain random distractors, so summing the values gives an unreliable answer.

<!-- cell:7 -->

A predictor that always returns zero has expected mean squared error of one third. With the notebook's hit criterion, absolute error below 0.2, it also scores about **20% hits** because one fifth of the target interval lies within that tolerance. Use both numbers when interpreting a trained model.

<!-- cell:8 -->

Both models process the same two features with 32 hidden units and predict one scalar from the final hidden state. The LSTM uses additional parameters for its gates. Training uses fresh generated batches, and the evaluation batch comes from a separate seed. The early-position score counts hits among examples flagged in the first quarter, where the required retention interval is longest.

<!-- cell:9 -->

<!-- cell:10 -->

Examine both hit rates at length eight before increasing the sequence to 32. The longer task uses the same update budget and introduces more distractors after an early flag.

<!-- cell:11 -->

<!-- cell:12 -->

If the plain RNN's long-sequence MSE is near one third and its hit rate is near 20%, its scores are close to the constant baseline. Compare the LSTM's early-position score on exactly the same cases. The assertions check the gap for this task and budget. To estimate a useful memory horizon for another task, repeat the experiment at intermediate lengths.

## Trace a truncation boundary

Backpropagation through time follows the computation that created each state. Detaching the state between chunks preserves its numerical value for the next chunk while cutting the derivative at that boundary. First observe the effect on a scalar product.

<!-- cell:13 -->

<!-- cell:14 -->

The second example drives an `LSTMCell` one step at a time and detaches both states at each boundary. With a terminal loss and chunks of four across twelve steps, only indices 8 through 11 receive input gradients. A cut immediately before the loss would sever even that final segment. When training with losses on multiple chunks, each chunk can provide its own learning signal.

## Select the right output in a stacked model

<!-- cell:15 -->

For this two-layer, unidirectional LSTM, `out[-1]` is the top layer's output at the final time and equals `hn[-1]`. The first layer's final state is `hn[0]`. In the Torch-compatible example below the sequence layout changes to batch-first. Select the last time step with `out_t[:, -1]`, then inspect the input projection's gradient after backpropagation.

<!-- cell:16 -->

For an exercise, group the recall results by the exact number of steps between the flag and the prediction. Plot hit rate against that distance and include a horizontal line at 20%. For an architecture that lets distant positions interact directly, continue with [Transformer attention](transformer.en.md).
