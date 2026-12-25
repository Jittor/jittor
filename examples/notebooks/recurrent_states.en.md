# Carry GRU and LSTM states across sequence chunks

Three sensors stream two time steps each, then send three more. Can the model pick up where it left off on the second call? Use a single full-sequence pass as a reference to check every chunk’s output, state and sample order.

This CPU lesson uses equal-length sequences. For an introduction to recurrent networks, read [Recurrent networks](rnn.en.md). Use evaluation mode and disable gradient recording to focus on state handling during inference.

## Identify each axis

The input shape `(3, 5, 1)` describes three samples, five time steps and one input feature. Build a two-layer GRU with three hidden values per sample in each layer. `batch_first=True` puts the batch axis first in inputs and outputs. The state still starts with the layer axis.

<!-- cell:1 -->

| Variable | Shape | What it contains |
|---|---|---|
| `full` | `(3, 5, 3)` | Top-layer outputs at every time step |
| `final` | `(2, 3, 3)` | Final states of both layers |
| `final[-1]` | `(3, 3)` | Top-layer final state, equal to `full[:, -1]` |

Keeping only `full[:, -1]` discards the lower layer’s state. It is insufficient for continuing the two-layer computation.

## Split along time and carry the state

Split every sequence after the second step. The first call starts from the default zero state. Supply the entire returned state to the second call. Reassemble the outputs by concatenating along dimension one, the time axis.

<!-- cell:2 -->

The first assertion checks outputs at all time steps. The second checks final states across all layers. With fixed parameters and no dropout, the results should agree within floating-point tolerance.

## Check resets and changes in sample order

For a continuous record, omitting the previous state forgets the first two readings. If the second chunks arrive in reverse order, reorder the state to match them. The batch axis is zero for the input and one for the state.

<!-- cell:3 -->

Swapping the samples and their states together should reproduce the reference after restoring the original order. Resetting creates a measurable difference. In a streaming service, retrieve state by sensor ID. Start a new recording from zeros to keep histories independent.

## Keep both states with an LSTM

An LSTM returns a hidden state `h` and a cell state `c`. Pass them in that order as one tuple in the second argument of the next call. This single-layer, unidirectional model has hidden width four, so both states have shape `(1, 3, 4)`.

<!-- cell:4 -->

Check the second chunk’s output and both final states separately. The output alone does not give you the cell state. With a projected LSTM the last dimensions of the two states can even differ.

## Where do the two directions finish?

A bidirectional GRU reads left to right in one direction and right to left in the other. For sequence classification, concatenate the final states from both directions. The forward direction finishes at the last position of the original input. The reverse direction finishes at the first position.

<!-- cell:5 -->

The last axis of `outputs` has width six. The first three values come from the forward direction and the last three from the reverse direction. For this single-layer model, `end[0]` and `end[1]` already contain those two final states. On a live stream, future data for the reverse pass has yet to arrive. Use a unidirectional model when online outputs must match a full pass.

**Moving to real data** All rows here end at the same position. With right padding, the last time step may be padding. In a unidirectional model, use the lengths to select each sample’s last valid top-layer output. Masking a loss alone cannot undo state changes caused by padding. See [variable-length batches](variable_length_batches.en.md).
