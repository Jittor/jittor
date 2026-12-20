# Save an inference snapshot and verify the restored predictions

When validation reaches a new high, how do you keep that particular model? Save a regressor with just two inputs, deliberately change a parameter, then create a fresh model and reproduce the original predictions. This CPU exercise uses a temporary directory and requires no model download.

This lesson focuses on inference. To continue training at the same update, also restore the optimizer and scheduling state as described in [checkpointing](checkpointing.en.md).

## Identify three kinds of state

Suppose the two training features have means of one and two. The model subtracts the means before a linear transformation. They affect predictions even though the optimizer does not update them. We also count calls, but the counter can start at zero on each launch.

<!-- cell:1 -->

We set the weights and bias by hand for an easy numerical check. A dropout probability of one makes the difference between training and evaluation unmistakable. Choose a probability that retains useful features when training a real model.

## Inspect what the optimizer and snapshot can see

<!-- cell:2 -->

| Name | Role | `parameters()` | `state_dict()` |
|---|---|---|---|
| `head.weight`, `head.bias` | Learnable parameters | Included | Included |
| `center` | Persistent buffer for the input means | Excluded | Included |
| `calls` | Nonpersistent counter for this run | Excluded | Excluded |

Use `named_parameters()` and `named_buffers()` to locate each entry. In `head.weight` the dot separates the submodule and parameter names. `stop_grad()` controls differentiation. Use `register_buffer` to register a tensor as a buffer.

## Choose a reference prediction

Training drops every feature, leaving only the bias of 0.5. In evaluation, the first centered sample is `[2, 0]`, giving `2 × 2 − 0 + 0.5 = 4.5`. The second becomes `[0, -1]` and gives 1.5.

<!-- cell:3 -->

`eval()` changes layer behavior. `no_grad()` disables gradient recording for the current computation. Choose the mode again when restoring a model. The counter should now read two.

## Check that saved values stay independent

Keep the default state dictionary and also export NumPy arrays. Use `assign` to increase the bias by ten, simulating a later update. Predict which dictionary still contains 0.5.

<!-- cell:4 -->

The default dictionary references the same bias tensor as the model, so its value is now 10.5. The exported array still contains 0.5. Take an independent snapshot when the validation score improves. Host export can synchronize and copy data, so avoid doing it on every training step.

## Check keys, shapes and dtypes before loading

Native `load_state_dict` accepts partial state. Loading only the linear layer would leave the new model with zero means. It would run and give different predictions. This example requires a complete restore, so validate the entire mapping before writing to the model.

<!-- cell:5 -->

Expect the message to identify the missing `center`. The local `load_exact` helper checks ordinary numeric arrays against the current model. It cannot detect a change in feature order. Keep the feature names, order and preprocessing rules with a deployed model.

## Read the snapshot from disk and compare on the same batch

Use an `npz` archive to store the named arrays. The Python class defines the model structure and the archive stores the arrays. To keep a real snapshot, replace the temporary path with a persistent one.

<!-- cell:6 -->

Expect predictions `[4.5, 1.5]` and a counter of one. The restored predictions match the original model and the counter starts with the first new call. Before deployment, keep a small reference batch and compare outputs on both sides of the save. This can catch missing preprocessing or a forgotten switch to evaluation mode.
