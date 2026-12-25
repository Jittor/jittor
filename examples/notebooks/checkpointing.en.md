# Saving a checkpoint and resuming training

The first prediction after a restart might look exactly right even if the next training step goes wrong. A model's parameters determine that prediction. The optimizer's history also influences the next update. To see the difference, you will interrupt a three-step CPU training run and compare the final weights with an uninterrupted reference. You need NumPy, [Jittor](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html), and a writable temporary directory. The examples generate their own data.

## Inspect the state of a training run

<!-- cell:1 -->

A linear layer with two input features and three outputs has a `(3, 2)` weight and a length-three bias. Its state dictionary associates names with their tensors. SGD with momentum has a separate state dictionary. Look inside `defaults` for parameter groups and a step counter. A group can also hold per-parameter state, including the momentum buffers. Save the complete optimizer state dictionary so its bookkeeping travels with the buffers.

<!-- cell:2 -->

The fixed batch has eight rows, two input features per row, and three target values per row. After two steps, the checkpoint stores the model and optimizer dictionaries under distinct keys. Reading it back immediately lets you check the keys and inspect the type of the restored weight before attempting to resume. Load checkpoint files from trusted sources because this format uses Python serialization.

<!-- cell:3 -->

For inference, the model's `save` and `load` methods provide a shorter path. Create a fresh instance of the same architecture, load the saved values, and compare its weight with the trained model's weight. The file size is incidental. The value comparison tells you whether the parameter you examined survived the round trip.

## Compare the next update

<!-- cell:4 -->

Run three uninterrupted steps to establish a reference. Every call to `new_model()` resets the seed and constructs the same initial layer. Reusing the same inputs and targets removes differences in batch order from this experiment. The displayed list contains the six entries of the final weight, rounded for inspection.

<!-- cell:5 -->

Recreate the model and construct an optimizer over **that model's parameters**. Restore the two dictionaries into their respective owners, inspect the restored step counter, and run one more step. The resulting weights should agree with the reference to the tolerance in the comparison. This checks whether the next update behaved correctly after deserialization.

<!-- cell:6 -->

Now restore only the weights and repeat the same third step. Just before that step, the loaded model has the same parameters as it did at the checkpoint. The fresh optimizer has an empty momentum history, so the third update takes a different direction or magnitude. Comparing the two final weights isolates this effect. For this experiment the optimizer state and model state capture the relevant changing quantities because the batch is fixed and the layer is deterministic.

In a longer run, record the progress you need to resume, such as the next batch or epoch, learning-rate scheduler state, and configuration. If sampling, augmentation, or dropout uses randomness, restore the relevant generators and data position too. A practical test is to checkpoint immediately before a known update and compare the next batch, its loss, and the resulting parameters after restart.

## Check which parameters were restored

<!-- cell:7 -->

The second model has two named parts, `trunk` and `head`. A checkpoint containing only `trunk.*` entries can initialize a shared feature extractor while leaving the head freshly initialized. Native module loading can accept a partial mapping and return `None`. For an intentional partial load, specify the subset you expect and verify that it matches. For an exact restart, compare all the saved and destination names.

<!-- cell:8 -->

A matching name can still identify an incompatible weight. Here the checkpoint offers a `(5, 5)` matrix where `trunk.weight` requires `(4, 2)`. Native loading raises a size-mismatch error for this case. Check the layer's input and output feature counts against the checkpoint. For a full restore, validate the shapes before applying the dictionary because compatible entries may be processed during the same load.

<!-- cell:9 -->

The helper compares named parameter values against an expected dictionary. Using only the trunk as the expectation checks the intentional partial load. Using the original full model as the expectation reveals the untouched head. When adapting this helper, compare the two sets of keys in both directions and check shapes before calling a numerical comparison. Use an appropriate tolerance for the saved dtype.

<!-- cell:10 -->

Renaming `trunk` to `body` changes its checkpoint keys even though the two linear layers have identical dimensions. The old head still matches. An intentional rename needs a mapping from each old name to its new name and a matching forward definition. Verify the mapped values and compare predictions on a fixed input before continuing training.

**Try it.** Repeat the resume experiment with zero momentum. Predict which differences disappear, then compare the counters as well as the weights. For a stronger restart check, compare the bias and predictions on a second fixed batch too. Revisit [Defining and training a model](example.en.md) for the relationship between layer attributes, parameter names, and optimizer construction.
