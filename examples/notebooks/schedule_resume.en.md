# Resume a learning-rate schedule and check the next decay

A resumed job can use the correct learning rate for an entire epoch, yet miss the next decay. Train a linear model with two parameter groups and compare three trajectories: uninterrupted, fully restored, and restored without the scheduler. All data and computation stay local on CPU.

## 1. Give two parameter groups different rates

The model predicts wx + b. The slope w uses the global learning rate of 0.25; the intercept b overrides it with 0.125. Momentum is 0.5. [StepLR](../../docs/api/reference/step-lr.en.md) halves the rates every two scheduler calls. Record the rate each group actually uses. An explicit `lr` in the group takes priority over `opt.lr`.

<!-- cell:1 -->

## 2. Separate the rates used now from the next rates

Each epoch takes two optimizer steps, one per example. Advance the scheduler once at the end of the epoch. Moving `schedule.step()` into the inner loop would decay every two updates rather than every two epochs.

<!-- cell:2 -->

Each row shows the epoch, the rates used, the rates for the next epoch, and the updated w and b. The slope still uses 0.25 during epoch two. It first uses 0.125 in epoch three.

| Epoch | Used for w / b | After scheduling |
|---|---|---|
| 1 | 0.25 / 0.125 | 0.25 / 0.125 |
| 2 | 0.25 / 0.125 | 0.125 / 0.0625 |
| 3 | 0.125 / 0.0625 | 0.125 / 0.0625 |

## 3. Save at a defined point in the loop

Save after the last update and scheduler step of epoch three. Weights determine the current prediction; the optimizer holds momentum and current rates; the scheduler tracks when to decay next. A temporary file exercises a real disk round trip. Choose a persistent directory for a training job.

<!-- cell:3 -->

## 4. Rebuild objects before loading their states

Recreate the same groups in the same order. Use `assign` to update the parameters already owned by the optimizer. Rebinding local names to new tensors would leave the original objects in the optimizer. Construct both objects before loading the optimizer and scheduler dictionaries.

<!-- cell:4 -->

## 5. Verify the next decay

Restore a second copy without scheduler state. Both resumed runs start epoch four with rates 0.125 and 0.0625. At its end, the restored scheduler counts its fourth call. The fresh scheduler counts only its first.

<!-- cell:5 -->

At epoch five the fully restored run uses 0.0625 and 0.03125. Both parameters agree with uninterrupted training. The run missing its schedule uses twice those rates. As an exercise, move the save point to the end of epoch two. Predict which later epoch will first diverge and adjust the checks before rerunning.

When training with shuffled data, random augmentation or dropout, also restore random state and the data cursor. This example isolates the scheduler by using two points in a fixed order. See [checkpoints and resuming](checkpointing.en.md).
