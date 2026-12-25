# Save and restore sharded checkpoints

[Contents](../index.en.md) · [中文](native-sharded-checkpoint.md)

A checkpoint stores training state for a later run. Sharding divides the writing among processes. To reduce resident parameter or optimizer memory during training, use [FSDP](native-fsdp.en.md) or [ZeRO-1](native-zero-optimizer.en.md).

## Check a restore in one process

This CPU example runs one update and saves model parameters and a custom step count. It restores into new objects and compares predictions. For real training replace the temporary directory with persistent storage.

```python
import tempfile
from pathlib import Path
import jittor as jt
from jittor.distributed import checkpoint

jt.flags.use_cuda = 0
model = jt.nn.Linear(3, 2)
opt = jt.optim.Adam(model.parameters(), lr=0.01)
x = jt.ones((4, 3))
opt.step((model(x) ** 2).mean())
expected = model(x).numpy()
with tempfile.TemporaryDirectory() as root:
    path = str(Path(root) / "step-1")
    checkpoint.save({"weights": model.state_dict(), "step": 1}, path)
    restored = jt.nn.Linear(3, 2)
    state = checkpoint.load(path)
    restored.load_state_dict(state["weights"])
    assert state["step"] == 1
    assert (restored(x).numpy() == expected).all()
    print(state["step"])
```

## Restoring weights versus resuming training

The example saves weights and a step count for inference or for starting a new training run with a fresh Adam optimizer. Exact continuation also requires Adam’s first and second moments, the random generator state and the data position.
Use `checkpoint.save_training_state` for the model, optimizer and RNG state. Track the data cursor separately.

Save after a completed optimizer step or `zero_grad()`. Pending accumulation is
unsupported. Native optimizer metadata must have `_zero_grad` set to `True` and
an empty `_absent_grads` list. If you change a gradient after clearing it, finish
the step or clear gradients again. The loader also accepts the `defaults`-only
schema used by older checkpoints and native ZeRO. It rejects partial or unknown
metadata before changing the model, optimizer or RNG state.

Restore requires matching model FQNs, shapes and dtypes,
optimizer class and ordered FQN/group bindings, the same execution backend and
visible CUDA RNG device count, and the same global rank set.
Model/optimizer metadata and all payload files are validated before target
owners are mutated. Invalid generator state rolls back the current RNG state.
Custom optimizer load hooks and concurrent mutation of target owners are not a
transactional extension point.

## Multiple processes

Initialize a native process group with a `Store`. Ordinary tensors are checked as identical replicas across ranks. For different slices use `TensorShard` with the global shape and offset in elements. Use `RankLocal` for state unique to each process.

1. Save after an update. Pending accumulated gradients cannot be restored from optimizer state.
2. All ranks use the same shared directory and call order. Keep metadata and all shard files together.
3. Recreate the same model structure, parameter order, dtypes, optimizer and world size. Read progress from `state` and restore the application’s data cursor.
