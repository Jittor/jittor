# jittor.optim.Optimizer.load_state_dict

`jittor.optim.Optimizer.load_state_dict(state)`

<!-- implementation -->

Restore hyperparameters, optimizer history and pending gradients into the current optimizer. Loading keeps the current parameter objects. Their values come from the model checkpoint. Restore model weights first, construct the same optimizer class with the original grouping and parameter order, then call `opt.load_state_dict(state)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `state` | dict | Required | Dictionary returned by native [`opt.state_dict()`](optimizer-state-dict.en.md) or the corresponding part of a saved checkpoint. For a checkpoint with `"model"` and `"optim"` entries, pass `checkpoint["optim"]`. |

## Returns and side effects

Returns `None`. Do not assign the return value to `opt`. Loading matches parameters by group index and position within each group, skipping the saved `params` objects. Swapping two identically shaped parameters can assign momentum or moments to the wrong parameter because the loader does not match by name.

- Saved values such as the global learning rate, group settings and counters override their counterparts from construction. To change the learning rate, set `opt.lr` after loading and check each group for an explicit `"lr"` override.
- State tensors are copied and detached. NumPy arrays become detached `jt.Var` objects. The gradient lookup cache is rebuilt on demand, so look up restored gradients again with `p.opt_grad(opt)`.
- After loading a checkpoint taken after an update, start the next batch. For a checkpoint taken during accumulation, continue calling [`backward`](optimizer-backward.en.md) on the remaining examples. If all gradients are ready, call [`step()`](optimizer-step.en.md) directly. Calling [`zero_grad()`](optimizer-zero-grad.en.md) discards pending gradients.

## Example of resuming during gradient accumulation

The first microbatch contributes a gradient of 2. The second contributes 4 after resumption. The new optimizer starts with a deliberately different learning rate, which loading restores to 0.25. One update gives `3 - 0.25 * (2 + 4) = 1.5`. This example saves the model's only weight separately as a Python number.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([3.0])
opt = jt.optim.Optimizer([p], lr=0.25)
opt.backward((2 * p).sum())
weight = p.item()
state = opt.state_dict()

q = jt.array([weight])
resumed = jt.optim.Optimizer([q], lr=0.01)
result = resumed.load_state_dict(state)
assert result is None and resumed.lr == 0.25
assert resumed.param_groups[0]["params"][0] is q
assert q.opt_grad(resumed).item() == 2.0
resumed.backward((4 * q).sum())
grad = q.opt_grad(resumed).item()
assert grad == 6.0 and resumed.n_step == 2
resumed.step()
assert q.sync().location() == "cpu"
assert q.item() == 1.5 and p.item() == 3.0
print(resumed.lr, grad, q.item())
```

```text
0.25 6.0 1.5
```

## Format checks and older checkpoints

- Both `state` and its `defaults` entry must be dictionaries. For supplied groups, the group count, parameter counts and lengths of per-parameter lists such as momentum, moments and counters must match. Invalid lengths or out-of-range `_absent_grads` coordinates raise `ValueError`.
- Structural checks cannot guarantee that every buffer has the right shape or corresponds to the intended parameter. Check the mapping when changing the model, parameter order or algorithm. The native method cannot load the [Torch optimizer](../torch-optim.en.md) format directly.
- For older checkpoints without `_zero_grad`, the loader looks for nonzero gradient values to infer whether accumulation is in progress. This can synchronize the device and cannot distinguish cleared gradients from computed gradients that happen to be all zero.
