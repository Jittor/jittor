# jittor.optim.Optimizer.state_dict

`jittor.optim.Optimizer.state_dict()`

<!-- implementation -->

Collect the optimizer's hyperparameters, update history and current gradient accumulation state for [resuming training](optimizer-load-state-dict.en.md). Usually, save this state alongside the model weights after a [`step`](optimizer-step.en.md). A checkpoint taken between microbatches also includes gradients waiting to be applied.

## Parameters

This method takes no arguments.

## Returns and structure

Returns a new Python dictionary. The call leaves parameters, gradients and counters unchanged.

| Key | Meaning |
|---|---|
| `state["defaults"]` | Public optimizer settings and state, including the global learning rate `lr`, backward pass count `n_step` and list of parameter groups `param_groups`. The exact fields depend on the algorithm. |
| `state["_zero_grad"]` | Boolean indicating that gradient buffers are still in their initial state or untouched since being cleared. Even if computed gradients are all zero, an update can still be pending. |
| `state["_absent_grads"]` | Pairs of `(group_index, parameter_index)` identifying parameters with no gradient throughout the current accumulation. On resume, this allows the optimizer to skip their momentum or decay updates. |

In `state["defaults"]["param_groups"][i]`, `params` lists the parameters in group `i` and `grads` holds their gradients once allocated. Other buffers follow the same order. For example, [SGD](sgd.en.md) stores momentum in `values`. [AdamW](adamw.en.md) stores first and second moments in `m` and `values`, respectively.

## Keeping state in memory

The optimizer copies state containers, NumPy arrays and tensors such as gradients and momentum. Tensor copies are detached and may require additional device memory. **Each group's `params` list is a shallow copy that still refers to the original parameter objects.** Further training changes the values visible through those references.

To save a resumable checkpoint, write both states together with `jt.save({"model": model.state_dict(), "optim": opt.state_dict()}, path)`. Also save the state of any learning rate scheduler or loss scaler in use.

## Example comparing a gradient copy with a parameter reference

The parameter starts at 2 and its gradient is 4. After an update, the optimizer's gradient is zero and the saved gradient is still 4. Reading the parameter through the saved `params` list gives its updated value of 1.

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
opt.backward((p * p).sum())
state = opt.state_dict()
group = state["defaults"]["param_groups"][0]
assert state["_zero_grad"] is False
assert state["defaults"]["n_step"] == 1
assert group["params"][0] is p
opt.step()

saved_grad = group["grads"][0]
assert saved_grad.sync().location() == "cpu"
assert saved_grad.item() == 4.0 and p.opt_grad(opt).item() == 0.0
assert group["params"][0].item() == 1.0
print(saved_grad.item(), p.opt_grad(opt).item(), p.item())
```

```text
4.0 0.0 1.0
```

## Common pitfalls

- This is the native format. Parameter groups are nested inside `defaults`. Looking for a top-level `param_groups` as in [Torch optimizers](../torch-optim.en.md) will fail.
- An optimizer dictionary alone cannot roll back a model. Loading keeps the current parameter objects, so restore model weights separately.
- For a checkpoint taken during accumulation, also record the sample count and position in the dataset. This lets you keep the same normalization denominator and avoid counting a microbatch twice.
