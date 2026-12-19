# Inspect devices and runtime settings

[Contents](../index.en.md) · [中文](runtime-introspection.md)

Distinguish visible devices, defaults for new tensors and actual placement. Use the read-only `jt.introspection` interface for the first two, and inspect a tensor’s `device` for the last.

```python
import jittor as jt

inventory = jt.introspection.capabilities.devices("cuda")
if inventory.capability.failed:
    raise RuntimeError(inventory.capability.reason)
print(inventory.count, inventory.devices)
view = jt.introspection.policy
before = view.snapshot()
with jt.runtime.scope(no_grad=not before.runtime["no_grad"]):
    assert view.runtime.no_grad != before.runtime["no_grad"]
assert view.runtime.no_grad == before.runtime["no_grad"]
```

The inventory lists logical devices visible to this process. A failed query with an unknown count differs from zero devices. The query does not switch execution to CUDA. Use the [installation check](../../getting-started/installation.en.md) to test computation.

`policy.startup` describes compiler and cache configuration. `policy.runtime` reflects the current scope. A snapshot keeps the original values for comparison after leaving a scope.
