# Single-device training on Ascend 910B

[Contents](../index.en.md) · [中文](ascend-910b.md)

Partial support. Use Linux, the Ascend driver and a CANN 9 toolkit for the 910B. ACL runs operations on the NPU. HCCL provides multi-device collectives. Start with a single device.

## Prepare the device

1. Check the allocated device and chip model with `npu-smi`. Containers also need access to the driver.
2. Load the installed CANN `set_env.sh` in the shell running Python. Check that `atc` and the operator package belong to the same installation. Skip this step if the cluster already loads CANN.
3. Install the [Jittor core package](../../getting-started/installation.en.md). When multiple backends are present, select `JT_BACKEND=acl` before import. `jt.compiler.has_acl` indicates an ACL build. `jt.flags.use_acl` controls accelerator execution.

## Check for CPU fallback

This diagnostic reports a missing backend on hosts without ACL. On an ACL host it enables the accelerator and checks an elementwise computation.

```python
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

if not jt.compiler.has_acl:
    print("ACL unavailable")
else:
    assert jt.get_device_count() > 0, "No visible device"
    jt.flags.use_acl = 1
    with forbid_backend_fallbacks():
        y = jt.ones((2, 3)) + 1
        jt.sync_all(True)
        assert y.location() == "device"
        assert y.sum().item() == 12
        print(y.device)
```

Only operations identified as unsupported during preflight can request fallback. Setting `jt.runtime.backend_fallback` to `error` rejects these requests. The debugging policies `warn` and `allow` permit some work on CPU. If an operator fails, isolate it with the same shapes and dtypes and check its device support.

[310P inference](ascend-310p.en.md) requires different precision choices. On 950PR, check the model with the installed driver and CANN version.

## Troubleshooting by error

On a 910B3, confirm the device with `npu-smi info`. Record the operator name, return code, shape and dtype. Use `backend_fallback=error` and compare `jt.core.backend_fallback_count()` before and after computation. Even rejected requests can affect the counter.

| Symptom | Next step |
| --- | --- |
| `aclnn workspace-size query failed` | The query failed before allocation. Check CANN versions and input requirements. |
| `ACL workspace allocation failed` | Inspect `workspace requested bytes` and `workspace allocator`. Reduce the batch size. Compare `before-workspace`, `after-workspace` and memory after process exit. |
| `ACL operator has no registered launcher` | There is no registered implementation. Check package version and operator name. |
| `current fused operator input` | Trace the fused operation inputs back to check dtypes, shapes and placement. |
| A later call reports an error | Use `sync_run=1` temporarily to report errors earlier at `aclrtSynchronizeStream`. Compare with `sync_run=0` and restore defaults. |
