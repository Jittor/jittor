# Iluvatar Corex

[Contents](../index.en.md) · [中文](corex.md)

Partial support. Check the vendor SDK first. Jittor looks for `/usr/local/corex/bin/clang++` by default. For a different installation, set `COREX_HOME` to the directory containing `bin` before starting Python.

```python
from jittor.backends.corex import discover

info = discover()
print(info.available, info.reason)
```

If the result is `False`, check the path and executable permissions. `True` indicates compiler discovery. Before deployment, check device placement, values and the model’s operators on the target hardware, especially custom CUDA extensions.

Before import, select `JT_BACKEND=corex` when several backends coexist. Check `jt.compiler.has_corex` and ensure `jt.get_device_count()` is positive. Enable the device with `jt.flags.use_corex = 1` before creating tensors. Call `y.sync()` on the output tensor. Before reading its value with `item()` or `numpy()`, check `y.location() == "device"` to confirm that the output is in device memory.
