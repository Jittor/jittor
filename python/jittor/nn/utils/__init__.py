"""Small neural-network construction helpers."""

import inspect

from .weight_norm import WeightNorm, remove_weight_norm, weight_norm


def skip_init(module_cls, *args, **kwargs):
    """Construct on meta, then allocate uninitialized storage on the requested device."""
    from jittor import nn

    if not issubclass(module_cls, nn.Module):
        raise RuntimeError(f"Expected a Module; got {module_cls}")
    if "device" not in inspect.signature(module_cls).parameters:
        raise RuntimeError("Module must support a 'device' arg to skip initialization")
    device = kwargs.pop("device", "cpu")
    return module_cls(*args, device="meta", **kwargs).to_empty(device=device)


__all__ = ["WeightNorm", "remove_weight_norm", "skip_init", "weight_norm"]
