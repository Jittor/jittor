"""Whether a Torch autocast region is active on this thread.

The amp register is shared: ``torch.autocast`` and native
``auto_mixed_precision_level`` both describe themselves by setting
``jt.flags.amp_reg``.  Operators that ATen keeps on its float32 autocast list
need the distinction -- ``layer_norm`` returns float32 inside an autocast
region, while native AMP keeps the half input's public dtype.  The Torch
frontend records its region here, per thread, and native code reads it.
"""

import threading

_state = threading.local()


def set_torch_autocast_active(active, devices=None):
    """Record whether the calling thread is inside a Torch autocast region."""
    _state.active = bool(active)
    if not active:
        _state.devices = frozenset()
    elif devices is not None:
        _state.devices = frozenset(devices)
    else:
        _state.devices = None


def torch_autocast_active():
    """Whether the calling thread is inside a Torch autocast region."""
    return bool(getattr(_state, "active", False))


def torch_autocast_active_for(var):
    """Whether Torch autocast is active for ``var``'s device."""
    if not getattr(_state, "active", False):
        return False
    devices = getattr(_state, "devices", None)
    if devices is None:
        return True
    if not devices:
        return False
    backend = int(getattr(var, "placement_backend", -1))
    if backend == 0:
        dev = "cpu"
    elif backend > 0:
        import jittor as jt
        dev = "npu" if getattr(jt.compiler, "has_acl", 0) else "cuda"
    else:
        d = getattr(var, "device", None)
        if d is not None:
            dev = getattr(d, "type", None) or str(d).split(":")[0]
        else:
            import jittor as jt
            dev = ("npu" if getattr(jt.compiler, "has_acl", 0) else "cuda") if jt.flags.use_cuda else "cpu"
    return dev in devices


__all__ = ["set_torch_autocast_active", "torch_autocast_active", "torch_autocast_active_for"]
