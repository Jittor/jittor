"""Eager semantics for conditional TorchScript decoration.

Jittor does not emit TorchScript. Normal Python calls remain normal Python
calls; requesting compilation of these wrappers is explicitly unsupported.
"""

from functools import wraps


def reject_script_if_tracing_compilation(obj):
    if getattr(obj, "__script_if_tracing_wrapper", False):
        raise NotImplementedError(
            "TorchScript compilation of script_if_tracing functions is not supported"
        )


def script_if_tracing(fn):
    """Match Native's eager wrapper without pretending to compile a graph."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        import torch

        if torch.jit.is_tracing() or torch.jit.is_scripting():
            raise NotImplementedError(
                "TorchScript compilation of script_if_tracing functions is not supported"
            )
        return fn(*args, **kwargs)

    wrapper.__original_fn = fn
    wrapper.__script_if_tracing_wrapper = True
    return wrapper
