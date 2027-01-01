"""Shared create-graph seed inspection for pooling backward adapters."""

import jittor as jt


def seed_requires_grad(value, seen=None):
    """Return whether a VJP seed has a user-trainable dependency.

    Internal scalar VJP seeds are array leaves. They are constants even though
    the native holder may expose a differentiable flag while the backward graph
    is being assembled. User leaves are clone-backed and retain their public
    ``requires_grad`` contract.
    """
    if not isinstance(value, jt.Var):
        return False
    if seen is None:
        seen = set()
    key = int(value.var_ptr)
    if key in seen:
        return False
    seen.add(key)
    if getattr(value, "is_leaf", False):
        if value._producer_op() == "array" and not value._inputs():
            return False
        return bool(value.requires_grad)
    inputs = value._inputs()
    if not inputs:
        return bool(value.requires_grad)
    return any(seed_requires_grad(item, seen) for item in inputs)
