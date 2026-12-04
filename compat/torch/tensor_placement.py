"""Physical tensor admission for bounded Fake conversion and inference lowering.

No device enumeration, backend initialization or logical-label simulation is
performed. ACL execution remains conditional on an already loaded matching Core
and actual tensor allocation; CPU-only tests cannot qualify that execution.
"""


def _native_state(value):
    import jittor as jt
    # Read the native descriptors/method, not subclass or instance attributes.
    fields = vars(jt.Var)
    return (bool(fields["_is_meta"].__get__(value, type(value))),
            int(fields["placement_backend"].__get__(value, type(value))),
            int(fields["device_id"].__get__(value, type(value))),
            fields["location"](value))


def _require_acl_core():
    import jittor as jt
    if not jt.compiler.has_acl or "acl" not in jt.core.registered_backends():
        raise NotImplementedError("real ACL tensors require an already loaded ACL Core")
    if not jt.compiler.core_build_is_current():
        raise RuntimeError("real ACL tensor admission requires a source-current Core")


def real_tensor_device(value, torch):
    """Return (backend, ordinal) only after verifying native physical placement."""
    import jittor as jt
    if not isinstance(value, torch.Tensor):
        raise TypeError("physical tensor admission expects a Tensor")
    meta, placement, ordinal, location = _native_state(value)
    if meta:
        raise NotImplementedError("physical tensor admission rejects Meta/Fake storage")
    logical = value.device
    if logical.type == "cpu":
        from .library import _argument_residency
        if (placement not in (-1, 0) or location not in ("cpu", "none") or
                _argument_residency((value,), {}) != "cpu"):
            raise RuntimeError("CPU logical device disagrees with native placement/residency")
        return ("cpu", -1)
    if logical.type != "npu":
        raise NotImplementedError("physical inference supports CPU or explicit ACL placement only")
    # CPU converter behavior remains unchanged. The newly admitted ACL branch
    # intentionally requires the installation-owned plain Tensor, not a custom
    # subtype whose metadata/property/method overrides could impersonate ACL.
    if type(value) is not torch.Tensor:
        raise NotImplementedError("real ACL admission requires an ordinary Tensor")
    if placement != 2 or ordinal < 0 or logical.index != ordinal:
        raise RuntimeError("ACL logical device disagrees with native backend/ordinal")
    _require_acl_core()
    if location == "none":
        # Public Tensor.data_ptr materializes in the Var's existing placement;
        # it is not a device migration or a current-device query.
        torch.Tensor.data_ptr(value)
    if _native_state(value) != (False, 2, ordinal, "device"):
        raise RuntimeError("ACL tensor must have actual device storage; host/disk parking is unsupported")
    return ("acl", ordinal)


def storage_pointer(value, torch):
    """Read the owned Tensor pointer implementation, never an instance shadow."""
    return int(torch.Tensor.data_ptr(value))
