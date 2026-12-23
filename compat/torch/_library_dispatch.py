"""Device discovery and dispatch-key policy for the Torch operator library."""

# Dispatch keys, in the order torch's dispatcher would consider them for a real
# (non-meta) tensor of each residency. "Meta" is deliberately absent from all
# lists: a meta kernel returns a correctly-shaped tensor holding NOTHING, so
# serving a real call from it produces fake numbers silently.
_CUDA_DISPATCH_ORDER = (
    "CUDA", "AutogradCUDA",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_CPU_DISPATCH_ORDER = (
    "CPU", "AutogradCPU",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_NPU_DISPATCH_ORDER = (
    "PrivateUse1", "AutogradPrivateUse1",
    "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional",
    "CompositeImplicitAutograd", "Autograd", "BackendSelect", "",
)
_FAKE_ONLY_KEYS = ("Meta", "FakeTensor", "SparseCPU", "SparseCUDA")


def _dispatch_order(residency):
    order = (_NPU_DISPATCH_ORDER if residency == "npu" else
             _CUDA_DISPATCH_ORDER if residency == "cuda" else _CPU_DISPATCH_ORDER)

    # Autocast is a thread-local dtype policy and its dispatch key outranks the
    # ordinary backend key in torch.  Query the policy for the tensor's actual
    # residency: a CPU autocast context must not affect a CUDA registration (or
    # vice versa), and an enabled=False nested context returns None here.
    from .amp import autocast_dtype

    if autocast_dtype(residency) is None:
        return order
    key = ("AutocastPrivateUse1" if residency == "npu" else
           "AutocastCUDA" if residency == "cuda" else "AutocastCPU")
    return (key,) + order


def _argument_residency(args, kwargs):
    """Actual logical backend of the first tensor, without materializing it."""
    import jittor as jt

    from .types import _accelerator_type, _var_is_cpu_resident

    def walk(value):
        if isinstance(value, jt.Var):
            if _var_is_cpu_resident(value):
                return "cpu"
            device = getattr(value, "device", None)
            kind = getattr(device, "type", None)
            if kind is None and isinstance(device, str):
                kind = device.split(":", 1)[0]
            if kind in ("npu", "privateuseone"):
                return "npu"
            if kind == "cuda":
                return "cuda"
            # Legacy, unplaced Vars follow the compiled accelerator. A lazy
            # ACL Var need not have storage yet, but still is not a CUDA Var.
            return _accelerator_type()
        if isinstance(value, (list, tuple)):
            for item in value:
                found = walk(item)
                if found is not None:
                    return found
        return None

    # Keep the common positional operand on a fast path without mapping
    # every non-CPU tensor to CUDA. The same walk handles lazy ACL tensors.
    if args and isinstance(args[0], jt.Var):
        return walk(args[0])
    for value in list(args) + list((kwargs or {}).values()):
        found = walk(value)
        if found is not None:
            return found
    return _accelerator_type() if getattr(jt.flags, "use_cuda", 0) else "cpu"


def _device_type_to_dispatch_key(device_type):
    return {"default": "CompositeExplicitAutograd", "cpu": "CPU", "cuda": "CUDA",
            "meta": "Meta", "npu": "PrivateUse1", "privateuseone": "PrivateUse1",
            "xpu": "XPU", "hpu": "HPU", "mps": "MPS", "xla": "XLA",
            "ipu": "IPU"}.get(device_type, device_type)
