"""One kernel launch for a whole parameter list's SGD update.

The portable update is two elementwise ops per parameter plus a holder
rebind, and a transformer has a lot of parameters: an 8-layer d512 model has
96, and the update loop measured 1.11 ms of a 7.41 ms training step -- the
optimizer, not the model. PyTorch does not pay that because its SGD is a
`foreach` kernel: one launch for the whole list.

This is the same idea: ``fused_sgd`` (src/ops/composite/fused_sgd_op.cc)
walks the whole list from one argument table per launch, and writes the
parameters and velocities in place.
"""

import jittor as jt
from jittor._runtime.dispatch import register_kernel
from jittor.ops._fused_sgd import (
    fused_sgd as _fused_sgd_cuda,
    supports_layout as _supports_fused_sgd_layout,
)


def _supports_fused_sgd(tensors, *args, **kwargs):
    """float32, dense, and allocated: this writes raw pointers.

    `tensors` is every Var the kernel dereferences -- parameters, gradients and
    velocities -- not the parameter list. The kernel's argument struct declares
    all three families as `float*`, so a float16 gradient against a float32
    parameter is a compile error, not a slow path, and that pair is exactly what
    `auto_mixed_precision_level` 4/5/6 produce. See the call site in
    `jittor/optim/algorithms/sgd.py`.
    """
    cls = jt.core.Var
    dtype = (getattr(cls, "_frontend_native_dtype", None) or cls.__dict__["dtype"]).__get__
    f32 = jt.core.NanoString("float32")
    for p in tensors:
        if not isinstance(p, cls) or dtype(p) != f32:
            return False
    return _supports_fused_sgd_layout(tensors)


# The dispatcher already checks every dtype in native code. Overrides that
# omit the dtype filter can use the full predicate above.
register_kernel("optim.sgd_fused", "cuda", _fused_sgd_cuda,
                dtypes=("float32",), supports=_supports_fused_sgd_layout)

__all__ = ["_fused_sgd_cuda"]
