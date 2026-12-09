"""Record the axis of public gathers for ROCm row consumers.

GetitemOp still lowers the operation (including its checked HIP launch) and
owns its gradients. Only immutable node IDs are retained here, not tensors.
"""
from collections import OrderedDict

from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import registered_kernel
from jittor.ops.indexing import var_getitem

_pending = OrderedDict()


def supported(x, dim, index):
    return (2 <= x.ndim and index.numel() >= (1 << 14)
            and 32 <= index.shape[-1] <= 2048
            and dtype_name(x.dtype) in ('float32', 'float16', 'bfloat16')
            and dtype_name(index.dtype) in ('int32', 'int64'))


def gather(x, dim, index):
    selectors = [f'i{d}' for d in range(x.ndim)]
    selectors[dim] = index
    getitem = x.getitem
    result = getitem(tuple(selectors))
    # A custom method/provider may legally return some other GetitemOp, so
    # never attach axis provenance to that result.
    if (getattr(getitem, '__func__', None) is var_getitem
            and registered_kernel('tensor.getitem', 'rocm') is None
            and not result.is_finished and result._producer_op() == 'getitem'):
        # Only recognize the exact two-input graph this provider constructed.
        inputs = result._inputs()
        if len(inputs) == 2 and inputs[0].shape == x.shape and inputs[1].shape == index.shape:
            # Getitem may wrap either operand (e.g. packing a strided index).
            _pending[result.id] = (dim, inputs[0].id, inputs[1].id)
            if len(_pending) > 128:
                _pending.popitem(last=False)
    return result


def pending_axis(value, inputs):
    entry = _pending.get(value.id)
    if entry is not None and len(inputs) == 2 and entry[1:] == (inputs[0].id, inputs[1].id):
        return entry[0]
    return None
