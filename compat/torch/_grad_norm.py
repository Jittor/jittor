"""Device reductions used by the gradient clipping frontend."""
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


def _acl_sum_squares(grads, acc_dtype, chunk_elements=1 << 24):
    """Reduce ACL gradients without a model-sized accumulation-dtype copy.

    Slice in the original dtype before casting. A strong device sync finishes
    each stopped scalar's producer before the next chunk is constructed, so
    the lazy executor cannot collect all FP32 chunks into one pending graph.
    Only materialized device scalars survive the iteration; no gradient or
    partial norm is copied to the host. The summation tree differs from a
    single flat reduction, as with other multi-tensor norm implementations.
    """
    partials = []
    with jt.no_grad():
        for grad in grads:
            flat = grad.reshape((-1,))
            for start in range(0, int(flat.numel()), chunk_elements):
                chunk = flat[start:start + chunk_elements]
                if "complex" in _jittor_dtype_name(chunk.dtype):
                    chunk = chunk.abs()
                chunk = chunk.cast(acc_dtype)
                partial = (chunk * chunk).sum().stop_grad()
                partial.sync(device_sync=True, weak_sync=False)
                partials.append(partial)
                del chunk, partial
            del flat
        if not partials:
            # Keep the zero on this gradient set's owner, including an empty
            # gradient on a device different from the ambient device.
            return grads[0].reshape((-1,)).abs().sum().cast(acc_dtype).stop_grad()
        return jt.concat([part.reshape((1,)) for part in partials]).sum()


def _portable_total_norm(grads, p, _across, acc_dtype):
    if p == 0.0:
        # torch first computes each tensor's zero-norm, then the zero-norm of
        # those scalars: this counts tensors containing at least one nonzero.
        nonempty = []
        for g in grads:
            x = g.abs() if "complex" in _jittor_dtype_name(g.dtype) else g
            nonempty.append((_across((x != 0).sum(), "max") != 0).reshape((1,)))
        total = jt.concat(nonempty).sum().cast(acc_dtype)
    else:
        parts = []
        for g in grads:
            x = g.abs() if "complex" in _jittor_dtype_name(g.dtype) else g
            parts.append(x.cast(acc_dtype).reshape((-1,)))
        flat = jt.concat(parts)
        ax = flat.abs()
        if p == float("inf"):
            local = ax.max() if int(flat.numel()) else jt.array(0.0).cast(acc_dtype)
            total = _across(local, "max")
        elif p == float("-inf"):
            local = ax.min() if int(flat.numel()) else jt.array(float("inf")).cast(acc_dtype)
            total = _across(local, "min")
        elif p == 1.0:
            total = _across(ax.sum(), "sum")
        elif p == 2.0:
            # The cross-rank sum has to happen on the sum of squares, before
            # the square root -- combining per-rank norms afterwards would be
            # a different (and wrong) quantity.
            total = jt.sqrt(_across((flat * flat).sum(), "sum"))
        else:
            total = _across((ax ** p).sum(), "sum") ** (1.0 / p)

    return total
