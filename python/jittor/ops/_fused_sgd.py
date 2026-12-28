"""Shared CPU and CUDA argument and storage contracts for FusedSgdOp."""

from functools import lru_cache
from operator import attrgetter

from jittor_core import Var


_sgd_address = attrgetter("_mem_ptr_now")
_sgd_nbytes = attrgetter("nbytes")


def supports_layout(tensors, *args, **kwargs):
    """Check the flat (parameter, gradient, velocity) list without materializing it."""
    if not tensors or len(tensors) % 3 or not all(map(Var._storage_is_contiguous, tensors)):
        return False
    addresses = tuple(map(_sgd_address, tensors))
    if 0 in addresses:
        pending = {}
        for i, start in enumerate(addresses):
            if start:
                continue
            # Pending views may acquire aliases on execution. Never sync to find out.
            value = tensors[i]
            if value._producer_is_view() or value._has_view_provenance():
                return False
            node = value.var_ptr
            writable = i % 3 != 1
            if node in pending and (writable or pending[node]):
                return False
            pending[node] = writable
        sizes = tuple(t.nbytes if start else 0 for start, t in zip(addresses, tensors))
    else:
        sizes = tuple(map(_sgd_nbytes, tensors))
    return _sgd_regions_disjoint(addresses, sizes)


@lru_cache(maxsize=8)
def _sgd_regions_disjoint(addresses, sizes):
    # Recheck addresses and byte lengths every step. Only the sort is reused,
    # without retaining any Var or relying on holder identities across updates.
    regions = [(start, start + sizes[i], i % 3 != 1)
               for i, start in enumerate(addresses) if start and sizes[i]]
    # Multiple gradients can share bytes. A writer must be disjoint from both
    # other writers and all readers, including those in another launch chunk.
    read_end = write_end = 0
    regions.sort()
    for start, end, writable in regions:
        if start < write_end or (writable and start < read_end):
            return False
        if writable:
            write_end = end
        elif end > read_end:
            read_end = end
    return True


def fused_sgd(entries, lr, momentum, weight_decay, dampening, nesterov, step=1, maximize=False):
    """Call FusedSgdOp once per group, with a scalar or device learning rate.

    Entries are (parameter, gradient, velocity) triples. The first update
    seeds momentum with the undampened gradient. Return the op's velocity
    output for later reads to depend on that write, even though the storage
    is shared. Plain SGD leaves the original velocity untouched.
    """
    import jittor as jt

    live = [lr] if isinstance(lr, Var) else []
    params = [e[0] for e in entries]
    grads = [e[1] for e in entries]
    vels = [e[2] for e in entries]
    outs = jt.fused_sgd(
        params,
        vels,
        grads,
        0.0 if live else float(lr),
        float(momentum),
        float(weight_decay),
        float(dampening),
        bool(nesterov),
        bool(maximize),
        bool(step <= 1),
        live,
    )
    plain = momentum == 0
    return list(zip(outs[: len(entries)], vels if plain else outs[len(entries) :]))


fused_sgd.accepts_live_lr = True
fused_sgd.supports_maximize = True
