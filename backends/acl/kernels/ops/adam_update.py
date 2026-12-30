"""Bound the live temporaries of large BF16 Torch Adam steps on ACL."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime import step_capture
from jittor._runtime.dispatch import dispatch_context
from jittor.optim.algorithms.adam import _torch_bias_correction
from jittor.optim.base import _update_preserve_dtype


TILE_ELEMENTS = 1 << 20


def _can_tile(tensors, tile_elements):
    param = tensors[0]
    count = int(param.numel())
    if (count <= tile_elements or step_capture.active() or step_capture.tracing()
            or jt.core.graph_capture_active() or jt.flags.keep_graph):
        return False
    device = dispatch_context(param)[:2]
    if device[0] != "acl":
        return False
    shape = tuple(param.shape)
    for tensor in tensors:
        if (dtype_name(tensor.dtype) != "bfloat16" or tuple(tensor.shape) != shape
                or dispatch_context(tensor)[:2] != device or not tensor._storage_is_contiguous()
                or not callable(getattr(type(tensor), "_optimizer_update", None))):
            return False

    # _storage_address may materialize lazy initial states. Inspect it only
    # after validating every layout, and never during capture. A view update
    # must not overwrite an input that will be read by a later tile.
    addresses = []
    for tensor in tensors:
        address = int(tensor._storage_address)
        if not address or any(abs(address - other) < count * 2 for other in addresses):
            return False
        addresses.append(address)

    # The private aliases used by the tiles update physical storage only.
    # The ordinary writer also refreshes independently materialized views.
    param, _, value, momentum = tensors
    return all(t._storage_views_are_physical() for t in (param, value, momentum))


def try_tiled_adam_update(param, grad, value, momentum, *, lr, eps, weight_decay, betas,
                          step, decoupled_weight_decay=False, torch_math=False,
                          tile_elements=TILE_ELEMENTS, variance_writer=None,
                          parameter_writer=None):
    """Return False only before any parameter or state write."""
    tensors = param, grad, value, momentum
    if not torch_math or type(tile_elements) is not int or tile_elements <= 0:
        return False
    if not _can_tile(tensors, tile_elements):
        return False
    if not all(isinstance(x, (int, float)) for x in (lr, eps, weight_decay, *betas)):
        return False

    # Keep the public version counters independent of the number of tiles.
    # As for a fused optimizer, the original writer drains pending readers and
    # records the logical update once. The private aliases share only bytes.
    targets = momentum, value, param
    aliases = tuple(t._storage_data_alias() for t in targets)
    if any(not a._mem_ptr_now or a._mem_ptr_now != t._mem_ptr_now for a, t in zip(aliases, targets)):
        return False
    m, v, p = (a.view(-1) for a in aliases)
    g = grad.view(-1)
    count = int(param.numel())
    b0, b1 = betas
    coupled_decay = weight_decay != 0 and not decoupled_weight_decay
    correction = _torch_bias_correction(value, (1 - b1 ** float(step)) ** 0.5)
    bias_scale = lr / (1 - b0 ** float(step))
    decay_scale = 1 - lr * weight_decay

    def tiles():
        for start in range(0, count, tile_elements):
            yield slice(start, min(start + tile_elements, count))

    def gradient(part):
        return g[part] + p[part] * weight_decay if coupled_decay else g[part]

    # Finish one complete state pass before updating the next. In BF16 the
    # square must round before multiplication by (1 - b1), as in adam_update.
    _update_preserve_dtype(momentum, aliases[0])
    for part in tiles():
        mean = m[part]
        _update_preserve_dtype(mean, b0 * mean + (1 - b0) * gradient(part))
    (variance_writer or _update_preserve_dtype)(value, aliases[1])
    for part in tiles():
        grad_part = gradient(part)
        variance = v[part]
        _update_preserve_dtype(variance, b1 * variance + (1 - b1) * (grad_part * grad_part))
    (parameter_writer or _update_preserve_dtype)(param, aliases[2])
    for part in tiles():
        target = p[part]
        base = target
        if decoupled_weight_decay and weight_decay != 0:
            base = (base * decay_scale).cast(param.dtype)
        denom = jt.sqrt(v[part]) / correction + eps
        _update_preserve_dtype(target, base - m[part] * bias_scale / denom)
    return True
