"""Bound speculative gated projections across capture and eager fallback."""

from contextlib import contextmanager
from threading import Lock

from . import lt_linear_cuda as linear


# Both the warmup's projections and newly routed experts use the same
# process-wide cache. Leave room for activations and other packed linears.
_CAPTURE_PACK_BYTES = 768 << 20
_lock = Lock()
_users = 0
_original_limit = None


@contextmanager
def gated_pack_budget():
    """Share a ceiling across overlapping capture and fallback calls."""
    global _users, _original_limit
    with _lock:
        if not _users:
            _original_limit = linear._GATED_MAX_PACK_BYTES
            linear._GATED_MAX_PACK_BYTES = min(_original_limit, _CAPTURE_PACK_BYTES)
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if not _users:
                linear._GATED_MAX_PACK_BYTES = _original_limit


def capture_with_gated_packs(capture, grouping, args, kwargs):
    """Roll back only packs created for an unsuccessful capture attempt."""
    pairs = capture._gated_mlp_pairs
    capture._gated_mlp_pairs = ()
    cache = linear._GATED_WEIGHT_CACHE
    previous = {(id(g), id(u)): cache.get((id(g), id(u))) for g, u in pairs}
    with gated_pack_budget():
        linear.prepack_gated_mlp_weights(pairs)
        created = {key: cache[key] for key, old in previous.items()
                   if key in cache and cache[key] is not old}
        cap = None
        try:
            cap, result = capture._capture_prepared(grouping, args, kwargs)
            return cap, result
        finally:
            if cap is None:
                capture._gated_fallback_scope = gated_pack_budget
                for key, entry in created.items():
                    if cache.get(key) is entry:
                        linear._evict_gated_pack(key, entry[-1])
