"""Compatibility re-export for the backend-neutral host snapshot cache."""

from jittor._runtime.host_cache import (
    _HOST_TAGS,
    _capture_allows_host_eval,
    tag_iter_elements,
    read_host_scalar,
    try_host_scalar_binary,
    tag_lazy_host_expr,
    try_host_where,
    try_host_nonzero_1d_bool,
)

__all__ = [
    "tag_iter_elements",
    "read_host_scalar",
    "try_host_scalar_binary",
    "tag_lazy_host_expr",
    "try_host_where",
    "try_host_nonzero_1d_bool",
]
