"""Probe the CPU broadcast and reduction candidates on the same expression."""
import numpy as np

from .logs import find_log_with_re
from .tuner_parser import simple_parser


def normalization_candidates(jt, kind, *, cache_bytes=32768, size=256):
    a = jt.random([size, size])
    a.sync()
    with jt.log_capture_scope(
        log_v=0, log_vprefix="tuner_manager=100", enable_tuner=1,
        l1_cache_size=cache_bytes,
        compile_options={f"test_{kind}_tuner_normalization": cache_bytes},
    ) as logs:
        mean = jt.mean(a, dims=[0], keepdims=1)
        square_mean = jt.mean(a * a, dims=[0], keepdims=1)
        std = jt.sqrt(square_mean - mean * mean)
        normalized = (a - mean.broadcast_var(a)) / std.broadcast_var(a)
        normalized.sync()

    # Include both boundaries without creating a second full-size reference.
    columns = [0, size // 2, size - 1]
    x = a.data[:, columns].astype(np.float64)
    ref = (x - x.mean(axis=0)) / x.std(axis=0)
    np.testing.assert_allclose(normalized.data[:, columns], ref, rtol=1e-4, atol=1e-4)
    matches = find_log_with_re(
        logs, rf"Run tuner {kind}: confidence\((20)\) candidates\((.*)\)$")
    return [(int(confidence), simple_parser(raw)) for confidence, raw in matches]


def cpu_tile(split):
    return 20, {"order0": [0], "order1": [1], "order2": [0], "split1": [split]}
