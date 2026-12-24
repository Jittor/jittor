"""Exercise the compiler inputs and per-run timings of a real kernel search."""

import numpy as np

import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.logs import find_log_with_re
from _helpers.tuner_parser import tuner_choices


def _search(options, **flags):
    return jt.log_capture_scope(
        log_v=0, log_vprefix="jit_searcher=100,jit_compiler=100",
        enable_tuner=1, jit_search_kernel=1, compile_options=options, **flags)


def _single_candidate(logs):
    # Generate is logged before the disk cache lookup. Reading the file instead
    # can hide stale final source behind a hit on the candidate's library.
    generated = [entry["msg"] for entry in logs
                 if entry["msg"].startswith("Generate ") and "FusedOp::jit_run" in entry["msg"]]
    assert len(generated) == 2
    candidate, final = generated
    assert final == candidate  # same key-derived filename and entire body
    best, = find_log_with_re(logs, r"Best choices\(([0-9.eE+-]+)ms\): (.*)$")
    return float(best[0]), tuner_choices(best[1]), final


def test_search_regenerates_split_reduction():
    # ReduceTuner offers exactly one non-default tile for this leading axis.
    with jt.flag_scope(use_cuda=0):
        x = jt.ones((31, 8192)).sync()
        with _search({"compile_shapes": 1, "test_search_reduce": 1}) as logs:
            result = jt.reduce(x, "add", (0,)).numpy()
    np.testing.assert_array_equal(result, 31)
    elapsed, choices, source = _single_candidate(logs)
    assert elapsed > 0
    assert choices["order1"] == 1
    assert f'stride1 = {choices["split1"]};' in source


def test_search_nonpositive_counts():
    with jt.flag_scope(use_cuda=0):
        x = jt.ones((128,)).sync()
        with _search({"test_search_counts": 1}, jit_search_warmup=-1,
                     jit_search_rerun=0) as logs:
            (x + x).sync()
    elapsed, _, _ = _single_candidate(logs)
    assert elapsed > 0


def test_cuda_search_times_execution():
    require_accelerator("cuda")
    times = []
    with jt.flag_scope(use_cuda=1, use_nvrtc=0, backend_fallback="error"):
        for n in (1 << 18, 1 << 26):
            x = jt.ones((n,)).sync()
            # A single add can bypass the compiler via a precompiled kernel.
            with _search({"compile_shapes": 1, "test_search_cuda": n},
                         jit_search_warmup=2, jit_search_rerun=5) as logs:
                y = ((x + x) * x).sync()
            elapsed, _, source = _single_candidate(logs)
            assert "<<<" in source
            np.testing.assert_array_equal(y.numpy(), 2)
            times.append(elapsed)
    # Same launch count, 256x the data. Allow ample room for launch overhead
    # and different bandwidths while distinguishing event time from enqueue.
    assert times[1] > 4 * times[0] > 0, times
