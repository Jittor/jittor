"""Process-wide CUDA initialization failures shared by placement and stream APIs."""

import os

import jittor_core as _core


# CUDA visibility is fixed at process startup. Keep the logical stream fallback
# for CPU builds, but never synthesize device 0 when explicitly masked.
error = None if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() else "No CUDA GPUs are available"


def _after_fork():
    global error
    # The native atfork hook is armed only by a CUDA context access. Sampling
    # it here keeps PID and driver queries off the current-stream hot path.
    if _core._cuda_is_in_bad_fork():
        error = ("Cannot re-initialize CUDA in forked subprocess. To use CUDA with "
                 "multiprocessing, you must use the 'spawn' start method")
        # As in Jittor's dataset workers, use pageable CPU allocations in
        # the child. The parent may already have enabled pinned host memory.
        _core.Flags().use_cuda_host_allocator = 0
        _core.jt_init_subprocess()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def check():
    if error:
        raise RuntimeError(error)
