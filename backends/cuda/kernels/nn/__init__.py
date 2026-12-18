"""CUDA neural-network kernels, loaded by their individual consumers."""

import sys as _sys

# Register inference-only CUDA kernels only once the runtime dispatch table
# is already loaded, keeping source-bridge find_spec() checks bootstrap-free.
if "jittor._runtime.dispatch" in _sys.modules:
    from . import depthwise_conv1d_cuda as _depthwise_conv1d_cuda  # noqa: F401
