"""Runtime hook for differentiable CUDA backward fallbacks."""

from jittor._core.hooks import _backward_grad_mode


def requested_by_torch_autograd():
    """Return the canonical Torch create_graph ContextVar value."""
    return bool(_backward_grad_mode.get())
