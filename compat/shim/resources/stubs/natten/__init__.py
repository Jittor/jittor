"""Jittor-backed `natten` compatibility package (NATTEN 0.21 API).

Deployed automatically by `jittor-torch-shim` alongside `flash_attn` and
`torchvision` so PyTorch projects importing `natten` (such as `valeoai/NAF`
and Neighborhood Attention Transformers) run unmodified on Jittor 2.0 with
fused CUDA kernels and differentiable CPU/autograd support.
"""

from . import functional, modules
from .functional import attention, na1d, na2d, na3d
from .modules import (
    NeighborhoodAttention1D,
    NeighborhoodAttention2D,
    NeighborhoodAttention3D,
)

__version__ = "0.21.0"
HAS_LIBNATTEN = False
_jittor_natten_stub = True

__all__ = [
    "__version__",
    "HAS_LIBNATTEN",
    "functional",
    "modules",
    "attention",
    "na1d",
    "na2d",
    "na3d",
    "NeighborhoodAttention1D",
    "NeighborhoodAttention2D",
    "NeighborhoodAttention3D",
]
