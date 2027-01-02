"""Jittor torch-shim compatibility implementation of ``torchcodec``.

Provides audio decoding/encoding (``AudioDecoder``, ``AudioEncoder``,
``AudioSamples``) backed by ``soundfile`` / stdlib ``wave`` and
``scipy.signal.resample_poly``, and video decoding (``VideoDecoder``,
``Frame``, ``FrameBatch``) backed by optional ``av`` (PyAV) so libraries such
as HuggingFace ``datasets >= 4.0`` and ``torchvision`` video datasets can load
media into Jittor-backed ``torch.Tensor`` objects without native ``libtorch``
C++ extensions.
"""

from . import decoders, encoders
from .decoders import AudioSamples, Frame, FrameBatch

__version__ = "0.10.0"

__all__ = [
    "__version__",
    "AudioSamples",
    "Frame",
    "FrameBatch",
    "decoders",
    "encoders",
]
