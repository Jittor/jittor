"""Jittor torch-shim compatibility implementation of ``torchcodec``.

Provides real audio decoding and encoding (``AudioDecoder``, ``AudioEncoder``,
``AudioSamples``) backed by ``soundfile`` (or Python's stdlib ``wave`` for PCM
WAV) and ``scipy.signal.resample_poly`` so libraries such as HuggingFace
``datasets >= 4.0`` can decode and encode audio datasets into Jittor-backed
``torch.Tensor`` objects without native ``libtorch`` C++ extensions.
"""

from . import decoders, encoders
from .decoders import AudioSamples

__version__ = "0.10.0"

__all__ = [
    "__version__",
    "AudioSamples",
    "decoders",
    "encoders",
]
