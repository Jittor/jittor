"""Audio encoding primitives compatible with ``torchcodec.encoders``."""

import io
import os
from pathlib import Path
from typing import Optional, Union
import wave

import numpy as np

from .decoders import _convert_channels, _resample_audio


def _as_2d_float32(samples) -> np.ndarray:
    if hasattr(samples, "detach"):
        samples = samples.detach()
    if hasattr(samples, "cpu"):
        samples = samples.cpu()
    arr = samples.numpy() if hasattr(samples, "numpy") else np.asarray(samples)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"AudioEncoder expects 1D or 2D samples, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _encode_wav_stdlib(arr: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    pcm = np.clip(arr.T, -1.0, 1.0)
    pcm_i16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(arr.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


class AudioEncoder:
    """Encode Jittor-backed ``torch.Tensor`` audio samples into audio bytes/files."""

    def __init__(self, samples, *, sample_rate: int):
        sr = int(sample_rate)
        if sr <= 0:
            raise ValueError(f"sample_rate must be positive, got {sr}")
        self._samples = _as_2d_float32(samples)
        self._sample_rate = sr

    def _encode_bytes(
        self,
        format: str,
        *,
        bit_rate: Optional[int] = None,
        num_channels: Optional[int] = None,
        sample_rate: Optional[int] = None,
    ) -> bytes:
        del bit_rate  # PCM/lossless encodings ignore target bitrate
        arr = _convert_channels(self._samples, num_channels)
        arr, sr = _resample_audio(arr, self._sample_rate, sample_rate)
        fmt = str(format or "wav").lstrip(".").upper()
        try:
            import soundfile as sf
        except ImportError:
            sf = None
        if sf is not None:
            buf = io.BytesIO()
            sf.write(buf, arr.T, sr, format=fmt)
            return buf.getvalue()
        if fmt == "WAV":
            return _encode_wav_stdlib(arr, sr)
        raise ImportError(
            f"Encoding format {fmt!r} requires 'soundfile'; only 'wav' is supported without it."
        )

    def to_file(
        self,
        dest: Union[str, Path],
        *,
        bit_rate: Optional[int] = None,
        num_channels: Optional[int] = None,
        sample_rate: Optional[int] = None,
    ) -> None:
        path = Path(os.fspath(dest))
        fmt = path.suffix.lstrip(".") or "wav"
        raw = self._encode_bytes(
            fmt,
            bit_rate=bit_rate,
            num_channels=num_channels,
            sample_rate=sample_rate,
        )
        path.write_bytes(raw)

    def to_file_like(
        self,
        file_like,
        format: str,
        *,
        bit_rate: Optional[int] = None,
        num_channels: Optional[int] = None,
        sample_rate: Optional[int] = None,
    ) -> None:
        raw = self._encode_bytes(
            format,
            bit_rate=bit_rate,
            num_channels=num_channels,
            sample_rate=sample_rate,
        )
        file_like.write(raw)

    def to_tensor(
        self,
        format: str,
        *,
        bit_rate: Optional[int] = None,
        num_channels: Optional[int] = None,
        sample_rate: Optional[int] = None,
    ):
        import torch

        raw = self._encode_bytes(
            format,
            bit_rate=bit_rate,
            num_channels=num_channels,
            sample_rate=sample_rate,
        )
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())


__all__ = ["AudioEncoder"]
