"""Audio decoding primitives compatible with ``torchcodec.decoders``."""

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
from typing import Optional, Union
import wave

import numpy as np


@dataclass
class AudioStreamMetadata:
    """Metadata describing an audio stream, matching torchcodec fields."""

    sample_rate: int
    num_channels: int
    duration_seconds_from_header: Optional[float] = None
    duration_seconds: Optional[float] = None
    begin_stream_seconds_from_header: float = 0.0
    begin_stream_seconds: float = 0.0
    bit_rate: Optional[int] = None
    codec: Optional[str] = None
    sample_format: Optional[str] = None
    stream_index: int = 0
    path: Optional[str] = None


@dataclass
class AudioSamples:
    """Decoded audio samples container (``data`` has shape ``[C, T]``)."""

    data: object
    pts_seconds: float
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(self.data.shape[-1]) / float(self.sample_rate)


def _load_raw_bytes(source) -> tuple:
    """Return ``(raw_bytes, path_str_or_none)`` from any torchcodec source."""
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        with open(path, "rb") as handle:
            return handle.read(), path
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source), None
    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        raw = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw), getattr(source, "name", None)
        raise TypeError("file-like audio source must yield bytes")
    if hasattr(source, "numpy"):
        arr = np.asarray(source.numpy(), dtype=np.uint8)
        return arr.tobytes(), None
    if isinstance(source, np.ndarray):
        return np.asarray(source, dtype=np.uint8).tobytes(), None
    raise TypeError(f"Unsupported AudioDecoder source type: {type(source).__name__}")


def _decode_wav_stdlib(raw: bytes) -> tuple:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        num_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)
    if sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = raw_u8
        vals = padded.view("<i4").reshape(-1) >> 8
        data = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    arr = data.reshape(-1, num_channels).T  # (C, T)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate), "pcm"


def _decode_audio_bytes(raw: bytes) -> tuple:
    """Decode audio bytes into ``(float32[C, T], sample_rate, codec_name)``."""
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        buf = io.BytesIO(raw)
        info = sf.info(buf)
        buf.seek(0)
        data, sr = sf.read(buf, dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.T, dtype=np.float32), int(sr), str(info.subtype or info.format)
    return _decode_wav_stdlib(raw)


def _convert_channels(arr: np.ndarray, num_channels: Optional[int]) -> np.ndarray:
    if num_channels is None:
        return arr
    target = int(num_channels)
    if target <= 0:
        raise ValueError(f"num_channels must be positive, got {target}")
    current = arr.shape[0]
    if current == target:
        return arr
    if target == 1:
        return np.mean(arr, axis=0, keepdims=True, dtype=np.float32)
    if current == 1:
        return np.repeat(arr, target, axis=0)
    if current > target:
        return np.ascontiguousarray(arr[:target], dtype=np.float32)
    reps = (target + current - 1) // current
    return np.ascontiguousarray(np.tile(arr, (reps, 1))[:target], dtype=np.float32)


def _resample_audio(arr: np.ndarray, src_sr: int, dst_sr: Optional[int]) -> tuple:
    if dst_sr is None or int(dst_sr) == int(src_sr):
        return arr, int(src_sr)
    target_sr = int(dst_sr)
    if target_sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {target_sr}")
    if arr.shape[-1] == 0:
        return arr, target_sr
    try:
        from scipy.signal import resample_poly
    except ImportError:
        resample_poly = None
    if resample_poly is not None:
        g = math.gcd(target_sr, src_sr)
        up = target_sr // g
        down = src_sr // g
        out = resample_poly(arr, up, down, axis=-1).astype(np.float32, copy=False)
        return np.ascontiguousarray(out, dtype=np.float32), target_sr
    new_len = max(1, int(round(arr.shape[-1] * float(target_sr) / float(src_sr))))
    old_x = np.linspace(0.0, 1.0, arr.shape[-1], endpoint=False, dtype=np.float64)
    new_x = np.linspace(0.0, 1.0, new_len, endpoint=False, dtype=np.float64)
    out = np.stack([np.interp(new_x, old_x, ch) for ch in arr], axis=0).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32), target_sr


def _to_torch_tensor(arr: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


class AudioDecoder:
    """Decode audio streams into Jittor-backed ``torch.Tensor`` samples."""

    def __init__(
        self,
        source: Union[str, Path, bytes, bytearray, object],
        *,
        stream_index: Optional[int] = None,
        sample_rate: Optional[int] = None,
        num_channels: Optional[int] = None,
    ):
        raw, path = _load_raw_bytes(source)
        arr, src_sr, codec = _decode_audio_bytes(raw)
        src_channels = int(arr.shape[0])
        src_duration = float(arr.shape[-1]) / float(src_sr) if src_sr > 0 else 0.0

        arr = _convert_channels(arr, num_channels)
        arr, out_sr = _resample_audio(arr, src_sr, sample_rate)

        self._data = arr
        self._sample_rate = out_sr
        self.metadata = AudioStreamMetadata(
            sample_rate=src_sr,
            num_channels=src_channels,
            duration_seconds_from_header=src_duration,
            duration_seconds=src_duration,
            begin_stream_seconds_from_header=0.0,
            begin_stream_seconds=0.0,
            codec=codec,
            sample_format="fltp",
            stream_index=0 if stream_index is None else int(stream_index),
            path=path,
        )

    def get_all_samples(self) -> AudioSamples:
        return AudioSamples(
            data=_to_torch_tensor(self._data),
            pts_seconds=0.0,
            sample_rate=self._sample_rate,
        )

    def get_samples_played_in_range(
        self,
        start_seconds: float = 0.0,
        stop_seconds: Optional[float] = None,
    ) -> AudioSamples:
        start = float(start_seconds)
        if stop_seconds is not None and float(stop_seconds) < start:
            raise ValueError(
                f"stop_seconds ({stop_seconds}) must be >= start_seconds ({start_seconds})"
            )
        total = self._data.shape[-1]
        start_idx = max(0, min(total, int(round(start * self._sample_rate))))
        if stop_seconds is None:
            stop_idx = total
        else:
            stop_idx = max(start_idx, min(total, int(round(float(stop_seconds) * self._sample_rate))))
        sliced = self._data[:, start_idx:stop_idx]
        pts = float(start_idx) / float(self._sample_rate) if self._sample_rate > 0 else 0.0
        return AudioSamples(
            data=_to_torch_tensor(sliced),
            pts_seconds=pts,
            sample_rate=self._sample_rate,
        )


@dataclass
class VideoStreamMetadata:
    """Metadata describing a video stream, matching torchcodec fields."""

    duration_seconds_from_header: Optional[float] = None
    duration_seconds: Optional[float] = None
    begin_stream_seconds_from_header: float = 0.0
    begin_stream_seconds: float = 0.0
    bit_rate: Optional[int] = None
    codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames_from_header: Optional[int] = None
    num_frames: Optional[int] = None
    average_fps_from_header: Optional[float] = None
    average_fps: Optional[float] = None
    stream_index: int = 0
    path: Optional[str] = None


@dataclass
class FrameBatch:
    """Decoded video frames container matching torchcodec's FrameBatch."""

    data: object
    pts_seconds: object
    duration_seconds: object


class VideoDecoder:
    """Video decoder surface exported by ``torchcodec.decoders``.

    Hugging Face ``datasets`` imports both ``AudioDecoder`` and
    ``VideoDecoder`` from ``torchcodec.decoders`` for type checks during
    feature serialization. Video stream decoding itself is not implemented in
    this audio-backed Jittor shim and fails explicitly if invoked.
    """

    def __init__(
        self,
        source: Union[str, Path, bytes, bytearray, object],
        *,
        stream_index: Optional[int] = None,
        dimension_order: str = "NCHW",
        num_ffmpeg_threads: int = 1,
        device: Optional[object] = "cpu",
        seek_mode: str = "exact",
    ):
        raise NotImplementedError(
            "VideoDecoder is not implemented by the Jittor torchcodec audio shim"
        )


__all__ = [
    "AudioDecoder",
    "AudioSamples",
    "AudioStreamMetadata",
    "FrameBatch",
    "VideoDecoder",
    "VideoStreamMetadata",
]
