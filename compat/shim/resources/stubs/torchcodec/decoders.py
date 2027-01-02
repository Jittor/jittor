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


def _read_file_like_bytes(source):
    """Read bytes from a file-like object, restoring cursor only when seekable."""
    can_seek = True
    if hasattr(source, "seekable"):
        try:
            can_seek = bool(source.seekable())
        except (OSError, io.UnsupportedOperation):
            can_seek = False
    pos = None
    if can_seek and hasattr(source, "tell"):
        try:
            pos = source.tell()
        except (OSError, io.UnsupportedOperation):
            pos = None
    raw = source.read()
    if pos is not None and hasattr(source, "seek"):
        try:
            source.seek(pos)
        except (OSError, io.UnsupportedOperation):
            return raw
    return raw


def _tensor_to_numpy(obj, *, dtype=None) -> np.ndarray:
    """Convert a tensor/array-like object safely via detach().cpu().numpy()."""
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    arr = obj.numpy() if hasattr(obj, "numpy") else obj
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)


def _load_raw_bytes(source) -> tuple:
    """Return ``(raw_bytes, path_str_or_none)`` from any torchcodec source."""
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        with open(path, "rb") as handle:
            return handle.read(), path
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source), None
    if hasattr(source, "read"):
        raw = _read_file_like_bytes(source)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw), getattr(source, "name", None)
        raise TypeError("file-like audio source must yield bytes")
    if hasattr(source, "numpy"):
        arr = _tensor_to_numpy(source, dtype=np.uint8)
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

    return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True, order="C"))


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
        if not math.isfinite(start):
            raise ValueError(f"start_seconds must be finite, got {start_seconds!r}")
        if stop_seconds is not None:
            stop = float(stop_seconds)
            if not math.isfinite(stop):
                raise ValueError(f"stop_seconds must be finite, got {stop_seconds!r}")
            if stop < start:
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
    begin_stream_seconds_from_content: Optional[float] = None
    end_stream_seconds_from_content: Optional[float] = None
    end_stream_seconds: Optional[float] = None
    bit_rate: Optional[int] = None
    codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames_from_header: Optional[int] = None
    num_frames_from_content: Optional[int] = None
    num_frames: Optional[int] = None
    average_fps_from_header: Optional[float] = None
    average_fps: Optional[float] = None
    stream_index: int = 0
    path: Optional[str] = None


@dataclass
class Frame:
    """Single decoded video frame container matching torchcodec's Frame."""

    data: object
    pts_seconds: float
    duration_seconds: float


@dataclass
class FrameBatch:
    """Decoded video frames container matching torchcodec's FrameBatch."""

    data: object
    pts_seconds: object
    duration_seconds: object


def _validate_video_device(device: Optional[object]) -> None:
    if device is None:
        return
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        if dev_type != "cpu":
            raise ValueError(
                f"VideoDecoder only supports CPU decoding, got device={device!r}; "
                "move returned tensors explicitly"
            )
        return
    if isinstance(device, str):
        base = device.split(":", 1)[0].strip().lower()
        if base == "cpu":
            return
    raise ValueError(
        f"VideoDecoder only supports CPU decoding, got device={device!r}; "
        "move returned tensors explicitly"
    )


def _prepare_video_source(source) -> tuple:
    """Return ``(path_or_none, raw_bytes_or_none)`` from any VideoDecoder source."""
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if not os.path.exists(path):
            raise RuntimeError(f"Could not open input file: {path}")
        return path, None
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if not raw:
            raise ValueError("video source buffer must not be empty")
        return None, raw
    if hasattr(source, "read"):
        raw = _read_file_like_bytes(source)
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise TypeError("file-like video source must yield bytes")
        raw_bytes = bytes(raw)
        if not raw_bytes:
            raise ValueError("video source buffer must not be empty")
        return getattr(source, "name", None), raw_bytes
    if hasattr(source, "numpy"):
        raw = _tensor_to_numpy(source, dtype=np.uint8).tobytes()
        if not raw:
            raise ValueError("video source tensor must not be empty")
        return None, raw
    if isinstance(source, np.ndarray):
        raw = np.asarray(source, dtype=np.uint8).tobytes()
        if not raw:
            raise ValueError("video source array must not be empty")
        return None, raw
    raise TypeError(f"Unsupported VideoDecoder source type: {type(source).__name__}")


def _to_cpu_tensor(arr: np.ndarray):
    import torch

    tensor = torch.from_numpy(np.array(arr, copy=True, order="C"))
    if getattr(getattr(tensor, "device", None), "type", "cpu") != "cpu":
        tensor = tensor.cpu()
    return tensor


class VideoDecoder:
    """Decode video streams into Jittor-backed CPU ``torch.Tensor`` frames.

    Uses the optional ``av`` (PyAV) package when installed. Metadata is read on
    initialization without decoding pixel frames when the container header
    already exposes ``num_frames``; frame pixel decoding is performed lazily on
    first frame request and cached on the decoder instance.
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
        if dimension_order not in ("NCHW", "NHWC"):
            raise ValueError(
                f"dimension_order must be 'NCHW' or 'NHWC', got {dimension_order!r}"
            )
        if seek_mode not in ("exact", "approximate"):
            raise ValueError(
                f"seek_mode must be 'exact' or 'approximate', got {seek_mode!r}"
            )
        _validate_video_device(device)

        try:
            import av  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "VideoDecoder requires the optional 'av' package for PyAV decoding"
            ) from exc

        path, raw_bytes = _prepare_video_source(source)
        self._path = path
        self._raw_bytes = raw_bytes
        self._dimension_order = dimension_order
        self._num_ffmpeg_threads = int(num_ffmpeg_threads)
        self._frames: Optional[np.ndarray] = None
        self._pts: Optional[np.ndarray] = None
        self._durations: Optional[np.ndarray] = None

        container = self._open_container()
        try:
            stream = self._select_video_stream(container, stream_index)
            self._stream_index = int(stream.index)

            rate = stream.average_rate or stream.guessed_rate or stream.base_rate
            average_fps = float(rate) if rate is not None and float(rate) > 0.0 else None
            codec = getattr(stream.codec_context, "name", None)
            width = int(stream.width) if stream.width else None
            height = int(stream.height) if stream.height else None
            bit_rate = int(stream.bit_rate) if stream.bit_rate else None
            num_frames_header = int(stream.frames) if stream.frames and stream.frames > 0 else None

            if stream.start_time is not None and stream.time_base is not None:
                begin_header = float(stream.start_time * stream.time_base)
            else:
                begin_header = 0.0

            if stream.duration is not None and stream.time_base is not None:
                duration_header = float(stream.duration * stream.time_base)
            elif container.duration is not None and container.duration > 0:
                duration_header = float(container.duration) / 1_000_000.0
            elif num_frames_header is not None and average_fps is not None:
                duration_header = float(num_frames_header) / average_fps
            else:
                duration_header = None

            end_header = (
                begin_header + duration_header
                if duration_header is not None
                else None
            )

            self.metadata = VideoStreamMetadata(
                duration_seconds_from_header=duration_header,
                duration_seconds=duration_header,
                begin_stream_seconds_from_header=begin_header,
                begin_stream_seconds=begin_header,
                end_stream_seconds=end_header,
                bit_rate=bit_rate,
                codec=codec,
                width=width,
                height=height,
                num_frames_from_header=num_frames_header,
                num_frames=num_frames_header,
                average_fps_from_header=average_fps,
                average_fps=average_fps,
                stream_index=self._stream_index,
                path=path,
            )
            if num_frames_header is None:
                self._decode_from_container(container, stream)
        finally:
            container.close()

    def _open_container(self):
        import av

        target = io.BytesIO(self._raw_bytes) if self._raw_bytes is not None else self._path
        return av.open(target)

    @staticmethod
    def _select_video_stream(container, stream_index: Optional[int]):
        if stream_index is None:
            video_streams = [s for s in container.streams if s.type == "video"]
            if not video_streams:
                raise ValueError("video source has no video stream")
            return video_streams[0]
        idx = int(stream_index)
        if idx < 0 or idx >= len(container.streams):
            raise IndexError(f"stream_index {idx} out of range")
        stream = container.streams[idx]
        if stream.type != "video":
            raise ValueError(f"stream_index {idx} does not refer to a video stream")
        return stream

    def _decode_from_container(self, container, stream) -> None:
        if self._num_ffmpeg_threads > 0 and hasattr(stream.codec_context, "thread_count"):
            stream.codec_context.thread_count = self._num_ffmpeg_threads

        default_fps = self.metadata.average_fps
        default_dur = (1.0 / default_fps) if (default_fps is not None and default_fps > 0.0) else 0.0

        frames = []
        pts = []
        durations = []
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            time_base = frame.time_base or stream.time_base
            if frame.pts is not None and time_base is not None:
                pts.append(float(frame.pts * time_base))
            else:
                pts.append(float(len(pts)) * default_dur if default_dur > 0.0 else float(len(pts)))
            if frame.duration is not None and frame.duration > 0 and time_base is not None:
                durations.append(float(frame.duration * time_base))
            else:
                durations.append(default_dur)

        if not frames:
            raise ValueError("video source contains no decodable frames")

        pts_arr = np.asarray(pts, dtype=np.float64)
        dur_arr = np.asarray(durations, dtype=np.float64)
        if np.all(dur_arr == 0.0) and len(pts_arr) > 1:
            diffs = np.diff(pts_arr)
            dur_arr[:-1] = np.maximum(diffs, 0.0)
            dur_arr[-1] = float(np.median(diffs)) if np.any(diffs > 0.0) else 0.0

        arr = np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.uint8)
        if self._dimension_order == "NCHW":
            arr = np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
            height, width = int(arr.shape[2]), int(arr.shape[3])
        else:
            height, width = int(arr.shape[1]), int(arr.shape[2])

        self._frames = arr
        self._pts = pts_arr
        self._durations = dur_arr

        begin_content = float(pts_arr[0])
        end_content = float(pts_arr[-1] + dur_arr[-1])
        duration_content = max(0.0, end_content - begin_content)
        avg_fps = self.metadata.average_fps
        if (avg_fps is None or avg_fps <= 0.0) and duration_content > 0.0:
            avg_fps = float(len(arr)) / duration_content

        self.metadata.num_frames_from_content = len(arr)
        self.metadata.num_frames = len(arr)
        self.metadata.width = width
        self.metadata.height = height
        self.metadata.begin_stream_seconds_from_content = begin_content
        self.metadata.begin_stream_seconds = begin_content
        self.metadata.end_stream_seconds_from_content = end_content
        self.metadata.end_stream_seconds = end_content
        self.metadata.duration_seconds = duration_content
        if self.metadata.duration_seconds_from_header is None:
            self.metadata.duration_seconds_from_header = duration_content
        if avg_fps is not None:
            self.metadata.average_fps = avg_fps

    def _ensure_decoded(self) -> None:
        if self._frames is not None:
            return
        container = self._open_container()
        try:
            stream = self._select_video_stream(container, self._stream_index)
            self._decode_from_container(container, stream)
        finally:
            container.close()

    def __len__(self) -> int:
        if self.metadata.num_frames is not None:
            return int(self.metadata.num_frames)
        self._ensure_decoded()
        return int(len(self._frames))

    def _normalize_index(self, index: int) -> int:
        self._ensure_decoded()
        n = len(self._frames)
        idx = int(index)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"frame index {index} out of range for {n} frames")
        return idx

    def _normalize_indices(self, indices) -> np.ndarray:
        self._ensure_decoded()
        n = len(self._frames)
        if hasattr(indices, "numpy"):
            idx = _tensor_to_numpy(indices, dtype=np.int64).reshape(-1)
        else:
            idx = np.asarray(list(indices), dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return idx
        idx = np.where(idx < 0, idx + n, idx)
        if np.any(idx < 0) or np.any(idx >= n):
            raise IndexError(f"frame index out of range for {n} frames")
        return idx

    def _batch(self, indices) -> FrameBatch:
        idx = self._normalize_indices(indices)
        if idx.size == 0:
            empty_shape = (0,) + tuple(self._frames.shape[1:])
            data = _to_cpu_tensor(np.empty(empty_shape, dtype=np.uint8))
            pts = _to_cpu_tensor(np.empty((0,), dtype=np.float64))
            durations = _to_cpu_tensor(np.empty((0,), dtype=np.float64))
            return FrameBatch(data=data, pts_seconds=pts, duration_seconds=durations)
        data = _to_cpu_tensor(self._frames[idx])
        pts = _to_cpu_tensor(self._pts[idx])
        durations = _to_cpu_tensor(self._durations[idx])
        return FrameBatch(data=data, pts_seconds=pts, duration_seconds=durations)

    def __getitem__(self, key):
        if isinstance(key, slice):
            self._ensure_decoded()
            start, stop, step = key.indices(len(self._frames))
            return self._batch(range(start, stop, step)).data
        if isinstance(key, (int, np.integer)):
            return self.get_frame_at(int(key)).data
        raise TypeError(f"VideoDecoder indices must be integers or slices, not {type(key).__name__}")

    def get_frame_at(self, index: int) -> Frame:
        idx = self._normalize_index(index)
        return Frame(
            data=_to_cpu_tensor(self._frames[idx]),
            pts_seconds=float(self._pts[idx]),
            duration_seconds=float(self._durations[idx]),
        )

    def get_frames_at(self, indices) -> FrameBatch:
        return self._batch(indices)

    def get_all_frames(self) -> FrameBatch:
        self._ensure_decoded()
        return self._batch(range(len(self._frames)))

    def get_frames_in_range(self, start: int, stop: int, step: int = 1) -> FrameBatch:
        self._ensure_decoded()
        step_i = int(step)
        if step_i <= 0:
            raise ValueError(f"step must be positive, got {step}")
        start_i = int(start)
        stop_i = int(stop)
        n = len(self._frames)
        if start_i < 0 or start_i > n or stop_i < start_i or stop_i > n:
            raise IndexError(
                f"frame range [{start_i}, {stop_i}) out of bounds for {n} frames"
            )
        return self._batch(range(start_i, stop_i, step_i))

    def _index_for_timestamp(self, seconds: float) -> int:
        self._ensure_decoded()
        sec = float(seconds)
        if not math.isfinite(sec):
            raise ValueError(f"timestamp must be finite, got {seconds!r}")
        begin = float(self._pts[0])
        end = float(self._pts[-1] + self._durations[-1])
        if sec < begin or (end > begin and sec >= end) or (end == begin and sec > end):
            raise IndexError(
                f"timestamp {sec}s out of stream bounds [{begin}s, {end}s)"
            )
        pos = int(np.searchsorted(self._pts, sec, side="right")) - 1
        return max(0, min(len(self._frames) - 1, pos))

    def get_frame_played_at(self, seconds: float) -> Frame:
        return self.get_frame_at(self._index_for_timestamp(seconds))

    def get_frames_played_at(self, seconds) -> FrameBatch:
        if hasattr(seconds, "numpy"):
            secs = _tensor_to_numpy(seconds, dtype=np.float64).reshape(-1)
        else:
            secs = np.asarray(list(seconds), dtype=np.float64).reshape(-1)
        indices = [self._index_for_timestamp(float(s)) for s in secs]
        return self._batch(indices)

    def get_frames_played_in_range(
        self, start_seconds: float, stop_seconds: float
    ) -> FrameBatch:
        self._ensure_decoded()
        start_s = float(start_seconds)
        stop_s = float(stop_seconds)
        if not (math.isfinite(start_s) and math.isfinite(stop_s)):
            raise ValueError(
                f"start_seconds and stop_seconds must be finite, got ({start_seconds!r}, {stop_seconds!r})"
            )
        if stop_s < start_s:
            raise ValueError(
                f"stop_seconds ({stop_seconds}) must be >= start_seconds ({start_seconds})"
            )
        if start_s == stop_s:
            return self._batch([])
        frame_ends = self._pts + np.maximum(self._durations, 0.0)
        mask = (self._pts < stop_s) & (
            (frame_ends > start_s) | ((self._durations == 0.0) & (self._pts >= start_s))
        )
        indices = np.nonzero(mask)[0].tolist()
        return self._batch(indices)


__all__ = [
    "AudioDecoder",
    "AudioSamples",
    "AudioStreamMetadata",
    "Frame",
    "FrameBatch",
    "VideoDecoder",
    "VideoStreamMetadata",
]
