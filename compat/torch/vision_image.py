"""Pure-Python / PIL implementations for ``torch.ops.image`` torchvision I/O ops."""

from __future__ import annotations

import io
import os
import struct
import zlib

import numpy as np


def _runtime_handles():
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from .tensor_state import compatibility_owner

    return jt, dtype_name, compatibility_owner


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MODE_UNCHANGED = 0
_MODE_GRAY = 1
_MODE_GRAY_ALPHA = 2
_MODE_RGB = 3
_MODE_RGB_ALPHA = 4

# Adam7 interlace pass parameters: (x_start, y_start, x_step, y_step)
_ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _cpu_tensor(arr: np.ndarray):
    jt, _, compatibility_owner = _runtime_handles()
    torch = compatibility_owner(jt)
    arr = np.ascontiguousarray(arr)
    return torch.tensor(arr.copy(), device="cpu")


def _is_cuda_tensor(tensor) -> bool:
    dev = getattr(tensor, "device", None)
    if dev is not None and getattr(dev, "type", None) is not None:
        return dev.type == "cuda"
    loc = getattr(tensor, "location", None)
    if callable(loc):
        return loc() == "device"
    return bool(getattr(tensor, "is_cuda", False))


def _tensor_to_bytes(tensor, fn_name: str, *, allow_empty: bool = False) -> bytes:
    jt, dtype_name, _ = _runtime_handles()
    if not isinstance(tensor, jt.Var):
        raise TypeError(f"{fn_name}: expected a Tensor, got {type(tensor).__name__}")
    if _is_cuda_tensor(tensor):
        raise RuntimeError(f"{fn_name}: input tensor must be on CPU")
    if tensor.ndim != 1:
        raise RuntimeError(f"{fn_name}: expected a 1D tensor, got {tensor.ndim}D")
    if dtype_name(tensor.dtype) != "uint8":
        raise RuntimeError(f"{fn_name}: expected uint8 tensor, got {tensor.dtype}")
    if not allow_empty and tensor.numel() == 0:
        raise RuntimeError(f"{fn_name}: input tensor must not be empty")
    return np.asarray(tensor.detach().numpy(), dtype=np.uint8).tobytes()


def _check_encode_tensor(tensor, fn_name: str, *, expect_cuda: bool = False) -> np.ndarray:
    jt, dtype_name, _ = _runtime_handles()
    if not isinstance(tensor, jt.Var):
        raise TypeError(f"{fn_name}: expected a Tensor, got {type(tensor).__name__}")
    is_cuda = _is_cuda_tensor(tensor)
    if expect_cuda and not is_cuda:
        raise RuntimeError(f"{fn_name}: input tensor must be on CUDA")
    if not expect_cuda and is_cuda:
        raise RuntimeError(f"{fn_name}: input tensor must be on CPU")
    if tensor.ndim != 3:
        raise RuntimeError(f"{fn_name}: expected a 3D CHW tensor, got {tensor.ndim}D")
    if dtype_name(tensor.dtype) != "uint8":
        raise RuntimeError(f"{fn_name}: expected uint8 tensor, got {tensor.dtype}")
    channels = int(tensor.shape[0])
    if channels not in (1, 3):
        raise RuntimeError(f"The number of channels should be 1 or 3, got: {channels}")
    host = tensor.detach().cpu() if is_cuda else tensor.detach()
    arr = np.asarray(host.numpy(), dtype=np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    """Undo PNG row filters (None, Sub, Up, Average, Paeth) for one pass."""
    row_bytes = width * bpp
    stride = 1 + row_bytes
    expected = height * stride
    if len(raw) < expected:
        raise RuntimeError(f"Truncated PNG image data: expected {expected} bytes, got {len(raw)}")
    buf = np.frombuffer(raw, dtype=np.uint8, count=expected).reshape(height, stride)
    filters = buf[:, 0]
    payload = buf[:, 1:]

    # Fast path when all scanlines use filter 0 (None).
    if not np.any(filters):
        return np.ascontiguousarray(payload)

    out = np.empty((height, row_bytes), dtype=np.uint8)
    prev = np.zeros(row_bytes, dtype=np.uint8)
    for y in range(height):
        f = int(filters[y])
        src = payload[y]
        if f == 0:
            cur = src.copy()
        elif f == 1:
            # Sub: cumulative sum modulo 256 independently per byte lane in pixel.
            cur = (np.cumsum(src.reshape(width, bpp), axis=0, dtype=np.uint32) & 0xFF).astype(np.uint8).reshape(row_bytes)
        elif f == 2:
            cur = ((src.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif f == 3:
            cur_ba = bytearray(row_bytes)
            src_b = src.tobytes()
            prev_b = prev.tobytes()
            for i in range(bpp):
                cur_ba[i] = (src_b[i] + (prev_b[i] >> 1)) & 0xFF
            for i in range(bpp, row_bytes):
                cur_ba[i] = (src_b[i] + ((cur_ba[i - bpp] + prev_b[i]) >> 1)) & 0xFF
            cur = np.frombuffer(cur_ba, dtype=np.uint8).copy()
        elif f == 4:
            cur_ba = bytearray(row_bytes)
            src_b = src.tobytes()
            prev_b = prev.tobytes()
            for i in range(bpp):
                cur_ba[i] = (src_b[i] + prev_b[i]) & 0xFF
            for i in range(bpp, row_bytes):
                a = cur_ba[i - bpp]
                b = prev_b[i]
                c = prev_b[i - bpp]
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur_ba[i] = (src_b[i] + pr) & 0xFF
            cur = np.frombuffer(cur_ba, dtype=np.uint8).copy()
        else:
            raise RuntimeError(f"Unsupported PNG filter type: {f}")
        out[y] = cur
        prev = cur
    return out


def _apply_exif_orientation_hwc(arr: np.ndarray, exif_bytes: bytes | None) -> np.ndarray:
    if not exif_bytes:
        return arr
    from PIL import Image

    exif = Image.Exif()
    try:
        exif.load(exif_bytes)
    except (OSError, ValueError, struct.error):
        return arr
    orientation = exif.get(274)  # EXIF Orientation tag
    if orientation == 2:
        return np.ascontiguousarray(arr[:, ::-1, :])
    if orientation == 3:
        return np.ascontiguousarray(arr[::-1, ::-1, :])
    if orientation == 4:
        return np.ascontiguousarray(arr[::-1, :, :])
    if orientation == 5:
        return np.ascontiguousarray(arr.transpose(1, 0, 2))
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(arr, k=3, axes=(0, 1)))
    if orientation == 7:
        return np.ascontiguousarray(arr[::-1, ::-1, :].transpose(1, 0, 2))
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(arr, k=1, axes=(0, 1)))
    return arr


def _convert_u16_mode(arr_hwc: np.ndarray, mode: int) -> np.ndarray:
    """Convert HWC uint16 image array according to ImageReadMode."""
    if mode == _MODE_UNCHANGED:
        return arr_hwc
    h, w, c = arr_hwc.shape
    if mode == _MODE_GRAY:
        if c == 1:
            return arr_hwc
        if c == 2:
            return arr_hwc[:, :, :1]
        # Match libpng png_set_rgb_to_gray(png_ptr, 1, 0.2989, 0.5870) fixed-point weights.
        r = arr_hwc[:, :, 0].astype(np.uint32)
        g = arr_hwc[:, :, 1].astype(np.uint32)
        b = arr_hwc[:, :, 2].astype(np.uint32)
        gray = ((9794 * r + 19235 * g + 3739 * b) >> 15).astype(np.uint16)
        return gray[:, :, None]
    if mode == _MODE_GRAY_ALPHA:
        if c == 2:
            return arr_hwc
        gray = _convert_u16_mode(arr_hwc, _MODE_GRAY)
        alpha = arr_hwc[:, :, 3:4] if c == 4 else np.full((h, w, 1), 65535, dtype=np.uint16)
        return np.concatenate([gray, alpha], axis=2)
    if mode == _MODE_RGB:
        if c == 3:
            return arr_hwc
        if c == 4:
            return arr_hwc[:, :, :3]
        gray = arr_hwc[:, :, :1]
        return np.repeat(gray, 3, axis=2)
    if mode == _MODE_RGB_ALPHA:
        if c == 4:
            return arr_hwc
        rgb = _convert_u16_mode(arr_hwc, _MODE_RGB)
        alpha = arr_hwc[:, :, 1:2] if c == 2 else np.full((h, w, 1), 65535, dtype=np.uint16)
        return np.concatenate([rgb, alpha], axis=2)
    raise RuntimeError(f"Unsupported ImageReadMode value: {mode}")


def _decode_png_16bit(raw: bytes, mode: int, apply_exif_orientation: bool) -> np.ndarray:
    """Decode a 16-bit PNG (color types 0, 2, 4, 6; non-interlaced or Adam7) to CHW uint16."""
    pos = len(_PNG_SIGNATURE)
    width = height = bit_depth = color_type = interlace = None
    idat_parts = []
    exif_bytes = None
    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack(">I4s", raw[pos:pos + 8])
        data_start = pos + 8
        data_end = data_start + chunk_len
        if data_end + 4 > len(raw):
            raise RuntimeError("Truncated PNG chunk")
        chunk_data = raw[data_start:data_end]
        pos = data_end + 4
        if chunk_type == b"IHDR":
            if chunk_len != 13:
                raise RuntimeError("Invalid PNG IHDR chunk length")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if comp != 0 or filt != 0:
                raise RuntimeError("Unsupported PNG compression or filter method")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"eXIf":
            exif_bytes = chunk_data
        elif chunk_type == b"IEND":
            break

    if width is None or height is None or bit_depth != 16:
        raise RuntimeError("Invalid 16-bit PNG header")
    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise RuntimeError(f"Unsupported 16-bit PNG color_type: {color_type}")
    channels = channels_map[color_type]
    bpp = channels * 2
    try:
        decompressed = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise RuntimeError(f"Failed to decompress PNG IDAT: {exc}") from exc

    if interlace == 0:
        unfiltered = _unfilter_scanlines(decompressed, width, height, bpp)
        arr_hwc = np.frombuffer(unfiltered.tobytes(), dtype=">u2").astype(np.uint16).reshape(height, width, channels)
    elif interlace == 1:
        arr_hwc = np.zeros((height, width, channels), dtype=np.uint16)
        offset = 0
        for x0, y0, dx, dy in _ADAM7_PASSES:
            pw = (width - x0 + dx - 1) // dx
            ph = (height - y0 + dy - 1) // dy
            if pw <= 0 or ph <= 0:
                continue
            pass_bytes = ph * (1 + pw * bpp)
            sub = _unfilter_scanlines(decompressed[offset:offset + pass_bytes], pw, ph, bpp)
            offset += pass_bytes
            sub_u16 = np.frombuffer(sub.tobytes(), dtype=">u2").astype(np.uint16).reshape(ph, pw, channels)
            arr_hwc[y0::dy, x0::dx, :] = sub_u16
    else:
        raise RuntimeError(f"Unsupported PNG interlace method: {interlace}")

    if apply_exif_orientation and exif_bytes is not None:
        arr_hwc = _apply_exif_orientation_hwc(arr_hwc, exif_bytes)
    arr_hwc = _convert_u16_mode(arr_hwc, mode)
    return np.ascontiguousarray(arr_hwc.transpose(2, 0, 1))


def _pil_convert_mode(img, mode: int):
    if mode == _MODE_GRAY:
        return img.convert("L")
    if mode == _MODE_GRAY_ALPHA:
        return img.convert("LA")
    if mode == _MODE_RGB:
        return img.convert("RGB")
    if mode == _MODE_RGB_ALPHA:
        return img.convert("RGBA")
    if mode == _MODE_UNCHANGED:
        if img.mode == "P":
            return img.convert("RGBA" if "transparency" in img.info else "RGB")
        if img.mode == "1":
            return img.convert("L")
        return img
    raise RuntimeError(f"Unsupported ImageReadMode value: {mode}")


def _pil_to_chw_u8(img) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _coerce_mode(mode) -> int:
    return int(getattr(mode, "value", mode))


def _op_read_file(path: str):
    try:
        with open(os.fspath(path), "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc
    return _cpu_tensor(np.frombuffer(data, dtype=np.uint8))


def _op_write_file(filename: str, data):
    raw = _tensor_to_bytes(data, "write_file", allow_empty=True)
    try:
        with open(os.fspath(filename), "wb") as fh:
            fh.write(raw)
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc
    return data


def _op_decode_png(input, mode: int = _MODE_UNCHANGED, apply_exif_orientation: bool = False):
    raw = _tensor_to_bytes(input, "decode_png")
    if len(raw) < 29 or not raw.startswith(_PNG_SIGNATURE):
        raise RuntimeError("Content is not png")
    mode = _coerce_mode(mode)
    # Inspect IHDR bit depth at fixed PNG header offset (8 sig + 4 len + 4 'IHDR' + 8 w/h).
    if raw[12:16] == b"IHDR" and raw[24] == 16:
        return _cpu_tensor(_decode_png_16bit(raw, mode, bool(apply_exif_orientation)))
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise RuntimeError("Content is not png")
            img.load()
            if apply_exif_orientation:
                img = ImageOps.exif_transpose(img)
            img = _pil_convert_mode(img, mode)
            return _cpu_tensor(_pil_to_chw_u8(img))
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc


def _op_encode_png(input, compression_level: int = 6):
    compression_level = int(compression_level)
    if compression_level < 0 or compression_level > 9:
        raise RuntimeError(f"Compression level should be between 0 and 9, got {compression_level}")
    arr_hwc = _check_encode_tensor(input, "encode_png", expect_cuda=False)
    from PIL import Image

    img = Image.fromarray(arr_hwc[:, :, 0], mode="L") if arr_hwc.shape[2] == 1 else Image.fromarray(arr_hwc, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compression_level)
    return _cpu_tensor(np.frombuffer(buf.getvalue(), dtype=np.uint8))


def _op_decode_jpeg(input, mode: int = _MODE_UNCHANGED, apply_exif_orientation: bool = False):
    raw = _tensor_to_bytes(input, "decode_jpeg")
    if len(raw) < 3 or raw[:2] != b"\xff\xd8":
        raise RuntimeError("Content is not jpeg")
    mode = _coerce_mode(mode)
    if mode in (_MODE_GRAY_ALPHA, _MODE_RGB_ALPHA):
        raise RuntimeError("The provided mode is not supported for JPEG files")
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            if apply_exif_orientation:
                img = ImageOps.exif_transpose(img)
            img = _pil_convert_mode(img, mode)
            return _cpu_tensor(_pil_to_chw_u8(img))
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc


def _op_decode_jpegs_cuda(inputs, mode: int = _MODE_UNCHANGED, device=None):
    jt, _, compatibility_owner = _runtime_handles()
    torch = compatibility_owner(jt)
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        raise RuntimeError("Expected the device parameter to be a cuda device")
    if not inputs:
        raise RuntimeError("Input list must contain at least one element")
    return [_op_decode_jpeg(item, mode, False).to(dev) for item in inputs]


def _op_encode_jpeg(input, quality: int = 75):
    quality = int(quality)
    if quality < 1 or quality > 100:
        raise RuntimeError("Image quality should be a positive number between 1 and 100")
    arr_hwc = _check_encode_tensor(input, "encode_jpeg", expect_cuda=False)
    from PIL import Image

    img = Image.fromarray(arr_hwc[:, :, 0], mode="L") if arr_hwc.shape[2] == 1 else Image.fromarray(arr_hwc, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return _cpu_tensor(np.frombuffer(buf.getvalue(), dtype=np.uint8))


def _op_encode_jpegs_cuda(inputs, quality: int = 75):
    quality = int(quality)
    if quality < 1 or quality > 100:
        raise RuntimeError("Image quality should be a positive number between 1 and 100")
    if not inputs:
        raise RuntimeError("Input list must contain at least one element")
    from PIL import Image

    results = []
    for item in inputs:
        arr_hwc = _check_encode_tensor(item, "encode_jpegs_cuda", expect_cuda=True)
        img = Image.fromarray(arr_hwc[:, :, 0], mode="L") if arr_hwc.shape[2] == 1 else Image.fromarray(arr_hwc, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        results.append(_cpu_tensor(np.frombuffer(buf.getvalue(), dtype=np.uint8)).to(item.device))
    return results


def _op_decode_gif(input):
    raw = _tensor_to_bytes(input, "decode_gif")
    if len(raw) < 6 or raw[:6] not in (b"GIF87a", b"GIF89a"):
        raise RuntimeError("Content is not gif")
    from PIL import Image, ImageSequence

    try:
        with Image.open(io.BytesIO(raw)) as img:
            frames = [_pil_to_chw_u8(frame.convert("RGB")) for frame in ImageSequence.Iterator(img)]
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc
    if not frames:
        raise RuntimeError("GIF file contains no frames")
    if len(frames) == 1:
        return _cpu_tensor(frames[0])
    return _cpu_tensor(np.stack(frames, axis=0))


def _op_decode_webp(input, mode: int = _MODE_UNCHANGED):
    raw = _tensor_to_bytes(input, "decode_webp")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        raise RuntimeError("Content is not webp")
    mode = _coerce_mode(mode)
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            img = _pil_convert_mode(img, mode)
            return _cpu_tensor(_pil_to_chw_u8(img))
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc


def _op_decode_image(input, mode: int = _MODE_UNCHANGED, apply_exif_orientation: bool = False):
    raw = _tensor_to_bytes(input, "decode_image")
    mode = _coerce_mode(mode)
    if raw.startswith(_PNG_SIGNATURE):
        return _op_decode_png(input, mode, apply_exif_orientation)
    if len(raw) >= 3 and raw[:2] == b"\xff\xd8":
        return _op_decode_jpeg(input, mode, apply_exif_orientation)
    if len(raw) >= 6 and raw[:6] in (b"GIF87a", b"GIF89a"):
        return _op_decode_gif(input)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _op_decode_webp(input, mode)
    raise RuntimeError(
        "Unsupported image file. Only jpeg, png, gif and webp are currently supported."
    )


def _always_has_image_ops() -> bool:
    return True


def _patch_torchvision_io_image(module) -> bool:
    has_image_ops = getattr(module, "_has_image_ops", None)
    if not (callable(has_image_ops) and not has_image_ops()):
        return False
    from ..module_patcher import patch_method

    patch_method(module, "_has_image_ops", _always_has_image_ops)
    return True


def install_image_dispatcher(dispatcher) -> None:
    """Publish Jittor-backed ``torch.ops.image`` ops and patch pure-Python ``torchvision.io.image``."""
    for name, implementation in (
        ("read_file", _op_read_file),
        ("write_file", _op_write_file),
        ("decode_png", _op_decode_png),
        ("encode_png", _op_encode_png),
        ("decode_jpeg", _op_decode_jpeg),
        ("decode_jpegs_cuda", _op_decode_jpegs_cuda),
        ("encode_jpeg", _op_encode_jpeg),
        ("encode_jpegs_cuda", _op_encode_jpegs_cuda),
        ("decode_gif", _op_decode_gif),
        ("decode_webp", _op_decode_webp),
        ("decode_image", _op_decode_image),
    ):
        dispatcher.get_or_create("image", name).register_impl(
            "CompositeExplicitAutograd", implementation, allow_override=True
        )
    from ..module_patcher import register_module_patch

    register_module_patch("torchvision.io.image", _patch_torchvision_io_image)
