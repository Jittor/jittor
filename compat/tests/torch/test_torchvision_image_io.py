"""Tests for torch.ops.image dispatcher ops and pure-Python torchvision.io.image patch."""

from __future__ import annotations

import io
import struct
from types import ModuleType
import zlib

import numpy as np
from PIL import Image
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.compat.torch import vision_image


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _encode_png16(arr_u16: np.ndarray, *, color_type: int, filter_type: int = 0) -> bytes:
    """Encode a 16-bit PNG with an explicit scanline filter (0..4) for testing."""
    h, w, c = arr_u16.shape
    be = np.ascontiguousarray(arr_u16, dtype=">u2").view(np.uint8).reshape(h, w * c * 2)
    bpp = c * 2
    rows = []
    prev = np.zeros(w * bpp, dtype=np.uint8)
    for y in range(h):
        cur = be[y]
        if filter_type == 0:
            filt = cur
        elif filter_type == 1:
            filt = cur.copy()
            filt[bpp:] = (cur[bpp:].astype(np.int16) - cur[:-bpp].astype(np.int16)) & 0xFF
        elif filter_type == 2:
            filt = ((cur.astype(np.int16) - prev.astype(np.int16)) & 0xFF).astype(np.uint8)
        elif filter_type == 3:
            filt = np.empty_like(cur)
            for i in range(w * bpp):
                left = int(cur[i - bpp]) if i >= bpp else 0
                up = int(prev[i])
                filt[i] = (int(cur[i]) - ((left + up) >> 1)) & 0xFF
        elif filter_type == 4:
            filt = np.empty_like(cur)
            for i in range(w * bpp):
                a = int(cur[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c_val = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c_val
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c_val)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c_val)
                filt[i] = (int(cur[i]) - pr) & 0xFF
        else:
            raise ValueError(filter_type)
        rows.append(bytes([filter_type]) + filt.tobytes())
        prev = cur
    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    idat = zlib.compress(b"".join(rows))
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def test_image_ops_registered_and_file_roundtrip(tmp_path):
    for name in (
        "read_file",
        "write_file",
        "decode_png",
        "encode_png",
        "decode_jpeg",
        "decode_jpegs_cuda",
        "encode_jpeg",
        "encode_jpegs_cuda",
        "decode_gif",
        "decode_webp",
        "decode_image",
    ):
        assert torch.library.has_registered_op(f"image::{name}")

    payload = torch.tensor([1, 2, 3, 250, 255], dtype=torch.uint8)
    target = tmp_path / "bytes.bin"
    ret = torch.ops.image.write_file(str(target), payload)
    assert ret is payload
    loaded = torch.ops.image.read_file(str(target))
    assert loaded.dtype == torch.uint8
    assert loaded.device.type == "cpu"
    np.testing.assert_array_equal(loaded.numpy(), payload.numpy())

    with pytest.raises(RuntimeError):
        torch.ops.image.read_file(str(tmp_path / "does_not_exist.png"))


@pytest.mark.parametrize("filter_type", [0, 1, 2, 3, 4])
def test_decode_png_16bit_all_filters_and_modes(tmp_path, filter_type):
    rng = np.random.default_rng(100 + filter_type)
    # KITTI-style 16-bit RGB flow + validity channel
    arr_u16 = rng.integers(0, 65536, size=(12, 17, 3), dtype=np.uint16)
    arr_u16[0, 0] = [0, 32768, 65535]
    png_bytes = _encode_png16(arr_u16, color_type=2, filter_type=filter_type)
    png_path = tmp_path / f"flow_f{filter_type}.png"
    png_path.write_bytes(png_bytes)

    raw = torch.ops.image.read_file(str(png_path))
    decoded = torch.ops.image.decode_png(raw, 0, False)
    assert decoded.dtype == torch.uint16
    assert decoded.device.type == "cpu"
    assert tuple(decoded.shape) == (3, 12, 17)
    np.testing.assert_array_equal(decoded.numpy(), arr_u16.transpose(2, 0, 1))

    # decode_image must dispatch 16-bit PNGs to the 16-bit decoder too
    via_decode_image = torch.ops.image.decode_image(raw, 0, False)
    assert via_decode_image.dtype == torch.uint16
    np.testing.assert_array_equal(via_decode_image.numpy(), arr_u16.transpose(2, 0, 1))

    # Mode conversions on 16-bit RGB: GRAY, GRAY_ALPHA, RGB, RGB_ALPHA
    gray = torch.ops.image.decode_png(raw, 1, False)
    assert gray.dtype == torch.uint16 and tuple(gray.shape) == (1, 12, 17)
    r = arr_u16[:, :, 0].astype(np.uint32)
    g = arr_u16[:, :, 1].astype(np.uint32)
    b = arr_u16[:, :, 2].astype(np.uint32)
    expected_gray = ((9794 * r + 19235 * g + 3739 * b) >> 15).astype(np.uint16)
    np.testing.assert_array_equal(gray.numpy()[0], expected_gray)

    rgba = torch.ops.image.decode_png(raw, 4, False)
    assert rgba.dtype == torch.uint16 and tuple(rgba.shape) == (4, 12, 17)
    np.testing.assert_array_equal(rgba.numpy()[:3], arr_u16.transpose(2, 0, 1))
    np.testing.assert_array_equal(rgba.numpy()[3], np.full((12, 17), 65535, dtype=np.uint16))


@pytest.mark.parametrize("color_type, channels", [(0, 1), (4, 2), (6, 4)])
def test_decode_png_16bit_gray_and_alpha_color_types(color_type, channels):
    rng = np.random.default_rng(200 + color_type)
    arr_u16 = rng.integers(0, 65536, size=(9, 13, channels), dtype=np.uint16)
    raw = torch.tensor(np.frombuffer(_encode_png16(arr_u16, color_type=color_type, filter_type=1), dtype=np.uint8))
    dec = torch.ops.image.decode_png(raw, 0, False)
    assert dec.dtype == torch.uint16
    assert tuple(dec.shape) == (channels, 9, 13)
    np.testing.assert_array_equal(dec.numpy(), arr_u16.transpose(2, 0, 1))
    # RGB conversion from 16-bit gray / gray-alpha / rgba
    dec_rgb = torch.ops.image.decode_png(raw, 3, False)
    assert dec_rgb.dtype == torch.uint16 and tuple(dec_rgb.shape) == (3, 9, 13)
    if channels == 4:
        np.testing.assert_array_equal(dec_rgb.numpy(), arr_u16[:, :, :3].transpose(2, 0, 1))
    else:
        for ch in range(3):
            np.testing.assert_array_equal(dec_rgb.numpy()[ch], arr_u16[:, :, 0])


def test_png_jpeg_gif_webp_roundtrip_and_validation():
    rng = np.random.default_rng(7)
    rgb = torch.tensor(rng.integers(0, 256, size=(3, 14, 18), dtype=np.uint8), dtype=torch.uint8)
    gray = torch.tensor(rng.integers(0, 256, size=(1, 14, 18), dtype=np.uint8), dtype=torch.uint8)

    # PNG encode/decode exact lossless roundtrip
    png_rgb = torch.ops.image.encode_png(rgb, 6)
    assert png_rgb.dtype == torch.uint8 and png_rgb.ndim == 1
    np.testing.assert_array_equal(torch.ops.image.decode_png(png_rgb, 0, False).numpy(), rgb.numpy())

    png_gray = torch.ops.image.encode_png(gray, 3)
    np.testing.assert_array_equal(torch.ops.image.decode_png(png_gray, 0, False).numpy(), gray.numpy())
    assert tuple(torch.ops.image.decode_png(png_gray, 3, False).shape) == (3, 14, 18)

    # 4-channel encode_png rejected like torchvision
    with pytest.raises(RuntimeError, match="1 or 3"):
        torch.ops.image.encode_png(torch.zeros((4, 8, 8), dtype=torch.uint8), 6)

    # JPEG encode/decode
    jpg = torch.ops.image.encode_jpeg(rgb, 90)
    dec_jpg = torch.ops.image.decode_jpeg(jpg, 0, False)
    assert dec_jpg.dtype == torch.uint8 and tuple(dec_jpg.shape) == (3, 14, 18)
    dec_img_jpg = torch.ops.image.decode_image(jpg, 1, False)
    assert tuple(dec_img_jpg.shape) == (1, 14, 18)
    with pytest.raises(RuntimeError, match="cuda"):
        torch.ops.image.decode_jpegs_cuda([jpg], 0, "cpu")

    # GIF single-frame and multi-frame
    f1 = Image.fromarray(np.full((8, 10, 3), 40, dtype=np.uint8))
    f2 = Image.fromarray(np.full((8, 10, 3), 210, dtype=np.uint8))
    buf1 = io.BytesIO()
    f1.save(buf1, format="GIF")
    buf2 = io.BytesIO()
    f1.save(buf2, format="GIF", save_all=True, append_images=[f2])
    g1 = torch.ops.image.decode_gif(torch.tensor(np.frombuffer(buf1.getvalue(), dtype=np.uint8)))
    g2 = torch.ops.image.decode_image(torch.tensor(np.frombuffer(buf2.getvalue(), dtype=np.uint8)), 0, False)
    assert tuple(g1.shape) == (3, 8, 10)
    assert tuple(g2.shape) == (2, 3, 8, 10)

    # WEBP
    bufw = io.BytesIO()
    f1.save(bufw, format="WEBP")
    w_dec = torch.ops.image.decode_webp(torch.tensor(np.frombuffer(bufw.getvalue(), dtype=np.uint8)), 3)
    assert w_dec.dtype == torch.uint8 and tuple(w_dec.shape) == (3, 8, 10)

    # Unsupported format raises RuntimeError
    with pytest.raises(RuntimeError, match="Unsupported image file"):
        torch.ops.image.decode_image(torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.uint8), 0, False)


@pytest.mark.cuda
def test_decode_and_encode_jpegs_cuda():
    require_accelerator("cuda")
    rng = np.random.default_rng(19)
    rgb = torch.tensor(rng.integers(0, 256, size=(3, 16, 16), dtype=np.uint8), dtype=torch.uint8)
    with jt.flag_scope(backend_fallback="error"):
        jpg = torch.ops.image.encode_jpeg(rgb, 85)
        dec_list = torch.ops.image.decode_jpegs_cuda([jpg], 3, torch.device("cuda"))
        assert len(dec_list) == 1
        assert dec_list[0].device.type == "cuda"
        assert dec_list[0].dtype == torch.uint8
        assert tuple(dec_list[0].shape) == (3, 16, 16)

        enc_list = torch.ops.image.encode_jpegs_cuda(dec_list, 85)
        assert len(enc_list) == 1
        assert enc_list[0].device.type == "cuda"
        assert enc_list[0].dtype == torch.uint8
        assert enc_list[0].ndim == 1 and enc_list[0].numel() > 0


def test_torchvision_io_image_module_patch_respects_has_image_ops():
    from jittor.compat import module_patcher

    patches = module_patcher.registered_module_patches()
    assert "torchvision.io.image" in patches and patches["torchvision.io.image"]

    # When native image extension is loaded (_has_image_ops() == True), patch must be a no-op.
    native_mod = ModuleType("torchvision.io.image")
    sentinel = lambda: True  # noqa: E731
    native_mod._has_image_ops = sentinel
    assert not vision_image._patch_torchvision_io_image(native_mod)
    assert native_mod._has_image_ops is sentinel

    # When pure-Python torchvision reports _has_image_ops() == False, patch enables image ops.
    pure_mod = ModuleType("torchvision.io.image")
    pure_mod._has_image_ops = lambda: False
    assert vision_image._patch_torchvision_io_image(pure_mod)
    assert pure_mod._has_image_ops() is True
