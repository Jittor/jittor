"""Minimal torchvision facade for jittor-as-torch.

The module still fabricates unknown torchvision submodules on demand so import
probes succeed, but common image transforms, image saving and classification
models are backed by real Jittor implementations.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import sys, types, importlib.abc, importlib.machinery
import functools
__version__ = "2.11.0"


class _IMMeta(type):
    def __getattr__(cls, name):
        return name.lower()
class InterpolationMode(metaclass=_IMMeta):
    BILINEAR = "bilinear"; BICUBIC = "bicubic"; NEAREST = "nearest"
    NEAREST_EXACT = "nearest_exact"; LANCZOS = "lanczos"; HAMMING = "hamming"; BOX = "box"

class _IRMMeta(type):
    def __getattr__(cls, name): return 3
class ImageReadMode(metaclass=_IRMMeta):
    UNCHANGED = 0; GRAY = 1; GRAY_ALPHA = 2; RGB = 3; RGB_ALPHA = 4
# Real tensor transforms (mmrotate h2rbox_v2 self-supervised branch uses
# transforms.functional.vflip). Implemented on jittor Vars.
import jittor as _jt
def _vflip(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return img.transpose(_Im.Transpose.FLIP_TOP_BOTTOM)
    return _frontend_tensor(_jt.flip(img, -2))

def _hflip(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return img.transpose(_Im.Transpose.FLIP_LEFT_RIGHT)
    return _frontend_tensor(_jt.flip(img, -1))

def _get_image_num_channels(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return len(img.getbands())
    if img.ndim == 2:
        return 1
    if img.ndim >= 3:
        return int(img.shape[-3])
    raise TypeError(f"Input ndim should be 2 or more. Got {img.ndim}")

def _get_image_size(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return [int(img.width), int(img.height)]
    if img.ndim < 2:
        raise TypeError(f"Input ndim should be 2 or more. Got {img.ndim}")
    return [int(img.shape[-1]), int(img.shape[-2])]

def _get_dimensions(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return [len(img.getbands()), int(img.height), int(img.width)]
    if img.ndim < 2:
        raise TypeError(f"Input ndim should be 2 or more. Got {img.ndim}")
    c = 1 if img.ndim == 2 else int(img.shape[-3])
    return [c, int(img.shape[-2]), int(img.shape[-1])]
def _rot90(img, k=1, dims=(-2, -1)):
    out = img
    for _ in range(k % 4):
        out = _jt.flip(out, dims[1]).transpose(dims[0], dims[1])
    return out
def _rotate(img, angle, *a, **k):                    # 90-multiple fast path; else identity-ish
    a90 = int(round(angle / 90.0)) % 4
    return _rot90(img, a90) if a90 else img

# ---- real functional transforms for the multimodal (VL) image path ----
# transformers' "fast" image processor (Qwen2/2.5-VL etc.) drives preprocessing
# through torchvision.transforms.functional on tensors. The stub made tvF.X a
# dummy class -> `pil_to_tensor(img)` returned a class with no .ndim and crashed.
# Implement the handful of ops the VL image pipeline uses, on jittor Vars / PIL.
def _frontend_tensor(value):
    # Return the torch-facing Tensor type when jittor-torch-shim is deployed.
    # Use as_tensor so an existing Var preserves its device and autograd graph.
    try:
        import torch as _torch
        if hasattr(_torch, "_torch_compat_install_context"):
            if isinstance(value, _jt.Var):
                return _torch.as_tensor(value)
            return _torch.tensor(value)
    except Exception:
        pass
    return value


def _cpu_var(arr):
    """Create an explicitly CPU-placed Var/Tensor (placement_backend=0) even under use_cuda=1."""
    try:
        import torch as _torch
        if hasattr(_torch, "_torch_compat_install_context"):
            return _torch.tensor(arr, device="cpu")
    except Exception:
        pass
    try:
        from jittor._core.var import _get_scope_core_funcs
        _, set_p, reset_p, set_c, restore_c, _, _ = _get_scope_core_funcs()
        tok = set_p(0, 0)
        prev_c = set_c(0, 0)
        try:
            return _jt.array(arr)
        finally:
            try:
                restore_c(prev_c)
            finally:
                reset_p(tok)
    except Exception:
        with _jt.flag_scope(use_cuda=0):
            return _jt.array(arr)


def _pil_to_tensor(pic):
    # PIL image -> explicitly CPU-placed uint8 CHW Tensor (torchvision.pil_to_tensor semantics)
    import numpy as _np
    arr = _np.asarray(pic)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    arr = _np.ascontiguousarray(arr.transpose(2, 0, 1))
    return _frontend_tensor(_cpu_var(arr))


def _convert_pil_mode(img, mode):
    if mode in (ImageReadMode.GRAY, "GRAY", "L"):
        return img.convert("L")
    if mode in (ImageReadMode.GRAY_ALPHA, "GRAY_ALPHA", "LA"):
        return img.convert("LA")
    if mode in (ImageReadMode.RGB, "RGB"):
        return img.convert("RGB")
    if mode in (ImageReadMode.RGB_ALPHA, "RGB_ALPHA", "RGBA"):
        return img.convert("RGBA")
    if img.mode == "P":
        return img.convert("RGB")
    return img


def _read_image(path, mode=ImageReadMode.UNCHANGED, apply_exif_orientation=False):
    """Real PIL-backed ``torchvision.io.read_image`` returning a uint8 CHW tensor."""
    import os as _os
    from PIL import Image as _Im, ImageOps as _ImageOps
    with _Im.open(_os.fspath(path)) as img:
        if apply_exif_orientation:
            img = _ImageOps.exif_transpose(img)
        img = _convert_pil_mode(img, mode)
        return _pil_to_tensor(img)


def _decode_image(input, mode=ImageReadMode.UNCHANGED, apply_exif_orientation=False):
    """Real PIL-backed ``torchvision.io.decode_image`` for 1-D uint8 byte tensors."""
    import io as _io
    import numpy as _np
    from PIL import Image as _Im, ImageOps as _ImageOps
    raw = (bytes(input) if isinstance(input, (bytes, bytearray, memoryview))
           else _np.asarray(input.numpy() if hasattr(input, "numpy") else input, dtype=_np.uint8).tobytes())
    with _Im.open(_io.BytesIO(raw)) as img:
        if apply_exif_orientation:
            img = _ImageOps.exif_transpose(img)
        img = _convert_pil_mode(img, mode)
        return _pil_to_tensor(img)

def _to_tensor(pic):
    # torchvision.transforms.functional.to_tensor semantics:
    # PIL/uint8 ndarray -> CPU float CHW in [0,1].
    import numpy as _np
    if isinstance(pic, _jt.Var):
        from jittor._core.var import device_scope_like as _dsl
        with _dsl(pic, prefer_reference=True):
            t = pic.float32() / 255.0 if "uint8" in _jittor_dtype_name(pic.dtype) else pic.float32()
        return _frontend_tensor(t)
    arr = _np.asarray(pic)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.dtype == _np.uint8:
        arr = arr.astype(_np.float32) / 255.0
    else:
        arr = arr.astype(_np.float32)
    if arr.ndim == 3:
        arr = arr.transpose(2, 0, 1)
    return _frontend_tensor(_cpu_var(arr.copy()))


def _resolve_resize_hw(size, h, w, max_size=None):
    if isinstance(size, (list, tuple)):
        if len(size) == 1:
            size = int(size[0])
        else:
            return int(size[0]), int(size[1])
    size = int(size)
    if h <= w:
        nh, nw = size, int(size * w / h)
    else:
        nh, nw = int(size * h / w), size
    if max_size is not None and max(nh, nw) > max_size:
        ms = int(max_size)
        if nh >= nw:
            nh, nw = ms, int(ms * nw / nh)
        else:
            nh, nw = int(ms * nh / nw), ms
    return nh, nw


def _is_cpu_var(t):
    try:
        from jittor._runtime.dispatch import dispatch_context as _dc
        return _dc(t).backend == "cpu"
    except Exception:
        return not bool(getattr(t, "is_cuda", False))


def _resize(img, size, interpolation="bilinear", max_size=None, antialias=True, **k):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        nh, nw = _resolve_resize_hw(size, img.height, img.width, max_size=max_size)
        return img.resize((nw, nh), _pil_resample(interpolation))

    import numpy as _np
    from jittor._core.var import device_scope_like as _dsl

    t = img if isinstance(img, _jt.Var) else _cpu_var(_np.asarray(img))
    if t.ndim < 3:
        raise ValueError(f"Expected image tensor with ndim >= 3, got shape {tuple(t.shape)}")
    orig_shape = tuple(int(d) for d in t.shape)
    c, h, w = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    nh, nw = _resolve_resize_hw(size, h, w, max_size=max_size)
    if nh <= 0 or nw <= 0:
        raise ValueError(f"Target resize dimensions must be positive, got {(nh, nw)}")
    orig_dtype = _jittor_dtype_name(t.dtype)

    interp_raw = getattr(interpolation, "value", interpolation)
    if isinstance(interp_raw, int) and not isinstance(interp_raw, bool):
        int_map = {0: "nearest", 1: "lanczos", 2: "bilinear", 3: "bicubic", 4: "box"}
        if interp_raw not in int_map:
            raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")
        interp = int_map[interp_raw]
    else:
        interp = str(interp_raw).lower()
    mode_map = {
        "bilinear": "bilinear",
        "bicubic": "bicubic",
        "nearest": "nearest",
        "nearest_exact": "nearest-exact",
        "nearest-exact": "nearest-exact",
        "box": "area",
        "lanczos": "lanczos",
    }
    if interp not in mode_map:
        raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")
    mode = mode_map[interp]
    aa = True if antialias is None else bool(antialias)
    if (nh, nw) == (h, w):
        return _frontend_tensor(t)

    # Fast C Pillow path for CPU uint8 inference images/videos (L/RGB) for
    # antialiased bilinear/bicubic/lanczos and box/area (nearest & nearest-exact
    # stay on Jittor's exact integer-index implementation).
    tracks_grad = (not _jt.flags.no_grad) and bool(getattr(t, "requires_grad", False))
    if (
        _is_cpu_var(t)
        and not tracks_grad
        and orig_dtype == "uint8"
        and c in (1, 3)
        and (aa or mode == "area")
        and mode in ("bilinear", "bicubic", "area", "lanczos")
    ):
        arr = _np.ascontiguousarray(t.numpy())
        flat = arr.reshape((-1, c, h, w))
        resample = _pil_resample(interpolation)
        out_frames = _np.empty((flat.shape[0], c, nh, nw), dtype=_np.uint8)
        for i in range(flat.shape[0]):
            if c == 1:
                pil_im = _Im.fromarray(flat[i, 0], mode="L")
                res = pil_im.resize((nw, nh), resample)
                out_frames[i, 0] = _np.asarray(res, dtype=_np.uint8)
            else:
                pil_im = _Im.fromarray(_np.ascontiguousarray(flat[i].transpose(1, 2, 0)), mode="RGB")
                res = pil_im.resize((nw, nh), resample)
                out_frames[i] = _np.asarray(res, dtype=_np.uint8).transpose(2, 0, 1)
        out_arr = out_frames.reshape(orig_shape[:-2] + (nh, nw))
        return _frontend_tensor(_cpu_var(out_arr))

    from jittor._runtime.dispatch import dispatch_context as _dc
    t_backend = _dc(t).backend
    with _dsl(t, prefer_reference=True):
        if t.ndim == 3:
            x = t.unsqueeze(0)
        elif t.ndim == 4:
            x = t
        else:
            x = t.reshape((-1, c, h, w))

        if orig_dtype == "uint8" and not aa:
            xf = x.float32()
        elif orig_dtype == "uint8" and aa and mode in ("bilinear", "bicubic", "lanczos") and t_backend == "cpu":
            xf = x
        elif orig_dtype in ("float16", "bfloat16") and aa and mode in ("bilinear", "bicubic", "lanczos") and t_backend == "cpu":
            xf = x.float32()
        elif orig_dtype not in ("float16", "bfloat16", "float32", "float64"):
            xf = x.float32()
        else:
            xf = x

        if aa and mode in ("bilinear", "bicubic", "lanczos"):
            if t_backend in ("cpu", "cuda", "rocm"):
                from jittor.nn.functional.interpolation import _interpolate_antialiased
                y = _interpolate_antialiased(xf, (nh, nw), None, mode, False, None)
            elif mode in ("bilinear", "bicubic"):
                # ACL has no native antialiased kernel yet; keep device/autograd compatibility.
                y = _nn.interpolate(xf, size=(nh, nw), mode=mode, align_corners=False)
            else:
                raise NotImplementedError(f"antialias=True with mode={mode!r} is not implemented for {t_backend}")
        elif mode in ("bilinear", "bicubic"):
            y = _nn.interpolate(xf, size=(nh, nw), mode=mode, align_corners=False)
        else:
            y = _nn.interpolate(xf, size=(nh, nw), mode=mode)

        if orig_dtype == "uint8" and _jittor_dtype_name(y.dtype) != "uint8":
            y = y.round().clamp(0, 255).uint8()
        elif orig_dtype != _jittor_dtype_name(y.dtype):
            y = y.cast(orig_dtype)

        if t.ndim == 3:
            out = y.squeeze(0)
        elif t.ndim == 4:
            out = y
        else:
            out = y.reshape(orig_shape[:-2] + (nh, nw))
    return _frontend_tensor(out)


def _normalize(img, mean, std, inplace=False, **k):
    import numpy as _np
    from jittor._core.var import device_scope_like as _dsl

    t = img if isinstance(img, _jt.Var) else _cpu_var(_np.asarray(img))
    if t.ndim < 3:
        raise ValueError(f"Expected tensor to be a tensor image of size (..., C, H, W). Got {tuple(t.shape)}")
    c = int(t.shape[-3])
    orig_dtype = _jittor_dtype_name(t.dtype)
    work_dtype = orig_dtype if orig_dtype in ("float16", "bfloat16", "float32", "float64") else "float32"
    mean_arr = _np.asarray(mean, dtype=_np.float64).reshape(-1)
    std_arr = _np.asarray(std, dtype=_np.float64).reshape(-1)
    if mean_arr.size == 1:
        mean_arr = _np.repeat(mean_arr, c)
    if std_arr.size == 1:
        std_arr = _np.repeat(std_arr, c)
    if mean_arr.size != c or std_arr.size != c:
        raise ValueError(f"Normalize channel count mismatch: tensor has {c}, mean={mean_arr.size}, std={std_arr.size}")
    if _np.any(std_arr == 0) or not _np.all(_np.isfinite(std_arr)) or not _np.all(_np.isfinite(mean_arr)):
        raise ValueError("mean and std must be finite and std must be non-zero.")
    with _dsl(t, prefer_reference=True):
        np_dt = _np.float64 if work_dtype == "float64" else (_np.float16 if work_dtype == "float16" else _np.float32)
        m = _jt.array(mean_arr.astype(np_dt), dtype=work_dtype).reshape((c, 1, 1)).stop_grad()
        s = _jt.array(std_arr.astype(np_dt), dtype=work_dtype).reshape((c, 1, 1)).stop_grad()
        m_check = _np.asarray(m.float64().numpy() if work_dtype == "float64" else m.float32().numpy())
        s_check = _np.asarray(s.float64().numpy() if work_dtype == "float64" else s.float32().numpy())
        if not _np.all(_np.isfinite(m_check)):
            raise ValueError(f"mean evaluated to non-finite after conversion to {work_dtype}.")
        if _np.any(s_check == 0) or not _np.all(_np.isfinite(s_check)):
            raise ValueError(f"std evaluated to zero or non-finite after conversion to {work_dtype}.")
        if inplace and isinstance(img, _jt.Var) and orig_dtype == work_dtype:
            fe_img = _frontend_tensor(img)
            if hasattr(fe_img, "sub_") and hasattr(fe_img, "div_"):
                fe_img.sub_(m).div_(s)
                return fe_img
            if not _jt.flags.no_grad and getattr(img, "requires_grad", False):
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
            img.update((t - m) / s)
            return fe_img
        tf = t if orig_dtype == work_dtype else t.cast(work_dtype)
        out = (tf - m) / s
    return _frontend_tensor(out)

def _pad_symmetric_1d(x, pad_before, pad_after, dim):
    size = int(x.shape[dim])
    if size <= 0:
        raise ValueError(
            f"Expected non-empty spatial dimensions for symmetric padding, got {list(x.shape)}"
        )
    if pad_before < 0 or pad_after < 0:
        start = -pad_before if pad_before < 0 else 0
        stop = size + pad_after if pad_after < 0 else size
        if stop <= start or start >= size or stop <= 0:
            raise ValueError(
                f"Negative padding ({pad_before}, {pad_after}) leaves empty dimension for shape {list(x.shape)}"
            )
        idx = [slice(None)] * x.ndim
        idx[dim] = slice(start, stop)
        x = x[tuple(idx)]
        pad_before = max(0, pad_before)
        pad_after = max(0, pad_after)
    size = int(x.shape[dim])
    if size <= 0:
        raise ValueError(
            f"Expected non-empty spatial dimensions for symmetric padding, got {list(x.shape)}"
        )
    if pad_before == 0 and pad_after == 0:
        return x
    rev = _jt.flip(x, dim)
    blocks = (rev, x)

    parts_l = []
    rem = pad_before
    toggle = 0
    while rem > 0:
        block = blocks[toggle]
        step = min(rem, size)
        if step == size:
            parts_l.append(block)
        else:
            idx = [slice(None)] * x.ndim
            idx[dim] = slice(size - step, size)
            parts_l.append(block[tuple(idx)])
        rem -= step
        toggle ^= 1
    parts_l.reverse()

    parts_r = []
    rem = pad_after
    toggle = 0
    while rem > 0:
        block = blocks[toggle]
        step = min(rem, size)
        if step == size:
            parts_r.append(block)
        else:
            idx = [slice(None)] * x.ndim
            idx[dim] = slice(0, step)
            parts_r.append(block[tuple(idx)])
        rem -= step
        toggle ^= 1

    return _jt.concat(parts_l + [x] + parts_r, dim=dim)


def _pad(img, padding, fill=0, padding_mode="constant", **k):
    from PIL import Image as _Im, ImageOps as _ImageOps
    if isinstance(img, _Im.Image):
        if isinstance(padding, int):
            l = t = r = b = int(padding)
        elif len(padding) == 2:
            l = r = int(padding[0])
            t = b = int(padding[1])
        elif len(padding) == 4:
            l, t, r, b = (int(v) for v in padding)
        else:
            raise ValueError(f"Padding must be an int or a 2/4-element sequence, got {padding!r}")
        if padding_mode == "constant":
            if isinstance(fill, (list, tuple)):
                fill_val = tuple(int(v) for v in fill)
            else:
                bands = len(img.getbands())
                fill_val = (int(fill),) * bands if bands > 1 else int(fill)
            return _ImageOps.expand(img, border=(l, t, r, b), fill=fill_val)
        import numpy as _np
        arr = _np.asarray(img)
        pad_width = ((t, b), (l, r)) if arr.ndim == 2 else ((t, b), (l, r), (0, 0))
        np_mode = {"edge": "edge", "reflect": "reflect", "symmetric": "symmetric"}.get(padding_mode)
        if np_mode is None:
            raise ValueError(f"Unsupported PIL padding_mode: {padding_mode!r}")
        return _Im.fromarray(_np.pad(arr, pad_width, mode=np_mode), mode=img.mode)
    # padding: int or [l,t,r,b] (torchvision) ; jittor F.pad wants (l,r,t,b)
    pad_mode = "replicate" if padding_mode == "edge" else padding_mode
    if isinstance(padding, int):
        l = r = t = b = int(padding)
        pads = [l, r, t, b]
    elif len(padding) == 2:
        l = r = int(padding[0]); t = b = int(padding[1])
        pads = [l, r, t, b]
    elif len(padding) == 4:
        l, t, r, b = (int(v) for v in padding)
        pads = [l, r, t, b]
    else:
        pads = list(padding)
    if pad_mode == "constant":
        out = _nn.pad(img, pads, mode="constant", value=fill)
    elif pad_mode == "symmetric":
        if len(pads) != 4 or img.ndim < 2:
            raise ValueError(
                f"symmetric padding requires a 2D+ tensor and 1/2/4 padding elements, got ndim={img.ndim}, padding={padding!r}"
            )
        l, r, t, b = pads
        out = _pad_symmetric_1d(img, l, r, -1)
        out = _pad_symmetric_1d(out, t, b, -2)
        if out is img:
            out = img.clone()
    else:
        if len(pads) == 4 and img.ndim in (2, 3):
            added = 4 - img.ndim
            work = img
            for _ in range(added):
                work = work.unsqueeze(0)
            out = _nn.pad(work, pads, mode=pad_mode)
            for _ in range(added):
                out = out.squeeze(0)
        elif len(pads) == 4 and img.ndim > 4:
            lead = tuple(int(s) for s in img.shape[:-2])
            h, w = int(img.shape[-2]), int(img.shape[-1])
            work = img.reshape(-1, 1, h, w)
            out = _nn.pad(work, pads, mode=pad_mode)
            out = out.reshape(*lead, int(out.shape[-2]), int(out.shape[-1]))
        else:
            out = _nn.pad(img, pads, mode=pad_mode)
    return out if type(img) is _jt.Var else _frontend_tensor(out)

def _crop(img, top, left, height, width, **k):
    if not isinstance(img, _jt.Var):
        from PIL import Image
        if isinstance(img, Image.Image):
            return img.crop((left, top, left + width, top + height))
    return img[..., top:top + height, left:left + width]

def _resized_crop(img, top, left, height, width, size,
                  interpolation=InterpolationMode.BILINEAR, antialias=None):
    img = _crop(img, top, left, height, width)
    return _resize(img, size, interpolation=interpolation, antialias=antialias)

def _center_crop(img, output_size, **k):
    if isinstance(output_size, int):
        th = tw = int(output_size)
    elif len(output_size) == 1:
        th = tw = int(output_size[0])
    else:
        th, tw = int(output_size[0]), int(output_size[1])
    w, h = _get_image_size(img)
    if th > h or tw > w:
        pad_l = (tw - w) // 2 if tw > w else 0
        pad_r = (tw - w + 1) // 2 if tw > w else 0
        pad_t = (th - h) // 2 if th > h else 0
        pad_b = (th - h + 1) // 2 if th > h else 0
        img = _pad(img, [pad_l, pad_t, pad_r, pad_b], fill=0)
        w, h = _get_image_size(img)
    return _crop(img, int(round((h - th) / 2.0)), int(round((w - tw) / 2.0)), th, tw)

def _rgb_to_grayscale(img, num_output_channels=1):
    from PIL import Image as _Im
    if num_output_channels not in (1, 3):
        raise ValueError("num_output_channels must be 1 or 3")
    if isinstance(img, _Im.Image):
        gray_pil = img.convert("L")
        return gray_pil if num_output_channels == 1 else gray_pil.convert("RGB")
    if img.ndim < 3:
        raise TypeError("image tensor must have at least 3 dimensions")
    channels = img.shape[-3]
    if channels == 1:
        gray = img.clone()
    elif channels >= 3:
        gray = (img[..., 0:1, :, :].float32() * 0.2989
                + img[..., 1:2, :, :].float32() * 0.587
                + img[..., 2:3, :, :].float32() * 0.114).cast(img.dtype)
    else:
        raise ValueError("image tensor must have 1, 3, or 4 channels")
    out = _jt.concat([gray, gray, gray], dim=-3) if num_output_channels == 3 else gray
    return out if type(img) is _jt.Var else _frontend_tensor(out)

def _grayscale_to_rgb(img):
    from PIL import Image as _Im
    if isinstance(img, _Im.Image):
        return img.convert("RGB")
    if img.ndim < 3:
        raise TypeError("image tensor must have at least 3 dimensions")
    if img.shape[-3] >= 3:
        return img
    return _rgb_to_grayscale(img, num_output_channels=3)

import jittor.nn as _nn

# ---- real class-based transforms (torchvision.transforms.{Compose,Normalize,
# Resize,ToTensor,ToPILImage,...}) ----
# The meta-path stub used to fabricate these as no-op dummy classes (a Compose
# instance was not callable -> TypeError). TRELLIS.2's DinoV3FeatureExtractor
# does `Compose([Normalize(mean,std)])(tensor)`, and rembg.BiRefNet uses
# Resize/ToTensor/Normalize/ToPILImage. Implement them on jittor Vars / PIL so
# the default image pipeline runs under `import jittor as torch` (no adapter).
def _pil_resample(interp):
    # map torchvision InterpolationMode / PIL Resampling int / string -> PIL.Image.Resampling
    from PIL import Image as _Im
    raw = getattr(interp, "value", interp)
    if isinstance(raw, int) and not isinstance(raw, bool):
        int_map = {
            0: _Im.Resampling.NEAREST,
            1: _Im.Resampling.LANCZOS,
            2: _Im.Resampling.BILINEAR,
            3: _Im.Resampling.BICUBIC,
            4: _Im.Resampling.BOX,
            5: _Im.Resampling.HAMMING,
        }
        if raw in int_map:
            return int_map[raw]
    s = str(raw).lower() if raw is not None else "bilinear"
    pil_map = {
        "bilinear": _Im.Resampling.BILINEAR,
        "bicubic": _Im.Resampling.BICUBIC,
        "nearest": _Im.Resampling.NEAREST,
        "nearest_exact": _Im.Resampling.NEAREST,
        "nearest-exact": _Im.Resampling.NEAREST,
        "lanczos": _Im.Resampling.LANCZOS,
        "box": _Im.Resampling.BOX,
        "hamming": _Im.Resampling.HAMMING,
    }
    if s not in pil_map:
        raise ValueError(f"Unsupported interpolation mode: {interp!r}")
    return pil_map[s]


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x

    def __repr__(self):
        return "Compose(" + ", ".join(repr(t) for t in self.transforms) + ")"


class Normalize(_nn.Module):
    def __init__(self, mean, std, inplace=False):
        super().__init__()
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def execute(self, tensor):
        return _normalize(tensor, self.mean, self.std, inplace=self.inplace)

    forward = execute

    def __repr__(self):
        return f"Normalize(mean={self.mean}, std={self.std})"


def _require_video(clip):
    if not isinstance(clip, _jt.Var):
        raise TypeError("video input must be a tensor")
    if clip.ndim != 4:
        raise ValueError("expected a video with shape (C, T, H, W)")


def _normalize_video(clip, mean, std, inplace=False):
    _require_video(clip)
    import torch
    from jittor._core.var import device_scope_like

    with device_scope_like(clip, prefer_reference=True):
        # Video channels are the first axis, unlike the image batch layout.
        offset = torch.as_tensor(mean, dtype=clip.dtype, device=clip.device)
        scale = torch.as_tensor(std, dtype=clip.dtype, device=clip.device)
        if offset.ndim != 1 or scale.ndim != 1:
            raise ValueError("expected channel statistics to be vectors")
        channels = clip.shape[0]
        if offset.numel() not in (1, channels) or scale.numel() not in (1, channels):
            raise RuntimeError("video channel count and statistics do not match")
        result = clip if inplace else clip.clone()
        result.sub_(offset.reshape(-1, 1, 1, 1))
        result.div_(scale.reshape(-1, 1, 1, 1))
        return result


def _center_crop_video(clip, crop_size):
    _require_video(clip)
    rows, cols = crop_size
    height, width = clip.shape[-2:]
    if rows > height or cols > width:
        raise ValueError("requested video crop exceeds the frame size")
    return _center_crop(clip, (rows, cols))


class NormalizeVideo:
    def __init__(self, mean, std, inplace=False):
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def __call__(self, clip):
        return _normalize_video(clip, self.mean, self.std, self.inplace)


class CenterCropVideo:
    def __init__(self, crop_size):
        import numbers

        if isinstance(crop_size, numbers.Number):
            crop_size = (int(crop_size),) * 2
        self.crop_size = crop_size

    def __call__(self, clip):
        return _center_crop_video(clip, self.crop_size)


class ConvertImageDtype(_nn.Module):
    """torchvision.transforms.ConvertImageDtype with exact integer/float scaling."""

    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    @staticmethod
    def _resolve_dtype_str(dt):
        if isinstance(dt, str):
            s = dt.replace("torch.", "")
        else:
            s = str(getattr(dt, "name", dt)).replace("torch.", "")
        aliases = {"float": "float32", "double": "float64", "half": "float16", "long": "int64"}
        return aliases.get(s, s)

    def execute(self, image):
        t = image if isinstance(image, _jt.Var) else _jt.array(image)
        src = _jittor_dtype_name(t.dtype)
        dst = self._resolve_dtype_str(self.dtype)
        if src == dst:
            return _frontend_tensor(t)
        float_dtypes = ("float16", "bfloat16", "float32", "float64")
        int_max = {"uint8": 255.0, "int8": 127.0, "int16": 32767.0, "int32": 2147483647.0}
        if src in int_max and dst in float_dtypes:
            return _frontend_tensor((t.float32() / int_max[src]).cast(dst))
        if src in float_dtypes and dst in int_max:
            hi = int_max[dst]
            lo = 0.0 if dst == "uint8" else -hi - 1.0
            return _frontend_tensor(_jt.clamp((t.float32() * hi).floor(), lo, hi).cast(dst))
        return _frontend_tensor(t.cast(dst))

    forward = execute

    def __repr__(self):
        return f"ConvertImageDtype(dtype={self.dtype})"


class RandomHorizontalFlip(_nn.Module):
    """torchvision.transforms.RandomHorizontalFlip for PIL images and tensors."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = float(p)

    def execute(self, img):
        import random
        if random.random() >= self.p:
            return img
        from PIL import Image as _Im
        if isinstance(img, _Im.Image):
            return img.transpose(_Im.Transpose.FLIP_LEFT_RIGHT)
        t = img if isinstance(img, _jt.Var) else _jt.array(img)
        return _frontend_tensor(_hflip(t))

    forward = execute

    def __repr__(self):
        return f"RandomHorizontalFlip(p={self.p})"


class RandomVerticalFlip(_nn.Module):
    """torchvision.transforms.RandomVerticalFlip for PIL images and tensors."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = float(p)

    def execute(self, img):
        import random
        if random.random() >= self.p:
            return img
        return _vflip(img)

    forward = execute

    def __repr__(self):
        return f"RandomVerticalFlip(p={self.p})"


class RandomApply(_nn.Module):
    """torchvision.transforms.RandomApply applying a list of transforms with probability p."""

    def __init__(self, transforms, p=0.5):
        super().__init__()
        self.transforms = list(transforms)
        self.p = float(p)

    def execute(self, img):
        import random
        if random.random() >= self.p:
            return img
        for t in self.transforms:
            img = t(img)
        return img

    forward = execute

    def __repr__(self):
        return f"RandomApply(p={self.p}, transforms={self.transforms})"


class RandomGrayscale(_nn.Module):
    """torchvision.transforms.RandomGrayscale for PIL images and tensors."""

    def __init__(self, p=0.1):
        super().__init__()
        self.p = float(p)

    def execute(self, img):
        import random
        if random.random() >= self.p:
            return img
        channels = _get_image_num_channels(img)
        return _rgb_to_grayscale(img, num_output_channels=3 if channels >= 3 else 1)

    forward = execute

    def __repr__(self):
        return f"RandomGrayscale(p={self.p})"


class ToTensor:
    def __call__(self, pic):
        return _to_tensor(pic)

    def __repr__(self):
        return "ToTensor()"


class Resize(_nn.Module):
    def __init__(self, size, interpolation=InterpolationMode.BILINEAR,
                 max_size=None, antialias=True, **kw):
        super().__init__()
        self.size = size
        self.interpolation = interpolation
        self.max_size = max_size
        self.antialias = antialias

    def execute(self, pic):
        return _resize(
            pic,
            self.size,
            interpolation=self.interpolation,
            max_size=self.max_size,
            antialias=self.antialias,
        )

    forward = execute

    def __repr__(self):
        return f"Resize(size={self.size}, interpolation={self.interpolation})"


class RandomResizedCrop(_nn.Module):
    """torchvision.transforms.RandomResizedCrop for PIL images and Vars."""

    def __init__(self, size, scale=(0.08, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0),
                 interpolation=InterpolationMode.BILINEAR, antialias=True, **kw):
        super().__init__()
        if isinstance(size, (list, tuple)) and len(size) == 1:
            size = int(size[0])
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)
        self.interpolation = interpolation
        self.antialias = antialias

    def _crop_box(self, h, w):
        import random
        area = h * w
        for _ in range(10):
            target = random.uniform(*self.scale) * area
            aspect = random.uniform(*self.ratio)
            cw = int(round((target * aspect) ** 0.5))
            ch = int(round((target / aspect) ** 0.5))
            if 0 < cw <= w and 0 < ch <= h:
                return random.randint(0, h - ch), random.randint(0, w - cw), ch, cw
        side = min(h, w)
        return (h - side) // 2, (w - side) // 2, side, side

    def execute(self, pic):
        from PIL import Image as _Im
        if isinstance(pic, _Im.Image):
            i, j, ch, cw = self._crop_box(pic.height, pic.width)
            cropped = pic.crop((j, i, j + cw, i + ch))
            return cropped.resize((self.size[1], self.size[0]), _pil_resample(self.interpolation))
        i, j, ch, cw = self._crop_box(pic.shape[-2], pic.shape[-1])
        return Resize(self.size, self.interpolation, antialias=self.antialias)(pic[..., i:i + ch, j:j + cw])

    forward = execute

    def __repr__(self):
        return f"RandomResizedCrop(size={self.size}, scale={self.scale}, ratio={self.ratio})"


class ToPILImage:
    def __init__(self, mode=None):
        self.mode = mode

    def __call__(self, pic):
        from PIL import Image as _Im
        import numpy as _np
        if isinstance(pic, _Im.Image):
            return pic
        t = pic.numpy() if isinstance(pic, _jt.Var) else _np.asarray(pic)
        t = _np.asarray(t, dtype=_np.float32)
        if t.ndim == 3 and t.shape[0] in (1, 3, 4):
            t = t.transpose(1, 2, 0)
        if t.ndim == 3 and t.shape[2] == 1:
            t = t[:, :, 0]
        if t.size and t.max() <= 1.0 + 1e-4 and t.min() >= -1e-4:
            t = t * 255.0
        t = _np.clip(t, 0, 255).astype(_np.uint8)
        return _Im.fromarray(t, mode=self.mode)

    def __repr__(self):
        return "ToPILImage()"


class Lambda:
    def __init__(self, lambd):
        self.lambd = lambd

    def __call__(self, x):
        return self.lambd(x)

    def __repr__(self):
        return "Lambda()"


class CenterCrop(_nn.Module):
    def __init__(self, size):
        super().__init__()
        if isinstance(size, (list, tuple)) and len(size) == 1:
            size = int(size[0])
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def execute(self, pic):
        from PIL import Image as _Im
        th, tw = self.size
        if isinstance(pic, _Im.Image):
            w, h = pic.width, pic.height
            l = int(round((w - tw) / 2.0)); t = int(round((h - th) / 2.0))
            return pic.crop((l, t, l + tw, t + th))
        x = pic if isinstance(pic, _jt.Var) else _jt.array(pic)
        h, w = x.shape[-2], x.shape[-1]
        t = int(round((h - th) / 2.0)); l = int(round((w - tw) / 2.0))
        return _frontend_tensor(x[..., t:t + th, l:l + tw])

    forward = execute

    def __repr__(self):
        return f"CenterCrop(size={self.size})"


class RandomCrop(_nn.Module):
    """torchvision.transforms.RandomCrop for PIL images and tensors."""

    def __init__(self, size, padding=None, pad_if_needed=False, fill=0, padding_mode="constant"):
        super().__init__()
        if isinstance(size, (list, tuple)) and len(size) == 1:
            size = int(size[0])
        self.size = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        self.padding = padding
        self.pad_if_needed = bool(pad_if_needed)
        self.fill = fill
        self.padding_mode = padding_mode

    @staticmethod
    def get_params(img, output_size):
        import random
        from PIL import Image as _Im
        if isinstance(img, _Im.Image):
            w, h = img.width, img.height
        else:
            h, w = int(img.shape[-2]), int(img.shape[-1])
        th, tw = output_size
        if h < th or w < tw:
            raise ValueError(f"Required crop size {(th, tw)} is larger than input image size {(h, w)}")
        i = 0 if h == th else random.randint(0, h - th)
        j = 0 if w == tw else random.randint(0, w - tw)
        return i, j, th, tw

    def execute(self, img):
        from PIL import Image as _Im, ImageOps as _ImageOps
        th, tw = self.size
        if isinstance(img, _Im.Image):
            if self.padding is not None:
                img = _ImageOps.expand(img, border=self.padding, fill=self.fill)
            if self.pad_if_needed:
                pad_w = max(0, tw - img.width)
                pad_h = max(0, th - img.height)
                if pad_w or pad_h:
                    img = _ImageOps.expand(img, border=(pad_w, pad_h, pad_w, pad_h), fill=self.fill)
            i, j, ch, cw = self.get_params(img, self.size)
            return img.crop((j, i, j + cw, i + ch))
        x = img if isinstance(img, _jt.Var) else _jt.array(img)
        if self.padding is not None:
            x = _pad(x, self.padding, fill=self.fill, padding_mode=self.padding_mode)
        if self.pad_if_needed:
            pad_h = max(0, th - int(x.shape[-2]))
            pad_w = max(0, tw - int(x.shape[-1]))
            if pad_w or pad_h:
                x = _pad(x, [pad_w, pad_h, pad_w, pad_h], fill=self.fill, padding_mode=self.padding_mode)
        i, j, ch, cw = self.get_params(x, self.size)
        return _frontend_tensor(x[..., i:i + ch, j:j + cw])

    forward = execute

    def __repr__(self):
        return f"RandomCrop(size={self.size}, padding={self.padding})"


class ColorJitter:
    """torchvision.transforms.ColorJitter on PIL images and jittor Vars.

    Scalar parameters expand to torchvision's random factor ranges; a tuple is
    sampled directly.  PIL images use ImageEnhance (hue as an HSV H-channel
    shift); tensors are adjusted in float RGB space with the torchvision YIQ
    hue rotation.
    """

    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(hue, "hue")

    @staticmethod
    def _check_input(value, name):
        if isinstance(value, bool):
            raise TypeError(f"{name} must be a number or a sequence of two numbers")
        if isinstance(value, (int, float)):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            if name == "hue":
                if value > 0.5:
                    raise ValueError("hue values must be in [-0.5, 0.5]")
                bounds = (-float(value), float(value))
            else:
                bounds = (max(0.0, 1.0 - float(value)), 1.0 + float(value))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            bounds = (float(value[0]), float(value[1]))
            if bounds[0] < 0 or bounds[1] < 0:
                raise ValueError(f"{name} values must be non-negative")
            if bounds[0] > bounds[1]:
                raise ValueError(f"{name} values must be in increasing order")
            if name == "hue" and (bounds[0] < -0.5 or bounds[1] > 0.5):
                raise ValueError("hue values must be in [-0.5, 0.5]")
        else:
            raise TypeError(f"{name} must be a number or a sequence of two numbers")
        center = 0.0 if name == "hue" else 1.0
        return None if bounds[0] == bounds[1] == center else bounds

    def __call__(self, img):
        import random
        import numpy as _np
        from PIL import Image as _Im

        operations = []
        for name in ("brightness", "contrast", "saturation", "hue"):
            bounds = getattr(self, name)
            if bounds is not None:
                operations.append((name, random.uniform(*bounds)))
        random.shuffle(operations)
        if not operations:
            return img  # identity, as in torchvision
        if isinstance(img, _Im.Image):
            from PIL import ImageEnhance
            for name, factor in operations:
                if name == "brightness":
                    img = ImageEnhance.Brightness(img).enhance(factor)
                elif name == "contrast":
                    img = ImageEnhance.Contrast(img).enhance(factor)
                elif name == "saturation":
                    img = ImageEnhance.Color(img).enhance(factor)
                else:
                    mode = img.mode
                    bands = list(img.convert("HSV").split())
                    shift = int(round(factor * 255))
                    bands[0] = bands[0].point(lambda pixel: (pixel + shift) % 256)
                    img = _Im.merge("HSV", bands).convert(mode)
            return img
        t = img if isinstance(img, _jt.Var) else _jt.array(_np.asarray(img))
        t = t.float32()
        squeezed = []
        while t.ndim < 4:
            t = t.unsqueeze(0)
            squeezed.append(0)
        for name, factor in operations:
            if name == "brightness":
                t = t * float(factor)
            elif name == "contrast":
                mean = t.mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)
                t = (t - mean) * float(factor) + mean
            elif name == "saturation":
                gray = t.mean(dim=1, keepdim=True)
                t = gray + (t - gray) * float(factor)
            else:
                t = self._adjust_hue(t, float(factor))
        for _ in squeezed:
            t = t.squeeze(0)
        return t

    @staticmethod
    def _adjust_hue(t, factor):
        import math
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        i = 0.596 * r - 0.274 * g - 0.322 * b
        q = 0.211 * r - 0.523 * g + 0.312 * b
        angle = factor * 2.0 * math.pi
        cosine, sine = math.cos(angle), math.sin(angle)
        i_rot = i * cosine - q * sine
        q_rot = i * sine + q * cosine
        r_new = y + 0.956 * i_rot + 0.621 * q_rot
        g_new = y - 0.272 * i_rot - 0.647 * q_rot
        b_new = y - 1.106 * i_rot + 1.703 * q_rot
        return _jt.stack([r_new, g_new, b_new], dim=1)

    def __repr__(self):
        return (f"ColorJitter(brightness={self.brightness}, "
                f"contrast={self.contrast}, saturation={self.saturation}, "
                f"hue={self.hue})")


def _make_grid(tensor, nrow=8, padding=2, normalize=False, value_range=None,
               scale_each=False, pad_value=0, **kw):
    if value_range is None and "range" in kw:
        value_range = kw["range"]
    return _jt.make_grid(tensor, nrow=nrow, padding=padding,
                         normalize=normalize, range=value_range,
                         scale_each=scale_each, pad_value=pad_value)


def _save_image(tensor, fp, format=None, **kwargs):
    grid = _make_grid(tensor, **kwargs)
    _jt.save_image(grid, fp, format=format)


def _model_features(model):
    return getattr(model, "features", model)


def _drop_classifier_kwargs(kwargs):
    kwargs = dict(kwargs)
    kwargs.pop("weights", None)
    kwargs.pop("progress", None)
    kwargs.pop("init_weights", None)
    return kwargs


def _vgg16(pretrained=False, weights=None, progress=True, **kwargs):
    from jittor.models import vgg16
    return vgg16(pretrained=bool(weights is not None or pretrained),
                 **_drop_classifier_kwargs(kwargs))


def _alexnet(pretrained=False, weights=None, progress=True, **kwargs):
    from jittor.models import alexnet
    return alexnet(pretrained=bool(weights is not None or pretrained),
                   **_drop_classifier_kwargs(kwargs))


def _squeezenet1_1(pretrained=False, weights=None, progress=True, **kwargs):
    from jittor.models import squeezenet1_1
    return squeezenet1_1(pretrained=bool(weights is not None or pretrained),
                         **_drop_classifier_kwargs(kwargs))


def _resnet50(pretrained=False, weights=None, progress=True, **kwargs):
    from jittor.models import resnet50
    return resnet50(pretrained=bool(weights is not None or pretrained),
                    **_drop_classifier_kwargs(kwargs))


class _WeightEnum(metaclass=_IRMMeta):
    DEFAULT = "default"
    IMAGENET1K_V1 = "imagenet1k_v1"


def _box_convert(boxes, in_fmt="xyxy", out_fmt="xyxy"):
    """torchvision.ops.box_convert on jittor Vars."""
    import numpy as _np
    t = boxes if isinstance(boxes, _jt.Var) else _jt.array(_np.asarray(boxes, dtype=_np.float32))
    if t.ndim == 1:
        t = t.unsqueeze(0)
    t = t.float32()
    a, b, c, d = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    src, dst = str(in_fmt).lower(), str(out_fmt).lower()
    if src == "xyxy":
        x1, y1, x2, y2 = a, b, c, d
    elif src == "xywh":
        x1, y1, x2, y2 = a, b, a + c, b + d
    elif src == "cxcywh":
        x1, y1, x2, y2 = a - c / 2, b - d / 2, a + c / 2, b + d / 2
    else:
        raise ValueError(f"Unsupported box format: {in_fmt}")
    if dst == "xyxy":
        return _jt.stack([x1, y1, x2, y2], dim=1)
    if dst == "xywh":
        return _jt.stack([x1, y1, x2 - x1, y2 - y1], dim=1)
    if dst == "cxcywh":
        return _jt.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=1)
    raise ValueError(f"Unsupported box format: {out_fmt}")


def _draw_bounding_boxes(image, boxes, labels=None, colors=None, fill=False,
                         width=1, font=None, font_size=None):
    """torchvision.utils.draw_bounding_boxes on a uint8 CHW tensor."""
    import numpy as _np
    from PIL import Image as _Im, ImageDraw as _ImageDraw
    arr = image.numpy() if isinstance(image, _jt.Var) else _np.asarray(image)
    if arr.ndim == 2:
        arr = _np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = _np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = _np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    if arr.dtype != _np.uint8:
        arr = _np.clip(arr, 0, 255).astype(_np.uint8)
    pil = _Im.fromarray(arr)
    draw = _ImageDraw.Draw(pil)
    b = boxes.numpy() if isinstance(boxes, _jt.Var) else _np.asarray(boxes)
    color_list = list(colors) if isinstance(colors, (list, tuple)) else None
    for index, box in enumerate(_np.asarray(b)):
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        color = color_list[index % len(color_list)] if color_list else (colors or "red")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=int(width),
                       fill=color if fill else None)
        if labels is not None and index < len(labels):
            draw.text((x1 + 2, y1 + 2), str(labels[index]), fill=color)
    out = _np.transpose(_np.asarray(pil), (2, 0, 1)).astype(_np.uint8)
    return _frontend_tensor(_jt.array(out))


def _roi_align(*args, **kwargs):
    from jittor.compat.torch.vision import roi_align

    return roi_align(*args, **kwargs)


def _nms(*args, **kwargs):
    from jittor.compat.torch.vision import nms

    return nms(*args, **kwargs)


def _batched_nms(*args, **kwargs):
    from jittor.compat.torch.vision import batched_nms

    return batched_nms(*args, **kwargs)


class _OpsModule(types.ModuleType):
    __path__ = []   # package marker so torchvision.<ns>.<sub> imports descend
    box_convert = staticmethod(_box_convert)
    roi_align = staticmethod(_roi_align)
    nms = staticmethod(_nms)
    batched_nms = staticmethod(_batched_nms)


class _ModelsModule(types.ModuleType):
    __path__ = []   # package marker so torchvision.<ns>.<sub> imports descend
    VGG16_Weights = type("VGG16_Weights", (_WeightEnum,), {})
    AlexNet_Weights = type("AlexNet_Weights", (_WeightEnum,), {})
    SqueezeNet1_1_Weights = type("SqueezeNet1_1_Weights", (_WeightEnum,), {})
    ResNet50_Weights = type("ResNet50_Weights", (_WeightEnum,), {})
    vgg16 = staticmethod(_vgg16)
    alexnet = staticmethod(_alexnet)
    squeezenet1_1 = staticmethod(_squeezenet1_1)
    resnet50 = staticmethod(_resnet50)


class _UtilsModule(types.ModuleType):
    __path__ = []   # package marker so torchvision.<ns>.<sub> imports descend
    make_grid = staticmethod(_make_grid)
    save_image = staticmethod(_save_image)
    draw_bounding_boxes = staticmethod(_draw_bounding_boxes)


_CONCRETE = {"InterpolationMode": InterpolationMode, "ImageReadMode": ImageReadMode,
             "decode_image": _decode_image, "read_image": _read_image,
             "encode_jpeg": (lambda *a, **k: None), "decode_jpeg": _decode_image,
             "vflip": _vflip, "hflip": _hflip, "rot90": _rot90, "rotate": _rotate,
             "get_image_size": _get_image_size, "get_dimensions": _get_dimensions,
             "get_image_num_channels": _get_image_num_channels,
             "pil_to_tensor": _pil_to_tensor, "to_tensor": _to_tensor,
             "resize": _resize, "normalize": _normalize, "pad": _pad, "crop": _crop,
             "resized_crop": _resized_crop,
             "center_crop": _center_crop, "rgb_to_grayscale": _rgb_to_grayscale,
             "grayscale_to_rgb": _grayscale_to_rgb,
             "make_grid": _make_grid, "save_image": _save_image,
             "draw_bounding_boxes": _draw_bounding_boxes,
             # real class-based transforms (torchvision.transforms.*)
             "Compose": Compose, "Normalize": Normalize, "ToTensor": ToTensor,
             "Resize": Resize, "ToPILImage": ToPILImage, "Lambda": Lambda,
             "CenterCrop": CenterCrop, "RandomCrop": RandomCrop, "ColorJitter": ColorJitter,
             "RandomResizedCrop": RandomResizedCrop,
             "ConvertImageDtype": ConvertImageDtype,
             "RandomHorizontalFlip": RandomHorizontalFlip,
             "RandomVerticalFlip": RandomVerticalFlip,
             "RandomApply": RandomApply,
             "RandomGrayscale": RandomGrayscale}


class _AnyModule(types.ModuleType):
    __path__ = []   # makes it a package so submodule imports descend
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name in _CONCRETE:
            return _CONCRETE[name]
        if name == "models":
            return _models
        if name == "utils":
            return _utils
        if self.__name__ == "torchvision.transforms" and name in ("_transforms_video", "_functional_video"):
            return _module_for_name(self.__name__ + "." + name)
        if name in ("functional", "v2", "transforms", "F"):   # real submodules
            return _module_for_name(getattr(self, "__name__", "torchvision") + "." + name)
        return type(name, (), {"__init__": lambda self, *a, **k: None})


@functools.lru_cache(maxsize=None)
def _module_for_name(name):
    if name == "torchvision.models":
        return _models
    if name == "torchvision.utils":
        return _utils
    if name == "torchvision.ops":
        return _ops
    module = _AnyModule(name)
    if name == "torchvision.transforms._transforms_video":
        module.NormalizeVideo = NormalizeVideo
        module.CenterCropVideo = CenterCropVideo
    elif name == "torchvision.transforms._functional_video":
        module.normalize = _normalize_video
        module.center_crop = _center_crop_video
    elif name == "torchvision.ops.misc":
        module.FrozenBatchNorm2d = FrozenBatchNorm2d
    return module


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torchvision" or fullname.startswith("torchvision."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        return _module_for_name(spec.name)
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, _Finder())
_models = _ModelsModule("torchvision.models")
_utils = _UtilsModule("torchvision.utils")
_ops = _OpsModule("torchvision.ops")
# Pre-register the child so importlib cannot replace the callable on its parent.
from jittor.compat.torch.vision import deform_conv2d, DeformConv2d, FrozenBatchNorm2d
_deform = types.ModuleType("torchvision.ops.deform_conv2d")
_ops.deform_conv2d = _deform.deform_conv2d = deform_conv2d
_ops.DeformConv2d = _deform.DeformConv2d = DeformConv2d
_ops.FrozenBatchNorm2d = FrozenBatchNorm2d
sys.modules.setdefault("torchvision.ops.deform_conv2d", _deform)
models = _models
utils = _utils
transforms = _module_for_name("torchvision.transforms")
sys.modules.setdefault("torchvision.models", _models)
sys.modules.setdefault("torchvision.utils", _utils)
sys.modules.setdefault("torchvision.ops", _ops)
sys.modules.setdefault("torchvision.transforms", transforms)
sys.modules.setdefault("torchvision.transforms.functional",
                       _module_for_name("torchvision.transforms.functional"))


def __getattr__(name):
    if name in _CONCRETE:
        return _CONCRETE[name]
    if name == "models":
        return _models
    if name == "utils":
        return _utils
    if name == "ops":
        return _ops
    if name in ("transforms", "functional", "v2", "F"):
        return _module_for_name("torchvision." + name)
    raise AttributeError(name)
