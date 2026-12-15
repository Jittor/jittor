"""cuDNN Frontend 2-D convolution epilogue fusion for CUDA inference.

Fuses ``conv2d(x, w) * scale + bias + residual -> act`` (eval BatchNorm, bias,
residual skip-add, and ReLU/SiLU/GELU/Sigmoid) into one cuDNN Tensor Core
kernel with FP32 epilogue accumulation, eliminating intermediate activation
DRAM reads and writes on ResNet, YOLO, UNet, and CNN-backbone models.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import threading

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import register_kernel

from .cudnn_attention_cuda import _frontend_include, _include_dirs

_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cudnn_conv_epilogue.cc")
_DESCRIPTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                           "libraries", "cudnn", "include", "cudnn_descriptor.h")

_DTYPES = {"float16": 0, "bfloat16": 1, "float32": 2}
_ACTS = {"": 0, "relu": 1, "silu": 2, "gelu_tanh": 3, "sigmoid": 4}
_FLAG_X_NCHW = 1
_FLAG_W_OIHW = 2
_FLAG_HAS_SCALE = 4
_FLAG_HAS_BIAS = 8
_FLAG_HAS_RESIDUAL = 16
_FLAG_PARAM_FP32 = 32
_FLAG_BENCHMARK = 64

_lock = threading.Lock()
_state = {}
_supported_shapes = {}
_HEADER_TEXT = [None]
_INFERENCE_CODE = getattr(jt.core, "_cuda_inference_code", None)

_HEADER_TMPL = """
#include "{descriptor}"
extern "C" {{
const char* jt_cudnn_conv_epilogue_last_error();
int64_t jt_cudnn_conv_epilogue_workspace(
    cudnnHandle_t, int, int, int,
    int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t);
int jt_cudnn_conv_epilogue_forward(
    cudnnHandle_t, int, int, int,
    int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t,
    void*, void*, void*, void*, void*, void*, void*, size_t);
}}
"""


def _build(frontend):
    from jittor.build import compiler
    compiler.preload_cuda_library("nvrtc", required=True)
    includes = _include_dirs(frontend)
    with open(_SOURCE, "rb") as source:
        digest = hashlib.sha1(source.read())
    digest.update("\0".join(includes).encode())
    target = os.path.join(jt.flags.cache_path, "cudnn_conv_ep_%s.so" % digest.hexdigest()[:16])
    if not os.path.exists(target):
        partial = "%s.%d.tmp" % (target, os.getpid())
        command = [compiler.cc_path, "-std=c++17", "-O2", "-shared", "-fPIC",
                   *("-I" + d for d in includes), _SOURCE, "-o", partial]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError("building cuDNN conv epilogue failed:\n%s\n%s"
                               % (" ".join(command), done.stderr[-4000:]))
        os.replace(partial, target)
    return ctypes.CDLL(target, mode=ctypes.RTLD_GLOBAL)


def _library():
    if "library" in _state:
        return _state["library"]
    with _lock:
        if "library" not in _state:
            frontend = _frontend_include()
            if frontend is None:
                _state["library"] = None
            else:
                from jittor._runtime.backend_libraries import get_library_ops
                if get_library_ops("cudnn") is None:
                    _state["library"] = None
                else:
                    try:
                        _state["library"] = _build(frontend)
                    except Exception:
                        _state["library"] = None
        return _state["library"]


def _supported(dtype_id, act_id, flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw):
    key = (dtype_id, act_id, flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw,
           int(jt.flags.device_id))
    ans = _supported_shapes.get(key)
    if ans is not None:
        return ans
    lib = _library()
    if lib is None:
        return False
    fn = lib.jt_cudnn_conv_epilogue_supported_host
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_int64] * 13
    fn.restype = ctypes.c_int
    ans = bool(fn(dtype_id, act_id, flags, n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw))
    _supported_shapes[key] = ans
    return ans


@functools.lru_cache(maxsize=256)
def _forward_source(dtype_id, act_id, flags, sh, sw, ph, pw, dh, dw):
    idx = 2
    scale_ptr = "nullptr"
    if flags & _FLAG_HAS_SCALE:
        scale_ptr = f"in{idx}_p"
        idx += 1
    bias_ptr = "nullptr"
    if flags & _FLAG_HAS_BIAS:
        bias_ptr = f"in{idx}_p"
        idx += 1
    res_ptr = "nullptr"
    if flags & _FLAG_HAS_RESIDUAL:
        res_ptr = f"in{idx}_p"
        idx += 1
    # Input is NHWC (n, h, w, cin) and filter is OHWI (cout, kh, kw, cin).
    # Reading dims from in0->shape / in1->shape lets one compiled op serve all shapes.
    dims = (f"in0->shape[0], in0->shape[3], in0->shape[1], in0->shape[2], "
            f"in1->shape[0], in1->shape[1], in1->shape[2], "
            f"{sh}, {sw}, {ph}, {pw}, {dh}, {dw}")
    return f"""
        cudnnHandle_t handle = jittor::cudnn_bind_stream();
        int64_t size = jt_cudnn_conv_epilogue_workspace(
            handle, {dtype_id}, {act_id}, {flags}, {dims});
        if (size < 0) LOGf << "cuDNN conv epilogue:" << jt_cudnn_conv_epilogue_last_error();
        jittor::CudnnWorkspace workspace(size);
        if (jt_cudnn_conv_epilogue_forward(
                handle, {dtype_id}, {act_id}, {flags}, {dims},
                in0_p, in1_p, {scale_ptr}, {bias_ptr}, {res_ptr}, out0_p,
                workspace.ptr, workspace.size))
            LOGf << "cuDNN conv epilogue:" << jt_cudnn_conv_epilogue_last_error();
    """


def try_conv2d_epilogue(x, filter_, *, x_nchw, w_oihw, stride, padding, dilation,
                        scale=None, bias=None, residual=None, act=""):
    """Run fused ``conv2d -> scale -> bias -> residual -> act`` via cuDNN Frontend.

    Returns ``(channels_last_view(y_storage), y_storage)`` or ``None`` if the
    fusion is unsupported on this runtime/shape.
    """
    if not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.amp_reg:
        return None
    if jt.core.backend_deterministic_algorithms_enabled():
        return None
    if w_oihw:
        return None
    dtype_name = _jittor_dtype_name(x.dtype)
    dtype_id = _DTYPES.get(dtype_name)
    act_id = _ACTS.get(act)
    if dtype_id is None or act_id is None or dtype_name not in ("float16", "bfloat16"):
        return None
    if _jittor_dtype_name(filter_.dtype) != dtype_name:
        return None
    if not x._storage_is_contiguous() or not filter_._storage_is_contiguous():
        return None

    if x_nchw:
        n, cin, h, w = (int(v) for v in x.shape)
    else:
        n, h, w, cin = (int(v) for v in x.shape)
    cout, kh, kw, w_cin = (int(v) for v in filter_.shape)
    if w_cin != cin:
        return None

    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    oh = (h + 2 * ph - kh * dh + dh - 1) // sh + 1
    ow = (w + 2 * pw - kw * dw + dw - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        return None
    if (not x_nchw and kh == 3 and kw == 3 and sh == 1 and sw == 1
            and dh == 1 and dw == 1 and oh >= 32 and ow >= 32
            and cin >= 256 and cout >= 256 and (cin & 7) == 0 and (cout & 7) == 0):
        from .winograd_conv2d_cuda import try_winograd_f43_conv2d
        wino = try_winograd_f43_conv2d(
            x, filter_,
            x_nchw=False, w_oihw=False,
            stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw),
            scale=scale, bias=bias, residual=residual, act=act,
        )
        if wino is not None:
            return wino
    # Small spatial output with a deep reduction (e.g. 16x16x2816 -> 512 3x3)
    # needs Split-K across the reduction axis to saturate GPU SMs; cuDNN
    # Frontend's fused pointwise epilogue disables Split-K engines, costing
    # 2.5-3x more than unfused cuDNN conv + tiny pointwise epilogue.
    if kh * kw > 1 and n * oh * ow <= 1024 and cin * kh * kw >= 4096:
        return None

    has_epilogue = (scale is not None or bias is not None or residual is not None or act != "")
    if not has_epilogue:
        return None
    # For single-sample (N=1) compact CNN activations (e.g. ResNet-50 batch=1,
    # <=2M output elements) intermediates stay L2-resident and legacy cuDNN conv
    # + fused Jittor epilogue runs ~1.6x faster than cuDNN Frontend graph plans.
    if n < 2 and n * oh * ow * cout <= 2_000_000:
        return None
    if x_nchw:
        # Stem / channel-expanding convs (e.g. cin=3 -> cout=64) have a tiny
        # NCHW input compared to their NHWC output; converting x to NHWC avoids
        # cuDNN Frontend's mixed-layout epilogue bug and replaces cuDNN's own
        # internal NCHW->NHWC input reorder while fusing BN+Act.
        if n * cin * h * w > n * oh * ow * cout:
            return None
        x = jt.contiguous(x.transpose(0, 2, 3, 1))
        x_nchw = False

    flags = 0
    inputs = [x, filter_]

    param_dtypes = set()
    if scale is not None:
        if not isinstance(scale, jt.Var) or tuple(scale.shape) != (cout,):
            return None
        scale = scale.contiguous()
        param_dtypes.add(_jittor_dtype_name(scale.dtype))
        flags |= _FLAG_HAS_SCALE
        inputs.append(scale)
    if bias is not None:
        if not isinstance(bias, jt.Var) or tuple(bias.shape) != (cout,):
            return None
        bias = bias.contiguous()
        param_dtypes.add(_jittor_dtype_name(bias.dtype))
        flags |= _FLAG_HAS_BIAS
        inputs.append(bias)
    if param_dtypes:
        if len(param_dtypes) > 1:
            return None
        pdt = next(iter(param_dtypes))
        if pdt == "float32":
            flags |= _FLAG_PARAM_FP32
        elif pdt != dtype_name:
            return None

    if residual is not None:
        if (not isinstance(residual, jt.Var)
                or _jittor_dtype_name(residual.dtype) != dtype_name
                or tuple(residual.shape) != (n, oh, ow, cout)
                or not residual._storage_is_contiguous()):
            return None
        flags |= _FLAG_HAS_RESIDUAL
        inputs.append(residual)

    if not _supported(dtype_id, act_id, flags, n, cin, h, w, cout, kh, kw,
                      sh, sw, ph, pw, dh, dw):
        return None

    from jittor._runtime.backend_libraries import get_library
    cudnn_lib = get_library("cudnn")
    bench_flag = (
        cudnn_lib.get_benchmark()
        if cudnn_lib is not None and hasattr(cudnn_lib, "get_benchmark")
        else -1
    )
    macs = n * oh * ow * cout * cin * kh * kw
    if (
        bench_flag > 0
        or (
            bench_flag < 0
            and (
                macs >= 50_000_000_000
                or (jt.flags.keep_graph == 2 and macs >= 1_000_000_000)
            )
        )
    ):
        flags |= _FLAG_BENCHMARK

    if _HEADER_TEXT[0] is None:
        _HEADER_TEXT[0] = _HEADER_TMPL.format(descriptor=_DESCRIPTOR)

    src = _forward_source(dtype_id, act_id, flags, sh, sw, ph, pw, dh, dw)
    if _INFERENCE_CODE is not None and jt.flags.no_grad:
        y_storage = _INFERENCE_CODE((n, oh, ow, cout), x.dtype, inputs, src, _HEADER_TEXT[0])
    else:
        y_storage = jt.code((n, oh, ow, cout), x.dtype, inputs,
                            cuda_header=_HEADER_TEXT[0], cuda_src=src)
    from jittor.nn.functional._layout import channels_last_view
    return channels_last_view(y_storage), y_storage


register_kernel("conv2d.epilogue", "cuda", try_conv2d_epilogue)
