"""cuDNN's fused attention as the CUDA ``nn.fused_attention`` kernel.

The math path of ``scaled_dot_product_attention`` builds the whole
``[..., Lq, Lk]`` score matrix and its softmax in device memory. At the SD1.5
UNet's 64x64 resolution that is 1 GiB per call and a fifth of the device time
of a UNet step, where PyTorch runs a fused kernel that never writes the scores
out. cuDNN 9 ships such a kernel -- forward and backward, float16 and
bfloat16, causal masks, additive biases -- behind its frontend graph API.

The frontend is header-only C++17, and Jittor's JIT compiles C++14, so the
graph code lives in ``cudnn_sdpa.cc``, built once into a small shared library
with a C interface; the ``jt.code`` operators below only call into it. It needs
the ``nvidia-cudnn-frontend`` wheel for its headers. Without it, or where
cuDNN answers that it cannot run a shape, this kernel declines and attention
takes the path it took before.
"""

import ctypes
import hashlib
import importlib.util
import math
import functools
import os
import subprocess
import threading
import weakref

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from jittor._runtime.dispatch import register_kernel

_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cudnn_sdpa.cc")
_DESCRIPTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                           "libraries", "cudnn", "include", "cudnn_descriptor.h")
_DTYPES = {"float16": 0, "bfloat16": 1}

_lock = threading.Lock()
_state = {}
_supported_shapes = {}


def _frontend_include():
    """The cudnn-frontend header directory, or None when it is not installed."""
    spec = importlib.util.find_spec("cudnn")
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        include = os.path.join(os.path.dirname(location), "include")
        if os.path.exists(os.path.join(include, "cudnn_frontend.h")):
            return include
    return None


def _include_dirs(frontend):
    from jittor.build import compiler
    dirs = [frontend]
    if compiler.cuda_wheel_stack is not None:
        # The CUDA 13 compiler components do not include the optional
        # cuDNN sibling. Match the headers to the loaded cuDNN wheel before
        # considering headers exposed by an external nvcc installation.
        dirs += compiler.cuda_wheel_stack.include_dirs("cudnn")
        dirs += compiler.cuda_wheel_stack.include_dirs()
    dirs += [compiler.cuda_include,
             os.path.join(compiler.cuda_include, "..", "targets", "x86_64-linux", "include")]
    return list(dict.fromkeys(d for d in dirs if d and os.path.isdir(d)))


def _build(frontend):
    """Compile ``cudnn_sdpa.cc`` into the cache once, and load it globally."""
    from jittor.build import compiler
    # Frontend headers emit NVRTC references even when cuDNN itself was loaded
    # through the legacy toolkit path. Resolve that dependency explicitly;
    # loading the extension must not rely on another framework preloading it.
    compiler.preload_cuda_library("nvrtc", required=True)
    includes = _include_dirs(frontend)
    with open(_SOURCE, "rb") as source:
        digest = hashlib.sha1(source.read())
    digest.update("\0".join(includes).encode())
    target = os.path.join(jt.flags.cache_path, "cudnn_sdpa_%s.so" % digest.hexdigest()[:16])
    if not os.path.exists(target):
        partial = "%s.%d.tmp" % (target, os.getpid())
        command = [compiler.cc_path, "-std=c++17", "-O2", "-shared", "-fPIC",
                   *("-I" + d for d in includes), _SOURCE, "-o", partial]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError("building cuDNN attention failed:\n%s\n%s"
                               % (" ".join(command), done.stderr[-4000:]))
        os.replace(partial, target)
    return ctypes.CDLL(target, mode=ctypes.RTLD_GLOBAL)


def _library():
    """The loaded library, or None when the cudnn frontend is not installed."""
    if "library" in _state and _state.get("checked"):
        return _state["library"]
    with _lock:
        if "library" not in _state:
            frontend = _frontend_include()
            if frontend is None:
                _state["library"] = None
            else:
                # cuDNN has to be loaded (globally) before the library that
                # leaves its symbols undefined.
                from jittor._runtime.backend_libraries import get_library_ops
                if get_library_ops("cudnn") is None:
                    _state["library"] = None
                else:
                    _state["library"] = _build(frontend)
        library = _state["library"]
    if library is not None and not _state.get("checked"):
        from jittor._runtime import step_capture
        if not step_capture.tracing():
            _state["checked"] = True
            _warn_if_unusable()
    return library


def _warn_if_unusable():
    """Say so when cuDNN answers no to a shape it always supports.

    A frontend and a runtime from different majors -- 1.30 against cuDNN 8.9,
    say -- build no graph at all. Every call then declines and attention
    silently runs as matmuls, which measured 2.4x slower on Qwen3-0.6B prefill
    (36.4 against 88.4 ms) with nothing in the log to connect cause and effect.
    """
    try:
        with jt.no_grad():
            query = jt.zeros((1, 2, 16, 64), dtype="bfloat16").cuda()
            key = jt.zeros((1, 2, 16, 64), dtype="bfloat16").cuda()
            usable = _supported(query, key, 0.125, False, False, None, 0)
    except Exception:
        return
    if usable:
        return
    jt.LOG.w("cuDNN fused attention answered no to a shape it always supports; "
             "the cuDNN runtime and nvidia-cudnn-frontend are probably from "
             "different major versions. Attention runs as matmuls instead.")


_HEADER = """
#include "{descriptor}"
extern "C" {{
const char* jt_cudnn_sdpa_last_error();
int jt_cudnn_sdpa_supported(cudnnHandle_t, int, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, float, int, int, int, int64_t, int64_t, int64_t*);
int64_t jt_cudnn_sdpa_forward_workspace(cudnnHandle_t, int, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, float, int, int, int, int64_t, int64_t);
int jt_cudnn_sdpa_forward(cudnnHandle_t, int, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, float, int, int, int, int64_t, int64_t,
    void*, void*, void*, void*, void*, void*, void*);
int64_t jt_cudnn_sdpa_backward_workspace(cudnnHandle_t, int, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, float, int, int, int64_t, int64_t);
int jt_cudnn_sdpa_backward(cudnnHandle_t, int, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, float, int, int, int64_t, int64_t, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*);
int jt_cudnn_sdpa_varlen_supported(cudnnHandle_t, int, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, float, int, int64_t*);
int64_t jt_cudnn_sdpa_varlen_forward_workspace(cudnnHandle_t, int, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, float, int);
int jt_cudnn_sdpa_varlen_forward(cudnnHandle_t, int, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, float, int, void*, void*, void*, void*, void*, void*, void*, void*, void*);
}}
"""

# Shapes are read from the inputs at run time, so one compiled operator serves
# every shape; only the dtype, the scale, the switches and the layout are baked
# in. `layout` has a bit per tensor (q 1, k 2, v 4) for one given to the kernel
# as [batch, seq, heads, head_dim] -- the tensor a transpose view was taken of
# -- rather than [batch, heads, seq, head_dim]; see cudnn_sdpa.cc.
_Q, _K, _V, _PACKED_QKV, _TUNE_FORWARD, _DENSE_OUTPUT, _PACKED_KV, _DO_FLIP = 1, 2, 4, 8, 16, 32, 64, 128
_DTYPE_OBJ_NAMES = {}
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


def _fast_dtype_name(dt):
    if type(dt) is _NANO_STRING_TYPE:
        return str(dt)
    try:
        name = _DTYPE_OBJ_NAMES.get(dt)
    except TypeError:
        return _jittor_dtype_name(dt)
    if name is None:
        name = _jittor_dtype_name(dt)
        if len(_DTYPE_OBJ_NAMES) < 64:
            _DTYPE_OBJ_NAMES[dt] = name
    return name


def _dims(layout):
    if layout & _PACKED_QKV:
        return ("in0->shape[0], in0->shape[3], in0->shape[3], in0->shape[1], "
                "in0->shape[1], in0->shape[4]")
    q_seq, k_seq = layout & _Q, layout & _K
    if layout & _PACKED_KV:
        return ("in0->shape[0], in0->shape[%d], in1->shape[3], in0->shape[%d], "
                "in1->shape[1], in0->shape[3]" % (2 if q_seq else 1, 1 if q_seq else 2))
    return ("in0->shape[0], in0->shape[%d], in1->shape[%d], in0->shape[%d], "
            "in1->shape[%d], in0->shape[3]" % (2 if q_seq else 1, 2 if k_seq else 1,
                                               1 if q_seq else 2, 1 if k_seq else 2))


def _logical(t, seq_major):
    if len(t.shape) == 5:
        b, s, _, h, d = (int(size) for size in t.shape)
        return (b, h, s, d)
    b, x, y, d = (int(size) for size in t.shape)
    return (b, y, x, d) if seq_major else (b, x, y, d)


def _dense_storage_layout(tensor):
    """Return ``(root, strides, offset)`` for a non-negative-stride view of a dense Var."""
    strides = tuple(int(s) for s in tensor._storage_strides())
    if (any(int(n) == 0 for n in tensor.shape)
            or strides[-1] != 1 or any(s < 0 for s in strides)):
        return None
    root = tensor
    seen = set()
    while not root._storage_is_contiguous():
        if id(root) in seen:
            return None
        seen.add(id(root))
        parent = root._storage_view_base_object()
        if not isinstance(parent, jt.Var):
            return None
        root = parent
    if (_jittor_dtype_name(root.dtype) != _jittor_dtype_name(tensor.dtype)
            or int(root.placement_backend) != int(tensor.placement_backend)):
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((int(n) - 1) * s for n, s in zip(tensor.shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    return root, strides, offset


def _packed_qkv_view(query, key, value):
    """Return a dense ``(b, s, 3, h, d)`` view if ``q, k, v`` are slices of one
    packed QKV projection ``[b, s, 3, h, d]`` (or ``[b, s, 3*h*d]``), else None.
    """
    if tuple(query.shape) != tuple(key.shape) or tuple(query.shape) != tuple(value.shape):
        return None
    b, h, s, d = (int(size) for size in query.shape)
    if b <= 0 or h <= 0 or s <= 0 or d <= 0:
        return None
    if all(t._storage_is_contiguous() for t in (query, key, value)):
        return None
    layouts = [_dense_storage_layout(t) for t in (query, key, value)]
    if any(layout is None for layout in layouts):
        return None
    roots = [layout[0] for layout in layouts]
    if roots[0].var_ptr != roots[1].var_ptr or roots[0].var_ptr != roots[2].var_ptr:
        return None
    root = roots[0]
    if int(root.numel()) != b * s * 3 * h * d:
        return None
    offsets = [layout[2] for layout in layouts]
    if offsets != [0, h * d, 2 * h * d]:
        return None
    expected = (3 * s * h * d, d, 3 * h * d, 1)
    for _, st, _ in layouts:
        if len(st) != 4:
            return None
        for dim_size, actual_s, exp_s in zip((b, h, s, d), st, expected):
            if dim_size > 1 and actual_s != exp_s:
                return None
    return root.detach().reshape((b, s, 3, h, d))


def _packed_kv_view(key, value):
    """Return a dense ``(b, s, 2, h, d)`` view if ``k, v`` are slices of one
    packed KV projection ``[b, s, 2, h, d]`` (or ``[b, s, 2*h*d]``), else None.
    """
    if tuple(key.shape) != tuple(value.shape):
        return None
    b, h, s, d = (int(size) for size in key.shape)
    if b <= 0 or h <= 0 or s <= 0 or d <= 0:
        return None
    if key._storage_is_contiguous() and value._storage_is_contiguous():
        return None
    layouts = [_dense_storage_layout(t) for t in (key, value)]
    if any(layout is None for layout in layouts):
        return None
    if layouts[0][0].var_ptr != layouts[1][0].var_ptr:
        return None
    root = layouts[0][0]
    if int(root.numel()) != b * s * 2 * h * d:
        return None
    if [layout[2] for layout in layouts] != [0, h * d]:
        return None
    expected = (2 * s * h * d, d, 2 * h * d, 1)
    for _, st, _ in layouts:
        if len(st) != 4:
            return None
        for dim_size, actual_s, exp_s in zip((b, h, s, d), st, expected):
            if dim_size > 1 and actual_s != exp_s:
                return None
    return root.detach().reshape((b, s, 2, h, d))


_REAL_JT_VAR = jt.Var


def _physical(t, allow_pending=False):
    """(tensor, seq_major): the [b, s, h, d] source of a [b, h, s, d] transpose
    view, which the kernel reads in place, or `t` itself."""
    if type(t) is _REAL_JT_VAR:
        td = t.__dict__
        if td and (td.get("_jittor_gradient_hooks") or td.get("_backward_hooks")
                   or td.get("_retains_grad") or td.get("retains_grad")):
            return t, False
    else:
        if not isinstance(t, jt.Var):
            return t, False
        if (getattr(t, "_jittor_gradient_hooks", None)
                or getattr(t, "_backward_hooks", None)
                or getattr(t, "_retains_grad", False)
                or getattr(t, "retains_grad", False)):
            return t, False
    if allow_pending:
        pending = _pending_sequence_input(t)
        if pending is not None:
            return pending, True
    if tuple(t._transpose_view_axes()) == (0, 2, 1, 3):
        source = t._transpose_view_source()
        if source is not None:
            return source, True
    # Whose view record went with its root's holder (see
    # `_producer_transpose_axes`): the graph still knows.
    if tuple(t._producer_transpose_axes()) == (0, 2, 1, 3):
        inputs = t._inputs()
        if inputs:
            return inputs[0], True
    # Finished zero-copy strided view: strides identify dense [b, s, h, d].
    shape = getattr(t, "shape", None)
    if (shape is not None and len(shape) == 4
            and hasattr(t, "_storage_is_contiguous")
            and hasattr(t, "_storage_offset")
            and not t._storage_is_contiguous() and not t._storage_offset()):
        b, h, s, d = (int(size) for size in shape)
        if min(b, h, s, d) > 0:
            expected = (s * h * d, d, h * d, 1)
            if not any(size > 1 and stride != exp
                       for size, stride, exp in zip(shape, t._storage_strides(), expected)):
                restored = t._storage_permute((0, 2, 1, 3))
                if restored._storage_is_contiguous():
                    return restored, True
    return t, False


def _pending_sequence_input(tensor):
    if not tensor._is_pending_contiguous():
        return None
    view = tensor._input(0)
    # A detach may retain the strided storage through a CloneOp after the
    # transpose's Python holder has died.
    while view._producer_name() == "clone":
        view = view._input(0)
    source, sequence_major = _physical(view)
    if sequence_major and source._storage_is_contiguous():
        return source
    return None


def _version(tensor):
    return tensor.var_ptr, tensor._saved_storage_version()


def contiguous_attention_output(view):
    """Produce the sequence-major copy requested from a pending SDPA result."""
    if tuple(view._transpose_view_axes()) != (0, 2, 1, 3):
        return None
    output = view._view_base_object()
    offer = getattr(output, "_jt_attention_output_layout", None)
    if offer is None or output.is_finished:
        return None
    operands, versions, output_version, scale, layout = offer
    if (tuple(view.shape) != (output.shape[0], output.shape[2], output.shape[1], output.shape[3])
            or tuple(view._storage_strides()) != tuple(output._storage_strides()[i] for i in (0, 2, 1, 3))
            or view._storage_offset() != output._storage_offset()
            or _version(output) != output_version
            or any(_version(tensor) != version for tensor, version in zip(operands, versions))):
        return None
    return _forward(*operands, scale, False, False, layout=layout)[0]


def _header():
    return _HEADER.format(descriptor=os.path.abspath(_DESCRIPTOR))


def _bias_dims(bias):
    return (0, 0) if bias is None else (int(bias.shape[0]), int(bias.shape[1]))


def _bias_uses_io_dtype(library):
    if "bias_uses_io_dtype" not in _state:
        probe = library.jt_cudnn_sdpa_bias_uses_io_dtype
        probe.argtypes = []
        probe.restype = ctypes.c_int
        _state["bias_uses_io_dtype"] = bool(probe())
    return _state["bias_uses_io_dtype"]


def _supported(query, key, scale, causal, training, bias=None, layout=0):
    bias_b, bias_h = (0, 0) if bias is None else (int(bias.shape[0]), int(bias.shape[1]))
    dt_name = _fast_dtype_name(query.dtype)
    shape = (tuple(query.shape), tuple(key.shape), dt_name,
             float(scale), bool(causal), bool(training), bias_b, bias_h, jt.flags.device_id,
             layout)
    answer = _supported_shapes.get(shape)
    if answer is None:
        lib = _library()
        if lib is None:
            return False
        dtype = _DTYPES[dt_name]
        b, h, sq, d = _logical(query, layout & _Q)
        _, hk, skv, _ = _logical(key, layout & _K)
        fn = _state.get("supported_host_fn")
        if fn is None and "supported_host_fn" not in _state:
            fn = getattr(lib, "jt_cudnn_sdpa_supported_host", None)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                ]
                fn.restype = ctypes.c_int
            _state["supported_host_fn"] = fn
        if fn is not None:
            answer = bool(fn(dtype, b, h, hk, sq, skv, d, float(scale),
                             int(causal), int(training), int(layout),
                             int(bias_b), int(bias_h)))
        else:
            from jittor._runtime import step_capture
            if step_capture.tracing():
                return False
            inputs = [query] if (layout & _PACKED_QKV) else [query, key]
            probe = jt.code(
                (1,), "int32", inputs,
                cuda_header=_header(),
                cuda_src=f"""
                cudnnHandle_t handle = jittor::cudnn_bind_stream();
                int64_t workspace = 0;
                int ok = jt_cudnn_sdpa_supported(handle, {dtype}, {_dims(layout)}, {float(scale)!r}f,
                                                 {int(causal)}, {int(training)}, {layout},
                                                 {bias_b}, {bias_h}, &workspace);
                cudaMemcpy(out0_p, &ok, sizeof(int), cudaMemcpyHostToDevice);
                """)
            answer = bool(probe.item())
        _supported_shapes[shape] = answer
    return answer


def _byte_offset(tensor):
    dtype = _jittor_dtype_name(tensor.dtype)
    itemsize = 2 if dtype in ("float16", "bfloat16") else (4 if dtype in ("float32", "int32") else 8)
    return int(tensor._storage_offset()) * itemsize


def _align16_contiguous(tensor):
    """Return a 16-byte aligned contiguous view or a fresh zero-offset copy."""
    if not tensor._storage_is_contiguous():
        return tensor.contiguous()
    off = tensor._storage_offset()
    if off and (_byte_offset(tensor) & 15) != 0:
        return jt.core.ops.copy(tensor)
    return tensor


def _forward(query, key, value, scale, causal, training, bias=None, layout=0, *, aligned=False):
    dtype = _DTYPES[_jittor_dtype_name(query.dtype)]
    bias_b, bias_h = _bias_dims(bias)
    packed_qkv = bool(layout & _PACKED_QKV)
    packed_kv = bool(layout & _PACKED_KV)
    if not aligned:
        query = _align16_contiguous(query)
        if not packed_qkv:
            key = _align16_contiguous(key)
            if not packed_kv:
                value = _align16_contiguous(value)
    b, h, sq, d = _logical(query, layout & _Q)
    out_shape = (b, h, sq, d) if layout & _DENSE_OUTPUT else (
        (b, sq, h, d) if packed_qkv else query.shape)
    stats_shape = (b, h, sq, 1)
    if _HEADER_TEXT[0] is None:
        _HEADER_TEXT[0] = _header()
    inputs = (
        [query] if packed_qkv else ([query, key] if packed_kv else [query, key, value])
    ) + ([] if bias is None else [bias])
    source = _forward_source(dtype, layout, float(scale), bool(causal), bool(training),
                             bias is not None, bias_b, bias_h)
    if _INFERENCE_CODE is not None and not training and jt.flags.no_grad:
        return _INFERENCE_CODE(out_shape, query.dtype, inputs, source, _HEADER_TEXT[0]), None
    outputs = jt.code(
        [out_shape, stats_shape] if training else [out_shape],
        [query.dtype, "float32"] if training else [query.dtype],
        inputs,
        cuda_header=_HEADER_TEXT[0],
        cuda_src=source)
    return outputs[0], (outputs[1] if training else None)


#: `_header()`, formatted once: the descriptor's path does not move.
_HEADER_TEXT = [None]
_INFERENCE_CODE = getattr(jt.core, "_cuda_inference_code", None)
_DENSE_ATTENTION_CODE = getattr(jt.core, "_cuda_dense_attention_code", None)



def _prepare_dense_attention(device, dtype, b, h, hk, sq, skv, d, scale):
    if jt.core.current_device() != device:
        return None
    library = _library()
    if library is None:
        return None
    probe = getattr(library, "jt_cudnn_sdpa_supported_host", None)
    if probe is None:
        return None
    probe.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ]
    probe.restype = ctypes.c_int
    if not probe(dtype, b, h, hk, sq, skv, d, scale, 0, 0, 0, 0, 0):
        return None
    if _HEADER_TEXT[0] is None:
        _HEADER_TEXT[0] = _header()
    return _forward_source(dtype, 0, scale, False, False, False, 0, 0), _HEADER_TEXT[0]


@functools.lru_cache(maxsize=256)
def _forward_source(dtype, layout, scale, causal, training, has_bias, bias_b, bias_h):
    # A model calls attention with the same settings in every layer, and
    # formatting this was a third of building the operator.
    dims = _dims(layout)
    if layout & _PACKED_QKV:
        q_ptr = "in0_p"
        k_ptr = "(in0_p + (int64_t)in0->shape[3] * in0->shape[4])"
        v_ptr = "(in0_p + 2LL * (int64_t)in0->shape[3] * in0->shape[4])"
        bias_ptr = "in1_p" if has_bias else "nullptr"
    elif layout & _PACKED_KV:
        q_ptr = "in0_p"
        k_ptr = "in1_p"
        v_ptr = "(in1_p + (int64_t)in1->shape[3] * in1->shape[4])"
        bias_ptr = "in2_p" if has_bias else "nullptr"
    else:
        q_ptr, k_ptr, v_ptr = "in0_p", "in1_p", "in2_p"
        bias_ptr = "in3_p" if has_bias else "nullptr"
    return f"""
        cudnnHandle_t handle = jittor::cudnn_bind_stream();
        int64_t size = jt_cudnn_sdpa_forward_workspace(handle, {dtype}, {dims},
            {scale!r}f, {int(causal)}, {int(training)}, {layout}, {bias_b}, {bias_h});
        if (size < 0) LOGf << "cuDNN attention forward:" << jt_cudnn_sdpa_last_error();
        jittor::CudnnWorkspace workspace(size);
        if (jt_cudnn_sdpa_forward(handle, {dtype}, {dims}, {scale!r}f,
                {int(causal)}, {int(training)}, {layout}, {bias_b}, {bias_h},
                {q_ptr}, {k_ptr}, {v_ptr}, {bias_ptr}, out0_p,
                {"out1_p" if training else "nullptr"}, workspace.ptr))
            LOGf << "cuDNN attention forward:" << jt_cudnn_sdpa_last_error();
        """


@functools.lru_cache(maxsize=256)
def _backward_source(dtype, layout, scale, causal, has_bias, bias_b, bias_h):
    dims = _dims(layout)
    return f"""
        cudnnHandle_t handle = jittor::cudnn_bind_stream();
        int64_t size = jt_cudnn_sdpa_backward_workspace(handle, {dtype}, {dims},
            {scale!r}f, {int(causal)}, {layout}, {bias_b}, {bias_h});
        if (size < 0) LOGf << "cuDNN attention backward:" << jt_cudnn_sdpa_last_error();
        jittor::CudnnWorkspace workspace(size);
        if (jt_cudnn_sdpa_backward(handle, {dtype}, {dims}, {scale!r}f, {int(causal)},
                {layout}, {bias_b}, {bias_h},
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
                {"in6_p" if has_bias else "nullptr"}, out0_p, out1_p, out2_p,
                workspace.ptr))
            LOGf << "cuDNN attention backward:" << jt_cudnn_sdpa_last_error();
        """


def _backward(query, key, value, out, grad_out, stats, scale, causal, layout=0, bias=None, *, aligned=False):
    if not aligned:
        query = _align16_contiguous(query)
        key = _align16_contiguous(key)
        value = _align16_contiguous(value)
        out = _align16_contiguous(out)
        grad_out = _align16_contiguous(grad_out)
        stats = _align16_contiguous(stats)
    dt_name = _fast_dtype_name(query.dtype)
    dtype = _DTYPES[dt_name]
    bias_b, bias_h = (0, 0) if bias is None else (int(bias.shape[0]), int(bias.shape[1]))
    if _HEADER_TEXT[0] is None:
        _HEADER_TEXT[0] = _header()
    return jt.code(
        [query.shape, key.shape, value.shape],
        [query.dtype, key.dtype, value.dtype],
        [query, key, value, out, grad_out, stats] if bias is None else [query, key, value, out, grad_out, stats, bias],
        cuda_header=_HEADER_TEXT[0],
        cuda_src=_backward_source(dtype, int(layout), float(scale), bool(causal),
                                  bias is not None, bias_b, bias_h))


_UNPACK_QKV_SRC = r'''
__global__ __launch_bounds__(256) static void jt_unpack_qkv3_vec16(
        const in0_type* __restrict__ qkv,
        out0_type* __restrict__ q,
        out1_type* __restrict__ k,
        out2_type* __restrict__ v,
        int64_t total_vecs,
        int64_t hd_vecs) {
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(qkv);
    uint4* __restrict__ dst0 = reinterpret_cast<uint4*>(q);
    uint4* __restrict__ dst1 = reinterpret_cast<uint4*>(k);
    uint4* __restrict__ dst2 = reinterpret_cast<uint4*>(v);
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total_vecs; idx += stride) {
        int64_t slot = idx / hd_vecs;
        int64_t col = idx - slot * hd_vecs;
        int64_t tok = slot / 3;
        int which = (int)(slot - tok * 3);
        int64_t out_idx = tok * hd_vecs + col;
        uint4 val = src[idx];
        if (which == 0) dst0[out_idx] = val;
        else if (which == 1) dst1[out_idx] = val;
        else dst2[out_idx] = val;
    }
}
__global__ __launch_bounds__(256) static void jt_unpack_qkv3_scalar(
        const in0_type* __restrict__ qkv,
        out0_type* __restrict__ q,
        out1_type* __restrict__ k,
        out2_type* __restrict__ v,
        int64_t total,
        int64_t hd) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t slot = idx / hd;
        int64_t col = idx - slot * hd;
        int64_t tok = slot / 3;
        int which = (int)(slot - tok * 3);
        int64_t out_idx = tok * hd + col;
        in0_type val = qkv[idx];
        if (which == 0) q[out_idx] = val;
        else if (which == 1) k[out_idx] = val;
        else v[out_idx] = val;
    }
}
int64_t hd = (int64_t)in0->shape[3] * (int64_t)in0->shape[4];
int64_t total = in0->num;
constexpr int VEC = 16 / sizeof(in0_type);
if (VEC > 1 && (hd % VEC == 0)
        && ((((size_t)in0_p | (size_t)out0_p | (size_t)out1_p | (size_t)out2_p) & 15u) == 0)) {
    int64_t total_vecs = total / VEC;
    int64_t hd_vecs = hd / VEC;
    int blocks = (int)std::min((total_vecs + 255LL) / 256LL, 65535LL);
    if (blocks > 0)
        jt_unpack_qkv3_vec16<<<blocks, 256>>>(in0_p, out0_p, out1_p, out2_p, total_vecs, hd_vecs);
} else if (total > 0) {
    int blocks = (int)std::min((total + 255LL) / 256LL, 65535LL);
    jt_unpack_qkv3_scalar<<<blocks, 256>>>(in0_p, out0_p, out1_p, out2_p, total, hd);
}
CHECK(0 == cudaGetLastError());
'''

_PACK_DQKV_SRC = r'''
__global__ __launch_bounds__(256) static void jt_pack_dqkv3_vec16(
        const in0_type* __restrict__ dq,
        const in1_type* __restrict__ dk,
        const in2_type* __restrict__ dv,
        out0_type* __restrict__ dqkv,
        int64_t total_vecs,
        int64_t hd_vecs) {
    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(dq);
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(dk);
    const uint4* __restrict__ s2 = reinterpret_cast<const uint4*>(dv);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(dqkv);
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total_vecs; idx += stride) {
        int64_t slot = idx / hd_vecs;
        int64_t col = idx - slot * hd_vecs;
        int64_t tok = slot / 3;
        int which = (int)(slot - tok * 3);
        int64_t in_idx = tok * hd_vecs + col;
        uint4 val = (which == 0) ? s0[in_idx] : ((which == 1) ? s1[in_idx] : s2[in_idx]);
        dst[idx] = val;
    }
}
__global__ __launch_bounds__(256) static void jt_pack_dqkv3_scalar(
        const in0_type* __restrict__ dq,
        const in1_type* __restrict__ dk,
        const in2_type* __restrict__ dv,
        out0_type* __restrict__ dqkv,
        int64_t total,
        int64_t hd) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t slot = idx / hd;
        int64_t col = idx - slot * hd;
        int64_t tok = slot / 3;
        int which = (int)(slot - tok * 3);
        int64_t in_idx = tok * hd + col;
        dqkv[idx] = (which == 0) ? dq[in_idx] : ((which == 1) ? dk[in_idx] : dv[in_idx]);
    }
}
int64_t hd = (int64_t)out0->shape[3] * (int64_t)out0->shape[4];
int64_t total = out0->num;
constexpr int VEC = 16 / sizeof(out0_type);
if (VEC > 1 && (hd % VEC == 0)
        && ((((size_t)in0_p | (size_t)in1_p | (size_t)in2_p | (size_t)out0_p) & 15u) == 0)) {
    int64_t total_vecs = total / VEC;
    int64_t hd_vecs = hd / VEC;
    int blocks = (int)std::min((total_vecs + 255LL) / 256LL, 65535LL);
    if (blocks > 0)
        jt_pack_dqkv3_vec16<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, total_vecs, hd_vecs);
} else if (total > 0) {
    int blocks = (int)std::min((total + 255LL) / 256LL, 65535LL);
    jt_pack_dqkv3_scalar<<<blocks, 256>>>(in0_p, in1_p, in2_p, out0_p, total, hd);
}
CHECK(0 == cudaGetLastError());
'''


def _packed_qkv_root_for_training(query, key, value):
    """Return differentiable dense ``(b, s, 3, h, d)`` root if ``q, k, v`` are
    hook-free view slices of one contiguous packed QKV tensor, else None."""
    if tuple(query.shape) != tuple(key.shape) or tuple(query.shape) != tuple(value.shape):
        return None
    b, h, s, d = (int(size) for size in query.shape)
    if b <= 0 or h <= 0 or s <= 0 or d <= 0:
        return None
    if all(t._storage_is_contiguous() for t in (query, key, value)):
        return None
    layouts = [_dense_storage_layout(t) for t in (query, key, value)]
    if any(layout is None for layout in layouts):
        return None
    root = layouts[0][0]
    if layouts[1][0].var_ptr != root.var_ptr or layouts[2][0].var_ptr != root.var_ptr:
        return None
    if int(root.numel()) != b * s * 3 * h * d:
        return None
    if [layout[2] for layout in layouts] != [0, h * d, 2 * h * d]:
        return None
    expected = (3 * s * h * d, d, 3 * h * d, 1)
    for _, st, _ in layouts:
        if len(st) != 4:
            return None
        for dim_size, actual_s, exp_s in zip((b, h, s, d), st, expected):
            if dim_size > 1 and actual_s != exp_s:
                return None
    if not _output_requires_grad(root):
        return None
    for t in (query, key, value):
        if not _output_requires_grad(t):
            return None
        cur = t
        seen = set()
        while cur.var_ptr != root.var_ptr:
            if id(cur) in seen:
                return None
            seen.add(id(cur))
            if (cur.is_stop_grad()
                    or getattr(cur, "_jittor_gradient_hooks", None)
                    or getattr(cur, "_backward_hooks", None)
                    or getattr(cur, "_retains_grad", False)
                    or getattr(cur, "retains_grad", False)):
                return None
            cur = cur._view_base_object()
            if not isinstance(cur, jt.Var):
                return None
    return root.reshape((b, s, 3, h, d))


_FA2_BWD_HEADER = r'''
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float jt_fa2_ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <typename T>
__device__ __forceinline__ uint32_t jt_fa2_pack2(float a, float b);

template <>
__device__ __forceinline__ uint32_t jt_fa2_pack2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <>
__device__ __forceinline__ uint32_t jt_fa2_pack2<__half>(float a, float b) {
    __half2 v = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ void jt_fa2_mma_m16n8k16(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]);

template <>
__device__ __forceinline__ void jt_fa2_mma_m16n8k16<__nv_bfloat16>(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <>
__device__ __forceinline__ void jt_fa2_mma_m16n8k16<__half>(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void jt_fa2_ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void jt_fa2_ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void jt_fa2_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (valid) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ int jt_fa2_swizzle(int row, int col_chunk) {
    return col_chunk ^ (row & 7);
}

template <typename T>
__global__ __launch_bounds__(256) static void jt_fa2_bwd_preprocess(
        const T* __restrict__ O,
        const T* __restrict__ dO,
        float* __restrict__ Delta,
        int B, int H, int Sq, int D,
        int64_t o_sb, int64_t o_sh, int64_t o_ss,
        int64_t do_sb, int64_t do_sh, int64_t do_ss) {
    int row_idx = blockIdx.x * (blockDim.x / 8) + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    int total_rows = B * H * Sq;
    if (row_idx >= total_rows) return;
    int sq = row_idx % Sq;
    int tmp = row_idx / Sq;
    int h = tmp % H;
    int b = tmp / H;
    const T* o_row = O + b * o_sb + h * o_sh + sq * o_ss;
    const T* do_row = dO + b * do_sb + h * do_sh + sq * do_ss;
    float acc = 0.0f;
    for (int col = lane8 * 8; col < D; col += 64) {
        uint4 ov = *reinterpret_cast<const uint4*>(o_row + col);
        uint4 dov = *reinterpret_cast<const uint4*>(do_row + col);
        const T* oe = reinterpret_cast<const T*>(&ov);
        const T* doe = reinterpret_cast<const T*>(&dov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc = fmaf(static_cast<float>(oe[k]), static_cast<float>(doe[k]), acc);
        }
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (lane8 == 0) Delta[row_idx] = acc;
}

template <typename T, int ROWS, int D>
__device__ __forceinline__ void jt_fa2_load_tile_async(
        T* smem, const T* gmem_base, int64_t row_stride, int row_start, int max_rows) {
    constexpr int CHUNKS = D / 8;
    constexpr int TOTAL = ROWS * CHUNKS;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL; idx += 128) {
        int r = idx / CHUNKS;
        int c = idx - r * CHUNKS;
        int gr = row_start + r;
        jt_fa2_cp_async_16(
            smem + r * D + jt_fa2_swizzle(r, c) * 8,
            gmem_base + (int64_t)gr * row_stride + c * 8,
            gr < max_rows);
    }
}

template <typename T, int D>
__device__ __forceinline__ void jt_fa2_load_warp_a(
        uint32_t (&a_regs)[D / 16][4], const T* smem, int warp_row_base, int lane) {
    int m_off = lane & 15;
    int k_half = (lane >> 4) & 1;
    int r = warp_row_base + m_off;
    #pragma unroll
    for (int kd = 0; kd < D / 16; ++kd) {
        int c = kd * 2 + k_half;
        jt_fa2_ldmatrix_x4(a_regs[kd][0], a_regs[kd][1], a_regs[kd][2], a_regs[kd][3],
                           smem + r * D + jt_fa2_swizzle(r, c) * 8);
    }
}

template <typename T, int D>
__device__ __forceinline__ void jt_fa2_store_warp_out(
        T* smem_out, T* gmem_base, int64_t row_stride,
        const float (&acc)[D / 8][4], float out_scale,
        int warp_row_base, int row_start, int max_rows, int lane) {
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = warp_row_base + g;
    int r1 = warp_row_base + g + 8;
    uint32_t* smem_u32 = reinterpret_cast<uint32_t*>(smem_out);
    constexpr int D_U32 = D / 2;
    #pragma unroll
    for (int n = 0; n < D / 8; ++n) {
        int col_u32 = n * 4 + t;
        smem_u32[r0 * D_U32 + col_u32] = jt_fa2_pack2<T>(acc[n][0] * out_scale, acc[n][1] * out_scale);
        smem_u32[r1 * D_U32 + col_u32] = jt_fa2_pack2<T>(acc[n][2] * out_scale, acc[n][3] * out_scale);
    }
    __syncthreads();
    constexpr int CHUNKS = D / 8;
    constexpr int TOTAL = 64 * CHUNKS;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL; idx += 128) {
        int r = idx / CHUNKS;
        int c = idx - r * CHUNKS;
        int gr = row_start + r;
        if (gr < max_rows) {
            *reinterpret_cast<uint4*>(gmem_base + (int64_t)gr * row_stride + c * 8) =
                *reinterpret_cast<const uint4*>(smem_out + r * D + c * 8);
        }
    }
}

template <typename T, int D, bool CAUSAL, bool SPLIT_LSE = false>
__global__ __launch_bounds__(128, 3) static void jt_fa2_bwd_dq_kernel(
        const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
        const T* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ Delta,
        T* __restrict__ dQ,
        int B, int Hq, int Hkv, int Sq, int Skv,
        int64_t q_sb, int64_t q_sh, int64_t q_ss,
        int64_t k_sb, int64_t k_sh, int64_t k_ss,
        int64_t v_sb, int64_t v_sh, int64_t v_ss,
        int64_t do_sb, int64_t do_sh, int64_t do_ss,
        int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
        float scale) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr float LOG2E = 1.4426950408889634074f;
    int bh = (int)blockIdx.x;
    int num_m_tiles = (Sq + BM - 1) / BM;
    int m_tile = CAUSAL ? (num_m_tiles - 1 - (int)blockIdx.y) : (int)blockIdx.y;
    int m_start = m_tile * BM;
    int b = bh / Hq;
    int hq = bh - b * Hq;
    int hkv = (Hq == Hkv) ? hq : (hq / (Hq / Hkv));

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int warp_row = warp_id * 16;

    const T* q_ptr = Q + b * q_sb + hq * q_sh;
    const T* k_ptr = K + b * k_sb + hkv * k_sh;
    const T* v_ptr = V + b * v_sb + hkv * v_sh;
    const T* do_ptr = dO + b * do_sb + hq * do_sh;
    T* dq_ptr = dQ + b * dq_sb + hq * dq_sh;
    const float* lse_ptr = LSE + (int64_t)bh * Sq * (SPLIT_LSE ? 2 : 1);
    const float* delta_ptr = Delta + (int64_t)bh * Sq;

    extern __shared__ __align__(16) char smem_raw[];
    T* sK0 = reinterpret_cast<T*>(smem_raw);
    T* sV0 = sK0 + BN * D;
    T* sK1 = sV0 + BN * D;
    T* sV1 = sK1 + BN * D;

    jt_fa2_load_tile_async<T, BM, D>(sK0, q_ptr, q_ss, m_start, Sq);
    jt_fa2_load_tile_async<T, BM, D>(sV0, do_ptr, do_ss, m_start, Sq);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
    __syncthreads();

    uint32_t q_reg[D / 16][4];
    uint32_t do_reg[D / 16][4];
    jt_fa2_load_warp_a<T, D>(q_reg, sK0, warp_row, lane);
    jt_fa2_load_warp_a<T, D>(do_reg, sV0, warp_row, lane);
    __syncthreads();

    int gr0 = m_start + warp_row + g;
    int gr1 = gr0 + 8;
    float lse0_log2, lse1_log2, corr0_log2 = 0.0f, corr1_log2 = 0.0f;
    if (SPLIT_LSE) {
        lse0_log2 = (gr0 < Sq) ? lse_ptr[(int64_t)gr0 * 2] : 0.0f;
        corr0_log2 = (gr0 < Sq) ? lse_ptr[(int64_t)gr0 * 2 + 1] : 0.0f;
        lse1_log2 = (gr1 < Sq) ? lse_ptr[(int64_t)gr1 * 2] : 0.0f;
        corr1_log2 = (gr1 < Sq) ? lse_ptr[(int64_t)gr1 * 2 + 1] : 0.0f;
        if (!(lse0_log2 > -INFINITY)) { lse0_log2 = 0.0f; corr0_log2 = INFINITY; }
        if (!(lse1_log2 > -INFINITY)) { lse1_log2 = 0.0f; corr1_log2 = INFINITY; }
    } else {
        lse0_log2 = ((gr0 < Sq) ? lse_ptr[gr0] : 0.0f) * LOG2E;
        lse1_log2 = ((gr1 < Sq) ? lse_ptr[gr1] : 0.0f) * LOG2E;
    }
    float delta0 = (gr0 < Sq) ? delta_ptr[gr0] : 0.0f;
    float delta1 = (gr1 < Sq) ? delta_ptr[gr1] : 0.0f;
    float scale_log2 = scale * LOG2E;

    float dq_acc[D / 8][4];
    #pragma unroll
    for (int d = 0; d < D / 8; ++d) {
        dq_acc[d][0] = dq_acc[d][1] = dq_acc[d][2] = dq_acc[d][3] = 0.0f;
    }

    int causal_shift = 0;
    int max_n = CAUSAL ? min(Skv, m_start + BM + causal_shift) : Skv;
    int num_n_tiles = (max_n + BN - 1) / BN;

    int b_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_k_half = (lane >> 3) & 1;
    int bt_row_off = (lane & 15);
    int bt_col_half = (lane >> 4) & 1;

    if (num_n_tiles > 0) {
        jt_fa2_load_tile_async<T, BN, D>(sK0, k_ptr, k_ss, 0, Skv);
        jt_fa2_load_tile_async<T, BN, D>(sV0, v_ptr, v_ss, 0, Skv);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int n_tile = 0; n_tile < num_n_tiles; ++n_tile) {
        int cur = n_tile & 1;
        T* sK = cur ? sK1 : sK0;
        T* sV = cur ? sV1 : sV0;
        if (n_tile + 1 < num_n_tiles) {
            int nxt_start = (n_tile + 1) * BN;
            T* sKn = cur ? sK0 : sK1;
            T* sVn = cur ? sV0 : sV1;
            jt_fa2_load_tile_async<T, BN, D>(sKn, k_ptr, k_ss, nxt_start, Skv);
            jt_fa2_load_tile_async<T, BN, D>(sVn, v_ptr, v_ss, nxt_start, Skv);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        int n_start = n_tile * BN;
        float s_acc[BN / 8][4];
        #pragma unroll
        for (int n = 0; n < BN / 8; ++n)
            s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < D / 16; ++kd) {
            #pragma unroll
            for (int n2 = 0; n2 < BN / 16; ++n2) {
                int r = n2 * 16 + b_row_off;
                int c = kd * 2 + b_k_half;
                uint32_t b0[2], b1[2];
                jt_fa2_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], sK + r * D + jt_fa2_swizzle(r, c) * 8);
                jt_fa2_mma_m16n8k16<T>(s_acc[n2 * 2],     q_reg[kd], b0, s_acc[n2 * 2]);
                jt_fa2_mma_m16n8k16<T>(s_acc[n2 * 2 + 1], q_reg[kd], b1, s_acc[n2 * 2 + 1]);
            }
        }

        bool need_mask = (n_start + BN > Skv) || (CAUSAL && (n_start + BN > m_start + causal_shift));
        float p_val[BN / 8][4];
        if (need_mask) {
            #pragma unroll
            for (int n = 0; n < BN / 8; ++n) {
                int c0 = n_start + n * 8 + t * 2;
                int c1 = c0 + 1;
                bool m00 = (c0 < Skv) && (!CAUSAL || c0 <= gr0 + causal_shift);
                bool m01 = (c1 < Skv) && (!CAUSAL || c1 <= gr0 + causal_shift);
                bool m10 = (c0 < Skv) && (!CAUSAL || c0 <= gr1 + causal_shift);
                bool m11 = (c1 < Skv) && (!CAUSAL || c1 <= gr1 + causal_shift);
                p_val[n][0] = m00 ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][0], scale), lse0_log2), LOG2E), corr0_log2) : fmaf(s_acc[n][0], scale_log2, -lse0_log2)) : 0.0f;
                p_val[n][1] = m01 ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][1], scale), lse0_log2), LOG2E), corr0_log2) : fmaf(s_acc[n][1], scale_log2, -lse0_log2)) : 0.0f;
                p_val[n][2] = m10 ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][2], scale), lse1_log2), LOG2E), corr1_log2) : fmaf(s_acc[n][2], scale_log2, -lse1_log2)) : 0.0f;
                p_val[n][3] = m11 ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][3], scale), lse1_log2), LOG2E), corr1_log2) : fmaf(s_acc[n][3], scale_log2, -lse1_log2)) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int n = 0; n < BN / 8; ++n) {
                p_val[n][0] = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][0], scale), lse0_log2), LOG2E), corr0_log2) : fmaf(s_acc[n][0], scale_log2, -lse0_log2));
                p_val[n][1] = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][1], scale), lse0_log2), LOG2E), corr0_log2) : fmaf(s_acc[n][1], scale_log2, -lse0_log2));
                p_val[n][2] = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][2], scale), lse1_log2), LOG2E), corr1_log2) : fmaf(s_acc[n][2], scale_log2, -lse1_log2));
                p_val[n][3] = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(s_acc[n][3], scale), lse1_log2), LOG2E), corr1_log2) : fmaf(s_acc[n][3], scale_log2, -lse1_log2));
            }
        }

        #pragma unroll
        for (int n = 0; n < BN / 8; ++n)
            s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < D / 16; ++kd) {
            #pragma unroll
            for (int n2 = 0; n2 < BN / 16; ++n2) {
                int r = n2 * 16 + b_row_off;
                int c = kd * 2 + b_k_half;
                uint32_t b0[2], b1[2];
                jt_fa2_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], sV + r * D + jt_fa2_swizzle(r, c) * 8);
                jt_fa2_mma_m16n8k16<T>(s_acc[n2 * 2],     do_reg[kd], b0, s_acc[n2 * 2]);
                jt_fa2_mma_m16n8k16<T>(s_acc[n2 * 2 + 1], do_reg[kd], b1, s_acc[n2 * 2 + 1]);
            }
        }

        uint32_t ds_reg[BN / 16][4];
        #pragma unroll
        for (int n2 = 0; n2 < BN / 16; ++n2) {
            int i0 = n2 * 2, i1 = n2 * 2 + 1;
            ds_reg[n2][0] = jt_fa2_pack2<T>(p_val[i0][0] * (s_acc[i0][0] - delta0),
                                            p_val[i0][1] * (s_acc[i0][1] - delta0));
            ds_reg[n2][1] = jt_fa2_pack2<T>(p_val[i0][2] * (s_acc[i0][2] - delta1),
                                            p_val[i0][3] * (s_acc[i0][3] - delta1));
            ds_reg[n2][2] = jt_fa2_pack2<T>(p_val[i1][0] * (s_acc[i1][0] - delta0),
                                            p_val[i1][1] * (s_acc[i1][1] - delta0));
            ds_reg[n2][3] = jt_fa2_pack2<T>(p_val[i1][2] * (s_acc[i1][2] - delta1),
                                            p_val[i1][3] * (s_acc[i1][3] - delta1));
        }

        #pragma unroll
        for (int n2 = 0; n2 < BN / 16; ++n2) {
            int r = n2 * 16 + bt_row_off;
            #pragma unroll
            for (int d2 = 0; d2 < D / 16; ++d2) {
                int c = d2 * 2 + bt_col_half;
                uint32_t b0[2], b1[2];
                jt_fa2_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], sK + r * D + jt_fa2_swizzle(r, c) * 8);
                jt_fa2_mma_m16n8k16<T>(dq_acc[d2 * 2],     ds_reg[n2], b0, dq_acc[d2 * 2]);
                jt_fa2_mma_m16n8k16<T>(dq_acc[d2 * 2 + 1], ds_reg[n2], b1, dq_acc[d2 * 2 + 1]);
            }
        }
        __syncthreads();
    }

    jt_fa2_store_warp_out<T, D>(sK0, dq_ptr, dq_ss, dq_acc, scale, warp_row, m_start, Sq, lane);
}

template <typename T, int D, bool CAUSAL, bool SPLIT_LSE = false>
__global__ __launch_bounds__(128, 3) static void jt_fa2_bwd_dkv_kernel(
        const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
        const T* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ Delta,
        T* __restrict__ dK, T* __restrict__ dV,
        int B, int Hq, int Hkv, int Sq, int Skv,
        int64_t q_sb, int64_t q_sh, int64_t q_ss,
        int64_t k_sb, int64_t k_sh, int64_t k_ss,
        int64_t v_sb, int64_t v_sh, int64_t v_ss,
        int64_t do_sb, int64_t do_sh, int64_t do_ss,
        int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
        int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
        float scale) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr float LOG2E = 1.4426950408889634074f;
    int bhkv = (int)blockIdx.x;
    int n_tile = (int)blockIdx.y;
    int n_start = n_tile * BN;
    int b = bhkv / Hkv;
    int hkv = bhkv - b * Hkv;
    int group = Hq / Hkv;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int warp_row = warp_id * 16;

    const T* k_ptr = K + b * k_sb + hkv * k_sh;
    const T* v_ptr = V + b * v_sb + hkv * v_sh;
    T* dk_ptr = dK + b * dk_sb + hkv * dk_sh;
    T* dv_ptr = dV + b * dv_sb + hkv * dv_sh;

    extern __shared__ __align__(16) char smem_raw[];
    T* sQ0 = reinterpret_cast<T*>(smem_raw);
    T* sO0 = sQ0 + BM * D;
    T* sQ1 = sO0 + BM * D;
    T* sO1 = sQ1 + BM * D;
    float* sLse = reinterpret_cast<float*>(sO1 + BM * D);
    float* sDelta = sLse + BM;
    float* sLseCorr = sDelta + BM;

    jt_fa2_load_tile_async<T, BN, D>(sQ0, k_ptr, k_ss, n_start, Skv);
    jt_fa2_load_tile_async<T, BN, D>(sO0, v_ptr, v_ss, n_start, Skv);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
    __syncthreads();

    uint32_t k_reg[D / 16][4];
    uint32_t v_reg[D / 16][4];
    jt_fa2_load_warp_a<T, D>(k_reg, sQ0, warp_row, lane);
    jt_fa2_load_warp_a<T, D>(v_reg, sO0, warp_row, lane);
    __syncthreads();

    float dk_acc[D / 8][4];
    float dv_acc[D / 8][4];
    #pragma unroll
    for (int d = 0; d < D / 8; ++d) {
        dk_acc[d][0] = dk_acc[d][1] = dk_acc[d][2] = dk_acc[d][3] = 0.0f;
        dv_acc[d][0] = dv_acc[d][1] = dv_acc[d][2] = dv_acc[d][3] = 0.0f;
    }

    int gn0 = n_start + warp_row + g;
    int gn1 = gn0 + 8;
    int causal_shift = 0;
    int start_m_row = CAUSAL ? max(0, n_start - causal_shift) : 0;
    int start_m_tile = start_m_row / BM;
    int num_m_tiles = (Sq + BM - 1) / BM;
    float scale_log2 = scale * LOG2E;

    int b_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_k_half = (lane >> 3) & 1;
    int bt_row_off = (lane & 15);
    int bt_col_half = (lane >> 4) & 1;

    for (int gh = 0; gh < group; ++gh) {
        int hq = hkv * group + gh;
        int bhq = b * Hq + hq;
        const T* q_ptr = Q + b * q_sb + hq * q_sh;
        const T* do_ptr = dO + b * do_sb + hq * do_sh;
        const float* lse_ptr = LSE + (int64_t)bhq * Sq * (SPLIT_LSE ? 2 : 1);
        const float* delta_ptr = Delta + (int64_t)bhq * Sq;

        if (start_m_tile < num_m_tiles) {
            jt_fa2_load_tile_async<T, BM, D>(sQ0, q_ptr, q_ss, start_m_tile * BM, Sq);
            jt_fa2_load_tile_async<T, BM, D>(sO0, do_ptr, do_ss, start_m_tile * BM, Sq);
            asm volatile("cp.async.commit_group;\n" ::);
        }

        for (int m_tile = start_m_tile; m_tile < num_m_tiles; ++m_tile) {
            int step = m_tile - start_m_tile;
            int cur = step & 1;
            T* sQ = cur ? sQ1 : sQ0;
            T* sO = cur ? sO1 : sO0;
            int m_start = m_tile * BM;
            if (m_tile + 1 < num_m_tiles) {
                int nxt_start = (m_tile + 1) * BM;
                T* sQn = cur ? sQ0 : sQ1;
                T* sOn = cur ? sO0 : sO1;
                jt_fa2_load_tile_async<T, BM, D>(sQn, q_ptr, q_ss, nxt_start, Sq);
                jt_fa2_load_tile_async<T, BM, D>(sOn, do_ptr, do_ss, nxt_start, Sq);
                asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            if (threadIdx.x < BM) {
                int gm = m_start + threadIdx.x;
                if (SPLIT_LSE) {
                    float mv = (gm < Sq) ? lse_ptr[(int64_t)gm * 2] : 0.0f;
                    float cv = (gm < Sq) ? lse_ptr[(int64_t)gm * 2 + 1] : 0.0f;
                    if (!(mv > -INFINITY)) { mv = 0.0f; cv = INFINITY; }
                    sLse[threadIdx.x] = mv;
                    sLseCorr[threadIdx.x] = cv;
                } else {
                    sLse[threadIdx.x] = (gm < Sq) ? (lse_ptr[gm] * LOG2E) : 0.0f;
                }
                sDelta[threadIdx.x] = (gm < Sq) ? delta_ptr[gm] : 0.0f;
            }
            __syncthreads();

            float st_acc[BM / 8][4];
            #pragma unroll
            for (int m = 0; m < BM / 8; ++m)
                st_acc[m][0] = st_acc[m][1] = st_acc[m][2] = st_acc[m][3] = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < D / 16; ++kd) {
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int r = m2 * 16 + b_row_off;
                    int c = kd * 2 + b_k_half;
                    uint32_t b0[2], b1[2];
                    jt_fa2_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], sQ + r * D + jt_fa2_swizzle(r, c) * 8);
                    jt_fa2_mma_m16n8k16<T>(st_acc[m2 * 2],     k_reg[kd], b0, st_acc[m2 * 2]);
                    jt_fa2_mma_m16n8k16<T>(st_acc[m2 * 2 + 1], k_reg[kd], b1, st_acc[m2 * 2 + 1]);
                }
            }

            bool need_mask = (m_start + BM > Sq) || (n_start + BN > Skv) || (CAUSAL && (m_start < n_start + BN - causal_shift));
            uint32_t pt_reg[BM / 16][4];
            float pt_val[BM / 8][4];
            if (need_mask) {
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int i0 = m2 * 2, i1 = m2 * 2 + 1;
                    int lm00 = i0 * 8 + t * 2, lm01 = lm00 + 1;
                    int lm10 = i1 * 8 + t * 2, lm11 = lm10 + 1;
                    float l00 = sLse[lm00], l01 = sLse[lm01];
                    float l10 = sLse[lm10], l11 = sLse[lm11];
                    float c00 = SPLIT_LSE ? sLseCorr[lm00] : 0.0f, c01 = SPLIT_LSE ? sLseCorr[lm01] : 0.0f;
                    float c10 = SPLIT_LSE ? sLseCorr[lm10] : 0.0f, c11 = SPLIT_LSE ? sLseCorr[lm11] : 0.0f;
                    int gm00 = m_start + lm00, gm01 = m_start + lm01;
                    int gm10 = m_start + lm10, gm11 = m_start + lm11;
                    float p00 = ((gm00 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm00 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][0], scale), l00), LOG2E), c00) : fmaf(st_acc[i0][0], scale_log2, -l00)) : 0.0f;
                    float p01 = ((gm01 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm01 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][1], scale), l01), LOG2E), c01) : fmaf(st_acc[i0][1], scale_log2, -l01)) : 0.0f;
                    float p02 = ((gm00 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm00 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][2], scale), l00), LOG2E), c00) : fmaf(st_acc[i0][2], scale_log2, -l00)) : 0.0f;
                    float p03 = ((gm01 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm01 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][3], scale), l01), LOG2E), c01) : fmaf(st_acc[i0][3], scale_log2, -l01)) : 0.0f;
                    float p10 = ((gm10 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm10 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][0], scale), l10), LOG2E), c10) : fmaf(st_acc[i1][0], scale_log2, -l10)) : 0.0f;
                    float p11 = ((gm11 < Sq) && (gn0 < Skv) && (!CAUSAL || gn0 <= gm11 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][1], scale), l11), LOG2E), c11) : fmaf(st_acc[i1][1], scale_log2, -l11)) : 0.0f;
                    float p12 = ((gm10 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm10 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][2], scale), l10), LOG2E), c10) : fmaf(st_acc[i1][2], scale_log2, -l10)) : 0.0f;
                    float p13 = ((gm11 < Sq) && (gn1 < Skv) && (!CAUSAL || gn1 <= gm11 + causal_shift)) ? jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][3], scale), l11), LOG2E), c11) : fmaf(st_acc[i1][3], scale_log2, -l11)) : 0.0f;
                    pt_reg[m2][0] = jt_fa2_pack2<T>(p00, p01);
                    pt_reg[m2][1] = jt_fa2_pack2<T>(p02, p03);
                    pt_reg[m2][2] = jt_fa2_pack2<T>(p10, p11);
                    pt_reg[m2][3] = jt_fa2_pack2<T>(p12, p13);
                    pt_val[i0][0] = p00; pt_val[i0][1] = p01; pt_val[i0][2] = p02; pt_val[i0][3] = p03;
                    pt_val[i1][0] = p10; pt_val[i1][1] = p11; pt_val[i1][2] = p12; pt_val[i1][3] = p13;
                }
            } else {
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int i0 = m2 * 2, i1 = m2 * 2 + 1;
                    int lm00 = i0 * 8 + t * 2, lm01 = lm00 + 1;
                    int lm10 = i1 * 8 + t * 2, lm11 = lm10 + 1;
                    float l00 = sLse[lm00], l01 = sLse[lm01];
                    float l10 = sLse[lm10], l11 = sLse[lm11];
                    float c00 = SPLIT_LSE ? sLseCorr[lm00] : 0.0f, c01 = SPLIT_LSE ? sLseCorr[lm01] : 0.0f;
                    float c10 = SPLIT_LSE ? sLseCorr[lm10] : 0.0f, c11 = SPLIT_LSE ? sLseCorr[lm11] : 0.0f;
                    float p00 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][0], scale), l00), LOG2E), c00) : fmaf(st_acc[i0][0], scale_log2, -l00));
                    float p01 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][1], scale), l01), LOG2E), c01) : fmaf(st_acc[i0][1], scale_log2, -l01));
                    float p02 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][2], scale), l00), LOG2E), c00) : fmaf(st_acc[i0][2], scale_log2, -l00));
                    float p03 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i0][3], scale), l01), LOG2E), c01) : fmaf(st_acc[i0][3], scale_log2, -l01));
                    float p10 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][0], scale), l10), LOG2E), c10) : fmaf(st_acc[i1][0], scale_log2, -l10));
                    float p11 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][1], scale), l11), LOG2E), c11) : fmaf(st_acc[i1][1], scale_log2, -l11));
                    float p12 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][2], scale), l10), LOG2E), c10) : fmaf(st_acc[i1][2], scale_log2, -l10));
                    float p13 = jt_fa2_ex2_fast(SPLIT_LSE ? __fsub_rn(__fmul_rn(__fsub_rn(__fmul_rn(st_acc[i1][3], scale), l11), LOG2E), c11) : fmaf(st_acc[i1][3], scale_log2, -l11));
                    pt_reg[m2][0] = jt_fa2_pack2<T>(p00, p01);
                    pt_reg[m2][1] = jt_fa2_pack2<T>(p02, p03);
                    pt_reg[m2][2] = jt_fa2_pack2<T>(p10, p11);
                    pt_reg[m2][3] = jt_fa2_pack2<T>(p12, p13);
                    pt_val[i0][0] = p00; pt_val[i0][1] = p01; pt_val[i0][2] = p02; pt_val[i0][3] = p03;
                    pt_val[i1][0] = p10; pt_val[i1][1] = p11; pt_val[i1][2] = p12; pt_val[i1][3] = p13;
                }
            }

            #pragma unroll
            for (int m2 = 0; m2 < BM / 16; ++m2) {
                int r = m2 * 16 + bt_row_off;
                #pragma unroll
                for (int d2 = 0; d2 < D / 16; ++d2) {
                    int c = d2 * 2 + bt_col_half;
                    uint32_t b0[2], b1[2];
                    jt_fa2_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], sO + r * D + jt_fa2_swizzle(r, c) * 8);
                    jt_fa2_mma_m16n8k16<T>(dv_acc[d2 * 2],     pt_reg[m2], b0, dv_acc[d2 * 2]);
                    jt_fa2_mma_m16n8k16<T>(dv_acc[d2 * 2 + 1], pt_reg[m2], b1, dv_acc[d2 * 2 + 1]);
                }
            }

            #pragma unroll
            for (int m = 0; m < BM / 8; ++m)
                st_acc[m][0] = st_acc[m][1] = st_acc[m][2] = st_acc[m][3] = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < D / 16; ++kd) {
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int r = m2 * 16 + b_row_off;
                    int c = kd * 2 + b_k_half;
                    uint32_t b0[2], b1[2];
                    jt_fa2_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], sO + r * D + jt_fa2_swizzle(r, c) * 8);
                    jt_fa2_mma_m16n8k16<T>(st_acc[m2 * 2],     v_reg[kd], b0, st_acc[m2 * 2]);
                    jt_fa2_mma_m16n8k16<T>(st_acc[m2 * 2 + 1], v_reg[kd], b1, st_acc[m2 * 2 + 1]);
                }
            }

            {
                uint32_t dst_reg[BM / 16][4];
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int i0 = m2 * 2, i1 = m2 * 2 + 1;
                    float d00 = sDelta[i0 * 8 + t * 2];
                    float d01 = sDelta[i0 * 8 + t * 2 + 1];
                    float d10 = sDelta[i1 * 8 + t * 2];
                    float d11 = sDelta[i1 * 8 + t * 2 + 1];
                    dst_reg[m2][0] = jt_fa2_pack2<T>(pt_val[i0][0] * (st_acc[i0][0] - d00),
                                                     pt_val[i0][1] * (st_acc[i0][1] - d01));
                    dst_reg[m2][1] = jt_fa2_pack2<T>(pt_val[i0][2] * (st_acc[i0][2] - d00),
                                                     pt_val[i0][3] * (st_acc[i0][3] - d01));
                    dst_reg[m2][2] = jt_fa2_pack2<T>(pt_val[i1][0] * (st_acc[i1][0] - d10),
                                                     pt_val[i1][1] * (st_acc[i1][1] - d11));
                    dst_reg[m2][3] = jt_fa2_pack2<T>(pt_val[i1][2] * (st_acc[i1][2] - d10),
                                                     pt_val[i1][3] * (st_acc[i1][3] - d11));
                }
                #pragma unroll
                for (int m2 = 0; m2 < BM / 16; ++m2) {
                    int r = m2 * 16 + bt_row_off;
                    #pragma unroll
                    for (int d2 = 0; d2 < D / 16; ++d2) {
                        int c = d2 * 2 + bt_col_half;
                        uint32_t b0[2], b1[2];
                        jt_fa2_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], sQ + r * D + jt_fa2_swizzle(r, c) * 8);
                        jt_fa2_mma_m16n8k16<T>(dk_acc[d2 * 2],     dst_reg[m2], b0, dk_acc[d2 * 2]);
                        jt_fa2_mma_m16n8k16<T>(dk_acc[d2 * 2 + 1], dst_reg[m2], b1, dk_acc[d2 * 2 + 1]);
                    }
                }
            }
            __syncthreads();
        }
    }

    jt_fa2_store_warp_out<T, D>(sQ0, dk_ptr, dk_ss, dk_acc, scale, warp_row, n_start, Skv, lane);
    __syncthreads();
    jt_fa2_store_warp_out<T, D>(sQ0, dv_ptr, dv_ss, dv_acc, 1.0f,  warp_row, n_start, Skv, lane);
}
'''


_FA2_ARCH_CACHE = [None, 0]


def _fa2_min_arch():
    raw = getattr(jt.flags, "cuda_archs", None)
    if not raw:
        return 0
    key = tuple(raw)
    if _FA2_ARCH_CACHE[0] == key:
        return _FA2_ARCH_CACHE[1]
    val = min(int(a) for a in key)
    _FA2_ARCH_CACHE[0] = key
    _FA2_ARCH_CACHE[1] = val
    return val


def _fa2_active_arch(dev_id=None):
    """Query actual compute capability of active CUDA device (safe on mixed-GPU hosts)."""
    from .fa2_bwd_cuda import _fa2_device_sm
    sm = _fa2_device_sm(dev_id)
    return sm if sm > 0 else _fa2_min_arch()


def _fa2_sm80_available(dev_id=None):
    return _fa2_active_arch(dev_id) >= 80


def _fa2_ampere_ada_available(dev_id=None):
    arch = _fa2_active_arch(dev_id)
    return 80 <= arch < 90


def _guard_training_determinism():
    if _STATE_CAP_ACTIVE():
        sc = _STEP_CAPTURE_MOD[0]
        if sc is None:
            from jittor._runtime import step_capture as sc
            _STEP_CAPTURE_MOD[0] = sc
        if sc.tracing():
            sc.guard(jt.core.backend_deterministic_algorithms_enabled)


def _native_fa2_bf16_d64_train_supported(
        d, is_bf16, dev, b, h, sq, hk, skv, scale_f, *,
        bias=None, layout=0, has_cudnn=True):
    """Return True when native SM80+ BF16 D=64 FA2 handles both forward and backward."""
    if (d != 64 or bias is not None or not is_bf16
            or (layout & (_PACKED_QKV | _PACKED_KV | _DENSE_OUTPUT))):
        return False
    if not math.isfinite(scale_f) or abs(scale_f) * 1.4426950408889634 > 3.4028234663852886e38:
        return False
    if b <= 0 or h <= 0 or hk <= 0 or (h % hk) != 0 or sq <= 0 or skv <= 1:
        return False
    arch_ok = _fa2_ampere_ada_available(dev) if has_cudnn else _fa2_sm80_available(dev)
    if not arch_ok:
        return False
    q_blocks = (sq + 63) // 64
    return (q_blocks <= 65535 and (skv + 63) // 64 <= 65535
            and b * h * q_blocks <= 0x7fffffff
            and b * h * sq <= 0x7fffffff
            and b * h * sq * 64 < (1 << 30)
            and b * hk * skv * 64 < (1 << 30))


_FA2_WIDE_FWD_STATS = [None]
_FA2_D64_FWD_STATS = [None]
_FA2_EAGER_FWD = [None]
_FA2_PLAIN_TYPE = [None]
_FA2_D128_BWD = [None]
_STEP_CAPTURE_MOD = [None]
_GRAPH_CAP_ACTIVE = jt.core.graph_capture_active
_STATE_CAP_ACTIVE = jt.core._state_capture_active
_JT_FLAGS_CA = jt.flags
_TRANSPOSE_0213 = jt.NanoVector((0, 2, 1, 3))
_BF16_NANO = jt.NanoString("bfloat16")
_F16_NANO = jt.NanoString("float16")


def _fa2_packed_bwd_supported(qkv, bias):
    if bias is not None or not _fa2_sm80_available(getattr(qkv, "device_id", -1)):
        return False
    if _jittor_dtype_name(qkv.dtype) not in ("bfloat16", "float16"):
        return False
    if len(qkv.shape) != 5 or int(qkv.shape[4]) != 64:
        return False
    b = int(qkv.shape[0])
    s_len = int(qkv.shape[1])
    h = int(qkv.shape[3])
    return s_len > 0 and (s_len + 63) // 64 <= 65535 and b * h <= 0x7fffffff


@functools.lru_cache(maxsize=64)
def _fa2_packed_bwd_source(scale, causal, head_dim, do_seq=True):
    do_strides = ("int64_t do_ss = (int64_t)H * D_VAL, do_sh = D_VAL, do_sb = (int64_t)S * do_ss;"
                  if do_seq else
                  "int64_t do_ss = D_VAL, do_sh = (int64_t)S * D_VAL, do_sb = (int64_t)H * do_sh;")
    return f"""
int B = (int)in0->shape[0];
int S = (int)in0->shape[1];
int H = (int)in0->shape[3];
constexpr int D_VAL = {int(head_dim)};
constexpr bool CAUSAL_VAL = {'true' if causal else 'false'};
float scale_val = {float(scale)!r}f;
int64_t qkv_ss = (int64_t)3 * H * D_VAL;
int64_t qkv_sb = (int64_t)S * qkv_ss;
int64_t qkv_sh = (int64_t)D_VAL;
int64_t o_ss = (int64_t)H * D_VAL;
int64_t o_sb = (int64_t)S * o_ss;
int64_t o_sh = (int64_t)D_VAL;
{do_strides}
const in0_type* Q = in0_p;
const in0_type* K = in0_p + (int64_t)H * D_VAL;
const in0_type* V = in0_p + (int64_t)2 * H * D_VAL;
out0_type* dQ = out0_p;
out0_type* dK = out0_p + (int64_t)H * D_VAL;
out0_type* dV = out0_p + (int64_t)2 * H * D_VAL;
int total_rows = B * H * S;
int pre_blocks = (total_rows + 31) / 32;
if (pre_blocks > 0) {{
    jt_fa2_bwd_preprocess<in0_type><<<pre_blocks, 256>>>(
        in1_p, in2_p, out1_p, B, H, S, D_VAL,
        o_sb, o_sh, o_ss, do_sb, do_sh, do_ss);
    int tiles = (S + 63) / 64;
    dim3 grid(B * H, tiles);
    size_t smem_dq = (size_t)(4 * 64 * D_VAL * sizeof(in0_type));
    size_t smem_dkv = smem_dq + 128 * sizeof(float);
    jt_fa2_bwd_dkv_kernel<in0_type, D_VAL, CAUSAL_VAL><<<grid, 128, smem_dkv>>>(
        Q, K, V, in2_p, in3_p, out1_p, dK, dV,
        B, H, H, S, S,
        qkv_sb, qkv_sh, qkv_ss,
        qkv_sb, qkv_sh, qkv_ss,
        qkv_sb, qkv_sh, qkv_ss,
        do_sb, do_sh, do_ss,
        qkv_sb, qkv_sh, qkv_ss,
        qkv_sb, qkv_sh, qkv_ss,
        scale_val);
    jt_fa2_bwd_dq_kernel<in0_type, D_VAL, CAUSAL_VAL><<<grid, 128, smem_dq>>>(
        Q, K, V, in2_p, in3_p, out1_p, dQ,
        B, H, H, S, S,
        qkv_sb, qkv_sh, qkv_ss,
        qkv_sb, qkv_sh, qkv_ss,
        qkv_sb, qkv_sh, qkv_ss,
        do_sb, do_sh, do_ss,
        qkv_sb, qkv_sh, qkv_ss,
        scale_val);
}}
CHECK(0 == cudaGetLastError());
"""


def _resolve_logical_grad_out(grad_out, b, h, sq, d):
    """Resolve logical ``[b, h, sq, d]`` grad_out into ``(aligned_phys, do_seq)`` without copies when possible."""
    if grad_out._storage_is_contiguous():
        return _align16_contiguous(grad_out), False
    unwrapped, is_perm = _physical(grad_out, allow_pending=False)
    if (is_perm and unwrapped._storage_is_contiguous()
            and (not unwrapped._storage_offset() or (_byte_offset(unwrapped) & 15) == 0)):
        us = unwrapped.shape
        if len(us) == 4 and us[0] == b and us[1] == sq and us[2] == h and us[3] == d:
            return unwrapped, True
    return _align16_contiguous(grad_out), False


def _fa2_packed_backward(qkv, out, grad_out, stats, scale, causal):
    b, s, _, h, d = (int(x) for x in qkv.shape)
    qkv = _align16_contiguous(qkv)
    out = _align16_contiguous(out)
    stats = _align16_contiguous(stats)
    grad_out, do_seq = _resolve_logical_grad_out(grad_out, b, h, s, d)
    dqkv, _ = jt.code(
        [qkv.shape, (b, h, s)],
        [qkv.dtype, "float32"],
        [qkv, out, grad_out, stats],
        cuda_header=_FA2_BWD_HEADER,
        cuda_src=_fa2_packed_bwd_source(scale, bool(causal), d, do_seq=do_seq),
    )
    return dqkv


def _fa2_unpacked_bwd_supported(query, key, value, bias, layout):
    if bias is not None or len(query.shape) != 4 or query.shape[3] != 64:
        return False
    if not _fa2_sm80_available(getattr(query, "device_id", -1)):
        return False
    if layout & (_PACKED_QKV | _PACKED_KV | _DENSE_OUTPUT):
        return False
    q_dt = query.dtype
    if _fast_dtype_name(q_dt) not in ("bfloat16", "float16"):
        return False
    if (key.dtype is not q_dt and key.dtype != q_dt) or (value.dtype is not q_dt and value.dtype != q_dt):
        return False
    if len(key.shape) != 4 or len(value.shape) != 4:
        return False
    b, hq, sq, d = _logical(query, layout & _Q)
    bk, hkv, skv, dk = _logical(key, layout & _K)
    bv, hv, sv, dv = _logical(value, layout & _V)
    if d != 64 or dk != 64 or dv != 64:
        return False
    if b != bk or b != bv or hkv != hv or skv != sv or hkv <= 0 or (hq % hkv) != 0:
        return False
    return (sq > 0 and skv > 0
            and (sq + 63) // 64 <= 65535 and (skv + 63) // 64 <= 65535
            and b * hq <= 0x7fffffff)


def _fa2_d128_bwd_supported(query, key, value, bias, layout):
    if bias is not None or len(query.shape) != 4 or query.shape[3] != 128:
        return False
    if not _fa2_ampere_ada_available(getattr(query, "device_id", -1)):
        return False
    if layout & (_PACKED_QKV | _PACKED_KV | _DENSE_OUTPUT):
        return False
    q_dt = query.dtype
    if _fast_dtype_name(q_dt) not in ("bfloat16", "float16"):
        return False
    if (key.dtype is not q_dt and key.dtype != q_dt) or (value.dtype is not q_dt and value.dtype != q_dt):
        return False
    if len(key.shape) != 4 or len(value.shape) != 4:
        return False
    b, hq, sq, d = _logical(query, layout & _Q)
    bk, hkv, skv, dk = _logical(key, layout & _K)
    bv, hv, sv, dv = _logical(value, layout & _V)
    if d != 128 or dk != 128 or dv != 128:
        return False
    if b != bk or b != bv or hkv != hv or skv != sv or hkv <= 0 or (hq % hkv) != 0:
        return False
    return (sq > 0 and skv > 0
            and (skv + 63) // 64 <= 65535
            and b * hq <= 0x7fffffff
            and (max(sq, skv) + 15) // 16 <= 0x7fffffff)


@functools.lru_cache(maxsize=64)
def _fa2_unpacked_bwd_source(scale, causal, layout, head_dim, do_seq=None, split_lse=False):
    q_seq = bool(layout & _Q)
    k_seq = bool(layout & _K)
    v_seq = bool(layout & _V)
    eff_do_seq = q_seq if do_seq is None else bool(do_seq)
    q_s = "in0->shape[1]" if q_seq else "in0->shape[2]"
    q_h = "in0->shape[2]" if q_seq else "in0->shape[1]"
    k_s = "in1->shape[1]" if k_seq else "in1->shape[2]"
    k_h = "in1->shape[2]" if k_seq else "in1->shape[1]"
    q_strides = ("int64_t q_ss = (int64_t)Hq * D_VAL, q_sh = D_VAL, q_sb = (int64_t)Sq * q_ss;"
                 if q_seq else
                 "int64_t q_ss = D_VAL, q_sh = (int64_t)Sq * D_VAL, q_sb = (int64_t)Hq * q_sh;")
    k_strides = ("int64_t k_ss = (int64_t)Hkv * D_VAL, k_sh = D_VAL, k_sb = (int64_t)Skv * k_ss;"
                 if k_seq else
                 "int64_t k_ss = D_VAL, k_sh = (int64_t)Skv * D_VAL, k_sb = (int64_t)Hkv * k_sh;")
    v_strides = ("int64_t v_ss = (int64_t)Hkv * D_VAL, v_sh = D_VAL, v_sb = (int64_t)Skv * v_ss;"
                 if v_seq else
                 "int64_t v_ss = D_VAL, v_sh = (int64_t)Skv * D_VAL, v_sb = (int64_t)Hkv * v_sh;")
    do_strides = ("int64_t do_ss = (int64_t)Hq * D_VAL, do_sh = D_VAL, do_sb = (int64_t)Sq * do_ss;"
                  if eff_do_seq else
                  "int64_t do_ss = D_VAL, do_sh = (int64_t)Sq * D_VAL, do_sb = (int64_t)Hq * do_sh;")
    return f"""
int B = (int)in0->shape[0];
int Sq = (int){q_s};
int Hq = (int){q_h};
int Skv = (int){k_s};
int Hkv = (int){k_h};
constexpr int D_VAL = {int(head_dim)};
constexpr bool CAUSAL_VAL = {'true' if causal else 'false'};
float scale_val = {float(scale)!r}f;
{q_strides}
{k_strides}
{v_strides}
{do_strides}
int total_rows = B * Hq * Sq;
int pre_blocks = (total_rows + 31) / 32;
if (pre_blocks > 0) {{
    jt_fa2_bwd_preprocess<in0_type><<<pre_blocks, 256>>>(
        in3_p, in4_p, out3_p, B, Hq, Sq, D_VAL,
        q_sb, q_sh, q_ss, do_sb, do_sh, do_ss);
    int m_tiles = (Sq + 63) / 64;
    int n_tiles = (Skv + 63) / 64;
    constexpr bool SPLIT_LSE_VAL = {'true' if split_lse else 'false'};
    size_t smem_dq = (size_t)(4 * 64 * D_VAL * sizeof(in0_type));
    size_t smem_dkv = smem_dq + (SPLIT_LSE_VAL ? 192 : 128) * sizeof(float);
    jt_fa2_bwd_dkv_kernel<in0_type, D_VAL, CAUSAL_VAL, SPLIT_LSE_VAL><<<dim3(B * Hkv, n_tiles), 128, smem_dkv>>>(
        in0_p, in1_p, in2_p, in4_p, in5_p, out3_p, out1_p, out2_p,
        B, Hq, Hkv, Sq, Skv,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        do_sb, do_sh, do_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        scale_val);
    jt_fa2_bwd_dq_kernel<in0_type, D_VAL, CAUSAL_VAL, SPLIT_LSE_VAL><<<dim3(B * Hq, m_tiles), 128, smem_dq>>>(
        in0_p, in1_p, in2_p, in4_p, in5_p, out3_p, out0_p,
        B, Hq, Hkv, Sq, Skv,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        do_sb, do_sh, do_ss,
        q_sb, q_sh, q_ss,
        scale_val);
}}
CHECK(0 == cudaGetLastError());
"""


def _fa2_unpacked_backward(query, key, value, out, grad_out, stats, scale, causal, layout):
    b, hq, sq, d = _logical(query, layout & _Q)
    query = _align16_contiguous(query)
    key = _align16_contiguous(key)
    value = _align16_contiguous(value)
    out = _align16_contiguous(out)
    stats = _align16_contiguous(stats)
    grad_out, do_seq = _resolve_logical_grad_out(grad_out, b, hq, sq, d)
    dq, dk, dv, _ = jt.code(
        [query.shape, key.shape, value.shape, (b, hq, sq)],
        [query.dtype, key.dtype, value.dtype, "float32"],
        [query, key, value, out, grad_out, stats],
        cuda_header=_FA2_BWD_HEADER,
        cuda_src=_fa2_unpacked_bwd_source(scale, bool(causal), int(layout), d, do_seq=do_seq, split_lse=(len(stats.shape) == 4 and int(stats.shape[3]) == 2)),
    )
    return dq, dk, dv


def _to_physical_view(tensor, seq_major):
    """Zero-copy [b, h, s, d] -> [b, s, h, d] view for seq-major storage."""
    if not seq_major:
        return tensor
    # Fast path: unwrap tape -> 1-hop (0, 2, 1, 3) transpose view directly
    # without constructing an extra TransposeOp in the execution graph.
    if tensor._producer_name() == "tape":
        inp = tensor._input(0)
        if inp is not None:
            if inp._transpose_view_axes() == _TRANSPOSE_0213:
                src = inp._transpose_view_source()
                if (src is not None and src._storage_is_contiguous()
                        and not src._storage_offset() and not inp._storage_offset()):
                    ts = tensor.shape
                    ss = src.shape
                    if (len(ss) == 4 and ss[0] == ts[0] and ss[1] == ts[2]
                            and ss[2] == ts[1] and ss[3] == ts[3]
                            and (src.dtype is tensor.dtype or src.dtype == tensor.dtype)
                            and src.placement_backend == tensor.placement_backend
                            and (src.device_id < 0 or tensor.device_id < 0 or src.device_id == tensor.device_id)):
                        return src
            phys, ok = _physical(inp)
            if ok and phys._storage_is_contiguous():
                return phys
    view = jt.ops.transpose(tensor, _TRANSPOSE_0213)
    if view._storage_is_contiguous():
        return view
    return view


def _input_guards(query, key, value):
    return tuple((weakref.ref(t), t._saved_storage_version()[2])
                 for t in (query, key, value))


def _saved_physical_input(saved, guard):
    var_id, storage, version = saved._saved_storage_version()
    if version == guard[1]:
        return saved
    holder = guard[0]()
    if holder is not None and holder.var_ptr != saved.var_ptr:
        # assign() increments the old version even when it just replaces the
        # holder. Only that single increment on disjoint storage is benign.
        if (version == guard[1] + 1 and storage != holder._saved_storage_version()[1]
                and saved.is_finished):
            return saved._storage_data_alias()
    raise RuntimeError(
        f"one of the variables needed for gradient computation has been modified by an inplace operation; "
        f"saved Var {var_id} read by _CudnnAttention"
    )


class _CudnnAttention(jt.Function):
    """Fused attention saving per-row softmax stats (natural LSE or D=64 split (m_natural, log2_lsum)) for backward."""

    # One-shot Function context: skip Module.__init__ dict allocations.
    def __init__(self):
        pass

    # Accepts logical `[b, h, s, d]` inputs (or packed `[b, s, 3, h, d]` when
    # `layout & _PACKED_QKV`) and returns logical `[b, h, s, d]` output directly
    # so backward receives logical `[b, h, s, d]` grad_out with zero outer
    # differentiable transpose node.
    def execute(self, query, key, value, bias=None, scale=None, causal=False, layout=0):
        pre = getattr(self, "_pre_fast", None)
        if pre is not None:
            q_phys, k_phys, v_phys, scale, causal, layout, b, h, sq, hk, skv, d, is_bf16 = pre
            self._pre_fast = None
            self.scale, self.causal, self.layout = scale, causal, layout
            q_seq = bool(layout & _Q)
            k_seq = bool(layout & _K)
            v_seq = bool(layout & _V)
            dev = getattr(q_phys, "device_id", -1)
            has_cudnn = _library() is not None
            bwd_d128_ok = (
                d == 128 and _fa2_ampere_ada_available(dev)
                and sq > 0 and skv > 0
                and (skv + 63) // 64 <= 65535
                and b * h <= 0x7fffffff
                and (max(sq, skv) + 15) // 16 <= 0x7fffffff
            )
            self._bwd_fast_d64 = None
            if (d == 64 and _native_fa2_bf16_d64_train_supported(
                    d, is_bf16, dev, b, h, sq, hk, skv, scale,
                    layout=layout, has_cudnn=has_cudnn)):
                fn = _FA2_D64_FWD_STATS[0]
                if fn is None:
                    from .flash_attention_cuda import _bf16_mma_fa2_d64_forward_with_stats as fn
                    _FA2_D64_FWD_STATS[0] = fn
                out, stats = fn(q_phys, k_phys, v_phys, scale, causal, q_seq, k_seq, v_seq)
                self._bwd_fast_d128 = None
                self._bwd_fast_d64 = (b, h, sq, hk, skv, q_seq, k_seq, v_seq)
            elif (is_bf16 and bwd_d128_ok
                    and sq >= 128 and skv >= 128 and b * h * ((sq + 31) // 32) >= 96
                    and b * h * ((sq + 31) // 32) <= 0x7fffffff
                    and b * h * sq * 128 < (1 << 30) and b * hk * skv * 128 < (1 << 30)):
                efn = _FA2_EAGER_FWD[0]
                if efn is None:
                    from .fa2_bwd_cuda import (
                        fa2_d128_eager_fwd_bf16 as efn,
                        _plain_tensor_type as ptfn,
                    )
                    _FA2_EAGER_FWD[0] = efn
                    _FA2_PLAIN_TYPE[0] = ptfn
                eager_res = efn(
                    q_phys, k_phys, v_phys, scale, causal,
                    q_seq, k_seq, v_seq, q_seq, True,
                    _FA2_PLAIN_TYPE[0](query), (b, h, sq, hk, skv),
                )
                if eager_res is not None:
                    out, stats = eager_res
                    out.start_grad()
                    self._bwd_fast_d128 = (b, h, sq, hk, skv, q_seq, k_seq, v_seq)
                    self._fast_3arg = True
                    self.saved = (q_phys, k_phys, v_phys, out, stats, None, None, None, False)
                    return out._storage_permute(_TRANSPOSE_0213) if q_seq else out
                fn = _FA2_WIDE_FWD_STATS[0]
                if fn is None:
                    from .flash_attention_cuda import _bf16_mma_fa2_wide_forward_with_stats as fn
                    _FA2_WIDE_FWD_STATS[0] = fn
                out, stats = fn(q_phys, k_phys, v_phys, scale, causal, q_seq, k_seq, v_seq)
                self._bwd_fast_d128 = (b, h, sq, hk, skv, q_seq, k_seq, v_seq)
            else:
                out, stats = _forward(q_phys, k_phys, v_phys, scale, causal, True, None, layout, aligned=True)
                self._bwd_fast_d128 = (
                    (b, h, sq, hk, skv, q_seq, k_seq, v_seq) if bwd_d128_ok else None
                )
            self._fast_3arg = True
            self.saved = (q_phys, k_phys, v_phys, out, stats, None, None, None, False)
            return out._storage_permute(_TRANSPOSE_0213) if q_seq else out

        self._fast_3arg = False
        self._saved_phys_guards = False
        self._bwd_fast_d128 = None
        self._bwd_fast_d64 = None
        self.scale, self.causal, self.layout = scale, causal, layout
        if layout & _PACKED_QKV:
            query = _align16_contiguous(query)
            if (_fa2_packed_bwd_supported(query, bias)
                    and _supported(query, query, scale, causal, True, bias, _PACKED_QKV)):
                out, stats = _forward(query, query, query, scale, causal, True, bias, _PACKED_QKV)
                self.saved = (query, None, None, out, stats, bias, query.shape, query.dtype, True)
                return jt.ops.transpose(out, _TRANSPOSE_0213)
            b, s, _, h, d = (int(x) for x in query.shape)
            q, k, v = jt.code(
                [(b, s, h, d), (b, s, h, d), (b, s, h, d)],
                [query.dtype, query.dtype, query.dtype],
                [query],
                cuda_src=_UNPACK_QKV_SRC,
            )
            inner_layout = _Q | _K | _V
            out, stats = _forward(q, k, v, scale, causal, True, bias, inner_layout)
            self.saved = (q, k, v, out, stats, bias, query.shape, query.dtype, False)
            return jt.ops.transpose(out, _TRANSPOSE_0213)
        q_seq = bool(layout & _Q)
        k_seq = bool(layout & _K)
        v_seq = bool(layout & _V)
        query = _align16_contiguous(_to_physical_view(query, q_seq))
        key = _align16_contiguous(_to_physical_view(key, k_seq))
        value = _align16_contiguous(_to_physical_view(value, v_seq))
        out = None
        if (bias is None and not (layout & (_PACKED_QKV | _PACKED_KV | _DENSE_OUTPUT))
                and _fast_dtype_name(query.dtype) == "bfloat16"):
            d_q = query.shape[3]
            if d_q == 64:
                b, h, sq, d = _logical(query, q_seq)
                _, hk, skv, _ = _logical(key, k_seq)
                if _native_fa2_bf16_d64_train_supported(
                        d, True, getattr(query, "device_id", -1), b, h, sq, hk, skv, float(scale),
                        bias=bias, layout=layout, has_cudnn=(_library() is not None)):
                    fn = _FA2_D64_FWD_STATS[0]
                    if fn is None:
                        from .flash_attention_cuda import _bf16_mma_fa2_d64_forward_with_stats as fn
                        _FA2_D64_FWD_STATS[0] = fn
                    out, stats = fn(query, key, value, scale, causal, q_seq, k_seq, v_seq)
            elif d_q == 128 and _fa2_ampere_ada_available(getattr(query, "device_id", -1)):
                b, h, sq, d = _logical(query, q_seq)
                _, hk, skv, _ = _logical(key, k_seq)
                if (sq >= 128 and skv >= 128 and hk > 0 and (h % hk) == 0
                        and (skv + 63) // 64 <= 65535
                        and b * h * ((sq + 31) // 32) >= 96
                        and b * h * ((sq + 31) // 32) <= 0x7fffffff
                        and query.numel() < (1 << 30)
                        and key.numel() < (1 << 30)
                        and value.numel() < (1 << 30)):
                    efn = _FA2_EAGER_FWD[0]
                    if efn is None:
                        from .fa2_bwd_cuda import (
                            fa2_d128_eager_fwd_bf16 as efn,
                            _plain_tensor_type as ptfn,
                        )
                        _FA2_EAGER_FWD[0] = efn
                        _FA2_PLAIN_TYPE[0] = ptfn
                    eager_res = efn(
                        query, key, value, scale, causal,
                        q_seq, k_seq, v_seq, q_seq, True,
                        _FA2_PLAIN_TYPE[0](query), (b, h, sq, hk, skv),
                    )
                    if eager_res is not None:
                        out, stats = eager_res
                        out.start_grad()
                        self._physical_versions = _input_guards(query, key, value)
                        self._saved_phys_guards = True
                        self.saved = (query._alias(), key._alias(), value._alias(), out, stats, bias, None, None, False)
                        return out._storage_permute(_TRANSPOSE_0213) if q_seq else out
                    fn = _FA2_WIDE_FWD_STATS[0]
                    if fn is None:
                        from .flash_attention_cuda import _bf16_mma_fa2_wide_forward_with_stats as fn
                        _FA2_WIDE_FWD_STATS[0] = fn
                    out, stats = fn(query, key, value, scale, causal, q_seq, k_seq, v_seq)
        if out is None:
            out, stats = _forward(query, key, value, scale, causal, True, bias, layout, aligned=True)
        # Store physical-input guards in a dedicated slot so subclasses such as
        # _CudnnRoundedAttention keep their logical-input _saved_versions intact.
        self._physical_versions = _input_guards(query, key, value)
        self._saved_phys_guards = True
        self.saved = (query._alias(), key._alias(), value._alias(), out, stats, bias, None, None, False)
        return jt.ops.transpose(out, _TRANSPOSE_0213) if q_seq else out

    def grad(self, grad_out):
        query, key, value, out, stats, bias, qkv_shape, qkv_dtype, direct_packed = self.saved
        if grad_out.dtype is not query.dtype and grad_out.dtype != query.dtype:
            grad_out = grad_out.cast(query.dtype)
        if self._fast_3arg:
            guards = self._saved_versions
            query = _saved_physical_input(query, guards[0])
            key = _saved_physical_input(key, guards[1])
            value = _saved_physical_input(value, guards[2])
        elif getattr(self, '_saved_phys_guards', False):
            guards = self._physical_versions
            query = _saved_physical_input(query, guards[0])
            key = _saved_physical_input(key, guards[1])
            value = _saved_physical_input(value, guards[2])
        fast_d128 = self._bwd_fast_d128
        if fast_d128 is not None:
            b, h, sq, hk, skv, q_seq, k_seq, v_seq = fast_d128
            if grad_out._storage_is_contiguous() and not grad_out._storage_offset():
                go_phys, do_seq = grad_out, False
            else:
                go_phys, do_seq = _fast_training_phys_resolve(grad_out, (b, h, sq, 128), query.dtype)
                if go_phys is None:
                    go_phys, do_seq = _resolve_logical_grad_out(grad_out, b, h, sq, 128)
            fn = _FA2_D128_BWD[0]
            if fn is None:
                from .fa2_bwd_cuda import fa2_d128_backward as fn
                _FA2_D128_BWD[0] = fn
            grad_query, grad_key, grad_value = fn(
                query, key, value, out, go_phys, stats, self.scale, self.causal,
                q_seq, k_seq, v_seq, do_seq, dims=(b, h, sq, hk, skv))
            if q_seq:
                grad_query = grad_query._storage_permute(_TRANSPOSE_0213)
            if k_seq:
                grad_key = grad_key._storage_permute(_TRANSPOSE_0213)
            if v_seq:
                grad_value = grad_value._storage_permute(_TRANSPOSE_0213)
            return grad_query, grad_key, grad_value
        fast_d64 = getattr(self, "_bwd_fast_d64", None)
        if fast_d64 is not None:
            b, h, sq, hk, skv, q_seq, k_seq, v_seq = fast_d64
            if grad_out._storage_is_contiguous() and not grad_out._storage_offset():
                go_phys, do_seq = grad_out, False
            else:
                go_phys, do_seq = _fast_training_phys_resolve(grad_out, (b, h, sq, 64), query.dtype)
                if go_phys is None:
                    go_phys, do_seq = _resolve_logical_grad_out(grad_out, b, h, sq, 64)
            grad_query, grad_key, grad_value, _ = jt.code(
                [query.shape, key.shape, value.shape, (b, h, sq)],
                [query.dtype, key.dtype, value.dtype, "float32"],
                [query, key, value, out, go_phys, stats],
                cuda_header=_FA2_BWD_HEADER,
                cuda_src=_fa2_unpacked_bwd_source(self.scale, bool(self.causal), int(self.layout), 64, do_seq=do_seq, split_lse=(len(stats.shape) == 4 and int(stats.shape[3]) == 2)),
            )
            if q_seq:
                grad_query = grad_query._storage_permute(_TRANSPOSE_0213)
            if k_seq:
                grad_key = grad_key._storage_permute(_TRANSPOSE_0213)
            if v_seq:
                grad_value = grad_value._storage_permute(_TRANSPOSE_0213)
            return grad_query, grad_key, grad_value
        layout = self.layout
        if layout & _PACKED_QKV:
            if direct_packed:
                dqkv = _fa2_packed_backward(query, out, grad_out, stats, self.scale, self.causal)
                return dqkv, None, None, None, None, None, None
            b, s, _, h, d = (int(x) for x in qkv_shape)
            go_phys, do_seq = _resolve_logical_grad_out(grad_out, b, h, s, d)
            inner_layout = _Q | _K | _V
            if not do_seq:
                cand = inner_layout | _DO_FLIP
                if _supported(query, key, self.scale, self.causal, True, bias, cand):
                    inner_layout = cand
                else:
                    go_phys = _align16_contiguous(jt.ops.transpose(grad_out, _TRANSPOSE_0213))
            dq, dk, dv = _backward(
                query, key, value, out, go_phys, stats, self.scale, self.causal,
                inner_layout, bias, aligned=True)
            dqkv = jt.code(qkv_shape, qkv_dtype, [dq, dk, dv], cuda_src=_PACK_DQKV_SRC)
            return dqkv, None, None, None, None, None, None
        q_seq = bool(layout & _Q)
        k_seq = bool(layout & _K)
        v_seq = bool(layout & _V)
        if _fa2_d128_bwd_supported(query, key, value, bias, layout):
            b, h, sq, d = _logical(query, q_seq)
            _, hk, skv, _ = _logical(key, k_seq)
            go_phys, do_seq = _resolve_logical_grad_out(grad_out, b, h, sq, d)
            fn = _FA2_D128_BWD[0]
            if fn is None:
                from .fa2_bwd_cuda import fa2_d128_backward as fn
                _FA2_D128_BWD[0] = fn
            grad_query, grad_key, grad_value = fn(
                query, key, value, out, go_phys, stats, self.scale, self.causal,
                q_seq, k_seq, v_seq, do_seq, dims=(b, h, sq, hk, skv))
        elif _fa2_unpacked_bwd_supported(query, key, value, bias, layout):
            grad_query, grad_key, grad_value = _fa2_unpacked_backward(
                query, key, value, out, grad_out, stats, self.scale, self.causal, layout)
        else:
            b, h, sq, d = _logical(query, q_seq)
            go_phys, do_seq = _resolve_logical_grad_out(grad_out, b, h, sq, d)
            bwd_layout = layout
            if do_seq != q_seq:
                cand_layout = layout | _DO_FLIP
                if _supported(query, key, self.scale, self.causal, True, bias, cand_layout):
                    bwd_layout = cand_layout
                else:
                    go_phys = _align16_contiguous(
                        jt.ops.transpose(grad_out, _TRANSPOSE_0213) if q_seq else grad_out)
            grad_query, grad_key, grad_value = _backward(
                query, key, value, out, go_phys, stats, self.scale, self.causal,
                bwd_layout, bias, aligned=True)
        if q_seq:
            grad_query = (grad_query._storage_permute(_TRANSPOSE_0213)
                          if grad_query.is_finished else jt.ops.transpose(grad_query, _TRANSPOSE_0213))
        if k_seq:
            grad_key = (grad_key._storage_permute(_TRANSPOSE_0213)
                        if grad_key.is_finished else jt.ops.transpose(grad_key, _TRANSPOSE_0213))
        if v_seq:
            grad_value = (grad_value._storage_permute(_TRANSPOSE_0213)
                          if grad_value.is_finished else jt.ops.transpose(grad_value, _TRANSPOSE_0213))
        if self._fast_3arg:
            return grad_query, grad_key, grad_value
        return grad_query, grad_key, grad_value, None, None, None, None


class _CudnnRoundedAttention(_CudnnAttention):
    """CuDNN forward with a native composite backward for short BF16 calls.

    CuDNN rounds the scaled dS before its GEMMs; Torch Flash rounds dS first
    and scales the FP32 GEMM results. Reuse the canonical native attention
    gradient with that rounding boundary, rather than claiming the CuDNN
    fused backward satisfies the stricter Torch gradient budget.
    """

    def _run_call(self, query, key, value, *args, **kw):
        # Keep the original graph and values when a caller rebinds its holder.
        self._saved_versions = _input_guards(query, key, value)
        self.inputs = (query._alias(), key._alias(), value._alias())
        return super()._run_call(query, key, value, *args, **kw)

    def grad(self, grad_out):
        from jittor.nn.functional.attention import (
            _attention_gradients, _attention_probabilities,
        )

        def logical_q(tensor):
            return tensor.transpose(0, 2, 1, 3) if self.layout & _Q else tensor

        query, key, value = map(_saved_physical_input, self.inputs, self._saved_versions)
        out = logical_q(self.saved[3])
        with jt.flag_scope(amp_reg=0):
            probabilities = _attention_probabilities(query, key, None, False, self.scale)
            gradients = _attention_gradients(
                query, key, value, probabilities, grad_out, self.scale,
                rounded_output=out)
        return tuple(gradients) + (None, None, None, None)


def _mask_bias(attn_mask, query_dims, key_dims, dtype):
    """The mask as a float32 [b or 1, h or 1, Lq, Lk] bias, or None to decline.

    `query_dims` and `key_dims` are the logical [b, h, s, d] shapes.
    """
    shape = tuple(int(size) for size in attn_mask.shape)
    if len(shape) < 1 or len(shape) > 4:
        return None
    shape = (1,) * (4 - len(shape)) + shape
    batch, heads, query_length = query_dims[:3]
    target = (batch, heads, query_length, key_dims[2])
    if any(size not in (1, full) for size, full in zip(shape, target)):
        return None
    shape = shape[:2] + target[2:]
    original = (1,) * (4 - len(attn_mask.shape)) + tuple(attn_mask.shape)
    mask = attn_mask.reshape(original).broadcast(shape)
    if _jittor_dtype_name(mask.dtype) == "bool":
        negative = jt.array(float("-inf")).float32().broadcast(shape)
        return jt.ternary(mask, jt.zeros(shape, "float32"), negative)
    if "float" not in _jittor_dtype_name(mask.dtype):
        return None
    # Match the softmax compute domain. Casting a float32 -1e9 padding
    # bias to half would turn a finite value into an infinity.
    return mask.float32()


def _accuracy_admitted(query):
    # Executable cuDNN graphs are not necessarily accurate enough: BF16
    # small-head attention exceeded the public output/gradient budgets.
    # Keep that whole head-width domain on FP32 opmath, including inference
    # and GQA. This is an accuracy policy, not a cuDNN hardware limitation.
    return not (_jittor_dtype_name(query.dtype) == "bfloat16"
                and len(query.shape) == 4 and int(query.shape[-1]) < 32)


def _reduced_precision_admitted(query, key, value, attn_mask, dropout_p, is_causal):
    # Match the native probability rounding of fused Torch SDPA for short,
    # unmasked BF16 attention. Native callers retain FP32 opmath by default.
    # A single key has exactly zero Q/K derivatives; keep that exact math
    # path rather than introducing fused cancellation residuals.
    shapes = [tuple(t.shape) for t in (query, key, value)]
    return (
        attn_mask is None and float(dropout_p or 0.0) == 0.0 and not is_causal
        and all(len(shape) == 4 for shape in shapes)
        and all(_jittor_dtype_name(t.dtype) == "bfloat16" for t in (query, key, value))
        and shapes[0][:2] == shapes[1][:2] == shapes[2][:2]
        and shapes[0][0] > 0 and shapes[0][1] > 0
        and shapes[1] == shapes[2]
        and shapes[0][-1] == shapes[1][-1] in (8, 16, 24)
        and 0 < shapes[0][-2] <= 64 and 1 < shapes[1][-2] <= 64
    )


def _cudnn_fused_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                           is_causal=False, scale=None, *, grouped=False,
                           allow_reduced_precision=False, enable_gqa=False,
                           optimize_inference=False):
    """Run attention through cuDNN, or return None to decline.

    ``grouped``: `key` and `value` may have fewer heads than `query`, each
    shared by a group of query heads, which cuDNN reads in place.
    """
    if float(dropout_p or 0.0) != 0.0:
        return None
    # cuDNN can overflow the base-2 scale before centering finite logits.
    # Decline before the dense shortcut, just like the generated FA2 kernels.
    if scale is not None and abs(float(scale)) * 1.4426950408889634 > 3.4028234663852886e38:
        return None
    query_shape = query.shape
    if (optimize_inference and attn_mask is None and not is_causal
            and len(query_shape) == 4 and query_shape[3] >= 32
            and _DENSE_ATTENTION_CODE is not None):
        output = _DENSE_ATTENTION_CODE(
            query, key, value, scale, grouped or enable_gqa, _prepare_dense_attention)
        if output is not None:
            return output
    key_shape, value_shape = key.shape, value.shape
    if len(query_shape) != 4 or len(key_shape) != 4 or len(value_shape) != 4:
        return None
    if tuple(key_shape) != tuple(value_shape) or query_shape[0] != key_shape[0] \
            or query_shape[3] != key_shape[3]:
        return None
    # Equal head counts through `nn.fused_attention`: it has no enable_gqa, so
    # a mismatch there is the caller's error to raise on the path below.
    heads, key_heads = int(query_shape[1]), int(key_shape[1])
    if key_heads != heads and not ((grouped or enable_gqa) and key_heads > 0 and heads % key_heads == 0):
        return None
    q_dt = query.dtype
    dtype = _jittor_dtype_name(q_dt)
    if dtype not in _DTYPES:
        return None
    if key.dtype is not q_dt and _jittor_dtype_name(key.dtype) != dtype:
        return None
    if value.dtype is not q_dt and _jittor_dtype_name(value.dtype) != dtype:
        return None
    reduced_precision = False
    if not _accuracy_admitted(query):
        reduced_precision = allow_reduced_precision and _reduced_precision_admitted(
            query, key, value, attn_mask, dropout_p, is_causal)
        if not reduced_precision:
            return None
    training = _output_requires_grad(query, key, value)
    if training:
        _guard_training_determinism()
        if jt.core.backend_deterministic_algorithms_enabled():
            return None
    if attn_mask is not None:
        if _output_requires_grad(attn_mask):
            return None
        from jittor._runtime import step_capture
        # Backward mask admission checks whether finite row offsets absorb
        # log(Lk) via a host readback; decline during capture when training.
        # Inference mask preparation is pure device graph ops and capture-safe.
        if step_capture.tracing() and training:
            return None
    if (optimize_inference and not training and not is_causal and query.shape[3] > 0
            and 0 < query.shape[2] <= 32 and key.shape[2] >= 256):
        from .split_kv_attention_cuda import split_kv_attention

        split_scale = float(scale) if scale is not None else float(query.shape[3]) ** -0.5
        out = split_kv_attention(query, key, value, attn_mask, split_scale)
        if out is not None:
            return out
    scale = float(scale) if scale is not None else float(query_shape[3]) ** -0.5
    library = _library()
    native_fa2_train = (
        training and attn_mask is None and not reduced_precision
        and _native_fa2_bf16_d64_train_supported(
            int(query_shape[3]), dtype == "bfloat16", getattr(query, "device_id", -1),
            int(query_shape[0]), heads, int(query_shape[2]), key_heads, int(key_shape[2]),
            scale, has_cudnn=(library is not None))
    )
    if library is None and not native_fa2_train:
        return None
    io_bias = (library is not None) and attn_mask is not None and _bias_uses_io_dtype(library)
    if io_bias and _jittor_dtype_name(attn_mask.dtype) not in ("bool", dtype):
        # The public mask may carry more precision than Q/K/V.
        return None
    if (optimize_inference and not training and attn_mask is None and not is_causal
            and dtype == "bfloat16" and min(query_shape[2], key_shape[2]) >= 256
            and jt.flags.keep_graph == 2):
        tensors = (query, key, value)
        pending = tuple(_pending_sequence_input(tensor) for tensor in tensors)
        if any(tensor is not None for tensor in pending):
            physical = tuple((source, True) if source is not None else _physical(tensor)
                             for tensor, source in zip(tensors, pending))
            operands = tuple(tensor for tensor, _ in physical)
            layout = sum(bit for bit, (_, seq_major) in zip((_Q, _K, _V), physical) if seq_major)
            for mode in (layout | _TUNE_FORWARD, layout):
                if _supported(*operands[:2], scale, False, False, layout=mode):
                    out = _forward(*operands, scale, False, False, layout=mode)[0]
                    return out.transpose(0, 2, 1, 3) if layout & _Q else out
    if (optimize_inference and not training and attn_mask is None and not is_causal
            and dtype == "float16" and min(query_shape[2], key_shape[2]) >= 256
            and jt.flags.keep_graph == 2):
        operands = tuple(_pending_sequence_input(tensor) for tensor in (query, key, value))
        if all(tensor is not None for tensor in operands):
            layout = _Q | _K | _V | _TUNE_FORWARD
            if (_supported(*operands[:2], scale, False, False, layout=layout)
                    and _supported(*operands[:2], scale, False, False,
                                   layout=layout | _DENSE_OUTPUT)):
                out = _forward(*operands, scale, False, False, layout=layout | _DENSE_OUTPUT)[0]
                out._jt_attention_output_layout = (
                    operands, tuple(map(_version, operands)), _version(out), scale, layout)
                return out
    orig_query, orig_key, orig_value = query, key, value
    q_phys, q_seq = _physical(query, allow_pending=not training)
    q_own_contig = q_seq and q_phys._storage_is_contiguous() and int(q_phys.numel()) == int(query.numel())
    packed_qkv = (None if training or query_shape != key_shape or q_own_contig
                  else _packed_qkv_view(query, key, value))
    used_pending = False
    if packed_qkv is not None:
        query = key = value = packed_qkv
        q_seq = k_seq = v_seq = True
        layout = _PACKED_QKV
    else:
        query = q_phys
        k_phys, k_seq = _physical(key, allow_pending=not training)
        k_own_contig = k_seq and k_phys._storage_is_contiguous() and int(k_phys.numel()) == int(key.numel())
        packed_kv = None if training or k_own_contig else _packed_kv_view(key, value)
        if packed_kv is not None:
            key = value = packed_kv
            k_seq = v_seq = True
            layout = (_Q if q_seq else 0) | _PACKED_KV
            used_pending = query is not orig_query and orig_query._is_pending_contiguous()
        else:
            key = k_phys
            value, v_seq = _physical(value, allow_pending=not training)
            layout = (_Q if q_seq else 0) | (_K if k_seq else 0) | (_V if v_seq else 0)
            used_pending = any(
                cur is not orig and orig._is_pending_contiguous()
                for cur, orig in ((query, orig_query), (key, orig_key), (value, orig_value))
            )

    def logical(out):
        # The output is laid out as the query is; hand it back as the
        # [b, h, s, d] view the caller asked for.
        return jt.ops.transpose(out, (0, 2, 1, 3)) if q_seq else out

    if attn_mask is None:
        if not training and min(_logical(query, q_seq)[2], _logical(key, k_seq)[2]) >= 256:
            from jittor._runtime.step_capture import tracing

            # Fixed-shape graph replay amortizes cuDNN's one-time search.
            # Check the bounded set of plans before building the tuned op.
            tuned_layout = layout | _TUNE_FORWARD
            if tracing() and _supported(query, key, scale, is_causal, False, layout=tuned_layout):
                return logical(_forward(query, key, value, scale, bool(is_causal), False,
                                        layout=tuned_layout)[0])
        if not native_fa2_train and not _supported(query, key, scale, is_causal, training, layout=layout):
            if layout & _PACKED_KV or used_pending:
                query, q_seq = _physical(orig_query)
                key, k_seq = _physical(orig_key)
                value, v_seq = _physical(orig_value)
                layout = (_Q if q_seq else 0) | (_K if k_seq else 0) | (_V if v_seq else 0)
                if not _supported(query, key, scale, is_causal, training, layout=layout):
                    return None
            else:
                return None
        if training:
            if library is not None and not reduced_precision and not q_own_contig and query_shape == key_shape:
                packed_train = _packed_qkv_root_for_training(orig_query, orig_key, orig_value)
                if packed_train is not None and _supported(
                        query, key, scale, is_causal, True, layout=_Q | _K | _V):
                    return _CudnnAttention.apply(
                        packed_train, None, None, None, scale, bool(is_causal),
                        _PACKED_QKV)
            implementation = _CudnnRoundedAttention if reduced_precision else _CudnnAttention
            return implementation.apply(
                orig_query, orig_key, orig_value, None, scale, bool(is_causal), layout)
        return logical(_forward(query, key, value, scale, bool(is_causal), False,
                                layout=layout)[0])
    # Constant masks can use cuDNN's biased backward.
    bias, live = _mask_terms(attn_mask, _logical(query, q_seq), _logical(key, k_seq),
                             query.dtype, bool(is_causal), check_absorbed=training,
                             replace_infinity=not io_bias)
    if bias is None:
        return None
    if not _supported(query, key, scale, is_causal, training, bias, layout):
        if used_pending:
            query, q_seq = _physical(orig_query)
            key, k_seq = _physical(orig_key)
            value, v_seq = _physical(orig_value)
            layout = (_Q if q_seq else 0) | (_K if k_seq else 0) | (_V if v_seq else 0)
            if not _supported(query, key, scale, is_causal, training, bias, layout):
                return None
        else:
            return None
    if io_bias:
        bias = _cast_io_bias(bias, query.dtype)
    if training:
        out = _CudnnAttention.apply(orig_query, orig_key, orig_value, bias, scale, bool(is_causal), layout)
        return jt.ternary(live.broadcast(out.shape), out, jt.zeros_like(out))
    out = _forward(query, key, value, scale, bool(is_causal), False, bias, layout)[0]
    # Empty rows were made safe before cuDNN computes statistics. This masks
    # their outputs and upstream gradients to zero in the kernel's layout.
    if q_seq:
        live = live._storage_permute(_TRANSPOSE_0213)
    return logical(jt.ternary(live.broadcast(out.shape), out, jt.zeros_like(out)))


#: What the last mask was turned into: (key, mask, bias, live rows). One
#: entry, dropped before the next mask's bias is built, so two are never
#: alive at once: a step builds one mask and the next step a new one.
_MASK_TERMS = []


def _cast_io_bias(bias, dtype):
    from jittor._runtime import step_capture
    cap = step_capture._ACTIVE
    if cap is None:
        return bias.cast(dtype)
    key = ("io", bias.var_ptr, _jittor_dtype_name(dtype))
    cached = cap.mask_terms.get(key)
    if cached is not None and cached[0] is bias:
        return cached[1]
    casted = bias.cast(dtype)
    cap.mask_terms[key] = (bias, casted)
    return casted


def _mask_terms(attn_mask, query_dims, key_dims, dtype, causal=False, *,
                check_absorbed=True, replace_infinity=True):
    """The additive bias for `attn_mask` and which query rows keep a key.

    Built once per mask, not once per layer. A decoder hands every layer the
    same mask, and Transformers' SDPA wrapper slices it for each one
    (``attention_mask[:, :, :, :kv_len]``) -- a new view of the same data
    every time. Turning it into a bias and scanning it for fully masked rows
    in each of Qwen3-0.6B's 28 layers was 2.1 ms of a 27 ms prefill, the
    whole difference to PyTorch, and eight more graph nodes per layer per
    decoded token. A view is recognised by the Var it views and where in it
    it looks; anything else only by being the same object.
    """
    from jittor._runtime import step_capture
    cap = step_capture._ACTIVE
    tracing = step_capture.tracing()
    base = attn_mask._view_base_id() if attn_mask._is_view() else -1
    storage_ver = tuple(attn_mask._saved_storage_version()[1:])
    key = (base, attn_mask.var_ptr if base < 0 else 0, storage_ver,
           bool(causal), bool(check_absorbed), bool(replace_infinity),
           tuple(attn_mask.shape), attn_mask._storage_offset(),
           tuple(attn_mask._storage_strides()), _jittor_dtype_name(attn_mask.dtype),
           _jittor_dtype_name(dtype), tuple(query_dims), tuple(key_dims))
    if cap is not None:
        entry = cap.mask_terms.get(key)
        if entry is not None and (base >= 0 or entry[0] is attn_mask):
            return entry[1], entry[2]
    elif not tracing:
        for entry in _MASK_TERMS:
            if entry[0] == key and (base >= 0 or entry[1] is attn_mask):
                return entry[2], entry[3]
        _MASK_TERMS.clear()
    # Bias and saved statistics have a float32 ABI, independent of an
    # outer autocast preference.
    with jt.flag_scope(amp_reg=0):
        bias = _mask_bias(attn_mask, query_dims, key_dims, dtype)
        if bias is None:
            return None, None
        effective = bias
        if causal:
            hidden = jt.triu(jt.ones((query_dims[2], key_dims[2]), dtype="bool"), diagonal=1)
            negative = jt.array(float("-inf")).float32().broadcast(bias.shape)
            effective = jt.ternary(hidden, negative, bias)
        top = effective.max([-1], keepdims=True)
        live = jt.logical_not(jt.isinf(top) & (top < 0))
        def _mask_flag(expr):
            if cap is not None:
                return step_capture.guarded_predicate(expr)
            return bool(expr.item())

        if check_absorbed and key_dims[2] > 1:
            # The fused backward reconstructs exp(score - logsumexp). If a
            # finite row offset absorbs log(Lk) in float32, that subtraction
            # loses its normalizer. Keep the explicit-softmax path for these
            # rows; -inf rows are handled separately below.
            absorbed = jt.isfinite(top) & (top + math.log(key_dims[2]) == top)
            has_absorbed = _mask_flag(absorbed.any())
            if has_absorbed is None or has_absorbed:
                if cap is not None:
                    cap.mask_terms[key] = (attn_mask if base < 0 else None, None, None)
                elif not tracing:
                    _MASK_TERMS.append((key, attn_mask if base < 0 else None, None, None))
                return None, None
        # Preserve the FP32-bias path's finite sentinel. The IO-typed path
        # accepts -inf and can preserve it exactly, including in float16.
        if replace_infinity:
            neg_inf = jt.isinf(bias) & (bias < 0)
            has_neg_inf_row = neg_inf.any(dim=-1, keepdims=True)
            # If a live row has a finite bias <= -1e8 alongside -inf, replacing
            # -inf with -1e9 could let the masked key beat valid entries.
            has_conflict = _mask_flag((live & has_neg_inf_row & (top <= -1e8)).any())
            if has_conflict is None or has_conflict:
                if cap is not None:
                    cap.mask_terms[key] = (attn_mask if base < 0 else None, None, None)
                elif not tracing:
                    _MASK_TERMS.append((key, attn_mask if base < 0 else None, None, None))
                return None, None
            bias = jt.ternary(neg_inf, jt.array(-1e9).float32().broadcast(bias.shape), bias)
        bias = jt.ternary(live, bias, jt.zeros_like(bias))
    if cap is not None:
        cap.mask_terms[key] = (attn_mask if base < 0 else None, bias, live)
    elif not tracing:
        _MASK_TERMS.append((key, attn_mask if base < 0 else None, bias, live))
    return bias, live


def _supports(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, allow_reduced_precision=False, enable_gqa=False):
    return _jittor_dtype_name(query.dtype) in _DTYPES and (
        _accuracy_admitted(query) or (allow_reduced_precision and _reduced_precision_admitted(
            query, key, value, attn_mask, dropout_p, is_causal)))


def _fast_training_phys_resolve(t, shape, dt=None, pb=None, dev=None):
    """Return ``(phys_var, seq_major_flag)`` or ``(None, False)`` for fast verified training route."""
    td = t.__dict__
    if td and (td.get("_jittor_gradient_hooks") or td.get("_backward_hooks")
               or td.get("_retains_grad") or td.get("retains_grad")):
        return None, False
    if t._storage_is_contiguous() and not t._storage_offset():
        return t, False
    if dt is None:
        dt = t.dtype
    if pb is None:
        pb = t.placement_backend
    if dev is None:
        dev = t.device_id
    s0, s1, s2, s3 = shape
    base = t._storage_view_base_object()
    if base is not None and base._storage_is_contiguous():
        bs = base.shape
        if len(bs) == 4 and bs[0] == s0 and bs[1] == s2 and bs[2] == s1 and bs[3] == s3:
            st2 = s1 * s3
            st0 = s2 * st2
            ts = t._storage_strides()
            if (ts[0] == st0 and ts[1] == s3 and ts[2] == st2 and ts[3] == 1
                    and not base._storage_offset() and not t._storage_offset()
                    and (base.dtype is dt or base.dtype == dt)
                    and base.placement_backend == pb
                    and (base.device_id < 0 or dev < 0 or base.device_id == dev)):
                return base, True
    if t._transpose_view_axes() == _TRANSPOSE_0213:
        src = t._transpose_view_source()
        if (src is not None and src._storage_is_contiguous()
                and not src._storage_offset() and not t._storage_offset()):
            ss = src.shape
            if (len(ss) == 4 and ss[0] == s0 and ss[1] == s2
                    and ss[2] == s1 and ss[3] == s3
                    and (src.dtype is dt or src.dtype == dt)
                    and src.placement_backend == pb
                    and (src.device_id < 0 or dev < 0 or src.device_id == dev)):
                return src, True
    return None, False


def _cudnn_fused_attention_verified(query, key, value, is_causal=False, scale=None,
                                    enable_gqa=False, q_shape=None, k_shape=None,
                                    finished=False, q_dt=None, pb=None, dev=None):
    """Fast verified training/inference entry for warm _ROUTES hits (no mask, no dropout)."""
    if _JT_FLAGS_CA.no_grad or not (query.requires_grad or key.requires_grad or value.requires_grad):
        return _cudnn_fused_attention(
            query, key, value, is_causal=is_causal, scale=scale,
            grouped=enable_gqa, enable_gqa=enable_gqa, optimize_inference=True)
    _guard_training_determinism()
    if jt.core.backend_deterministic_algorithms_enabled():
        return None
    if q_shape is None:
        q_shape = query.shape
    if len(q_shape) != 4 or q_shape[3] < 32:
        return _cudnn_fused_attention(
            query, key, value, is_causal=is_causal, scale=scale,
            grouped=enable_gqa, enable_gqa=enable_gqa, optimize_inference=True)
    if k_shape is None:
        k_shape = key.shape
    if q_dt is None:
        q_dt = query.dtype
        pb = query.placement_backend
        dev = query.device_id
    q_phys, q_seq = _fast_training_phys_resolve(query, q_shape, q_dt, pb, dev)
    k_phys, k_seq = _fast_training_phys_resolve(key, k_shape, q_dt, pb, dev)
    v_phys, v_seq = _fast_training_phys_resolve(value, k_shape, q_dt, pb, dev)
    if q_phys is None or k_phys is None or v_phys is None:
        return _cudnn_fused_attention(
            query, key, value, is_causal=is_causal, scale=scale,
            grouped=enable_gqa, enable_gqa=enable_gqa, optimize_inference=True)
    b, h, sq, d = q_shape
    hk, skv = k_shape[1], k_shape[2]
    is_bf16 = (q_dt == _BF16_NANO)
    if (hk <= 0 or (h % hk) != 0 or (not enable_gqa and hk != h)
            or not (is_bf16 or q_dt == _F16_NANO)):
        return _cudnn_fused_attention(
            query, key, value, is_causal=is_causal, scale=scale,
            grouped=enable_gqa, enable_gqa=enable_gqa, optimize_inference=True)
    layout = (_Q if q_seq else 0) | (_K if k_seq else 0) | (_V if v_seq else 0)
    scale_f = float(scale) if scale is not None else float(d) ** -0.5
    # Native SM80+ BF16 D=64 and Ampere/Ada D=128 paths run forward and backward without cuDNN.
    d64_native = _native_fa2_bf16_d64_train_supported(
        d, is_bf16, dev, b, h, sq, hk, skv, scale_f,
        layout=layout, has_cudnn=(_library() is not None))
    d128_native = (
        d == 128 and is_bf16 and _fa2_ampere_ada_available(dev)
        and sq >= 128 and skv >= 128 and (skv + 63) // 64 <= 65535
        and b * h * ((sq + 31) // 32) >= 96
        and b * h * ((sq + 31) // 32) <= 0x7fffffff
        and b * h * sq * 128 < (1 << 30) and b * hk * skv * 128 < (1 << 30)
    )
    if not (d64_native or d128_native):
        if not _supported(q_phys, k_phys, scale_f, is_causal, True, layout=layout):
            return None
    ctx = _CudnnAttention()
    # These physical inputs bypass the Function tapes. Keep their Vars alive
    # independently of any later assign() on the caller's holders.
    ctx._saved_versions = _input_guards(q_phys, k_phys, v_phys)
    ctx._pre_fast = (q_phys._alias(), k_phys._alias(), v_phys._alias(),
                     scale_f, bool(is_causal), layout, b, h, sq, hk, skv, d, is_bf16)
    return ctx._run_call(query, key, value)


def _cudnn_fused_attention_gqa_verified(query, key, value, is_causal=False, scale=None,
                                        enable_gqa=True, q_shape=None, k_shape=None,
                                        finished=False, q_dt=None, pb=None, dev=None):
    return _cudnn_fused_attention_verified(
        query, key, value, is_causal, scale, True, q_shape, k_shape, finished, q_dt, pb, dev)


def _cudnn_fused_attention_auto(query, key, value, **kwargs):
    return _cudnn_fused_attention(query, key, value, optimize_inference=True, **kwargs)


_cudnn_fused_attention_auto._jt_fast_verified = _cudnn_fused_attention_verified


# Not `dtypes=`: the registry filters on every tensor argument, and a bool mask
# would take a float16 call off this kernel. `supports` looks at the query
# only, which also keeps float32 for `fused_attention_f32_cuda.py`.
register_kernel("nn.fused_attention", "cuda", _cudnn_fused_attention_auto, supports=_supports)
register_kernel("nn.cudnn_attention", "cuda", _cudnn_fused_attention, supports=_supports)


def _cudnn_fused_attention_gqa(query, key, value, **kwargs):
    return _cudnn_fused_attention(query, key, value, grouped=True, optimize_inference=True, **kwargs)


_cudnn_fused_attention_gqa._jt_fast_verified = _cudnn_fused_attention_gqa_verified


# Grouped-query attention without repeating the key and value heads first: a
# copy of every key and value head per query head, two operators and two
# kernels per layer of every decoded token.
register_kernel("nn.fused_attention_gqa", "cuda", _cudnn_fused_attention_gqa,
                supports=_supports)


_supported_varlen_shapes = {}


def _validate_varlen_inputs(query, key, value, batch, max_sq, max_skv, scale,
                            seq_lens_q=None, seq_lens_kv=None,
                            ragged_q=None, ragged_kv=None, *, raise_on_error=True):
    """Validate packed [total_t, H, D] inputs and INT32 ragged metadata."""
    def _fail(msg):
        if raise_on_error:
            raise ValueError(msg)
        return None

    if not isinstance(query, jt.Var) or not isinstance(key, jt.Var):
        return _fail("cuDNN varlen SDPA requires Jittor Var inputs for query and key")
    if value is not None and not isinstance(value, jt.Var):
        return _fail("cuDNN varlen SDPA requires Jittor Var input for value")
    dtype_name = _jittor_dtype_name(query.dtype)
    if dtype_name not in _DTYPES:
        return _fail(f"cuDNN varlen SDPA only supports float16/bfloat16, got {dtype_name}")
    if _jittor_dtype_name(key.dtype) != dtype_name:
        return _fail(f"cuDNN varlen SDPA requires query and key dtypes to match, got {dtype_name} vs {_jittor_dtype_name(key.dtype)}")
    if value is not None and _jittor_dtype_name(value.dtype) != dtype_name:
        return _fail(f"cuDNN varlen SDPA requires query and value dtypes to match, got {dtype_name} vs {_jittor_dtype_name(value.dtype)}")
    if query.ndim != 3 or key.ndim != 3 or (value is not None and value.ndim != 3):
        return _fail("cuDNN varlen SDPA requires 3D [total_tokens, heads, head_dim] tensors")
    q_tok, h, d = (int(x) for x in query.shape)
    k_tok, hk, dk = (int(x) for x in key.shape)
    if dk != d or h <= 0 or hk <= 0 or d <= 0 or h % hk != 0:
        return _fail(f"incompatible Q/K head shapes: query={tuple(query.shape)}, key={tuple(key.shape)}")
    if value is not None and tuple(int(x) for x in value.shape) != (k_tok, hk, d):
        return _fail(f"cuDNN varlen SDPA requires key and value shapes to match, got {tuple(key.shape)} vs {tuple(value.shape)}")
    batch = int(batch)
    max_sq = int(max_sq)
    max_skv = int(max_skv)
    scale_f = float(scale)
    if batch <= 0 or max_sq <= 0 or max_skv <= 0 or not math.isfinite(scale_f):
        return _fail(f"invalid varlen SDPA parameters: batch={batch}, max_sq={max_sq}, max_skv={max_skv}, scale={scale_f}")
    if q_tok * h * d >= (1 << 31) - 1 or k_tok * hk * d >= (1 << 31) - 1:
        return _fail("packed token element count exceeds cuDNN INT32 ragged offset range")
    if seq_lens_q is not None:
        meta = (
            ("seq_lens_q", seq_lens_q, (batch,)),
            ("seq_lens_kv", seq_lens_kv, (batch,)),
            ("ragged_q", ragged_q, (batch + 1,)),
            ("ragged_kv", ragged_kv, (batch + 1,)),
        )
        for name, tensor, expected_shape in meta:
            if not isinstance(tensor, jt.Var):
                return _fail(f"cuDNN varlen SDPA requires Jittor Var for {name}")
            if _jittor_dtype_name(tensor.dtype) != "int32":
                return _fail(f"cuDNN varlen SDPA requires int32 {name}, got {_jittor_dtype_name(tensor.dtype)}")
            if tuple(int(x) for x in tensor.shape) != expected_shape:
                return _fail(f"cuDNN varlen SDPA requires {name}.shape == {expected_shape}, got {tuple(tensor.shape)}")
    return (dtype_name, batch, h, hk, max_sq, max_skv, d, scale_f)


def varlen_supported(query, key, batch, max_sq, max_skv, scale, causal=True, value=None):
    """Whether cuDNN 9 supports packed ragged [total_t, H, D] forward SDPA."""
    validated = _validate_varlen_inputs(
        query, key, value, batch, max_sq, max_skv, scale, raise_on_error=False)
    if validated is None:
        return False
    lib = _library()
    if lib is None:
        return False
    dtype_name, batch, h, hk, max_sq, max_skv, d, scale_f = validated
    shape = (dtype_name, batch, h, hk, max_sq, max_skv, d,
             scale_f, bool(causal), jt.flags.device_id)
    answer = _supported_varlen_shapes.get(shape)
    if answer is None:
        dtype = _DTYPES[dtype_name]
        fn = getattr(lib, "jt_cudnn_sdpa_varlen_supported_host", None)
        if fn is not None:
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_float, ctypes.c_int,
            ]
            fn.restype = ctypes.c_int
            dev = int(jt.core.current_device()) if hasattr(jt.core, "current_device") else int(jt.flags.device_id)
            answer = bool(fn(dev, dtype, batch, h, hk, max_sq, max_skv, d,
                             scale_f, int(bool(causal))))
        else:
            from jittor._runtime import step_capture
            if step_capture.tracing():
                return False
            if _HEADER_TEXT[0] is None:
                _HEADER_TEXT[0] = _header()
            probe = jt.code(
                (1,), "int32", [query, key],
                cuda_header=_HEADER_TEXT[0],
                cuda_src=f"""
                cudnnHandle_t handle = jittor::cudnn_bind_stream();
                int64_t workspace = 0;
                int ok = jt_cudnn_sdpa_varlen_supported(
                    handle, {dtype}, {batch}LL, in0->shape[1], in1->shape[1],
                    {max_sq}LL, {max_skv}LL, in0->shape[2],
                    {scale_f!r}f, {int(bool(causal))}, &workspace);
                cudaMemcpy(out0_p, &ok, sizeof(int), cudaMemcpyHostToDevice);
                """)
            answer = bool(probe.item())
        _supported_varlen_shapes[shape] = answer
    return answer


@functools.lru_cache(maxsize=256)
def _varlen_forward_source(dtype, batch, max_sq, max_skv, scale, causal):
    return f"""
        cudnnHandle_t handle = jittor::cudnn_bind_stream();
        int64_t workspace_size = jt_cudnn_sdpa_varlen_forward_workspace(
            handle, {dtype}, {int(batch)}LL, in0->shape[1], in1->shape[1],
            {int(max_sq)}LL, {int(max_skv)}LL, in0->shape[2],
            {float(scale)!r}f, {int(bool(causal))});
        CHECK(workspace_size >= 0) << "cuDNN varlen attention graph failed: "
                                   << jt_cudnn_sdpa_last_error();
        jittor::CudnnWorkspace workspace(workspace_size);
        checkCudaErrors(cudaMemsetAsync(out0_p, 0, out0->size, cudaStreamPerThread));
        int err = jt_cudnn_sdpa_varlen_forward(
            handle, {dtype}, {int(batch)}LL, in0->shape[1], in1->shape[1],
            {int(max_sq)}LL, {int(max_skv)}LL, in0->shape[2],
            {float(scale)!r}f, {int(bool(causal))},
            in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, out0_p, workspace.ptr);
        CHECK(err == 0) << "cuDNN varlen attention forward failed: "
                        << jt_cudnn_sdpa_last_error();
    """


_VALIDATED_VARLEN_META = {}


def _varlen_ver_key(t):
    guarded = t._step_guarded_storage_version() if hasattr(t, "_step_guarded_storage_version") else ()
    if not guarded:
        return None
    return (
        tuple(guarded),
        int(t._storage_offset()),
        tuple(int(s) for s in t._storage_strides()),
    )


def _check_varlen_metadata_values_now(seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
                                      batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
                                      use_cache=True):
    q_row = h * d
    kv_row = hk * d
    q_elems = q_tok * q_row
    kv_elems = k_tok * kv_row
    meta_key = None
    if use_cache:
        k_sq = _varlen_ver_key(seq_lens_q)
        k_skv = _varlen_ver_key(seq_lens_kv)
        k_rq = _varlen_ver_key(ragged_q)
        k_rkv = _varlen_ver_key(ragged_kv)
        if None not in (k_sq, k_skv, k_rq, k_rkv):
            meta_key = (k_sq, k_skv, k_rq, k_rkv, batch, max_sq, max_skv, q_elems, kv_elems, q_row, kv_row)
            if meta_key in _VALIDATED_VARLEN_META:
                return
    sq_vals, skv_vals, rq_vals, rkv_vals = jt.fetch_sync(
        [seq_lens_q, seq_lens_kv, ragged_q, ragged_kv]
    )
    sq_list = sq_vals.reshape(-1).tolist()
    skv_list = skv_vals.reshape(-1).tolist()
    rq_list = rq_vals.reshape(-1).tolist()
    rkv_list = rkv_vals.reshape(-1).tolist()

    def _check_axis(name, lens, offsets, max_len, row_elems, total_elems):
        if offsets[0] < 0:
            raise ValueError(f"cuDNN varlen SDPA requires non-negative {name} offsets, got {offsets[0]}")
        for i in range(batch):
            length = int(lens[i])
            start = int(offsets[i])
            end = int(offsets[i + 1])
            if length < 0 or length > max_len:
                raise ValueError(
                    f"cuDNN varlen SDPA {name} seq_len[{i}]={length} exceeds [0, {max_len}]"
                )
            if start < 0 or end < start or end > total_elems:
                raise ValueError(
                    f"cuDNN varlen SDPA {name} ragged_offset[{i}:{i + 2}]=({start}, {end}) "
                    f"out of bounds for {total_elems} elements"
                )
            if (start % row_elems) != 0 or (end % row_elems) != 0:
                raise ValueError(
                    f"cuDNN varlen SDPA {name} ragged_offset[{i}:{i + 2}]=({start}, {end}) "
                    f"must align to token stride {row_elems}"
                )
            if start + length * row_elems > end:
                raise ValueError(
                    f"cuDNN varlen SDPA {name} seq_len[{i}]={length} overflows segment "
                    f"({start}, {end}) with token stride {row_elems}"
                )

    _check_axis("query", sq_list, rq_list, max_sq, q_row, q_elems)
    _check_axis("kv", skv_list, rkv_list, max_skv, kv_row, kv_elems)
    if meta_key is not None:
        if len(_VALIDATED_VARLEN_META) >= 64:
            _VALIDATED_VARLEN_META.clear()
        _VALIDATED_VARLEN_META[meta_key] = True


def _validate_varlen_metadata_values(seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
                                     batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
                                     use_cache=True):
    """Verify sequence lengths, maxima, and ragged offsets before cuDNN op construction."""
    from jittor._runtime import step_capture
    if step_capture.tracing():
        derived_key = (
            "cudnn_varlen_meta",
            id(seq_lens_q), seq_lens_q.var_ptr,
            id(seq_lens_kv), seq_lens_kv.var_ptr,
            id(ragged_q), ragged_q.var_ptr,
            id(ragged_kv), ragged_kv.var_ptr,
            batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
        )
        if step_capture.is_replay_validated(derived_key):
            return
        meta_vars = (seq_lens_q, seq_lens_kv, ragged_q, ragged_kv)
        check_now = lambda: _check_varlen_metadata_values_now(
            seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
            batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
            use_cache=False,
        )
        if all(t.is_finished for t in meta_vars):
            leaf_key = (
                "cudnn_varlen_leaf",
                tuple((id(t), t.var_ptr, _varlen_ver_key(t)) for t in meta_vars),
                batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
            )
            step_capture.validate_capture_leaves(leaf_key, check_now, watched_vars=meta_vars)
            return
        step_capture.validate_refused_now(
            "dynamic varlen attention metadata requires eager validation",
            check_now,
        )
        return
    _check_varlen_metadata_values_now(
        seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
        batch, max_sq, max_skv, q_tok, k_tok, h, hk, d,
        use_cache=use_cache,
    )


def varlen_forward(query, key, value, seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
                   max_sq, max_skv, scale, causal=True):
    """Packed ragged [total_t, H, D] forward SDPA via cuDNN 9 FlashAttention."""
    if not isinstance(seq_lens_q, jt.Var) or seq_lens_q.ndim != 1:
        raise ValueError("cuDNN varlen SDPA requires 1D int32 seq_lens_q")
    batch = int(seq_lens_q.shape[0])
    dtype_name, batch, h, hk, max_sq, max_skv, d, scale_f = _validate_varlen_inputs(
        query, key, value, batch, max_sq, max_skv, scale,
        seq_lens_q=seq_lens_q, seq_lens_kv=seq_lens_kv,
        ragged_q=ragged_q, ragged_kv=ragged_kv, raise_on_error=True)
    if _library() is None:
        raise RuntimeError("cuDNN varlen SDPA library is unavailable")
    if not varlen_supported(query, key, batch, max_sq, max_skv, scale_f, causal, value=value):
        raise RuntimeError(
            f"cuDNN varlen SDPA unsupported for shape query={tuple(query.shape)}, "
            f"key={tuple(key.shape)}, batch={batch}, max_sq={max_sq}, max_skv={max_skv}, "
            f"causal={bool(causal)}")
    _validate_varlen_metadata_values(
        seq_lens_q, seq_lens_kv, ragged_q, ragged_kv,
        batch, max_sq, max_skv, int(query.shape[0]), int(key.shape[0]), h, hk, d)
    query = _align16_contiguous(query)
    key = _align16_contiguous(key)
    value = _align16_contiguous(value)
    if not seq_lens_q._storage_is_contiguous():
        seq_lens_q = seq_lens_q.contiguous()
    if not seq_lens_kv._storage_is_contiguous():
        seq_lens_kv = seq_lens_kv.contiguous()
    if not ragged_q._storage_is_contiguous():
        ragged_q = ragged_q.contiguous()
    if not ragged_kv._storage_is_contiguous():
        ragged_kv = ragged_kv.contiguous()
    dtype = _DTYPES[dtype_name]
    if _HEADER_TEXT[0] is None:
        _HEADER_TEXT[0] = _header()
    return jt.code(
        query.shape, query.dtype,
        [query, key, value, seq_lens_q, seq_lens_kv, ragged_q, ragged_kv],
        cuda_header=_HEADER_TEXT[0],
        cuda_src=_varlen_forward_source(
            dtype, batch, max_sq, max_skv, scale_f, bool(causal)))


def _cudnn_varlen_attention(query, key, value, *, seq_lens_q, seq_lens_kv,
                            ragged_q, ragged_kv, max_seqlen_q, max_seqlen_kv,
                            scale, is_causal=False):
    if not jt.flags.no_grad:
        return None
    if not isinstance(seq_lens_q, jt.Var) or seq_lens_q.ndim != 1:
        return None
    batch = int(seq_lens_q.shape[0])
    if _validate_varlen_inputs(
            query, key, value, batch, max_seqlen_q, max_seqlen_kv, scale,
            seq_lens_q=seq_lens_q, seq_lens_kv=seq_lens_kv,
            ragged_q=ragged_q, ragged_kv=ragged_kv, raise_on_error=False) is None:
        return None
    if not varlen_supported(query, key, batch, max_seqlen_q, max_seqlen_kv,
                            scale, is_causal, value=value):
        return None
    return varlen_forward(query, key, value, seq_lens_q, seq_lens_kv,
                          ragged_q, ragged_kv, max_seqlen_q, max_seqlen_kv,
                          scale, is_causal)


register_kernel("nn.varlen_scaled_dot_product_attention", "cuda", _cudnn_varlen_attention)
