"""Explicit FP16 linear snapshots for ACL inference.

Load a normal checkpoint, move it to ACL, and select evaluation mode first.
Then, inside ``jt.no_grad()``, call ``freeze_linear_layers_(model)``. For the
independent Torch frontend pass ``linear_type=torch.nn.Linear`` explicitly.
Always use the returned module: a root Linear is replaced as well.

FrozenLinear stores packed buffers, with no mutable weight Parameter or
implicit cache. Later changes to the source Linear do not change its snapshot.
Its state_dict contains the packed representation and optional bias; an
ordinary Linear checkpoint must be loaded before conversion.
"""

import os
from collections import OrderedDict
import weakref
import numpy as np
import jittor as jt

_NATIVE_DTYPE = jt.core.Var.__dict__["dtype"]


def _require_acl_inference(*values):
    if not jt.flags.no_grad:
        raise RuntimeError("FrozenLinear requires no_grad; training is unsupported")
    tensors = []
    for value in values:
        if value is None:
            continue
        if not isinstance(value, jt.Var):
            raise TypeError("FrozenLinear expects Jittor tensors")
        # The frontend dtype property would build a Torch dtype only for us
        # to turn it back into a native name on every Linear invocation.
        if str(_NATIVE_DTYPE.__get__(value)) not in ("float16", "bfloat16"):
            raise TypeError("FrozenLinear supports float16 or bfloat16 tensors only")
        tensors.append(value)
    # The inputs are already flat and type-checked. Ask the canonical native
    # placement owner directly instead of walking them and collecting dtypes
    # a second time through the general Python dispatcher.
    if (not jt.compiler.has_acl or not jt.flags.use_cuda
            or jt.core.dispatch_context(tensors)[0] not in ("acl", "acl_legacy")):
        raise RuntimeError("FrozenLinear requires the ACL device backend")


def _positive_features(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name + " must be a positive integer")
    return value


def pack_linear_weight(weight):
    """Snapshot an ACL FP16 ``[out_features, in_features]`` weight on device.

    The returned contiguous buffer has shape ``[ceil(K/16), ceil(N/16),16,16]``.
    K and N remain the logical input/output sizes; padding is zero. The copy
    and device packing finish before this function returns, so subsequent
    writes to ``weight`` cannot change this snapshot, even before first use.
    """
    _require_acl_inference(weight)
    if weight.ndim != 2:
        raise ValueError("linear weight must have two dimensions")
    out_features, in_features = map(int, weight.shape)
    _positive_features(in_features, "in_features")
    _positive_features(out_features, "out_features")
    n_blocks = (out_features + 15) // 16
    k_blocks = (in_features + 15) // 16
    snapshot = jt.Var.copy(weight).stop_grad()
    pad_n = n_blocks * 16 - out_features
    pad_k = k_blocks * 16 - in_features
    if pad_n or pad_k:
        snapshot = jt.nn.pad(snapshot, (0, pad_k, 0, pad_n), value=0)
    blocked = snapshot.reshape((n_blocks, 16, k_blocks, 16))
    # Use the native permutation spelling: the Torch Tensor.transpose method
    # accepts two axes, while this conversion permutes all four block axes.
    packed = jt.core.ops.transpose(blocked, (2, 0, 1, 3)).contiguous().stop_grad()
    packed.sync(True)
    return packed


def _validate_packed_linear(x, packed_weight, in_features, out_features, bias):
    """Preserve the public errors on the uncommon validation/bias path."""
    _require_acl_inference(x, packed_weight, bias)
    in_features = _positive_features(in_features, "in_features")
    out_features = _positive_features(out_features, "out_features")
    if x.ndim < 1 or int(x.shape[-1]) != in_features:
        raise ValueError("input last dimension must equal in_features")
    expected = ((in_features + 15) // 16, (out_features + 15) // 16, 16, 16)
    if tuple(packed_weight.shape) != expected or not packed_weight._storage_is_contiguous():
        raise ValueError("packed weight shape or storage does not match the feature dimensions")
    if bias is not None and tuple(bias.shape) != (out_features,):
        raise ValueError("bias shape must be (out_features,)")


def packed_linear(x, packed_weight, in_features, out_features, bias=None):
    """Run an explicit packed snapshot with its logical feature dimensions."""
    # The generated Var/int conversions accept more than this public API
    # (arrays and bools, for example). Keep its strict argument types, and
    # reject strided packed storage before the dense-input boundary copies it.
    if (not isinstance(x, jt.Var) or not isinstance(packed_weight, jt.Var)
            or type(in_features) is not int or type(out_features) is not int):
        _validate_packed_linear(x, packed_weight, in_features, out_features, bias)
    if bias is not None or not packed_weight._storage_is_contiguous():
        _validate_packed_linear(x, packed_weight, in_features, out_features, bias)
    try:
        output = jt.core.ops.mapped_packed_matmul(
            x, packed_weight, in_features, out_features)
    except RuntimeError:
        # Native construction checks dtype, placement and dimensions once.
        # Translate invalid arguments to the existing TypeError/ValueError;
        # a backend or runtime error with valid inputs must escape unchanged.
        _validate_packed_linear(x, packed_weight, in_features, out_features, bias)
        raise
    if bias is not None and output.numel():
        # Keep the separately rounded FP16 add, including the empty-output
        # shortcut, rather than changing arithmetic through a fused bias.
        output = output + bias
    return output


class FrozenLinear(jt.Module):
    """An explicit, independent packed snapshot of a Linear's FP16 weights.

    Evaluation and ``no_grad`` are required. Re-create the snapshot after
    loading new ordinary weights; there is no mutable ``weight`` Parameter.
    Registered packed buffers are the sole source of forward computations.
    """

    def __init__(self, weight, bias=None):
        super().__init__()
        _require_acl_inference(weight, bias)
        if weight.ndim != 2:
            raise ValueError("linear weight must have two dimensions")
        self.out_features, self.in_features = map(int, weight.shape)
        if bias is not None and tuple(bias.shape) != (self.out_features,):
            raise ValueError("bias shape must be (out_features,)")
        self.register_buffer("packed_weight", pack_linear_weight(weight))
        copied_bias = None if bias is None else jt.Var.copy(bias).stop_grad()
        if copied_bias is not None:
            copied_bias.sync(True)
        self.register_buffer("bias", copied_bias)
        self.is_train = False

    @classmethod
    def from_linear(cls, linear):
        """Snapshot an evaluated Linear after its checkpoint and device moves."""
        # Replacing the module would discard these per-instance behaviors.
        # Reject them before preparing the snapshot rather than silently
        # changing the model's forward or transplanting hook closures/handles.
        if any(linear.__dict__.get(name) for name in ("_forward_pre_hooks", "_forward_hooks")):
            raise RuntimeError("cannot freeze a Linear with forward hooks")
        if any(name in linear.__dict__ for name in ("forward", "execute")):
            raise RuntimeError("cannot freeze a Linear with instance forward/execute overrides")
        if linear.training:
            raise RuntimeError("call eval() before creating a FrozenLinear snapshot")
        return cls(linear.weight, linear.bias)

    def execute(self, x):
        if self.training:
            raise RuntimeError("FrozenLinear does not support training")
        return packed_linear(x, self.packed_weight, self.in_features, self.out_features, self.bias)

    def forward(self, x):
        return self.execute(x)

    def train(self, mode=True):
        if bool(mode):
            raise RuntimeError("FrozenLinear does not support training")
        self.is_train = False
        return self


def freeze_linear_layers_(module, *, linear_type=None):
    """Replace exact Linear modules with snapshots; return the converted root.

    ``linear_type`` defaults to native ``jt.nn.Linear``. Pass the independent
    frontend's ``torch.nn.Linear`` to convert a Torch model. Subclasses are
    preserved. Linear instances with forward hooks or per-instance forward/
    execute overrides are rejected. Registered container children and shared module aliases retain
    their names and identity relationships. All snapshots are prepared before
    any module is replaced, so a rejected layer leaves the original tree intact.
    """
    if not isinstance(module, jt.Module):
        raise TypeError("freeze_linear_layers_ expects a Jittor module")
    if linear_type is None:
        linear_type = jt.nn.Linear
    if not isinstance(linear_type, type) or not issubclass(linear_type, jt.Module):
        raise TypeError("linear_type must be a Jittor Linear module type")
    if not jt.flags.no_grad:
        raise RuntimeError("freeze_linear_layers_ requires no_grad")

    # This local identity map preserves shared modules during this one explicit
    # conversion. It never caches weights or survives the conversion call.
    visited, replacements, edges = set(), {}, []

    def prepare(current):
        identity = id(current)
        if identity in visited:
            return
        visited.add(identity)
        if type(current) is linear_type:
            replacements[identity] = FrozenLinear.from_linear(current)
            return
        # named_children may remove duplicates in frontend implementations.
        # The registration mapping preserves every alias, including containers.
        for name, child in tuple(current._modules.items()):
            if not isinstance(child, jt.Module):
                continue
            edges.append((current, name, child))
            prepare(child)

    prepare(module)
    for parent, name, child in edges:
        replacement = replacements.get(id(child))
        if replacement is not None:
            parent.add_module(name, replacement)
    return replacements.get(id(module), module)


def _build_fp8_e4m3fn_lut():
    lut = np.zeros(256, dtype=np.float32)
    for u in range(256):
        sign = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0xF
        man = u & 0x7
        if exp == 0:
            lut[u] = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            lut[u] = np.nan
        else:
            lut[u] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_LUT_NP = _build_fp8_e4m3fn_lut()
_FP8_E4M3_LUT_DEV = {}


def _get_fp8_lut_dev(device_id):
    dev = int(device_id)
    lut = _FP8_E4M3_LUT_DEV.get(dev)
    if lut is None:
        with jt.runtime.scope(device_id=dev, keep_graph=0):
            lut = jt.array(_FP8_E4M3_LUT_NP).float32().stop_grad()
            lut.sync(False, False)
        if len(_FP8_E4M3_LUT_DEV) > 16:
            _FP8_E4M3_LUT_DEV.clear()
        _FP8_E4M3_LUT_DEV[dev] = lut
    return lut


def _fp8_dequant_chunk(w_u8_chunk, s_chunk, bn, bk, lut):
    n_rows, k_cols = int(w_u8_chunk.shape[0]), int(w_u8_chunk.shape[1])
    w_f32 = lut[w_u8_chunk.int32().reshape((-1,))].reshape((n_rows, k_cols))
    nb, kb = int(s_chunk.shape[0]), int(s_chunk.shape[1])
    if nb == 1 and kb == 1:
        return w_f32 * s_chunk
    if n_rows % bn == 0 and k_cols % bk == 0 and nb == n_rows // bn and kb == k_cols // bk:
        return (w_f32.reshape((nb, bn, kb, bk)) * s_chunk.reshape((nb, 1, kb, 1))).reshape((n_rows, k_cols))
    s_exp = s_chunk.unsqueeze(1).expand(nb, bn, kb).reshape((nb * bn, kb))[:n_rows]
    s_exp = s_exp.unsqueeze(2).expand(n_rows, kb, bk).reshape((n_rows, kb * bk))[:, :k_cols]
    return w_f32 * s_exp


def _validate_fp8_inputs(w_u8, scale, block_size):
    if not isinstance(w_u8, jt.Var) or not isinstance(scale, jt.Var):
        raise TypeError("FP8 conversion expects Jittor Var inputs")
    if w_u8.ndim != 2:
        raise ValueError("FP8 weight must be 2D [out_features, in_features]")
    if len(block_size) != 2:
        raise ValueError("block_size must be a 2-tuple (bn, bk)")
    bn, bk = int(block_size[0]), int(block_size[1])
    if bn <= 0 or bk <= 0:
        raise ValueError("block_size dimensions must be positive")
    n_rows, k_cols = int(w_u8.shape[0]), int(w_u8.shape[1])
    if scale.ndim != 2:
        raise ValueError("FP8 scale must be 2D")
    nb, kb = int(scale.shape[0]), int(scale.shape[1])
    if not ((nb == 1 and kb == 1)
            or (nb == (n_rows + bn - 1) // bn and kb == (k_cols + bk - 1) // bk)):
        raise ValueError(
            "FP8 scale shape %s does not match weight %s and block_size %s"
            % (tuple(scale.shape), tuple(w_u8.shape), (bn, bk))
        )
    w_dev = int(getattr(w_u8, "device_id", -1))
    s_dev = int(getattr(scale, "device_id", -1))
    if w_dev >= 0 and s_dev >= 0 and w_dev != s_dev:
        raise ValueError("FP8 weight and scale must reside on the same device")
    dev = w_dev if w_dev >= 0 else s_dev
    if dev < 0:
        ctx = jt.core.dispatch_context([w_u8, scale])
        dev = int(ctx[1]) if ctx[0] in ("acl", "acl_legacy") else int(getattr(jt.runtime, "device_id", 0) or 0)
    return n_rows, bn, bk, dev


def fp8_e4m3_to_bf16(w_u8, scale, block_size=(128, 128)):
    """Vectorized on-device blockwise FP8 E4M3FN -> BF16 dequantization."""
    n_rows, bn, bk, dev = _validate_fp8_inputs(w_u8, scale, block_size)
    lut = _get_fp8_lut_dev(dev)
    chunk_rows = ((4096 + bn - 1) // bn) * bn
    if n_rows <= chunk_rows:
        out = _fp8_dequant_chunk(w_u8, scale, bn, bk, lut).bfloat16()
        jt.sync([out])
        return out
    parts = []
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        s0 = r0 // bn
        s1 = (r1 + bn - 1) // bn
        sc_c = scale[s0:s1] if int(scale.shape[0]) > 1 else scale
        p_bf = _fp8_dequant_chunk(w_u8[r0:r1], sc_c, bn, bk, lut).bfloat16()
        jt.sync([p_bf])
        parts.append(p_bf)
    out = jt.concat(parts, dim=0)
    jt.sync([out])
    return out


def fp8_e4m3_to_w8a16_asym(w_u8, scale, block_size=(128, 128)):
    """Vectorized on-device blockwise FP8 E4M3FN -> per-channel asymmetric INT8."""
    n_rows, bn, bk, dev = _validate_fp8_inputs(w_u8, scale, block_size)
    lut = _get_fp8_lut_dev(dev)
    chunk_rows = ((4096 + bn - 1) // bn) * bn
    q_parts, s_parts, o_parts = [], [], []
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        s0 = r0 // bn
        s1 = (r1 + bn - 1) // bn
        sc_c = scale[s0:s1] if int(scale.shape[0]) > 1 else scale
        w_f32 = _fp8_dequant_chunk(w_u8[r0:r1], sc_c, bn, bk, lut)
        # Include 0.0 in [w_min, w_max] so one-sided rows never saturate zp.
        w_min = jt.minimum(jt.amin(w_f32, dim=1), 0.0)
        w_max = jt.maximum(jt.amax(w_f32, dim=1), 0.0)
        sc = jt.maximum((w_max - w_min) * (1.0 / 255.0), 1e-8)
        zp = jt.clamp(jt.floor(-w_min / sc + 0.5) - 128.0, -128.0, 127.0)
        q = jt.clamp(jt.floor(w_f32 / sc.unsqueeze(1) + zp.unsqueeze(1) + 0.5), -128.0, 127.0).int8()
        s_bf = sc.bfloat16()
        o_bf = (-zp).bfloat16()
        jt.sync([q, s_bf, o_bf])
        q_parts.append(q)
        s_parts.append(s_bf)
        o_parts.append(o_bf)
    if len(q_parts) == 1:
        return q_parts[0], s_parts[0], o_parts[0]
    q_all = jt.concat(q_parts, dim=0)
    s_all = jt.concat(s_parts, dim=0)
    o_all = jt.concat(o_parts, dim=0)
    jt.sync([q_all, s_all, o_all])
    return q_all, s_all, o_all


# Strictly opt-in (JT_ACL_AUTO_PACK_LINEAR=1) version-guarded FRACTAL_NZ cache
# for inference F.linear / nn.Linear. Default OFF so explicit FrozenLinear
# snapshots remain the sole default contract. Never mutates or frees `weight`.
_AUTO_PACK_CACHE = OrderedDict()
_AUTO_PACK_LIMIT = 512
_AUTO_PACK_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB cap across cached NZ snapshots
_AUTO_PACK_BYTES = 0


def _drop_auto_pack_key(key, expected_ref=None):
    global _AUTO_PACK_BYTES
    ent = _AUTO_PACK_CACHE.get(key)
    if ent is None:
        return
    if expected_ref is not None and ent[0] is not expected_ref:
        return
    _AUTO_PACK_CACHE.pop(key, None)
    _AUTO_PACK_BYTES = max(0, _AUTO_PACK_BYTES - ent[6])


def clear_auto_packed_linear_cache():
    """Drop all cached opt-in FRACTAL_NZ linear snapshots."""
    global _AUTO_PACK_BYTES
    _AUTO_PACK_CACHE.clear()
    _AUTO_PACK_BYTES = 0


def acl_auto_packed_linear(x, weight, bias=None):
    """Opt-in version-checked FRACTAL_NZ linear for inference; returns None to decline."""
    global _AUTO_PACK_BYTES
    if os.environ.get("JT_ACL_AUTO_PACK_LINEAR", "0") != "1":
        return None
    if (not jt.flags.no_grad or jt.flags.amp_reg
            or not jt.compiler.has_acl or not jt.flags.use_cuda
            or int(getattr(jt.flags, "keep_graph", 0) or 0) != 0):
        return None
    gc_active = getattr(jt.core, "graph_capture_active", None)
    if callable(gc_active) and gc_active():
        return None
    sc_active = getattr(jt.core, "_state_capture_active", None)
    if callable(sc_active) and sc_active():
        return None
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        return None
    if bias is not None and not isinstance(bias, jt.Var):
        return None
    if weight.ndim != 2 or x.ndim < 1:
        return None
    if not weight._storage_is_contiguous():
        return None
    dt = str(_NATIVE_DTYPE.__get__(weight))
    if dt not in ("float16", "bfloat16") or str(_NATIVE_DTYPE.__get__(x)) != dt:
        return None
    if bias is not None and str(_NATIVE_DTYPE.__get__(bias)) != dt:
        return None
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    if out_f <= 0 or in_f <= 0 or int(x.shape[-1]) != in_f:
        return None
    if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != out_f):
        return None
    # Require a live private storage version token (declines externally aliased ptrs).
    ver = tuple(weight._host_cache_version())
    if not ver:
        return None
    dev_id = int(getattr(weight, "device_id", -1))
    if dev_id < 0:
        ctx = jt.core.dispatch_context([x, weight] if bias is None else [x, weight, bias])
        if ctx[0] not in ("acl", "acl_legacy"):
            return None
        dev_id = int(ctx[1])
    key = (dev_id, id(weight))
    ent = _AUTO_PACK_CACHE.get(key)
    packed = None
    if ent is not None:
        wref, e_ver, e_out, e_in, e_dt, packed_cand, _ = ent
        if wref() is weight and e_ver == ver and e_out == out_f and e_in == in_f and e_dt == dt:
            _AUTO_PACK_CACHE.move_to_end(key)
            packed = packed_cand
        else:
            _drop_auto_pack_key(key)
    if packed is None:
        est_bytes = ((in_f + 15) // 16) * ((out_f + 15) // 16) * 256 * 2
        if est_bytes > _AUTO_PACK_MAX_BYTES:
            return None
        try:
            ref_box = [None]

            def _on_gc(dead_ref, _k=key, _box=ref_box):
                _drop_auto_pack_key(_k, expected_ref=_box[0])

            wref = weakref.ref(weight, _on_gc)
            ref_box[0] = wref
        except TypeError:
            return None
        packed = pack_linear_weight(weight)
        while _AUTO_PACK_CACHE and (
            len(_AUTO_PACK_CACHE) >= _AUTO_PACK_LIMIT
            or _AUTO_PACK_BYTES + est_bytes > _AUTO_PACK_MAX_BYTES
        ):
            _, evicted = _AUTO_PACK_CACHE.popitem(last=False)
            _AUTO_PACK_BYTES = max(0, _AUTO_PACK_BYTES - evicted[6])
        _AUTO_PACK_CACHE[key] = (wref, ver, out_f, in_f, dt, packed, est_bytes)
        _AUTO_PACK_BYTES += est_bytes
    x_in = x if x._storage_is_contiguous() else x.contiguous()
    return packed_linear(x_in, packed, in_f, out_f, bias=bias)


__all__ = [
    "FrozenLinear",
    "freeze_linear_layers_",
    "pack_linear_weight",
    "packed_linear",
    "fp8_e4m3_to_bf16",
    "fp8_e4m3_to_w8a16_asym",
    "acl_auto_packed_linear",
    "clear_auto_packed_linear_cache",
]
