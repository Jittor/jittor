from ._code import acl_emit, acl_program, scalar_key
from ._attributes import attribute_program, code_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor.compiler as compiler
import jittor as jt
import math
import operator
import numpy as np

from collections import OrderedDict

def _normalize_kv_axis(kv_axis):
    if kv_axis is None:
        return -1
    if isinstance(kv_axis, bool):
        raise ValueError(f"kv_axis must be None, 0, or 1, got {kv_axis!r}")
    try:
        axis = operator.index(kv_axis)
    except TypeError as exc:
        raise ValueError(f"kv_axis must be None, 0, or 1, got {kv_axis!r}") from exc
    if axis not in (0, 1):
        raise ValueError(f"kv_axis must be None, 0, or 1, got {kv_axis!r}")
    return axis


_causal_mask_cache = OrderedDict()
_causal_mask_cache_limit = 16
_prompt_causal_mask_cache = OrderedDict()
_prompt_full_mask_cache = OrderedDict()
_flash_attention_programs = {}
_prompt_attention_programs = {}
_incre_attention_programs = {}
_fused_infer_attention_programs = {}
_dummy_var_cache = {}
_prompt_padding_cache = OrderedDict()
_prompt_padding_cache_limit = 128
_prompt_padding_cache_max_entry_bytes = 8 << 20
_prompt_padding_cache_max_bytes = 64 << 20
_prompt_padding_cache_bytes = 0

_FLASH_BACKWARD_SRC = code_program(
    [
        "\n            // aclop\n            FlashAttentionBackwardOpRunner op;\n            op.add(in0, true);\n            op.add(in1, true);\n            op.add(in2, true);\n            op.add(dout, true);\n            op.add(in3, true);\n            op.add(in4, true);\n            op.add(in5, true);\n            op.add(in6, true);\n            op.add(pout0, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            ",
        "\n            op.run();\n",
    ]
)

_FLASH_BACKWARD_GEN_DROPOUT_SRC = code_program(
    [
        "\n            // aclop\n            FlashAttentionBackwardOpRunner op;\n            op.add(in0, true);\n            op.add(in1, true);\n            op.add(in2, true);\n            op.add(dout, true);\n            op.add(in3, true);\n            op.add(pout3, true);\n            op.add(in5, true);\n            op.add(in6, true);\n            op.add(pout0, true);\n            op.add(pout1, true);\n            op.add(pout2, true);\n            op.add(out0, false);\n            op.add(out1, false);\n            op.add(out2, false);\n            ",
        "\n            op.run();\n",
    ]
)


from ._code import acl_code as flashattention_cmd
from .._soc import kernel_available, soc_name


def _dummy_var(tensor):
    """Return a cached 1-element device placeholder for unused optional slots."""
    var_cls = getattr(jt, "Var", None)
    if not (var_cls is not None and isinstance(tensor, var_cls) and compiler.has_acl):
        return jt.empty((1,), tensor.dtype)
    dtype = _jittor_dtype_name(tensor.dtype)
    device = int(getattr(tensor, "device_id", -1))
    if device < 0:
        backend, device = jt.core.dispatch_context([tensor])[:2]
        if backend not in ("acl", "acl_legacy"):
            return jt.empty((1,), tensor.dtype)
        device = int(device)
    key = (device, dtype)
    cached = _dummy_var_cache.get(key)
    if cached is not None and cached.location() == "device" and int(cached.device_id) == device:
        return cached
    with jt.runtime.scope(device_id=device, keep_graph=0):
        var = jt.zeros((1,), dtype=dtype).stop_grad()
        var.sync(False, False)
    if len(_dummy_var_cache) >= 64:
        _dummy_var_cache.clear()
    _dummy_var_cache[key] = var
    return var


class FlashAttentionACL:
    def __init__(
        self,
        headnum,
        layout="BNSD",
        prefix=None,
        qstart=None,
        kvstart=None,
        scale=1.0,
        prob=1.0,
        pretokens=2147483647,
        nexttokens=2147483647,
        innerprecise=0,
        sparsemode=0,
        psetype=1,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
    ):
        self.headnum = headnum
        self.layout = layout
        self.scale = scale
        self.prob = prob
        self.pretokens = pretokens
        self.nexttokens = nexttokens
        self.innerprecise = innerprecise
        self.sparsemode = sparsemode
        self.psetype = psetype
        self.prefix = prefix
        self.qstart = qstart
        self.kvstart = kvstart
        self.actual_seq_qlen = actual_seq_qlen
        self.actual_seq_kvlen = actual_seq_kvlen

    def __call__(
        self,
        q,
        k,
        v,
        realshift=None,
        dropMask=None,
        paddingMask=None,
        attenMask=None,
        *,
        return_statistics=False,
    ):
        if self.layout == "TND":
            tokens, heads, _ = q.shape
            output_shape = (tokens, heads, 8)
            B = 0
        elif self.layout == "BSH":
            B, SQ, H = q.shape
            SK = k.shape[1]
            N = self.headnum
            D = H // N
        elif self.layout == "SBH":
            SQ, B, H = q.shape
            SK = k.shape[0]
            N = self.headnum
            D = H // N
        elif self.layout == "BSND":
            B, SQ, N, D = q.shape
            SK = k.shape[1]
        elif self.layout == "BNSD":
            B, N, SQ, D = q.shape
            SK = k.shape[2]
        else:
            raise ValueError(f"got invalid input layout {self.layout}")

        if self.layout != "TND":
            output_shape = (B, N, SQ, 8)

        prefix = tuple(self.prefix) if self.prefix is not None else (0,) * int(B)
        qstart = tuple(self.qstart) if self.qstart is not None else (0,) * int(B)
        kvstart = tuple(self.kvstart) if self.kvstart is not None else (0,) * int(B)
        has_realshift = realshift is not None
        has_dropmask = dropMask is not None
        has_paddingmask = paddingMask is not None
        has_attenmask = attenMask is not None
        gen_dropmask = (not has_dropmask) and (0.0 < float(self.prob) < 1.0)

        query_ends = key_ends = ()
        if self.layout == "TND":
            if self.actual_seq_qlen is None or self.actual_seq_kvlen is None:
                raise ValueError("TND attention requires sequence endpoints")
            query_ends, key_ends = tuple(self.actual_seq_qlen), tuple(self.actual_seq_kvlen)
            if not query_ends or len(query_ends) != len(key_ends):
                raise ValueError("TND attention requires matching sequences")
            if gen_dropmask:
                raise NotImplementedError("TND dropout requires an explicit mask")

        if not (has_realshift and has_dropmask and has_paddingmask and has_attenmask):
            dummy = _dummy_var(q)
            if not has_realshift:
                realshift = dummy
            if not has_dropmask:
                dropMask = dummy
            if not has_paddingmask:
                paddingMask = dummy
            if not has_attenmask:
                attenMask = dummy

        cache_key = (
            int(self.headnum),
            self.layout,
            scalar_key(self.scale),
            scalar_key(self.prob),
            int(self.pretokens),
            int(self.nexttokens),
            int(self.innerprecise),
            int(self.sparsemode),
            int(self.psetype),
            prefix,
            qstart,
            kvstart,
            has_realshift,
            has_dropmask,
            has_paddingmask,
            has_attenmask,
            gen_dropmask,
            return_statistics,
            query_ends,
            key_ends,
        )
        program = _flash_attention_programs.get(cache_key)
        if program is None:
            attributes = {
                "scale": self.scale,
                "keepProb": self.prob,
                "preToken": self.pretokens,
                "nextToken": self.nexttokens,
                "headNum": self.headnum,
                "inputLayout": self.layout,
                "innerPrecise": self.innerprecise,
                "sparseMode": self.sparsemode,
                "psetype": self.psetype,
                "prefix": list(prefix),
                "qStartIdx": list(qstart),
                "kvStartIdx": list(kvstart),
                "hasRealshift": bool(has_realshift),
                "hasDropmask": bool(has_dropmask),
                "hasPaddingmask": bool(has_paddingmask),
                "hasAttentmask": bool(has_attenmask),
            }
            if self.layout == "TND":
                attributes["actualSeqQLen"] = list(query_ends)
                attributes["actualSeqKvLen"] = list(key_ends)
            extra = {"uses_rng": 1} if gen_dropmask else {}
            if return_statistics:
                extra["multi_grad_normalize_douts"] = 1
            program = acl_program(
                "FlashAttention",
                7,
                4 if gen_dropmask else 3,
                attributes=attributes,
                extra_data=extra or None,
                multi_grad_output=2,
                multi_grad_input_count=3,
                multi_grad_src=_FLASH_BACKWARD_GEN_DROPOUT_SRC if gen_dropmask else _FLASH_BACKWARD_SRC,
                multi_grad_attributes=attributes,
            )
            if len(_flash_attention_programs) >= 256:
                _flash_attention_programs.clear()
            _flash_attention_programs[cache_key] = program

        inputs = [q, k, v, realshift, dropMask, paddingMask, attenMask]
        dtypes = ["float", "float", q.dtype]
        shapes = [output_shape, output_shape, q.shape]
        if gen_dropmask:
            drop_mask_bytes = ((int(B) * int(N) * int(SQ) * int(SK) + 127) // 128) * 16
            dtypes.append("uint8")
            shapes.append((drop_mask_bytes,))
        result = acl_emit(program, inputs, dtypes, shapes)
        if return_statistics:
            return result[2], result[0], result[1]
        return result[2]


class PromptFlashAttentionACL:
    """CANN V3 BNSD inference, with optional boolean drop-mask."""

    def __init__(
        self,
        headnum,
        scale,
        is_causal=True,
        key_value_headnum=0,
        sparse_mode=0,
        inner_precise=0,
    ):
        self.headnum = int(headnum)
        self.scale = float(scale)
        self.is_causal = bool(is_causal)
        self.key_value_headnum = int(key_value_headnum)
        self.sparse_mode = int(sparse_mode)
        self.inner_precise = int(inner_precise)

    def __call__(self, query, key, value, drop_mask=None):
        if not getattr(jt.flags, "no_grad", 0):
            raise RuntimeError("PromptFlashAttentionACL requires no_grad")
        if self.is_causal and drop_mask is None:
            raise ValueError("Causal PromptFlashAttentionACL requires its boolean drop-mask")
        inputs = [query, key, value] if drop_mask is None else [query, key, value, drop_mask]
        cache_key = (
            self.headnum,
            scalar_key(self.scale),
            self.is_causal,
            self.key_value_headnum,
            self.sparse_mode,
            self.inner_precise,
            len(inputs),
        )
        program = _prompt_attention_programs.get(cache_key)
        if program is None:
            attrs = {
                "headNum": self.headnum,
                "scale": self.scale,
                "causal": self.is_causal,
            }
            if self.key_value_headnum:
                attrs["keyValueHeadNum"] = self.key_value_headnum
            if self.sparse_mode:
                attrs["sparseMode"] = self.sparse_mode
            if self.inner_precise:
                attrs["innerPrecise"] = self.inner_precise
            program = acl_program(
                "PromptFlashAttention",
                len(inputs),
                1,
                attributes=attrs,
                attr_header="\n// PFA mode attributes v2: causal controls nextTokens.\n",
            )
            if len(_prompt_attention_programs) >= 128:
                _prompt_attention_programs.clear()
            _prompt_attention_programs[cache_key] = program
        return acl_emit(program, inputs, [query.dtype], [query.shape])[0]


_lightning_indexer_programs = {}
_sparse_flash_attention_programs = {}


class FusedInferAttentionACL:
    """CANN FusedInferAttentionScoreV2 inference (BF16/FP16, GQA, dense or paged)."""

    def __init__(
        self,
        headnum,
        key_value_headnum,
        scale,
        layout="BNSD",
        sparse_mode=0,
        inner_precise=0,
        pre_tokens=2147483647,
        next_tokens=2147483647,
        actual_seq_lengths=None,
        actual_seq_lengths_kv=None,
        block_size=0,
        kv_axis=None,
    ):
        self.headnum = int(headnum)
        self.key_value_headnum = int(key_value_headnum)
        self.scale = float(scale)
        self.layout = str(layout)
        self.sparse_mode = int(sparse_mode)
        self.inner_precise = int(inner_precise)
        self.pre_tokens = int(pre_tokens)
        self.next_tokens = int(next_tokens)
        self.actual_seq_lengths = tuple(int(v) for v in actual_seq_lengths) if actual_seq_lengths else ()
        self.actual_seq_lengths_kv = tuple(int(v) for v in actual_seq_lengths_kv) if actual_seq_lengths_kv else ()
        self.block_size = int(block_size)
        self.kv_axis = _normalize_kv_axis(kv_axis)

    def __call__(self, query, key, value=None, pse=None, atten_mask=None, block_table=None):
        has_block_table = block_table is not None
        eff_kv_axis = self.kv_axis
        if has_block_table and value is None:
            if key.ndim != 5:
                raise ValueError("Unified paged kv_cache must be 5D")
            eff_block_size = self.block_size if self.block_size > 0 else int(key.shape[2])
            use_axis1 = (
                self.kv_axis == 1
                or (self.kv_axis == -1 and int(key.shape[0]) != 2 and int(key.shape[1]) == 2)
            )
            if use_axis1 and int(key.shape[0]) > 1:
                if int(key.shape[1]) != 2:
                    raise ValueError(
                        f"Invalid 5D paged kv_cache shape {tuple(key.shape)} for kv_axis=1 (expected dim 1 == 2)"
                    )
                # CANN aclnnFusedInferAttentionScoreV2 requires contiguous key/value
                # tensors in paged attention (EZ0037). Slicing [NB, 2, BS, Hkv, D]
                # along axis 1 when NB > 1 has non-contiguous block stride 2*S, so
                # materialize contiguous 4D (key_cache, value_cache) tensors here.
                k_4d = key[:, 0]
                v_4d = key[:, 1]
                k_4d = k_4d if (hasattr(k_4d, "_storage_is_contiguous") and k_4d._storage_is_contiguous()) else k_4d.contiguous()
                v_4d = v_4d if (hasattr(v_4d, "_storage_is_contiguous") and v_4d._storage_is_contiguous()) else v_4d.contiguous()
                inputs = [query, k_4d, v_4d]
                eff_kv_axis = -1
            else:
                inputs = [query, key]
        else:
            if value is None:
                raise ValueError("value is required unless a 5D paged kv_cache is passed with block_table")
            inputs = [query, key, value]
            eff_block_size = self.block_size if (has_block_table and self.block_size > 0) else (
                int(key.shape[1]) if has_block_table and key.ndim >= 2 else 0
            )
        has_pse = pse is not None
        has_atten_mask = atten_mask is not None
        if has_pse:
            inputs.append(pse)
        if has_atten_mask:
            inputs.append(atten_mask)
        if has_block_table:
            if eff_block_size <= 0:
                raise ValueError("Paged FusedInferAttention requires a positive block_size")
            inputs.append(block_table)
        cache_key = (
            self.headnum,
            self.key_value_headnum,
            scalar_key(self.scale),
            self.layout,
            self.sparse_mode,
            self.inner_precise,
            self.pre_tokens,
            self.next_tokens,
            has_pse,
            has_atten_mask,
            has_block_table,
            eff_block_size,
            eff_kv_axis,
            len(inputs),
            self.actual_seq_lengths,
            self.actual_seq_lengths_kv,
        )
        program = _fused_infer_attention_programs.get(cache_key)
        if program is None:
            attrs = {
                "headNum": self.headnum,
                "keyValueHeadNum": self.key_value_headnum,
                "scale": self.scale,
                "sparseMode": self.sparse_mode,
                "innerPrecise": self.inner_precise,
                "preToken": self.pre_tokens,
                "nextToken": self.next_tokens,
                "inputLayout": self.layout,
                "hasPse": has_pse,
                "hasAttenMask": has_atten_mask,
                "blockSize": eff_block_size,
                "hasBlockTable": has_block_table,
            }
            if eff_kv_axis >= 0:
                attrs["kvAxis"] = eff_kv_axis
            if self.actual_seq_lengths:
                attrs["actualSeqLengths"] = list(self.actual_seq_lengths)
            if self.actual_seq_lengths_kv:
                attrs["actualSeqLengthsKv"] = list(self.actual_seq_lengths_kv)
            program = acl_program(
                "FusedInferAttention",
                len(inputs),
                1,
                attributes=attrs,
            )
            if len(_fused_infer_attention_programs) >= 256:
                _fused_infer_attention_programs.clear()
            _fused_infer_attention_programs[cache_key] = program
        return acl_emit(program, inputs, [query.dtype], [query.shape])[0]


def _normalize_varlen_cu_seqlens(cu_seqlens, total_tokens, name):
    from numbers import Integral
    if isinstance(cu_seqlens, jt.Var):
        if cu_seqlens.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(cu_seqlens.shape)}")
        raw_dt = _jittor_dtype_name(cu_seqlens.dtype)
        if raw_dt not in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
            raise ValueError(f"{name} must have integer dtype, got {cu_seqlens.dtype}")
        raw_vals = cu_seqlens.numpy().tolist()
    elif hasattr(cu_seqlens, "ndim") and hasattr(cu_seqlens, "tolist"):
        if int(cu_seqlens.ndim) != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(cu_seqlens.shape)}")
        dt_kind = getattr(getattr(cu_seqlens, "dtype", None), "kind", None)
        if dt_kind is not None and dt_kind not in ("i", "u"):
            raise ValueError(f"{name} must have integer dtype, got {cu_seqlens.dtype}")
        raw_vals = cu_seqlens.tolist()
    elif hasattr(cu_seqlens, "tolist"):
        raw_vals = cu_seqlens.tolist()
    else:
        raw_vals = list(cu_seqlens)
    seq = []
    for v in raw_vals:
        if isinstance(v, bool) or not isinstance(v, Integral):
            raise ValueError(f"{name} elements must be integers, got {v!r} ({type(v).__name__})")
        seq.append(int(v))
    if len(seq) < 2 or seq[0] != 0 or seq[-1] != int(total_tokens):
        raise ValueError(
            f"{name} must start at 0, have length >= 2, and end at {total_tokens}; got {seq}"
        )
    for i in range(len(seq) - 1):
        if seq[i] >= seq[i + 1]:
            raise ValueError(f"{name} must be strictly increasing; got {seq}")
    return seq


def acl_varlen_attention(query, key, value, cu_seqlens_q, cu_seqlens_k, *, scale=None):
    """Non-causal packed variable-length attention via Ascend 910B FusedInferAttention.

    Supports packed ``[T, H, D]`` BF16/FP16 inference inputs for ViT and encoder
    models. Native TND head dimensions ``{64, 128, 192}`` run directly; non-aligned
    encoder head dimensions with ``64 < D < 128`` (such as Qwen3/3.8/4 ViT ``D=72``)
    are zero-padded to ``128`` while preserving the exact unpadded ``scale`` and
    sliced back to ``D`` with zero JIT recompilation across image counts/resolutions.
    """
    import math
    from jittor._core.var import device_scope_like
    from jittor._runtime.dispatch import dispatch_context
    from jittor.backends.acl.kernels._soc import kernel_available, soc_name

    if not (getattr(jt.flags, "use_cuda", 0) or getattr(jt.flags, "use_acl", 0)):
        raise RuntimeError("acl_varlen_attention requires active ACL backend")
    if not getattr(jt.flags, "no_grad", 0):
        raise RuntimeError("acl_varlen_attention supports inference (no_grad) only")
    if not soc_name().startswith("Ascend910B") or not kernel_available("FusedInferAttention"):
        raise RuntimeError("acl_varlen_attention requires Ascend 910B FusedInferAttention")
    if not (isinstance(query, jt.Var) and isinstance(key, jt.Var) and isinstance(value, jt.Var)):
        raise TypeError("query, key, and value must be Jittor Vars")
    for _name, _t in (("query", query), ("key", key), ("value", value)):
        if dispatch_context(_t).backend != "acl":
            raise ValueError(f"acl_varlen_attention requires ACL device tensors, got {dispatch_context(_t).backend} for {_name}")
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError(
            f"acl_varlen_attention expects 3D [T, H, D] tensors, got {query.shape}, {key.shape}, {value.shape}"
        )
    q_dt = _jittor_dtype_name(query.dtype)
    k_dt = _jittor_dtype_name(key.dtype)
    v_dt = _jittor_dtype_name(value.dtype)
    if q_dt not in ("bfloat16", "float16") or k_dt != q_dt or v_dt != q_dt:
        raise ValueError(f"acl_varlen_attention requires matching bfloat16/float16 inputs, got {query.dtype}, {key.dtype}, {value.dtype}")
    devs = {
        int(getattr(t, "device_id", -1))
        for t in (query, key, value)
        if getattr(t, "device_id", None) is not None and int(getattr(t, "device_id", -1)) >= 0
    }
    if len(devs) > 1:
        raise ValueError("acl_varlen_attention inputs must reside on the same ACL device")

    tq, hq, d = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
    tk, hk, dk = int(key.shape[0]), int(key.shape[1]), int(key.shape[2])
    if tuple(int(x) for x in value.shape) != (tk, hk, dk) or dk != d:
        raise ValueError(f"Mismatched K/V shapes {key.shape} / {value.shape} for Q shape {query.shape}")
    if hq <= 0 or hk <= 0 or (hq % hk) != 0:
        raise ValueError(f"Invalid GQA head counts: hq={hq}, hk={hk}")
    if d in (64, 128, 192):
        pad_to = d
    elif 64 < d < 128:
        pad_to = 128
    else:
        raise ValueError(f"acl_varlen_attention supports head_dim in {{64, 128, 192}} or (64, 128), got {d}")

    starts_q = _normalize_varlen_cu_seqlens(cu_seqlens_q, tq, "cu_seqlens_q")
    starts_k = _normalize_varlen_cu_seqlens(cu_seqlens_k, tk, "cu_seqlens_k")
    if len(starts_q) != len(starts_k):
        raise ValueError(f"cu_seqlens_q ({len(starts_q)}) and cu_seqlens_k ({len(starts_k)}) length mismatch")

    eff_scale = float(d ** -0.5) if scale is None else float(scale)
    if not math.isfinite(eff_scale) or eff_scale <= 0.0:
        raise ValueError(f"acl_varlen_attention requires positive finite scale, got {scale!r}")

    with device_scope_like(query, prefer_reference=True):
        q_c = query if query._storage_is_contiguous() else query.contiguous()
        k_c = key if key._storage_is_contiguous() else key.contiguous()
        v_c = value if value._storage_is_contiguous() else value.contiguous()

        if pad_to > d:
            pad_w = pad_to - d
            q_pad = jt.zeros((tq, hq, pad_w), dtype=q_dt)
            q_in = jt.concat([q_c, q_pad], dim=-1)
            if tk == tq and hk == hq:
                kv_pad = q_pad
            else:
                kv_pad = jt.zeros((tk, hk, pad_w), dtype=q_dt)
            k_in = jt.concat([k_c, kv_pad], dim=-1)
            v_in = jt.concat([v_c, kv_pad], dim=-1)
        else:
            q_in, k_in, v_in = q_c, k_c, v_c

        if len(starts_q) == 2:
            out = FusedInferAttentionACL(
                hq, hk, eff_scale, layout="BSND", sparse_mode=0, inner_precise=0,
            )(q_in.unsqueeze(0), k_in.unsqueeze(0), v_in.unsqueeze(0)).squeeze(0)
        else:
            out = FusedInferAttentionACL(
                hq, hk, eff_scale, layout="TND", sparse_mode=0, inner_precise=0,
                actual_seq_lengths=starts_q[1:],
                actual_seq_lengths_kv=starts_k[1:],
            )(q_in, k_in, v_in)
        return out[:, :, :d] if pad_to > d else out


class LightningIndexerACL:
    """CANN 8.5+ aclnnLightningIndexer for sparse top-k block selection (decode & prefill)."""

    def __init__(
        self,
        sparse_count=512,
        sparse_mode=3,
        layout_query="TND",
        layout_key="PA_BSND",
        pre_tokens=-1,
        next_tokens=-1,
        return_values=False,
    ):
        self.sparse_count = int(sparse_count)
        self.sparse_mode = int(sparse_mode)
        self.layout_query = str(layout_query)
        self.layout_key = str(layout_key)
        self.pre_tokens = int(pre_tokens)
        self.next_tokens = int(next_tokens)
        self.return_values = bool(return_values)

    def __call__(
        self,
        query,
        key,
        weights,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
        dep_token=None,
    ):
        has_block_table = block_table is not None
        has_dep_token = dep_token is not None
        inputs = [query, key, weights, actual_seq_lengths_query, actual_seq_lengths_key]
        if has_block_table:
            inputs.append(block_table)
        if has_dep_token:
            inputs.append(dep_token)
        cache_key = (
            self.sparse_count,
            self.sparse_mode,
            self.layout_query,
            self.layout_key,
            self.pre_tokens,
            self.next_tokens,
            self.return_values,
            has_block_table,
            has_dep_token,
        )
        program = _lightning_indexer_programs.get(cache_key)
        if program is None:
            attrs = {
                "sparseCount": self.sparse_count,
                "sparseMode": self.sparse_mode,
                "preTokens": self.pre_tokens,
                "nextTokens": self.next_tokens,
                "returnValues": self.return_values,
                "layoutQuery": self.layout_query,
                "layoutKey": self.layout_key,
                "hasBlockTable": has_block_table,
                "hasDepToken": has_dep_token,
            }
            program = acl_program(
                "LightningIndexer",
                len(inputs),
                2,
                attributes=attrs,
            )
            if len(_lightning_indexer_programs) >= 64:
                _lightning_indexer_programs.clear()
            _lightning_indexer_programs[cache_key] = program
        num_tokens = int(query.shape[0])
        out_shape = (num_tokens, 1, self.sparse_count)
        indices, values = acl_emit(
            program, inputs, ["int32", query.dtype], [out_shape, out_shape]
        )
        if self.return_values:
            return indices, values
        return indices


class SparseFlashAttentionACL:
    """CANN 8.5+ aclnnSparseFlashAttention (TND or PA_BSND paged KV)."""

    def __init__(
        self,
        scale,
        sparse_block_size=4,
        sparse_mode=3,
        layout_query="TND",
        layout_kv="PA_BSND",
        pre_tokens=-1,
        next_tokens=-1,
        attention_mode=2,
        return_softmax_lse=False,
    ):
        self.scale = float(scale)
        self.sparse_block_size = int(sparse_block_size)
        self.sparse_mode = int(sparse_mode)
        self.layout_query = str(layout_query)
        self.layout_kv = str(layout_kv)
        self.pre_tokens = int(pre_tokens)
        self.next_tokens = int(next_tokens)
        self.attention_mode = int(attention_mode)
        self.return_softmax_lse = bool(return_softmax_lse)

    def __call__(
        self,
        query,
        key,
        value,
        sparse_indices,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        block_table=None,
        query_rope=None,
        key_rope=None,
        dep_token=None,
    ):
        has_block_table = block_table is not None
        has_query_rope = query_rope is not None
        has_key_rope = key_rope is not None
        has_dep_token = dep_token is not None
        inputs = [
            query, key, value, sparse_indices,
            actual_seq_lengths_query, actual_seq_lengths_kv,
        ]
        if has_block_table:
            inputs.append(block_table)
        if has_query_rope:
            inputs.append(query_rope)
        if has_key_rope:
            inputs.append(key_rope)
        if has_dep_token:
            inputs.append(dep_token)
        cache_key = (
            scalar_key(self.scale),
            self.sparse_block_size,
            self.sparse_mode,
            self.layout_query,
            self.layout_kv,
            self.pre_tokens,
            self.next_tokens,
            self.attention_mode,
            self.return_softmax_lse,
            has_block_table,
            has_query_rope,
            has_key_rope,
            has_dep_token,
        )
        program = _sparse_flash_attention_programs.get(cache_key)
        if program is None:
            attrs = {
                "scale": self.scale,
                "sparseBlockSize": self.sparse_block_size,
                "sparseMode": self.sparse_mode,
                "preTokens": self.pre_tokens,
                "nextTokens": self.next_tokens,
                "attentionMode": self.attention_mode,
                "returnSoftmaxLse": self.return_softmax_lse,
                "layoutQuery": self.layout_query,
                "layoutKv": self.layout_kv,
                "hasBlockTable": has_block_table,
                "hasQueryRope": has_query_rope,
                "hasKeyRope": has_key_rope,
                "hasDepToken": has_dep_token,
            }
            program = acl_program(
                "SparseFlashAttention",
                len(inputs),
                3,
                attributes=attrs,
            )
            if len(_sparse_flash_attention_programs) >= 64:
                _sparse_flash_attention_programs.clear()
            _sparse_flash_attention_programs[cache_key] = program
        num_tokens = int(query.shape[0])
        num_heads = int(query.shape[1])
        lse_shape = (num_tokens, num_heads, 1)
        out, smax, ssum = acl_emit(
            program,
            inputs,
            [query.dtype, "float32", "float32"],
            [query.shape, lse_shape, lse_shape],
        )
        if self.return_softmax_lse:
            return out, smax, ssum
        return out


class IncreFlashAttentionACL:
    def __init__(self, headnum, key_value_headnum, scale, layout="BNSD", innerprecise=0):
        self.headnum = int(headnum)
        self.key_value_headnum = int(key_value_headnum)
        self.scale = float(scale)
        self.layout = str(layout)
        self.innerprecise = int(innerprecise)

    def execute(self, q, k, v, atten_mask=None):
        """Incremental attention; a boolean atten_mask is True for dropped keys."""
        inputs = [q, k, v]
        row_valid = None
        if atten_mask is not None:
            if not isinstance(atten_mask, jt.Var) or _jittor_dtype_name(atten_mask.dtype) != "bool":
                raise TypeError("IncreFlashAttention atten_mask must be a boolean tensor")
            if soc_name().startswith("Ascend910B"):
                # 910B CANN IFA handles all-masked rows without NaNs, so skip the
                # 310P row_valid 6-op device workaround.
                inputs.append(atten_mask)
            else:
                # CANN's 310P IFA can produce NaNs or fail when a row drops every
                # key. Let those rows attend temporarily, then zero their outputs.
                # This stays on the device and leaves errors in valid rows visible.
                batch = int(q.shape[0])
                drop_mask = atten_mask.reshape(batch, -1)
                row_valid = jt.any(jt.logical_not(drop_mask), dim=-1, keepdims=True)
                safe_drop_mask = jt.logical_and(drop_mask, row_valid)
                inputs.append(safe_drop_mask.reshape(atten_mask.shape))
        cache_key = (
            self.headnum,
            self.key_value_headnum,
            scalar_key(self.scale),
            self.layout,
            self.innerprecise,
            len(inputs),
        )
        program = _incre_attention_programs.get(cache_key)
        if program is None:
            program = acl_program(
                "IncreFlashAttention",
                len(inputs),
                1,
                attributes={
                    "scale": self.scale,
                    "headNum": self.headnum,
                    "keyValueHeadNum": self.key_value_headnum,
                    "inputLayout": self.layout,
                    "innerPrecise": self.innerprecise,
                },
            )
            if len(_incre_attention_programs) >= 256:
                _incre_attention_programs.clear()
            _incre_attention_programs[cache_key] = program
        result = acl_emit(program, inputs, [q.dtype], [q.shape])
        if row_valid is not None:
            return result[0] * row_valid.cast(q.dtype).reshape(
                [int(q.shape[0])] + [1] * (q.ndim - 1)
            )
        return result[0]

    __call__ = execute

class PagedIncreFlashAttentionACL(jt.Function):
    def __init__(
        self,
        headnum,
        key_value_headnum,
        block_size,
        scale,
        actual_seq_lengths,
        layout="BNSD",
        innerprecise=0,
        kv_axis=None,
    ):
        self.headnum = int(headnum)
        self.key_value_headnum = int(key_value_headnum)
        self.block_size = int(block_size)
        self.scale = float(scale)
        self.actual_seq_lengths = [int(length) for length in actual_seq_lengths]
        self.layout = str(layout)
        self.innerprecise = int(innerprecise)
        self.kv_axis = _normalize_kv_axis(kv_axis)

    def execute(self, q, kv_cache, block_table, atten_mask=None):
        inputs = [q, kv_cache, block_table]
        if atten_mask is not None:
            inputs.append(atten_mask)
        cache_key = (
            self.headnum,
            self.key_value_headnum,
            self.block_size,
            scalar_key(self.scale),
            tuple(self.actual_seq_lengths),
            self.layout,
            self.innerprecise,
            self.kv_axis,
            len(inputs),
        )
        program = _incre_attention_programs.get(cache_key)
        if program is None:
            attrs = {
                "scale": self.scale,
                "headNum": self.headnum,
                "keyValueHeadNum": self.key_value_headnum,
                "inputLayout": self.layout,
                "innerPrecise": self.innerprecise,
                "blockSize": self.block_size,
                "hasBlockTable": True,
                "actualSeqLengths": self.actual_seq_lengths,
            }
            if self.kv_axis >= 0:
                attrs["kvAxis"] = self.kv_axis
            program = acl_program(
                "IncreFlashAttention",
                len(inputs),
                1,
                attributes=attrs,
            )
            if len(_incre_attention_programs) >= 256:
                _incre_attention_programs.clear()
            _incre_attention_programs[cache_key] = program
        return acl_emit(program, inputs, [q.dtype], [q.shape])[0]


class KVCacheMemcpyACL(jt.Function):
    def __init__(self, block_size, slots):
        self.block_size = int(block_size)
        self.slots = [int(slot) for slot in slots]

    def execute(self, key, value, kv_cache):
        # A zero-initialized cache can still be a scalar broadcast view. CodeOp
        # outputs= requests a writable shared allocation, not materialization;
        # publish dense storage first so a partial write cannot reuse a scalar.
        if not kv_cache._storage_is_contiguous():
            kv_cache.update(kv_cache.contiguous())
        attr_code = code_program(
            [
                '\n        op.jt_name = "kv_cache_memcpy";\n        ',
                attribute_program(
                    "KVCacheMemcpy",
                    {"blockSize": self.block_size, "slots": list(self.slots)},
                    variable="op",
                ),
                "\n        ",
            ]
        )
        result = flashattention_cmd(
            # This is a partial update: retain the previous cache producer so
            # unwritten rows keep their initialized values and earlier tokens.
            "KVCacheMemcpy", [key, value, kv_cache],
            outputs=[kv_cache], attr_code=attr_code
        )
        return result[0]


def _causal_mask(query_length, source_length):
    key = (int(query_length), int(source_length))
    cached = _causal_mask_cache.get(key)
    if cached is not None:
        _causal_mask_cache.move_to_end(key)
        return cached
    mask = jt.array(np.triu(np.ones(key, dtype=np.bool_), 1))
    _causal_mask_cache[key] = mask
    if len(_causal_mask_cache) > _causal_mask_cache_limit:
        _causal_mask_cache.popitem(last=False)
    return mask


def _compressed_causal_mask():
    # CANN sparse mode 2 consumes this fixed-size optimized causal mask.
    return _causal_mask(2048, 2048)


def _causal_bias(query_length, source_length):
    """Additive 0/-inf causal bias; jt.where does not broadcast the leading
    dims on ACL, while binary add does."""
    key = (int(query_length), int(source_length))
    cached = _causal_bias_cache.get(key)
    if cached is not None:
        _causal_bias_cache.move_to_end(key)
        return cached
    bias = np.where(
        np.triu(np.ones(key, dtype=np.bool_), 1), -np.inf, 0.0
    ).astype(np.float32)
    var = jt.array(bias)
    _causal_bias_cache[key] = var
    if len(_causal_bias_cache) > _causal_mask_cache_limit:
        _causal_bias_cache.popitem(last=False)
    return var


_causal_bias_cache = OrderedDict()


def _supports_prompt_prefill(q_shape, k_shape, dtype_name, training, is_causal, attn_mask):
    """The documented and real-device-tested 310P PFA subset."""
    padded_length = (int(q_shape[-2]) + 127) // 128 * 128
    padded_source = (int(k_shape[-2]) + 127) // 128 * 128
    return (
        not training and dtype_name == "float16" and attn_mask is None
        # Keep the existing causal/GQA contract. The newly verified noncausal
        # subset has equal Q/K heads and 64- or 128-wide FP16 attention.
        and (is_causal or (q_shape[1] == k_shape[1] and int(q_shape[-1]) in (64, 128)))
        and 1 < int(q_shape[-2]) and 1 < int(k_shape[-2])
        and (not is_causal or int(q_shape[-2]) == int(k_shape[-2]))
        and max(padded_length, padded_source) <= 65535
        and 0 < int(q_shape[0]) <= 128
        and 0 < int(q_shape[1]) <= 256
        and int(q_shape[-1]) % 16 == 0
        and soc_name().startswith("Ascend310P")
        and kernel_available("PromptFlashAttention")
    )


def _supports_prompt_full_910b(q_shape, k_shape, dtype_name, training, is_causal, attn_mask):
    """The full (non-causal) fp16 batch the 910B PromptFlashAttention path serves.

    Same padded prefill as the 310P subset: equal Q/K shapes, a 128-multiple
    sequence, and the padding columns dropped by the mask.
    """
    padded = (int(q_shape[-2]) + 127) // 128 * 128
    return (
        not training and dtype_name == "float16" and not is_causal
        and attn_mask is None
        and len(q_shape) == 4 and tuple(q_shape) == tuple(k_shape)
        and 1 < int(q_shape[-2])
        and padded <= 65535
        and 0 < int(q_shape[0]) <= 128
        and 0 < int(q_shape[1]) <= 256
        and int(q_shape[-1]) % 16 == 0
        and soc_name().startswith("Ascend910B")
        and kernel_available("PromptFlashAttention")
    )


def _prompt_mask(query, query_length, padded_length, is_causal):
    # These are shape constants, independent of tensor values. Keep a separate
    # device key and restore residency if someone inspected a cached mask on
    # the host; a host read must not leave the next call mixing placements.
    device = int(jt.core.dispatch_context([query])[1])
    key = (device, int(query_length), int(padded_length))
    cache = _prompt_causal_mask_cache if is_causal else _prompt_full_mask_cache
    mask = cache.get(key)
    if mask is None:
        drop = (np.triu(np.ones((padded_length, padded_length), dtype=np.bool_), 1)
                if is_causal else np.zeros((padded_length, padded_length), dtype=np.bool_))
        drop[:, query_length:] = True
        # Padded query rows retain the real key prefix, so no row is entirely
        # masked. Only the first query_length output rows are returned below.
        with jt.runtime.scope(device_id=device):
            mask = jt.array(drop).stop_grad()
    mask = mask.to_device(device).stop_grad()
    if mask.location() != "device":
        # Materialize only this constant, without a device wait. Otherwise
        # repeated layers see an unfinished copy and append another to_device
        # node before the first prefill has reached its final synchronization.
        mask.sync(False, False)
    cache[key] = mask
    cache.move_to_end(key)
    if len(cache) > _causal_mask_cache_limit:
        cache.popitem(last=False)
    return mask


def _prompt_padding_zero(tensor, padding):
    """A bounded private constant; concatenation still copies the real input.

    Only finished zero tensors enter the cache, so a captured prefill reads a
    constant rather than replaying its fill/cast/broadcast producers. Entries
    are never written by prefill. Eviction releases the cache's reference; a
    graph already using that constant retains its own normal input reference.
    """
    global _prompt_padding_cache_bytes
    if tensor.ndim != 4 or int(padding) <= 0:
        return None
    dtype = _jittor_dtype_name(tensor.dtype)
    itemsize = {"float16": 2, "float32": 4}.get(dtype)
    if itemsize is None:
        return None
    shape = tuple(int(value) if axis != 2 else int(padding)
                  for axis, value in enumerate(tensor.shape))
    if any(value <= 0 for value in shape):
        return None
    size = itemsize
    for value in shape:
        size *= value
    if (size > _prompt_padding_cache_max_entry_bytes
            or size > _prompt_padding_cache_max_bytes
            or _prompt_padding_cache_limit <= 0):
        return None
    backend, device = jt.core.dispatch_context([tensor])[:2]
    if backend not in ("acl", "acl_legacy"):
        return None
    device = int(device)
    key = (device, dtype, shape)
    entry = _prompt_padding_cache.get(key)
    if entry is not None:
        zero, _ = entry
        if zero.location() != "device" or int(zero.device_id) != device:
            with jt.runtime.scope(device_id=device, keep_graph=0):
                zero = zero.to_device(device).stop_grad()
                zero.sync(False, False)
            _prompt_padding_cache[key] = (zero, size)
        _prompt_padding_cache.move_to_end(key)
        return zero
    while _prompt_padding_cache and (
            len(_prompt_padding_cache) >= _prompt_padding_cache_limit
            or _prompt_padding_cache_bytes + size > _prompt_padding_cache_max_bytes):
        _, (_, removed) = _prompt_padding_cache.popitem(last=False)
        _prompt_padding_cache_bytes -= removed
    # Scalar-only scope: it neither sweeps unrelated work nor waits on the
    # device. keep_graph=0 matters when the first use happens during capture.
    with jt.runtime.scope(device_id=device, keep_graph=0):
        zero = jt.zeros(shape, dtype=dtype).stop_grad()
        zero.sync(False, False)
    _prompt_padding_cache[key] = (zero, size)
    _prompt_padding_cache_bytes += size
    return zero


def _prompt_pad_sequence(tensor, padding):
    zero = _prompt_padding_zero(tensor, padding)
    if zero is None:
        return jt.nn.pad(tensor, (0, 0, 0, padding), value=0)
    return jt.concat((tensor, zero), dim=-2)


def _prompt_prefill_padded(query, key, value, scale_factor, is_causal=True):
    batch, query_heads, length, head_dim = map(int, query.shape)
    key_heads = int(key.shape[1])
    padded_length = (length + 127) // 128 * 128
    mask = _prompt_mask(query, length, padded_length, is_causal)
    padding = padded_length - length
    if padding:
        query, key, value = (
            _prompt_pad_sequence(tensor, padding)
            for tensor in (query, key, value)
        )
    if key_heads != query_heads:
        group = query_heads // key_heads
        expanded = (batch, key_heads, group, padded_length, head_dim)
        key = key.unsqueeze(2).broadcast(expanded).reshape(batch, query_heads, padded_length, head_dim)
        value = value.unsqueeze(2).broadcast(expanded).reshape(batch, query_heads, padded_length, head_dim)
    output = PromptFlashAttentionACL(query_heads, scale_factor, is_causal=is_causal)(query, key, value, mask)
    return output[:, :, :length, :] if padding else output


def _sdpa_composite(query, key, value, attn_bias, is_causal, scale_factor):
    """Math SDPA from verified ACL ops, for SoCs whose CANN opp has no
    FlashAttentionScore kernel (Ascend310P prefill)."""
    query_heads = int(query.shape[-3])
    key_heads = int(key.shape[-3])
    if key_heads != query_heads:
        group = query_heads // key_heads
        B, KV, S, D = key.shape
        expand = (B, KV, group, S, D)
        key = key.unsqueeze(2).broadcast(expand).reshape(B, query_heads, S, D)
        value = value.unsqueeze(2).broadcast(expand).reshape(B, query_heads, S, D)
    scores = jt.matmul(query, key.transpose(-1, -2)) * scale_factor
    if attn_bias is not None:
        # Keep the product dtype (fp16 attention + fp32 mask must not promote
        # scores to fp32 -- that would both lose dtype fidelity and, on
        # Ascend310P, hit the FP32-cube gate on the value matmul).
        scores = scores + attn_bias.cast(scores.dtype)
    if is_causal:
        scores = scores + _causal_bias(
            int(query.shape[-2]), int(key.shape[-2])
        ).cast(scores.dtype)
    probs = jt.nn.softmax(scores, dim=-1)
    # softmax computes in fp32; the value matmul needs the input dtype back.
    return jt.matmul(probs.cast(value.dtype), value)


def _aligned_mask_shape(shape, target):
    """SDPA aligns the trailing (query, key) dimensions and then heads."""
    if not 2 <= len(shape) <= len(target):
        return None
    aligned = (1,) * (len(target) - len(shape)) + tuple(shape)
    if any(size not in (1, expected) for size, expected in zip(aligned, target)):
        return None
    return aligned


def _invert_bool_mask_cached(attn_mask, reshaped, mask_shape, target_shape):
    """Invert a keep-True boolean mask into a drop-True CANN mask with safe per-Var caching.

    Returns ``(drop_mask, row_valid)`` where ``row_valid`` (shape ``mask_shape[:-1] + (1,)``)
    marks query rows that attend to at least one key. For fully-masked rows, CANN's
    FlashAttentionScore does not zero outputs, so we clear the drop bits on all-masked rows
    to keep softmax finite and multiply the output by ``row_valid`` (zeroing both forward
    output and backward gradients cleanly without any host sync).
    """
    # CANN supports shared heads and a fully specified [B,H,L,S] mask.
    # Materialize a per-head mask shared across multiple batches.
    need_broadcast = (mask_shape[-2:] != target_shape[-2:]
                      or (mask_shape[1] != 1 and mask_shape[0] != target_shape[0]))
    can_cache = isinstance(attn_mask, jt.Var) and hasattr(attn_mask, "__dict__")
    cache_key = None
    if can_cache:
        # _autograd_version() is an O(1) C++ storage-backed version counter
        # shared across storage aliases (no graph scan, no sync).
        av_fn = getattr(attn_mask, "_autograd_version", None) or getattr(attn_mask, "_saved_storage_version", None)
        if callable(av_fn):
            av = av_fn()
            if isinstance(av, list):
                av = tuple(av)
        else:
            can_cache = False
            av = None
        if can_cache:
            cache_key = (
                getattr(attn_mask, "id", None),
                av,
                mask_shape,
                target_shape if need_broadcast else None,
            )
            cached = attn_mask.__dict__.get("_acl_sdpa_inv_mask")
            if cached is not None and cached[0] == cache_key:
                return cached[1]
    row_valid = reshaped.any(dim=-1, keepdims=True)
    inv = jt.logical_and(jt.logical_not(reshaped), row_valid)
    if need_broadcast:
        inv = inv.broadcast(target_shape)
    result = (inv, row_valid)
    if can_cache:
        attn_mask.__dict__["_acl_sdpa_inv_mask"] = (cache_key, result)
    return result


def _peel_repeated_kv(query_shape, key, value, dtype_name):
    """Peel lazy repeat_kv expansions back to compact GQA heads when safe."""
    from jittor.nn.functional.attention import _repeated_heads

    repeated_k = _repeated_heads(key)
    if repeated_k is None or repeated_k[1] <= 1:
        return key, value, False
    repeated_v = _repeated_heads(value)
    if repeated_v is None or repeated_v[1] != repeated_k[1]:
        return key, value, False
    src_k, group = repeated_k
    src_v = repeated_v[0]
    if not (isinstance(src_k, jt.Var) and isinstance(src_v, jt.Var)):
        return key, value, False
    sk_shape = tuple(src_k.shape)
    if (
        len(sk_shape) != 4
        or sk_shape != tuple(src_v.shape)
        or int(sk_shape[0]) != int(query_shape[0])
        or int(sk_shape[2]) != int(key.shape[2])
        or int(sk_shape[3]) != int(query_shape[3])
        or int(sk_shape[1]) * group != int(query_shape[1])
        or _jittor_dtype_name(src_k.dtype) != dtype_name
        or _jittor_dtype_name(src_v.dtype) != dtype_name
    ):
        return key, value, False
    return src_k, src_v, True


def scaled_dot_product_attention_acl(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    """Return fused ACL SDPA for verified inference and training regimes."""
    if not (compiler.has_acl and jt.flags.use_cuda and jt.flags.use_acl):
        return None
    training = not getattr(jt.flags, "no_grad", 0)
    drop_p = float(dropout_p or 0.0)
    if not (0.0 <= drop_p < 1.0):
        return None
    if not all(isinstance(tensor, jt.Var) for tensor in (query, key, value)):
        return None

    q_shape = tuple(query.shape)
    k_shape = tuple(key.shape)
    v_shape = tuple(value.shape)
    if not (len(q_shape) == len(k_shape) == len(v_shape) == 4):
        return None
    if q_shape[0] != k_shape[0] or q_shape[0] != v_shape[0]:
        return None
    if k_shape[-2] != v_shape[-2]:
        return None
    if q_shape[-1] != k_shape[-1] or q_shape[-1] != v_shape[-1]:
        return None
    dtype_name = _jittor_dtype_name(query.dtype)
    if dtype_name != _jittor_dtype_name(key.dtype) or dtype_name != _jittor_dtype_name(value.dtype):
        return None
    if dtype_name not in ("float32", "bfloat16", "float16"):
        return None

    flash_available = kernel_available("FlashAttention")
    query_heads = int(q_shape[-3])
    key_heads = int(k_shape[-3])
    value_heads = int(v_shape[-3])
    if key_heads <= 0 or key_heads != value_heads:
        return None

    query_length = int(q_shape[-2])
    source_length = int(k_shape[-2])
    if query_length <= 0 or source_length <= 0:
        return None

    # Peel lazy repeat_kv (x[:, :, None].expand(...).reshape(...)) into native GQA
    # heads when running on a GQA-capable CANN kernel (all 910B kernels + decode IFA).
    peeled_gqa = False
    if query_heads == key_heads and (flash_available or (not training and query_length == 1)):
        key, value, peeled_gqa = _peel_repeated_kv(q_shape, key, value, dtype_name)
        if peeled_gqa:
            k_shape = tuple(key.shape)
            v_shape = tuple(value.shape)
            key_heads = int(k_shape[-3])
            value_heads = int(v_shape[-3])

    if query_heads != key_heads:
        if not (enable_gqa or peeled_gqa) or query_heads % key_heads != 0:
            return None

    head_dim = int(q_shape[-1])
    if head_dim <= 0 or head_dim > 512 or head_dim % 8 != 0:
        return None

    if drop_p == 0.0 and _supports_prompt_prefill(q_shape, k_shape, dtype_name, training, is_causal, attn_mask):
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else float(scale)
        scaled_dot_product_attention_acl.backend_name = "acl_prompt_flash_attention_v3"
        if not is_causal:
            query, key, value = (tensor.contiguous() for tensor in (query, key, value))
            return PromptFlashAttentionACL(query_heads, scale_factor, is_causal=False)(query, key, value)
        return _prompt_prefill_padded(query, key, value, scale_factor, is_causal=is_causal)

    if drop_p == 0.0 and _supports_prompt_full_910b(q_shape, k_shape, dtype_name, training, is_causal, attn_mask):
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else float(scale)
        scaled_dot_product_attention_acl.backend_name = "acl_prompt_flash_attention_v3"
        return _prompt_prefill_padded(query, key, value, scale_factor, is_causal=False)

    batch = int(q_shape[0])
    target_shape = (batch, query_heads, query_length, source_length)
    # 310P has incremental attention even though FlashAttentionScore is absent.
    if (not flash_available and not training and dtype_name == "float16"
            and query_length == 1 and not is_causal
            and isinstance(attn_mask, jt.Var)
            and _jittor_dtype_name(attn_mask.dtype) == "bool"):
        mask_shape = _aligned_mask_shape(attn_mask.shape, target_shape)
        if mask_shape is not None and mask_shape[1:3] == (1, 1):
            keep = attn_mask.reshape((mask_shape[0], mask_shape[3]))
            keep = keep.broadcast((batch, source_length))
            scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else float(scale)
            row_valid_310p = keep.any(dim=-1, keepdims=True)
            safe_drop_310p = jt.logical_and(jt.logical_not(keep), row_valid_310p)
            scaled_dot_product_attention_acl.backend_name = "acl_incre_flash_attention_v4"
            out_310p = IncreFlashAttentionACL(query_heads, key_heads, scale_factor)(
                query, key, value, safe_drop_310p)
            return out_310p * row_valid_310p.reshape((batch, 1, 1, 1)).cast(out_310p.dtype)

    real_shift = None
    bool_atten_mask = None
    row_valid = None
    if attn_mask is not None:
        if is_causal or not isinstance(attn_mask, jt.Var):
            return None
        if flash_available and training and attn_mask.requires_grad:
            return None
        mask_dtype = _jittor_dtype_name(attn_mask.dtype)
        if mask_dtype == "bool" and not flash_available:
            return None
        if mask_dtype not in ("float32", "bfloat16", "float16", "bool"):
            return None
        mask_shape = _aligned_mask_shape(attn_mask.shape, target_shape)
        if mask_shape is None:
            return None
        reshaped = attn_mask if attn_mask.ndim == 4 else attn_mask.reshape(mask_shape)
        if mask_dtype == "bool":
            bool_atten_mask, row_valid = _invert_bool_mask_cached(attn_mask, reshaped, mask_shape, target_shape)
        else:
            if mask_dtype != dtype_name:
                # Decline mixed-precision additive masks (e.g. FP32 mask on FP16/BF16
                # Q/K/V) rather than narrowing the bias and losing precision on large
                # finite offsets (e.g. 4096 vs 4097) or collapsing to -inf.
                return None
            # Guard fully-masked (-inf) rows without host sync: replace all--inf
            # rows with finite 0.0 for CANN softmax and zero output/grad via row_valid.
            row_valid = jt.logical_not(reshaped == float("-inf")).any(dim=-1, keepdims=True)
            safe_shift = jt.ternary(row_valid, reshaped, 0.0)
            if mask_shape != target_shape:
                safe_shift = safe_shift.broadcast(target_shape)
            real_shift = safe_shift

    def _mask_out(out):
        if row_valid is None:
            return out
        return out * row_valid.cast(out.dtype)

    scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else float(scale)
    decode_single = query_length == 1 and attn_mask is None and not is_causal

    if not flash_available:
        if drop_p != 0.0:
            return None
        if head_dim > 256:
            return None
        if decode_single and dtype_name in ("bfloat16", "float16"):
            scaled_dot_product_attention_acl.backend_name = "acl_incre_flash_attention_v4"
            return IncreFlashAttentionACL(query_heads, key_heads, scale_factor)(query, key, value)
        scaled_dot_product_attention_acl.backend_name = "acl_composite_sdpa"
        return _mask_out(_sdpa_composite(query, key, value, real_shift, is_causal, scale_factor))

    # 910B inference routing: prefer IFA_V4 for single-token decode (unmasked or
    # head-shared bool mask) and FIA_V2 for prefill / non-causal / masked inference.
    if drop_p == 0.0 and not training and dtype_name in ("bfloat16", "float16") and 16 <= head_dim <= 512 and head_dim % 16 == 0:
        ifa_available = kernel_available("IncreFlashAttention")
        fia_available = kernel_available("FusedInferAttention")
        if query_length == 1 and not is_causal:
            if attn_mask is None and ifa_available:
                scaled_dot_product_attention_acl.backend_name = "acl_incre_flash_attention_v4"
                return IncreFlashAttentionACL(query_heads, key_heads, scale_factor)(query, key, value)
            if bool_atten_mask is not None and len(bool_atten_mask.shape) == 4:
                bm = tuple(int(d) for d in bool_atten_mask.shape)
                if bm[1] == 1 and bm[2] == 1 and bm[3] == source_length:
                    if bm[0] == batch and ifa_available:
                        scaled_dot_product_attention_acl.backend_name = "acl_incre_flash_attention_v4"
                        return _mask_out(IncreFlashAttentionACL(query_heads, key_heads, scale_factor)(
                            query, key, value, bool_atten_mask
                        ))
                    if bm[0] in (1, batch) and fia_available:
                        scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                        return _mask_out(FusedInferAttentionACL(
                            query_heads, key_heads, scale_factor, sparse_mode=0, inner_precise=0
                        )(query, key, value, None, bool_atten_mask))
            if real_shift is not None and fia_available:
                scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                return _mask_out(FusedInferAttentionACL(
                    query_heads, key_heads, scale_factor, sparse_mode=0, inner_precise=0
                )(query, key, value, real_shift, None))

        if fia_available:
            def _fia_peel_bsnd(t):
                axes = t._transpose_view_axes()
                is_t12 = (len(axes) == 4 and axes[0] == 0 and axes[1] == 2 and axes[2] == 1 and axes[3] == 3)
                if not t._storage_is_contiguous() or is_t12:
                    cand = t.transpose(1, 2)
                    if cand._storage_is_contiguous():
                        return cand, True
                    if is_t12:
                        return cand, False
                return None, False

            fia_q, fia_k, fia_v, fia_layout = query, key, value, "BNSD"
            q_b, q_ok = _fia_peel_bsnd(query) if head_dim in (64, 128, 192) else (None, False)
            if q_b is not None:
                k_b, k_ok = _fia_peel_bsnd(key)
                v_b, v_ok = _fia_peel_bsnd(value)
                if k_b is not None and v_b is not None and (int(q_ok) + int(k_ok) + int(v_ok)) >= 2:
                    fia_q = q_b if q_ok else q_b.contiguous()
                    fia_k = k_b if k_ok else k_b.contiguous()
                    fia_v = v_b if v_ok else v_b.contiguous()
                    fia_layout = "BSND"

            def _fia_finish(res):
                return res.transpose(1, 2) if fia_layout == "BSND" else res

            if attn_mask is None:
                if is_causal and query_length != source_length:
                    return None
                # Lazy / graph-capture equal-length prefill (1 < S <= 2048, D <= 256):
                # prefer FA_V1 (aclnnFlashAttentionScore via psetype=0) over FIA_V2.
                if 1 < query_length == source_length <= 2048 and head_dim <= 256 and head_dim % 16 == 0:
                    scaled_dot_product_attention_acl.backend_name = "acl_flash_attention_score_v1"
                    return _fia_finish(FlashAttentionACL(
                        query_heads,
                        fia_layout,
                        scale=scale_factor,
                        prob=1.0,
                        nexttokens=0 if is_causal else 2147483647,
                        sparsemode=2 if is_causal else 0,
                        psetype=0,
                    )(fia_q, fia_k, fia_v, None, None, None, _compressed_causal_mask() if is_causal else None))

            if is_causal:
                if query_length != source_length:
                    return None
                if query_length > 1:
                    scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                    return _fia_finish(FusedInferAttentionACL(
                        query_heads, key_heads, scale_factor, layout=fia_layout,
                        sparse_mode=2, inner_precise=0, next_tokens=0,
                    )(fia_q, fia_k, fia_v, None, _compressed_causal_mask()))
                scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                return _fia_finish(FusedInferAttentionACL(
                    query_heads, key_heads, scale_factor, layout=fia_layout, sparse_mode=0, inner_precise=0
                )(fia_q, fia_k, fia_v))
            if attn_mask is None:
                scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                return _fia_finish(FusedInferAttentionACL(
                    query_heads, key_heads, scale_factor, layout=fia_layout, sparse_mode=0, inner_precise=0
                )(fia_q, fia_k, fia_v))
            if bool_atten_mask is not None and len(bool_atten_mask.shape) == 4:
                bm = tuple(int(d) for d in bool_atten_mask.shape)
                if bm[0] in (1, batch) and bm[1] == 1 and bm[2] == query_length and bm[3] == source_length:
                    scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                    return _mask_out(_fia_finish(FusedInferAttentionACL(
                        query_heads, key_heads, scale_factor, layout=fia_layout, sparse_mode=0, inner_precise=0
                    )(fia_q, fia_k, fia_v, None, bool_atten_mask)))
            if real_shift is not None:
                scaled_dot_product_attention_acl.backend_name = "acl_fused_infer_attention_v2"
                return _mask_out(_fia_finish(FusedInferAttentionACL(
                    query_heads, key_heads, scale_factor, layout=fia_layout, sparse_mode=0, inner_precise=0
                )(fia_q, fia_k, fia_v, real_shift, None)))

    if head_dim > 256:
        return None

    causal_mask = bool_atten_mask
    sparse_mode = 0
    if is_causal:
        if query_length != source_length:
            return None
        if query_length > 1:
            causal_mask = _compressed_causal_mask()
            sparse_mode = 2
    if drop_p == 0.0 and decode_single and dtype_name == "bfloat16" and not training and kernel_available("IncreFlashAttention"):
        scaled_dot_product_attention_acl.backend_name = "acl_incre_flash_attention_v4"
        return IncreFlashAttentionACL(query_heads, key_heads, scale_factor)(query, key, value)

    # Zero-copy BSND fast path: when Q/K/V are all transpose(1, 2) views of
    # contiguous BSND tensors (standard transformer multi-head attention), run
    # CANN FlashAttentionScore natively in BSND and return out.transpose(1, 2),
    # eliminating 4x contiguous copies in forward and 4x in backward.
    def _peel_bsnd(t):
        axes = t._transpose_view_axes()
        is_t12 = (len(axes) == 4 and axes[0] == 0 and axes[1] == 2 and axes[2] == 1 and axes[3] == 3)
        if not t._storage_is_contiguous() or is_t12:
            cand = t.transpose(1, 2)
            if cand._storage_is_contiguous():
                return cand, True
            if is_t12:
                return cand, False
        return None, False
    q_bsnd, q_ok = _peel_bsnd(query)
    if q_bsnd is not None:
        k_bsnd, k_ok = _peel_bsnd(key)
        v_bsnd, v_ok = _peel_bsnd(value)
        if k_bsnd is not None and v_bsnd is not None and (int(q_ok) + int(k_ok) + int(v_ok)) >= 2:
            if not q_ok:
                q_bsnd = q_bsnd.contiguous()
            if not k_ok:
                k_bsnd = k_bsnd.contiguous()
            if not v_ok:
                v_bsnd = v_bsnd.contiguous()
            scaled_dot_product_attention_acl.backend_name = "acl_flash_attention_score_v2"
            keep_prob = 1.0 - drop_p
            out_bsnd = FlashAttentionACL(
                query_heads,
                "BSND",
                scale=scale_factor,
                prob=keep_prob,
                sparsemode=sparse_mode,
                psetype=0 if real_shift is not None else 1,
            )(q_bsnd, k_bsnd, v_bsnd, real_shift, None, None, causal_mask)
            return _mask_out(out_bsnd.transpose(1, 2))

    scaled_dot_product_attention_acl.backend_name = "acl_flash_attention_score_v2"
    return _mask_out(FlashAttentionACL(
        query_heads,
        "BNSD",
        scale=scale_factor,
        prob=1.0 - drop_p,
        sparsemode=sparse_mode,
        psetype=0 if real_shift is not None else 1,
    )(query, key, value, real_shift, None, None, causal_mask))


scaled_dot_product_attention_acl.backend_name = "acl_flash_attention_score_v2"


def fused_attention_gqa_acl(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_kwargs
):
    """Native GQA dispatch adapter for jt.nn.scaled_dot_product_attention."""
    return scaled_dot_product_attention_acl(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=True,
    )
