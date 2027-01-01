"""Torch-compatible ``torch.nn.attention.bias`` implementation."""

from enum import IntEnum, auto
import operator
import types as _types
from warnings import warn

import jittor as jt

from ...context import get_install_context
from ..cuda.api import (
    SDPAParams,
    can_use_efficient_attention,
    can_use_flash_attention,
    is_flash_attention_available,
)

__all__ = ["causal_upper_left", "causal_lower_right", "CausalVariant", "CausalBias"]


class CausalVariant(IntEnum):
    UPPER_LEFT = auto()
    LOWER_RIGHT = auto()


CausalVariant.__module__ = "torch.nn.attention.bias"

_CAUSAL_BIAS_CLASS_CACHE = {}


def _target_ns():
    return get_install_context(jt).target_namespace


def _validate_sdpa_tensors(query, key, value):
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError(
            f"Expected query, key, and value to have the same dtype, "
            f"but got query.dtype: {query.dtype}, key.dtype: {key.dtype}, "
            f"and value.dtype: {value.dtype} instead."
        )
    if query.device != key.device or query.device != value.device:
        raise ValueError(
            f"Expected query, key, and value to have the same device type, "
            f"but got query.device: {query.device}, key.device: {key.device}, "
            f"and value.device: {value.device} instead."
        )
    if query.dim() < 2 or key.dim() < 2 or value.dim() < 2:
        raise ValueError(
            f"Expected query, key, and value to all be  at least 2 dimensional, but got query.dim: "
            f"{query.dim()}, key.dim: {key.dim()} and value.dim: {value.dim()} instead."
        )


def _size_index(size, position):
    try:
        return operator.index(size)
    except TypeError:
        raise TypeError(
            f"new(): argument 'size' failed to unpack the object at pos {position} "
            f'with error "type must be tuple of ints,but got {type(size).__name__}"'
        ) from None


def _make_causal_bias_class(tensor_cls):
    cached = _CAUSAL_BIAS_CLASS_CACHE.get(tensor_cls)
    if cached is not None:
        return cached

    class CausalBias(tensor_cls):
        """Bias subclass representing upper-left or lower-right causal attention."""

        _is_torch_causal_bias = True

        def __new__(cls, variant, seq_len_q, seq_len_kv):
            if not isinstance(variant, CausalVariant):
                raise AssertionError(
                    f"variant must be a CausalVariant, got {type(variant).__name__}"
                )
            target = _target_ns()
            shape = (int(variant), _size_index(seq_len_q, 2), _size_index(seq_len_kv, 3))
            for dim in shape:
                if dim < 0:
                    raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {list(shape)}")
            inst = target.empty(
                shape,
                dtype=target.get_default_dtype(),
                device="cpu",
            )
            inst.__class__ = cls
            return inst

        def __init__(self, variant, seq_len_q, seq_len_kv):
            self.variant = variant
            # Tensor construction accepts bool sizes. Preserve them for the
            # stricter positional overload of ones() used by _materialize.
            self.seq_len_q = seq_len_q if isinstance(seq_len_q, bool) else self.shape[1]
            self.seq_len_kv = seq_len_kv if isinstance(seq_len_kv, bool) else self.shape[2]
            if self.seq_len_q > self.seq_len_kv and variant == CausalVariant.LOWER_RIGHT:
                warn(
                    "Lower right causal bias will produce NaNs in the output when seq_len_q > seq_len_kv!",
                    stacklevel=2,
                )

        def _upper_left(self, device):
            target = _target_ns()
            return target.tril(
                target.ones(self.seq_len_q, self.seq_len_kv, device=device, dtype=target.bool)
            )

        def _lower_right(self, device):
            target = _target_ns()
            diagonal_offset = self.seq_len_kv - self.seq_len_q
            return target.tril(
                target.ones(
                    self.seq_len_q, self.seq_len_kv, device=device, dtype=target.bool
                ),
                diagonal=diagonal_offset,
            )

        def _materialize(self, device=None):
            target = _target_ns()
            if device is None:
                device = target.device("cpu")
            if isinstance(self.seq_len_q, bool):
                raise TypeError(
                    "ones() received an invalid combination of arguments - got "
                    f"(bool, {type(self.seq_len_kv).__name__}, dtype=torch.dtype, "
                    "device=torch.device), but expected one of:"
                )
            if self.variant == CausalVariant.UPPER_LEFT:
                return self._upper_left(device)
            if self.variant == CausalVariant.LOWER_RIGHT:
                return self._lower_right(device)
            raise ValueError(
                f"CausalBias.variant must be a CausalVariant type, but found: {self.variant}"
            )

        @staticmethod
        def _dispatch(
            query,
            key,
            value,
            attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            enable_gqa=False,
        ):
            if is_causal:
                raise ValueError("CausalBias should not be used with causal=True")
            target = _target_ns()
            F = target.nn.functional
            if (
                attn_mask.seq_len_q == attn_mask.seq_len_kv
                or attn_mask.variant == CausalVariant.UPPER_LEFT
            ):
                return F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=True,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
            if attn_mask.variant == CausalVariant.LOWER_RIGHT:
                _validate_sdpa_tensors(query, key, value)
                attn_pkg = getattr(target.nn, "attention", None)
                raise_warn = getattr(attn_pkg, "_raise_kernel_warnings", None)
                if raise_warn is not None:
                    raise_warn(
                        SDPAParams(query, key, value, None, dropout_p, is_causal, enable_gqa)
                    )
                return F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask._materialize(query.device),
                    dropout_p=dropout_p,
                    is_causal=False,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
            raise ValueError(
                f"CausalBias.variant must be a CausalVariant type, but found: {attn_mask.variant}"
            )

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            target = _target_ns()
            if func is target.nn.functional.scaled_dot_product_attention:
                return cls._dispatch(*args, **kwargs)
            return super().__torch_function__(func, types, args, kwargs)

        def __repr__(self):
            return self._materialize().__repr__()

    CausalBias.__module__ = "torch.nn.attention.bias"
    _CAUSAL_BIAS_CLASS_CACHE[tensor_cls] = CausalBias
    return CausalBias


def _active_causal_bias_cls():
    return _make_causal_bias_class(_target_ns().Tensor)


def causal_upper_left(*size):
    if len(size) != 2:
        raise AssertionError("causal_upper_left only supports 2D tensors")
    seq_len_q, seq_len_kv = size
    return _active_causal_bias_cls()(CausalVariant.UPPER_LEFT, seq_len_q, seq_len_kv)


def causal_lower_right(*size):
    if len(size) != 2:
        raise AssertionError("causal_lower_right only supports 2D tensors")
    seq_len_q, seq_len_kv = size
    return _active_causal_bias_cls()(CausalVariant.LOWER_RIGHT, seq_len_q, seq_len_kv)


causal_upper_left.__module__ = "torch.nn.attention.bias"
causal_lower_right.__module__ = "torch.nn.attention.bias"


def install_attention_bias(active_registry):
    target = active_registry.target_namespace
    causal_bias_cls = _make_causal_bias_class(target.Tensor)
    mod = active_registry.get("torch.nn.attention.bias")
    if mod is None or getattr(mod, "__name__", None) != "torch.nn.attention.bias":
        mod = _types.ModuleType("torch.nn.attention.bias")
    mod.__all__ = list(__all__)
    mod.CausalVariant = CausalVariant
    mod.CausalBias = causal_bias_cls
    mod.causal_upper_left = causal_upper_left
    mod.causal_lower_right = causal_lower_right
    mod.SDPAParams = SDPAParams
    mod.can_use_flash_attention = can_use_flash_attention
    mod.can_use_efficient_attention = can_use_efficient_attention
    mod.is_flash_attention_available = is_flash_attention_available
    return active_registry.publish("torch.nn.attention.bias", mod, replace=True)
