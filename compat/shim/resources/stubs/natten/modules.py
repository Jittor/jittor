"""Jittor-backed NATTEN NeighborhoodAttention{1,2,3}D modules."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from .functional import _normalize_tuple, na1d, na2d, na3d

__all__ = [
    "NeighborhoodAttention1D",
    "NeighborhoodAttention2D",
    "NeighborhoodAttention3D",
]


class _NeighborhoodAttentionND(nn.Module):
    _na_dim: int = 2
    _na_fn = staticmethod(na2d)

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]] = 1,
        dilation: Union[int, Sequence[int]] = 1,
        is_causal: Union[bool, Sequence[bool]] = False,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if num_heads <= 0 or embed_dim <= 0 or embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.na_dim = self._na_dim
        self.expected_input_tensor_rank = self.na_dim + 2
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.kernel_size = _normalize_tuple(kernel_size, self.na_dim, "kernel_size", int)
        self.stride = _normalize_tuple(stride, self.na_dim, "stride", int)
        self.dilation = _normalize_tuple(dilation, self.na_dim, "dilation", int)
        self.is_causal = _normalize_tuple(is_causal, self.na_dim, "is_causal", bool)
        if min(self.kernel_size) < 2 or min(self.dilation) < 1 or any(
                not 1 <= s <= k for s, k in zip(self.stride, self.kernel_size)):
            raise ValueError("Invalid kernel_size, stride or dilation")
        self.scale = self.head_dim ** -0.5 if qk_scale is None else qk_scale
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != self.expected_input_tensor_rank:
            raise ValueError(f"Expected input rank {self.expected_input_tensor_rank}, got {x.ndim}")
        if x.shape[-1] != self.embed_dim:
            raise ValueError(f"Expected embedding dimension {self.embed_dim}, got {x.shape[-1]}")
        spatial = x.shape[1:-1]
        B = x.shape[0]
        qkv = self.qkv(x).reshape(B, *spatial, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1 + self._na_dim)
        out = self._na_fn(
            q, k, v,
            kernel_size=self.kernel_size,
            stride=self.stride,
            dilation=self.dilation,
            is_causal=self.is_causal,
            scale=self.scale,
        )
        out = out.reshape(B, *spatial, self.embed_dim)
        return self.proj_drop(self.proj(out))


class NeighborhoodAttention1D(_NeighborhoodAttentionND):
    _na_dim = 1
    _na_fn = staticmethod(na1d)


class NeighborhoodAttention2D(_NeighborhoodAttentionND):
    _na_dim = 2
    _na_fn = staticmethod(na2d)


class NeighborhoodAttention3D(_NeighborhoodAttentionND):
    _na_dim = 3
    _na_fn = staticmethod(na3d)
