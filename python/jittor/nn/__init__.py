"""Neural-network facade composed from stable physical implementation modules."""

# ruff: noqa: F401, F403

from abc import abstractmethod
import collections
from collections import OrderedDict
from functools import partial
import math
import os

import jittor as jt
from jittor import Module, init
import numpy as np

from jittor.misc import CTCLoss
from jittor.optim import *
from jittor_utils import LOG

from . import backends as backends
from . import functional as functional
from . import modules as modules
from . import parallel as parallel
from .attention import (
    cumulative_sequence_lengths,
    sequence_lengths,
    varlen_scaled_dot_product_attention,
)
from .fused_moe import (
    fused_moe,
    moe_align_block_size,
    moe_shuffle_rows,
    moe_sum,
    moe_unpermute,
)
from .moe_routing import (
    moe_batched_align_block_size,
    moe_grouped_align_block_size,
    moe_grouped_topk,
    moe_hash_route,
    moe_permute,
    moe_topk,
)
from .mla_cache import (
    mla_concat,
    mla_concat_and_cache,
    paged_cache_gather,
    paged_indexer_gather,
    quantize_and_cache_indexer,
    quantize_and_cache_mla,
)
from .gated_ops import GatedRMSNorm, ReLU2, gated_rms_norm, relu2
from .hadamard import hadamard_transform
from .paged_attention import (
    merge_attn_states,
    paged_attention,
    paged_attention_with_kv_update,
    reshape_and_cache,
)
from .sequence_metadata import (
    paged_block_metadata,
    paged_slot_mapping,
    ragged_gather_rows,
    ragged_positions,
    ragged_scatter_suffix,
)
from .paged_attention_lse import paged_attention_lse, reshape_and_cache_separate
from .serving_ops import (
    dual_rms_norm,
    fused_add_rms_norm,
    has_qk_rms_norm_rotary,
    qk_rms_norm_rotary,
    qkv_split_qk_rms_norm_rotary,
    rms_norm,
    rotary_emb,
    rotary_embedding,
    silu_and_mul,
    silu_and_mul_with_clamp,
    swiglu_oai,
)
from .serving_selection import (
    apply_repetition_penalty,
    gelu_and_mul,
    per_token_group_quant_int8,
    ragged_topk_indices,
    vocab_parallel_embedding,
)
from .serving_norm_rope import qk_rms_norm_rotary_separate, rms_norm_exact, rotary_inv_freq
from .dual_grid import finalize_dual_grid_mesh_cuda
from .functional import *
from .legacy_complex import ComplexNumber
from .modules import *
from jittor.backends.cuda.kernels.nn.packed_qkv_cuda import packed_qkv_rms_rope_cuda
from jittor.backends.cuda.kernels.nn.rms_norm_cuda import multihead_rms_norm_cuda
from jittor.backends.cuda.kernels.nn.rope_cuda import partial_rotary_embedding_cuda
from jittor.sparse.convolution import (
    build_submanifold_conv3d_neighbors,
    submanifold_conv3d,
)
from .utils import skip_init
from ._bindings import install_var_bindings as _install_var_bindings
from .._install_order import record as _record_install


_install_var_bindings()
# See jittor/_install_order.py: the order these patches run in is the contract.
_record_install("nn.var_bindings")
del _install_var_bindings
del _record_install

# Importing a private submodule attaches it to its parent package. These are
# implementation details used during facade construction, not facade exports.
globals().pop("_bindings", None)
globals().pop("_cuda_inference", None)

# Keep the historical jt.pool namespace after its canonical NN owners are ready.
# These imports are placed here on purpose (E402): they need the facade above.
from jittor import pool as _legacy_pool  # noqa: E402
from .functional.pooling._state import PoolingStateView as _PoolingStateView  # noqa: E402
import sys as _sys  # noqa: E402

_sys.modules[__name__].__class__ = _PoolingStateView
del _legacy_pool, _PoolingStateView, _sys
