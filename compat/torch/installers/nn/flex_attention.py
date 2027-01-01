"""Torch-compatible ``torch.nn.attention.flex_attention`` implementation."""

import contextlib
from dataclasses import dataclass
from enum import Enum
import functools
import inspect
import itertools
import math
import operator
import types as _types
from typing import Any, Literal, NamedTuple, TypedDict
import warnings

import jittor as jt

from ...context import get_install_context

__all__ = [
    "BlockMask",
    "flex_attention",
    "AuxOutput",
    "AuxRequest",
    "FlexKernelOptions",
    "create_block_mask",
    "create_mask",
    "or_masks",
    "and_masks",
    "noop_mask",
]

_DEFAULT_SPARSE_BLOCK_SIZE = 128
_LARGE_SPARSE_BLOCK_SIZE = 1 << 30
_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = False
_WARNINGS_SHOWN = set()
_VALID_BACKENDS = ("AUTO", "TRITON", "FLASH", "TRITON_DECODE")
_Backend = Literal["AUTO", "TRITON", "FLASH", "TRITON_DECODE"]


def _target_ns():
    return get_install_context(jt).target_namespace


def _flex_mod():
    target = _target_ns()
    attn = getattr(getattr(target, "nn", None), "attention", None)
    return getattr(attn, "flex_attention", None)


def _warn_once(warning_id, message, category=UserWarning):
    if warning_id not in _WARNINGS_SHOWN:
        warnings.warn(message, category, stacklevel=2)
        _WARNINGS_SHOWN.add(warning_id)


class FlexKernelOptions(TypedDict, total=False):
    num_warps: int
    num_stages: int
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_M1: int
    BLOCK_N1: int
    BLOCK_M2: int
    BLOCK_N2: int
    PRESCALE_QK: bool
    ROWS_GUARANTEED_SAFE: bool
    BLOCKS_ARE_CONTIGUOUS: bool
    WRITE_DQ: bool
    FORCE_USE_FLEX_ATTENTION: bool
    USE_TMA: bool
    kpack: int
    matrix_instr_nonkdim: int
    waves_per_eu: int
    BACKEND: _Backend


class AuxRequest(NamedTuple):
    lse: bool = False
    max_scores: bool = False


class AuxOutput(NamedTuple):
    lse: Any = None
    max_scores: Any = None


@dataclass(frozen=True)
class _FallbackGetAttrKey:
    name: str

    def __str__(self) -> str:
        return f".{self.name}"

    def get(self, obj: Any) -> Any:
        return getattr(obj, self.name)


def _resolve_getattr_key(target=None):
    if target is None:
        ctx = get_install_context(jt, required=False)
        target = ctx.target_namespace if ctx is not None else None
    pytree = getattr(getattr(target, "utils", None), "_pytree", None) if target is not None else None
    return getattr(pytree, "GetAttrKey", _FallbackGetAttrKey)


GetAttrKey = _FallbackGetAttrKey


@contextlib.contextmanager
def setup_compilation_env():
    yield "inductor"


class _ModificationType(Enum):
    SCORE_MOD = 1
    MASK_MOD = 2
    UNKNOWN = 3


def _get_mod_type(fn) -> _ModificationType:
    if hasattr(fn, "__code__"):
        code = fn.__code__
        num_positional_total = code.co_argcount
        defaults = ()
        if hasattr(fn, "__defaults__"):
            defaults = fn.__defaults__ or ()
        num_positional_args = num_positional_total - len(defaults)
    else:
        num_positional_args = sum(
            1
            for param in inspect.signature(fn).parameters.values()
            if (
                param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and param.default is inspect.Parameter.empty
            )
        )
    if num_positional_args != 5 and num_positional_args != 4:
        raise AssertionError(
            f"Expected 4 or 5 positional args, got {num_positional_args}"
        )
    if num_positional_args == 5:
        return _ModificationType.SCORE_MOD
    return _ModificationType.MASK_MOD


def _identity(score, batch, head, token_q, token_kv):
    return score


def noop_mask(batch, head, token_q, token_kv):
    """Return a scalar boolean True tensor on ``batch.device``."""
    target = _target_ns()
    return batch.new_ones(size=(), dtype=target.bool, device=batch.device)


def _sliced_mask_mod_error(batch, head, token_q, token_kv):
    raise RuntimeError(
        "Cannot use mask_mod from a sliced BlockMask. "
        "When you slice a BlockMask using [], the mask_mod attribute is reset. "
        "You must set it from the original BlockMask's mask_mod."
    )


def _ordered_to_dense(num_blocks_in_row, col_indices):
    target = _target_ns()
    num_rows = int(col_indices.shape[-2])
    num_cols = int(col_indices.shape[-1])
    batch_dims = tuple(int(s) for s in num_blocks_in_row.shape[:-1])
    device = num_blocks_in_row.device
    if num_cols == 0 or num_rows == 0:
        return target.zeros((*batch_dims, num_rows, num_cols), dtype=target.int32, device=device)
    dense_mask = target.zeros((*batch_dims, num_rows, num_cols + 1), dtype=target.int32, device=device)
    col_range = target.arange(num_cols, dtype=target.int32, device=device)
    index_mask = col_range < num_blocks_in_row.unsqueeze(-1)
    valid_indices = target.where(index_mask, col_indices, num_cols).to(dtype=target.int64)
    ones = target.ones_like(valid_indices, dtype=target.int32)
    dense_mask.scatter_(-1, valid_indices, ones)
    return dense_mask[..., :num_cols].contiguous()


def _dense_to_ordered(dense_mask):
    target = _target_ns()
    dense_i32 = dense_mask.to(dtype=target.int32)
    num_blocks_in_row = dense_i32.sum(dim=-1)
    num_cols = int(dense_i32.shape[-1])
    if num_cols <= 1:
        col_indices = target.zeros(tuple(int(s) for s in dense_i32.shape), dtype=target.int32, device=dense_i32.device)
    else:
        # Strict tie-breaking key guarantees stable descending order across CPU and CUDA sorts.
        col_idx = target.arange(num_cols, dtype=target.int64, device=dense_i32.device)
        neg_key = (-dense_i32.to(dtype=target.int64)) * (num_cols + 1) + col_idx
        col_indices = target.argsort(neg_key, dim=-1, descending=False)
    return (
        num_blocks_in_row.to(dtype=target.int32).contiguous(),
        col_indices.to(dtype=target.int32).contiguous(),
    )


def _transpose_ordered(num_blocks_in_row, col_indices):
    dense = _ordered_to_dense(num_blocks_in_row, col_indices)
    return _dense_to_ordered(dense.transpose(-2, -1))


def _adjust_num_blocks_and_indices(num_blocks, indices, new_num_rows, new_num_cols):
    target = _target_ns()
    indices = indices[:, :, :new_num_rows, :new_num_cols]
    num_blocks = num_blocks[:, :, :new_num_rows]
    num_blocks = target.where(num_blocks < new_num_cols, num_blocks, new_num_cols)
    num_blocks = target.sum(indices < num_blocks[:, :, :, None], dim=-1).to(target.int32)
    return num_blocks, indices


def _closure_contents(fn):
    closure = getattr(fn, "__closure__", None)
    if closure is None:
        return ()
    return tuple(cell.cell_contents for cell in closure)


class _MaskModWrapper:
    __slots__ = ("fn",)

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __eq__(self, other):
        if not isinstance(other, _MaskModWrapper):
            return False
        if self.fn is other.fn:
            return True
        if (
            inspect.isfunction(self.fn)
            and inspect.isfunction(other.fn)
            and self.fn.__code__ == other.fn.__code__
            and _closure_contents(self.fn) == _closure_contents(other.fn)
        ):
            return True
        return False

    def __hash__(self):
        if inspect.isfunction(self.fn):
            return hash(self.fn.__code__)
        return hash(self.fn)

    def __repr__(self):
        return f"_MaskModWrapper({self.fn})"


class BlockMask:
    _TENSOR_ATTRS = [
        "kv_num_blocks",
        "kv_indices",
        "full_kv_num_blocks",
        "full_kv_indices",
        "q_num_blocks",
        "q_indices",
        "full_q_num_blocks",
        "full_q_indices",
    ]
    _CONTEXT_ATTRS = [
        "seq_lengths",
        "BLOCK_SIZE",
        "mask_mod",
    ]

    def __init__(
        self,
        seq_lengths,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        BLOCK_SIZE,
        mask_mod,
    ) -> None:
        if kv_num_blocks is None:
            raise AssertionError("kv_num_blocks must be provided")
        if kv_indices is None:
            raise AssertionError("kv_indices must be provided")
        if kv_indices.dim() < 2:
            raise RuntimeError("BlockMask must have at least 2 dimensions")
        if (full_kv_num_blocks is None) != (full_kv_indices is None):
            raise AssertionError(
                "full_kv_num_blocks and full_kv_indices must be both provided or omitted"
            )
        if (full_q_num_blocks is None) != (full_q_indices is None):
            raise AssertionError(
                "full_q_num_blocks and full_q_indices must be both provided or omitted"
            )
        self.seq_lengths = tuple(int(x) for x in seq_lengths)
        self.kv_num_blocks = kv_num_blocks
        self.kv_indices = kv_indices
        self.full_kv_num_blocks = full_kv_num_blocks
        self.full_kv_indices = full_kv_indices
        self.q_num_blocks = q_num_blocks
        self.q_indices = q_indices
        self.full_q_num_blocks = full_q_num_blocks
        self.full_q_indices = full_q_indices
        self.BLOCK_SIZE = (
            (int(BLOCK_SIZE), int(BLOCK_SIZE))
            if isinstance(BLOCK_SIZE, int)
            else (int(BLOCK_SIZE[0]), int(BLOCK_SIZE[1]))
        )
        self.mask_mod = mask_mod

    @classmethod
    def from_kv_blocks(
        cls,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
        mask_mod=None,
        seq_lengths=None,
        compute_q_blocks=True,
    ):
        if kv_indices.dim() < 2:
            raise RuntimeError("BlockMask must have at least 2 dimensions")
        if (full_kv_num_blocks is None) != (full_kv_indices is None):
            raise AssertionError(
                "full_kv_num_blocks and full_kv_indices must be both provided or omitted"
            )
        if compute_q_blocks:
            q_num_blocks, q_indices = _transpose_ordered(kv_num_blocks, kv_indices)
            if full_kv_num_blocks is not None:
                full_q_num_blocks, full_q_indices = _transpose_ordered(
                    full_kv_num_blocks, full_kv_indices
                )
            else:
                full_q_num_blocks, full_q_indices = None, None
        else:
            q_num_blocks, q_indices = None, None
            full_q_num_blocks, full_q_indices = None, None

        if isinstance(BLOCK_SIZE, int):
            BLOCK_SIZE = (BLOCK_SIZE, BLOCK_SIZE)
        mask_mod = mask_mod if mask_mod is not None else noop_mask
        if seq_lengths is None:
            q_length = int(kv_indices.shape[-2]) * int(BLOCK_SIZE[0])
            kv_length = int(kv_indices.shape[-1]) * int(BLOCK_SIZE[1])
            seq_lengths = (q_length, kv_length)
        return cls(
            seq_lengths=seq_lengths,
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks,
            full_kv_indices=full_kv_indices,
            q_num_blocks=q_num_blocks,
            q_indices=q_indices,
            full_q_num_blocks=full_q_num_blocks,
            full_q_indices=full_q_indices,
            BLOCK_SIZE=BLOCK_SIZE,
            mask_mod=mask_mod,
        )

    def as_tuple(self, flatten=True):
        if flatten:
            block_size = (self.BLOCK_SIZE[0], self.BLOCK_SIZE[1])
            seq_lengths = (self.seq_lengths[0], self.seq_lengths[1])
        else:
            block_size = (self.BLOCK_SIZE,)
            seq_lengths = (self.seq_lengths,)
        return (
            *seq_lengths,
            self.kv_num_blocks,
            self.kv_indices,
            self.full_kv_num_blocks,
            self.full_kv_indices,
            self.q_num_blocks,
            self.q_indices,
            self.full_q_num_blocks,
            self.full_q_indices,
            *block_size,
            self.mask_mod,
        )

    @property
    def shape(self):
        *batch_dims, _, _ = self.kv_indices.shape
        return tuple(int(d) for d in batch_dims) + tuple(self.seq_lengths)

    def __str__(self) -> str:
        s = f"BlockMask(shape={self.shape}, sparsity={self.sparsity():.2f}%, \n"
        mask_str = self.to_string().strip()
        s += mask_str
        s += "\n)"
        return s

    def __getitem__(self, index) -> "BlockMask":
        index = (index,) if not isinstance(index, tuple) else index
        padded = (*index, slice(None), slice(None), slice(None))[:3]
        sizes = tuple(int(s) for s in self.kv_num_blocks.shape[:3])
        norm_index = tuple(
            (slice(i + n, i + n + 1) if -n <= i < 0 else slice(i, i + 1))
            if isinstance(i, int)
            else i
            for i, n in zip(padded, sizes)
        )
        new_kv_num_blocks = self.kv_num_blocks[norm_index]
        new_kv_indices = self.kv_indices[norm_index]
        if self.full_kv_num_blocks is not None:
            new_full_kv_num_blocks = self.full_kv_num_blocks[norm_index]
            new_full_kv_indices = self.full_kv_indices[norm_index]
        else:
            new_full_kv_num_blocks = None
            new_full_kv_indices = None
        return BlockMask.from_kv_blocks(
            new_kv_num_blocks,
            new_kv_indices,
            new_full_kv_num_blocks,
            new_full_kv_indices,
            BLOCK_SIZE=self.BLOCK_SIZE,
            mask_mod=_sliced_mask_mod_error,
            seq_lengths=self.seq_lengths,
            compute_q_blocks=self.q_indices is not None,
        )

    def __repr__(self) -> str:
        def shape_or_none(x):
            return x.shape if x is not None else None

        return (
            f"BlockMask(\n"
            f"    kv_num_blocks={self.kv_num_blocks.shape},\n"
            f"    kv_indices={self.kv_indices.shape},\n"
            f"    full_kv_num_blocks={shape_or_none(self.full_kv_num_blocks)},\n"
            f"    full_kv_indices={shape_or_none(self.full_kv_indices)},\n"
            f"    q_num_blocks={shape_or_none(self.q_num_blocks)},\n"
            f"    q_indices={shape_or_none(self.q_indices)},\n"
            f"    full_q_num_blocks={shape_or_none(self.full_q_num_blocks)},\n"
            f"    full_q_indices={shape_or_none(self.full_q_indices)},\n"
            f"    BLOCK_SIZE={self.BLOCK_SIZE},\n"
            f"    shape={self.shape},\n"
            f"    sparsity={self.sparsity():.2f}%,\n"
            f"    mask_mod={self.mask_mod.__name__ if hasattr(self.mask_mod, '__name__') else self.mask_mod}\n"
            f")"
        )

    def _adjust(self, new_q_len, new_kv_len):
        new_num_rows = (new_q_len + self.BLOCK_SIZE[0] - 1) // self.BLOCK_SIZE[0]
        new_num_cols = (new_kv_len + self.BLOCK_SIZE[1] - 1) // self.BLOCK_SIZE[1]
        new_kv_num_blocks, new_kv_indices = _adjust_num_blocks_and_indices(
            self.kv_num_blocks, self.kv_indices, new_num_rows, new_num_cols
        )
        if self.full_kv_num_blocks is not None:
            new_full_kv_num_blocks, new_full_kv_indices = _adjust_num_blocks_and_indices(
                self.full_kv_num_blocks,
                self.full_kv_indices,
                new_num_rows,
                new_num_cols,
            )
        else:
            new_full_kv_num_blocks = None
            new_full_kv_indices = None
        return self.from_kv_blocks(
            new_kv_num_blocks,
            new_kv_indices,
            new_full_kv_num_blocks,
            new_full_kv_indices,
            self.BLOCK_SIZE,
            self.mask_mod,
            seq_lengths=(new_q_len, new_kv_len),
        )

    def numel(self):
        return functools.reduce(operator.mul, self.shape, 1)

    def sparsity(self) -> float:
        total_size = self.numel()
        if total_size == 0:
            return 0.0
        computed_blocks = self.kv_num_blocks.sum()
        if self.full_kv_num_blocks is not None:
            computed_blocks = computed_blocks + self.full_kv_num_blocks.sum()
        computed_size = computed_blocks.item() * self.BLOCK_SIZE[0] * self.BLOCK_SIZE[1]
        dense_ratio = computed_size / total_size
        return 100.0 * (1.0 - dense_ratio)

    def to_dense(self):
        partial_dense = _ordered_to_dense(self.kv_num_blocks, self.kv_indices)
        if self.full_kv_num_blocks is not None:
            return partial_dense | _ordered_to_dense(
                self.full_kv_num_blocks, self.full_kv_indices
            )
        return partial_dense

    def to_string(self, grid_size=(20, 20), limit=4):
        dense_mask = self.to_dense()
        *batch_dims, num_rows, num_cols = (int(s) for s in dense_mask.shape)
        if grid_size == -1:
            max_rows = num_rows
            max_cols = num_cols
        elif isinstance(grid_size, int):
            max_rows = grid_size
            max_cols = grid_size
        else:
            max_rows, max_cols = grid_size

        def create_block_vis(*batch_idx):
            vis = f"{batch_idx}\n"

            def summarize_section(section) -> str:
                percentage = section.float().mean().item()
                if percentage == 1:
                    return "\u2588"
                if percentage == 0:
                    return " "
                return "\u2591"

            def cdiv(a, b):
                return (a + (b - 1)) // b

            row_step = max(1, cdiv(num_rows, max(1, max_rows)))
            col_step = max(1, cdiv(num_cols, max(1, max_cols)))
            for r in range(0, num_rows, row_step):
                for c in range(0, num_cols, col_step):
                    cur_mask = dense_mask
                    for idx in batch_idx:
                        cur_mask = cur_mask[idx]
                    char = summarize_section(cur_mask[r : r + row_step, c : c + col_step])
                    vis += char * 2
                vis += "\n"
            return vis

        total_vis = []
        for idx, batch_idx in enumerate(
            itertools.product(*[range(i) for i in batch_dims])
        ):
            if idx == limit:
                total_vis.append("...")
                total_vis.append("To print out more, set BlockMask.to_string(limit=N)")
                total_vis.append(
                    "You can also index (BlockMask[batch, head]) to choose a specific batch or head"
                )
                break
            total_vis.append(create_block_vis(*batch_idx))
        return "\n".join(total_vis)

    def to(self, device) -> "BlockMask":
        target = _target_ns()
        tensor_cls = target.Tensor
        mapped = tuple(
            x.to(device) if isinstance(x, tensor_cls) else x
            for x in self.as_tuple(flatten=False)
        )
        return BlockMask(*mapped)

    @staticmethod
    def _wrap_context_value(attr, value):
        if attr == "mask_mod":
            return _MaskModWrapper(value)
        return value

    @staticmethod
    def _unwrap_context_value(attr, value):
        if attr == "mask_mod":
            if not isinstance(value, _MaskModWrapper):
                raise AssertionError(f"Expected _MaskModWrapper, got {type(value)}")
            return value.fn
        return value

    def _flatten(self):
        tensors = tuple(getattr(self, attr) for attr in self._TENSOR_ATTRS)
        context = tuple(
            self._wrap_context_value(attr, getattr(self, attr))
            for attr in self._CONTEXT_ATTRS
        )
        return tensors, context

    @classmethod
    def _unflatten(cls, tensors, context):
        kwargs = {
            attr: cls._unwrap_context_value(attr, val)
            for attr, val in zip(cls._CONTEXT_ATTRS, context)
        }
        kwargs.update(zip(cls._TENSOR_ATTRS, tensors))
        return cls(**kwargs)

    def _flatten_with_keys(self):
        key_cls = _resolve_getattr_key()
        tensors = tuple(
            (key_cls(attr), getattr(self, attr)) for attr in self._TENSOR_ATTRS
        )
        context = tuple(
            (key_cls(attr), self._wrap_context_value(attr, getattr(self, attr)))
            for attr in self._CONTEXT_ATTRS
        )
        return tensors, context


def _broadcast_to_dim(x, dim):
    while x.dim() < dim:
        x = x.unsqueeze(0)
    return x


def _round_up_to_multiple(x, multiple):
    return (x + multiple - 1) // multiple * multiple


def _convert_mask_to_block_mask(
    mask,
    Q_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
    KV_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
    separate_full_blocks=False,
):
    target = _target_ns()
    if mask.dtype != target.bool:
        raise AssertionError(f"mask.dtype must be torch.bool, got {mask.dtype}")
    mask = _broadcast_to_dim(mask, 4)
    pad_kv = _round_up_to_multiple(int(mask.shape[-1]), KV_BLOCK_SIZE) - int(mask.shape[-1])
    pad_q = _round_up_to_multiple(int(mask.shape[-2]), Q_BLOCK_SIZE) - int(mask.shape[-2])
    if pad_kv or pad_q:
        mask = target.nn.functional.pad(mask, (0, pad_kv, 0, pad_q))
    B, H, Q, KV = (int(s) for s in mask.shape)
    if Q % Q_BLOCK_SIZE != 0:
        raise AssertionError(f"Q ({Q}) must be divisible by Q_BLOCK_SIZE ({Q_BLOCK_SIZE})")
    if KV % KV_BLOCK_SIZE != 0:
        raise AssertionError(f"KV ({KV}) must be divisible by KV_BLOCK_SIZE ({KV_BLOCK_SIZE})")
    if Q == 0 or KV == 0:
        empty = target.zeros((B, H, Q // Q_BLOCK_SIZE, KV // KV_BLOCK_SIZE), dtype=target.int8, device=mask.device)
        return (empty, empty.clone()) if separate_full_blocks else (empty, None)
    mask = mask.reshape(B, H, Q // Q_BLOCK_SIZE, Q_BLOCK_SIZE, KV // KV_BLOCK_SIZE, KV_BLOCK_SIZE)
    mask = mask.permute(0, 1, 2, 4, 3, 5)
    mask_block_sum = mask.to(dtype=target.int32).sum(dim=[-2, -1])
    if separate_full_blocks:
        full_block_sum = Q_BLOCK_SIZE * KV_BLOCK_SIZE
        full_blocks = (mask_block_sum == full_block_sum).to(dtype=target.int8)
        partial_blocks = ((mask_block_sum > 0) & (mask_block_sum < full_block_sum)).to(dtype=target.int8)
        return partial_blocks, full_blocks
    partial_blocks = (mask_block_sum > 0).to(dtype=target.int8)
    return partial_blocks, None


def or_masks(*mask_mods):
    if not all(callable(arg) for arg in mask_mods):
        raise RuntimeError(f"All inputs should be callable mask_mods: {mask_mods}")

    def or_mask(b, h, q_idx, kv_idx):
        target = _target_ns()
        result = b.new_zeros((), dtype=target.bool)
        for mask in mask_mods:
            result = result | mask(b, h, q_idx, kv_idx)
        return result

    return or_mask


def and_masks(*mask_mods):
    if not all(callable(arg) for arg in mask_mods):
        raise RuntimeError(f"All inputs should be callable mask_mods: {mask_mods}")

    def and_mask(b, h, q_idx, kv_idx):
        target = _target_ns()
        result = b.new_ones((), dtype=target.bool)
        for mask in mask_mods:
            result = result & mask(b, h, q_idx, kv_idx)
        return result

    return and_mask


def _create_sparse_block_from_block_mask(
    block_mask,
    mask_mod,
    seq_lengths,
    Q_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
    KV_BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
) -> BlockMask:
    partial_blocks, full_blocks = block_mask
    partial_bm = _dense_to_ordered(partial_blocks)
    if full_blocks is not None:
        full_bm = _dense_to_ordered(full_blocks)
    else:
        full_bm = (None, None)
    return BlockMask.from_kv_blocks(
        partial_bm[0],
        partial_bm[1],
        full_bm[0],
        full_bm[1],
        BLOCK_SIZE=(Q_BLOCK_SIZE, KV_BLOCK_SIZE),
        mask_mod=mask_mod,
        seq_lengths=seq_lengths,
    )


def _default_flex_device(target):
    acc = getattr(target, "accelerator", None)
    if acc is not None and hasattr(acc, "current_accelerator"):
        cur = acc.current_accelerator(check_available=True)
        if cur is not None:
            return cur
    cuda = getattr(target, "cuda", None)
    if cuda is not None and cuda.is_available():
        return "cuda"
    return "cpu"


def _check_mod_result(mod, out, tensor_type):
    if not isinstance(out, tensor_type):
        name = getattr(mod, "__name__", None) or repr(mod)
        raise ValueError(
            f"vmap({name}, ...): `{name}` must only return Tensors, got type {type(out)}. "
            "Did you mean to set out_dims= to None for output?"
        )


def _eval_mask_mod(mask_mod, B, H, Q_LEN, KV_LEN, device):
    target = _target_ns()
    b = target.arange(0, B, dtype=target.int32, device=device).reshape(B, 1, 1, 1)
    h = target.arange(0, H, dtype=target.int32, device=device).reshape(1, H, 1, 1)
    m = target.arange(0, Q_LEN, dtype=target.int32, device=device).reshape(1, 1, Q_LEN, 1)
    n = target.arange(0, KV_LEN, dtype=target.int32, device=device).reshape(1, 1, 1, KV_LEN)
    out = mask_mod(b, h, m, n)
    _check_mod_result(mask_mod, out, target.Tensor)
    return out.expand(B, H, Q_LEN, KV_LEN).contiguous()


def _eval_score_mod(score_mod, scores, device):
    if score_mod is None or score_mod is _identity:
        return scores
    target = _target_ns()
    B, H, Q_LEN, KV_LEN = (int(s) for s in scores.shape)
    b = target.arange(0, B, dtype=target.int32, device=device).reshape(B, 1, 1, 1)
    h = target.arange(0, H, dtype=target.int32, device=device).reshape(1, H, 1, 1)
    m = target.arange(0, Q_LEN, dtype=target.int32, device=device).reshape(1, 1, Q_LEN, 1)
    n = target.arange(0, KV_LEN, dtype=target.int32, device=device).reshape(1, 1, 1, KV_LEN)
    out = score_mod(scores, b, h, m, n)
    _check_mod_result(score_mod, out, target.Tensor)
    return out.to(dtype=scores.dtype).expand(B, H, Q_LEN, KV_LEN)


def create_mask(mod_fn, B, H, Q_LEN, KV_LEN, device=None):
    target = _target_ns()
    if device is None:
        device = _default_flex_device(target)
    if B is None:
        B = 1
    if H is None:
        H = 1
    mod_type = _get_mod_type(mod_fn)
    if mod_type == _ModificationType.SCORE_MOD:
        zeros = target.zeros((B, H, Q_LEN, KV_LEN), dtype=target.float32, device=device)
        out = _eval_score_mod(mod_fn, zeros, device)
        return (~target.isneginf(out)).contiguous()
    if mod_type == _ModificationType.MASK_MOD:
        return _eval_mask_mod(mod_fn, B, H, Q_LEN, KV_LEN, device)
    raise AssertionError


def create_block_mask(
    mask_mod,
    B,
    H,
    Q_LEN,
    KV_LEN,
    device=None,
    BLOCK_SIZE=_DEFAULT_SPARSE_BLOCK_SIZE,
    _compile=False,
) -> BlockMask:
    target = _target_ns()
    if device is None:
        device = _default_flex_device(target)
    mod_type = _get_mod_type(mask_mod)
    if mod_type != _ModificationType.MASK_MOD:
        raise AssertionError(
            f"create-block_mask requires a mask_mod function! Got {mask_mod}"
        )
    if B is None:
        B = 1
    if H is None:
        H = 1
    if isinstance(BLOCK_SIZE, int):
        Q_BLOCK_SIZE = BLOCK_SIZE
        KV_BLOCK_SIZE = BLOCK_SIZE
    else:
        Q_BLOCK_SIZE, KV_BLOCK_SIZE = BLOCK_SIZE
    if _compile:
        warnings.warn(
            "_compile flag on create_block_mask was originally added to work around a torch.compile limitation. "
            "That limitation has since been addressed. So, to compile create_block_mask, we suggest doing "
            "torch.compile(create_block_mask). This still works for now, but will be removed in the future.",
            DeprecationWarning,
            stacklevel=2,
        )
    mask_tensor = create_mask(mask_mod, B, H, Q_LEN, KV_LEN, device)
    partial_block_mask, full_block_mask = _convert_mask_to_block_mask(
        mask_tensor,
        Q_BLOCK_SIZE=Q_BLOCK_SIZE,
        KV_BLOCK_SIZE=KV_BLOCK_SIZE,
        separate_full_blocks=True,
    )
    return _create_sparse_block_from_block_mask(
        (partial_block_mask, full_block_mask),
        mask_mod,
        (Q_LEN, KV_LEN),
        Q_BLOCK_SIZE,
        KV_BLOCK_SIZE,
    )


def _create_empty_block_mask(query, key) -> BlockMask:
    target = _target_ns()
    device = query.device
    return BlockMask.from_kv_blocks(
        kv_num_blocks=target.ones([1, 1, 1], dtype=target.int32, device=device),
        kv_indices=target.zeros([1, 1, 1, 1], dtype=target.int32, device=device),
        BLOCK_SIZE=_LARGE_SPARSE_BLOCK_SIZE,
        seq_lengths=(1, 1),
    )


def _apply_kernel_options(query, key, value, return_lse, kernel_options, return_aux=None):
    target = _target_ns()
    kernel_options = {} if kernel_options is None else dict(kernel_options)
    if "BACKEND" in kernel_options and kernel_options.get("FORCE_USE_FLEX_ATTENTION", False):
        raise RuntimeError(
            "BACKEND cannot be combined with legacy FORCE_USE_FLEX_ATTENTION. "
            "BACKEND supersedes the legacy knob; please drop FORCE_USE_FLEX_ATTENTION "
            "and only specify the desired BACKEND."
        )
    if "BACKEND" in kernel_options and kernel_options["BACKEND"] not in _VALID_BACKENDS:
        raise ValueError(
            f"Invalid BACKEND value '{kernel_options['BACKEND']}'. "
            f"Must be one of {_VALID_BACKENDS}"
        )
    kernel_options.setdefault("BACKEND", "AUTO")
    kernel_options.setdefault("PRESCALE_QK", False)
    kernel_options.setdefault("ROWS_GUARANTEED_SAFE", False)
    kernel_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)
    kernel_options.setdefault("WRITE_DQ", True)

    any_cpu = (
        query.device.type == "cpu"
        or key.device.type == "cpu"
        or value.device.type == "cpu"
    )
    output_lse = return_lse
    output_max = False
    if return_aux is not None:
        output_lse = return_aux.lse
        output_max = return_aux.max_scores
    if "OUTPUT_LOGSUMEXP" in kernel_options:
        raise AssertionError("OUTPUT_LOGSUMEXP must not be in kernel_options")
    kernel_options["OUTPUT_LOGSUMEXP"] = True
    if not output_lse:
        kernel_options["OUTPUT_LOGSUMEXP"] = False if any_cpu else bool(target.is_grad_enabled())
    if "OUTPUT_MAX" in kernel_options:
        raise AssertionError("OUTPUT_MAX must not be in kernel_options")
    kernel_options["OUTPUT_MAX"] = output_max
    if any_cpu and output_max:
        raise NotImplementedError("Returning max scores is not supported on CPU.")
    return kernel_options


def _validate_flex_inputs(query, key, value):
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
    if int(query.shape[-1]) != int(key.shape[-1]):
        raise ValueError(
            f"Expect query and key/value to have the same embedding dimension "
            f"but got E={query.size(-1)} and E={key.size(-1)}."
        )
    if query.device.type == "cpu" and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        raise NotImplementedError(
            "FlexAttention does not support backward on CPU. "
            "Please set the input requires_grad to False or use another device."
        )
    if query.device.type not in {"cuda", "cpu", "xpu", "hpu", "npu"}:
        raise ValueError(
            "FlexAttention is only supported on CUDA, CPU or HPU devices. "
            f"Found input tensors on {query.device.type} device."
        )


def _block_mask_from_tuple(bm_tuple):
    (
        seq_q,
        seq_kv,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        q_bs,
        kv_bs,
        mask_mod,
    ) = bm_tuple
    return BlockMask(
        (seq_q, seq_kv),
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        (q_bs, kv_bs),
        mask_mod,
    )


def _math_flex_attention(query, key, value, score_mod, block_mask_obj, scale):
    target = _target_ns()
    working_precision = target.float64 if query.dtype == target.float64 else target.float32
    Hq = int(query.shape[1])
    Hkv = int(key.shape[1])
    G = Hq // Hkv
    if G != 1:
        key = target.repeat_interleave(key, G, dim=1)
        value = target.repeat_interleave(value, G, dim=1)
    Bq = int(query.shape[0])
    Bkv = int(key.shape[0])
    if not ((Bq == Bkv) or (Bq > 1 and Bkv == 1)):
        raise RuntimeError(f"Bq and Bkv must broadcast. Got Bq={Bq} and Bkv={Bkv}")
    if Bkv != Bq:
        key = key.expand(Bq, *key.shape[1:])
        value = value.expand(Bq, *value.shape[1:])

    Q_LEN = int(query.shape[2])
    KV_LEN = int(key.shape[2])
    Ev = int(value.shape[3])
    ln2 = math.log(2.0)

    if Q_LEN == 0 or Bq == 0 or Hq == 0:
        out = target.zeros((Bq, Hq, Q_LEN, Ev), dtype=query.dtype, device=query.device)
        empty_stat = target.zeros((Bq, Hq, Q_LEN), dtype=working_precision, device=query.device)
        return out, empty_stat, empty_stat
    if KV_LEN == 0:
        out = target.zeros((Bq, Hq, Q_LEN, Ev), dtype=query.dtype, device=query.device)
        neg_inf_stat = target.full((Bq, Hq, Q_LEN), -float("inf"), dtype=working_precision, device=query.device)
        return out, neg_inf_stat, neg_inf_stat

    scores = query.to(working_precision) @ key.to(working_precision).transpose(-2, -1)
    scores = (scores * scale).to(working_precision)
    post_scores = _eval_score_mod(score_mod, scores, query.device)

    active_mask = None
    if block_mask_obj is not None:
        q_bs, kv_bs = block_mask_obj.BLOCK_SIZE
        if not (q_bs == _LARGE_SPARSE_BLOCK_SIZE and kv_bs == _LARGE_SPARSE_BLOCK_SIZE):
            dense_blocks = block_mask_obj.to_dense() > 0
            dense_blocks = _broadcast_to_dim(dense_blocks, 4)
            q_b_idx = target.arange(Q_LEN, dtype=target.int64, device=query.device) // q_bs
            kv_b_idx = target.arange(KV_LEN, dtype=target.int64, device=query.device) // kv_bs
            active_mask = dense_blocks[:, :, q_b_idx, :][:, :, :, kv_b_idx].expand(Bq, Hq, Q_LEN, KV_LEN)
        if block_mask_obj.mask_mod is not None and block_mask_obj.mask_mod is not noop_mask:
            mod_mask = _eval_mask_mod(block_mask_obj.mask_mod, Bq, Hq, Q_LEN, KV_LEN, query.device)
            if mod_mask.dtype != target.bool:
                from ...dtype_metadata import _torch_scalar_type_name
                raise RuntimeError(
                    "where expected condition to be a boolean tensor, but got a tensor "
                    f"with dtype {_torch_scalar_type_name(mod_mask.dtype.name)}"
                )
            active_mask = mod_mask if active_mask is None else (active_mask & mod_mask)

    if active_mask is not None:
        neg_inf = target.full((), -float("inf"), dtype=working_precision, device=query.device)
        post_scores = target.where(active_mask, post_scores, neg_inf)

    masked_rows = target.all(target.isneginf(post_scores), dim=-1)
    safe_scores = target.where(
        masked_rows.unsqueeze(-1),
        target.zeros_like(post_scores),
        post_scores,
    )
    lse = safe_scores.logsumexp(dim=-1)
    neg_inf_stat = target.full((), -float("inf"), dtype=working_precision, device=query.device)
    lse = target.where(masked_rows, neg_inf_stat, lse)
    max_scores = target.max(post_scores, dim=-1)[0]

    probs = target.softmax(safe_scores, dim=-1)
    probs = target.where(masked_rows.unsqueeze(-1), target.zeros_like(probs), probs)
    out = probs.to(query.dtype) @ value.to(query.dtype)
    return out, lse / ln2, max_scores / ln2


class FlexAttentionHOP:
    """Higher-order operator counterpart for ``flex_attention_hop``."""

    def __init__(self):
        self.__name__ = "flex_attention"

    def __repr__(self) -> str:
        return "flex_attention"

    def __call__(
        self,
        query,
        key,
        value,
        score_mod,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers=(),
        mask_mod_other_buffers=(),
    ):
        del kernel_options, score_mod_other_buffers, mask_mod_other_buffers
        bm_obj = (
            _block_mask_from_tuple(block_mask)
            if isinstance(block_mask, tuple)
            else block_mask
        )
        return _math_flex_attention(query, key, value, score_mod, bm_obj, scale)


flex_attention_hop = FlexAttentionHOP()


def flex_attention(
    query,
    key,
    value,
    score_mod=None,
    block_mask=None,
    scale=None,
    enable_gqa=False,
    return_lse=False,
    kernel_options=None,
    *,
    return_aux=None,
):
    target = _target_ns()
    _validate_flex_inputs(query, key, value)
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise NotImplementedError("NYI: query, key, and value must be 4D tensors")
    if (not enable_gqa) and int(query.shape[-3]) != int(key.shape[-3]):
        raise ValueError(
            f"Expect query and key/value to have the same number of heads "
            f"but got Hq={query.size(-3)} and Hkv={key.size(-3)}. "
            f"Try setting enable_gqa=True for GQA."
        )
    if enable_gqa:
        Hq = int(query.shape[1])
        Hkv = int(key.shape[1])
        if Hkv <= 0 or Hq % Hkv != 0:
            raise ValueError(
                f"Expect number of query heads to be a multiple of kv heads for GQA "
                f"but got Hq={Hq} and Hkv={Hkv}."
            )
    if int(query.shape[0]) != int(key.shape[0]):
        if block_mask is None:
            raise ValueError(
                f"Expect query and key/value to have the same batch size, "
                f"or non-none block_mask, "
                f"but got block_mask=None, Bq={query.size(0)}, and Bkv={key.size(0)}."
            )
        if int(block_mask.kv_num_blocks.shape[0]) != int(query.shape[0]):
            raise ValueError(
                f"Expect query and key/value to have the same batch size, "
                f"or block_mask and query to have the same batch size, "
                f"but got Bq={query.size(0)}, Bkv={key.size(0)}, B_block_mask={block_mask.kv_num_blocks.size(0)}."
            )

    if score_mod is None:
        score_mod = _identity
    if block_mask is None:
        block_mask = _create_empty_block_mask(query, key)
    if getattr(block_mask, "mask_mod", None) is _sliced_mask_mod_error:
        raise RuntimeError("Cannot use mask_mod from a sliced BlockMask")

    if not (
        block_mask.BLOCK_SIZE[0] == _LARGE_SPARSE_BLOCK_SIZE
        and block_mask.BLOCK_SIZE[1] == _LARGE_SPARSE_BLOCK_SIZE
    ):
        block_mask_q_len = int(block_mask.shape[-2])
        block_mask_kv_len = int(block_mask.shape[-1])
        q_len = int(query.shape[-2])
        kv_len = int(key.shape[-2])
        if q_len > block_mask_q_len or kv_len > block_mask_kv_len:
            raise ValueError(
                f"block_mask was created for block_mask.shape={block_mask.shape} but got q_len={q_len} and kv_len={kv_len}. "
                "As the block mask was created for a smaller length than you're using it for, you likely need to create a new block mask."
            )
        if (q_len < block_mask_q_len and kv_len <= block_mask_kv_len) or (
            q_len <= block_mask_q_len and kv_len < block_mask_kv_len
        ):
            raise ValueError(
                f"block_mask was created for block_mask.shape={block_mask.shape} but got q_len={q_len} and kv_len={kv_len}. "
                "As the block mask was created for a larger length than you're using it for, you can either "
                "1. create a new block mask with the correct length, or "
                "2. 'adjust' the existing block mask to the correct length by calling block_mask._adjust(q_len, kv_len)."
            )

    if scale is None:
        scale = 1.0 / math.sqrt(int(query.shape[-1]))

    if query.device != block_mask.kv_num_blocks.device:
        raise RuntimeError(
            f"Expect q/k/v and block_mask to be on the same device "
            f"but got {query.device} and {block_mask.kv_num_blocks.device}."
        )

    if return_lse and return_aux is not None:
        raise ValueError(
            "Cannot specify both return_lse and return_aux. "
            "return_lse is deprecated, please use return_aux=AuxRequest(lse=True) instead."
        )
    if return_lse and return_aux is None:
        _warn_once(
            "deprecated_return_lse",
            "return_lse is deprecated and will be removed in v2.10. "
            "Please use return_aux=AuxRequest(lse=True) instead.",
            category=FutureWarning,
        )

    kernel_options = _apply_kernel_options(
        query, key, value, return_lse, kernel_options, return_aux
    )

    mod = _flex_mod()
    disable_debug = (
        getattr(mod, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", _FLEX_ATTENTION_DISABLE_COMPILE_DEBUG)
        if mod is not None
        else _FLEX_ATTENTION_DISABLE_COMPILE_DEBUG
    )
    if not disable_debug:
        _warn_once(
            warning_id="flex_attention_performance",
            message=(
                "flex_attention called without torch.compile() - this will use an unfused implementation "
                "that materializes the full scores matrix instead of generating a fused kernel."
            ),
        )

    # Autocast handling matching PyTorch _flex_attention_autocast_impl
    dev_type = query.device.type
    is_ac = (
        (dev_type == "cuda" and hasattr(target, "is_autocast_enabled") and target.is_autocast_enabled())
        or (dev_type == "cpu" and hasattr(target, "is_autocast_cpu_enabled") and target.is_autocast_cpu_enabled())
    )
    if is_ac and hasattr(target, "get_autocast_dtype"):
        ac_dt = target.get_autocast_dtype(dev_type)
        eligible = {target.float16, target.bfloat16, target.float32}
        query = query.to(ac_dt) if query.dtype in eligible and query.dtype != ac_dt else query
        key = key.to(ac_dt) if key.dtype in eligible and key.dtype != ac_dt else key
        value = value.to(ac_dt) if value.dtype in eligible and value.dtype != ac_dt else value

    with setup_compilation_env():
        out, lse, max_scores = flex_attention_hop(
            query, key, value, score_mod, block_mask.as_tuple(), scale, kernel_options
        )

    ln2 = math.log(2.0)
    want_lse = bool(return_lse or (return_aux is not None and return_aux.lse))
    want_max = bool(return_aux is not None and return_aux.max_scores)
    lse_scaled = lse * ln2 if (want_lse and lse.numel() > 0) else None
    max_scaled = max_scores * ln2 if (want_max and max_scores.numel() > 0) else None

    if return_aux is not None:
        return out, AuxOutput(lse=lse_scaled, max_scores=max_scaled)
    if want_lse:
        return out, lse_scaled
    return out


for _sym in (
    FlexKernelOptions,
    AuxRequest,
    AuxOutput,
    BlockMask,
    FlexAttentionHOP,
    setup_compilation_env,
    noop_mask,
    or_masks,
    and_masks,
    create_mask,
    create_block_mask,
    flex_attention,
):
    _sym.__module__ = "torch.nn.attention.flex_attention"


def install_flex_attention(active_registry):
    global GetAttrKey
    target = active_registry.target_namespace
    GetAttrKey = _resolve_getattr_key(target)

    pytree = getattr(getattr(target, "utils", None), "_pytree", None)
    if pytree is not None and BlockMask not in getattr(pytree, "SUPPORTED_NODES", {}):
        reg_fn = getattr(pytree, "_register_pytree_node", getattr(pytree, "register_pytree_node", None))
        if reg_fn is not None:
            reg_fn(
                BlockMask,
                BlockMask._flatten,
                BlockMask._unflatten,
                serialized_type_name="torch.nn.attention.flex_attention.BlockMask",
                flatten_with_keys_fn=BlockMask._flatten_with_keys,
            )

    hop_pkg = active_registry.get("torch._higher_order_ops")
    if hop_pkg is not None:
        hop_pkg.flex_attention = flex_attention_hop

    mod = active_registry.get("torch.nn.attention.flex_attention")
    if mod is None or getattr(mod, "__name__", None) != "torch.nn.attention.flex_attention":
        mod = _types.ModuleType("torch.nn.attention.flex_attention")
    mod.__all__ = list(__all__)
    mod._DEFAULT_SPARSE_BLOCK_SIZE = _DEFAULT_SPARSE_BLOCK_SIZE
    mod._LARGE_SPARSE_BLOCK_SIZE = _LARGE_SPARSE_BLOCK_SIZE
    mod._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = getattr(
        mod, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", _FLEX_ATTENTION_DISABLE_COMPILE_DEBUG
    )
    mod.BlockMask = BlockMask
    mod.flex_attention = flex_attention
    mod.AuxOutput = AuxOutput
    mod.AuxRequest = AuxRequest
    mod.FlexKernelOptions = FlexKernelOptions
    mod.create_block_mask = create_block_mask
    mod.create_mask = create_mask
    mod.or_masks = or_masks
    mod.and_masks = and_masks
    mod.noop_mask = noop_mask
    mod.GetAttrKey = GetAttrKey
    mod.setup_compilation_env = setup_compilation_env
    mod.flex_attention_hop = flex_attention_hop
    return active_registry.publish("torch.nn.attention.flex_attention", mod, replace=True)
