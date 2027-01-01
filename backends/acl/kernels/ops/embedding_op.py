from functools import lru_cache

import jittor as jt
import numpy as np

from ._code import acl_emit, acl_program
from .._soc import kernel_available

_EMBEDDING_PROGRAM = None
_EMBEDDING_BWD_PROGRAMS = {}
_EMBEDDING_BWD_PROGRAM_LIMIT = 256


def _embedding_program():
    global _EMBEDDING_PROGRAM
    if _EMBEDDING_PROGRAM is None:
        _EMBEDDING_PROGRAM = acl_program(
            "Embedding", 2, 1, attr_code='op.jt_name = "embedding";'
        )
    return _EMBEDDING_PROGRAM


def _embedding_bwd_program(num_embeddings, padding_idx, scale_grad_by_freq):
    key = (int(num_embeddings), int(padding_idx), bool(scale_grad_by_freq))
    prog = _EMBEDDING_BWD_PROGRAMS.get(key)
    if prog is None:
        if len(_EMBEDDING_BWD_PROGRAMS) >= _EMBEDDING_BWD_PROGRAM_LIMIT:
            _EMBEDDING_BWD_PROGRAMS.clear()
        prog = acl_program(
            "EmbeddingBackward",
            2,
            1,
            attributes={
                "numEmbeddings": int(num_embeddings),
                "paddingIdx": int(padding_idx),
                "scaleGradByFreq": bool(scale_grad_by_freq),
            },
        )
        _EMBEDDING_BWD_PROGRAMS[key] = prog
    return prog


def embedding_acl_emit(indices, weight):
    output_shape = tuple(int(s) for s in indices.shape) + tuple(int(s) for s in weight.shape[1:])
    return acl_emit(_embedding_program(), [weight, indices], [weight.dtype], [output_shape])[0]


@lru_cache(maxsize=_EMBEDDING_BWD_PROGRAM_LIMIT)
def _embedding_training_program(num_embeddings, padding_idx):
    """Keep the dense gradient in the CodeOp graph, saving only the indices."""
    return acl_program(
        "Embedding", 2, 1, attr_code='op.jt_name = "embedding";',
        multi_grad_input_count=1,
        multi_grad_src="""
            // aclop
            EmbeddingBackwardOpRunner op;
            op.add(dout, true);
            op.add(pin1, true);
            op.add(out0, false);
            op.run();
        """,
        multi_grad_attributes={
            "numEmbeddings": num_embeddings,
            "paddingIdx": padding_idx,
            "scaleGradByFreq": False,
        },
        extra_data={
            "multi_grad_read_inputs_mask": 2,
            "multi_grad_read_outputs_mask": 0,
        },
    )


def embedding_training_acl(indices, weight, padding_idx):
    if not kernel_available("EmbeddingBackward") or indices.numel() == 0:
        return None
    program = _embedding_training_program(
        int(weight.shape[0]), -1 if padding_idx is None else int(padding_idx)
    )
    shape = tuple(indices.shape) + (int(weight.shape[1]),)
    return acl_emit(program, [weight, indices], [weight.dtype], [shape])[0]


class EmbeddingACL(jt.Function):
    def __init__(self, padding_idx=None, scale_grad_by_freq=False):
        super(EmbeddingACL, self).__init__()
        self.padding_idx = -1 if padding_idx is None else int(padding_idx)
        self.scale_grad_by_freq = bool(scale_grad_by_freq)

    def execute(self, indices, weight):
        self.indices = indices
        self.weight_shape = weight.shape
        return embedding_acl_emit(indices, weight)

    def grad(self, grad_output):
        if not kernel_available("EmbeddingBackward"):
            return None, self._grad_composite(grad_output)
        prog = _embedding_bwd_program(
            self.weight_shape[0], self.padding_idx, self.scale_grad_by_freq
        )
        grad_weight = acl_emit(
            prog, [grad_output, self.indices], [grad_output.dtype], [self.weight_shape]
        )[0]
        return None, grad_weight

    def _grad_composite(self, grad_output):
        """Embedding backward for SoCs whose CANN opp lacks the dense-grad
        kernel (Ascend310P): accumulate grad rows into a zero table through
        scatter_add, which the installed package does provide."""
        num_embeddings = int(self.weight_shape[0])
        flat_dim = 1
        for size in self.weight_shape[1:]:
            flat_dim *= int(size)
        flat_idx = self.indices.reshape(-1)
        rows = grad_output.reshape(-1, flat_dim)
        col_idx = flat_idx.reshape(-1, 1).broadcast(rows.shape).contiguous()
        grad_weight = jt.zeros(
            (num_embeddings, flat_dim), dtype=grad_output.dtype
        ).scatter_add(0, col_idx, rows)
        if self.scale_grad_by_freq:
            counts = jt.zeros(num_embeddings, dtype=grad_output.dtype).scatter_add(
                0, flat_idx, jt.full(flat_idx.shape, 1.0, dtype=grad_output.dtype)
            )
            scale = jt.where(counts > 0, 1.0 / counts, jt.zeros_like(counts))
            grad_weight = grad_weight * scale.reshape(-1, 1)
        if self.padding_idx >= 0:
            keep = jt.array(np.arange(num_embeddings, dtype=np.int64)) != self.padding_idx
            grad_weight = grad_weight * keep.reshape(-1, 1)
        return grad_weight.reshape(self.weight_shape)

EmbeddingACL._acl_fast_emit = staticmethod(embedding_acl_emit)
