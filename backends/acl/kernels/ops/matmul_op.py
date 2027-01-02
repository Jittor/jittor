"""Matrix product as one mapped graph node, not a generated CodeOp.

A `jt.code(backend="acl")` product costs about 10 us per launch more than a
mapped op does -- the Python assembly of the source and its data map, the
string/double data channel, the JIT key and the dlopen'd call -- for the
identical single aclnn launch at the end of it. `mapped_matmul` is that launch
reached the way the CUDA backend reaches cuBLAS: a core op class the backend
maps in `acl_ops`, whose gradient is C++ and so builds no Python program at
all.

The three branches the CodeOp path carried are all still here:

* `trans_x2` -- now `trans_b`, one descriptor flag on the node.
* the rank>3 fold -- `BatchMatMulOpRunner` folds the leading batch axes into
  its descriptor, so `[batch, heads, tokens, width]` stays one node.
* `reshape_grad_x2` -- the gradient of a stack of matrices times one matrix
  needs both operands flattened to 2-D. That fold now happens once, in the
  forward, where it is a view and where the gradient of a view is automatic.
  The CodeOp path decided it from `len(x1) != len(x2)`, which compares the two
  leading dimensions and not the two ranks: true for every product these
  models run, and wrong for a rank-3 `x1` whose leading dim equalled `x2`'s,
  where it would have left a rank-3 gradient for a rank-2 parameter.
"""

import jittor as jt

from .._soc import allow_reduced_precision


def _allow_reduced_precision():
    """Read the live `acl_allow_hf32` flag once per call.

    A caller may flip it between two products, so it is never captured: the
    answer rides on the node, which is also what makes a gradient use the
    arithmetic of the forward it differentiates.
    """
    return allow_reduced_precision()


def mapped_matmul(x1, x2, trans_a=False, trans_b=False, bias=None):
    # MappedMatmulOp accepts strided layouts up to rank 4 directly via
    # aclnnMatmul / aclnnBatchMatMul / aclnnAddmm, materializing only
    # unsupported layouts inside the C++ op constructor.
    allow_hf32 = _allow_reduced_precision()
    if bias is None:
        eager_mm = getattr(jt.core, "_acl_eager_matmul", None)
        if eager_mm is not None:
            eager_out = eager_mm(x1, x2, bool(trans_a), bool(trans_b), bool(allow_hf32))
            if eager_out is not None:
                return eager_out
        return jt.core.ops.mapped_matmul(x1, x2, trans_a, trans_b,
                                         allow_hf32)
    return jt.core.ops.mapped_matmul(x1, x2, trans_a, trans_b,
                                     allow_hf32, [bias])


def align_operands(x1, x2):
    """Equal rank and equal batch dims, which is all `mapped_matmul` accepts.

    Torch's broadcasting rules, and the same materialisation the frontend's
    cuBLAS and oneDNN relays already do (`_broadcast_batch_dims` in
    `nn.functional.matrix`): one batch stride per operand, and a descriptor
    that multiplies the leading axes together, cannot express a batch dim of 1
    against one of n. The ACL path had no such step and a product like that
    simply failed inside the descriptor.

    A no-op for every shape these models run, and written so that case costs
    one integer compare.
    """
    rank = x1.ndim if x1.ndim > x2.ndim else x2.ndim
    if rank == 2 or (x1.ndim == rank and x2.ndim == rank
                     and x1.shape[:-2] == x2.shape[:-2]):
        return x1, x2
    if x1.ndim < rank:
        x1 = x1.reshape([1] * (rank - x1.ndim) + list(x1.shape))
    if x2.ndim < rank:
        x2 = x2.reshape([1] * (rank - x2.ndim) + list(x2.shape))
    batch = []
    for left, right in zip(x1.shape[:-2], x2.shape[:-2]):
        if left != right and left != 1 and right != 1:
            raise RuntimeError(
                "matmul: batch dims do not broadcast, a:%s%s and b:%s%s"
                % (x1.dtype, list(x1.shape), x2.dtype, list(x2.shape)))
        batch.append(max(left, right))
    if list(x1.shape[:-2]) != batch:
        x1 = x1.expand(batch + list(x1.shape[-2:]))
        if rank > 4:
            x1 = x1.contiguous()
    if list(x2.shape[:-2]) != batch:
        x2 = x2.expand(batch + list(x2.shape[-2:]))
        if rank > 4:
            x2 = x2.contiguous()
    return x1, x2


class MatmulACL:
    def __init__(self, trans_x2=False, trans_x1=False):
        self.trans_x2 = trans_x2
        self.trans_x1 = trans_x1

    def __call__(self, x1, x2):
        return self.execute(x1, x2)

    def execute(self, x1, x2):
        if not self.trans_x1 and self.trans_x2 and x2.ndim == 2:
            eager_lin = getattr(jt.core, "_acl_eager_linear", None)
            if eager_lin is not None:
                eager_out = eager_lin(x1, x2, None, bool(_allow_reduced_precision()))
                if eager_out is not None:
                    return eager_out
        if not self.trans_x1 and x1.ndim > 2 and x2.ndim == 2:
            # A stack of matrices times one matrix is a single 2-D product
            # over the flattened stack: one GEMM rather than a batch of them,
            # and both reshapes are views.
            flat = x1.reshape((-1, x1.shape[-1]))
            out = mapped_matmul(flat, x2, False, self.trans_x2)
            return out.reshape(list(x1.shape[:-1]) + [out.shape[-1]])
        x1, x2 = align_operands(x1, x2)
        return mapped_matmul(x1, x2, self.trans_x1, self.trans_x2)


class LinearBiasACL:
    """Fused Linear + 1-D bias via MappedMatmulOp (aclnnAddmm)."""

    def __call__(self, x, weight, bias):
        eager_lin = getattr(jt.core, "_acl_eager_linear", None)
        if eager_lin is not None:
            eager_out = eager_lin(x, weight, bias, bool(_allow_reduced_precision()))
            if eager_out is not None:
                return eager_out
        ndim = x.ndim
        if ndim == 2:
            return mapped_matmul(x, weight, False, True, bias)
        if ndim == 1:
            if not x._storage_is_contiguous():
                x = x.contiguous()
            return mapped_matmul(x.reshape((1, x.shape[0])), weight, False, True, bias).reshape((weight.shape[0],))
        flat = x.reshape((-1, x.shape[-1]))
        out = mapped_matmul(flat, weight, False, True, bias)
        return out.reshape(list(x.shape[:-1]) + [weight.shape[0]])


class PackedMatmulACL:
    """Apply an explicitly packed FP16 weight to an activation's final axis."""

    def __call__(self, x, packed_weight, in_features, out_features):
        return jt.core.ops.mapped_packed_matmul(x, packed_weight, in_features, out_features)


__all__ = ["LinearBiasACL", "MatmulACL", "PackedMatmulACL", "align_operands", "mapped_matmul"]


_WQ_NZ_SYM_SRC = """
    // aclop
    WeightQuantMatMulNzOpRunner op;
    op.add(in0, true);
    op.add(in1, true);
    op.add(in2, true);
    op.add(out0, false);
    op.antiquant_group_size = 0;
    op.jt_name = "acl_weight_quant_matmul_nz_sym";
    op.run();
"""

_WQ_NZ_ASYM_SRC = """
    // aclop
    WeightQuantMatMulNzOpRunner op;
    op.add(in0, true);
    op.add(in1, true);
    op.add(in2, true);
    op.add(in3, true);
    op.add(out0, false);
    op.antiquant_group_size = 0;
    op.jt_name = "acl_weight_quant_matmul_nz_asym";
    op.run();
"""


def pack_int8_weight_nz(weight):
    """Pack a 2D INT8 ``[out_features, in_features]`` weight to FRACTAL_NZ ``[ceil(K/32), ceil(N/16), 16, 32]``."""
    if weight.ndim != 2 or str(weight.dtype).removeprefix("torch.") != "int8":
        raise ValueError("pack_int8_weight_nz expects a 2D int8 tensor [N, K]")
    out_features, in_features = map(int, weight.shape)
    n_blocks = (out_features + 15) // 16
    k_blocks = (in_features + 31) // 32
    snapshot = jt.Var.copy(weight).stop_grad()
    pad_n = n_blocks * 16 - out_features
    pad_k = k_blocks * 32 - in_features
    if pad_n or pad_k:
        snapshot = jt.nn.pad(snapshot, (0, pad_k, 0, pad_n), value=0)
    blocked = snapshot.reshape((n_blocks, 16, k_blocks, 32))
    packed = jt.core.ops.transpose(blocked, (2, 0, 1, 3)).contiguous().stop_grad()
    packed.sync(True)
    return packed


def weight_quant_matmul_nz(x, packed_weight, antiquant_scale, antiquant_offset=None, out_features=None):
    """Run ACL W8A16 per-channel GEMM with FRACTAL_NZ INT8 weight (ACLGraph-capturable)."""
    if not x._storage_is_contiguous():
        x = x.contiguous()
    if out_features is None:
        out_features = int(antiquant_scale.shape[-1])
    out_shape = list(x.shape[:-1]) + [int(out_features)]
    inputs = [x, packed_weight, antiquant_scale] if antiquant_offset is None else [x, packed_weight, antiquant_scale, antiquant_offset]
    src = _WQ_NZ_SYM_SRC if antiquant_offset is None else _WQ_NZ_ASYM_SRC
    return jt.code(
        out_shape,
        x.dtype,
        inputs,
        cuda_header='#include "aclops/aclops.h"\n',
        cuda_src=src,
        backend="acl",
    )
