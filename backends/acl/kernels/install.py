"""Explicit, idempotent ACL Python kernel publication."""

from jittor._runtime.dispatch import register_kernel
from . import neural, normalization, tensor
from .ops.flashattention_op import fused_attention_gqa_acl, scaled_dot_product_attention_acl


KERNELS = (
    ("linalg.vector_norm", normalization.vector_norm_acl),
    ("clamp.scalar", tensor._clamp_acl),
    ("tensor.triu", tensor.triu_acl),
    ("tensor.tril", tensor.tril_acl),
    ("tensor.diag", tensor.diag_acl),
    ("tensor.cummin", tensor.cummin_acl),
    ("tensor.histc", tensor.histc_acl),
    ("math.atan2", tensor.atan2_acl),
    ("nn.spatial_pad", tensor.spatial_pad_acl),
    ("tensor.argsort_indices", tensor.argsort_indices_acl),
    ("tensor.kthvalue", tensor.kthvalue_acl),
    ("tensor.median", tensor.median_acl),
    ("tensor.searchsorted", tensor.searchsorted_acl),
    ("tensor.unique", tensor.unique_acl),
    ("tensor.flip", tensor.flip_acl),
    ("tensor.concat", tensor.concat),
    ("tensor.gather", tensor.gather_acl),
    ("tensor.topk", tensor.topk_acl),
    ("tensor.all", tensor.all_acl),
    ("tensor.any", tensor.any_acl),
    ("tensor.cumsum", tensor.cumsum_acl),
    ("tensor.index", tensor.index_acl),
    ("tensor.scatter", tensor.scatter_acl),
    ("tensor.arg_reduce", tensor.arg_reduce_acl),
    ("tensor.where", tensor.where_acl),
    ("tensor.nonzero", tensor.nonzero_acl),
    ("tensor.floor_int", tensor.floor_int_acl),
    ("tensor.getitem", tensor.getitem_acl),
    ("tensor.setitem", tensor.setitem_acl),
    ("tensor.roll", tensor._roll_acl),
    ("tensor.split", tensor._split_acl),
    ("tensor.chunk_last_dim", tensor.chunk_last_dim_acl),
    ("conv2d", neural.conv_acl),
    ("conv3d", neural.conv3d_acl),
    ("conv_transpose2d", neural.conv_transpose2d_acl),
    ("matmul", neural.matmul_acl),
    ("batched_matmul", neural.bmm_acl),
    ("linear_bias_accumulator", neural.linear_bias_acl),
    ("nn.resize", neural.resize_acl),
    ("nn.grid_sample", neural.grid_sample_acl),
    ("nn.pool2d", neural.pool_acl),
    ("nn.avg_pool3d", neural.avg_pool3d_acl),
    ("nn.max_pool3d", neural.max_pool3d_acl),
    ("nn.adaptive_avg_pool2d", neural.adaptive_avg_pool2d_acl),
    ("nn.relu", neural.relu),
    ("nn.leaky_relu", neural.leaky_relu),
    ("nn.silu", neural._silu_acl),
    ("nn.gelu", neural.gelu_acl),
    ("nn.cross_entropy_loss", neural.cross_entropy_loss_acl),
    ("nn.softmax", neural.softmax_acl),
    ("nn.dropout", neural.dropout_acl),
    ("nn.rotary_emb", neural.rope_acl),
    ("nn.neox_rope.inference", neural.neox_rope_acl),
    ("nn.layer_norm.training", normalization.layer_norm_acl),
    ("nn.layer_norm.inference", normalization.layer_norm_acl),
    ("nn.batch_norm.eval", normalization._batch_norm_eval_cuda_acl),
    ("nn.group_norm", normalization._group_norm_cuda_acl),
    ("nn.rms_norm.inference", normalization._rms_norm_cuda_acl),
    ("nn.rms_norm.training", normalization._rms_norm_training_cuda_acl),
    ("nn.grouped_add_rms_norm", normalization._grouped_add_rms_norm_acl),
    ("nn.grouped_bfloat16_rms_norm", normalization._grouped_bfloat16_rms_norm_acl),
    ("nn.grouped_dual_bfloat16_rms_norm", normalization._grouped_dual_bfloat16_rms_norm_acl),
    ("nn.expand_rotary_cache", normalization._expand_rotary_cache_acl),
    ("nn.grouped_qk_rms_norm_rotary", normalization._grouped_qk_rms_norm_rotary_acl),
    ("nn.constant_pad", tensor.constant_pad_acl),
    ("nn.embedding", tensor.embedding_acl),
    ("nn.silu_and_mul", neural._silu_and_mul_acl),
    ("nn.silu_and_mul.split", neural._silu_and_mul_split_acl),
    ("nn.scaled_dot_product_attention", scaled_dot_product_attention_acl),
    ("nn.sdpa_decode", scaled_dot_product_attention_acl),
    ("nn.fused_attention_gqa", fused_attention_gqa_acl),
    ("random.multinomial", tensor.multinomial_single_draw_acl),
)


def install():
    for operation, implementation in KERNELS:
        register_kernel(
            operation, "acl", implementation,
            supports=(neural.softmax_supported
                      if implementation is neural.softmax_acl else
                      neural.conv_transpose2d_supported
                      if implementation is neural.conv_transpose2d_acl else
                      neural.grid_sample_supported
                      if implementation is neural.grid_sample_acl else
                      normalization.vector_norm_supported
                      if implementation is normalization.vector_norm_acl else
                      neural.linear_bias_supported
                      if implementation is neural.linear_bias_acl else
                      tensor.topk_supported
                      if implementation is tensor.topk_acl else None),
        )
