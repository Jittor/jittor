"""Every backend gradient implementation has a named reference route.

A backend ``grad`` that no test ever compares against a reference is the
quietest kind of defect: it produces numbers, training converges to something,
and nothing reports. This module is the inventory that makes such an
implementation impossible to add unnoticed -- the manifest below must equal,
exactly, the set of gradients in the tree.

Two things this file used to get wrong, both of which made it pass while
covering less than it claimed:

* It scanned ``backends/cuda/kernels`` and ``python/jittor/extern`` only. The
  two ROCm gradients live in ``backends/rocm/libraries``, so they were never
  in the inventory, and the total (26) looked healthy the whole time. Scan
  roots are now enumerated per backend and each one that should hold a
  gradient is asserted non-empty, so a path that stops matching fails loudly
  instead of shrinking the set it compares against.
* It looked for ``::grad(`` in ``.cc`` files only. ACL implements 23 of its
  gradients as ``jt.Function`` subclasses in ``backends/acl/kernels/ops``, and
  the hand-written CUDA kernels add 9 more in ``backends/cuda/kernels/nn``;
  none were counted.

Device kernels and communication gradients have distinct owners under
``backends/``; each owner is scanned independently.

This is a source inventory, not proof that any backend executed. Hardware
routes and missing-gradient-test classifications stay explicit in the manifest;
pending execution and implementation work is tracked in GitHub issues. The
nodeid checks below verify the named routes exist, without promoting a forward
or source-only check into gradient acceptance.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Roots that hold at least one backend gradient today. Each is asserted
#: non-empty, individually: a total that still looks plausible is exactly how
#: the missing ROCm pair stayed invisible.
SCAN_ROOTS = (
    "backends/acl",
    # 4.15 moved the oneDNN operator sources here from
    # python/jittor/extern/mkl/ops; without this root the manifest entry for
    # MklBatchedMatmulOp reads as "no longer exists in the tree".
    "backends/cpu",
    "backends/cuda",
    "backends/rocm",
    "backends/comm/mpi",
    "backends/comm/nccl",
    "backends/comm/hccl",
)

#: Scanned too, and expected to yield nothing. Corex is a runtime and a header
#: with no operators of its own. Asserting the directory is real and has
#: sources keeps this from silently becoming a mistyped path that "passes".
EMPTY_SCAN_ROOTS = ("backends/corex",)

#: The core ops. Not backend gradients, but scanned so that a backend moving
#: in here cannot escape the inventory by changing address.
CORE_ROOT = "src"

_CPP_GRAD = re.compile(r"^VarPtr\s+(\w+)::grad\(", re.M)


# (source, symbol, reference nodeid, kind)
BACKEND_GRAD_COVERAGE = (
    # ---- CUDA, C++ ops. Real hardware here; these all run. ----------------
    ("backends/cuda/kernels/cub/cub_arg_reduce_op.cc", "CubArgReduceOp",
     "tests/ops/test_arg_reduce_op.py::TestArgReduceOp::test_backward_cuda",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/cub/cub_argsort_op.cc", "CubArgsortOp",
     "tests/ops/test_argsort_op.py::TestArgsortOp::test_cub_backward",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/cub/cub_cumsum_op.cc", "CubCumsumOp",
     "tests/backends/cuda/test_cub_cumsum.py::TestCubCumsumOp::test_1d_backward",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cublas/cublas_matmul_op.cc", "CublasMatmulOp",
     "tests/backends/cuda/test_cublas_matmul_grad.py::TestCublasMatmulGrad::test_all_transpose_combinations",
     "cuda_numpy"),
    ("backends/cuda/kernels/cublas/cublas_batched_matmul_op.cc",
     "CublasBatchedMatmulOp",
     "tests/backends/cuda/test_cublas_matmul_grad.py::TestCublasMatmulGrad::test_linear_3d_random_projection_grad",
     "cuda_numpy"),
    ("backends/cuda/kernels/cudnn/cudnn_conv_op.cc", "CudnnConvOp",
     "tests/backends/cuda/test_cudnn_conv_plan.py::TestCudnnConvPlan::test_plain_fp32",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cudnn/cudnn_conv_backward_x_op.cc",
     "CudnnConvBackwardXOp",
     "tests/backends/cuda/test_cudnn_conv_plan.py::TestCudnnConvPlan::test_plain_fp32",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cudnn/cudnn_conv_backward_w_op.cc",
     "CudnnConvBackwardWOp",
     "tests/backends/cuda/test_cudnn_conv_plan.py::TestCudnnConvPlan::test_plain_fp32",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cudnn/cudnn_conv3d_op.cc", "CudnnConv3dOp",
     "tests/backends/cuda/test_cudnn_conv3d_algo_cache.py::TestCudnnConv3dAlgoCache::test_forward_and_gradients_match_cpu_reference",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cudnn/cudnn_conv3d_backward_x_op.cc",
     "CudnnConv3dBackwardXOp",
     "tests/backends/cuda/test_cudnn_conv3d_algo_cache.py::TestCudnnConv3dAlgoCache::test_forward_and_gradients_match_cpu_reference",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cudnn/cudnn_conv3d_backward_w_op.cc",
     "CudnnConv3dBackwardWOp",
     "tests/backends/cuda/test_cudnn_conv3d_algo_cache.py::TestCudnnConv3dAlgoCache::test_forward_and_gradients_match_cpu_reference",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/cufft/cufft_fft_op.cc", "CufftFftOp",
     "tests/ops/test_fft_op.py::TestFFTOp::test_fft_backward",
     "cuda_numpy"),
    ("backends/cuda/kernels/cutt/cutt_transpose_op.cc", "CuttTransposeOp",
     "tests/backends/cuda/test_cutt_transpose_op.py::TestCuttTransposeOp::test_grad",
     "cuda_numpy"),

    # ---- CUDA unified differentiable C++ ops (backends/cuda/ops/). --------
    ("backends/cuda/ops/elementwise/fast_binary_ext_op.cc", "FastBinaryExtOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/elementwise/fast_glu_op.cc", "FastGluOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/elementwise/fast_prelu_op.cc", "FastPreluOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/elementwise/fast_silu_op.cc", "FastSiluOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/elementwise/fast_unary_ext_op.cc", "FastUnaryExtOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageB_losses_softmax_2nd_order_gamma_cumprod",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_cat2_op.cc", "FastCat2Op",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_cat_n_op.cc", "FastCatNOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_embedding_op.cc", "FastEmbeddingOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_ordering_indexing_shape_linalg_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_gather_op.cc", "FastGatherOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_masked_fill_op.cc", "FastMaskedFillOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_repeat_op.cc", "FastRepeatOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_scatter_op.cc", "FastScatterOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_ordering_indexing_shape_linalg_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_shape_op.cc", "FastShapeOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/indexing/fast_slice_fill_op.cc", "FastSliceFillOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/linalg/fast_dot_op.cc", "FastDotOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/linalg/fast_linalg_pair_op.cc", "FastLinalgPairOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_ordering_indexing_shape_linalg_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_cosine_sim_op.cc", "FastCosineSimOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_cross_entropy_bwd_op.cc", "FastCrossEntropyBwdOp",
     "compat/tests/torch/test_p1_cuda_hotpaths.py::TestP1CrossEntropyCuda::test_fused_cross_entropy_forward_backward_and_2nd_order",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_cross_entropy_op.cc", "FastCrossEntropyOp",
     "compat/tests/torch/test_p1_cuda_hotpaths.py::TestP1CrossEntropyCuda::test_fused_cross_entropy_forward_backward_and_2nd_order",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_layer_norm_op.cc", "FastLayerNormOp",
     "tests/nn/test_norm.py::TestLayerNorm::test_cuda_fast_path_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/ops/nn/fast_loss_op.cc", "FastLossOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageB_losses_softmax_2nd_order_gamma_cumprod",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_nll_loss_op.cc", "FastNllLossOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_rms_norm_op.cc", "FastRmsNormOp",
     "tests/nn/test_norm.py::TestRMSNorm::test_cuda_training_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/ops/nn/fast_softmax_bwd_op.cc", "FastSoftmaxBwdOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageB_losses_softmax_2nd_order_gamma_cumprod",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/nn/fast_softmax_op.cc", "FastSoftmaxOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageB_losses_softmax_2nd_order_gamma_cumprod",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/optim/fast_multi_tensor_clip_scale_op.cc", "FastMultiTensorClipScaleOp",
     "compat/tests/torch/test_p1_cuda_hotpaths.py::TestP1ClipGradNormCuda::test_multi_tensor_clip_grad_norm_parity_and_edge_cases",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/optim/fast_multi_tensor_l2_norm_op.cc", "FastMultiTensorL2NormOp",
     "compat/tests/torch/test_p1_cuda_hotpaths.py::TestP1ClipGradNormCuda::test_multi_tensor_clip_grad_norm_parity_and_edge_cases",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/reduce_scan/fast_arg_reduce_op.cc", "FastArgReduceOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/reduce_scan/fast_cumminmax_op.cc", "FastCumminmaxOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/reduce_scan/fast_reduce_ext_op.cc", "FastReduceExtOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/reduce_scan/fast_scan_op.cc", "FastScanOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageB_losses_softmax_2nd_order_gamma_cumprod",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/sorting/fast_masked_select_op.cc", "FastMaskedSelectOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_ordering_indexing_shape_linalg_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/sorting/fast_order_op.cc", "FastOrderOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_ordering_indexing_shape_linalg_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_affine_grid_op.cc", "FastAffineGridOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_avg_pool_bwd_op.cc", "FastAvgPoolBwdOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_avg_pool_op.cc", "FastAvgPoolOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_grid_sample_op.cc", "FastGridSampleOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_max_pool_bwd_op.cc", "FastMaxPoolBwdOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_max_pool_op.cc", "FastMaxPoolOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_pad4d_bwd_op.cc", "FastPad4dBwdOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_pad4d_op.cc", "FastPad4dOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_resize_bwd_op.cc", "FastResizeBwdOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_backend_dispatcher_and_remaining_op_grads",
     "cuda_cpu_formula"),
    ("backends/cuda/ops/vision/fast_resize_op.cc", "FastResizeOp",
     "compat/tests/torch/test_cuda_unified_ops.py::TestCudaUnifiedOps::test_stageC_vision_pooling_pad_autograd",
     "cuda_cpu_formula"),

    # ---- CUDA, hand-written kernels as jt.Function. Real hardware here. ---
    ("backends/cuda/kernels/cublas/lt_linear_cuda.py", "_LtLinearProduct",
     "tests/nn/test_lt_linear_cuda.py::TestLtLinearTraining::test_gradients_match_the_cpu_in_every_dtype",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/math/gamma.py", "_CudaGammaSampler",
     "compat/tests/torch/test_torch_compat_distributions.py::test_cuda_gamma_rsample_and_gradient_stay_on_device",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/nn/batch_norm_training_cuda.py", "BatchNormCUDA",
     "tests/nn/test_norm.py::TestBatchNorm::test_cuda_fast_path_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/batch_norm_training_cuda.py", "BatchNormNHWC",
     "tests/nn/test_channels_last.py::TestChannelsLastCUDA::test_a_training_step_matches_nchw",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/batch_norm_training_cuda.py", "BatchNormEvalCUDA",
     "tests/nn/test_norm.py::TestBatchNorm::test_cuda_eval_fast_path_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/batched_matmul_cuda.py", "_SmallColTransABatchedMatmulFn",
     "compat/tests/torch/test_wave49_graphics.py::test_small_col_trans_a_batched_matmul_fwd_and_bwd",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/batched_matmul_cuda.py", "_Tiny2DMatmulFn",
     "compat/tests/torch/test_wave49_graphics.py::test_tiny_2d_matmul_fwd_and_bwd",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/batched_matmul_cuda.py", "_TinyBatchedMatmulFn",
     "compat/tests/torch/test_wave49_graphics.py::test_tiny_batched_matmul_fwd_and_bwd",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/cudnn_attention_cuda.py", "_CudnnAttention",
     "tests/backends/cuda/test_cudnn_fused_attention.py::TestCudnnFusedAttention::test_float16_unequal_lengths",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/cudnn_attention_cuda.py", "_CudnnRoundedAttention",
     "compat/tests/torch/test_sdpa_bf16_backend_precision.py::TestBFloat16BackendPrecision::test_admitted_head_and_sequence_boundaries_reach_cudnn",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/fused_attention_f32_cuda.py", "_FusedAttentionF32",
     "tests/backends/cuda/test_fused_attention_f32.py::TestFusedAttentionF32::test_partial_tiles_and_unequal_lengths",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/efficient_attention_cuda.py", "_Attention",
     "tests/backends/cuda/test_efficient_attention.py::test_forward_backward_partial_tiles_and_broadcast_mask",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/channel_bias_cuda.py", "ChannelBiasCUDA",
     "tests/nn/test_norm.py::TestChannelBias::test_cuda_forward_and_bias_gradient",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/full_reduce_cuda.py", "FullSumCUDA",
     "tests/backends/cuda/test_full_reduce.py::TestFullReduce::test_gradients",
     "cuda_numpy"),
    ("backends/cuda/kernels/nn/group_norm_cuda.py", "GroupNormCUDA",
     "tests/nn/test_norm.py::TestGroupNorm::test_cuda_fast_path_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/group_norm_cuda.py", "GroupNormCUDABwd",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestGroupNormNDCuda::test_nd_second_derivatives_match_cpu",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/group_norm_cuda.py", "GroupNormNHWC",
     "tests/nn/test_channels_last.py::TestChannelsLastCUDA::test_a_training_group_norm_over_channels_last_storage",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/group_norm_cuda.py", "GroupNormNHWCBwd",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestGroupNormNDCuda::test_nd_second_derivatives_match_cpu",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/gelu_training_cuda.py", "GeluTrainingCUDA",
     "compat/tests/torch/test_native_fast_paths.py::TestNativeGelu::test_bfloat16_training_uses_one_kernel_with_matching_gradients",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/nn/gelu_training_cuda.py", "GeluTanhTrainingCUDA",
     "tests/backends/cuda/test_frozen_math_cuda.py::test_gelu_training_vectorized_forward_and_backward",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/nn/layer_norm_training_cuda.py", "_layer_norm_cuda",
     "tests/nn/test_norm.py::TestLayerNorm::test_cuda_fast_path_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/layer_norm_training_cuda.py", "AddLayerNormTrainingCUDA",
     "compat/tests/torch/test_benchmark_perf_paths.py::TestBenchmarkPerfPaths::test_wave27_fused_add_layer_norm_training_and_bf16",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/rms_norm_training_cuda.py", "RMSNormTrainingCUDA",
     "tests/nn/test_norm.py::TestRMSNorm::test_cuda_training_forward_and_all_gradients",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/rms_norm_training_cuda.py", "AddRMSNormTrainingCUDA",
     "tests/backends/cuda/test_fused_add_rms_norm_training.py::TestFusedAddRMSNormTraining::test_forward_and_all_gradients_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/indexing/gather_cuda.py", "_AssertIndexVersionOnGrad",
     "compat/tests/torch/test_rlhf_vocab_losses_cuda.py::test_log_softmax_gather_fused_fwd_bwd_parity",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/indexing/gather_cuda.py", "_FusedLogSoftmaxGather",
     "compat/tests/torch/test_rlhf_vocab_losses_cuda.py::test_log_softmax_gather_fused_fwd_bwd_parity",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/nn/softmax_cuda.py", "_FusedStridedLogSumExp",
     "compat/tests/torch/test_rlhf_vocab_losses_cuda.py::test_verl_strided_entropy_from_logits_fwd_bwd_parity",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/nn/softmax_cuda.py", "_FusedStridedSoftmaxDot",
     "compat/tests/torch/test_rlhf_vocab_losses_cuda.py::test_verl_strided_entropy_from_logits_fwd_bwd_parity",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/nn/softmax_cuda.py", "CodeSoftmax",
     "tests/backends/cuda/test_softmax_cuda_grad.py::TestSoftmaxCudaGrad::test_every_schedule_matches_an_exact_float64_reference",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/nn/softmax_cuda.py", "CodeSoftmaxStreaming",
     "tests/backends/cuda/test_softmax_cuda_grad.py::TestSoftmaxCudaGrad::test_every_schedule_matches_an_exact_float64_reference",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/nn/softmax_cuda.py", "CodeSoftmaxStrided",
     "compat/tests/torch/test_benchmark_perf_paths.py::TestBenchmarkPerfPaths::test_wave26a_strided_softmax_training_fast_cat_push_bcast_and_fast_gather",
     "cuda_exact_and_cpu"),
    ("backends/cuda/kernels/math/pointwise_cuda.py", "_Atan2Cuda",
     "compat/tests/torch/test_reductions_and_pointwise_cuda.py::test_pointwise_and_activation_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/math/pointwise_cuda.py", "_PointwiseUnaryCuda",
     "compat/tests/torch/test_reductions_and_pointwise_cuda.py::test_pointwise_and_activation_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/math/pointwise_cuda.py", "_ProdLastdimCuda",
     "compat/tests/torch/test_reductions_and_pointwise_cuda.py::test_reductions_var_std_prod_max_min_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/math/pointwise_cuda.py", "_VarStdLastdimCuda",
     "compat/tests/torch/test_reductions_and_pointwise_cuda.py::test_reductions_var_std_prod_max_min_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/misc/tensor_ops.py", "_CumprodCuda",
     "compat/tests/torch/test_cufft_and_fast_scan_cuda.py::test_cumprod_and_cumsum_forward_backward_parity",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/misc/tensor_ops.py", "_CumsumStridedCuda",
     "compat/tests/torch/test_cufft_and_fast_scan_cuda.py::test_cumprod_and_cumsum_forward_backward_parity",
     "cuda_cpu_formula"),
    ("backends/cuda/kernels/misc/topk_cuda.py", "TopKTrainingCUDA",
     "compat/tests/torch/test_wave47_graph_compiler.py::test_cuda_differentiable_topk_small_and_wide_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/grid_sample_cuda.py", "_AffineGrid4dCuda",
     "compat/tests/torch/test_grid_sample_and_resize_cuda.py::test_affine_grid_4d_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/grid_sample_cuda.py", "_GridSample2dCuda",
     "compat/tests/torch/test_grid_sample_and_resize_cuda.py::test_grid_sample_2d_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/loss_cuda.py", "_BceWithLogitsCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_bce_with_logits_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/loss_cuda.py", "_CrossEntropyCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_cross_entropy_and_nll_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/loss_cuda.py", "_NllLossCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_cross_entropy_and_nll_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/resize_cuda.py", "_ResizeBilinear2dCuda",
     "compat/tests/torch/test_grid_sample_and_resize_cuda.py::test_interpolate_bilinear_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/resize_cuda.py", "_ResizeBilinear2dBwdCuda",
     "compat/tests/torch/test_grid_sample_and_resize_cuda.py::test_interpolate_bilinear_double_backward_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/misc/istft_cuda.py", "_IstftOverlapAddCuda",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestIstftCudaOverlapAdd::test_istft_real_and_complex_fwd_bwd",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/misc/istft_cuda.py", "_IstftOverlapAddCudaBwd",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestIstftCudaOverlapAdd::test_istft_second_derivatives_frames_and_window",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/misc/istft_cuda.py", "_IstftOverlapAddCudaBwdFramesOnly",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestIstftCudaOverlapAdd::test_istft_second_derivatives_fixed_window",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/pad_nd_cuda.py", "_Pad3dCuda",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestPadNDCuda::test_pad_3d_all_modes_dtypes_and_double_grad",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/pad_nd_cuda.py", "_Pad3dCudaBwd",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestPadNDCuda::test_pad_3d_all_modes_dtypes_and_double_grad",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/pad_nd_cuda.py", "_Pad5dCuda",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestPadNDCuda::test_pad_5d_all_modes_dtypes_and_double_grad",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/nn/pad_nd_cuda.py", "_Pad5dCudaBwd",
     "tests/backends/cuda/test_cuda_nd_ops_acceleration.py::TestPadNDCuda::test_pad_5d_all_modes_dtypes_and_double_grad",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AdaptiveAvgPool2dCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AdaptiveAvgPool2dBwdCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_double_backward_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AvgPool2dCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AvgPool2dBwdCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_double_backward_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AvgPool3dCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_cuda_cpu_parity",
     "cuda_cpu_jittor"),
    ("backends/cuda/kernels/pooling/avg_pool_cuda.py", "_AvgPool3dBwdCuda",
     "compat/tests/torch/test_fused_loss_and_avg_pool_cuda.py::test_adaptive_and_avg_pool_double_backward_cuda_cpu_parity",
     "cuda_cpu_jittor"),

    # ACL wrappers whose backward is owned by an inline CodeOp.
    ("backends/acl/kernels/ops/concat_op.py", "ConcatACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_concat_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/conv_op.py", "_ConvACLNoBias",
     "tests/backends/acl/test_acl.py::TestACL::test_conv",
     "npu_hardware"),
    ("backends/acl/kernels/ops/conv_op.py", "ConvACL",
     "tests/backends/acl/test_acl.py::TestACL::test_conv_with_bias_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/cross_entropy_loss_op.py", "CrossEntropyLossACL",
     "tests/backends/acl/test_acl_codeop_gradients.py::TestACLCodeOpGradients::test_cross_entropy_forward_and_gradient",
     "npu_hardware"),
    ("backends/acl/kernels/ops/fused_linear_ce.py", "_FusedChunkedLinearCENone",
     "tests/backends/acl/test_acl_fused_linear_ce_grad.py::TestACLFusedLinearCEGrad::test_fused_linear_ce_none_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/fused_linear_ce.py", "_FusedChunkedLinearCEReduced",
     "tests/backends/acl/test_acl_fused_linear_ce_grad.py::TestACLFusedLinearCEGrad::test_fused_linear_ce_reduced_grad_and_fp16_scale",
     "npu_hardware"),
    ("backends/acl/kernels/ops/flashattention_op.py", "FlashAttentionACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_flashattention_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/gelu_op.py", "GeluACL",
     "tests/backends/acl/test_acl_codeop_gradients.py::TestACLCodeOpGradients::test_gelu_forward_and_gradient",
     "npu_hardware"),
    ("backends/acl/kernels/ops/norms_op.py", "BatchNormACL",
     "tests/backends/acl/test_acl_torch_compat.py::TestACLTorchCompat::test_batch_norm_eval_forward_backward_stays_on_acl",
     "npu_hardware"),
    ("backends/acl/kernels/ops/norms_op.py", "GroupNormACL",
     "tests/backends/acl/test_acl_torch_compat.py::TestACLTorchCompat::test_group_norm_forward_backward_stays_on_acl",
     "npu_hardware"),
    ("backends/acl/kernels/ops/norms_op.py", "LayerNormACL",
     "tests/backends/acl/test_acl_torch_compat.py::TestACLTorchCompat::test_layer_norm_forward_backward_stays_on_acl",
     "npu_hardware"),
    ("backends/acl/kernels/ops/relu_op.py", "LeakyReLUACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_leakyrelu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/relu_op.py", "ReLUACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_relu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/silu_op.py", "SiLUACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_silu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/silu_op.py", "SwishACL",
     "tests/backends/acl/test_acl_codeop_gradients.py::TestACLCodeOpGradients::test_bfloat16_swish_forward_and_gradient",
     "npu_hardware"),
    ("backends/acl/kernels/ops/upsample_op.py", "UpsampleNearest2dACL",
     "tests/backends/acl/test_acl_codeop_gradients.py::TestACLCodeOpGradients::test_nearest_upsample_forward_and_gradient",
     "npu_hardware"),

    # ---- CPU oneDNN. Runs everywhere. -------------------------------------
    ("backends/cpu/libraries/mkl/mkl_batched_matmul_op.cc",
     "MklBatchedMatmulOp",
     "tests/ops/test_mkl_batched_matmul.py::TestMklBatchedMatmul::test_three_dimensional_batch",
     "cpu_jittor"),
    # These three gradients were born when the CPU rows of `matmul`,
    # `conv2d` and `conv_transpose2d` were registered (dc00e1d8, 06a38adc).
    # Until then each op existed only as a relay inside a fused body, where
    # autograd runs on the meta-op subgraph the relay stands in for, so none
    # of them needed a `grad` at all -- and the first `MklMatmulOp::grad`
    # shipped wrong (gx rel err 1.0 on a batched `Linear`), which is this
    # file's whole thesis.
    ("backends/cpu/libraries/mkl/mkl_matmul_op.cc", "MklMatmulOp",
     "tests/ops/test_matmul_higher_rank.py::TestMatmulHigherRankCpu::test_both_gradients",
     "cpu_formula"),
    # The CBLAS complex rows (`setup_blas`): checked against the numpy
    # formula dA = G op(B)^H, dB = op(A)^H G and against the generic path.
    ("backends/cpu/libraries/blas/blas_matmul_op.cc", "BlasMatmulOp",
     "tests/ops/test_complex_matmul_relays.py::TestComplexRelaysCPU::"
     "test_gradients_are_torchs_and_agree_with_the_generic_path",
     "cpu_formula"),
    ("backends/cpu/libraries/blas/blas_batched_matmul_op.cc", "BlasBatchedMatmulOp",
     "tests/ops/test_complex_matmul_relays.py::TestComplexRelaysCPU::"
     "test_batched_gradients_are_torchs",
     "cpu_formula"),
    ("backends/cpu/libraries/mkl/mkl_conv_op.cc", "MklConvOp",
     "tests/nn/test_onednn_conv_row.py::test_the_cpu_row_agrees_with_the_generic_path_gradients_included",
     "cpu_jittor"),
    # conv_transpose2d's forward is the conv-backward-x op, so its own
    # gradient is what that row's comparison covers.
    ("backends/cpu/libraries/mkl/mkl_conv_backward_x_op.cc", "MklConvBackwardXOp",
     "tests/nn/test_onednn_conv_row.py::test_the_transpose_row_agrees_with_the_generic_path",
     "cpu_jittor"),

    # ---- ROCm. Hardware routes remain explicit; this inventory is not a run.
    ("backends/rocm/kernels/loss_rows.py", "_FusedCrossEntropyRows",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_cross_entropy_values_and_derivatives",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_CrossEntropyGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_cross_entropy_hessian_and_mixed_seed_derivative",
     "rocm_hardware"),
    ("backends/rocm/kernels/attention_rows.py", "_Training",
     "tests/backends/rocm/test_rocm_attention.py::test_strict_attention_first_and_higher_gradients",
     "rocm_hardware"),
    ("backends/rocm/kernels/attention_rows.py", "_Backward",
     "tests/backends/rocm/test_rocm_attention.py::test_strict_attention_first_and_higher_gradients",
     "rocm_hardware"),
    ("backends/rocm/kernels/grid_sample.py", "_BorderSampler",
     "tests/backends/rocm/test_rocm_grid_sample.py::test_rocm_grid_sample_border_changes_grid_without_readback",
     "rocm_hardware"),
    ("backends/rocm/kernels/grid_sample.py", "_BorderGradient",
     "tests/backends/rocm/test_rocm_grid_sample.py::test_rocm_border_sampler_higher_derivative_matches_composite",
     "rocm_hardware"),
    ("backends/rocm/kernels/reduction.py", "DenseReduction",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_reduction_gradient_uses_incoming_nonuniform_values",
     "rocm_hardware"),
    ("backends/rocm/libraries/hipblas/hipblas_matmul_op.cc", "HipblasMatmulOp",
     "tests/backends/rocm/test_rocm_linear_matmul.py::test_native_values_and_both_nonuniform_gradients",
     "rocm_hardware"),
    ("backends/rocm/kernels/batch_norm.py", "_Training",
     "tests/backends/rocm/test_rocm_normalization.py::test_miopen_batchnorm_training_values_gradients_and_running_stats",
     "rocm_hardware"),
    ("backends/rocm/kernels/batch_norm.py", "_Backward",
     "tests/backends/rocm/test_rocm_normalization.py::test_miopen_batchnorm_higher_gradient_matches_generic",
     "rocm_hardware"),
    ("backends/rocm/libraries/hipblas/rocm_conv3d_op.cc", "RocmConv3dOp",
     "tests/backends/rocm/test_rocm_convolution.py::test_conv3d_forward_and_all_adjoint_values",
     "rocm_hardware"),
    ("backends/rocm/libraries/miopen/miopen_conv2d_op.cc", "MiopenConv2dOp",
     "tests/backends/rocm/test_rocm_convolution.py::test_miopen_training_adjoint_values_and_higher_gradient",
     "rocm_hardware"),
    ("backends/rocm/libraries/hipblas/hipblas_linear_bias_op.cc", "HipblasLinearBiasOp",
     "tests/backends/rocm/test_rocm_linear_matmul.py::test_rocm_training_linear_bias_uses_single_rounding",
     "rocm_hardware"),
    ("backends/rocm/libraries/hipblas/hipblas_batched_matmul_op.cc", "HipblasBatchedMatmulOp",
     "tests/backends/rocm/test_rocm_linear_matmul.py::test_native_transposes_and_nonuniform_gradients",
     "rocm_hardware"),
    ("backends/rocm/libraries/rocprim/rocprim_cumsum_op.cc", "RocprimCumsumOp",
     "tests/backends/rocm/test_rocm_runtime.py::test_public_cumsum_dispatch_and_axes",
     "rocm_hardware"),
    ("backends/rocm/libraries/rocprim/rocm_arg_reduce_op.cc", "RocmArgReduceOp",
     "tests/backends/rocm/test_rocm_runtime.py::test_arg_reduction_values_indices_and_ties",
     "rocm_hardware"),
    ("backends/rocm/libraries/rocprim/rocprim_argsort_op.cc", "RocprimArgsortOp",
     "tests/backends/rocm/test_rocm_indexing_storage.py::test_rocprim_argsort_outer_axis_value_gradient",
     "rocm_hardware"),
    ("backends/rocm/kernels/scan.py", "_AxisSum",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_batched_cumsum_reverse_vjp_and_higher_order",
     "rocm_hardware"),
    ("backends/rocm/kernels/scan.py", "_Product",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_cumprod_zero_and_negative_vjp_graph",
     "rocm_hardware"),
    ("backends/rocm/kernels/scan.py", "_ProductGrad",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_cumprod_zero_and_negative_vjp_graph",
     "rocm_hardware"),
    ("backends/rocm/kernels/pointwise.py", "_Activation",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_hip_dense_activation_vjp",
     "rocm_hardware"),
    ("backends/rocm/kernels/pointwise.py", "_ActivationGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_hip_dense_activation_vjp",
     "rocm_hardware"),
    ("backends/rocm/kernels/rms_norm_training.py", "_RowTraining",
     "tests/backends/rocm/test_rocm_normalization.py::test_fused_rocm_row_training",
     "rocm_hardware"),
    ("backends/rocm/kernels/rms_norm_training.py", "_RowBackward",
     "tests/backends/rocm/test_rocm_normalization.py::test_fused_rocm_row_training_higher_derivative",
     "rocm_hardware"),
    ("backends/rocm/kernels/rms_norm_training.py", "_SavedAdd",
     "tests/backends/rocm/test_rocm_normalization.py::test_fused_rocm_residual_layer_norm_amp",
     "rocm_hardware"),
    ("backends/rocm/kernels/swiglu.py", "_SwiGLU",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_hip_swiglu_packed_forward_and_backward",
     "rocm_hardware"),
    ("backends/rocm/kernels/swiglu.py", "_SwiGLUGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_hip_swiglu_packed_forward_and_backward",
     "rocm_hardware"),
    ("backends/rocm/kernels/triton_flash_training.py", "_Training",
     "tests/backends/rocm/test_rocm_attention.py::test_hcu_flash_training",
     "rocm_hardware"),
    ("backends/rocm/kernels/triton_flash_training.py", "_Backward",
     "tests/backends/rocm/test_rocm_attention.py::test_hcu_flash_training_hvp",
     "rocm_hardware"),
    ("backends/rocm/kernels/group_norm.py", "_GroupTraining",
     "tests/backends/rocm/test_rocm_normalization.py::test_group_norm_training_tiled_gradients",
     "rocm_hardware"),
    ("backends/rocm/kernels/group_norm.py", "_GroupBackward",
     "tests/backends/rocm/test_rocm_normalization.py::test_group_norm_training_higher_derivative_and_graph",
     "rocm_hardware"),
    ("backends/rocm/kernels/softmax.py", "_Softmax",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_softmax_second_derivative",
     "rocm_hardware"),
    ("backends/rocm/kernels/softmax.py", "_SoftmaxGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_softmax_second_derivative",
     "rocm_hardware"),
    ("backends/rocm/kernels/convolution.py", "_DepthwiseConv2dTraining",
     "tests/backends/rocm/test_rocm_convolution.py::test_rocm_depthwise_conv2d_training_grad",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_FusedLogSoftmax",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_LogSoftmaxGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_WideSoftmax",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_WideSoftmaxGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_FusedLogSumExp",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/loss_rows.py", "_FusedLogSumExpGradient",
     "tests/backends/rocm/test_rocm_activations_loss.py::test_rocm_wide_softmax_log_softmax_logsumexp_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/reduction.py", "_BvmFp32",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_rocm_bvm_and_wide_row_reduction_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/reduction.py", "_WideMulSumRows",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_rocm_bvm_and_wide_row_reduction_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/reduction.py", "_WideSumRows",
     "tests/backends/rocm/test_rocm_reductions_scan.py::test_rocm_bvm_and_wide_row_reduction_grads",
     "rocm_hardware"),
    ("backends/rocm/kernels/triangular.py", "_UnitLowerTriangularInverse",
     "tests/backends/rocm/test_rocm_linalg_optim.py::test_rocm_unit_lower_triangular_inverse_grad",
     "rocm_hardware"),

    # ---- ACL / Ascend. No NPU on this machine. ----------------------------
    ("backends/acl/kernels/ops/arg_reduce_op.py", "ArgReduceACL",
     "tests/backends/acl/test_acl.py::TestACL::test_float_arg_reduce_backward_runs_on_acl",
     "npu_hardware"),
    # `BmmACL` used to carry the ACL batched product's gradient as a
    # `jt.Function`. Both products are the core `MappedMatmulOp` now
    # (`src/ops/composite/mapped_matmul_op.cc`), whose gradient is C++ in the
    # core tree and so not a backend gradient by this file's definition; the
    # device route for it is
    # tests/backends/acl/test_acl.py::TestACL::test_mapped_matmul_forward_and_gradients.
    ("backends/acl/kernels/ops/clamp_op.py", "ClampACL",
     "tests/backends/acl/test_acl.py::TestACL::test_clamp_scalar_forward_backward_uses_cann",
     "npu_hardware"),
    ("backends/acl/kernels/ops/cumsum_op.py", "CumsumACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_cumsum_grad",
     "npu_hardware"),
    # DropoutACL supplies its gradient as a CodeOp source, which the scanner
    # counts like any other backend gradient; test_aclop.py::TestACL::
    # test_dropout_grad still checks its math.
    ("backends/acl/kernels/ops/dropout_op.py", "DropoutACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_dropout_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/embedding_op.py", "EmbeddingACL",
     "tests/backends/acl/test_acl.py::TestACL::test_training_embedding",
     "npu_hardware"),
    ("backends/acl/kernels/ops/flip_op.py", "FlipACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_flip_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/floor_op.py", "FloorIntACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_floor_int",
     "npu_hardware_no_grad_test"),
    ("backends/acl/kernels/ops/gather_scatter_op.py", "GatherACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_gather_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/gather_scatter_op.py", "ScatterACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_scatter_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/getitem_op.py", "GetItemACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_getitem_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/index_op.py", "IndexACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_index",
     "npu_hardware_no_grad_test"),
    ("backends/acl/kernels/ops/norms_op.py", "RmsNormACL",
     "tests/backends/acl/test_acl.py::TestACL::test_training_rms_norm",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pool_op.py", "AdaptiveAvgPool2dACL",
     "tests/backends/acl/test_acl_adaptive_pool.py::TestACLAdaptiveAveragePool::test_windows_and_weighted_backward",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pool_op.py", "PoolACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_maxpool_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/roll_op.py", "RollACL",
     "tests/backends/acl/test_acl_torch_compat.py::TestACLTorchCompat::test_roll_bfloat16_forward_backward_stays_on_acl",
     "npu_hardware"),
    ("backends/acl/kernels/ops/rope_op.py", "RotaryPositionEmbeddingACL",
     "tests/backends/acl/test_acl.py::TestACL::test_rotary_embedding_composite_gradient",
     "npu_hardware"),
    ("backends/acl/kernels/ops/setitem_op.py", "SetItemACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_setitem_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/softmax_op.py", "SoftmaxACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_softmax_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/softmax_op.py", "LogSoftmaxACL",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_log_softmax_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/silu_op.py", "SwiGluACL",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_swiglu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/gather_scatter_op.py", "IndexSelectACL",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_index_select_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/gather_scatter_op.py", "IndexAddACL",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_index_add_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/getitem_op.py", "ConstantPadNdACL",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_constant_pad_nd_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/nantonum_op.py", "_NanToNumGradFn",
     "tests/backends/acl/test_acl_new_ops_grad.py::TestACLNewOpsGrad::test_nan_to_num_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/conv_op.py", "_ConvTranspose2dGradFn",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_conv_transpose2d_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pool_op.py", "Avgpool3dACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_avg_pool3d_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pool_op.py", "Maxpool3dACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_max_pool3d_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/upsample_op.py", "UpsampleBilinear2dACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_upsample_bilinear2d_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/grid_sample_op.py", "_GridSampler2DGradFn",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_grid_sample_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pad_op.py", "SpatialPadACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_spatial_pad_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/sort_op.py", "KthvalueACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_kthvalue_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/sort_op.py", "MedianDimACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_median_dim_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/triu_op.py", "TrilACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_tril_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/triu_op.py", "DiagACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_diag_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/triu_op.py", "CumminACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_cummin_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/triu_op.py", "Atan2ACL",
     "tests/backends/acl/test_acl_batch1_ops.py::TestACLBatch1Ops::test_atan2_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "MishACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "LogSigmoidACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "SoftplusACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "SeluACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "EluACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "CeluACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "HardswishACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "HardsigmoidACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "HardtanhACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_activations_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "PreluACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_prelu_and_glu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/activation_op.py", "GluACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_prelu_and_glu_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/loss_op.py", "BinaryCrossEntropyACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_losses_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/loss_op.py", "BCEWithLogitsACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_losses_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/loss_op.py", "SmoothL1LossACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_losses_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/gather_scatter_op.py", "ScatterReduceExtremumACL",
     "tests/backends/acl/test_acl_scatter_reduce_and_index_add.py::test_acl_scatter_reduce_extremum_tie_splitting_autograd",
     "npu_hardware"),
    ("backends/acl/kernels/ops/loss_op.py", "CrossEntropyNLLACL",
     "tests/backends/acl/test_acl_compat_single_op_fastpath.py::test_cross_entropy_nll_fwd_bwd_ignore_index",
     "npu_hardware"),
    ("backends/acl/kernels/ops/loss_op.py", "NLLLossACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_losses_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "ClampScalarACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "RsqrtACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "Log2ACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "Expm1ACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "ReciprocalACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "SignACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "TruncACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_clamp_and_unary_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "LogAddExpACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_logaddexp_and_reductions_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "LogSumExpACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_logaddexp_and_reductions_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/pointwise_op.py", "VarStdACL",
     "tests/backends/acl/test_acl_batch2_ops.py::TestACLBatch2Ops::test_logaddexp_and_reductions_grad",
     "npu_hardware"),
    ("backends/acl/kernels/ops/stack_op.py", "StackACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_stack",
     "npu_hardware_no_grad_test"),
    ("backends/acl/kernels/ops/triu_op.py", "TriuACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_triu",
     "npu_hardware_no_grad_test"),
    ("backends/acl/kernels/ops/where_op.py", "NonzeroACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_nonzero_1",
     "npu_hardware_no_grad_test"),
    ("backends/acl/kernels/ops/where_op.py", "WhereACL",
     "tests/backends/acl/test_aclop.py::TestACL::test_where_grad",
     "npu_hardware"),

    # ---- ACL / HCCL collectives. Needs >=2 Ascend cards. ------------------
    ("backends/comm/hccl/ops/hccl_all_gather_op.cc",
     "HcclAllGatherOp",
     "tests/backends/comm/hccl/test_hccl_reduce_scatter_grad.py::TestHcclReduceScatterGrad::test_hccl_all_gather_and_reduce_scatter_grads",
     "npu_hardware"),
    ("backends/comm/hccl/ops/hccl_reduce_scatter_op.cc",
     "HcclReduceScatterOp",
     "tests/backends/comm/hccl/test_hccl_reduce_scatter_grad.py::TestHcclReduceScatterGrad::test_hccl_all_gather_and_reduce_scatter_grads",
     "npu_hardware"),
    ("backends/comm/hccl/ops/hccl_all_reduce_op.cc",
     "HcclAllReduceOp",
     "tests/backends/acl/test_acl.py::TestACL::test_product_reduction_forward_backward",
     "npu_hardware"),
    ("backends/comm/hccl/ops/hccl_broadcast_op.cc",
     "HcclBroadcastOp",
     "tests/backends/acl/test_acl.py::TestACL::test_broadcast",
     "npu_hardware"),
    ("backends/comm/hccl/ops/hccl_reduce_op.cc", "HcclReduceOp",
     "tests/backends/acl/test_acl.py::TestACL::test_all_reduction",
     "npu_hardware"),

    # ---- CUDA / NCCL collectives. Needs a multi-GPU launcher. -------------
    ("backends/comm/nccl/ops/nccl_all_gather_op.cc",
     "NcclAllGatherOp",
     "compat/tests/fsdp2/test_fsdp2_nccl.py::TestFSDP2Nccl::test_nccl_all_gather_autograd",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_all_reduce_op.cc",
     "NcclAllReduceOp",
     "tests/backends/comm/nccl/test_nccl_ops.py::TestNcclOps::test_all_reduce",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_all_reduce_many_op.cc", "NcclAllReduceManyOp",
     "tests/backends/comm/nccl/test_native_collectives.py::TestNativeCollectives::test_grouped_all_reduce_preserves_each_input_gradient",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_all_reduce_deferred_op.cc", "NcclAllReduceDeferredOp",
     "tests/backends/comm/nccl/test_native_collectives.py::TestNativeCollectives::test_deferred_mean_sum_and_wait_preserve_each_gradient",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_wait_many_op.cc", "NcclWaitManyOp",
     "tests/backends/comm/nccl/test_native_collectives.py::TestNativeCollectives::test_deferred_mean_sum_and_wait_preserve_each_gradient",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_broadcast_many_op.cc", "NcclBroadcastManyOp",
     "tests/backends/comm/nccl/test_native_collectives.py::TestNativeCollectives::test_grouped_broadcast_dtypes_replay_and_each_input_gradient",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_broadcast_op.cc",
     "NcclBroadcastOp",
     "tests/backends/comm/nccl/test_nccl_ops.py::TestNcclOps::test_broadcast",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_reduce_op.cc", "NcclReduceOp",
     "tests/backends/comm/nccl/test_nccl_ops.py::TestNcclOps::test_reduce",
     "nccl_hardware"),
    ("backends/comm/nccl/ops/nccl_reduce_scatter_op.cc",
     "NcclReduceScatterOp",
     "compat/tests/fsdp2/test_fsdp2_nccl.py::TestFSDP2Nccl::test_nccl_all_gather_autograd",
     "nccl_hardware"),

    # ---- MPI collectives. Needs an mpirun launcher. -----------------------
    ("backends/comm/mpi/ops/mpi_all_reduce_op.cc", "MpiAllReduceOp",
     "tests/backends/comm/mpi/test_mpi_op.py::TestMpiOps::test_all_reduce",
     "mpi_hardware"),
    ("backends/comm/mpi/ops/mpi_broadcast_op.cc", "MpiBroadcastOp",
     "tests/backends/comm/mpi/test_mpi_op.py::TestMpiOps::test_broadcast",
     "mpi_hardware"),
    ("backends/comm/mpi/ops/mpi_reduce_op.cc", "MpiReduceOp",
     "tests/backends/comm/mpi/test_mpi_op.py::TestMpiOps::test_reduce",
     "mpi_hardware"),
)

#: Kinds that name an executable reference route; inventory checks do not run it.
EXECUTABLE_KINDS = {
    "cpu_jittor",          # CPU backend against jittor's generic ops
    "cpu_formula",         # CPU backend against the closed-form gradient
    "cuda_cpu_jittor",     # CUDA against the same graph run on CPU
    "cuda_cpu_formula",    # CUDA against the closed-form CPU gradient
    "cuda_numpy",          # CUDA against an independent NumPy reference
    "cuda_exact_and_cpu",  # both: float64 NumPy for tightness, CPU for independence
}

#: Routes requiring separate hardware acceptance; registration is not a pass.
DEFERRED_KINDS = {
    "mpi_hardware",
    "nccl_hardware",
    "npu_hardware",
    "npu_hardware_no_grad_test",
    "rocm_hardware",
    "rocm_hardware_no_grad_test",
    "unsupported_hardware",
}

#: The kinds whose *gradient* has no test even on the right hardware. These are
#: open gaps are named by source and symbol in BACKEND_GRAD_COVERAGE above.
NO_GRAD_TEST_KINDS = {"npu_hardware_no_grad_test", "rocm_hardware_no_grad_test",
                      "unsupported_hardware"}

#: The executed kinds that are not claims about CUDA.
CPU_KINDS = {"cpu_jittor", "cpu_formula"}

REFERENCE_KINDS = EXECUTABLE_KINDS | DEFERRED_KINDS


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------

def _grads_in_file(path):
    """(symbol, ...) for every gradient defined in one source file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in (".cc", ".cu"):
        return [match.group(1) for match in _CPP_GRAD.finditer(text)]
    if path.suffix != ".py":
        return []
    found = []
    tree = ast.parse(text, filename=str(path))
    constants = {target.id: node.value for node in tree.body
                 if isinstance(node, ast.Assign) for target in node.targets
                 if isinstance(target, ast.Name)}
    helpers = {node.name: node for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    builders = {alias.asname or alias.name
                for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and node.module and node.module.endswith("_code")
                for alias in node.names if alias.name in ("acl_program", "acl_code")}
    registrations = {alias.asname or alias.name
                     for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                     and node.module and node.module.endswith("dispatch")
                     for alias in node.names if alias.name in ("optional_kernel", "native_rule")}

    def builder(call):
        return (isinstance(call.func, ast.Name) and call.func.id in builders
                or isinstance(call.func, ast.Attribute) and call.func.attr == "code"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in ("jt", "jittor"))

    def literal(node, bindings, seen=None):
        seen = set() if seen is None else seen
        if isinstance(node, ast.Name) and node.id in bindings and node.id not in seen:
            return literal(bindings[node.id], bindings, seen | {node.id})
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values:
                result = literal(value, bindings, seen)
                if result:
                    return result
            return None
        return ast.literal_eval(node)

    def has_sources(call, bindings):
        for keyword in call.keywords:
            if keyword.arg not in ("cpu_grad_src", "cuda_grad_src", "multi_grad_src"):
                continue
            try:
                value = literal(keyword.value, bindings)
            except (ValueError, TypeError):
                return True
            if value:
                return True
        return False

    def reaches_builder(node, seen):
        for call in (item for item in ast.walk(node) if isinstance(item, ast.Call)):
            if builder(call):
                return True
            if (isinstance(call.func, ast.Name) and call.func.id in helpers
                    and call.func.id not in seen
                    and reaches_builder(helpers[call.func.id], seen | {call.func.id})):
                return True
        return False

    def arguments(helper, call, bindings):
        parameters = list(getattr(helper.args, "posonlyargs", ())) + helper.args.args
        result = {parameter.arg: default for parameter, default in
                  zip(parameters[-len(helper.args.defaults):], helper.args.defaults)}
        for parameter, value in zip(parameters, call.args):
            result[parameter.arg] = bindings.get(value.id, value) if isinstance(value, ast.Name) else value
        for keyword in call.keywords:
            if keyword.arg is not None:
                value = keyword.value
                result[keyword.arg] = bindings.get(value.id, value) if isinstance(value, ast.Name) else value
        return result

    def code_gradient(node, seen, bindings=None):
        bindings = dict(constants, **({} if bindings is None else bindings))
        for call in (item for item in ast.walk(node) if isinstance(item, ast.Call)):
            helper = helpers.get(call.func.id) if isinstance(call.func, ast.Name) else None
            if has_sources(call, bindings) and (builder(call) or helper is not None
                                     and reaches_builder(helper, set())):
                return True
            if (helper is not None and helper.name not in seen
                    and code_gradient(helper, seen | {helper.name}, arguments(helper, call, bindings))):
                return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            registered = any(isinstance(decorator, ast.Call)
                             and isinstance(decorator.func, ast.Name)
                             and decorator.func.id in registrations
                             for decorator in node.decorator_list)
            if registered and code_gradient(node, set()):
                found.append(node.name)
            continue
        if not isinstance(node, ast.ClassDef):
            continue
        if any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
               and item.name == "grad" for item in node.body) or code_gradient(node, set()):
            found.append(node.name)
    return found


def scan(root):
    """{(relative path, symbol)} for every gradient under ``root``."""
    directory = ROOT / root
    found = set()
    for path in sorted(directory.rglob("*")):
        if path.suffix not in (".cc", ".cu", ".py") or not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        for symbol in _grads_in_file(path):
            found.add((path.relative_to(ROOT).as_posix(), symbol))
    return found


def _scan_all(roots):
    found = set()
    for root in roots:
        found |= scan(root)
    return found


def _source_files(root):
    return [path for path in (ROOT / root).rglob("*")
            if path.suffix in (".cc", ".cu", ".py") and path.is_file()
            and "__pycache__" not in path.parts]


def compare(manifest, scanned):
    """(in the tree but unlisted, listed but not in the tree)."""
    listed = {(source, symbol) for source, symbol, _, _ in manifest}
    return sorted(scanned - listed), sorted(listed - scanned)


def _nodeid_exists(nodeid):
    parts = nodeid.split("::")
    assert len(parts) in (2, 3), "unsupported nodeid: %s" % nodeid
    path = ROOT / parts[0]
    if not path.is_file():
        return False
    body = ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
    for index, name in enumerate(parts[1:]):
        kinds = ((ast.ClassDef,) if index == 0 and len(parts) == 3
                 else (ast.FunctionDef, ast.AsyncFunctionDef))
        node = next((item for item in body
                     if isinstance(item, kinds) and item.name == name), None)
        if node is None:
            return False
        body = node.body
    return True


# --------------------------------------------------------------------------
# The inventory
# --------------------------------------------------------------------------

def test_each_scan_root_holds_at_least_one_gradient():
    """Per root, not in total.

    The predecessor asserted a total of 26 and scanned two directories. When
    the backends moved, ROCm's two gradients left the scanned set and the
    total was still 26, because the manifest had been written from the same
    two directories. A per-root floor is what that missed.
    """
    empty = [root for root in SCAN_ROOTS if not scan(root)]
    assert empty == [], (
        "these roots are expected to hold backend gradients and matched "
        "nothing -- the path is wrong, or the sources moved again: %s" % empty)


def test_roots_without_gradients_are_still_really_scanned():
    for root in EMPTY_SCAN_ROOTS:
        assert (ROOT / root).is_dir(), "%s is not a directory" % root
        assert _source_files(root), (
            "%s matched no sources at all; the root is mistyped and its "
            "emptiness below proves nothing" % root)
        assert scan(root) == set(), (
            "%s gained a gradient; add it to BACKEND_GRAD_COVERAGE and move "
            "the root into SCAN_ROOTS" % root)


def test_the_manifest_is_exactly_the_gradients_in_the_tree():
    unlisted, stale = compare(BACKEND_GRAD_COVERAGE, _scan_all(SCAN_ROOTS))
    assert unlisted == [], (
        "these backend gradients have no reference route on record; add one "
        "to BACKEND_GRAD_COVERAGE (and the test it names): %s" % unlisted)
    assert stale == [], (
        "these manifest entries no longer exist in the tree: %s" % stale)


def test_the_manifest_has_no_duplicate_rows():
    keys = [(source, symbol) for source, symbol, _, _ in BACKEND_GRAD_COVERAGE]
    assert len(keys) == len(set(keys)), "duplicate rows in BACKEND_GRAD_COVERAGE"


def test_every_route_names_a_test_that_exists():
    missing = sorted({nodeid for _, _, nodeid, _ in BACKEND_GRAD_COVERAGE
                      if not _nodeid_exists(nodeid)})
    assert missing == [], "coverage nodes are missing: %s" % missing


def test_every_kind_is_declared():
    unknown = sorted({kind for _, _, _, kind in BACKEND_GRAD_COVERAGE
                      if kind not in REFERENCE_KINDS})
    assert unknown == [], "undeclared reference kinds: %s" % unknown


def test_the_core_ops_are_scanned_but_hold_no_backend_gradient():
    """A backend cannot escape the inventory by moving into the core tree.

    ``src`` is where the generic ops live; their gradients are
    not backend gradients and are not listed here. But the directory is
    scanned, and if a symbol whose name marks it as backend-owned turns up,
    this fails rather than letting it through unlisted.
    """
    core = scan(CORE_ROOT)
    assert core, "%s matched nothing; the core scan is broken" % CORE_ROOT
    backendish = sorted(
        entry for entry in core
        if re.search(r"^(Cudnn|Cublas|Cub|Cufft|Cutt|Curand|Cusparse|Hipblas|"
                     r"Rocprim|Hccl|Nccl|Mkl|Mpi|Acl)", entry[1]))
    assert backendish == [], (
        "backend-owned gradients appeared under %s; they belong in the "
        "manifest: %s" % (CORE_ROOT, backendish))


# --------------------------------------------------------------------------
# Hardware honesty
# --------------------------------------------------------------------------

def test_no_deferred_entry_claims_to_run_here():
    """A CUDA-specific reference kind cannot stand in for another backend.

    Asserting that deferred backends never carry a ``cuda_*`` kind prevents a
    future edit from silently treating a CUDA route as Ascend/ROCm acceptance.
    """
    for source, symbol, _, kind in BACKEND_GRAD_COVERAGE:
        on_cuda = source.startswith(("backends/cuda", "backends/comm/nccl"))
        if kind in EXECUTABLE_KINDS and kind not in CPU_KINDS:
            assert on_cuda, (
                "%s is not a CUDA source but claims an executed CUDA "
                "reference (%s)" % (symbol, kind))


# --------------------------------------------------------------------------
# Counter-examples: the gate has to fail, in both directions
# --------------------------------------------------------------------------

def test_a_new_backend_gradient_without_a_manifest_row_is_caught(tmp_path):
    """Direction (a): add a gradient, write no test.

    Both source languages, because the predecessor only understood C++ and
    that is how 32 Python gradients stayed out of the inventory.
    """
    (tmp_path / "fake_op.cc").write_text(
        "#include <x.h>\n"
        "VarPtr FakeBackendOp::grad(Var* out, Var* dout, Var* v, int i) {\n"
        "    return dout;\n}\n", encoding="utf-8")
    (tmp_path / "fake_op.py").write_text(
        "import jittor as jt\n\n"
        "class FakeBackendACL(jt.Function):\n"
        "    def execute(self, x):\n        return x\n\n"
        "    def grad(self, g):\n        return g\n", encoding="utf-8")

    found = {(path.name, symbol)
             for path in sorted(tmp_path.iterdir())
             for symbol in _grads_in_file(path)}
    assert found == {("fake_op.cc", "FakeBackendOp"),
                     ("fake_op.py", "FakeBackendACL")}, found

    unlisted, stale = compare(BACKEND_GRAD_COVERAGE, found)
    assert sorted(unlisted) == [("fake_op.cc", "FakeBackendOp"),
                                ("fake_op.py", "FakeBackendACL")]
    assert stale, "the real manifest should not match a directory of fakes"



def test_codeop_gradient_wrappers_keep_their_owner_and_require_a_route(tmp_path):
    path = tmp_path / "codeop.py"
    path.write_text(
        "from ._code import acl_program as build\n"
        "def program(grad=None):\n"
        "    return build('Unary', 1, 1, cuda_grad_src=grad or [])\n"
        "def indirect():\n"
        "    return program(['actual backward'])\n"
        "class InlineGradient:\n"
        "    def __call__(self, x):\n"
        "        return indirect()\n"
        "class ForwardOnly:\n"
        "    def __call__(self, x):\n"
        "        return program(None)\n"
        "class DefaultForwardOnly:\n"
        "    def __call__(self, x):\n"
        "        return program()\n", encoding="utf-8")
    found = {(path.name, symbol) for symbol in _grads_in_file(path)}
    assert found == {("codeop.py", "InlineGradient")}
    assert compare((), found) == ([("codeop.py", "InlineGradient")], [])
    # Moving the implementation into a helper must not turn the old row stale.
    row = (("codeop.py", "InlineGradient", "unused route", "npu_hardware"),)
    assert compare(row, found) == ([], [])


def test_codeop_forward_and_unrelated_helpers_do_not_claim_gradients(tmp_path):
    path = tmp_path / "forward.py"
    path.write_text(
        "from ._code import acl_program\n"
        "EMPTY = []\n"
        "def unused():\n"
        "    return acl_program('Unary', 1, 1, multi_grad_src='backward')\n"
        "def cycle_a():\n"
        "    return cycle_b()\n"
        "def cycle_b():\n"
        "    return cycle_a()\n"
        "def unrelated(**kwargs):\n"
        "    return kwargs\n"
        "class Forward:\n"
        "    def __call__(self, x):\n"
        "        cycle_a()\n"
        "        unrelated(cuda_grad_src=['metadata'])\n"
        "        return acl_program('Unary', 1, 1, multi_grad_src=EMPTY)\n",
        encoding="utf-8")
    assert _grads_in_file(path) == []


def test_registered_function_gradient_cannot_escape_the_inventory(tmp_path):
    path = tmp_path / "registered.py"
    code = (
        "import jittor as jt\n"
        "from jittor._runtime.dispatch import optional_kernel as kernel, native_rule\n"
        "def program(x, gradients):\n"
        "    return jt.code(x.shape, x.dtype, [x], cuda_src='forward', cuda_grad_src=gradients)\n"
        "@kernel('nn.example', 'cuda')\n"
        "def registered(x):\n"
        "    return program(x, ['backward'])\n"
        "@native_rule('nn.forward', 'cuda')\n"
        "def forward_only(x):\n"
        "    return program(x, [])\n")
    path.write_text(code, encoding="utf-8")
    assert _grads_in_file(path) == ["registered"]
    row = (("registered.py", "registered", "unused route", "cuda_numpy"),)
    assert compare(row, {(path.name, symbol) for symbol in _grads_in_file(path)}) == ([], [])
    path.write_text(code.replace("['backward']", "[]"), encoding="utf-8")
    assert compare(row, {(path.name, symbol) for symbol in _grads_in_file(path)}) == (
        [], [("registered.py", "registered")])



def test_invalid_backend_source_cannot_hide_an_unlisted_gradient(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("class Broken:\n    def grad(self, dout)\n        return dout\n",
                    encoding="utf-8")
    try:
        _grads_in_file(path)
    except SyntaxError:
        pass
    else:
        raise AssertionError("An invalid backend source must fail the inventory")


def test_direct_codeop_gradient_removal_makes_a_manifest_row_stale(tmp_path):
    path = tmp_path / "direct.py"
    code = (
        "import jittor as jt\n"
        "class Direct:\n"
        "    def __call__(self, x):\n"
        "        return jt.code(x.shape, x.dtype, [x], cpu_src='forward', "
        "cpu_grad_src=['backward'])\n")
    path.write_text(code, encoding="utf-8")
    assert _grads_in_file(path) == ["Direct"]
    row = (("direct.py", "Direct", "unused route", "cpu_formula"),)
    path.write_text(code.replace("['backward']", "[]"), encoding="utf-8")
    found = {(path.name, symbol) for symbol in _grads_in_file(path)}
    assert compare(row, found) == ([], [("direct.py", "Direct")])


def test_a_manifest_row_whose_source_disappeared_is_caught():
    """Direction (b): delete a listed gradient from the tree.

    The tree it compares against is the manifest's own set minus the victim,
    not the live scan, so this reports its own direction even while direction
    (a) is failing for an unrelated reason.
    """
    victim = ("backends/rocm/libraries/rocprim/rocprim_cumsum_op.cc",
              "RocprimCumsumOp")
    assert victim in _scan_all(SCAN_ROOTS), "pick a victim really in the tree"

    listed = {(source, symbol) for source, symbol, _, _ in BACKEND_GRAD_COVERAGE}
    unlisted, stale = compare(BACKEND_GRAD_COVERAGE, listed - {victim})
    assert stale == [victim], stale
    assert unlisted == []


def test_a_route_pointing_at_a_test_that_does_not_exist_is_caught():
    assert not _nodeid_exists("tests/backends/cuda/test_cudnn_conv_plan.py"
                              "::TestCudnnConvPlan::test_that_was_deleted")
    assert not _nodeid_exists("tests/backends/cuda/test_no_such_file.py"
                              "::TestX::test_y")
    assert _nodeid_exists("tests/backends/cuda/test_cudnn_conv_plan.py"
                          "::TestCudnnConvPlan::test_plain_fp32")


def test_an_empty_scan_root_cannot_pass_the_per_root_floor(tmp_path):
    """The floor itself has teeth.

    ``test_each_scan_root_holds_at_least_one_gradient`` is only worth
    something if ``scan`` really returns nothing for a root that matches
    nothing -- the failure mode being guarded against is a mistyped root
    quietly contributing an empty set to a healthy-looking union.
    """
    (tmp_path / "notes.txt").write_text("no operators here\n", encoding="utf-8")
    (tmp_path / "empty_op.py").write_text(
        "class NoGradient:\n    def execute(self, x):\n        return x\n",
        encoding="utf-8")
    found = {symbol for path in tmp_path.iterdir()
             for symbol in _grads_in_file(path)}
    assert found == set(), found

    missing = ROOT / "backends/does_not_exist"
    assert not missing.is_dir(), "pick a root that really is absent"
    assert scan("backends/does_not_exist") == set(), (
        "a mistyped root must contribute nothing, which is what the per-root "
        "floor then catches")
