"""CUDA launch builders for 2D pooling; window math is shared with CPU."""


def pool2d_cuda_options(forward_body, backward_body):
    return {
        # The JIT inserts type definitions after the last include.
        # Keep that insertion point outside the HIP-only branch.
        "cuda_header": """
                    #ifdef IS_ROCM
                    #include <hip/hip_runtime.h>
                    #endif
                    #include <type/cuda_limits.h>
                """,
        "cuda_src": f'''
                    __global__ static __launch_bounds__(256) void kernel1(@ARGS_DEF) {{
                        @PRECALC
                        int p3 = threadIdx.x;
                        int s3 = blockDim.x;
                        int p2 = threadIdx.y + blockIdx.x * blockDim.y;
                        int s2 = blockDim.y * gridDim.x;
                        int i1 = blockIdx.y;
                        int i0 = blockIdx.z;
                        for (int i3 = p3; i3 < out_shape3; i3 += s3)
                        for (int i2 = p2; i2 < out_shape2; i2 += s2)
                            {{ {forward_body} }}
                    }}
                    int tx = int(std::min<index_t>(256, out_shape3));
                    int ty = int(std::min<index_t>(256 / tx, out_shape2));
                    int bx = (out_shape2 - 1) / ty + 1;
                    int by = out_shape1;
                    int bz = out_shape0;
                    dim3 s1(bx, by, bz);
                    dim3 s2(tx, ty);
                    kernel1<<<s1, s2>>>(@ARGS);
                    #ifdef IS_ROCM
                    auto error = hipGetLastError();
                    CHECK(error == hipSuccess) << hipGetErrorString(error);
                    #else
                    auto error = cudaGetLastError();
                    CHECK(error == cudaSuccess) << cudaGetErrorString(error);
                    #endif
                ''',
        "cuda_grad_src": [f'''
                    __global__ static __launch_bounds__(256) void kernel3(@ARGS_DEF) {{
                        @PRECALC
                        int p3 = threadIdx.x;
                        int s3 = blockDim.x;
                        int p2 = threadIdx.y + blockIdx.x * blockDim.y;
                        int s2 = blockDim.y * gridDim.x;
                        int i1 = blockIdx.y;
                        int i0 = blockIdx.z;
                        for (int i3 = p3; i3 < pout_shape3; i3 += s3)
                            for (int i2 = p2; i2 < pout_shape2; i2 += s2)
                                {{ {backward_body} }}
                    }}
                    #ifdef IS_ROCM
                    CHECK(hipMemsetAsync(out_p, 0, out->size) == hipSuccess);
                    #else
                    cudaMemsetAsync(out_p, 0, out->size);
                    #endif
                    int tx = int(std::min<index_t>(256, pout_shape3));
                    int ty = int(std::min<index_t>(256 / tx, pout_shape2));
                    int bx = (pout_shape2 - 1) / ty + 1;
                    int by = pout_shape1;
                    int bz = pout_shape0;
                    dim3 s1_(bx, by, bz);
                    dim3 s2_(tx, ty);
                    kernel3<<<s1_, s2_>>>(@ARGS);
                    #ifdef IS_ROCM
                    auto error = hipGetLastError();
                    CHECK(error == hipSuccess) << hipGetErrorString(error);
                    #else
                    auto error = cudaGetLastError();
                    CHECK(error == cudaSuccess) << cudaGetErrorString(error);
                    #endif
                '''],
    }
