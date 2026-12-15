"""CUDA launch for the shared incomplete-gamma implementation."""



_IGAMMA_KERNEL = '''__global__ void igamma_kernel(float* __restrict__ x,
                float* out,
                float alpha,
                int batch_shape)
{
    int tidx = threadIdx.x;
    int start = batch_shape / blockDim.x * tidx;
    int end = threadIdx.x == blockDim.x - 1 ? batch_shape : start + batch_shape / blockDim.x;
    float* bx = x+batch_shape*blockIdx.x;
    float* bout = out + batch_shape * blockIdx.x;
    for(int i=start;i<end;i++)
        bout[i] = calc_igamma(alpha, bx[i]);
}
'''


def igamma(alpha, x, shared_header):
    import jittor as jt
    cpu_header = "#include <cmath>\n#include <limits>\n#include <type_traits>\n" + shared_header
    cpu_src = '''
        @alias(x, in0)
        @alias(px, out0)
        float alpha = data["alpha"];
        for (index_t i = 0; i < in0->num; i++)
            px_p[i] = calc_igamma<float>(alpha, static_cast<float>(x_p[i]));
    '''
    cuda_header = "#define C10_DEVICE __host__ __device__\n" + shared_header + _IGAMMA_KERNEL
    cuda_src = '''
        @alias(x, in0)
        @alias(px ,out0)
        int batch_size = x_stride0 == 1 ? 1 : x_shape0;
        int batch_shape = x_shape0 * x_stride0 / batch_size;
        float alpha = data["alpha"];
        igamma_kernel<<<batch_size, 16>>>(x_p, px_p, alpha, batch_shape);
    '''
    alpha_val = float(alpha.item()) if hasattr(alpha, "item") else alpha
    out = jt.code(
        x.shape, x.dtype, [x],
        cpu_header=cpu_header, cpu_src=cpu_src,
        cuda_header=cuda_header, cuda_src=cuda_src,
        data={"alpha": alpha_val},
    )
    return out
