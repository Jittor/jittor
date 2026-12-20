"""CUDA launch for the shared incomplete-gamma implementation."""


_IGAMMA_KERNEL = '''
template <typename T, typename A>
__global__ void igamma_kernel(const T* x, work_t* out, A alpha, int64_t count) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (int64_t)gridDim.x * blockDim.x) {
        out[i] = calc_igamma<work_t>(ALPHA_VALUE, x[i]);
    }
}
'''


def igamma(alpha, x, shared_header):
    import jittor as jt
    use_double = any(str(getattr(arg, "dtype", None)) in ("float64", "torch.float64")
                     for arg in (alpha, x))
    dtype = "float64" if use_double else "float32"
    if not isinstance(x, jt.Var):
        x = jt.array(x, dtype=dtype)
    # Keep Python concentrations as launch parameters. Tensor concentrations
    # must stay on device, including a scalar shared by a whole sample batch.
    if isinstance(alpha, jt.Var):
        import numpy as np
        shape = np.broadcast_shapes(tuple(alpha.shape), tuple(x.shape))
        if tuple(x.shape) != shape:
            x = x.broadcast(shape)
        if alpha.numel() == 1:
            alpha_value = "alpha[0]"
        else:
            if tuple(alpha.shape) != shape:
                alpha = alpha.broadcast(shape)
            alpha_value = "alpha[i]"
        inputs = [x, alpha]
        alpha_arg = "in1_p"
        data = {}
    else:
        inputs = [x]
        alpha_value = "alpha"
        alpha_arg = 'data["alpha"]'
        data = {"alpha": alpha}

    work_type = "double" if use_double else "float"
    header = shared_header + f"\nusing work_t = {work_type};\n"
    cpu_header = "#include <cmath>\n#include <limits>\n#include <type_traits>\n" + header
    cpu_src = f'''
        auto alpha = {alpha_arg};
        for (index_t i = 0; i < in0->num; i++)
            out0_p[i] = calc_igamma<work_t>({alpha_value}, in0_p[i]);
    '''
    cuda_header = ("#define C10_DEVICE __host__ __device__\n" + header
                   + _IGAMMA_KERNEL.replace("ALPHA_VALUE", alpha_value))
    cuda_src = f'''
        const int64_t count = in0->num;
        if (count == 0) return;
        const int batch_size = std::min<int64_t>((count + 15) / 16, 65535);
        igamma_kernel<<<batch_size, 16>>>(in0_p, out0_p, {alpha_arg}, count);
    '''
    return jt.code(
        x.shape, dtype, inputs,
        cpu_header=cpu_header, cpu_src=cpu_src,
        cuda_header=cuda_header, cuda_src=cuda_src,
        data=data,
    )
