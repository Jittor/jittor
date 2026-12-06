#include "rocm_conv3d_op.h"
#include "conv3d_direct.h"
#ifdef HAS_ROCM_MIOPEN
#include "miopen/miopen_conv.h"
#endif
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include <climits>
#include <cstring>
#include <numeric>

namespace jittor {

bool rocm_volume_has_fp64(int device) {
    hipDeviceProp_t props{};
    auto status = hipGetDeviceProperties(&props, device);
    CHECK(status == hipSuccess) << "query ROCm convolution precision: " << hipGetErrorString(status);
    // DTK's default gfx928 mode narrows double operations to float. This
    // affects bias addition and its gradients as well as the contraction.
    return props.arch.hasDoubles && std::strncmp(props.gcnArchName, "gfx928", 6) != 0;
}

RocmConv3dOp::RocmConv3dOp(Var* a, Var* b, NanoVector output_shape, NanoVector stride,
        NanoVector padding, NanoVector dilation, int64 groups, int direction)
    : a(a), b(b), output_shape(output_shape), stride(stride), padding(padding),
      dilation(dilation), groups(groups), direction(direction) {
    USER_CHECK(direction >= 0 && direction <= 2 && groups > 0)
        << "ROCm volume convolution: invalid direction or group count";
    auto dtype = a->dtype();
    USER_CHECK(dtype == b->dtype() && (dtype == ns_float32 || dtype == ns_float64 ||
               dtype == ns_float16 || dtype == ns_bfloat16))
        << "ROCm volume convolution requires matching floating point operands";
    if (dtype == ns_float64) {
        int device = a->device_id < 0 ? backend_ops(BackendId::Rocm).current_device() : a->device_id;
        USER_CHECK(rocm_volume_has_fp64(device)) << "ROCm convolution requires native FP64 arithmetic on the selected device";
    }
    USER_CHECK(a->shape.size() == 5 && b->shape.size() == 5 && output_shape.size() == 5 &&
               stride.size() == 3 && padding.size() == 3 && dilation.size() == 3)
        << "ROCm volume convolution requires rank-5 tensors and three spatial parameters";
    const auto& xs = direction == 0 ? a->shape : (direction == 1 ? output_shape : b->shape);
    const auto& ws = direction == 2 ? output_shape : b->shape;
    const auto& ys = direction == 0 ? output_shape : a->shape;
    for (int i = 0; i < 5; ++i) {
        USER_CHECK(xs[i] >= (i != 0) && ys[i] >= (i != 0) && ws[i] > 0)
            << "invalid ROCm volume convolution tensor dimensions";
    }
    USER_CHECK(xs[0] == ys[0] && xs[1]%groups == 0 && xs[1]/groups == ws[1] &&
               ws[0] == ys[1] && ys[1]%groups == 0) << "ROCm volume convolution: channel or batch mismatch";
    // Check the byte size of every destination before Var::set_shape computes
    // its product. Zero-batch volumes allocate no data, regardless of extent.
    for (const auto* shape : {&xs, &ws, &ys}) {
        int64 bytes = dtype.dsize();
        for (int i=0; i<5; ++i) {
            USER_CHECK(!bytes || (*shape)[i] <= INT64_MAX/bytes) << "ROCm volume convolution exceeds int64 storage range";
            bytes *= (*shape)[i];
        }
    }
    for (int i = 0; i < 3; ++i) {
        USER_CHECK(stride[i] > 0 && padding[i] >= 0 && dilation[i] > 0) << "invalid ROCm volume convolution geometry";
        // Covers the ordinary forward and the wider tail allowed by a
        // transposed convolution when dilation exceeds stride. Compute bounds
        // on the host before admitting signed 64-bit coordinate arithmetic.
        using Wide = __int128;
        Wide span = Wide(ys[i+2]-1)*stride[i]+Wide(ws[i+2]-1)*dilation[i];
        Wide minimum = span-2*Wide(padding[i])+1;
        Wide remainder = Wide(xs[i+2])-minimum;
        USER_CHECK(remainder >= 0 && remainder < std::max(stride[i],dilation[i]))
            << "ROCm volume convolution: incompatible spatial extents";
        USER_CHECK(!xs[0] || (span <= INT64_MAX && Wide(xs[i+2]-1)+padding[i] <= INT64_MAX))
            << "ROCm volume convolution exceeds int64 coordinate range";
    }
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    a->set_flag(VarFlags::_needed_by_backward);
    b->set_flag(VarFlags::_needed_by_backward);
    result = create_output(nullptr, dtype);
}

void RocmConv3dOp::infer_shape() { result->set_shape(output_shape); }

void RocmConv3dOp::run() {
    auto* x = direction == 0 ? a : (direction == 1 ? result : b);
    auto* w = direction == 2 ? result : b;
    auto* y = direction == 0 ? result : a;
    CHECK(x->is_contiguous() && w->is_contiguous() && y->is_contiguous());
    if (!result->num) return;
    const auto& backend = backend_ops(BackendId::Rocm);
    CHECK(backend.current_device() == result->device_id);
    auto stream = static_cast<hipStream_t>(backend.compute_stream(result->device_id));
    if (x->shape[0] == 0) {
        // Only the weight adjoint has a non-empty destination for N == 0.
        CHECK(hipMemsetAsync(result->mem_ptr, 0, result->size, stream) == hipSuccess);
        return;
    }
    HipConv3dGeometry g{};
    g.n=x->shape[0]; g.ic=x->shape[1]; g.oc=w->shape[0]; g.groups=groups;
    bool vendor = a->dtype()!=ns_float64 && groups<=INT_MAX && x->num<=INT_MAX && w->num<=INT_MAX && y->num<=INT_MAX;
    for (int i=0; i<3; ++i) {
        g.in[i]=x->shape[i+2]; g.kernel[i]=w->shape[i+2]; g.out[i]=y->shape[i+2];
        g.stride[i]=stride[i]; g.pad[i]=padding[i]; g.dilation[i]=dilation[i];
        __int128 extent = __int128(g.in[i])+2*__int128(padding[i])-__int128(g.kernel[i]-1)*dilation[i]-1;
        // DTK's FP16 plan can read the wrong depth planes when the stride
        // and dilation have a common factor. The explicit stencil computes
        // this geometry in all three directions, including dW and dX.
        if (a->dtype()==ns_float16 && std::gcd(stride[i],dilation[i])>1) vendor=false;
        vendor &= extent >= 0 && extent/stride[i]+1 == g.out[i] &&
                  stride[i] <= INT_MAX && padding[i] <= INT_MAX && dilation[i] <= INT_MAX;
    }
#ifdef HAS_ROCM_MIOPEN
    if (vendor &&
        try_miopen_conv(x,w,y,MiopenDirection(direction),stride,padding,dilation,groups)) return;
#endif
    auto type = a->dtype()==ns_float64 ? HipConv3dType::F64 : a->dtype()==ns_float32 ? HipConv3dType::F32 :
        a->dtype()==ns_float16 ? HipConv3dType::F16 : HipConv3dType::BF16;
    auto status = hip_conv3d_direct(a->mem_ptr,b->mem_ptr,result->mem_ptr,g,direction,type,result->num,stream);
    CHECK(status == hipSuccess) << "HIP direct volume convolution: " << hipGetErrorString(status);
}

VarPtr RocmConv3dOp::grad(Var*, Var* dout, Var*, int v_index) {
    auto make = op_constructor<VarPtr, Var*, Var*, NanoVector, NanoVector, NanoVector,
                               NanoVector, int64, int>("rocm_conv3d");
    VarPtr typed;
    if (dout->dtype()!=a->dtype()) {
        auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
        typed=cast(dout,a->dtype()); dout=typed.ptr;
    }
    VarPtr packed;
    if (!dout->is_contiguous()) { packed=contiguous_storage(dout); dout=packed.ptr; }
    if (direction==0) {
        if (v_index==0) return make(dout,b,a->shape,stride,padding,dilation,groups,1);
        return make(dout,a,b->shape,stride,padding,dilation,groups,2);
    }
    if (direction==1) {
        if (v_index==0) return make(dout,b,a->shape,stride,padding,dilation,groups,0);
        return make(a,dout,b->shape,stride,padding,dilation,groups,2);
    }
    if (v_index==0) return make(b,dout,a->shape,stride,padding,dilation,groups,0);
    return make(a,dout,b->shape,stride,padding,dilation,groups,1);
}

} // namespace jittor
