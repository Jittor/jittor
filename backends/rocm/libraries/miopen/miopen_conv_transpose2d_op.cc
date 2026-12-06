#include "miopen_conv_transpose2d_op.h"
#include "miopen_conv.h"
#include "runtime/backend.h"
#include <climits>

namespace jittor {
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
bool bounded_shape(const NanoVector& shape) {
    if (shape.size() != 4) return false;
    int64 count = 1;
    for (int i=0; i<4; ++i) {
        if (shape[i] <= 0 || shape[i] > INT_MAX/count) return false;
        count *= shape[i];
    }
    return true;
}

bool valid_geometry(const NanoVector& input, const NanoVector& weight,
    const NanoVector& output, NanoString dtype, const NanoVector& stride,
    const NanoVector& padding, const NanoVector& dilation, int groups) {
    if ((dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        || !bounded_shape(input) || !bounded_shape(weight) || !bounded_shape(output)
        || stride.size() != 2 || padding.size() != 2 || dilation.size() != 2
        || groups <= 0 || input[1] != weight[0] || input[1] % groups
        || output[0] != input[0] || output[1] != weight[1]*int64(groups)) return false;
    for (int i=0; i<2; ++i) {
        if (stride[i] <= 0 || padding[i] < 0 || dilation[i] <= 0
            || stride[i] > INT_MAX || padding[i] > INT_MAX || dilation[i] > INT_MAX) return false;
        // Backward-data reconstructs one input geometry of the forward
        // convolution. output_padding must remain in that inverse interval.
        int64 extent = output[i+2]+2*padding[i]-dilation[i]*(weight[i+2]-1)-1;
        if (extent < 0 || extent/stride[i]+1 != input[i+2]) return false;
    }
    return true;
}
}

bool miopen_conv_transpose2d_available(NanoVector input, NanoVector weight,
    NanoVector output, NanoString dtype, int device, NanoVector stride,
    NanoVector padding, NanoVector dilation, int groups) {
    if (!valid_geometry(input,weight,output,dtype,stride,padding,dilation,groups)
        || device < 0) return false;
    return miopen_direction_available(MiopenDirection::BackwardData,output,weight,input,dtype,device,
                                           stride,padding,dilation,groups);
}

MiopenConvTranspose2dOp::MiopenConvTranspose2dOp(Var* input, Var* weight,
        NanoVector output_shape, NanoVector stride, NanoVector padding,
        NanoVector dilation, int groups)
    : input(input), weight(weight), output_shape(output_shape), stride(stride),
      padding(padding), dilation(dilation), groups(groups) {
    auto needs_grad = [](Var* v) {
        return !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
    };
    USER_CHECK(runtime_flag_no_grad() || (!needs_grad(input) && !needs_grad(weight)))
        << "MIOpen transposed convolution is an inference-only operator";
    USER_CHECK(input->dtype() == weight->dtype() && valid_geometry(input->shape,
        weight->shape, output_shape, input->dtype(), stride,padding,dilation,groups))
        << "invalid MIOpen transposed-convolution geometry";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    result = create_output(nullptr, input->dtype());
}

void MiopenConvTranspose2dOp::infer_shape() { result->set_shape(output_shape); }

void MiopenConvTranspose2dOp::run() {
    CHECK(input->is_contiguous() && weight->is_contiguous());
    CHECK(try_miopen_conv(result,weight,input,MiopenDirection::BackwardData,
                           stride,padding,dilation,groups))
        << "MIOpen transposed convolution plan unavailable during execution";
}

} // namespace jittor
