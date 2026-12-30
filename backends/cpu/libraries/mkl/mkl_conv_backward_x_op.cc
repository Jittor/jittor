// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <random>

#include "core/var.h"
#include "mkl_conv_backward_x_op.h"
#include "ops/op_register.h"

#include "onednn_runtime.h"

#include "ops/conv2d_layout.h"

using namespace std;

namespace jittor {
#ifndef JIT

MklConvBackwardXOp::MklConvBackwardXOp(Var* w, Var* dy, int height, int width, int strideh, int stridew, int paddingh, int paddingw, int dilationh, int dilationw, int groups, string xformat, string wformat, string yformat) 
        : w(w), dy(dy), xh(height), xw(width), strideh(strideh), stridew(stridew), paddingh(paddingh), paddingw(paddingw), dilationh(dilationh), dilationw(dilationw), groups(groups),
      xformat(move(xformat)), wformat(move(wformat)), yformat(move(yformat)) {
    check_onednn_conv_args(w, dy, strideh, stridew, paddingh, paddingw,
                          dilationh, dilationw, groups, this->xformat, this->wformat, this->yformat);
    USER_CHECK(height > 0 && width > 0) << "oneDNN backward input requires positive height/width";
    dx = create_output(nullptr, dtype_infer(dy->ns, w->ns));
    // A forward-graph op -- conv_transpose's forward is this op -- must keep
    // its operands alive for its own backward.
    set_flag(OpFlags::_manual_set_vnbb);
    w->set_flag(VarFlags::_needed_by_backward);
    dy->set_flag(VarFlags::_needed_by_backward);
}

static auto make_conv = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, string, string, string>("mkl_conv");
static auto make_backwardw = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, string, string, string>("mkl_conv_backward_w");

VarPtr MklConvBackwardXOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    const auto weight = conv2d::filter(wformat).read(w);
    if (v_index == 0)
        return make_backwardw(dout, dy, weight[2], weight[3], strideh, stridew, paddingh,
                              paddingw, dilationh, dilationw, groups,
                              xformat, wformat, yformat);
    return make_conv(dout, w, strideh, stridew, paddingh, paddingw,
                     dilationh, dilationw, groups, xformat, wformat, yformat);
}

void MklConvBackwardXOp::infer_shape() {
    const auto weight = conv2d::filter(wformat).read(w);
    const auto grad = conv2d::activation(yformat).read(dy);
    USER_CHECK(weight[0] == grad[1] && weight[0] % groups == 0 && weight[2] > 0 && weight[3] > 0)
        << "oneDNN backward input invalid channels or kernel shape";
    USER_CHECK(xh + 2LL * paddingh >= (weight[2] - 1) * dilationh + 1 &&
               xw + 2LL * paddingw >= (weight[3] - 1) * dilationw + 1 &&
               grad[2] == conv2d::output_size(xh, weight[2], strideh, paddingh, dilationh) &&
               grad[3] == conv2d::output_size(xw, weight[3], stridew, paddingw, dilationw))
        << "oneDNN backward input gradient shape does not match convolution";
    conv2d::activation(xformat).write(dx, {grad[0], weight[1] * groups, xh, xw});
}

static const char* short_type(Var* x) {
    if (x->is_float()) {
        if (x->dsize()==4) return "f32";
        if (x->dsize()==8) return "f64";
        if (x->dsize()==2) return "f16";
        return "f8";
    } else {
        if (x->dsize()==4) return "s32";
        if (x->dsize()==8) return "s64";
        if (x->dsize()==2) return "s16";
        return "s8";
    }
}

void MklConvBackwardXOp::jit_prepare(JK& jk) {
    jk << "«Tyd:" << dy->dtype();
    jk << "«Twd:" << w->dtype();
    jk << "«Txd:" << dx->dtype();
    jk << "«Tx:" << short_type(dx);
    jk << "«Tw:" << short_type(w);
    jk << "«Ty:" << short_type(dy);
    jk << "«XFORMAT:" << xformat;
    jk << "«WFORMAT:" << wformat;
    jk << "«YFORMAT:" << yformat;
}

#else // JIT
#ifdef JIT_cpu
void MklConvBackwardXOp::jit_run() {
    auto spec = onednn_conv_spec(1, dx, w, dy, strideh, stridew,
        paddingh, paddingw, dilationh, dilationw, groups, xformat, wformat, yformat);
    onednn_conv_execute(spec, dx->mem_ptr, w->mem_ptr, dy->mem_ptr);
}
#endif
#endif // JIT

} // jittor
