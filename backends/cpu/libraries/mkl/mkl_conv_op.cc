// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "onednn_runtime.h"

#include "core/var.h"
#include "mkl_conv_op.h"
#include "ops/op_register.h"

#include "ops/conv2d_layout.h"

using namespace std;

namespace jittor {

#ifndef JIT

MklConvOp::MklConvOp(Var* x, Var* w, int strideh, int stridew, int paddingh, int paddingw, int dilationh, int dilationw, int groups, string xformat, string wformat, string yformat)
    : x(x), w(w), strideh(strideh), stridew(stridew), paddingh(paddingh), paddingw(paddingw), dilationh(dilationh), dilationw(dilationw), groups(groups),
      xformat(move(xformat)), wformat(move(wformat)), yformat(move(yformat)) {
    y = create_output(nullptr, dtype_infer(x->ns, w->ns));
    if (!this->yformat.size())
        this->yformat = this->xformat;
    check_onednn_conv_args(x, w, strideh, stridew, paddingh, paddingw,
                          dilationh, dilationw, groups, this->xformat, this->wformat, this->yformat);
    // A forward-graph op must keep its operands alive for its own backward;
    // as a relay it never had to.
    set_flag(OpFlags::_manual_set_vnbb);
    x->set_flag(VarFlags::_needed_by_backward);
    w->set_flag(VarFlags::_needed_by_backward);
}

void MklConvOp::infer_shape() {
    const auto input = conv2d::activation(xformat).read(x);
    const auto weight = conv2d::filter(wformat).read(w);
    USER_CHECKop(weight[1] * groups, ==, input[1]);
    USER_CHECK(weight[0] % groups == 0 && weight[2] > 0 && weight[3] > 0)
        << "oneDNN invalid grouped channels or kernel shape";
    USER_CHECK(input[2] + 2LL * paddingh >= (weight[2] - 1) * dilationh + 1 &&
               input[3] + 2LL * paddingw >= (weight[3] - 1) * dilationw + 1)
        << "oneDNN convolution kernel exceeds padded input";
    const auto height = conv2d::output_size(input[2], weight[2], strideh, paddingh, dilationh);
    const auto width = conv2d::output_size(input[3], weight[3], stridew, paddingw, dilationw);
    conv2d::activation(yformat).write(y, {input[0], weight[0], height, width});
}

static auto make_backwardx = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, string, string, string>("mkl_conv_backward_x");
static auto make_backwardw = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, string, string, string>("mkl_conv_backward_w");

VarPtr MklConvOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    const auto input = conv2d::activation(xformat).read(x);
    const auto weight = conv2d::filter(wformat).read(w);
    if (v_index == 0)
        return make_backwardx(w, dout, input[2], input[3], strideh, stridew, paddingh,
                              paddingw, dilationh, dilationw, groups,
                              xformat, wformat, yformat);
    return make_backwardw(x, dout, weight[2], weight[3], strideh, stridew, paddingh,
                          paddingw, dilationh, dilationw, groups,
                          xformat, wformat, yformat);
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

void MklConvOp::jit_prepare(JK& jk) {
    jk << "«Txd:" << x->dtype();
    jk << "«Tyd:" << y->dtype();
    jk << "«Twd:" << w->dtype();
    jk << "«Tx:" << short_type(x);
    jk << "«Tw:" << short_type(w);
    jk << "«Ty:" << short_type(y);
    jk << "«XFORMAT:" << xformat;
    jk << "«WFORMAT:" << wformat;
    jk << "«YFORMAT:" << yformat;
}

#else // JIT
#ifdef JIT_cpu
void MklConvOp::jit_run() {
    auto spec = onednn_conv_spec(0, x, w, y, strideh, stridew,
        paddingh, paddingw, dilationh, dilationw, groups, xformat, wformat, yformat);
    onednn_conv_execute(spec, x->mem_ptr, w->mem_ptr, y->mem_ptr);
}
#endif
#endif // JIT

} // jittor
