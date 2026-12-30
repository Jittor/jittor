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
#include "mkl_conv_backward_w_op.h"

#include "onednn_runtime.h"

#include "ops/conv2d_layout.h"

using namespace std;

namespace jittor {
#ifndef JIT

MklConvBackwardWOp::MklConvBackwardWOp(Var* x, Var* dy, int kh, int kw, int strideh, int stridew, int paddingh, int paddingw, int dilationh, int dilationw, int groups, string xformat, string wformat, string yformat)
        : x(x), dy(dy), kh(kh), kw(kw), strideh(strideh), stridew(stridew), paddingh(paddingh), paddingw(paddingw), dilationh(dilationh), dilationw(dilationw), groups(groups), 
      xformat(move(xformat)), wformat(move(wformat)), yformat(move(yformat)) {
    check_onednn_conv_args(x, dy, strideh, stridew, paddingh, paddingw,
                          dilationh, dilationw, groups, this->xformat, this->wformat, this->yformat);
    USER_CHECK(kh > 0 && kw > 0) << "oneDNN backward weight requires positive kernel size";
    dw = create_output(nullptr, dtype_infer(dy->ns, x->ns));
}

void MklConvBackwardWOp::infer_shape() {
    const auto input = conv2d::activation(xformat).read(x);
    const auto grad = conv2d::activation(yformat).read(dy);
    USER_CHECK(input[0] == grad[0] && input[1] % groups == 0 && grad[1] % groups == 0)
        << "oneDNN backward weight invalid batch or grouped channels";
    USER_CHECK(input[2] + 2LL * paddingh >= (kh - 1LL) * dilationh + 1 &&
               input[3] + 2LL * paddingw >= (kw - 1LL) * dilationw + 1 &&
               grad[2] == conv2d::output_size(input[2], kh, strideh, paddingh, dilationh) &&
               grad[3] == conv2d::output_size(input[3], kw, stridew, paddingw, dilationw))
        << "oneDNN backward weight gradient shape does not match convolution";
    conv2d::filter(wformat).write(dw, {grad[1], input[1] / groups, kh, kw});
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

void MklConvBackwardWOp::jit_prepare(JK& jk) {
    jk << "«Txd:" << x->dtype();
    jk << "«Tyd:" << dy->dtype();
    jk << "«Twd:" << dw->dtype();
    jk << "«Tx:" << short_type(x);
    jk << "«Tw:" << short_type(dw);
    jk << "«Ty:" << short_type(dy);
    jk << "«XFORMAT:" << xformat;
    jk << "«WFORMAT:" << wformat;
    jk << "«YFORMAT:" << yformat;
}

#else // JIT
#ifdef JIT_cpu
void MklConvBackwardWOp::jit_run() {
    auto spec = onednn_conv_spec(2, x, dw, dy, strideh, stridew,
        paddingh, paddingw, dilationh, dilationw, groups, xformat, wformat, yformat);
    onednn_conv_execute(spec, x->mem_ptr, dw->mem_ptr, dy->mem_ptr);
}
#endif
#endif // JIT

} // jittor
