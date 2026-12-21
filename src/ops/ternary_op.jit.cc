// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/ternary_op.h"
#include "ops/layout_propagation.h"
#include "ops/op_register.h"

namespace jittor {

void TernaryOp::jit_run() {
    auto* __restrict__ condp = cond->ptr<Tc>();
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ yp = y->ptr<Ty>();
    auto* __restrict__ zp = z->ptr<Tz>();
    index_t num = z->num;
    // The product of the shapes above each axis, so one axis' index is a single
    // division away (`i / zabove@d % zstorage_shape@d`) instead of a chain of
    // them; `(i/a)/b == i/(a*b)` for non-negative integers. On CUDA with int32
    // indices, precompute 32-bit reciprocal multipliers on the host (`*_value`)
    // to replace runtime integer divisions/modulos with 3-cycle multiply-high
    // + shift. Keep `@if` bodies free of bare commas.
    @if(@is_def(JIT_cuda) && @strcmp(@index_t,int32)==0 && TSMASK && DIM > 0,
        @for(d, 1, DIM, index_t zstorage_shape@d = z->shape[@d];)
        @if(DIM > 1,
            index_t zabove@{DIM-1}_value = 1;
            @for(d, DIM-2, -1, -1, index_t zabove@{d}_value = zabove@{d+1}_value * zstorage_shape@{d+1};)
        )
        @for(d, 0, DIM,
            @if(TSMASK>>d&1,
                @if(d < DIM-1,
                    uint32 zabove_s@{d}_value = (zabove@{d}_value > 1) ? (30u + (uint32)jittor::NanoVector::get_nbits((int64)(zabove@{d}_value) - 1)) : 0u;
                    uint32 zabove_m@{d}_value = (zabove@{d}_value > 1) ? (uint32)(((1ULL << zabove_s@{d}_value) + (uint64)(uint32)zabove@{d}_value - 1ULL) / (uint64)(uint32)zabove@{d}_value) : 1u;
                )
                @if(d > 0,
                    uint32 zshape_s@{d}_value = (zstorage_shape@d > 1) ? (30u + (uint32)jittor::NanoVector::get_nbits((int64)(zstorage_shape@d) - 1)) : 0u;
                    uint32 zshape_m@{d}_value = (zstorage_shape@d > 1) ? (uint32)(((1ULL << zshape_s@{d}_value) + (uint64)(uint32)zstorage_shape@d - 1ULL) / (uint64)(uint32)zstorage_shape@d) : 1u;
                )
            )
        )
        @if(XSTRIDED, @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);))
        @if(YSTRIDED, @for(d, 0, DIM, index_t ystride@d = y->storage_stride(@d);))
        @if(CSTRIDED, @for(d, 0, DIM, index_t cstride@d = cond->storage_stride(@d);))
        for (index_t i=0; i<num; i++) {
            @if(XSTRIDED, index_t xi=0;, index_t xi=i;)
            @if(YSTRIDED, index_t yi=0;, index_t yi=i;)
            @if(CSTRIDED, index_t ci=0;, index_t ci=i;)
            @for(d, 0, DIM,
                @if(TSMASK>>d&1,
                    @if(d == DIM-1,
                        @if(d > 0,
                            index_t zq@d = (index_t)(((uint64)(uint32)(i) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                            index_t q@d = i - zq@d * zstorage_shape@d;
                        ,
                            index_t q@d = i;
                        )
                    ,
                        @if(d > 0,
                            index_t zt@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                            index_t zq@d = (index_t)(((uint64)(uint32)(zt@d) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                            index_t q@d = zt@d - zq@d * zstorage_shape@d;
                        ,
                            index_t q@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                        )
                    )
                    @if(XSMASK>>d&1, xi += q@d * xstride@d;)
                    @if(YSMASK>>d&1, yi += q@d * ystride@d;)
                    @if(CSMASK>>d&1, ci += q@d * cstride@d;)
                )
            )
            Tz xd_ = xp[xi];
            Tz yd_ = yp[yi];
            zp[i] = condp[ci] ? xd_ : yd_;
        }
    ,
        @if(TSMASK || (@is_def(JIT_rocm) && (XSTRIDED || YSTRIDED || CSTRIDED) && DIM > 0),
            @for(d, 1, DIM, index_t zstorage_shape@d = z->shape[@d];)
            @if(DIM > 1,
                index_t zabove@{DIM-1} = 1;
                @for(d, DIM-2, -1, -1, index_t zabove@d = zabove@{d+1} * zstorage_shape@{d+1};)
            )
        )
        @if(XSTRIDED, @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);))
        @if(YSTRIDED, @for(d, 0, DIM, index_t ystride@d = y->storage_stride(@d);))
        @if(CSTRIDED, @for(d, 0, DIM, index_t cstride@d = cond->storage_stride(@d);))
        for (index_t i=0; i<num; i++) {
            @if(@is_def(JIT_rocm) && (XSTRIDED || YSTRIDED || CSTRIDED) && DIM > 0,
                index_t jt_flat_n@{DIM-1} = i;
                @for(d, DIM-1, 0, -1,
                    index_t jt_flat_n@{d-1} = jt_flat_n@d / zstorage_shape@d;
                    index_t jt_flat_c@d = jt_flat_n@d - jt_flat_n@{d-1} * zstorage_shape@d;
                )
                index_t jt_flat_c0 = jt_flat_n0;
                @if(XSTRIDED,
                    index_t xi = 0 @for(d, 0, DIM, @if(XSMASK>>d&1, + jt_flat_c@d * xstride@d));
                , index_t xi=i;)
                @if(YSTRIDED,
                    index_t yi = 0 @for(d, 0, DIM, @if(YSMASK>>d&1, + jt_flat_c@d * ystride@d));
                , index_t yi=i;)
                @if(CSTRIDED,
                    index_t ci = 0 @for(d, 0, DIM, @if(CSMASK>>d&1, + jt_flat_c@d * cstride@d));
                , index_t ci=i;)
            ,
                @if(XSTRIDED, index_t xi=0;, index_t xi=i;)
                @if(YSTRIDED, index_t yi=0;, index_t yi=i;)
                @if(CSTRIDED, index_t ci=0;, index_t ci=i;)
                @for(d, 0, DIM,
                    @if(TSMASK>>d&1,
                        index_t q@d = @if(d==DIM-1, @if(d, (i % zstorage_shape@d), i), @if(d, (i / zabove@d % zstorage_shape@d), (i / zabove@d)));
                        @if(XSMASK>>d&1, xi += q@d * xstride@d;)
                        @if(YSMASK>>d&1, yi += q@d * ystride@d;)
                        @if(CSMASK>>d&1, ci += q@d * cstride@d;)
                    )
                )
            )
            Tz xd_ = xp[xi];
            Tz yd_ = yp[yi];
            zp[i] = condp[ci] ? xd_ : yd_;
        }
    )
}


} // jittor
