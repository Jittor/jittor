// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "core/var.h"
#include "ops/binary_op.h"
#include "ops/layout_propagation.h"
#include "ops/broadcast_to_op.h"
#include "ops/op_register.h"
#include "ops/composite/array_op.h"

namespace jittor {

// On CPU with strided/broadcast operands, emit the ND loop directly so
// operand indices are linear affine sums of loop variables (no integer
// divisions or modulos), enabling SIMD auto-vectorization. On accelerators,
// keep the 1D loop so MergeLoopVarPass can collapse dimensions for vectorized
// device loads. On CUDA with int32 indices (0 <= i < 2^31), precompute 32-bit
// Granlund-Montgomery reciprocal multipliers on the host (`*_value` args) to
// replace runtime integer divisions/modulos with 3-cycle multiply-high + shift,
// and share axis coordinates when both operands are strided. Keep `@if` bodies
// free of bare commas.
void BinaryOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ yp = y->ptr<Ty>();
    auto* __restrict__ zp = z->ptr<Tz>();
    @if(@is_def(JIT_cpu) && (XSTRIDED || YSTRIDED) && DIM > 0,
        @for(d, 0, DIM, index_t zshape@d = z->shape[@d];)
        index_t zstride@{DIM-1} = 1;
        @for(d, DIM-2, -1, -1, auto zstride@d = zstride@{d+1} * zshape@{d+1};)
        @if(XSTRIDED, @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);))
        @if(YSTRIDED, @for(d, 0, DIM, index_t ystride@d = y->storage_stride(@d);))
        @for(d, 0, DIM, for (index_t i@d=0; i@d < zshape@d; i@d++)) {
            index_t i = @for(d, 0, DIM, + i@d * zstride@d);
            @if(XSTRIDED,
                index_t xid = 0 @for(d, 0, DIM, @if(XSMASK>>d&1, + i@d * xstride@d));
            ,
                index_t xid = i;
            )
            @if(YSTRIDED,
                index_t yid = 0 @for(d, 0, DIM, @if(YSMASK>>d&1, + i@d * ystride@d));
            ,
                index_t yid = i;
            )
            zp[i] = @expand_op(@OP, @Tz, xp[xid], @Tx, yp[yid], @Ty);
        }
    ,
        index_t num = z->num;
        @if(@is_def(JIT_cuda) && @strcmp(@index_t,int32)==0 && (XSTRIDED || YSTRIDED) && DIM > 0,
            @for(d, 1, DIM, index_t zstorage_shape@d = z->shape[@d];)
            @if(DIM > 1,
                index_t zabove@{DIM-1}_value = 1;
                @for(d, DIM-2, -1, -1, index_t zabove@{d}_value = zabove@{d+1}_value * zstorage_shape@{d+1};)
            )
            @if(XSTRIDED && YSTRIDED,
                @for(d, 0, DIM,
                    @if((XSMASK | YSMASK)>>d&1,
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
            ,
                @if(XSTRIDED,
                    @for(d, 0, DIM,
                        @if(XSMASK>>d&1,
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
                ,
                    @for(d, 0, DIM,
                        @if(YSMASK>>d&1,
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
                )
            )
            @if(XSTRIDED, @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);))
            @if(YSTRIDED, @for(d, 0, DIM, index_t ystride@d = y->storage_stride(@d);))
            for (index_t i=0; i<num; i++) {
                @if(XSTRIDED && YSTRIDED,
                    index_t xi = 0;
                    index_t yi = 0;
                    @for(d, 0, DIM,
                        @if((XSMASK | YSMASK)>>d&1,
                            @if(d == DIM-1,
                                @if(d > 0,
                                    index_t zq@d = (index_t)(((uint64)(uint32)(i) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                    index_t zc@d = i - zq@d * zstorage_shape@d;
                                ,
                                    index_t zc@d = i;
                                )
                            ,
                                @if(d > 0,
                                    index_t zt@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                                    index_t zq@d = (index_t)(((uint64)(uint32)(zt@d) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                    index_t zc@d = zt@d - zq@d * zstorage_shape@d;
                                ,
                                    index_t zc@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                                )
                            )
                            @if(XSMASK>>d&1, xi += zc@d * xstride@d;)
                            @if(YSMASK>>d&1, yi += zc@d * ystride@d;)
                        )
                    )
                ,
                    @if(XSTRIDED,
                        index_t xi = 0;
                        @for(d, 0, DIM,
                            @if(XSMASK>>d&1,
                                @if(d == DIM-1,
                                    @if(d > 0,
                                        index_t zq@d = (index_t)(((uint64)(uint32)(i) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                        xi += (i - zq@d * zstorage_shape@d) * xstride@d;
                                    ,
                                        xi += i * xstride@d;
                                    )
                                ,
                                    @if(d > 0,
                                        index_t zt@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                                        index_t zq@d = (index_t)(((uint64)(uint32)(zt@d) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                        xi += (zt@d - zq@d * zstorage_shape@d) * xstride@d;
                                    ,
                                        xi += (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value) * xstride@d;
                                    )
                                )
                            )
                        )
                        index_t yi = i;
                    ,
                        index_t xi = i;
                        index_t yi = 0;
                        @for(d, 0, DIM,
                            @if(YSMASK>>d&1,
                                @if(d == DIM-1,
                                    @if(d > 0,
                                        index_t zq@d = (index_t)(((uint64)(uint32)(i) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                        yi += (i - zq@d * zstorage_shape@d) * ystride@d;
                                    ,
                                        yi += i * ystride@d;
                                    )
                                ,
                                    @if(d > 0,
                                        index_t zt@d = (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value);
                                        index_t zq@d = (index_t)(((uint64)(uint32)(zt@d) * (uint64)zshape_m@{d}_value) >> zshape_s@{d}_value);
                                        yi += (zt@d - zq@d * zstorage_shape@d) * ystride@d;
                                    ,
                                        yi += (index_t)(((uint64)(uint32)(i) * (uint64)zabove_m@{d}_value) >> zabove_s@{d}_value) * ystride@d;
                                    )
                                )
                            )
                        )
                    )
                )
                zp[i] = @expand_op(@OP, @Tz, xp[xi], @Tx, yp[yi], @Ty);
            }
        ,
            @if(XSTRIDED || YSTRIDED,
                @for(d, 1, DIM, index_t zstorage_shape@d = z->shape[@d];)
                @if(DIM > 1,
                    index_t zabove@{DIM-1} = 1;
                    @for(d, DIM-2, -1, -1, index_t zabove@d = zabove@{d+1} * zstorage_shape@{d+1};)
                )
            )
            @if(XSTRIDED, @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);))
            @if(YSTRIDED, @for(d, 0, DIM, index_t ystride@d = y->storage_stride(@d);))
            for (index_t i=0; i<num; i++) {
                @if(@is_def(JIT_rocm) && (XSTRIDED || YSTRIDED) && DIM > 0,
                    index_t jt_flat_n@{DIM-1} = i;
                    @for(d, DIM-1, 0, -1,
                        index_t jt_flat_n@{d-1} = jt_flat_n@d / zstorage_shape@d;
                        index_t jt_flat_c@d = jt_flat_n@d - jt_flat_n@{d-1} * zstorage_shape@d;
                    )
                    index_t jt_flat_c0 = jt_flat_n0;
                    @if(XSTRIDED,
                        index_t xi = 0 @for(d, 0, DIM, @if(XSMASK>>d&1, + jt_flat_c@d * xstride@d));
                    , index_t xi = i;)
                    @if(YSTRIDED,
                        index_t yi = 0 @for(d, 0, DIM, @if(YSMASK>>d&1, + jt_flat_c@d * ystride@d));
                    , index_t yi = i;)
                ,
                    @if(XSTRIDED && YSTRIDED,
                        index_t xi = 0;
                        index_t yi = 0;
                        @for(d, 0, DIM,
                            @if((XSMASK | YSMASK)>>d&1,
                                index_t zc@d = @if(d==DIM-1, @if(d, (i % zstorage_shape@d), i), @if(d, (i / zabove@d % zstorage_shape@d), (i / zabove@d)));
                                @if(XSMASK>>d&1, xi += zc@d * xstride@d;)
                                @if(YSMASK>>d&1, yi += zc@d * ystride@d;)
                            )
                        )
                    ,
                        @if(XSTRIDED,
                            index_t xi = 0;
                            @for(d, 0, DIM,
                                @if(XSMASK>>d&1,
                                    xi += @if(d==DIM-1, @if(d, (i % zstorage_shape@d), i), @if(d, (i / zabove@d % zstorage_shape@d), (i / zabove@d))) * xstride@d;
                                )
                            )
                        ,
                            index_t xi = i;
                        )
                        @if(YSTRIDED,
                            index_t yi = 0;
                            @for(d, 0, DIM,
                                @if(YSMASK>>d&1,
                                    yi += @if(d==DIM-1, @if(d, (i % zstorage_shape@d), i), @if(d, (i / zabove@d % zstorage_shape@d), (i / zabove@d))) * ystride@d;
                                )
                            )
                        ,
                            index_t yi = i;
                        )
                    )
                )
                zp[i] = @expand_op(@OP, @Tz, xp[xi], @Tx, yp[yi], @Ty);
            }
        )
    )
}


} // jittor
