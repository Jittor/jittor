// ROCm launch template. Keep the generic fallback in sync with
// src/ops/composite/getitem_op.cc; GetitemOp still owns inference and gradients.
#include "axis_gather.h"
#include "indexing_runtime.h"

namespace jittor {
#ifdef JIT_cuda

#pragma GCC diagnostic ignored "-Wunused-variable"

void GetitemOp::jit_run() {
    auto in = inputs().front();
    auto out = outputs().front();
    if (out->num == 0) return;
    if (ns.get(GetitemOp::_inplace) &&
        in->shares_allocation_with(out))
        return;

    @if(IDIM==ODIM && IDIM>=2 && @is_def(FOV) && @is_def(VD),
        @if(FOV==0 && VD==IDIM,
            @for(axis, 0, IDIM,
                @if(@is_def(VST@axis),
                    if (::jittor::rocm::try_axis_gather<IDIM, @axis>(*this, in, out,
                            (Ti*)nullptr, (VST@axis*)nullptr)) return;
                )
            )
        )
    )

    @for(i, 0, ODIM, index_t oshape@i = o_shape[@i];)
    @if(ODIM>0,
        index_t ostride@{ODIM-1} = 1;
        @for(i, ODIM-2, -1, -1, index_t ostride@i = ostride@{i+1} * oshape@{i+1};)
    )
    Ti* op = out->ptr<Ti>();

    Ti* ip = in->ptr<Ti>();
    @for(i, 0, IDIM, index_t ishape@i =
        @if(IV@i==-1,oshape@{IO@i},
        @if(IV@i==-2,1,in->shape[@i]));
    )
    @for(i, 0, IDIM, index_t istride@i = in->storage_stride(@i);)


    @for(i, 0, IDIM,
        @if(IV@i>=0 && IO@i>=0,
            index_t vstart@i = vs.slices[@{IV@i}].slice.start;
            index_t vstep@i = @if(VS@i==0,vs.slices[@{IV@i}].slice.step;,@{VS@i});
        )
    )

    @for(i, 0, IDIM,
        @if(IV@i>=0 && IO@i<0,
            @if(VS@i==-1,index_t vi@i = vs.slices[@{IV@i}].slice.start;);
        )
    )

    @for(i, 0, IDIM,
        @if(IV@i>=0 && IO@i<0,
            @if(VS@i>=0,
                VST@i* vp@i = vs.slices[IV@i].var->ptr<VST@i>();
                // Scalar index tensors have no strides and use vp[0] below.
                @if(VD>0,
                    index_t vs@i@@dim = vs.slices[IV@i].var->shape.size();
                    @for(j,0,VD,index_t vs@i@@s@j = @if((VS@i>>j)&1, vs.slices[IV@i].var->storage_stride(@j - (VD - vs@i@@dim)), 0);)
                )
            );
        )
    )



    IndexFault* device_fault = device_index_fault();
    @for(d, 0, ODIM, for (index_t i@d=0; i@d < oshape@d; i@d++)) {
        index_t oid = 0 @for(d, 0, ODIM, + i@d * ostride@d);
        @for(d, 0, IDIM, index_t iid@d =
            @if(IV@d==-1, i@{IO@d},
            @if(IV@d==-2, 0,
            @if(IO@d!=-1, (i@{IO@d}*vstep@d+vstart@d),
            @if(VS@d==-1, vi@d,
            @if(VS@d==-5, VSS@d,
            @if(VS@d>=0,
                index_t(bounded_index(int64(vp@d[0 @for(j,0,VD,@if((VS@d>>j)&1, + i@{j+FOV} * vs@d@@s@j,))]), ishape@d, @d, device_fault))
            , ??? ))))));
        )
        @for(d, 0, IDIM, if (iid@d < 0) iid@d += ishape@d;
        )
        auto iid = 0 @for(d, 0, IDIM,  + iid@d * istride@d);
        op[oid] = ip[iid];
    }
}
#endif
} // namespace jittor
