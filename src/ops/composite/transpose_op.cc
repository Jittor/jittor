// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include "ops/composite/transpose_op.h"
#include "ops/composite/mapped_matmul_op.h"
#include "ops/composite/reshape_op.h"
#include "ops/layout_propagation.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "runtime/device.h"
#include "runtime/float32_precision.h"

namespace jittor {

#ifndef JIT
DECLARE_RUNTIME_FLAG(bool, no_grad);
static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");

DEFINE_FLAG(int, transpose_storage_view, 0,
    "Return a permutation as a view of its input's allocation instead of a "
    "materialised copy: same storage, swapped strides, and a write through the "
    "result reaches its base -- what torch returns. Off by default, and the "
    "benchmark that decided that says why: which way is faster depends on what "
    "consumes the transpose, and the two directions disagree. Feeding an "
    "elementwise or convolution chain, the view wins by skipping a copy -- the "
    "MiniMax-H3 video VAE decodes 1.24x faster with it on (1.581s -> 1.272s, "
    "same picture to within the run-to-run fp16 spread). Feeding cuBLAS, the "
    "dense copy wins, because a transposed operand that is a strided view is "
    "not what the GEMM wants: 1576x768 @ 768x3072 goes from 594us to 702us, "
    "18% slower, and 4096-cubed and 8192-cubed lose a few percent each. So "
    "there is no single right default; turn it on for a model whose transposes "
    "feed elementwise work, and measure.");

TransposeOp::TransposeOp(Var* x, NanoVector axes_) : x(x), axes(axes_) {
    const bool as_view = transpose_storage_view != 0;
    // A rank-0 var has no axes to permute, and the empty permutation of
    // nothing is itself. Both references agree: NumPy's `transpose` returns
    // shape `()`, and torch's `.T` says so outright -- "This function is the
    // identity in these cases". Falling through instead reached
    // `infer_shape`'s `USER_CHECK(xdim)` and made every scalar-shaped
    // `einops.rearrange` die with `transpose_op.cc:61: [check failed: xdim]`.
    // It also read `axes[xdim-1]` below, which is `axes[-1]` when xdim is 0.
    //
    // Only the *empty* permutation forwards: torch rejects `permute((0,))` on
    // a rank-0 tensor, and so should the rank check further down.
    if (!as_view && !x->shape.size() && !axes.size()) {
        forward(x);
        return;
    }
    int i=0;
    for (; i<axes.size(); i++)
        if (i!=axes[i]) break;
    // Only a *complete* identity permutation forwards x. Matching axes[i]==i
    // without also matching the rank made every ascending prefix look like the
    // identity: `axes=[0]` on a 2-D var, or `[0,1,2]` on a 2-D var, returned x
    // unchanged and never reached infer_shape, so the axes checks there could
    // not fire and a wrong `axes` silently did nothing.
    if (!as_view && i==axes.size() && axes.size() && axes.size()==x->shape.size()) {
        forward(x);
        return;
    }
    auto xdim = x->shape.size();
    if (!axes.size()) {
        for (int i=0; i<(int)xdim; i++)
            axes.push_back(xdim-1-i);
    }
    // Moving only unit axes moves no element: every non-unit axis keeps its
    // place relative to the others, so the dense result is the input's own
    // bytes under another shape. Decoding one token transposes [b, 1, h, d]
    // into [b, h, 1, d] three times a layer; each was a copy kernel -- 10 ms of
    // device time and 10k launches over a 128-token Qwen3 decode.
    if (!as_view && x->num >= 0 && axes.size() == xdim && x->is_contiguous()) {
        int64 seen = 0;
        int last = -1;
        bool kept = true;
        for (uint i=0; i<xdim; i++) {
            int a = axes[i];
            if (a < 0 || a >= (int)xdim || (seen >> a & 1)) { kept = false; break; }
            seen |= 1ll << a;
            if (x->shape[a] == 1) continue;
            if (a < last) { kept = false; break; }
            last = a;
        }
        if (kept) {
            static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
            NanoVector shape;
            for (uint i=0; i<xdim; i++) shape.push_back(x->shape[axes[i]]);
            forward(make_reshape(x, shape));
            return;
        }
    }
    // A view is asked for: nothing below may turn it into a copy.
    // The copying kernels below read a dense input. Before strided inputs
    // were accepted this copy was made for every transpose by the op
    // constructor -- including a view's, which then permuted a fresh dense
    // copy instead of the storage it was asked to view.
    if (!as_view && !x->is_contiguous()) {
        auto dense = contiguous_storage(x);
        forward(make_transpose(dense, axes));
        return;
    }
    // Algebraic transpose-of-GEMM fold: (op(A) @ op(B))^T == op(B)^T @ op(A)^T.
    // When trans_a != trans_b, swapping operands and inverting both flags keeps
    // !(trans_a && trans_b) valid for MappedMatmulOp and removes the transpose
    // kernel altogether (e.g. backward of K.transpose(-1, -2) in attention).
    // Skip when a live Python holder owns the intermediate under grad so
    // `jt.grad(y, intermediate)` still sees a path to it.
    if (!as_view && runtime_use_cuda() && x->num > 0 && x->is_contiguous()
            && axes.size() == xdim && xdim >= 2 && !x->is_finished() && x->input()) {
        bool swaps_last2 = (axes[xdim - 2] == (int)xdim - 1 && axes[xdim - 1] == (int)xdim - 2);
        for (uint j = 0; swaps_last2 && j + 2 < xdim; ++j)
            if (axes[j] != (int)j) swaps_last2 = false;
        if (swaps_last2) {
            Var* mm_var = x;
            bool via_reshape = false;
            if (auto* rop = dynamic_cast<ReshapeOp*>(x->input())) {
                Var* src = rop->x;
                if (src && !src->is_finished() && src->is_contiguous()
                        && src->shape.size() >= 2 && src->dtype() == x->dtype()
                        && src->is_stop_grad() == x->is_stop_grad()
                        && src->shape[src->shape.size() - 2] == x->shape[xdim - 2]
                        && src->shape[src->shape.size() - 1] == x->shape[xdim - 1]
                        && x->_outputs.empty()) {
                    mm_var = src;
                    via_reshape = true;
                }
            }
            auto* mm = (!mm_var->is_finished() && mm_var->input())
                ? dynamic_cast<MappedMatmulOp*>(mm_var->input()) : nullptr;
            const bool holder_safe = runtime_flag_no_grad() || x->is_stop_grad()
                || (mm_var->holder == nullptr && x->holder == nullptr);
            const bool single_consumer = via_reshape
                ? (mm_var->_outputs.size() == 1 && x->_outputs.empty())
                : mm_var->_outputs.empty();
            if (mm && holder_safe && single_consumer
                    && mm->bias.empty() && (mm->trans_a != mm->trans_b)
                    && mm->a->num > 0 && mm->b->num > 0
                    && mm->a->is_contiguous() && mm->b->is_contiguous()
                    && mm->a->dtype() == x->dtype() && mm->b->dtype() == x->dtype()
                    && mm->a->placement == mm->b->placement
                    && mm->a->placement == mm_var->placement
                    && !mm_var->flag(VarFlags::_requires_grad_disabled)
                    && !x->flag(VarFlags::_requires_grad_disabled)
                    && !mm->a->flag(VarFlags::_requires_grad_disabled)
                    && !mm->b->flag(VarFlags::_requires_grad_disabled)
                    && !mm_var->grad_hook && !x->grad_hook
                    && (runtime_flag_no_grad()
                        || mm_var->is_stop_grad() == (mm->a->is_stop_grad() && mm->b->is_stop_grad()))) {
                static auto make_mapped_matmul =
                    op_constructor<VarPtr, Var*, Var*, bool, bool, bool, vector<Var*>&&>("mapped_matmul");
                VarPtr folded;
                {
                    Float32PrecisionScope prec_scope(mm->float32_precision);
                    folded = make_mapped_matmul(
                        mm->b, mm->a, !mm->trans_b, !mm->trans_a,
                        mm->allow_reduced_precision, {});
                    if (auto* fmm = dynamic_cast<MappedMatmulOp*>(folded->input()))
                        fmm->constructed_no_grad = mm->constructed_no_grad;
                }
                if (via_reshape) {
                    static auto make_reshape =
                        op_constructor<VarPtr, Var*, NanoVector>("reshape");
                    NanoVector out_shape;
                    for (uint j = 0; j < xdim; ++j)
                        out_shape.push_back(x->shape[axes[j]]);
                    folded = make_reshape(folded, out_shape);
                }
                forward(folded);
                return;
            }
        }
    }
    // Axes that stay adjacent and in order are one axis to every transpose
    // kernel, and unit axes none: each kernel below pays per-element index
    // arithmetic (and cuTT a plan) per axis it is given. Moving one axis of
    // a [2]*20 state to the front is a rank-2 or rank-3 transpose of the
    // same bytes; at rank 20 it ran at a third of copy bandwidth.
    if (!as_view && x->num >= 0 && axes.size() == xdim && xdim > 2) {
        int pos[NanoVector::max_tensor_rank];
        int nonunit = 0;
        for (uint i=0; i<xdim; i++)
            pos[i] = x->shape[i] == 1 ? -1 : nonunit++;
        int64 seen = 0;
        bool valid = true;
        for (uint i=0; i<xdim && valid; i++) {
            int a = axes[i];
            valid = a >= 0 && a < (int)xdim && !(seen >> a & 1);
            if (valid) seen |= 1ll << a;
        }
        // An invalid permutation is infer_shape's to report.
        if (valid) {
            // start[g]: first non-unit input axis of output group g; groups in
            // output order are runs of consecutive non-unit input axes.
            vector<int> start, len;
            int prev = -2;
            for (uint i=0; i<xdim; i++) {
                int p = pos[axes[i]];
                if (p < 0) continue;
                if (p == prev + 1 && start.size()) len.back()++;
                else { start.push_back(p); len.push_back(1); }
                prev = p;
            }
            int groups = start.size();
            // Only down to a few axes: those are the kernels every such
            // transpose shares (moving one axis is two or three), while a
            // reduction to some intermediate rank would compile one more
            // kernel per rank for little gain.
            if (groups >= 2 && groups <= 4 && groups < (int)xdim) {
                vector<int64> extent(nonunit);
                for (uint i=0; i<xdim; i++)
                    if (pos[i] >= 0) extent[pos[i]] = x->shape[i];
                vector<int> order(groups);
                for (int g=0; g<groups; g++) order[g] = g;
                std::sort(order.begin(), order.end(),
                          [&](int a, int b) { return start[a] < start[b]; });
                NanoVector in_shape, red_axes, out_shape;
                vector<int> rank_of(groups);
                for (int r=0; r<groups; r++) {
                    int g = order[r];
                    rank_of[g] = r;
                    int64 size = 1;
                    for (int k=0; k<len[g]; k++) size *= extent[start[g] + k];
                    in_shape.push_back(size);
                }
                for (int g=0; g<groups; g++) red_axes.push_back(rank_of[g]);
                for (uint i=0; i<xdim; i++) out_shape.push_back(x->shape[axes[i]]);
                static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
                auto reduced = make_transpose(make_reshape(x, in_shape), red_axes);
                forward(make_reshape(reduced, out_shape));
                return;
            }
        }
    }
    if (!as_view && (axes.size() < xdim || (axes.size() == xdim && axes[xdim-1]==xdim-1))) {
        static VarPtr(*fuse_transpose)(Var*, NanoVector) = get_op_info("fuse_transpose").get_constructor<VarPtr, Var*, NanoVector>();
        auto var = fuse_transpose(x, axes);
        forward(var);
        return;
    }
    #ifdef HAS_ACCELERATOR
    const auto backend = construction_target_backend(x);
    // cuTT (the accelerated transpose library behind OpCapability::Transpose)
    // plans its permutation kernels for fixed element sizes and does not
    // cover 16-byte elements -- `cuttPlan` fails outright for complex128
    // ("cuttPlan failed ... dsize 16"), which is a *device* error and would
    // otherwise be a hard, un-recoverable crash on the very first `.transpose`
    // of a complex128 CUDA Var (used pervasively, e.g. every `_conj_transpose`
    // call in the linalg bridge). Route those dtypes straight to the generic
    // Tx-templated kernel below instead, which has no such size assumption.
    if (backend != BackendId::Cpu && !as_view && x->dtype().dsize() <= 8) {
        auto accelerated_transpose = find_op_capability<VarPtr, Var*, NanoVector>(
            backend, OpCapability::Transpose, x, axes);
        if (accelerated_transpose) {
            auto var = accelerated_transpose(x, axes);
            forward(var);
            return;
        }
    }
    #endif
    y = create_output(nullptr, x->dtype());
    // Decided here rather than in infer_shape so the flag is read once, at
    // construction, and the op's identity does not change under it afterwards.
    storage_view = transpose_storage_view != 0;
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
}

void TransposeOp::infer_shape() {
    auto xdim = x->shape.size();
    USER_CHECK(xdim || (storage_view && !axes.size()));
    if (!axes.size()) {
        for (int i=0; i<(int)xdim; i++)
            axes.push_back(xdim-1-i);
    } else {
        USER_CHECKop(axes.size(),==,xdim);
        int64_t mask=0;
        for (auto i : axes) mask |= 1u<<i;
        USER_CHECK(mask==((1ll<<xdim)-1)) << "Invalid axes" << axes;
    }
    NanoVector shape;
    for (uint i=0; i<xdim; i++)
        shape.push_back(x->shape[axes[i]]);
    y->set_shape(shape);
    if (storage_view) {
        // The permutation applied to the *input's* strides, so a transpose of
        // something already strided composes instead of assuming dense input.
        vector<int64> strides(xdim);
        for (uint i=0; i<xdim; i++)
            strides[i] = x->storage_stride(axes[i]);
        if (NanoVector::fits(strides)) {
            y->set_storage_strides(strides);
            y->share_with(x);
        } else {
            // A stride this cannot encode is not one to guess at; fall back to
            // the copy, which is always correct.
            storage_view = false;
        }
    }
}

VarPtr TransposeOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    NanoVector reverse;
    reverse.reserve(axes.size(), axes.size());
    for (uint i=0; i<axes.size(); i++)
        reverse.set_data(axes[i], i);
    // A view's gradient is a view too. The storage view a channels-last
    // activation is read through (NCHW over NHWC memory) used to hand back a
    // materialised NCHW copy of every gradient reaching it, which the next
    // convolution's backward then converted back to NHWC.
    if (storage_view) return storage_view_transpose(dout, reverse);
    return make_transpose(dout, reverse);
}

// The permutation is read at run time, not written into the key: only the
// rank is. A tensor-network contraction meets a new permutation of a 12-D
// tensor on nearly every call, and each one used to compile a kernel of its own
// (~730 ms of g++ for a 400 us computation). The strides were always runtime
// values; the permutation only decided which stride goes with which loop, and
// that choice is now made on the host before the loops.
void TransposeOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«DIM=" << JK::hex(axes.size());
}

#else // JIT
void TransposeOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ yp = y->ptr<Tx>();
    
    @for(i, 0, DIM, index_t yshape@i = y->shape[@i];)
    // xstride{i}: the stride in x of the axis that output axis i reads.
    @for(i, 0, DIM, index_t xstride@i = x->storage_stride(axes[@i]);)
    index_t ystride@{DIM-1} = 1;
    @for(i, DIM-2, -1, -1, auto ystride@i = ystride@{i+1} * yshape@{i+1};)
    // `yid` is the output's linear index, so every iteration writes its own
    // element and the whole nest collapses. The depth has to be a literal: a
    // `#pragma` line is not run through the template substitution (only the
    // `@if` around it is), and building it with `_Pragma` instead makes
    // KernelIR -- which parses this file as text for the CUDA path -- read it
    // as a function definition. A transpose is a gather that does not vectorise
    // either way, so the `if` clause costs nothing here.
    @if(@is_def(JIT_cpu), index_t num = y->num;)
    @if(@is_def(JIT_cpu) && DIM==1, #pragma omp parallel for if(num >= 65536))
    @if(@is_def(JIT_cpu) && DIM==2, #pragma omp parallel for collapse(2) if(num >= 65536))
    @if(@is_def(JIT_cpu) && DIM==3, #pragma omp parallel for collapse(3) if(num >= 65536))
    @if(@is_def(JIT_cpu) && DIM>=4, #pragma omp parallel for collapse(4) if(num >= 65536))
    @for(d, 0, DIM, for (index_t yi@d=0; yi@d < yshape@d; yi@d++)) {
        auto yid = @for(d, 0, DIM, + yi@d * ystride@d);
        auto xid = @for(d, 0, DIM, + yi@d * xstride@d);
        yp[yid] = xp[xid];
    }
}
#endif // JIT

} // jittor
