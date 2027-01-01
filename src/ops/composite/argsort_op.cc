// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include "core/var.h"
#include "ops/composite/argsort_op.h"
#include <vector>
#include "core/executor.h"
#include "runtime/device.h"
#include "runtime/tensor_placement.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "type/fp_class_compute.h"
namespace jittor {

#ifndef JIT

static auto make_index = op_constructor<VarPtr, NanoVector, int64, NanoString>("index");
static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");
#ifdef IS_ACL
static auto make_argsort = op_constructor<vector<VarPtr>, Var*, int, bool, NanoString, bool>("argsort");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
#endif

#ifdef HAS_ACCELERATOR
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
#endif

ArgsortOp::ArgsortOp(Var* x, int dim, bool descending, NanoString dtype, bool stable)
    : x(x), dim(dim), descending(descending), stable(stable) {
    if (this->dim < 0)
        this->dim += x->shape.size();
    dim = this->dim;
    #ifdef HAS_ACCELERATOR
    const auto backend = construction_target_backend(x);
    USER_CHECK(!stable || backend == BackendId::Cpu || backend == BackendId::Cuda || backend == BackendId::Rocm)
        << "stable argsort is only supported on CPU, CUDA and ROCm";
    if (backend != BackendId::Cpu) {
#ifdef IS_ACL
        // CANN Sort returns int64 indices. Preserve the requested Jittor
        // index dtype through an accelerator Cast instead of a CPU copy.
        if (backend == BackendId::Acl && dtype != ns_int64) {
            auto sorted = make_argsort(x, dim, descending, ns_int64, false);
            forward(make_unary(sorted[0], dtype));
            forward(sorted[1]);
            return;
        }
#endif
        if (has_op_capability(backend, OpCapability::SegmentedArgsort)) {
            // The keys select the device for the internal index and offset
            // tensors, including when the frontend's default is CPU.
            TensorPlacementScope placement(x->placement.explicit_backend
                ? x->placement : current_tensor_placement());
            int dims = x->shape.size();
            vector<int64> axes;
            axes.reserve(dims);
            for (int i = 0; i < dims; ++i)
                if (i != dim)
                    axes.push_back(i);
            axes.push_back(dim);
            auto tranpose1 = make_transpose(x, axes);

            auto indexes = make_index(tranpose1->shape, dims - 1, dtype);
            int m = 1;
            for (int i = 0; i < dims - 1; ++i) {
                m *= tranpose1->shape[i];
            }
            int n = tranpose1->shape[dims - 1];
            auto one = make_array(&n, {}, ns_int32);
            auto offsets1 = make_index({m+1}, 0, ns_int32);
            auto offsets = make_binary(one, offsets1, ns_multiply);
            auto segmented_sort = find_op_capability<std::vector<VarPtr>, Var*, Var*, Var*, bool, NanoString, bool>(
                backend, OpCapability::SegmentedArgsort, tranpose1, indexes, offsets, descending, dtype, true);
            if (segmented_sort) {
                auto var = segmented_sort(tranpose1, indexes, offsets, descending, dtype, true);
                vector<int64> axes2;
                axes2.reserve(dims);
                for (int i = 0; i < dims; ++i) {
                    if (i == dim) axes2.push_back(dims - 1);
                    if (i < dims - 1) axes2.push_back(i);
                }
                auto tranpose2_0 = make_transpose(var[0], axes2);
                auto tranpose2_1 = make_transpose(var[1], axes2);
                forward(tranpose2_0);
                forward(tranpose2_1);
                return;
            }
        }
    }
    #endif
    y = create_output(nullptr, dtype);
    y_key = create_output(nullptr, x->dtype());
#ifdef IS_ACL
    const auto input_dtype = x->dtype();
    if (dtype == ns_int64 &&
        (input_dtype == ns_float16 || input_dtype == ns_bfloat16 || input_dtype == ns_float32 ||
         input_dtype == ns_int8 || input_dtype == ns_int16 ||
         input_dtype == ns_int32 || input_dtype == ns_int64 ||
         input_dtype == ns_uint8))
        set_flag(OpFlags::_cuda);
#endif
    set_flag(OpFlags::_manual_set_vnbb);
    y->set_flag(VarFlags::_needed_by_backward);
}

VarPtr ArgsortOp::get_grad(Var* out, Var* dout, Var* v, int v_index, int dim, Var* y) {
    // Do not have grad to extras input
    if (v_index) return nullptr;
#ifdef IS_ACL
    if (construction_target_backend(v) == BackendId::Acl) {
        // The permutation is the only indirect axis. Express all other
        // coordinates directly so ACL can lower this to a single scatter
        // without materializing index grids or a multi-extra reduction.
        vector<string> mapping;
        string permutation = "@e0(";
        for (int i = 0; i < v->shape.size(); ++i) {
            mapping.emplace_back("i" + S(i));
            if (i) permutation += ',';
            permutation += mapping.back();
        }
        mapping[dim] = permutation + ')';
        return make_reindex_reduce(dout, ns_add, v->shape, move(mapping), {}, {y});
    }
#endif
    vector<VarPtr> indexes;
    vector<Var*> indexes_;
    vector<string> indexes__;
    auto& shape = v->shape;
    for (int i = 0; i < v->shape.size(); ++i) {
        if (i == dim) {
            indexes.push_back(y);
        } else {
            indexes.push_back(make_index(v->shape, i, ns_int32));
        }
        indexes_.push_back(indexes.back());
    }

    // "(i0,i1,...)": the argument list of every @e{i}(...) below.
    string args = "(";
    for (uint i=0; i<shape.size(); i++) {
        if (i) args += ',';
        args += 'i';
        args += S(i);
    }
    args += ')';
    indexes__.reserve(indexes.size());
    for (uint i=0; i<indexes.size(); i++) {
        indexes__.emplace_back("@e"+S(i)+args);
    }
    
    return make_reindex_reduce(dout, ns_add, v->shape, move(indexes__), {}, move(indexes_));
}

VarPtr ArgsortOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return get_grad(out, dout, v, v_index, dim, y);
}

void ArgsortOp::infer_shape() {
    USER_CHECKop(dim,>=,0) << "Invalid dim for argsort op: dim out of range, expected dim in ["
        >> -(int)x->shape.size() >> ", " >> ((int)x->shape.size()-1)
        >> "] for input with shape" << x->shape >> ".";
    USER_CHECKop(dim,<,(int)x->shape.size()) << "Invalid dim for argsort op: dim out of range, expected dim in ["
        >> -(int)x->shape.size() >> ", " >> ((int)x->shape.size()-1)
        >> "] for input with shape" << x->shape >> ".";
    y->set_shape(x->shape);
    y_key->set_shape(x->shape);
}

void ArgsortOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << y->dtype();
    jk << "«XDIM=" << JK::hex(x->shape.size());
    jk << "«DIM=" << JK::hex(dim);
    jk << "«CMP:" << (descending ? '>' : '<');
    jk << "«DESC:" << (descending ? '1' : '0');
    jk << "«IS_FLOAT:" << (x->dtype().is_float() ? '1' : '0');
    jk << "«STABLE:" << (stable ? '1' : '0');
}

#else // JIT
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-variable"
void ArgsortOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    // define x shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)
    // define x stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)

    auto* __restrict__ yp = y->ptr<Ty>();
    auto* __restrict__ y_keyp = y_key->ptr<Tx>();
    std::vector<Tx> tempx(xshape@DIM);
    std::vector<Ty> tempy(xshape@DIM);

    @for(d, 0, DIM, for (index_t i@d=0; i@d < xshape@d; i@d++))
    @for(d, DIM+1, XDIM, for (index_t i@d=0; i@d < xshape@d; i@d++)) {
        for (index_t i@DIM=0; i@DIM < xshape@DIM; i@DIM++){
            auto xid = @for(d, 0, XDIM, + i@d * xstride@d);
            tempx[i@DIM] = xp[xid];
            tempy[i@DIM] = i@DIM;
        }
        @if(STABLE,std::stable_sort,std::sort)(tempy.begin(), tempy.end(), [&](Ty i, Ty j) -> bool {
            @if(IS_FLOAT,
                const Tx a = tempx[i];
                const Tx b = tempx[j];
                const bool a_nan = _fp_isnan(a);
                const bool b_nan = _fp_isnan(b);
                if (a_nan || b_nan) {
                    if (a_nan && b_nan) return false;
                    @if(DESC, return a_nan;, return b_nan;)
                }
                return a@CMP@@b;
            ,
                return tempx[i]@CMP@@tempx[j];
            )
        });

        for (index_t i@DIM=0; i@DIM < xshape@DIM; i@DIM++){
            auto xid = @for(d, 0, XDIM, + i@d * xstride@d);
            yp[xid] = tempy[i@DIM];
            y_keyp[xid] = tempx[tempy[i@DIM]];
        }
    }
}
#endif // JIT

} // jittor
