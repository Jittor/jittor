// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"

#if defined(IS_CUDA) && !defined(IS_COREX)

namespace jittor {
namespace cuda_arith {

using namespace compat_fast_detail;

namespace {
auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_fast_cat2 = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
} // namespace

PyObject* try_strided_materialize(PyObject* self, VarHolder* holder, const NanoVector& out_shape) {
    Var* src = holder->var;
    const int in_nd = static_cast<int>(src->shape.size());
    const int eb = static_cast<int>(src->dsize());
    if (!var_holder_is_non_trainable_for_view(holder)
            || keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_plain_frontend_var(self)
            || has_blocking_torch_wrapper_state(self)
            || !var_targets_cuda(src)
            || !src->mem_ptr || !src->is_finished() || !src->allocator
            || !src->allocator->is_cuda()
            || src->num <= 0 || in_nd <= 0 || in_nd > 8
            || (eb != 1 && eb != 2 && eb != 4 && eb != 8)
            || src->flag(VarFlags::_kept) || src->flag(VarFlags::_is_swapped)
            || src->flag(VarFlags::_execution_failed))
        return nullptr;
    int64_t shape_arr[8];
    int64_t stride_arr[8];
    for (int i = 0; i < in_nd; ++i) {
        shape_arr[i] = src->shape[i];
        stride_arr[i] = src->storage_stride(i);
        if (shape_arr[i] <= 0 || stride_arr[i] < 0) return nullptr;
    }
    const int dev_id = src->device_id < 0
        ? allocation_device(src->allocator).index : src->device_id;
    if (dev_id < 0 || dev_id >= 64) return nullptr;
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(out_shape, src->dtype(), dev_id, out_shape.size() == 0);
        cuda_fast_strided_to_dense(out->mem_ptr, src->mem_ptr, shape_arr, stride_arr, in_nd, eb);
    }
    PyTypeObject* wrap_type = Py_TYPE(self);
#if PY_VERSION_HEX >= 0x03090000
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
#endif
    return make_py_var_typed(wrap_type, std::move(out), false);
}

PyObject* try_fast_stack_cuda(PyObject* seq_obj, PyObject** items, Py_ssize_t count,
                              int d, int nd, PyObject* ttype) {
    Var* v0 = GET_RAW_PTR(VarHolder, items[0])->var;
    if (v0->placement.device.backend != BackendId::Cuda
            || accelerator_backend_id() != BackendId::Cuda)
        return nullptr;
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    const Py_ssize_t eager_stack_limit = (nd == 0) ? 32 : 8;
    if (count <= eager_stack_limit && runtime_flag_no_grad()) {
        if (count <= 8) {
            PyObject* eager = cuda_eager_stack(seq_obj, d);
            if (!eager) return nullptr;
            if (eager != Py_None) return eager;
            Py_DECREF(eager);
        }
        PyObject* eager_v = cuda_eager_stack_views(seq_obj, d);
        if (!eager_v) return nullptr;
        if (eager_v != Py_None) return eager_v;
        Py_DECREF(eager_v);
    }
    if (kernel_op_registered("tensor.concat")
            || (v0->dsize() != 1 && v0->dsize() != 2 && v0->dsize() != 4 && v0->dsize() != 8))
        return nullptr;
    GraphEntryScope entry{true};
    NanoVector unsqueezed_shape;
    for (int i = 0; i < nd; ++i) {
        if (i == d) unsqueezed_shape.push_back(1);
        unsqueezed_shape.push_back(v0->shape[i]);
    }
    if (d == nd) unsqueezed_shape.push_back(1);
    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(ttype));
    TensorPlacementScope place(v0->placement);
    vector<VarPtr> holders_u;
    holders_u.reserve(count);
    vector<Var*> uvars;
    uvars.reserve(count);
    bool all_contig = true;
    for (Py_ssize_t i = 0; i < count; ++i) {
        Var* gi = GET_RAW_PTR(VarHolder, items[i])->grad_input();
        if (!gi->is_contiguous()) all_contig = false;
        holders_u.push_back(make_reshape(gi, unsqueezed_shape));
        uvars.push_back(holders_u.back().ptr);
    }
    if (count == 2 && has_op("fast_cat2") && (all_contig || nd + 1 <= 4)) {
        VarPtr out = make_fast_cat2(uvars[0], uvars[1], d, false);
        return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
    }
    if (count >= 3 && all_contig && has_op("fast_cat_n")) {
        static auto make_fcn = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");
        VarPtr out = make_fcn(std::move(uvars), d);
        return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
    }
    return nullptr;
}

} // namespace cuda_arith
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX)
