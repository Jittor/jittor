// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef HAS_ACCELERATOR
#include "mem/allocator.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "core/event_queue.h"
#endif
#include "mem/allocator/foreign_allocator.h"
#include <Python.h>
#include "bindings/pyjt/py_obj_holder.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/numpy.h"
#include "ops/composite/array_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "core/var_holder.h"
#include "mem/swap.h"
#include "runtime/backend.h"
#include "runtime/device.h"

namespace jittor {

extern thread_local bool meta_construction;


DEFINE_FLAG(int, auto_convert_64_to_32, 1, "auto convert 64bit numpy array into 32bit jittor array");
DEFINE_FLAG(uint8, reuse_array, 0, "try reuse np.array memory into jt.array");
DECLARE_RUNTIME_FLAG(int, use_cuda);


static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");

PyObject* make_pyjt_array(const vector<int64>& shape, const string& dtype, const void* data) {
    // return nullptr;
    auto vh = new VarHolder(make_array(data, shape, dtype));
    return to_py_object<VarHolder*>(vh);
}

void get_pyjt_array(PyObject* obj, vector<int64>& shape, string& dtype, void*& data) {
    CHECK(PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) << "Not a jittor array" << Py_TYPE(obj);
    auto vh = GET_RAW_PTR(VarHolder, obj);
    if (!vh->var->mem_ptr)
        vh->sync();
    ASSERT(vh->var->mem_ptr);
    shape = vh->shape().to_vector();
    dtype = vh->dtype().to_cstring();
    data = vh->var->mem_ptr;
}

VarHolder* reuse_np_array(PyObject* obj) {
    USER_CHECK(Py_TYPE(obj) == PyArray_Type);
    auto arr = (PyArray_Proxy*)obj;
    NanoVector shape;
    NanoString dtype;
    if (arr->nd)
        shape = NanoVector::make(arr->dimensions, arr->nd);
    else
        shape.push_back(1);
    dtype = get_type_str(arr);
    USER_CHECK(is_c_style(arr));
    USER_CHECK(arr->flags & NPY_ARRAY_WRITEABLE)
        << "reuse_np_array requires a writeable numpy array";

    VarPtr vp(shape, dtype);
    if (vp->is_meta) return new VarHolder(std::move(vp));
    vp->finish_pending_liveness();
    vp->mem_ptr = arr->data;

    Allocation allocation;
    make_foreign_allocation(allocation, 
        vp->mem_ptr, vp->size, 
        [obj]() { 
            Py_DECREF(obj); 
        });
    Py_INCREF(obj);
    vp->allocator = allocation.allocator;
    vp->allocation = allocation.allocation;
    allocation.ptr = nullptr;
    allocation.allocator = nullptr;
    allocation.allocation = 0;

    return new VarHolder(std::move(vp));
}

ArrayOp::ArrayOp(PyObject* obj) {
    ArrayArgs args;
    PyObjHolder holder;
    args.ptr = nullptr;
    allocation.ptr = nullptr;
    void* ori_ptr = nullptr;
    bool can_reuse = false;
    // ArrayOp copies out of args before this function returns, so the staging
    // union can live on this frame -- it must not be shared with any other
    // conversion that might run in between.
    tmp_data_t scalar;
    if (PyFloat_CheckExact(obj)) {
        // Keep the exact double alongside the float32 staging copy: a Python
        // float against a float64 operand is a weak double and must not lose
        // 29 mantissa bits. binary_op.cc rebuilds the constant
        // at float64 from `python_float` when promotion asks for one.
        double value = PyFloat_AS_DOUBLE(obj);
        python_float = value;
        has_python_float = true;
        scalar.f32 = value;
        args = {&scalar, {}, ns_float32};
    } else
    if (PyLong_CheckExact(obj)) {
        // Preserve large Python integers before binary promotion sees them.
        // A cast to the operand dtype cannot recover truncated high bits.
        int64 value = pyjt_scalar_integer(obj);
        if (value >= (int64)(-2147483647-1) && value <= (int64)2147483647) {
            scalar.i32 = (int32)value;
            args = {&scalar, {}, ns_int32};
        } else {
            scalar.i64 = value;
            args = {&scalar, {}, ns_int64};
        }
    } else
    if (PyBool_Check(obj) || PyObject_TypeCheck(obj, PyBoolArrType_Type)) {
        int is_true = PyBool_Check(obj) ? (obj == Py_True) : PyObject_IsTrue(obj);
        CHECK(is_true >= 0);
        scalar.i8 = (int8)is_true;
        args = {&scalar, {}, ns_bool};
    } else
    // Python complex literals narrow to complex64 with exact double staging
    // (widened on demand against float64/complex128 operands). NumPy complex128
    // scalars are subclasses of Python complex, so route them through the NumPy
    // dtype path when auto_convert_64_to_32 is disabled so full precision is
    // preserved consistently with 0-D complex128 ndarrays.
    if (PyComplex_CheckExact(obj)
            || (PyComplex_Check(obj)
                && (auto_convert_64_to_32 || !PyObject_TypeCheck(obj, PyNumberArrType_Type)))) {
        // The exact value is kept as for a float, for a complex128 operand.
        python_float = PyComplex_RealAsDouble(obj);
        python_imag = PyComplex_ImagAsDouble(obj);
        has_python_complex = true;
        scalar.c64[0] = (float32)python_float;
        scalar.c64[1] = (float32)python_imag;
        args = {&scalar, {}, ns_complex64};
    } else
    if (PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) {
        auto ptr = GET_RAW_PTR(VarHolder, obj);
        if (meta_construction) {
            args.shape = ptr->var->shape;
            args.dtype = ptr->var->dtype();
        } else {
            args = move(fetch_sync({ptr}).at(0));
        }
    } else
    if (PyObject_TypeCheck(obj, PyArray_Type) ||
        PyList_CheckExact(obj) || PyTuple_CheckExact(obj) ||
        PyObject_TypeCheck(obj, PyNumberArrType_Type)
    ) {
        const bool from_py_sequence = PyList_CheckExact(obj) || PyTuple_CheckExact(obj);
        if (!PyObject_TypeCheck(obj, PyArray_Type)) {
            holder.assign(PyArray_FROM_O(obj));
            obj = holder.obj;
        }
        auto arr = (PyArray_Proxy*)obj;
        if (arr->nd)
            args.shape = NanoVector::make(arr->dimensions, arr->nd);
        // A zero-dimensional NumPy value keeps the empty shape it arrived
        // with; one stored element and one tensor dimension are independent.
        const NanoString src_dtype = get_type_str(arr);
        args.dtype = src_dtype;
        if (is_c_style(arr)) {
            args.ptr = arr->data;
            ori_ptr = arr->data;
            can_reuse = (arr->flags & NPY_ARRAY_WRITEABLE) != 0;
        }

        // Use 32-bit by default regardless of strides or byte order.
        // complex64 is also dsize 8 but must NOT be narrowed (it is a float32
        // real/imag pair, not a 64-bit scalar) -> exclude complex dtypes.
        const bool narrow_64_to_32 = (auto_convert_64_to_32 || from_py_sequence)
            && src_dtype.dsize() == 8 && !src_dtype.is_complex()
            && (src_dtype.is_int() || src_dtype.is_float());
        if (narrow_64_to_32) {
            if (src_dtype.is_int()) {
                args.dtype = ns_int32;
            } else if (src_dtype.is_float()) {
                args.dtype = ns_float32;
            }
            // Convert contiguous native-endian inputs directly in a 64-bit
            // counted loop (below) or via PyArray_CopyInto for non-C-style
            // inputs so all layouts apply the exact same narrowing policy.
            if (args.ptr && !meta_construction) {
                const int64 num = PyArray_Size(arr) / 8;
                args.buffer.reset(new char[static_cast<size_t>(num) * 4]);
                const void* pre_data = args.ptr;
                args.ptr = args.buffer.get();
                if (src_dtype.is_int()) {
                    const auto* __restrict__ i64 = (const int64*)pre_data;
                    auto* __restrict__ i32 = (int32*)args.ptr;
                    for (int64 i = 0; i < num; ++i)
                        i32[i] = (int32)i64[i];
                } else {
                    const auto* __restrict__ f64 = (const float64*)pre_data;
                    auto* __restrict__ f32 = (float32*)args.ptr;
                    for (int64 i = 0; i < num; ++i)
                        f32[i] = (float32)f64[i];
                }
            }
        }
    } else {
        USER_ERROR << "type <" >> Py_TYPE(obj)->tp_name >> "> not support for jittor array";
    }
    NanoVector shape = args.shape;
    output = create_output(shape, args.dtype);
    int64 size = output->size;
    if (output->num == 1) {
        output->set_flag(VarFlags::_force_fuse);
        // _is_scalar means "a scalar, which does not take part in dtype
        // promotion" (see binary_dtype_infer and tests/core/test_scalar_flag)
        // -- and it also selects strict-IEEE codegen for scalar float32
        // add/subtract (binary_op.cc) and lets a pending value follow the
        // device of the operand it meets (op.cc).
        //
        // It used to be set for *any* one-element Var, which made a genuine
        // one-element tensor stop carrying its own dtype: `jt.array(
        // np.uint8([200])) + jt.array(np.int8([1]))` took the int8 side's type
        // and answered -55, while the same pair with two elements promoted to
        // int16 and answered 201. Same values, same dtypes, different answer,
        // decided by the length -- and op.cc's own comment already said a real
        // one-element tensor must not be swept in.
        //
        set_type(OpType::element);
    }
    if (shape.size() == 0) {
        output->set_flag(VarFlags::_is_scalar);
        output->set_flag(VarFlags::_is_constant);
    }
    if (output->is_meta) return;
    void* host_ptr = nullptr;
    #ifdef HAS_ACCELERATOR
    // Fused scalar values are emitted inside generated kernels on both backends.
    const bool device_array = construction_target_backend() != BackendId::Cpu;
    const int target_dev = output->placement.explicit_backend
        ? output->placement.device.index : output->device_id;
    if (device_array && output->flag(VarFlags::_force_fuse))
        set_flag(OpFlags::_cuda, 1);
    // The output's graph edges are not installed during construction. Use
    // the construction placement, not the ambient flag or graph placement.
    if (device_array && !save_mem && !use_pinned_host_memory()
            && !output->flag(VarFlags::_force_fuse)) {
        set_flag(OpFlags::_cpu, 0);
        set_flag(OpFlags::_cuda, 1);
        if (target_dev == cuda_dual_device_allocator.device()) {
            // free prev allocation first
            event_queue.flush();
            // alloc new allocation
            auto size = output->size;
            new (&allocation) Allocation(&cuda_dual_allocator, size);
            host_ptr = cuda_dual_allocator.get_dual_allocation(allocation.allocation).host_ptr;
        }
    }
    #endif
    // A Python number -- staged in `scalar` above -- is kept inline.
    if (!host_ptr && args.ptr == &scalar && keep_inline(args.ptr, size)) return;
    if (!host_ptr) {
        new (&allocation) Allocation(get_array_host_allocator(), output->size);
        host_ptr = allocation.ptr;
    }

    if (args.ptr) {
        // if has ptr, copy from ptr
        if (reuse_array && can_reuse && !runtime_flag_use_cuda() && args.ptr == ori_ptr) {
            allocation.~Allocation();
            make_foreign_allocation(allocation, 
                ori_ptr, output->size, 
                [obj]() { 
                    Py_DECREF(obj); 
                });
            Py_INCREF(obj);
        } else {
            backend_copy(host_ptr, {}, args.ptr, {}, size);
        }
    } else {
        // this is non-contiguous or non-native-endian numpy array
        const int nd = args.shape.size();
#if defined(__linux__) || defined(_WIN32)
        STACK_ALLOC(int64_t, dims, nd ? nd : 1);
#elif defined(__APPLE__)
        long dims[nd ? nd : 1];
#endif
        for (int i=0; i<nd; i++)
            dims[i] = args.shape[i];
        holder.assign(PyArray_New(
            PyArray_Type, // subtype
            nd, // nd
            nd ? dims : NULL, // dims
            get_typenum(args.dtype), // type_num
            NULL, // strides
            (void*)host_ptr, // data
            0, // itemsize
            NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_WRITEABLE, // flags
            NULL // obj
        ));
        ASSERT(0==PyArray_CopyInto(holder.obj, obj));
    }
}

}
