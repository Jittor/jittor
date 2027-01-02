// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"
#include "ops/binary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/unary_op.h"
#include <cmath>
#include <cstring>

#if defined(IS_CUDA) && !defined(IS_COREX)

namespace jittor {
namespace cuda_arith {

using namespace compat_fast_detail;

namespace {

enum BinaryCode { B_ADD, B_RADD, B_SUB, B_RSUB, B_MUL, B_RMUL, B_TRUEDIV, B_RTRUEDIV, B_MOD };

auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

struct FrontendPrecisionGuard {
    Float32PrecisionPolicy previous;
    bool active = false;
    explicit FrontendPrecisionGuard(PyTypeObject* type) {
        previous = current_float32_precision_policy();
        if (previous.matmul >= 0) return;
        int matmul = 0, cudnn = 0;
        if (frontend_precision_tiers(reinterpret_cast<PyObject*>(type), matmul, cudnn)) {
            set_float32_precision_policy({matmul, cudnn});
            active = true;
        }
    }
    ~FrontendPrecisionGuard() {
        if (active) set_float32_precision_policy(previous);
    }
    FrontendPrecisionGuard(const FrontendPrecisionGuard&) = delete;
    FrontendPrecisionGuard& operator=(const FrontendPrecisionGuard&) = delete;
};

inline PyObject* dict_offer(PyObject* tensor, PyObject* key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    return dict && *dict ? PyDict_GetItem(*dict, key) : nullptr;
}

inline bool has_any_offer(PyObject* tensor, PyObject* const* keys, size_t count,
                          PyObject* ext_mutable_key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    if (!dict || !*dict) return false;
    PyObject* d = *dict;
    Py_ssize_t sz = PyDict_GET_SIZE(d);
    if (sz == 0) return false;
    if (sz == 1 && ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) != nullptr)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (keys[i] && PyDict_GetItem(d, keys[i]) != nullptr) return true;
    return false;
}

inline bool same_cuda_placement(const Var* a, const Var* b) {
    return a->placement.explicit_backend && b->placement.explicit_backend
        && a->placement.device.backend == BackendId::Cuda
        && b->placement.device.backend == BackendId::Cuda
        && a->device_id == b->device_id;
}

#if PY_VERSION_HEX >= 0x03090000
inline bool eager_cuda_arith_ready(PyObject* autocast_order, uint64 thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && accelerator_backend_id() == BackendId::Cuda;
}

void run_eager_binary_scalar(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_binary_scalar_f32(
        static_cast<int>(kernel.first),
        inputs[0]->ptr<float>(),
        static_cast<float>(kernel.scalar),
        out->ptr<float>(),
        out->num);
}

inline PyObject* wrap_binary_out(PyObject* self, PyObject* other, VarPtr&& out,
                                 bool no_outer_placement, bool schedule_pending = false) {
    if (no_outer_placement)
        return make_py_var_typed(Py_TYPE(self), std::move(out), schedule_pending);
    PyObject* operands[] = {self, other};
    PyTensorFrontendScope scope(nullptr, operands, 2, false);
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
}

VarPtr training_swiglu(Var* s, Var* up, PyObject* activation, bool reversed) {
    if (s->is_finished() || !s->input() || !has_op("fast_silu")) return {};
    static const auto silu_id = get_op_id("fast_silu");
    Op* op = s->input();
    if (!op->is_op(silu_id) || op->_inputs.size() != 1 || op_has_control_deps(op)
            || op->has_packed_saved_tensors())
        return {};
    auto* holder = GET_RAW_PTR(VarHolder, activation);
    auto producer_claim = [](Op* producer) -> int {
        return !producer->is_stop_grad() && producer->liveness.forward.active();
    };
    if (s->holder != holder || holder->var_holder_prev != holder
            || holder->var_holder_next != holder || !s->_outputs.empty()
            || s->liveness.forward.count() != 1 + producer_claim(op))
        return {};
    static PyObject* state = PyUnicode_InternFromString("_torch_object_state");
    static PyObject* retained = PyUnicode_InternFromString("_torch_retains_grad");
    static PyObject* hooks = PyUnicode_InternFromString("_torch_hooks");
    if (Py_REFCNT(activation) > 1 || dict_offer(activation, state)
            || dict_offer(activation, retained) || dict_offer(activation, hooks))
        return {};
    Var* gate = op->input(0);
    if (!gate || gate->dtype() != up->dtype() || gate->shape != up->shape
            || gate->is_stop_grad() != s->is_stop_grad()
            || (s->is_stop_grad() && up->is_stop_grad()))
        return {};
    for (Var* value = gate; ; ) {
        Op* producer = value->input();
        if (!producer || value->is_finished() || value->holder
                || value->flag(VarFlags::_kept) || value->capture_owners
                || value->share_next || value->share_prev || value->mem_ptr
                || value->_outputs.size() != 1 || value->_inputs.size() != 1
                || value->liveness.forward.count() != producer_claim(producer)
                || op_has_control_deps(producer))
            return {};
        if (!value->share_src) {
            if (producer->is_storage_view() || value->autograd_alias) return {};
            break;
        }
        if (producer->_inputs.empty() || value->share_src != producer->input(0)) return {};
        value = value->share_src;
    }
    const int dev = current_device();
    for (Var* v : {s, gate, up}) {
        if (v->is_meta || v->grad_hook || v->capture_owners || !v->is_contiguous()
                || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed)
                || v->flag(VarFlags::_requires_grad_disabled)
                || !(v->placement == s->placement) || v->placement.device.index != dev
                || (v->device_id >= 0 && v->device_id != dev)
                || op_has_control_deps(v->input()))
            return {};
    }
    if (gate->flag(VarFlags::_inference_tensor) || up->flag(VarFlags::_inference_tensor))
        return {};
    static auto edge = op_constructor<VarPtr, Var*, int>("fast_silu");
    static auto rounded = op_constructor<VarPtr, Var*, Var*, bool>("fast_silu");
    VarPtr activation_edge = edge(gate, 6);
    return reversed ? rounded(up, activation_edge.ptr, true)
                    : rounded(activation_edge.ptr, up, false);
}
#endif

const string& gelu_source() {
    static const string source = R"(
    __device__ __forceinline__ float jt_gelu_scalar(float v) {
        return (0.5f * v) * (1.0f + erff(v * 0.7071067811865476f));
    }
    __global__ static void jt_gelu_vec16(const in0_type* __restrict__ x, out0_type* __restrict__ y,
                                         long long n) {
        constexpr int VEC = 16 / sizeof(in0_type);
        long long nvec = n / VEC;
        long long stride = (long long)gridDim.x * blockDim.x;
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < nvec; idx += stride) {
            uint4 in_raw = xv[idx];
            uint4 out_raw;
            const in0_type* in_e = reinterpret_cast<const in0_type*>(&in_raw);
            out0_type* out_e = reinterpret_cast<out0_type*>(&out_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
                out_e[k] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(in_e[k])));
            yv[idx] = out_raw;
        }
        long long tail = nvec * VEC;
        for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
    }
    __global__ static void jt_gelu(const in0_type* __restrict__ x, out0_type* __restrict__ y,
                                   long long n) {
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
    }
    long long n = in0->num;
    constexpr int VEC = 16 / sizeof(in0_type);
    if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {
        long long blocks = ((n / VEC) + 255) / 256;
        if (blocks > 65536) blocks = 65536;
        jt_gelu_vec16<<<(unsigned)blocks, 256>>>(in0_p, out0_p, n);
    } else {
        long long blocks = (n + 255) / 256;
        if (blocks > 65536) blocks = 65536;
        jt_gelu<<<(unsigned)blocks, 256>>>(in0_p, out0_p, n);
    }
    )";
    return source;
}

} // namespace

PyObject* half_scalar_product(PyObject* self, PyObject* scalar, binaryfunc mul_slot) {
    if (!is_var(self) || !PyFloat_CheckExact(scalar) || !mul_slot)
        return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    auto* x = holder->var;
    NanoString dtype = x->dtype();
    if ((dtype != ns_float16 && dtype != ns_bfloat16)
            || !x->placement.explicit_backend || x->placement.device.backend != BackendId::Cuda)
        return none();
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    struct DisableAmp {
        int saved = amp_reg;
        DisableAmp() { amp_reg = 0; }
        ~DisableAmp() { amp_reg = saved; }
    } disable;
    PyObjHolder wide(wrap_like(self, new VarHolder(make_unary(holder->grad_input(), ns_float32))));
    PyObjHolder product(mul_slot(wide.obj, scalar));
    if (!product.obj || !is_var(product.obj)) return product.release();
    auto* result = GET_RAW_PTR(VarHolder, product.obj);
    return wrap_like(self, new VarHolder(make_unary(result->grad_input(), dtype)));
}

#if PY_VERSION_HEX >= 0x03090000
void maybe_flush_pending_scalar_reduction(PyObject* self, PyObject* other) {
    if (auto_flush_ops <= 0 || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return;
    PyObject* to_flush = nullptr;
    {
        GraphEntryScope entry{true};
        Var* a = GET_RAW_PTR(VarHolder, self)->var;
        Var* b = GET_RAW_PTR(VarHolder, other)->var;
        if (a->num == 1 && b->num == 1 && same_cuda_placement(a, b)) {
            auto is_pending_reduction = [](Var* v) {
                static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
                static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
                while (v && !v->is_finished()) {
                    Op* op = v->input();
                    if (!op || op->_inputs.empty()) return false;
                    if ((has_op("reshape") && op->is_op(reshape_id))
                            || (has_op("clone") && op->is_op(clone_id))) {
                        v = op->inputs().front();
                        continue;
                    }
                    if (op->is_op(op_ids::code()) || op->is_op(op_ids::reduce())) {
                        Var* in0 = op->inputs().front();
                        return in0 && in0->num >= (1 << 14);
                    }
                    return false;
                }
                return false;
            };
            if (is_pending_reduction(b)) to_flush = other;
            else if (is_pending_reduction(a)) to_flush = self;
        }
    }
    if (to_flush)
        GET_RAW_PTR(VarHolder, to_flush)->sync(false, false);
}

PyObject* try_eager_plain_binary(PyObject* self, PyObject* other, Var* a, Var* b,
                                 int code, bool no_outer_placement, PyObject* rotate_half_key) {
    if (accelerator_backend_id() != BackendId::Cuda) return nullptr;
    const NanoString dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        return nullptr;

    // 1. Inference SwiGLU fusion: `FastSiluOp(gate) * up` -> single kernel launch
    if ((code == B_MUL || code == B_RMUL)
            && a->num > 0 && a->shape == b->shape
            && (!a->is_finished() || !b->is_finished())
            && !dict_offer(self, rotate_half_key)
            && !dict_offer(other, rotate_half_key)
            && has_op("fast_silu")) {
        static const auto fast_silu_id = get_op_id("fast_silu");
        auto match_silu_mul = [&](Var* cand_s, Var* cand_u, Var*& gate_out, Var*& up_out) -> bool {
            if (cand_s->is_finished() || cand_s->flag(VarFlags::_execution_failed))
                return false;
            Op* sop = cand_s->input();
            if (!sop || !sop->is_op(fast_silu_id) || sop->_inputs.size() != 1 || op_has_control_deps(sop))
                return false;
            Var* gv = sop->input(0);
            if (!gv || gv->is_meta || cand_u->is_meta
                    || gv->dtype() != dtype || gv->shape != cand_u->shape
                    || !same_cuda_placement(gv, cand_u))
                return false;
            gate_out = gv;
            up_out = cand_u;
            return true;
        };
        Var* gate_v = nullptr;
        Var* up_v = nullptr;
        if (match_silu_mul(a, b, gate_v, up_v) || match_silu_mul(b, a, gate_v, up_v)) {
            if (gate_v->is_finished() && up_v->is_finished()) {
                Var* sg_in[] = {gate_v, up_v};
                if (auto out = try_eager_cuda_code(a->shape, dtype, sg_in, 2,
                        {run_eager_silu_mul, 0, 0}, "cuda_eager_silu_mul")) {
                    return wrap_binary_out(self, other, std::move(out), no_outer_placement, false);
                }
            }
            const auto ambient = frontend_placement_request();
            const int cur_dev = current_device();
            if (runtime_flag_no_grad()
                    && gate_v->placement.explicit_backend
                    && gate_v->placement.device.backend == BackendId::Cuda
                    && gate_v->placement.device.index == cur_dev
                    && (gate_v->device_id < 0 || gate_v->device_id == cur_dev)
                    && (up_v->device_id < 0 || up_v->device_id == cur_dev)
                    && (!ambient.explicit_backend || ambient == gate_v->placement)
                    && !gate_v->flag(VarFlags::_execution_failed)
                    && !up_v->flag(VarFlags::_execution_failed)) {
                static auto silu_mul_rounded_ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_silu");
                if (no_outer_placement) {
                    TensorPlacementScope placement_scope(gate_v->placement);
                    FrontendPrecisionGuard precision_scope(Py_TYPE(self));
                    if (VarPtr fused = silu_mul_rounded_ctor(gate_v, up_v, 4))
                        return make_py_var_typed(Py_TYPE(self), std::move(fused), true);
                } else {
                    PyObject* operands[] = {self, other};
                    PyTensorFrontendScope scope(nullptr, operands, 2, false);
                    if (VarPtr fused = silu_mul_rounded_ctor(gate_v, up_v, 4))
                        return to_py_object<VarHolder*>(new VarHolder(std::move(fused)));
                }
            }
        }
    }

    // 2. Unified U0 direct precompiled CUDA binary dispatch (+ 1-element scalar accumulator)
    const bool same_shape = (a->shape == b->shape);
    const bool scalar_pair = (a->num == 1 && b->num == 1);
    if (a->num <= 0 || a->num > kMaxEagerElementwiseNumel || (!same_shape && !scalar_pair)
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;

    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != a->placement)
        return nullptr;

    const auto eager_op = code < B_SUB ? FastBinaryOp::Add
        : code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;

    if (same_shape && a->is_finished() && b->is_finished()) {
        if (VarPtr out = try_direct_dispatch_cuda_binary(a, b, static_cast<int>(eager_op)))
            return wrap_binary_out(self, other, std::move(out), no_outer_placement, false);
        return nullptr;
    }

    if (!scalar_pair) return nullptr;
    const NanoVector& out_shape = (a->shape.size() >= b->shape.size()) ? a->shape : b->shape;
    VarPtr const_buf;
    Var* eager_a = a;
    Var* eager_b = b;
    if (dtype == ns_float32 && (a->is_finished() != b->is_finished())
            && can_direct_dispatch_cuda_env(false)) {
        Var* ready_v = a->is_finished() ? a : b;
        Var* pending_v = a->is_finished() ? b : a;
        if (ready_v->placement.explicit_backend
                && ready_v->placement.device.backend == BackendId::Cuda
                && ready_v->device_id >= 0 && ready_v->device_id < 64
                && ready_v->device_id == current_device()
                && ready_v->placement.device.index == ready_v->device_id
                && !ready_v->flag(VarFlags::_kept)
                && !ready_v->flag(VarFlags::_execution_failed)
                && ready_v->mem_ptr && ready_v->allocator && ready_v->allocator->is_cuda()) {
            float cval = 0.0f;
            if (extract_pending_host_f32(pending_v, cval)) {
                FastEagerCudaScope scope(ready_v->device_id, true);
                const_buf = alloc_cuda_var(out_shape, ns_float32,
                    ready_v->device_id, out_shape.size() == 0);
                uint32_t raw_u32 = 0;
                std::memcpy(&raw_u32, &cval, sizeof(raw_u32));
                cuda_tier0_fill_scalar(const_buf->mem_ptr, 4, static_cast<uint64_t>(raw_u32), 1);
                if (pending_v == a) eager_a = const_buf.ptr;
                else eager_b = const_buf.ptr;
            }
        }
    }
    if (eager_a->shape == eager_b->shape) {
        if (VarPtr out = try_direct_dispatch_cuda_binary(eager_a, eager_b, static_cast<int>(eager_op)))
            return wrap_binary_out(self, other, std::move(out), no_outer_placement, false);
    }
    Var* inputs[] = {eager_a, eager_b};
    if (auto out = try_eager_cuda_code(out_shape, dtype, inputs, 2,
            {run_eager_binary, static_cast<int>(eager_op)}, "cuda_eager_binary")) {
        return wrap_binary_out(self, other, std::move(out), no_outer_placement, false);
    }
    return nullptr;
}

PyObject* try_eager_scalar_binary(PyObject* self, PyObject* other, int code,
                                  PyObject* const* add_offers, PyObject* const* mul_offers,
                                  PyObject* ext_mutable_key) {
    double val = PyFloat_CheckExact(other) ? PyFloat_AS_DOUBLE(other) : PyLong_AsDouble(other);
    if (val == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        return nullptr;
    }
    if ((code == B_ADD || code == B_RADD) && val == 1.0)
        return nullptr;

    GraphEntryScope entry{true};
    auto* shs = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(shs->has_conj_in_view())) shs->refresh_conj_if_stale();
    Var* a = shs->var;
    const auto dtype = a->dtype();
    bool plain = (dtype == ns_float32 || dtype == ns_float64)
        && a->placement.explicit_backend
        && a->placement.device.backend == BackendId::Cuda;
    if (plain && (code == B_ADD || code == B_RADD))
        plain = !has_any_offer(self, add_offers, 2, ext_mutable_key);
    if (plain && (code == B_MUL || code == B_RMUL))
        plain = !has_any_offer(self, mul_offers, 5, ext_mutable_key);
    if (!plain) return nullptr;

    if (dtype == ns_float32 && a->num == 1 && a->is_finished() && a->is_contiguous()
            && !has_blocking_torch_wrapper_state(self)
            && runtime_flag_cuda_kernel_math() == "strict"
            && std::isfinite(val) && std::isfinite(static_cast<float>(val))) {
        const int scalar_op = (code == B_ADD || code == B_RADD) ? 0
            : (code == B_SUB) ? 1 : (code == B_RSUB) ? 2 : 3;
        Var* inputs[] = {a};
        if (auto out = try_eager_cuda_code(
                a->shape, dtype, inputs, 1,
                {run_eager_binary_scalar, scalar_op, 0, val}, "cuda_eager_binary_scalar")) {
            if (!frontend_placement_request().explicit_backend)
                return make_py_var_typed(Py_TYPE(self), std::move(out), false);
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
        }
    }

    const NanoString op = code < B_SUB ? ns_add : code < B_MUL ? ns_subtract : ns_multiply;
    auto build_scalar = [&]() -> VarPtr {
        VarPtr s;
        if (dtype == ns_float32) {
            float fval = static_cast<float>(val);
            s = make_array(static_cast<const void*>(&fval), {}, ns_float32);
        } else {
            s = make_array(static_cast<const void*>(&val), {}, ns_float64);
        }
        s->set_stop_grad();
        return s;
    };
    if (!frontend_placement_request().explicit_backend) {
        TensorPlacementScope placement_scope(a->placement);
        FrontendPrecisionGuard precision_scope(Py_TYPE(self));
        VarPtr scalar = build_scalar();
        Var* lhs = (code % 2) ? scalar.ptr : a;
        Var* rhs = (code % 2) ? a : scalar.ptr;
        return make_py_var_typed(Py_TYPE(self), make_eager_binary(lhs, rhs, op), true);
    }
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarPtr scalar = build_scalar();
    Var* lhs = (code % 2) ? scalar.ptr : a;
    Var* rhs = (code % 2) ? a : scalar.ptr;
    return to_py_object<VarHolder*>(new VarHolder(make_eager_binary(lhs, rhs, op)));
}

PyObject* try_grad_eager_binary(PyObject* self, PyObject* other, Var* a, Var* b, int code) {
    const NanoString dtype = a->dtype();
    if (accelerator_backend_id() != BackendId::Cuda
            || a->placement.device.backend != BackendId::Cuda
            || (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
            || a->num <= 0 || a->num > kMaxEagerElementwiseNumel || a->shape != b->shape
            || !a->is_finished() || !b->is_finished()
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    const auto eager_op = code < B_SUB ? FastBinaryOp::Add
        : code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
    PyObject* lo = (code % 2) ? other : self;
    PyObject* ro = (code % 2) ? self : other;
    PyObject* eager = cuda_eager_binary(lo, ro, static_cast<int>(eager_op));
    if (!eager) return nullptr;
    if (eager != Py_None) return eager;
    Py_DECREF(eager);
    return nullptr;
}

VarPtr try_training_swiglu_mul(Var* av, Var* bv, PyObject* self, PyObject* other, bool reflected) {
    if (runtime_flag_no_grad() || keep_graph
            || av->placement.device.backend != BackendId::Cuda
            || accelerator_backend_id() != BackendId::Cuda
            || av->num <= 0 || av->shape != bv->shape
            || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire)
            || autograd_node_hooks_active_count.load(std::memory_order_relaxed)
            || saved_tensors_hooks_active_count.load(std::memory_order_relaxed))
        return {};
    auto fused = training_swiglu(av, bv, reflected ? other : self, false);
    if (!fused) fused = training_swiglu(bv, av, reflected ? self : other, true);
    return fused;
}

PyObject* try_eager_truediv(PyObject* self, PyObject* other, bool reflected,
                            PyObject* autocast_order, uint64 binding_thread) {
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !eager_cuda_arith_ready(autocast_order, binding_thread)
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;

    if (Py_TYPE(other) == Py_TYPE(self)) {
        GraphEntryScope entry{true};
        if (has_blocking_torch_wrapper_state(self) || has_blocking_torch_wrapper_state(other))
            return nullptr;
        Var* a = GET_RAW_PTR(VarHolder, self)->var;
        Var* b = GET_RAW_PTR(VarHolder, other)->var;
        if (reflected) std::swap(a, b);
        const bool same_shape = (a->shape == b->shape);
        const bool scalar1 = (a->num == 1 && b->num == 1);
        if (a->dtype() != ns_float32 || b->dtype() != ns_float32
                || a->num <= 0 || a->num > kMaxEagerElementwiseNumel
                || (!same_shape && !scalar1)
                || !a->is_finished() || !b->is_finished()
                || !same_cuda_placement(a, b))
            return nullptr;
        const auto ambient = frontend_placement_request();
        if (ambient.explicit_backend && ambient != a->placement)
            return nullptr;
        const bool no_outer = !ambient.explicit_backend;
        if (same_shape) {
            if (VarPtr out = try_direct_dispatch_cuda_binary(
                    a, b, static_cast<int>(FastBinaryOp::Div))) {
                return wrap_binary_out(self, other, std::move(out), no_outer, false);
            }
            return nullptr;
        }
        const NanoVector& out_shape = (a->shape.size() >= b->shape.size()) ? a->shape : b->shape;
        Var* inputs[] = {a, b};
        if (auto out = try_eager_cuda_code(out_shape, ns_float32, inputs, 2,
                {run_eager_binary, static_cast<int>(FastBinaryOp::Div)}, "cuda_eager_truediv")) {
            return wrap_binary_out(self, other, std::move(out), no_outer, false);
        }
        return nullptr;
    }

    if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
        double val = PyFloat_CheckExact(other) ? PyFloat_AS_DOUBLE(other) : PyLong_AsDouble(other);
        if (val == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            return nullptr;
        }
        if (!std::isfinite(val) || !std::isfinite(static_cast<float>(val)))
            return nullptr;
        GraphEntryScope entry{true};
        if (has_blocking_torch_wrapper_state(self)) return nullptr;
        Var* a = GET_RAW_PTR(VarHolder, self)->var;
        if (a->dtype() == ns_float32 && a->num == 1 && a->is_finished() && a->is_contiguous()
                && a->placement.explicit_backend
                && a->placement.device.backend == BackendId::Cuda) {
            Var* inputs[] = {a};
            const int op_id = reflected ? (PyFloat_CheckExact(other) ? 6 : 5) : 4;
            if (auto out = try_eager_cuda_code(a->shape, ns_float32, inputs, 1,
                    {run_eager_binary_scalar, op_id, 0, val}, "cuda_eager_truediv_scalar")) {
                if (!frontend_placement_request().explicit_backend)
                    return make_py_var_typed(Py_TYPE(self), std::move(out), false);
                PyTensorFrontendScope scope(self, nullptr, 0, false);
                return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
            }
        }
    }
    return nullptr;
}
#endif

PyObject* try_fast_gelu_producer(PyObject* x, Var* var, NanoString own) {
    Op* producer = var->input();
    if (own == ns_float64 || amp_reg
            || accelerator_backend_id() != BackendId::Cuda || !producer
            || construction_target_backend(var) != BackendId::Cuda
            || var->num <= 0 || !var->is_contiguous()
            || (!runtime_flag_no_grad() && !var->is_stop_grad()))
        return nullptr;
    const bool code_output = producer->is_op(op_ids::code());
    auto matmul = code_output ? nullptr : get_op_definition("cublas_matmul", false);
    if (!code_output && !(matmul && producer->is_op(matmul->id)))
        return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    static const auto& source = code_source_token("", gelu_source());
    unique_ptr<VarHolder> out(new VarHolder(
        make_prepared_code(var->shape, own, {var}, &source, {}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* try_fast_half_silu(PyObject* x) {
    if (!runtime_flag_no_grad() || amp_reg || !is_var(x) || kernel_op_registered("tensor.sigmoid"))
        return none();
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* value = holder->var;
    const NanoString dtype = value->dtype();
    if ((dtype != ns_float16 && dtype != ns_bfloat16)
            || construction_target_backend(value) != BackendId::Cuda)
        return none();
    static auto multiply = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    VarPtr wide = make_unary(holder->grad_input(), ns_float32);
    VarPtr sigmoid = make_unary(wide, ns_sigmoid);
    VarPtr product = multiply(wide, sigmoid, ns_multiply);
    return to_py_object<VarHolder*>(new VarHolder(make_unary(product, dtype)));
}

} // namespace cuda_arith
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX)
