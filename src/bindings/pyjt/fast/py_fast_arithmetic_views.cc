#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/composite/code_op.h"
#include "mem/allocator/foreign_allocator.h"
#ifdef IS_ACL
#include "acl_runtime.h"
#endif
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/unary_op.h"
#include "ops/backend_dispatch.h"
#include "ops/composite/array_op.h"
#include "ops/composite/index_op.h"
#include "ops/composite/setitem_op.h"
#include "ops/reindex_op.h"
#include <cmath>
#include <cstring>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

thread_local bool torch_dispatch_mode_active = false;

void set_torch_dispatch_mode_active(bool active) {
    torch_dispatch_mode_active = active;
}

namespace {
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");
auto make_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");
auto make_fast_cat2 = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
} // namespace

namespace {
enum BinaryCode { B_ADD, B_RADD, B_SUB, B_RSUB, B_MUL, B_RMUL, B_TRUEDIV, B_RTRUEDIV, B_MOD, B_COUNT };
binaryfunc binary_slots[B_COUNT] = {};
bool binary_reflected[B_COUNT] = {};
PyObject* mark_cpu_like_fn = nullptr;
// Whether a scalar divisor widens the division, as `_true_division` does on
// every backend but ACL (which has no float64 arithmetic).
bool widen_division = false;
auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");


// Mirror PyTensorFrontendScope's float32 precision policy on the
// `no_outer_placement` fast binary shortcuts so ops created there carry the
// same Float32PrecisionPolicy as sibling Torch frontend ops and stay fusible
// in `count_fuse` (fuser.cc compares `op->float32_precision`).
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

// `_mark_cpu_like`: a result without an explicit placement may still have to
// inherit a CPU residency hint from an operand, which the Python side keeps.
PyObject* mark_like(PyObject* out, PyObject* a, PyObject* b) {
    if (!is_var(out) || GET_RAW_PTR(VarHolder, out)->var->placement.explicit_backend)
        return out;
    PyObjHolder owned(out);
    return PyObject_CallFunctionObjArgs(mark_cpu_like_fn, out, a, b, nullptr);
}

} // namespace

void compat_fast_bind_binary(PyObject* natives, PyObject* mark_cpu_like, bool widen_scalar_division) {
    widen_division = widen_scalar_division;
    if (!PyTuple_Check(natives) || PyTuple_GET_SIZE(natives) != B_COUNT)
        throw std::runtime_error("_compat_fast_bind_binary needs one native per operator");
    for (int i = 0; i < B_COUNT; i++) {
        PyObject* native = PyTuple_GET_ITEM(natives, i);
        binary_slots[i] = nullptr;
        if (Py_TYPE(native) != &PyWrapperDescr_Type) continue;
        auto* descr = (PyWrapperDescrObject*)native;
        const char* name = descr->d_base->name;
        binary_slots[i] = (binaryfunc)descr->d_wrapped;
        binary_reflected[i] = name[0] == '_' && name[1] == '_' && name[2] == 'r';
    }
    Py_XINCREF(mark_cpu_like);
    Py_XDECREF(mark_cpu_like_fn);
    mark_cpu_like_fn = mark_cpu_like;
}

namespace {
// `_true_division` for a floating tensor over a Python float, op for op: the
// quotient is taken in float32 for half precision and float64 for float32 --
// the divisor a 0-d array of that dtype -- and cast back. In Python it built
// those three operators through a `result_type`, two dtype promotions and
// three install-context lookups, 21 us a call; every diffusers ResnetBlock2D
// ends in one (`/ self.output_scale_factor`), 45 a DDPM UNet forward.
PyObject* scalar_division(PyObject* self, PyObject* other, NanoString own, bool reflected = false) {
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* x = holder->var;
    TensorPlacementScope placement_scope(
        x->placement.explicit_backend ? x->placement : current_tensor_placement());
    PyObject* out;
    if (reflected) {
        double value = PyFloat_AS_DOUBLE(other);
        if (own == ns_float64) {
            double one_val = 1.0;
            PyObjHolder one(wrap_like(self, new VarHolder(make_array(
                (const void*)&one_val, {}, ns_float64))));
            if (!one.obj) return nullptr;
            GET_RAW_PTR(VarHolder, one.obj)->stop_grad();
            PyObjHolder inv(binary_slots[B_TRUEDIV](one.obj, self));
            if (!inv.obj || inv.obj == Py_NotImplemented || !is_var(inv.obj))
                return inv.release();
            if (value == 1.0) {
                out = inv.release();
            } else {
                PyObjHolder b(wrap_like(self, new VarHolder(make_array(
                    (const void*)&value, {}, ns_float64))));
                if (!b.obj) return nullptr;
                GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
                out = binary_slots[B_MUL](b.obj, inv.obj);
            }
        } else if (own == ns_float32) {
            float narrow = static_cast<float>(value);
            float one_val = 1.0f;
            PyObjHolder one(wrap_like(self, new VarHolder(make_array(
                (const void*)&one_val, {}, ns_float32))));
            if (!one.obj) return nullptr;
            GET_RAW_PTR(VarHolder, one.obj)->stop_grad();
            PyObjHolder inv(binary_slots[B_TRUEDIV](one.obj, self));
            if (!inv.obj || inv.obj == Py_NotImplemented || !is_var(inv.obj))
                return inv.release();
            if (narrow == 1.0f) {
                out = inv.release();
            } else {
                PyObjHolder b(wrap_like(self, new VarHolder(make_array(
                    (const void*)&narrow, {}, ns_float32))));
                if (!b.obj) return nullptr;
                GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
                out = binary_slots[B_MUL](b.obj, inv.obj);
            }
        } else {
            // Half/BF16 reflected division computes in float32 without reciprocal split.
            float narrow = static_cast<float>(value);
            PyObjHolder a(wrap_like(self, new VarHolder(make_unary(holder->grad_input(), ns_float32))));
            if (!a.obj) return nullptr;
            PyObjHolder b(wrap_like(self, new VarHolder(make_array(
                (const void*)&narrow, {}, ns_float32))));
            if (!b.obj) return nullptr;
            GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
            out = binary_slots[B_TRUEDIV](b.obj, a.obj);
        }
    } else if (own == ns_float64) {
        out = binary_slots[B_TRUEDIV](self, other);
    } else {
        // float32 divides in float32: that is what torch does with a Python
        // float, measured -- `x / 0.28209479177387814` over 20000 float32 `x`
        // matches `x / float32(scale)` bit for bit, and differs from a float64
        // route on 12615 of them. Only half precision widens, to its float32
        // opmath. The float64 route this replaces was also the largest single
        // excess of the elementwise class on a 1/64-rate double part.
        const bool widen = own != ns_float32;
        double value = PyFloat_AS_DOUBLE(other);
        float narrow = (float)value;
        PyObjHolder a;
        PyObject* left = self;
        if (widen) {
            a.assign(wrap_like(self, new VarHolder(make_unary(holder->grad_input(), ns_float32))));
            left = a.obj;
        }
        PyObjHolder b(wrap_like(self, new VarHolder(make_array(
            (const void*)&narrow, {}, ns_float32))));
        // This is a Python literal, not a trainable tensor operand. Native
        // floating ArrayOp defaults must not create a new autograd leaf.
        GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
        out = binary_slots[B_TRUEDIV](left, b.obj);
    }
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    auto* res_holder = GET_RAW_PTR(VarHolder, out);
    if (res_holder->var->dtype() != own) {
        PyObjHolder uncast(out);
        out = wrap_like(self, new VarHolder(make_unary(res_holder->grad_input(), own)));
    }
    return mark_like(out, self, other);
}
} // namespace

// Keep the CUDA coefficient and product in FP32, with one rounding at
// the output. Use ordinary differentiable cast and multiply nodes so the
// fuser and the backward see the same expression as the Python frontend.
PyObject* cuda_half_scalar_product(PyObject* self, PyObject* scalar) {
    if (!is_var(self) || !PyFloat_CheckExact(scalar) || !binary_slots[B_MUL])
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
    PyObjHolder product;
    product.obj = binary_slots[B_MUL](wide.obj, scalar);
    if (!product.obj || !is_var(product.obj)) return product.release();
    auto* result = GET_RAW_PTR(VarHolder, product.obj);
    return wrap_like(self, new VarHolder(make_unary(result->grad_input(), dtype)));
}

// Torch autocast preserves elementwise arithmetic. Restrict this shortcut
// to tensors with identical floating dtype and placement. In particular,
// mixed-device scalar migration and Python number promotion stay in Python.
PyObject* autocast_tensor_binary(PyObject* self, PyObject* other, int code) {
    if (code < B_ADD || code > B_RMUL || !is_var(self) || !is_var(other))
        return none();
    auto* ah = GET_RAW_PTR(VarHolder, self);
    auto* bh = GET_RAW_PTR(VarHolder, other);
    if (PREDICT_BRANCH_NOT_TAKEN(ah->has_conj_in_view())) ah->refresh_conj_if_stale();
    if (PREDICT_BRANCH_NOT_TAKEN(bh->has_conj_in_view())) bh->refresh_conj_if_stale();
    Var* a = ah->var;
    Var* b = bh->var;
    if (a->is_meta || b->is_meta || !is_floating(a->dtype()) || a->dtype() != b->dtype()
            || construction_target_backend(a) != construction_target_backend(b)
            || !a->shape.size() || !b->shape.size())
        return none();
    // Mirror _preserve_autocast_arithmetic, including contraction internals.
    struct ArithmeticScope {
        int saved = amp_reg;
        ArithmeticScope() {
            if ((saved & (amp_prefer16 | amp_prefer_bfloat16)) && !(saved & amp_keep_reduce))
                amp_reg = 0;
        }
        ~ArithmeticScope() { amp_reg = saved; }
    } scope;
    return fast_binary(self, other, code);
}

bool try_eval_host_const_scalar(Var* v, double& out, int depth = 0) {
    if (!v || depth > 6 || v->num != 1 || v->flag(VarFlags::_execution_failed))
        return false;
    auto ver = v->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;
    if (v->is_finished()) {
        if (!v->mem_ptr || !v->allocator || v->allocator->is_cuda()
                || dynamic_cast<const ForeignAllocator*>(v->allocator) != nullptr)
            return false;
        const NanoString dt = v->dtype();
        if (dt == ns_float32) {
            float fv = 0.0f;
            std::memcpy(&fv, v->mem_ptr, sizeof(fv));
            out = static_cast<double>(fv);
            return true;
        }
        if (dt == ns_float64) {
            std::memcpy(&out, v->mem_ptr, sizeof(out));
            return true;
        }
        if (dt == ns_int32) {
            int32_t iv = 0;
            std::memcpy(&iv, v->mem_ptr, sizeof(iv));
            out = static_cast<double>(iv);
            return true;
        }
        if (dt == ns_int64) {
            int64_t iv = 0;
            std::memcpy(&iv, v->mem_ptr, sizeof(iv));
            out = static_cast<double>(iv);
            return true;
        }
        return false;
    }
    Op* op = v->input();
    if (!op || op_has_control_deps(op))
        return false;
    if (op->is_op(op_ids::array())) {
        auto* aop = static_cast<ArrayOp*>(op);
        if (!aop->host_value_known() || !aop->ptr<void>())
            return false;
        const NanoString dt = aop->output->dtype();
        if (dt == ns_float32) {
            float fv = 0.0f;
            std::memcpy(&fv, aop->ptr<void>(), sizeof(fv));
            out = static_cast<double>(fv);
            return true;
        }
        if (dt == ns_float64) {
            std::memcpy(&out, aop->ptr<void>(), sizeof(out));
            return true;
        }
        if (dt == ns_int32) {
            int32_t iv = 0;
            std::memcpy(&iv, aop->ptr<void>(), sizeof(iv));
            out = static_cast<double>(iv);
            return true;
        }
        if (dt == ns_int64) {
            int64_t iv = 0;
            std::memcpy(&iv, aop->ptr<void>(), sizeof(iv));
            out = static_cast<double>(iv);
            return true;
        }
        return false;
    }
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    if (((has_op("clone") && op->is_op(clone_id))
            || (has_op("reshape") && op->is_op(reshape_id)))
            && op->_inputs.size() == 1)
        return try_eval_host_const_scalar(op->inputs().front(), out, depth + 1);
    if (op->is_op(op_ids::broadcast_to())) {
        auto* bc = static_cast<BroadcastToOp*>(op);
        if (bc->inputs().size() == 1 && bc->x && bc->x->num == 1)
            return try_eval_host_const_scalar(bc->x, out, depth + 1);
        return false;
    }
    if (op->is_op(op_ids::unary())) {
        auto* uop = static_cast<UnaryOp*>(op);
        if (!uop->y || !is_floating(uop->y->dtype()))
            return false;
        double x = 0.0;
        if (!try_eval_host_const_scalar(uop->x, x, depth + 1))
            return false;
        if (uop->ns == ns_cast) {
            if (uop->y->dtype() == ns_float32) out = static_cast<double>(static_cast<float>(x));
            else if (uop->y->dtype() == ns_float64) out = x;
            else return false;
            return true;
        }
        if (uop->ns == ns_sqrt) {
            if (x < 0.0) return false;
            out = std::sqrt(x);
            return true;
        }
        if (uop->ns == ns_negative) { out = -x; return true; }
        if (uop->ns == ns_abs) { out = std::fabs(x); return true; }
        if (uop->ns == ns_exp) { out = std::exp(x); return true; }
        if (uop->ns == ns_log) {
            if (x <= 0.0) return false;
            out = std::log(x);
            return true;
        }
        return false;
    }
    if (op->is_op(op_ids::binary())) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (!bop->z || !is_floating(bop->z->dtype()))
            return false;
        double a = 0.0, b = 0.0;
        if (!try_eval_host_const_scalar(bop->x, a, depth + 1)
                || !try_eval_host_const_scalar(bop->y, b, depth + 1))
            return false;
        if (bop->ns == ns_add) { out = a + b; return true; }
        if (bop->ns == ns_subtract) { out = a - b; return true; }
        if (bop->ns == ns_multiply) { out = a * b; return true; }
        if (bop->ns == ns_divide) {
            if (b == 0.0) return false;
            out = a / b;
            return true;
        }
        return false;
    }
    return false;
}

PyObject* fast_binary(PyObject* self, PyObject* other, int code) {
    if (code < 0 || code >= B_COUNT || !binary_slots[code] || !mark_cpu_like_fn
            || !is_var(self))
        return none();
    auto* self_holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(self_holder->has_conj_in_view()))
        self_holder->refresh_conj_if_stale();
    Var* self_var = self_holder->var;
    if (self_var->is_meta) return none();
    NanoString own = self_var->dtype();
    bool division = (code == B_TRUEDIV || code == B_RTRUEDIV);
    bool is_mod = (code == B_MOD);
    if (is_mod && construction_target_backend(self_var) != BackendId::Acl)
        return none();
    bool scalar = false;
    if (is_var(other)) {
        auto* other_holder = GET_RAW_PTR(VarHolder, other);
        if (PREDICT_BRANCH_NOT_TAKEN(other_holder->has_conj_in_view()))
            other_holder->refresh_conj_if_stale();
        Var* sv = self_var;
        Var* ov = other_holder->var;
        if (ov->is_meta || ov->dtype() != own) return none();
        if (is_mod) {
            if (is_uint(own) || own == ns_bool || own.is_complex()) return none();
        } else if (division ? !(is_floating(own) || own.is_complex()) : is_uint(own)) {
            return none();
        }
        // Fold a pending/finished 0-D stop-grad CPU constant scalar expression
        // (e.g. `torch.sqrt(torch.tensor(64.0) * 3)` in DeBERTa) directly into a
        // device-placed 0-D ArrayOp, avoiding JIT_cpu:1 execution, H2D DeviceCopyOp,
        // and enabling ACL ScalarBinaryFold.
        if (!is_mod && is_floating(own) && own == ns_float32
                && !keep_graph && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && sv->shape.size() > 0 && ov->shape.size() == 0 && ov->is_stop_grad()
                && sv->placement.explicit_backend && sv->placement.device.backend != BackendId::Cpu
                && construction_target_backend(ov) == BackendId::Cpu) {
            double sval = 0.0;
            if (try_eval_host_const_scalar(ov, sval) && std::isfinite(sval)) {
                float f32 = static_cast<float>(sval);
                PyTensorFrontendScope scope(self, nullptr, 0, false);
                TensorPlacementScope placement_scope(sv->placement);
                PyObjHolder b(wrap_like(self, new VarHolder(make_array((const void*)&f32, {}, ns_float32))));
                if (!b.obj) return nullptr;
                GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
                PyObject* out = binary_reflected[code]
                    ? binary_slots[code](b.obj, self) : binary_slots[code](self, b.obj);
                if (!out || out == Py_NotImplemented || !is_var(out)) return out;
                return mark_like(out, self, other);
            }
        }
        // Algebraic identity: adding a length-1 IndexOp (always [0], e.g.
        // `torch.arange(1, device=dev) + cumulative_length` in StaticCache)
        // to an integer tensor of identical shape (1,) and backend is a no-op
        // clone that avoids launching two scalar kernels per layer.
        if ((code == B_ADD || code == B_RADD) && runtime_flag_no_grad()
                && own.is_int() && own != ns_bool
                && sv->shape.size() == 1 && sv->num == 1
                && ov->shape.size() == 1 && ov->num == 1
                && construction_target_backend(sv) == construction_target_backend(ov)) {
            auto is_zero_index1 = [](Var* v) {
                if (v->is_finished()) return false;
                Op* p = v->input();
                return p && p->is_op(op_ids::index());
            };
            Var* keep = nullptr;
            if (is_zero_index1(sv)) keep = ov;
            else if (is_zero_index1(ov)) keep = sv;
            if (keep) {
                static auto make_copy_op = op_constructor<VarPtr, Var*>("copy");
                VarPtr copied = make_copy_op(keep);
                copied->set_stop_grad();
                PyObject* out = wrap_like(self, new VarHolder(copied.ptr));
                return mark_like(out, self, other);
            }
        }
    } else if (division) {
        // A float scalar division with a floating tensor, built with the same
        // opmath rules as `_true_division`. Non-float64 uses float32 opmath.
        if ((code != B_TRUEDIV && code != B_RTRUEDIV)
                || (!widen_division && own == ns_float64)
                || !PyFloat_CheckExact(other) || !is_floating(own)
                || !binary_slots[B_TRUEDIV]
                || (code == B_RTRUEDIV && !binary_slots[B_MUL]))
            return none();
        return scalar_division(self, other, own, code == B_RTRUEDIV);
    } else if (PyFloat_CheckExact(other)) {
        if (is_mod || !is_floating(own)) return none();
        scalar = true;
    } else if (PyLong_CheckExact(other)) {
        if (is_mod) {
            if (own != ns_int64 && own != ns_int32) return none();
        } else if (!is_floating(own) && !(own.is_int() && !is_uint(own) && own != ns_bool)
                && own != ns_uint8) {
            return none();
        }
        // Build int64 Python scalar directly as a 0-D int64 ArrayOp so Jittor
        // never truncates >2^31 literals to int32 or emits int32->bcast->cast(int64).
        if (own == ns_int64) {
            int overflow = 0;
            long long val = PyLong_AsLongLongAndOverflow(other, &overflow);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return none();
            }
            if (overflow || (is_mod && val == 0))
                return none();
            int64_t v64 = static_cast<int64_t>(val);
            Var* sv = GET_RAW_PTR(VarHolder, self)->var;
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            TensorPlacementScope placement_scope(
                sv->placement.explicit_backend ? sv->placement : current_tensor_placement());
            PyObjHolder b(wrap_like(self, new VarHolder(make_array((const void*)&v64, {}, ns_int64))));
            if (!b.obj) return nullptr;
            GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
            PyObject* out = binary_reflected[code]
                ? binary_slots[code](b.obj, self) : binary_slots[code](self, b.obj);
            if (!out || out == Py_NotImplemented || !is_var(out)) return out;
            return mark_like(out, self, other);
        }
        if (is_mod) {
            int overflow = 0;
            long long val = PyLong_AsLongLongAndOverflow(other, &overflow);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return none();
            }
            if (overflow || val == 0
                    || val < static_cast<long long>(std::numeric_limits<int32_t>::min())
                    || val > static_cast<long long>(std::numeric_limits<int32_t>::max()))
                return none();
        }
        scalar = true;
    } else {
        return none();
    }
    PyObject* out = binary_reflected[code]
        ? binary_slots[code](other, self) : binary_slots[code](self, other);
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    if (scalar) {
        // A scalar of these kinds leaves the tensor's dtype, as torch promotes.
        Var* result = GET_RAW_PTR(VarHolder, out)->var;
        if (result->dtype() != own) {
            PyObjHolder uncast(out);
            out = wrap_like(self, new VarHolder(make_unary(result, own)));
        }
    }
    return mark_like(out, self, other);
}

namespace {

PyObject* eager_rope_provider = nullptr;
PyObject* eager_rope_supports = nullptr;
PyObject* eager_rope_source = nullptr;

#if PY_VERSION_HEX >= 0x03090000
inline PyObject* call_method_fallback(PyObject* fn, PyObject* self,
                                      PyObject* const* args, Py_ssize_t n, PyObject* kwnames);

PyObject* eager_autocast_order = nullptr;
uint64 eager_binding_thread = 0;
PyObject* eager_binary_fallback[6] = {};

#if defined(IS_CUDA) && !defined(IS_COREX)
void run_eager_binary_scalar(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_binary_scalar_f32(
        static_cast<int>(kernel.first),
        inputs[0]->ptr<float>(),
        static_cast<float>(kernel.scalar),
        out->ptr<float>(),
        out->num);
}
#endif
PyObject* eager_copy_fallback = nullptr;
PyObject* eager_inplace_fallback[9] = {};
PyObject* eager_getitem_fallback = nullptr;
PyObject* eager_mean_fallback = nullptr;
bool eager_mean_checked = false;
PyObject* eager_sum_fallback = nullptr;
bool eager_sum_checked = false;
PyObject* eager_graph_replay_state = nullptr;
PyObject* eager_core_dict = nullptr;
PyObject* eager_orig_fast_getitem = nullptr;
PyObject* stack_attr_key = nullptr;
PyObject* fast_getitem_key = nullptr;
PyObject* ext_mutable_key = nullptr;
PyObject* cat_dim_key = nullptr;
PyObject* alpha_kw_key = nullptr;
PyObject* rotate_half_key = nullptr;
PyObject* rope_sin_key = nullptr;
PyObject* add_offers[2] = {};
PyObject* mul_offers[5] = {};
auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

inline void install_eager_mean_if_ready();

void replace_reference(PyObject*& slot, PyObject* value) {
    Py_INCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

bool eager_cuda_arithmetic(PyObject* autocast_order, uint64 thread) {
    return runtime_flag_no_grad() && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && accelerator_backend_id() == BackendId::Cuda;
}

PyObject* arithmetic_offer(PyObject* tensor, PyObject* key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    return dict && *dict ? PyDict_GetItem(*dict, key) : nullptr;
}

inline bool has_any_offer(PyObject* tensor, PyObject* const* keys, size_t count) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    if (!dict || !*dict) return false;
    PyObject* d = *dict;
    Py_ssize_t sz = PyDict_GET_SIZE(d);
    if (sz == 0) return false;
    if (sz == 1 && ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) != nullptr)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (PyDict_GetItem(d, keys[i]) != nullptr) return true;
    return false;
}

bool same_accelerator_placement(const Var* a, const Var* b) {
    const auto backend = accelerator_backend_id();
    return a->placement.explicit_backend && b->placement.explicit_backend
        && a->placement.device.backend == backend
        && b->placement.device.backend == backend
        && a->device_id == b->device_id;
}

bool eager_rocm_arithmetic() {
#ifdef IS_ROCM
    return runtime_flag_no_grad() && !keep_graph && !amp_reg && runtime_use_cuda()
        && accelerator_backend_id() == BackendId::Rocm
        && PyThreadState_GetID(PyThreadState_Get()) == eager_binding_thread
        && !PyList_GET_SIZE(eager_autocast_order)
        && !graph_capture_active() && !state_capture_active() && !step_trace_active();
#else
    return false;
#endif
}

PyObject* rocm_rope_checks = nullptr;
PyObject* rocm_cat_checks = nullptr;
PyObject* rocm_cat_provider = nullptr;
PyObject* rocm_cat_supports = nullptr;
PyObject* rocm_cat_slots = nullptr;
unsigned int rocm_cat_type_version = 0;
bool rocm_cat_type_match(PyObject* obj) {
    auto* type = Py_TYPE(obj);
    auto** dict = _PyObject_GetDictPtr(obj);
    bool empty = !dict || !*dict || !PyDict_GET_SIZE(*dict);
    if (empty && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && rocm_cat_type_version == type->tp_version_tag) return true;
    if (!rocm_cat_slots) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rocm_cat_slots); ++i) {
        auto* slot = PyTuple_GET_ITEM(rocm_cat_slots, i);
        auto* name = PyTuple_GET_ITEM(slot, 0);
        auto* expected = PyTuple_GET_ITEM(slot, 1);
        if (!empty && PyDict_GetItem(*dict, name)) return false;
        auto* actual = _PyType_Lookup(type, name);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
    }
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        rocm_cat_type_version = type->tp_version_tag;
    return true;
}
bool owners_match(PyObject* checks) {
    if (!checks) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        auto* row = PyTuple_GET_ITEM(checks, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1))
                != PyTuple_GET_ITEM(row, 2)) return false;
    }
    return true;
}

bool rocm_rope_owners_match() { return owners_match(rocm_rope_checks); }

PyObject* eager_rope_rms_tag_impl = nullptr;
PyObject* eager_rope_allowed_pair = nullptr;
PyObject* eager_rms_norm_src_dict = nullptr;
PyObject* eager_parallel_planner_cv = nullptr;
bool eager_rope_companion_probed = false;
uint64_t eager_rope_epoch = 0;
uint8_t eager_rope_mode = 0; // 0 = blocked, 1 = sole, 2 = pair (provider + rms_or_tag)

void probe_rope_companion() {
    if (eager_rope_companion_probed) return;
    eager_rope_companion_probed = true;
    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return;
    PyObject* rms_mod = PyDict_GetItemString(mods, "jittor.backends.cuda.kernels.nn.rms_norm_cuda");
    if (rms_mod) {
        PyObject* md = PyModule_GetDict(rms_mod);
        if (md) {
            PyObject* fn = PyDict_GetItemString(md, "_neox_rope_rms_or_tag_cuda");
            if (fn) {
                PyObject* unwrapped = PyObject_GetAttrString(fn, "__wrapped__");
                if (unwrapped) {
                    replace_reference(eager_rope_rms_tag_impl, unwrapped);
                    Py_DECREF(unwrapped);
                } else {
                    PyErr_Clear();
                    replace_reference(eager_rope_rms_tag_impl, fn);
                }
            }
            PyObject* src_dict = PyDict_GetItemString(md, "_RMS_NORM_SRC");
            if (src_dict && PyDict_CheckExact(src_dict))
                replace_reference(eager_rms_norm_src_dict, src_dict);
        }
    }
    PyObject* pl_mod = PyDict_GetItemString(mods, "jittor.nn.functional._parallel_linear");
    if (pl_mod) {
        PyObject* pd = PyModule_GetDict(pl_mod);
        PyObject* cv = pd ? PyDict_GetItemString(pd, "_PLANNER") : nullptr;
        if (cv) replace_reference(eager_parallel_planner_cv, cv);
    }
}

bool rope_rms_or_tag_declines(const Var* xv) {
    const NanoString dt = xv->dtype();
    if (dt != ns_bfloat16 && dt != ns_float16) return true;
    const int nd = static_cast<int>(xv->shape.size());
    if (dt == ns_bfloat16 && nd == 4 && xv->shape[3] == 64) return false;
    if (!xv->is_finished()) {
        if (!eager_rms_norm_src_dict || PyDict_GET_SIZE(eager_rms_norm_src_dict) != 0)
            return false;
    }
    const int64 hidden = (nd >= 2) ? xv->shape[nd - 1] : 0;
    if (hidden >= 16 && hidden <= 512 && (hidden % 16) == 0) {
        if (!eager_parallel_planner_cv) {
            PyObject* mods = PyImport_GetModuleDict();
            PyObject* pl_mod = mods
                ? PyDict_GetItemString(mods, "jittor.nn.functional._parallel_linear") : nullptr;
            if (pl_mod) {
                PyObject* pd = PyModule_GetDict(pl_mod);
                PyObject* cv = pd ? PyDict_GetItemString(pd, "_PLANNER") : nullptr;
                if (cv) replace_reference(eager_parallel_planner_cv, cv);
            }
        }
        if (eager_parallel_planner_cv) {
            PyObject* val = nullptr;
            if (PyContextVar_Get(eager_parallel_planner_cv, Py_None, &val) < 0) {
                PyErr_Clear();
                return false;
            }
            const bool active = (val != nullptr && val != Py_None);
            Py_XDECREF(val);
            if (active) return false;
        }
    }
    return true;
}

inline PyObject* k_rotate_half_src() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_src");
    return k;
}
inline PyObject* k_rotate_half_stamp() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_stamp");
    return k;
}
inline PyObject* k_rotate_half_no_grad() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_no_grad");
    return k;
}
inline PyObject* k_rope_sin() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rope_sin");
    return k;
}
inline PyObject* k_rope_sin_stamp() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rope_sin_stamp");
    return k;
}

bool rope_check_u64_item(PyObject* item, uint64 expected) {
    if (!PyLong_CheckExact(item)) return false;
    unsigned long long val = PyLong_AsUnsignedLongLong(item);
    if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return static_cast<uint64>(val) == expected;
}

inline Var* rope_strip_broadcast(Var* v) {
    while (v && !v->is_finished()) {
        Op* op = v->input();
        if (!op || !op->is_op(op_ids::broadcast_to()) || op->_inputs.empty())
            break;
        auto* bcast = static_cast<BroadcastToOp*>(op);
        Var* src = op->input(0);
        if (!src || src->shape.size() > v->shape.size())
            break;
        const uint32 inserted = bcast->bcast_mask & ~bcast->keepdims_mask;
        const uint32 pad = static_cast<uint32>(v->shape.size() - src->shape.size());
        if ((inserted >> pad) != 0)
            break;
        v = src;
    }
    return v;
}

bool rope_var_matches_sin(Var* v, Var* sin_v, const NanoVector& out_shape) {
    if (!v || !sin_v) return false;
    if (v == sin_v) return true;
    if (!v->is_finished() || !sin_v->is_finished()
            || v->dtype() != sin_v->dtype()
            || !v->mem_ptr || v->mem_ptr != sin_v->mem_ptr
            || !v->shares_allocation_with(sin_v))
        return false;
    const size_t on = out_shape.size();
    const size_t vn = v->shape.size();
    const size_t sn = sin_v->shape.size();
    if (vn > on || sn > on) return false;
    const size_t v_pad = on - vn;
    const size_t s_pad = on - sn;
    for (size_t d = 0; d < on; ++d) {
        const int64 od = out_shape[d];
        const int64 vd = (d < v_pad) ? 1 : v->shape[d - v_pad];
        const int64 sd = (d < s_pad) ? 1 : sin_v->shape[d - s_pad];
        if ((vd != 1 && vd != od) || (sd != 1 && sd != od))
            return false;
        if (od <= 1) continue;
        const int64 vs = (vd <= 1) ? 0 : v->storage_stride(d - v_pad);
        const int64 ss = (sd <= 1) ? 0 : sin_v->storage_stride(d - s_pad);
        if (vs != ss) return false;
    }
    return true;
}

bool set_rotate_half_tags(PyObject* rotated_obj, PyObject* source_obj, bool mark_no_grad) {
    PyObject* k_src = k_rotate_half_src();
    PyObject* k_stamp = k_rotate_half_stamp();
    if (!k_src || !k_stamp) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return false;
    }
    if (PyObject_SetAttr(rotated_obj, k_src, source_obj) < 0) return false;
    auto* rot_h = GET_RAW_PTR(VarHolder, rotated_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, source_obj);
    PyObjHolder stamp(Py_BuildValue(
        "(KKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rot_h->var)),
        static_cast<unsigned long long>(rot_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(src_h->var)),
        static_cast<unsigned long long>(src_h->autograd_version())));
    if (!stamp.obj) return false;
    if (PyObject_SetAttr(rotated_obj, k_stamp, stamp.obj) < 0) return false;
    if (mark_no_grad) {
        PyObject* k_ng = k_rotate_half_no_grad();
        if (!k_ng) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return false;
        }
        if (PyObject_SetAttr(rotated_obj, k_ng, Py_True) < 0) return false;
    }
    return true;
}

bool set_rope_sin_tags(PyObject* result_obj, PyObject* src_obj,
                       PyObject* sin_obj, PyObject* rot_obj) {
    PyObject* k_sin = k_rope_sin();
    PyObject* k_stamp = k_rope_sin_stamp();
    if (!k_sin || !k_stamp) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return false;
    }
    PyObjHolder offer(PyTuple_Pack(2, src_obj, sin_obj));
    if (!offer.obj) return false;
    if (PyObject_SetAttr(result_obj, k_sin, offer.obj) < 0) return false;
    auto* res_h = GET_RAW_PTR(VarHolder, result_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    auto* sin_h = GET_RAW_PTR(VarHolder, sin_obj);
    auto* rot_h = GET_RAW_PTR(VarHolder, rot_obj);
    PyObjHolder stamp(Py_BuildValue(
        "(KKKKKKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res_h->var)),
        static_cast<unsigned long long>(res_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(src_h->var)),
        static_cast<unsigned long long>(src_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sin_h->var)),
        static_cast<unsigned long long>(sin_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rot_h->var)),
        static_cast<unsigned long long>(rot_h->autograd_version())));
    if (!stamp.obj) return false;
    return PyObject_SetAttr(result_obj, k_stamp, stamp.obj) >= 0;
}

bool check_rotate_half_stamp_4(PyObject* rot_obj, PyObject* src_obj, Var* rot_v, Var* src_v,
                               bool& has_stamp_out) {
    has_stamp_out = false;
    PyObject* k_stamp = k_rotate_half_stamp();
    PyObject* raw_st = (rot_obj && k_stamp) ? arithmetic_offer(rot_obj, k_stamp) : nullptr;
    if (!raw_st) return true;
    has_stamp_out = true;
    if (!src_obj || !PyTuple_CheckExact(raw_st) || PyTuple_GET_SIZE(raw_st) != 4)
        return false;
    auto* rot_h = GET_RAW_PTR(VarHolder, rot_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    return rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 0), reinterpret_cast<uintptr_t>(rot_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 1), rot_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 2), reinterpret_cast<uintptr_t>(src_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 3), src_h->autograd_version());
}

bool check_rope_sin_stamp_8(PyObject* sin_term_obj, PyObject* src_obj, PyObject* sin_obj,
                            Var* st_v, Var* src_v, Var* sin_v, Var* rot_in,
                            bool require_stamp, bool& has_stamp_out) {
    has_stamp_out = false;
    PyObject* k_stamp = k_rope_sin_stamp();
    PyObject* raw_st = (sin_term_obj && k_stamp) ? arithmetic_offer(sin_term_obj, k_stamp) : nullptr;
    if (!raw_st) return !require_stamp;
    has_stamp_out = true;
    if (!PyTuple_CheckExact(raw_st) || PyTuple_GET_SIZE(raw_st) != 8)
        return false;
    auto* st_h = GET_RAW_PTR(VarHolder, sin_term_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    auto* sin_h = GET_RAW_PTR(VarHolder, sin_obj);
    const uint64 rot_ver = rot_in->autograd_alias ? *rot_in->autograd_alias->version : 0;
    return rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 0), reinterpret_cast<uintptr_t>(st_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 1), st_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 2), reinterpret_cast<uintptr_t>(src_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 3), src_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 4), reinterpret_cast<uintptr_t>(sin_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 5), sin_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 6), reinterpret_cast<uintptr_t>(rot_in))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 7), rot_ver);
}

bool invoke_concat_ok_callback(PyObject* concat_ok_cb, PyObject* rot_obj,
                               Var* rot_v, PyObject* src_obj) {
    if (!concat_ok_cb || concat_ok_cb == Py_None || !src_obj) return false;
    PyObjHolder rot_tmp;
    PyObject* rot_arg = rot_obj;
    if (!rot_arg) {
        PyTensorFrontendScope scope(src_obj);
        rot_tmp.assign(to_py_object<VarHolder*>(new VarHolder(rot_v)));
        if (!rot_tmp.obj) return false;
        rot_arg = rot_tmp.obj;
    }
    PyObjHolder pair(PyTuple_Pack(2, rot_arg, src_obj));
    if (!pair.obj) return false;
    Py_INCREF(concat_ok_cb);
    PyObjHolder cb_hold(concat_ok_cb);
    PyObjHolder res(PyObject_CallFunctionObjArgs(cb_hold.obj, pair.obj, nullptr));
    if (!res.obj) return false;
    const int truth = PyObject_IsTrue(res.obj);
    return truth > 0;
}

inline Op* rope_pending_producer(Var* v) {
    return (v && !v->is_finished()) ? v->input() : nullptr;
}

bool rope_read_int_scalar(Var* v, int64& out) {
    v = rope_strip_broadcast(v);
    if (!v || v->num != 1 || v->flag(VarFlags::_execution_failed) || !v->is_contiguous())
        return false;
    auto ver = v->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;
    const void* raw = nullptr;
    if (Op* prod = rope_pending_producer(v)) {
        if (!prod->is_op(op_ids::array())) return false;
        auto* arr = static_cast<ArrayOp*>(prod);
        if (!arr->host_value_known()) return false;
        raw = arr->ptr<void>();
    } else if (v->is_finished() && v->mem_ptr && v->allocator && !v->allocator->is_cuda()
               && dynamic_cast<const ForeignAllocator*>(v->allocator) == nullptr) {
        raw = v->mem_ptr;
    } else {
        return false;
    }
    if (!raw) return false;
    if (v->dtype() == ns_int32) {
        int32_t val = 0;
        std::memcpy(&val, raw, sizeof(val));
        out = static_cast<int64>(val);
        return true;
    }
    if (v->dtype() == ns_int64) {
        int64_t val = 0;
        std::memcpy(&val, raw, sizeof(val));
        out = static_cast<int64>(val);
        return true;
    }
    return false;
}

bool rope_read_int32_pair(Var* v, int32_t& a, int32_t& b) {
    if (!v || v->shape.size() != 1 || v->shape[0] != 2 || v->dtype() != ns_int32
            || v->flag(VarFlags::_execution_failed) || !v->is_contiguous())
        return false;
    auto ver = v->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;
    const void* raw = nullptr;
    if (Op* prod = rope_pending_producer(v)) {
        if (!prod->is_op(op_ids::array())) return false;
        auto* arr = static_cast<ArrayOp*>(prod);
        if (!arr->host_value_known()) return false;
        raw = arr->ptr<void>();
    } else if (v->is_finished() && v->mem_ptr && v->allocator && !v->allocator->is_cuda()
               && dynamic_cast<const ForeignAllocator*>(v->allocator) == nullptr) {
        raw = v->mem_ptr;
    } else {
        return false;
    }
    if (!raw) return false;
    int32_t pair[2] = {0, 0};
    std::memcpy(pair, raw, sizeof(pair));
    a = pair[0];
    b = pair[1];
    return true;
}

bool rope_setitem_covers_half_slice(const SetitemOp* sop, const NanoVector& full_shape,
                                    int64 expected_start, int64 expected_stop) {
    if (!sop || sop->op != ns_void || sop->has_const_val || sop->_inputs.size() != 2)
        return false;
    const VarSlices& vs = sop->vs;
    if (vs.n != 4 || full_shape.size() != 4) return false;
    for (int d = 0; d < 4; ++d) {
        const VarSlice& item = vs.slices[d];
        if (!item.is_slice()) return false;
        const Slice& sl = item.slice;
        const int64 step = (sl.mask & 4) ? 1 : sl.step;
        if (step != 1) return false;
        const int64 dim_len = full_shape[d];
        int64 b = (sl.mask & 1) ? 0 : sl.start;
        int64 e = (sl.mask & 2) ? dim_len : sl.stop;
        if (b < 0) b += dim_len;
        if (e < 0) e += dim_len;
        if (b < 0) b = 0;
        if (e > dim_len) e = dim_len;
        if (d < 3) {
            if (b != 0 || e != dim_len) return false;
        } else {
            if (b != expected_start || e != expected_stop) return false;
        }
    }
    return true;
}

bool validate_setitem_rotate_half(Op* rot_op, Var* src_v,
                                  Var* neg_v_opt = nullptr, Var* pos_v_opt = nullptr) {
    static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
    if (!has_op("setitem") || !rot_op || !rot_op->is_op(setitem_id)
            || !src_v || src_v->shape.size() != 4)
        return false;
    const int64 half = src_v->shape[3] / 2;
    if (half <= 0 || half * 2 != src_v->shape[3]) return false;
    const auto* outer = static_cast<const SetitemOp*>(rot_op);
    if (!rope_setitem_covers_half_slice(outer, src_v->shape, half, 2 * half))
        return false;
    Var* prev_v = rot_op->input(0);
    Var* val_pos = rot_op->input(1);
    Op* prev_op = rope_pending_producer(prev_v);
    if (!prev_op || !prev_op->is_op(setitem_id)) return false;
    const auto* inner = static_cast<const SetitemOp*>(prev_op);
    if (!rope_setitem_covers_half_slice(inner, src_v->shape, 0, half))
        return false;
    Var* base_v = prev_op->input(0);
    Var* val_neg = prev_op->input(1);
    if (!base_v || !val_neg || !val_pos || base_v->shape != src_v->shape
            || base_v->dtype() != src_v->dtype()
            || val_neg->dtype() != src_v->dtype()
            || val_pos->dtype() != src_v->dtype())
        return false;
    auto strip_contig = [](Var* v) -> Var* {
        if (v && !v->is_finished()) {
            static const OpId contiguous_id = has_op("contiguous") ? get_op_id("contiguous") : OpId{};
            Op* op = v->input();
            if (has_op("contiguous") && op && op->is_op(contiguous_id)
                    && op->_inputs.size() == 1
                    && (runtime_flag_no_grad() || (!v->is_stop_grad() && !op->is_stop_grad())))
                return op->input(0);
        }
        return v;
    };
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()) {
        if (rot_op->is_stop_grad() || prev_op->is_stop_grad() || prev_v->is_stop_grad()
                || val_neg->is_stop_grad() || val_pos->is_stop_grad())
            return false;
    }
    Var* src_neg = strip_contig(val_neg);
    Var* src_pos = strip_contig(val_pos);
    if (!src_neg || !src_pos
            || src_neg->dtype() != src_v->dtype()
            || src_pos->dtype() != src_v->dtype())
        return false;
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()) {
        if (src_neg->is_stop_grad() || src_pos->is_stop_grad())
            return false;
    }
    if (neg_v_opt && pos_v_opt && src_neg == neg_v_opt && src_pos == pos_v_opt)
        return true;
    VarPtr matched = matching_rotate_half_source_owned(src_neg, src_pos, 3);
    return matched && matched.ptr == src_v;
}

bool rope_check_fused_reindex(const ReindexOp* re, const NanoVector& full_shape,
                              int32_t expected_lo, int32_t expected_hi) {
    if (!re || !re->x || re->wrap_neg || re->shape != full_shape) return false;
    if (re->indexes.size() != 4
            || re->indexes[0] != "i0" || re->indexes[1] != "i1"
            || re->indexes[2] != "i2" || re->indexes[3] != "i3-@e0(0)")
        return false;
    if (re->overflow_conditions.size() != 2
            || re->overflow_conditions[0] != "i3<@e0(0)"
            || re->overflow_conditions[1] != "i3>=@e0(1)")
        return false;
    if (re->extras.size() != 1) return false;
    int32_t b0 = 0, b1 = 0;
    return rope_read_int32_pair(re->extras[0], b0, b1)
        && b0 == expected_lo && b1 == expected_hi;
}

bool validate_ternary_rotate_half(Op* ternary_op, Var* src_v,
                                  Var* neg_v_opt = nullptr, Var* pos_v_opt = nullptr) {
    static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
    if (!has_op("ternary") || !ternary_op || !ternary_op->is_op(ternary_id)
            || ternary_op->_inputs.size() != 3 || !src_v || src_v->shape.size() != 4)
        return false;
    const int64 half = src_v->shape[3] / 2;
    if (half <= 0 || half * 2 != src_v->shape[3] || 2 * half > INT32_MAX) return false;
    // 1) Condition must be `jt.index(out_shape, 3) < half`
    Op* cond_op = rope_pending_producer(ternary_op->input(0));
    if (!cond_op || !cond_op->is_op(op_ids::binary()) || cond_op->ns != ns_less
            || cond_op->_inputs.size() != 2)
        return false;
    Var* cl = rope_strip_broadcast(cond_op->input(0));
    Op* idx_op = rope_pending_producer(cl);
    if (!idx_op || !idx_op->is_op(op_ids::index())
            || static_cast<IndexOp*>(idx_op)->dim != 3
            || (cl->dtype() != ns_int32 && cl->dtype() != ns_int64)
            || cl->shape != src_v->shape)
        return false;
    int64 bound_val = 0;
    if (!rope_read_int_scalar(cond_op->input(1), bound_val) || bound_val != half)
        return false;
    // 2) True branch: unary(negative, reindex(upper, [0, half)))
    Op* p0_op = rope_pending_producer(ternary_op->input(1));
    if (!p0_op || !p0_op->is_op(op_ids::unary()) || p0_op->ns != ns_negative
            || p0_op->_inputs.size() != 1)
        return false;
    Op* p0_re_base = rope_pending_producer(p0_op->input(0));
    if (!p0_re_base || !p0_re_base->is_op(op_ids::reindex()) || p0_re_base->_inputs.empty())
        return false;
    const auto* p0_re = static_cast<const ReindexOp*>(p0_re_base);
    if (!rope_check_fused_reindex(p0_re, src_v->shape, 0, static_cast<int32_t>(half)))
        return false;
    // 3) False branch: reindex(lower, [half, 2 * half))
    Op* p1_re_base = rope_pending_producer(ternary_op->input(2));
    if (!p1_re_base || !p1_re_base->is_op(op_ids::reindex()) || p1_re_base->_inputs.empty())
        return false;
    const auto* p1_re = static_cast<const ReindexOp*>(p1_re_base);
    if (!rope_check_fused_reindex(p1_re, src_v->shape,
                                  static_cast<int32_t>(half), static_cast<int32_t>(2 * half)))
        return false;
    if (ternary_op->input(1)->dtype() != src_v->dtype()
            || ternary_op->input(2)->dtype() != src_v->dtype()
            || p0_op->input(0)->dtype() != src_v->dtype()
            || p0_re->x->dtype() != src_v->dtype()
            || p1_re->x->dtype() != src_v->dtype())
        return false;
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()) {
        if (ternary_op->is_stop_grad()
                || ternary_op->input(1)->is_stop_grad()
                || ternary_op->input(2)->is_stop_grad()
                || p0_op->is_stop_grad()
                || p0_op->input(0)->is_stop_grad()
                || p0_re_base->is_stop_grad()
                || p1_re_base->is_stop_grad()
                || p0_re->x->is_stop_grad()
                || p1_re->x->is_stop_grad())
            return false;
    }
    // 4) Slice inputs match the caller operands (when supplied) and src_v
    if (neg_v_opt && pos_v_opt) {
        Op* neg_op = rope_pending_producer(neg_v_opt);
        if (!neg_op || !neg_op->is_op(op_ids::unary()) || neg_op->ns != ns_negative
                || neg_op->_inputs.empty())
            return false;
        if (p0_re->x != neg_op->input(0) || p1_re->x != pos_v_opt)
            return false;
        return true;
    }
    VarPtr matched = matching_rotate_half_slices_owned(p0_re->x, p1_re->x, 3);
    return matched && matched.ptr == src_v;
}

bool validate_rotate_half_producer(Var* rot_v, Var* src_v, PyObject* rot_obj,
                                   PyObject* src_obj, bool require_stamp_for_opaque,
                                   bool allow_python_opaque_producers = false,
                                   PyObject* concat_ok_cb = nullptr) {
    if (!rot_v || !src_v || rot_v->is_finished() || rot_v->shape != src_v->shape)
        return false;
    Op* rot_op = rot_v->input();
    if (!rot_op) return false;
    bool has_stamp = false;
    if (!check_rotate_half_stamp_4(rot_obj, src_obj, rot_v, src_v, has_stamp))
        return false;
    static const OpId concat_id = has_op("concat") ? get_op_id("concat") : OpId{};
    static const OpId mapped_concat_id = has_op("mapped_concat") ? get_op_id("mapped_concat") : OpId{};
    static const OpId fast_cat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
    const bool is_fast_cat2_op = has_op("fast_cat2") && rot_op->is_op(fast_cat2_id);
    if (rot_op->_inputs.size() == 2
            && ((has_op("concat") && rot_op->is_op(concat_id))
                || (has_op("mapped_concat") && rot_op->is_op(mapped_concat_id))
                || is_fast_cat2_op)) {
        Var* r_neg = rot_op->input(0);
        Var* r_pos = rot_op->input(1);
        if (!r_neg || !r_pos || r_neg->shape != r_pos->shape
                || r_neg->shape.size() != 4 || r_neg->shape[3] * 2 != src_v->shape[3])
            return false;
        if (!runtime_flag_no_grad() && !src_v->is_stop_grad()
                && (rot_v->is_stop_grad() || rot_op->is_stop_grad()))
            return false;
        VarPtr matched = (is_fast_cat2_op && is_fast_cat2_neg_a_dim(rot_op, 3))
            ? matching_rotate_half_slices_owned(r_neg, r_pos, 3)
            : matching_rotate_half_source_owned(r_neg, r_pos, 3);
        return matched && matched.ptr == src_v;
    }
    if (rot_op->is_op(op_ids::code())) {
        if (require_stamp_for_opaque && !has_stamp) return false;
        auto* code_op = static_cast<CodeOp*>(rot_op);
        if (code_op->prepared_cuda_source != &rotate_half_code_token()
                || !concat_selector_unchanged() || rot_op->_inputs.size() != 1
                || rot_op->input(0) != src_v)
            return false;
        if (concat_ok_cb && concat_ok_cb != Py_None) {
            VarPtr rot_pin(rot_v);
            VarPtr src_pin(src_v);
            if (!invoke_concat_ok_callback(concat_ok_cb, rot_obj, rot_v, src_obj))
                return false;
            if (rot_obj && GET_RAW_PTR(VarHolder, rot_obj)->var != rot_v) return false;
            if (src_obj && GET_RAW_PTR(VarHolder, src_obj)->var != src_v) return false;
            bool has_st2 = false;
            return !rot_v->is_finished() && rot_v->input() == rot_op
                && rot_v->shape == src_v->shape
                && check_rotate_half_stamp_4(rot_obj, src_obj, rot_v, src_v, has_st2)
                && (!require_stamp_for_opaque || has_st2);
        }
        if (accelerator_backend_id() == BackendId::Rocm)
            return rocm_rope_owners_match();
        return !kernel_op_registered("tensor.concat");
    }
    if (allow_python_opaque_producers) {
        static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
        static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
        const bool is_setitem_cat = has_op("setitem") && rot_op->is_op(setitem_id);
        const bool is_ternary_cat = has_op("ternary") && rot_op->is_op(ternary_id);
        if (is_setitem_cat || is_ternary_cat) {
            if (require_stamp_for_opaque && !has_stamp) return false;
            if (!concat_selector_unchanged()) return false;
            if (is_setitem_cat) {
                if (!validate_setitem_rotate_half(rot_op, src_v))
                    return false;
            } else if (!validate_ternary_rotate_half(rot_op, src_v)) {
                return false;
            }
            if (concat_ok_cb && concat_ok_cb != Py_None) {
                VarPtr rot_pin(rot_v);
                VarPtr src_pin(src_v);
                if (!invoke_concat_ok_callback(concat_ok_cb, rot_obj, rot_v, src_obj))
                    return false;
                if (rot_obj && GET_RAW_PTR(VarHolder, rot_obj)->var != rot_v) return false;
                if (src_obj && GET_RAW_PTR(VarHolder, src_obj)->var != src_v) return false;
                bool has_st2 = false;
                return !rot_v->is_finished() && rot_v->input() == rot_op
                    && rot_v->shape == src_v->shape
                    && check_rotate_half_stamp_4(rot_obj, src_obj, rot_v, src_v, has_st2)
                    && (!require_stamp_for_opaque || has_st2);
            }
            if (accelerator_backend_id() == BackendId::Rocm)
                return rocm_rope_owners_match();
            return !kernel_op_registered("tensor.concat");
        }
    }
    return false;
}

bool validate_rope_sin_term(PyObject* sin_term_obj, PyObject* src_obj, PyObject* sin_obj,
                            bool require_stamp, bool allow_python_opaque_producers = false,
                            PyObject* concat_ok_cb = nullptr) {
    if (!is_var(sin_term_obj) || !is_var(src_obj) || !is_var(sin_obj))
        return false;
    Var* st_v = GET_RAW_PTR(VarHolder, sin_term_obj)->var;
    Var* src_v = GET_RAW_PTR(VarHolder, src_obj)->var;
    Var* sin_v = GET_RAW_PTR(VarHolder, sin_obj)->var;
    if (!st_v || !src_v || !sin_v || st_v->is_finished() || st_v->shape != src_v->shape)
        return false;
    Op* st_mul = st_v->input();
    if (!st_mul || !st_mul->is_op(op_ids::binary()) || st_mul->ns != ns_multiply
            || st_mul->inputs().size() < 2)
        return false;
    Var* st_l = rope_strip_broadcast(st_mul->input(0));
    Var* st_r = rope_strip_broadcast(st_mul->input(1));
    Var* rot_in = rope_var_matches_sin(st_l, sin_v, st_v->shape) ? st_r
        : (rope_var_matches_sin(st_r, sin_v, st_v->shape) ? st_l : nullptr);
    if (!rot_in || rot_in->is_finished() || rot_in->shape != src_v->shape)
        return false;
    bool has_sin_stamp = false;
    if (!check_rope_sin_stamp_8(sin_term_obj, src_obj, sin_obj,
                                st_v, src_v, sin_v, rot_in,
                                require_stamp, has_sin_stamp))
        return false;
    const bool has_cb = (concat_ok_cb && concat_ok_cb != Py_None);
    VarPtr st_pin = has_cb ? VarPtr(st_v) : VarPtr();
    VarPtr src_pin = has_cb ? VarPtr(src_v) : VarPtr();
    VarPtr sin_pin = has_cb ? VarPtr(sin_v) : VarPtr();
    VarPtr rot_pin = has_cb ? VarPtr(rot_in) : VarPtr();
    if (!validate_rotate_half_producer(
            rot_in, src_v, nullptr, src_obj,
            /*require_stamp_for_opaque=*/!has_sin_stamp,
            allow_python_opaque_producers, concat_ok_cb))
        return false;
    if (has_cb) {
        if (GET_RAW_PTR(VarHolder, sin_term_obj)->var != st_v
                || GET_RAW_PTR(VarHolder, src_obj)->var != src_v
                || GET_RAW_PTR(VarHolder, sin_obj)->var != sin_v
                || st_v->is_finished() || st_v->input() != st_mul)
            return false;
        bool has_st2 = false;
        if (!check_rope_sin_stamp_8(sin_term_obj, src_obj, sin_obj,
                                    st_v, src_v, sin_v, rot_in,
                                    require_stamp, has_st2))
            return false;
    }
    return true;
}

PyObject* eager_rope_add(PyObject* product, PyObject* sin_term_obj, PyObject* tag, const Var* like) {
    if (!eager_rope_provider || !PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2)
        return none();
    Py_INCREF(tag);
    PyObjHolder hold_tag(tag);
    PyObject* source = PyTuple_GET_ITEM(tag, 0);
    PyObject* sine = PyTuple_GET_ITEM(tag, 1);
    if (!is_var(source) || !is_var(sine) || !is_var(sin_term_obj) || !is_var(product))
        return none();
    if (accelerator_backend_id() == BackendId::Rocm) {
        if (!rocm_rope_owners_match() || !kernel_is_sole_provider("nn.neox_rope.inference", "rocm",
                eager_rope_provider, Py_None, like->dtype())) return none();
    } else {
        // `eager_cuda_arithmetic` already guards `!keep_graph`, so capture
        // tracing (`keep_graph != 0`) falls back to `_neox_rope_cuda`.
        // Refresh the provider epoch before validating operands so any Python
        // reentry in probe_rope_companion() cannot swap operands post-check.
        const uint64_t cur_epoch = kernel_registry_epoch();
        if (eager_rope_epoch != cur_epoch) {
            auto* prod_h = GET_RAW_PTR(VarHolder, product);
            auto* st_h = GET_RAW_PTR(VarHolder, sin_term_obj);
            auto* src_h = GET_RAW_PTR(VarHolder, source);
            auto* sin_h = GET_RAW_PTR(VarHolder, sine);
            VarPtr prod_pin(prod_h->var);
            VarPtr st_pin(st_h->var);
            VarPtr src_pin(src_h->var);
            VarPtr sin_pin(sin_h->var);
            VarPtr like_pin(const_cast<Var*>(like));
            const uint64 prod_ver = prod_h->autograd_version();
            const uint64 st_ver = st_h->autograd_version();
            const uint64 src_ver = src_h->autograd_version();
            const uint64 sin_ver = sin_h->autograd_version();
            eager_rope_epoch = cur_epoch;
            eager_rope_mode = 0;
            bool ran_probe = false;
            if (kernel_is_sole_cuda_provider("nn.neox_rope.inference",
                                             eager_rope_provider, eager_rope_supports)) {
                eager_rope_mode = 1;
            } else {
                ran_probe = true;
                eager_rope_companion_probed = false;
                probe_rope_companion();
                if (eager_rope_rms_tag_impl) {
                    PyObjHolder pair(PyTuple_Pack(2, eager_rope_provider, eager_rope_rms_tag_impl));
                    if (pair.obj && kernel_cuda_candidates_subset(
                            "nn.neox_rope.inference", eager_rope_provider, pair.obj)) {
                        replace_reference(eager_rope_allowed_pair, pair.obj);
                        eager_rope_mode = 2;
                    }
                }
            }
            if (ran_probe) {
                if (prod_h->var != prod_pin.ptr || prod_h->autograd_version() != prod_ver
                        || st_h->var != st_pin.ptr || st_h->autograd_version() != st_ver
                        || src_h->var != src_pin.ptr || src_h->autograd_version() != src_ver
                        || sin_h->var != sin_pin.ptr || sin_h->autograd_version() != sin_ver
                        || arithmetic_offer(sin_term_obj, k_rope_sin()) != tag)
                    return none();
            }
        }
        if (eager_rope_mode == 0) return none();
    }
    Var* src_v = GET_RAW_PTR(VarHolder, source)->var;
    Var* sin_v = GET_RAW_PTR(VarHolder, sine)->var;
    if (!src_v || !sin_v || like->shape != src_v->shape
            || !same_accelerator_placement(like, src_v)
            || !same_accelerator_placement(like, sin_v))
        return none();
    if (accelerator_backend_id() != BackendId::Rocm
            && eager_rope_mode == 2 && !rope_rms_or_tag_declines(src_v))
        return none();
    if (!validate_rope_sin_term(sin_term_obj, source, sine,
                                /*require_stamp=*/true,
                                /*allow_python_opaque_producers=*/false))
        return none();
    PyObject* cosine = neox_rope_cosine(product, source);
    if (!cosine || cosine == Py_None) return cosine;
    PyObjHolder factor(cosine);
    if (!same_accelerator_placement(like, GET_RAW_PTR(VarHolder, cosine)->var)) return none();
    return neox_rope(source, cosine, sine, eager_rope_source);
}

PyObject* eager_rotate_half(PyObject* like, Var* source) {
    const auto dtype = source->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        return not_implemented();
    if (source->num <= 0 || source->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(source) || !concat_selector_unchanged())
        return not_implemented();
    const auto ambient = frontend_placement_request();
    if ((ambient.explicit_backend && ambient != source->placement)
            || (source->device_id >= 0 && source->device_id != current_device()))
        return not_implemented();
    const auto& code = rotate_half_code_token();
    PyTensorFrontendScope scope(like);
    PyObjHolder original(to_py_object<VarHolder*>(new VarHolder(source)));
    PyObjHolder rotated(to_py_object<VarHolder*>(new VarHolder(
        make_strided_code(source->shape, dtype, {source}, &code, {},
            accelerator_backend_id() == BackendId::Rocm ? "rocm" : "cuda", true))));
    if (!set_rotate_half_tags(rotated.obj, original.obj, /*mark_no_grad=*/false))
        return nullptr;
    return rotated.release();
}
#ifdef IS_ROCM
// The ordinary ROCm native binary operator already handles broadcasting,
// storage history, placement and low-precision opmath. Skip the Python fusion
// offer scans only for equal-dtype floating operands with no such offers.
// Keep all scalar, subclass and tagged operands on their existing path.
template <int Code>
PyObject* rocm_plain_binary(PyObject* self, PyObject* other) {
    if (accelerator_backend_id() != BackendId::Rocm || !runtime_use_cuda()
            || !runtime_flag_no_grad() || keep_graph || amp_reg
            || PyList_GET_SIZE(eager_autocast_order)
            || PyThreadState_GetID(PyThreadState_Get()) != eager_binding_thread
            || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, other))
        return none();
    // A factory's external-mutation marker is not a fusion offer. The native
    // operator still observes storage history, so it need not take the slow
    // Python offer scan merely because this marker is present.
    for (auto* obj : {self, other}) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (dict && *dict && PyDict_GET_SIZE(*dict)
                && !(PyDict_GET_SIZE(*dict) == 1
                    && PyDict_GetItem(*dict, ext_mutable_key) == Py_True)) return none();
    }
    // CPython invalidates a type's version tag on class or base-class writes.
    // Cache only the absence of class-level fusion offers, never instance
    // state or operand eligibility.
    static unsigned int clean_version = 0;
    auto* type = Py_TYPE(self);
    if (!clean_version || !PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            || clean_version != type->tp_version_tag) {
        for (auto* key : add_offers)
            if (_PyType_Lookup(type, key)) return none();
        for (auto* key : mul_offers)
            if (_PyType_Lookup(type, key)) return none();
        static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
        if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key)) return none();
        if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
            clean_version = type->tp_version_tag;
    }
    GraphEntryScope entry{true};
    auto* a = GET_RAW_PTR(VarHolder, self)->var;
    auto* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!is_floating(a->dtype()) || a->dtype() != b->dtype()
            || !a->placement.explicit_backend || a->placement != b->placement
            || a->placement.device.backend != BackendId::Rocm) return none();
    return fast_binary(self, other, Code);
}
#endif

#ifdef IS_ACL
template <int Code>
PyObject* acl_plain_binary(PyObject* self, PyObject* other) {
    if (accelerator_backend_id() != BackendId::Acl
            || !runtime_flag_no_grad() || keep_graph || amp_reg || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !eager_autocast_order || PyList_GET_SIZE(eager_autocast_order) != 0
            || PyThreadState_GetID(PyThreadState_Get()) != eager_binding_thread
            || Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self)
            || !GET_INITED_FLAG(VarHolder, 1, other))
        return none();
    for (auto* obj : {self, other}) {
        auto** dict = _PyObject_GetDictPtr(obj);
        if (dict && *dict && PyDict_GET_SIZE(*dict)
                && !(PyDict_GET_SIZE(*dict) == 1
                    && PyDict_GetItem(*dict, ext_mutable_key) == Py_True))
            return none();
        if (has_blocking_torch_wrapper_state(obj)) return none();
    }
    static unsigned int clean_version = 0;
    auto* type = Py_TYPE(self);
    if (!clean_version || !PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            || clean_version != type->tp_version_tag) {
        for (auto* key : add_offers)
            if (_PyType_Lookup(type, key)) return none();
        for (auto* key : mul_offers)
            if (_PyType_Lookup(type, key)) return none();
        static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
        if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key))
            return none();
        if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
            clean_version = type->tp_version_tag;
    }
    GraphEntryScope entry{true};
    if (frontend_placement_request().explicit_backend) return none();
    Var* a = GET_RAW_PTR(VarHolder, self)->var;
    Var* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!a || !b || !a->is_finished() || !b->is_finished()
            || !a->mem_ptr || !b->mem_ptr || a->is_meta || b->is_meta
            || a->flag(VarFlags::_execution_failed) || b->flag(VarFlags::_execution_failed)
            || !a->is_contiguous() || !b->is_contiguous()
            || a->num <= 0 || b->num <= 0
            || a->shape.size() > 8 || b->shape.size() > 8)
        return none();
    const NanoString dt = a->dtype();
    if (b->dtype() != dt
            || (dt != ns_float32 && dt != ns_float16
                && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16())))
        return none();
    if (!(a->shape == b->shape || (a->num == 1 && b->num == 1)))
        return none();
    if (!acl_eager_var_placement_ok(a) || !acl_eager_var_placement_ok(b))
        return none();
    const Device da = allocation_device(a->allocator);
    const Device db = allocation_device(b->allocator);
    if (da.index != db.index) return none();
    const bool keep_implicit = !a->placement.explicit_backend && !b->placement.explicit_backend;
    if (Code % 2) std::swap(a, b);
    const auto eager_op = Code < B_SUB ? FastBinaryOp::Add
        : Code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
    const NanoVector& out_shape = (a->shape.size() >= b->shape.size()) ? a->shape : b->shape;
    VarPtr out;
    {
        FastEagerCudaScope scope(da.index, true);
        if (!scope.try_entry.owns) return none();
        out = alloc_cuda_var(out_shape, dt, da.index, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_binary", da.index, out->size);
        if (!acl_eager_binary(a, b, static_cast<int>(eager_op), out.ptr))
            return none();
    }
    return make_py_var_typed(type, std::move(out), false);
}

static bool acl_eager_rope_sole_ok() {
    if (!acl_dispatch_owners_unchanged()) return false;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "nn.neox_rope.inference", "acl",
            "jittor.backends.acl.kernels.neural", "neox_rope_acl");
        cached_epoch = cur_epoch;
    }
    return cached_sole;
}

static bool acl_eager_concat_sole_ok() {
    if (!acl_dispatch_owners_unchanged()) return false;
    static uint64_t cached_epoch = 0;
    static bool cached_sole = false;
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (cached_epoch != cur_epoch) {
        cached_sole = kernel_backend_sole_unconditional_named_candidate(
            "tensor.concat", "acl",
            "jittor.backends.acl.kernels.tensor", "concat")
            && kernel_backend_has_no_candidates("tensor.cat_exclusive_cumprod", "acl");
        cached_epoch = cur_epoch;
    }
    return cached_sole;
}

static bool acl_pending_or_ready_placement_ok(const Var* v) {
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed)) return false;
    if (v->is_finished()) return acl_eager_var_placement_ok(v);
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Acl) return false;
        if (v->device_id >= 0 && v->placement.device.index >= 0
                && v->device_id != v->placement.device.index)
            return false;
        return true;
    }
    return runtime_use_cuda() && !frontend_placement_request().explicit_backend;
}

static bool acl_shapes_broadcastable(const NanoVector& a, const NanoVector& b) {
    const int na = static_cast<int>(a.size());
    const int nb = static_cast<int>(b.size());
    const int n = na < nb ? na : nb;
    for (int i = 1; i <= n; ++i) {
        const int64 da = a[na - i];
        const int64 db = b[nb - i];
        if (da != db && da != 1 && db != 1) return false;
    }
    return true;
}

static bool can_eager_acl_rope_table_var(PyObject* obj, Var*& out_var, int& dev_id) {
    if (!is_plain_frontend_var(obj) || has_blocking_torch_wrapper_state(obj))
        return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || !v->is_finished() || !v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
            || v->storage_offset_bytes != 0 || v->num <= 0
            || v->flag(VarFlags::_execution_failed))
        return false;
    const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
    if (d < 0 || d >= 64) return false;
    out_var = v;
    dev_id = d;
    return true;
}

static PyObject* try_acl_eager_rope_add_pair(PyObject* product_obj, PyObject* sin_term_obj,
                                             PyObject* tag) {
    if (!PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2)
        return none();
    PyObject* src_obj = PyTuple_GET_ITEM(tag, 0);
    PyObject* sin_obj = PyTuple_GET_ITEM(tag, 1);
    Py_INCREF(src_obj);
    PyObjHolder hold_src(src_obj);
    Py_INCREF(sin_obj);
    PyObjHolder hold_sin(sin_obj);
    if (!is_exact_canonical_frontend_var(product_obj)
            || !is_exact_canonical_frontend_var(sin_term_obj)
            || !is_exact_canonical_frontend_var(src_obj)
            || !is_exact_canonical_frontend_var(sin_obj)
            || has_blocking_torch_wrapper_state(product_obj)
            || has_blocking_torch_wrapper_state(sin_term_obj))
        return none();
    if (!acl_eager_rope_sole_ok())
        return none();
    PyObject* cos_raw = neox_rope_cosine(product_obj, src_obj);
    if (!cos_raw) return nullptr;
    PyObjHolder cos_hold(cos_raw);
    if (cos_raw == Py_None || !is_exact_canonical_frontend_var(cos_raw))
        return none();
    // Revalidate all underlying Vars after callback-capable checks.
    Var* src_v = nullptr;
    Var* sin_v = nullptr;
    Var* cos_v = nullptr;
    int src_dev = -1, sin_dev = -1, cos_dev = -1;
    if (!can_eager_cuda_var(src_obj, src_v, src_dev, true)
            || !can_eager_acl_rope_table_var(sin_obj, sin_v, sin_dev)
            || !can_eager_acl_rope_table_var(cos_raw, cos_v, cos_dev)
            || src_dev != sin_dev || cos_dev != src_dev
            || src_dev < 0 || src_dev >= 64)
        return none();
    Var* prod_v = GET_RAW_PTR(VarHolder, product_obj)->var;
    Var* st_v = GET_RAW_PTR(VarHolder, sin_term_obj)->var;
    if (!prod_v || !st_v || prod_v->is_finished() || st_v->is_finished()
            || prod_v->shape != src_v->shape || st_v->shape != src_v->shape)
        return none();
    if (!validate_rope_sin_term(sin_term_obj, src_obj, sin_obj,
                                /*require_stamp=*/true,
                                /*allow_python_opaque_producers=*/false))
        return none();
    if (!acl_eager_var_placement_ok(src_v)
            || !acl_eager_var_placement_ok(cos_v)
            || !acl_eager_var_placement_ok(sin_v))
        return none();
    const bool keep_implicit = !src_v->placement.explicit_backend
        && !cos_v->placement.explicit_backend
        && !sin_v->placement.explicit_backend;
    VarPtr out;
    {
        FastEagerCudaScope scope(src_dev, true);
        if (!scope.try_entry.owns) return none();
        out = alloc_cuda_var(src_v->shape, src_v->dtype(), src_dev, false);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace("acl_eager_rope", src_dev, out->size);
        if (!acl_eager_rope(src_v, cos_v, sin_v, out.ptr))
            return none();
    }
    return wrap_like(src_obj, new VarHolder(std::move(out)));
}

template <int Code>
PyObject* acl_eager_rope_binary(PyObject* self, PyObject* other) {
    if (Code != B_ADD && Code != B_RADD) return none();
    if (accelerator_backend_id() != BackendId::Acl
            || !runtime_flag_no_grad() || !acl_eager_autocast_clear()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !rope_sin_key)
        return none();
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(other) != Py_TYPE(self)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self)
            || !GET_INITED_FLAG(VarHolder, 1, other))
        return none();
    PyObject* raw_tag = arithmetic_offer(other, rope_sin_key);
    if (raw_tag) {
        Py_INCREF(raw_tag);
        PyObjHolder hold_tag(raw_tag);
        PyObject* res = try_acl_eager_rope_add_pair(self, other, hold_tag.obj);
        if (!res || res != Py_None) return res;
        Py_DECREF(res);
    }
    raw_tag = arithmetic_offer(self, rope_sin_key);
    if (raw_tag) {
        Py_INCREF(raw_tag);
        PyObjHolder hold_tag(raw_tag);
        PyObject* res = try_acl_eager_rope_add_pair(other, self, hold_tag.obj);
        if (!res || res != Py_None) return res;
        Py_DECREF(res);
    }
    return none();
}

template <int Code>
PyObject* acl_lazy_rope_mul(PyObject* self, PyObject* other) {
    if (Code != B_MUL && Code != B_RMUL) return none();
    if (accelerator_backend_id() != BackendId::Acl || !runtime_use_cuda()
            || !runtime_flag_no_grad() || !acl_eager_autocast_clear()
            || keep_graph || amp_reg || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !rotate_half_key || !rope_sin_key)
        return none();
    auto* type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (Py_TYPE(self) != type || Py_TYPE(other) != type
            || type->tp_getattro != PyObject_GenericGetAttr
            || !GET_INITED_FLAG(VarHolder, 1, self)
            || !GET_INITED_FLAG(VarHolder, 1, other)
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(other))
        return none();
    static unsigned int clean_version = 0;
    if (!clean_version || !PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            || clean_version != type->tp_version_tag) {
        for (auto* key : add_offers)
            if (_PyType_Lookup(type, key)) return none();
        for (auto* key : mul_offers)
            if (_PyType_Lookup(type, key)) return none();
        static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
        if (_PyType_Lookup(type, rotate_half_key) || _PyType_Lookup(type, nhwc_key))
            return none();
        if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
            clean_version = type->tp_version_tag;
    }
    static PyObject* rotate_half_stamp_key = PyUnicode_InternFromString("_jt_rotate_half_stamp");
    auto dict_allowed = [](PyObject* obj, PyObject*& rot_src) -> bool {
        rot_src = nullptr;
        auto** dp = _PyObject_GetDictPtr(obj);
        if (!dp || !*dp) return true;
        PyObject* d = *dp;
        const Py_ssize_t sz = PyDict_GET_SIZE(d);
        if (sz == 0) return true;
        Py_ssize_t allowed = 0;
        if (ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) == Py_True)
            ++allowed;
        if (PyObject* rs = PyDict_GetItem(d, rotate_half_key)) {
            rot_src = rs;
            ++allowed;
            if (rotate_half_stamp_key && PyDict_GetItem(d, rotate_half_stamp_key))
                ++allowed;
        }
        return allowed == sz;
    };
    PyObject* rot_self = nullptr;
    PyObject* rot_other = nullptr;
    if (!dict_allowed(self, rot_self) || !dict_allowed(other, rot_other))
        return none();
    if (rot_self && rot_other)
        return none();
    const bool has_rot = (rot_self != nullptr || rot_other != nullptr);
    PyObjHolder hold_rot_src;
    if (has_rot) {
        PyObject* raw_src = rot_self ? rot_self : rot_other;
        Py_INCREF(raw_src);
        hold_rot_src.assign(raw_src);
    }
    GraphEntryScope entry{true};
    if (frontend_placement_request().explicit_backend) return none();
    Var* a = GET_RAW_PTR(VarHolder, self)->var;
    Var* b = GET_RAW_PTR(VarHolder, other)->var;
    if (!a || !b || a->num <= 0 || b->num <= 0) return none();
    const NanoString dt = a->dtype();
    if (b->dtype() != dt
            || (dt != ns_float32 && dt != ns_float16
                && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16())))
        return none();
    const size_t na = a->shape.size();
    const size_t nb = b->shape.size();
    if (na < 1 || na > 4 || nb < 1 || nb > 4 || (na != 4 && nb != 4))
        return none();
    if (!has_rot && (!a->is_finished() || !b->is_finished() || a->shape == b->shape))
        return none();
    if (dt == ns_float32 && ((na == 3 && !a->is_contiguous()) || (nb == 3 && !b->is_contiguous())))
        return none();
    if (!acl_pending_or_ready_placement_ok(a) || !acl_pending_or_ready_placement_ok(b)
            || a->placement != b->placement)
        return none();
    auto eff_dev = [](const Var* v) -> int {
        if (v->is_finished() && v->allocator) return allocation_device(v->allocator).index;
        if (v->placement.explicit_backend && v->placement.device.index >= 0)
            return v->placement.device.index;
        return v->device_id >= 0 ? v->device_id : current_device();
    };
    if (eff_dev(a) != eff_dev(b)) return none();
    if (!acl_shapes_broadcastable(a->shape, b->shape)) return none();
    Var* lhs = (Code % 2) ? b : a;
    Var* rhs = (Code % 2) ? a : b;
    TensorPlacementScope placement_scope(a->placement);
    FrontendPrecisionGuard precision_scope(type);
    PyObjHolder result(make_py_var_typed(type, make_eager_binary(lhs, rhs, ns_multiply), true));
    if (!result.obj) return nullptr;
    if (has_rot) {
        PyObject* rot_obj = rot_self ? self : other;
        PyObject* factor = rot_self ? other : self;
        Var* rot_v = rot_self ? a : b;
        if (is_exact_canonical_frontend_var(hold_rot_src.obj)
                && validate_rotate_half_producer(
                    rot_v, GET_RAW_PTR(VarHolder, hold_rot_src.obj)->var,
                    rot_obj, hold_rot_src.obj,
                    /*require_stamp_for_opaque=*/true,
                    /*allow_python_opaque_producers=*/false)) {
            if (!set_rope_sin_tags(result.obj, hold_rot_src.obj, factor, rot_obj))
                return nullptr;
        }
    }
    return result.release();
}
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
static VarPtr training_swiglu(Var* s, Var* up, PyObject* activation, bool reversed) {
    if (s->is_finished() || !s->input() || !has_op("fast_silu")) return {};
    static const auto silu_id = get_op_id("fast_silu");
    Op* op = s->input();
    if (!op->is_op(silu_id) || op->_inputs.size() != 1 || op_has_control_deps(op)
            || op->has_packed_saved_tensors())
        return {};
    // A second native holder (_alias), a live VarPtr, or another consumer
    // makes the activation observable even with a single Python reference.
    auto* holder = GET_RAW_PTR(VarHolder, activation);
    auto producer_claim = [](Op* producer) -> int {
        return !producer->is_stop_grad() && producer->liveness.forward.active();
    };
    if (s->holder != holder || holder->var_holder_prev != holder
            || holder->var_holder_next != holder || !s->_outputs.empty()
            || s->liveness.forward.count() != 1 + producer_claim(op))
        return {};
    // Bypassing an observed SiLU would disconnect its gradient. Python
    // retain_grad is tracked on the tensor, separately from native hooks.
    // A live Python reference can also request the gradient after multiply.
    static PyObject* state = PyUnicode_InternFromString("_torch_object_state");
    static PyObject* retained = PyUnicode_InternFromString("_torch_retains_grad");
    static PyObject* hooks = PyUnicode_InternFromString("_torch_hooks");
    if (Py_REFCNT(activation) > 1 || arithmetic_offer(activation, state)
            || arithmetic_offer(activation, retained) || arithmetic_offer(activation, hooks))
        return {};
    Var* gate = op->input(0);
    if (!gate || gate->dtype() != up->dtype() || gate->shape != up->shape
            || gate->is_stop_grad() != s->is_stop_grad()
            || (s->is_stop_grad() && up->is_stop_grad())) return {};
    // Backward recomputes SiLU from gate storage. An external owner could
    // mutate that storage (including through .data) after the forward pass.
    // Follow pending storage views to reject an observable base as well.
    for (Var* value = gate; ; ) {
        Op* producer = value->input();
        if (!producer || value->is_finished() || value->holder
                || value->flag(VarFlags::_kept) || value->capture_owners
                || value->share_next || value->share_prev || value->mem_ptr
                || value->_outputs.size() != 1 || value->_inputs.size() != 1
                || value->liveness.forward.count() != producer_claim(producer)
                || op_has_control_deps(producer))
            return {};
        // A pending TapeOp also borrows its first input's storage but
        // may have a second input for the custom backward callback.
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
                || op_has_control_deps(v->input())) return {};
    }
    // Inference operands must follow the normal SiLU/Mul save checks.
    if (gate->flag(VarFlags::_inference_tensor) || up->flag(VarFlags::_inference_tensor))
        return {};
    // The private SiLU edge aliases gate storage. Its only consumer computes
    // both forward operations, while autograd still sees both original nodes.
    static auto edge = op_constructor<VarPtr, Var*, int>("fast_silu");
    static auto rounded = op_constructor<VarPtr, Var*, Var*, bool>("fast_silu");
    VarPtr activation_edge = edge(gate, 6);
    return reversed ? rounded(up, activation_edge.ptr, true)
                    : rounded(activation_edge.ptr, up, false);
}
#endif

template <int Code>
PyObject* eager_binary_method(PyObject* self, PyObject* other) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked || !eager_sum_checked))
        install_eager_mean_if_ready();
#ifdef IS_ROCM
    try {
        PyObjHolder result(rocm_plain_binary<Code>(self, other));
        if (!result.obj || result.obj != Py_None) return result.release();
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        PyObjHolder result(acl_plain_binary<Code>(self, other));
        if (!result.obj || result.obj != Py_None) return result.release();
        if (Code == B_ADD || Code == B_RADD) {
            PyObjHolder rope_res(acl_eager_rope_binary<Code>(self, other));
            if (!rope_res.obj || rope_res.obj != Py_None) return rope_res.release();
        }
        if (Code == B_MUL || Code == B_RMUL) {
            PyObjHolder rope_mul(acl_lazy_rope_mul<Code>(self, other));
            if (!rope_mul.obj || rope_mul.obj != Py_None) return rope_mul.release();
        }
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && (eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
                || (eager_rocm_arithmetic() && rocm_rope_owners_match()
                    && Py_TYPE(other) == Py_TYPE(self)
                    && GET_INITED_FLAG(VarHolder, 1, self)
                    && GET_INITED_FLAG(VarHolder, 1, other)))) {
        if (Py_TYPE(other) == Py_TYPE(self)) {
            try {
#if defined(IS_CUDA) && !defined(IS_COREX)
                if ((Code == B_ADD || Code == B_RADD || Code == B_SUB || Code == B_RSUB)
                        && auto_flush_ops > 0
                        && !graph_capture_active() && !state_capture_active()
                        && async_exec_inflight.load(std::memory_order_acquire) == 0) {
                    PyObject* to_flush = nullptr;
                    {
                        GraphEntryScope entry{true};
                        Var* a = GET_RAW_PTR(VarHolder, self)->var;
                        Var* b = GET_RAW_PTR(VarHolder, other)->var;
                        if (a->num == 1 && b->num == 1 && same_accelerator_placement(a, b)) {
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
#endif
                GraphEntryScope entry{true};
                auto* sh0 = GET_RAW_PTR(VarHolder, self);
                auto* oh0 = GET_RAW_PTR(VarHolder, other);
                if (PREDICT_BRANCH_NOT_TAKEN(sh0->has_conj_in_view())) sh0->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(oh0->has_conj_in_view())) oh0->refresh_conj_if_stale();
                Var* a = sh0->var;
                Var* b = oh0->var;
                const auto dtype = a->dtype();
                bool plain = dtype == b->dtype() && is_floating(dtype)
                    && same_accelerator_placement(a, b);
                if (accelerator_backend_id() == BackendId::Rocm) {
                    // Only extend the existing plain ROCm route to the two
                    // recognized RoPE offers; all other tagged operands still
                    // belong to the Python fusion handlers.
                    static PyObject* k_rot_stamp = PyUnicode_InternFromString("_jt_rotate_half_stamp");
                    static PyObject* k_sin_stamp = PyUnicode_InternFromString("_jt_rope_sin_stamp");
                    auto admitted = [](PyObject* obj) {
                        auto** dict = _PyObject_GetDictPtr(obj);
                        if (!dict || !*dict) return true;
                        PyObject* d = *dict;
                        const Py_ssize_t sz = PyDict_GET_SIZE(d);
                        if (sz == 0) return true;
                        Py_ssize_t allowed = 0;
                        if (PyDict_GetItem(d, rotate_half_key)) {
                            ++allowed;
                            if (k_rot_stamp && PyDict_GetItem(d, k_rot_stamp)) ++allowed;
                        }
                        if (PyDict_GetItem(d, rope_sin_key)) {
                            ++allowed;
                            if (k_sin_stamp && PyDict_GetItem(d, k_sin_stamp)) ++allowed;
                        }
                        return allowed == sz;
                    };
                    if (!admitted(self) || !admitted(other)) plain = false;
                    for (auto* key : add_offers) if (_PyType_Lookup(Py_TYPE(self), key)) plain = false;
                    for (auto* key : mul_offers) if (_PyType_Lookup(Py_TYPE(self), key)) plain = false;
                    static auto* nhwc_key = PyUnicode_InternFromString("_jt_nhwc_norm");
                    if (_PyType_Lookup(Py_TYPE(self), rotate_half_key)
                            || _PyType_Lookup(Py_TYPE(self), nhwc_key)) plain = false;
                }
                bool self_has_dict = false;
                bool other_has_dict = false;
                if (Code == B_ADD || Code == B_RADD || Code == B_MUL || Code == B_RMUL) {
                    PyObject** self_dp = _PyObject_GetDictPtr(self);
                    PyObject** other_dp = _PyObject_GetDictPtr(other);
                    self_has_dict = self_dp && *self_dp && PyDict_GET_SIZE(*self_dp) > 0;
                    other_has_dict = other_dp && *other_dp && PyDict_GET_SIZE(*other_dp) > 0;
                    if (Code == B_ADD || Code == B_RADD) {
                        if (PREDICT_BRANCH_NOT_TAKEN(self_has_dict || other_has_dict)) {
                            PyObject* left = self_has_dict ? PyDict_GetItem(*self_dp, rope_sin_key) : nullptr;
                            PyObject* right = other_has_dict ? PyDict_GetItem(*other_dp, rope_sin_key) : nullptr;
                            if (plain && a->shape == b->shape && bool(left) != bool(right)) {
                                PyObject* fused = left ? eager_rope_add(other, self, left, a)
                                                       : eager_rope_add(self, other, right, a);
                                if (!fused || fused != Py_None) return fused;
                                Py_DECREF(fused);
                                // Fall back to Python RoPE handlers (interleaved RoPE,
                                // registered overrides, or reentrant probe declines) so
                                // stale pre-probe Var* pointers are never reused below.
                                plain = false;
                            }
                            if (plain && self_has_dict && has_any_offer(self, add_offers, 2)) plain = false;
                            if (plain && other_has_dict && has_any_offer(other, add_offers, 2)) plain = false;
                        }
                    }
                    if (Code == B_MUL || Code == B_RMUL) {
                        // The fallback can distribute multiplication over a pending
                        // addition behind a rank-three FP32 slice.
                        if (dtype == ns_float32 && ((a->shape.size() == 3 && !a->is_contiguous())
                                || (b->shape.size() == 3 && !b->is_contiguous()))) plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && self_has_dict)
                                && has_any_offer(self, mul_offers, 5)) plain = false;
                        if (PREDICT_BRANCH_NOT_TAKEN(plain && other_has_dict)
                                && has_any_offer(other, mul_offers, 5)) plain = false;
                    }
                }
                if (plain) {
                    const NanoString op = Code < B_SUB ? ns_add
                        : Code < B_MUL ? ns_subtract : ns_multiply;
                    // The reflected methods select the other operand as the left
                    // input while keeping the original frontend scope.
                    if (Code % 2) std::swap(a, b);
                    const bool no_outer_placement = !frontend_placement_request().explicit_backend;
#if defined(IS_CUDA) && !defined(IS_COREX)
                    // Fuse `FastSiluOp(gate) * up` (or `up * FastSiluOp(gate)`) into a
                    // single `cuda_fast_silu_mul` launch (eager when both operands are
                    // ready, or deferred 2-input `FastSiluOp(gate, up)` otherwise) across
                    // FP32/FP16/BF16 and all tensor sizes (no kMaxEagerElementwiseNumel cap).
                    if ((Code == B_MUL || Code == B_RMUL)
                            && accelerator_backend_id() == BackendId::Cuda
                            && (dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16)
                            && a->num > 0 && a->shape == b->shape
                            && (!a->is_finished() || !b->is_finished())
                            && !arithmetic_offer(self, rotate_half_key)
                            && !arithmetic_offer(other, rotate_half_key)
                            && has_op("fast_silu")) {
                        static const auto fast_silu_id = get_op_id("fast_silu");
                        auto match_silu_mul = [&](Var* cand_s, Var* cand_u, Var*& gate_out, Var*& up_out) -> bool {
                            if (cand_s->is_finished() || cand_s->flag(VarFlags::_execution_failed))
                                return false;
                            Op* sop = cand_s->input();
                            if (!sop || !sop->is_op(fast_silu_id) || sop->_inputs.size() != 1
                                    || op_has_control_deps(sop))
                                return false;
                            Var* gv = sop->input(0);
                            if (!gv || gv->is_meta || cand_u->is_meta
                                    || gv->dtype() != dtype || gv->shape != cand_u->shape
                                    || !same_accelerator_placement(gv, cand_u))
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
                                    if (no_outer_placement)
                                        return make_py_var_typed(Py_TYPE(self), move(out), false);
                                    PyObject* operands[] = {self, other};
                                    PyTensorFrontendScope scope(nullptr, operands, 2, false);
                                    return to_py_object<VarHolder*>(new VarHolder(move(out)));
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
                                    if (VarPtr fused = silu_mul_rounded_ctor(gate_v, up_v, 4)) {
                                        return make_py_var_typed(Py_TYPE(self), move(fused), true);
                                    }
                                } else {
                                    PyObject* operands[] = {self, other};
                                    PyTensorFrontendScope scope(nullptr, operands, 2, false);
                                    if (VarPtr fused = silu_mul_rounded_ctor(gate_v, up_v, 4)) {
                                        return to_py_object<VarHolder*>(new VarHolder(move(fused)));
                                    }
                                }
                            }
                        }
                    }
                    const bool same_or_scalar1 = (a->shape == b->shape)
                        || (a->num == 1 && b->num == 1);
                    if ((dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16)
                            && a->num > 0 && a->num <= kMaxEagerElementwiseNumel && same_or_scalar1
                            && runtime_flag_cuda_kernel_math() == "strict") {
                        const auto eager_op = Code < B_SUB ? FastBinaryOp::Add
                            : Code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
                        const NanoVector& out_shape = (a->shape.size() >= b->shape.size())
                            ? a->shape : b->shape;
                        // If both are 1-element scalars and one side is a pending
                        // host constant (e.g. `torch.zeros((1,))`), materialize the
                        // 4-byte constant eagerly on GPU so accumulator chains run
                        // directly without compiling an N-step fused graph.
                        VarPtr const_buf;
                        Var* eager_a = a;
                        Var* eager_b = b;
                        if (dtype == ns_float32 && a->num == 1 && b->num == 1
                                && (a->is_finished() != b->is_finished())
                                && !save_mem && !profiler_enable
                                && !graph_capture_active() && !state_capture_active()
                                && async_exec_inflight.load(std::memory_order_acquire) == 0) {
                            Var* ready_v = a->is_finished() ? a : b;
                            Var* pending_v = a->is_finished() ? b : a;
                            const auto ambient = frontend_placement_request();
                            if (ready_v->placement.explicit_backend
                                    && ready_v->placement.device.backend == BackendId::Cuda
                                    && ready_v->device_id >= 0 && ready_v->device_id < 64
                                    && ready_v->device_id == current_device()
                                    && ready_v->placement.device.index == ready_v->device_id
                                    && (!ambient.explicit_backend || ambient == ready_v->placement)
                                    && !ready_v->flag(VarFlags::_kept)
                                    && !ready_v->flag(VarFlags::_execution_failed)
                                    && ready_v->mem_ptr && ready_v->allocator
                                    && ready_v->allocator->is_cuda()) {
                                float cval = 0.0f;
                                if (extract_pending_host_f32(pending_v, cval)) {
                                    FastEagerCudaScope scope(ready_v->device_id, true);
                                    const_buf = alloc_cuda_var(pending_v->shape, ns_float32,
                                        ready_v->device_id, pending_v->shape.size() == 0);
                                    uint32_t raw_u32 = 0;
                                    std::memcpy(&raw_u32, &cval, sizeof(raw_u32));
                                    cuda_tier0_fill_scalar(const_buf->mem_ptr, 4,
                                        static_cast<uint64_t>(raw_u32), 1);
                                    if (pending_v == a) eager_a = const_buf.ptr;
                                    else eager_b = const_buf.ptr;
                                }
                            }
                        }
                        Var* inputs[] = {eager_a, eager_b};
                        if (auto out = try_eager_cuda_code(out_shape, dtype, inputs, 2,
                                {run_eager_binary, static_cast<int>(eager_op)}, "cuda_eager_binary")) {
                            if (no_outer_placement)
                                return make_py_var_typed(Py_TYPE(self), move(out), false);
                            PyObject* operands[] = {self, other};
                            PyTensorFrontendScope scope(nullptr, operands, 2, false);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                    }
#endif
                    PyObjHolder result;
                    if (accelerator_backend_id() == BackendId::Rocm) {
                        result.assign(fast_binary(self, other, Code));
                        if (!result.obj) return nullptr;
                        if (!is_var(result.obj))
                            return PyObject_CallFunctionObjArgs(eager_binary_fallback[Code], self, other, nullptr);
                    } else if (no_outer_placement) {
                        TensorPlacementScope placement_scope(a->placement);
                        FrontendPrecisionGuard precision_scope(Py_TYPE(self));
                        result.assign(make_py_var_typed(
                            Py_TYPE(self), make_eager_binary(a, b, op), true));
                    } else {
                        PyObject* operands[] = {self, other};
                        PyTensorFrontendScope scope(nullptr, operands, 2, false);
                        result.assign(to_py_object<VarHolder*>(
                            new VarHolder(make_eager_binary(a, b, op))));
                    }
                    if (!result.obj) return nullptr;
                    if ((Code == B_MUL || Code == B_RMUL)
                            && PREDICT_BRANCH_NOT_TAKEN(self_has_dict || other_has_dict)) {
                        PyObject* first = Code % 2 ? other : self;
                        PyObject* second = Code % 2 ? self : other;
                        PyObject* rot_obj = first;
                        PyObject* sin_obj = second;
                        PyObject* src = arithmetic_offer(first, rotate_half_key);
                        if (!src) {
                            src = arithmetic_offer(second, rotate_half_key);
                            rot_obj = second;
                            sin_obj = first;
                        }
                        if (src && is_var(src) && is_var(rot_obj) && is_var(sin_obj)) {
                            auto* rot_h = GET_RAW_PTR(VarHolder, rot_obj);
                            auto* src_h = GET_RAW_PTR(VarHolder, src);
                            if (validate_rotate_half_producer(
                                    rot_h->var, src_h->var, rot_obj, src,
                                    /*require_stamp_for_opaque=*/true,
                                    /*allow_python_opaque_producers=*/false)) {
                                if (!set_rope_sin_tags(result.obj, src, sin_obj, rot_obj))
                                    return nullptr;
                            }
                        }
                    }
                    return result.release();
                }
            } catch (const std::exception& error) {
                if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                return nullptr;
            }
        } else if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
            double val = PyFloat_CheckExact(other)
                ? PyFloat_AS_DOUBLE(other)
                : PyLong_AsDouble(other);
            if (val == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
            } else if (!((Code == B_ADD || Code == B_RADD) && val == 1.0)) {
                try {
                    GraphEntryScope entry{true};
                    auto* shs = GET_RAW_PTR(VarHolder, self);
                    if (PREDICT_BRANCH_NOT_TAKEN(shs->has_conj_in_view())) shs->refresh_conj_if_stale();
                    Var* a = shs->var;
                    const auto dtype = a->dtype();
                    bool plain = (dtype == ns_float32 || dtype == ns_float64)
                        && a->placement.explicit_backend
                        && a->placement.device.backend == BackendId::Cuda;
                    if (plain && (Code == B_ADD || Code == B_RADD)) {
                        plain = !has_any_offer(self, add_offers, 2);
                    }
                    if (plain && (Code == B_MUL || Code == B_RMUL)) {
                        plain = !has_any_offer(self, mul_offers, 5);
                    }
                    if (plain) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (dtype == ns_float32 && a->num == 1 && a->is_finished()
                                && a->is_contiguous()
                                && !has_blocking_torch_wrapper_state(self)
                                && runtime_flag_cuda_kernel_math() == "strict"
                                && std::isfinite(val)
                                && std::isfinite(static_cast<float>(val))) {
                            const int scalar_op = (Code == B_ADD || Code == B_RADD) ? 0
                                : (Code == B_SUB) ? 1
                                : (Code == B_RSUB) ? 2 : 3;
                            Var* inputs[] = {a};
                            if (auto out = try_eager_cuda_code(
                                    a->shape, dtype, inputs, 1,
                                    {run_eager_binary_scalar, scalar_op, 0, val},
                                    "cuda_eager_binary_scalar")) {
                                if (!frontend_placement_request().explicit_backend)
                                    return make_py_var_typed(Py_TYPE(self), move(out), false);
                                PyTensorFrontendScope scope(self, nullptr, 0, false);
                                return to_py_object<VarHolder*>(new VarHolder(move(out)));
                            }
                        }
#endif
                        const NanoString op = Code < B_SUB ? ns_add
                            : Code < B_MUL ? ns_subtract : ns_multiply;
                        if (!frontend_placement_request().explicit_backend) {
                            TensorPlacementScope placement_scope(a->placement);
                            FrontendPrecisionGuard precision_scope(Py_TYPE(self));
                            VarPtr scalar;
                            if (dtype == ns_float32) {
                                float fval = static_cast<float>(val);
                                scalar = make_array(static_cast<const void*>(&fval), {}, ns_float32);
                            } else {
                                scalar = make_array(static_cast<const void*>(&val), {}, ns_float64);
                            }
                            scalar->set_stop_grad();
                            Var* lhs = a;
                            Var* rhs = scalar.ptr;
                            if (Code % 2) std::swap(lhs, rhs);
                            return make_py_var_typed(
                                Py_TYPE(self), make_eager_binary(lhs, rhs, op), true);
                        }
                        PyTensorFrontendScope scope(self, nullptr, 0, false);
                        VarPtr scalar;
                        if (dtype == ns_float32) {
                            float fval = static_cast<float>(val);
                            scalar = make_array(static_cast<const void*>(&fval), {}, ns_float32);
                        } else {
                            scalar = make_array(static_cast<const void*>(&val), {}, ns_float64);
                        }
                        scalar->set_stop_grad();
                        Var* lhs = a;
                        Var* rhs = scalar.ptr;
                        if (Code % 2) std::swap(lhs, rhs);
                        return to_py_object<VarHolder*>(
                            new VarHolder(make_eager_binary(lhs, rhs, op)));
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    } else if (!amp_reg
            && PyThreadState_GetID(PyThreadState_Get()) == eager_binding_thread
            && eager_autocast_order && PyList_GET_SIZE(eager_autocast_order) == 0
            && (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                || (eager_param_type && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_param_type)))
            && (Py_TYPE(other) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                || (eager_param_type && Py_TYPE(other) == reinterpret_cast<PyTypeObject*>(eager_param_type)))) {
        try {
            GraphEntryScope entry{true};
            auto* sh = GET_RAW_PTR(VarHolder, self);
            auto* oh = GET_RAW_PTR(VarHolder, other);
            if (PREDICT_BRANCH_NOT_TAKEN(sh->has_conj_in_view())) sh->refresh_conj_if_stale();
            if (PREDICT_BRANCH_NOT_TAKEN(oh->has_conj_in_view())) oh->refresh_conj_if_stale();
            Var* a = sh->var;
            Var* b = oh->var;
            const auto dtype = a->dtype();
            const bool same_place = a->placement.explicit_backend && b->placement.explicit_backend
                && a->placement == b->placement && a->device_id == b->device_id
                && (a->placement.device.backend == BackendId::Cuda
                    || a->placement.device.backend == BackendId::Cpu);
            bool plain = same_place && dtype == b->dtype()
                && (is_floating(dtype) || (dtype.is_int() && !is_uint(dtype)))
                && !has_blocking_torch_wrapper_state(self)
                && !has_blocking_torch_wrapper_state(other);
            if (plain && (Code == B_ADD || Code == B_RADD)) {
                plain = !has_any_offer(self, add_offers, 2)
                    && !has_any_offer(other, add_offers, 2);
            }
            if (plain && (Code == B_MUL || Code == B_RMUL)) {
                if (dtype == ns_float32 && a->placement.device.backend == BackendId::Cuda
                        && ((a->shape.size() == 3 && !a->is_contiguous())
                            || (b->shape.size() == 3 && !b->is_contiguous()))) {
                    plain = false;
                }
                plain = plain && !has_any_offer(self, mul_offers, 5)
                    && !has_any_offer(other, mul_offers, 5)
                    && !arithmetic_offer(self, rotate_half_key)
                    && !arithmetic_offer(other, rotate_half_key);
            }
            if (plain) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (accelerator_backend_id() == BackendId::Cuda
                        && a->placement.device.backend == BackendId::Cuda
                        && (dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16)
                        && a->num > 0 && a->num <= kMaxEagerElementwiseNumel && a->shape == b->shape
                        && a->is_finished() && b->is_finished()
                        && runtime_flag_cuda_kernel_math() == "strict") {
                    const auto eager_op = Code < B_SUB ? FastBinaryOp::Add
                        : Code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
                    PyObject* lo = (Code % 2) ? other : self;
                    PyObject* ro = (Code % 2) ? self : other;
                    PyObject* eager = cuda_eager_binary(lo, ro, static_cast<int>(eager_op));
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
#endif
                const NanoString op = Code < B_SUB ? ns_add
                    : Code < B_MUL ? ns_subtract : ns_multiply;
                VarHolder* lh = (Code % 2) ? oh : sh;
                VarHolder* rh = (Code % 2) ? sh : oh;
                PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(eager_tensor_type));
                TensorPlacementScope place_scope(a->placement);
                Var* av = lh->grad_input();
                Var* bv = rh->grad_input();
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (op == ns_multiply && !runtime_flag_no_grad() && !keep_graph
                        && av->placement.device.backend == BackendId::Cuda
                        && accelerator_backend_id() == BackendId::Cuda
                        && av->num > 0 && av->shape == bv->shape
                        && !graph_capture_active() && !state_capture_active()
                        && !save_mem && !profiler_enable && !step_trace_active()
                        && !async_exec_inflight.load(std::memory_order_acquire)
                        && !autograd_node_hooks_active_count.load(std::memory_order_relaxed)
                        && !saved_tensors_hooks_active_count.load(std::memory_order_relaxed)) {
                    auto fused = training_swiglu(av, bv, Code % 2 ? other : self, false);
                    if (!fused) fused = training_swiglu(bv, av, Code % 2 ? self : other, true);
                    if (fused) return to_py_object<VarHolder*>(new VarHolder(move(fused)));
                }
#endif
                return to_py_object<VarHolder*>(new VarHolder(make_eager_binary(av, bv, op)));
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_CallFunctionObjArgs(eager_binary_fallback[Code], self, other, nullptr);
}

template <int Code>
PyObject* eager_binary_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (n == 1 && !keywords && !torch_dispatch_mode_active) return eager_binary_method<Code>(self, args[0]);
    // The explicit methods also accept other=, as do the Python handlers.
    try {
        PyObjHolder method(PyMethod_New(eager_binary_fallback[Code], self));
        return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyObject* eager_cat(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 2), args, size_t(n), keywords);
    PyObject* fallback = PyTuple_GET_ITEM(state, 2);
    PyObject* dim = nullptr;
    if (!keywords && n == 2) dim = args[1];
    if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
            && PyTuple_GET_ITEM(keywords, 0) == cat_dim_key) dim = args[1];
#ifdef IS_ACL
    try {
    if (((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim)))
            && runtime_flag_no_grad() && !amp_reg && !save_mem && !profiler_enable
            && !step_trace_active() && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Acl
            && PyThreadState_GetID(PyThreadState_Get()) == PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3))
            && PyList_GET_SIZE(PyTuple_GET_ITEM(state, 1)) == 0) {
        PyObject* tensors = args[0];
        if (PyTuple_CheckExact(tensors) || PyList_CheckExact(tensors)) {
            int overflow = 0;
            int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
            if (!overflow) {
                const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
                if (count >= 2 && count <= 32) {
                    PyObject** items = PySequence_Fast_ITEMS(tensors);
                    Var* v0 = nullptr;
                    int dev_id = -1;
                    if (can_eager_cuda_var(items[0], v0, dev_id)
                            && (!v0->placement.explicit_backend || v0->placement.device.backend == BackendId::Acl)) {
                        int nd = static_cast<int>(v0->shape.size());
                        int64 d = axis < 0 ? axis + nd : axis;
                        if (nd >= 1 && nd <= 8 && d >= 0 && d < nd) {
                            std::vector<Var*> vars;
                            vars.reserve(static_cast<size_t>(count));
                            vars.push_back(v0);
                            int64 cat_dim_sum = v0->shape[d];
                            bool all_ok = true;
                            for (Py_ssize_t i = 1; i < count; ++i) {
                                Var* vi = nullptr;
                                int dev_i = -1;
                                if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                                        || vi->dtype() != v0->dtype()
                                        || static_cast<int>(vi->shape.size()) != nd
                                        || (vi->placement.explicit_backend && vi->placement.device.backend != BackendId::Acl)) {
                                    all_ok = false;
                                    break;
                                }
                                for (int k = 0; k < nd; ++k) {
                                    if (k != d && vi->shape[k] != v0->shape[k]) {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if (!all_ok) break;
                                cat_dim_sum += vi->shape[d];
                                vars.push_back(vi);
                            }
                            if (all_ok) {
                                NanoVector out_shape;
                                for (int k = 0; k < nd; ++k)
                                    out_shape.push_back_check_overflow(k == d ? cat_dim_sum : v0->shape[k]);
                                VarPtr out;
                                bool launched = false;
                                {
                                    FastEagerCudaScope scope(dev_id, true);
                                    out = alloc_cuda_var(out_shape, v0->dtype(), dev_id, false);
                                    launched = acl_eager_cat(vars, static_cast<int>(d), out.ptr);
                                }
                                if (launched) {
                                    return wrap_like(items[0], new VarHolder(std::move(out)));
                                }
                            }
                        }
                    } else if (count == 2 && (axis == -1 || axis == 3)
                            && !keep_graph && !graph_capture_active() && !state_capture_active()
                            && async_exec_inflight.load(std::memory_order_acquire) == 0
                            && acl_eager_autocast_clear()
                            && !frontend_placement_request().explicit_backend
                            && rotate_half_key && concat_selector_unchanged()
                            && acl_eager_concat_sole_ok() && acl_eager_rope_sole_ok()) {
                        auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
                        if (Py_TYPE(items[0]) == type && Py_TYPE(items[1]) == type
                                && type->tp_getattro == PyObject_GenericGetAttr
                                && GET_INITED_FLAG(VarHolder, 1, items[0])
                                && GET_INITED_FLAG(VarHolder, 1, items[1])
                                && !has_blocking_torch_wrapper_state(items[0])
                                && !has_blocking_torch_wrapper_state(items[1])) {
                            GraphEntryScope entry{true};
                            Var* neg_v = GET_RAW_PTR(VarHolder, items[0])->var;
                            Var* pos_v = GET_RAW_PTR(VarHolder, items[1])->var;
                            if (neg_v && pos_v && !neg_v->is_finished()
                                    && neg_v->shape.size() == 4 && pos_v->shape.size() == 4
                                    && neg_v->shape == pos_v->shape && neg_v->num > 0
                                    && neg_v->dtype() == pos_v->dtype()
                                    && (neg_v->dtype() == ns_float32 || neg_v->dtype() == ns_float16
                                        || (neg_v->dtype() == ns_bfloat16 && acl_soc_supports_bfloat16()))
                                    && acl_pending_or_ready_placement_ok(neg_v)
                                    && acl_pending_or_ready_placement_ok(pos_v)
                                    && neg_v->placement == pos_v->placement
                                    && can_read_original_storage(neg_v)
                                    && can_read_original_storage(pos_v)) {
                                VarPtr source = matching_rotate_half_source_owned(neg_v, pos_v, 3);
                                if (source && source->dtype() == neg_v->dtype()
                                        && acl_pending_or_ready_placement_ok(source.ptr)
                                        && source->placement == pos_v->placement) {
                                    PyObjHolder original;
                                    {
                                        PyTensorFrontendScope scope(items[1]);
                                        original.assign(to_py_object<VarHolder*>(new VarHolder(std::move(source))));
                                    }
                                    if (!original.obj) return nullptr;
                                    static auto make_mapped_concat =
                                        op_constructor<VarPtr, vector<Var*>&&, int>("mapped_concat");
                                    TensorPlacementScope placement_scope(pos_v->placement);
                                    FrontendPrecisionGuard precision_scope(type);
                                    PyObjHolder out(make_py_var_typed(
                                        type, make_mapped_concat({neg_v, pos_v}, 3), true));
                                    if (!out.obj) return nullptr;
                                    if (!set_rotate_half_tags(out.obj, original.obj, /*mark_no_grad=*/false))
                                        return nullptr;
                                    return out.release();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    if (((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim)))
            && (eager_cuda_arithmetic(PyTuple_GET_ITEM(state, 1),
                                     PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3)))
                || (eager_rocm_arithmetic() && rocm_rope_owners_match()))) {
        PyObject* tensors = args[0];
        if (PyTuple_CheckExact(tensors) || PyList_CheckExact(tensors)) {
            auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
            int overflow = 0;
            int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
            if (!overflow) {
                try {
                    GraphEntryScope entry{true};
                    const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
                    auto** items = PySequence_Fast_ITEMS(tensors);
                    const bool rocm = accelerator_backend_id() == BackendId::Rocm;
                    // ROCm concat has a registered owner. Pending pairs can
                    // enter the existing native concat selector directly;
                    // ready pairs retain their direct launcher.
                    bool plain = count >= 2 && count <= 64
                        && (rocm ? (count == 2
                            && kernel_backend_has_no_candidates("tensor.cat_exclusive_cumprod", "rocm")
                            && !kernel_op_registered("tensor.setitem"))
                            : !kernel_op_registered("tensor.concat"));
                    for (Py_ssize_t i = 0; plain && i < count; ++i) {
                        if (Py_TYPE(items[i]) != type
                                || !GET_INITED_FLAG(VarHolder, 1, items[i])
                                || (rocm && (type->tp_getattro != PyObject_GenericGetAttr
                                    || !rocm_cat_type_match(items[i])))) {
                            plain = false;
                            break;
                        }
                        plain = same_accelerator_placement(GET_RAW_PTR(VarHolder, items[0])->var,
                                                   GET_RAW_PTR(VarHolder, items[i])->var);
                    }
                    if (plain) {
                        VarPtr source;
                        if (count == 2 && (axis == -1 || axis == 3)) {
                            Var* negative = GET_RAW_PTR(VarHolder, items[0])->var;
                            Var* positive = GET_RAW_PTR(VarHolder, items[1])->var;
                            if (can_read_original_storage(negative) && can_read_original_storage(positive))
                                source = matching_rotate_half_source_owned(negative, positive, 3);
                            if (source && (source->dtype() != negative->dtype()
                                    || source->dtype() != positive->dtype()
                                    || !same_accelerator_placement(source.ptr, positive)))
                                source = nullptr;
                        }
                        if (!rocm) {
                            PyObjHolder out;
                            out.obj = source ? eager_rotate_half(items[1], source.ptr)
                                             : fast_cat(tensors, axis);
                            if (!out.obj || out.obj != Py_NotImplemented) return out.release();
                        } else if (owners_match(rocm_cat_checks) && concat_selector_unchanged()) {
                            auto* a = GET_RAW_PTR(VarHolder, items[0])->var;
                            auto* b = GET_RAW_PTR(VarHolder, items[1])->var;
                            // Ready operands keep the direct launcher. Pending
                            // operands use the regular native concat selector,
                            // which also owns channel joins and overrides.
                            if ((!a->is_finished() || !b->is_finished())
                                    && kernel_is_sole_provider("tensor.concat", "rocm",
                                        rocm_cat_provider, rocm_cat_supports, a->dtype())) {
                                PyObjHolder out;
                                if (source) {
                                    out.obj = eager_rotate_half(items[1], source.ptr);
                                    if (!out.obj) return nullptr;
                                    if (out.obj != Py_NotImplemented) return out.release();
                                    Py_DECREF(out.obj);
                                    out.obj = nullptr;
                                }
                                out.obj = fast_cat(tensors, axis);
                                if (!out.obj) return nullptr;
                                if (out.obj != Py_NotImplemented && is_var(out.obj)) {
                                    if (!GET_RAW_PTR(VarHolder, out.obj)->var->is_stop_grad())
                                        GET_RAW_PTR(VarHolder, out.obj)->stop_grad();
                                    if ((axis == -1 || axis == 3) && GET_RAW_PTR(VarHolder, out.obj)->var->shape.size() == 4) {
                                        PyObjHolder original;
                                        original.obj = rotate_half_source(items[0], items[1], 3);
                                        if (!original.obj) return nullptr;
                                        if (original.obj != Py_None
                                                && !set_rotate_half_tags(out.obj, original.obj, /*mark_no_grad=*/false))
                                            return nullptr;
                                    }
                                    return out.release();
                                }
                                if (out.obj != Py_NotImplemented) return out.release();
                            }
                        }
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}

bool graph_replay_stack_active() {
    if (!eager_graph_replay_state) return false;
    PyObject* stack = PyObject_GetAttr(eager_graph_replay_state, stack_attr_key);
    if (!stack) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            // Cache empty tuple on this thread's local state to avoid repeated
            // AttributeError allocations on subsequent calls.
            PyObjHolder empty_tuple(PyTuple_New(0));
            if (empty_tuple.obj) {
                if (PyObject_SetAttr(eager_graph_replay_state, stack_attr_key, empty_tuple.obj) < 0)
                    PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            return false;
        }
        PyErr_Clear();
        return true;
    }
    bool active = PyTuple_Check(stack) ? (PyTuple_GET_SIZE(stack) > 0) : (PyObject_IsTrue(stack) != 0);
    Py_DECREF(stack);
    return active;
}

PyObject* eager_copy_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    bool copy_args_ok = (n == 1 && !keywords) || (n == 2 && !keywords && PyBool_Check(args[1]));
    if (!copy_args_ok && n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1) {
        PyObject* kw = PyTuple_GET_ITEM(keywords, 0);
        if (PyUnicode_CheckExact(kw) && PyUnicode_CompareWithASCIIString(kw, "non_blocking") == 0
                && PyBool_Check(args[1]))
            copy_args_ok = true;
    }
#if !(defined(IS_ROCM) && !defined(IS_COREX))
    bool non_blocking = false;
#endif
    if (copy_args_ok && (n == 2 || (n == 1 && keywords))) {
        if (!PyBool_Check(args[1])) {
            copy_args_ok = false;
        }
#if !(defined(IS_ROCM) && !defined(IS_COREX))
        else {
            non_blocking = (args[1] == Py_True);
        }
#endif
    }
    if (copy_args_ok
            && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            GraphEntryScope entry{true};
#if defined(IS_ROCM) && !defined(IS_COREX)
            if (try_rocm_fresh_copy(self, args[0])) {
#else
            if (cuda_fast_copy_impl(self, args[0], non_blocking)) {
#endif
                Py_INCREF(self);
                return self;
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    PyObjHolder method;
    method.obj = PyMethod_New(eager_copy_fallback, self);
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

template <int OpCode, int FallbackSlot>
PyObject* eager_inplace_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        PyObject* other_obj = nullptr;
        PyObject* alpha_obj = nullptr;
        bool args_ok = false;
        if (n == 1 && !keywords) {
            other_obj = args[0];
            args_ok = true;
        } else if (OpCode == 0 || OpCode == 1) {
            if (n == 2 && !keywords) {
                other_obj = args[0];
                alpha_obj = args[1];
                args_ok = true;
            } else if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
                    && PyTuple_GET_ITEM(keywords, 0) == alpha_kw_key) {
                other_obj = args[0];
                alpha_obj = args[1];
                args_ok = true;
            }
        }
        if (args_ok) {
            double alpha = 1.0;
            bool alpha_is_int = true;
            int64_t alpha_i64 = 1;
            bool alpha_ok = true;
            if (alpha_obj) {
                if (!PyBool_Check(alpha_obj) && PyLong_CheckExact(alpha_obj)) {
                    int ovf = 0;
                    long long v = PyLong_AsLongLongAndOverflow(alpha_obj, &ovf);
                    if (ovf != 0 || PyErr_Occurred()) {
                        PyErr_Clear();
                        alpha_ok = false;
                    } else {
                        alpha_i64 = static_cast<int64_t>(v);
                        alpha = static_cast<double>(v);
                        alpha_is_int = true;
                    }
                } else if (PyFloat_CheckExact(alpha_obj)) {
                    alpha = PyFloat_AS_DOUBLE(alpha_obj);
                    alpha_is_int = false;
                } else {
                    alpha_ok = false;
                }
            }
            if (alpha_ok) {
                try {
                    GraphEntryScope entry{true};
                    if (cuda_fast_inplace_arith_impl(
                            self, other_obj, alpha, alpha_is_int, alpha_i64, OpCode)) {
                        Py_INCREF(self);
                        return self;
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    PyObjHolder method(PyMethod_New(eager_inplace_fallback[FallbackSlot], self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
// Match a pending 1-op or 2-op float32 scalar affine chain on a finished
// contiguous CUDA tensor (e.g. `src * a + b`, `src * a`, `src + b`, `b - src * a`).
bool match_pending_affine_f32(Var* y, Var*& out_src, float& out_a, float& out_b, int& out_mode, int dev_id) {
    if (!y || y->is_finished() || y->dtype() != ns_float32) return false;
    Op* op1 = y->input();
    if (!op1 || !op1->is_op(op_ids::binary()) || op1->_inputs.size() != 2) return false;
    NanoString ns1 = op1->ns;
    if (ns1 != ns_add && ns1 != ns_subtract && ns1 != ns_multiply) return false;
    Var* in0 = op1->input(0);
    Var* in1 = op1->input(1);
    if (!in0 || !in1) return false;

    float s1 = 0.0f;
    bool lhs_scalar = false;
    Var* main1 = nullptr;
    if (!in1->is_finished() && extract_pending_host_f32(in1, s1)) {
        main1 = in0;
        lhs_scalar = false;
    } else if (!in0->is_finished() && extract_pending_host_f32(in0, s1)) {
        main1 = in1;
        lhs_scalar = true;
    } else {
        return false;
    }

    auto is_ready_src = [&](Var* v) {
        return v && v->is_finished() && v->mem_ptr && v->allocator && v->allocator->is_cuda()
            && v->is_contiguous() && v->dtype() == ns_float32 && v->shape == y->shape
            && v->device_id == dev_id && !v->flag(VarFlags::_kept)
            && !v->flag(VarFlags::_execution_failed);
    };

    if (is_ready_src(main1)) {
        out_src = main1;
        if (ns1 == ns_multiply) {
            out_a = s1; out_b = 0.0f; out_mode = 3;
        } else if (ns1 == ns_add) {
            out_a = 1.0f; out_b = s1; out_mode = 4;
        } else {
            out_a = 1.0f; out_b = s1; out_mode = lhs_scalar ? 6 : 5;
        }
        return true;
    }

    // 2-op chain: (src * a) +/- b or b +/- (src * a)
    if ((ns1 == ns_add || ns1 == ns_subtract) && !main1->is_finished()
            && !main1->holder && !main1->share_src && !main1->share_next
            && main1->_outputs.size() == 1
            && main1->shape == y->shape && main1->dtype() == ns_float32) {
        Op* op0 = main1->input();
        if (op0 && op0->is_op(op_ids::binary()) && op0->ns == ns_multiply && op0->_inputs.size() == 2) {
            Var* m0 = op0->input(0);
            Var* m1 = op0->input(1);
            float s0 = 0.0f;
            Var* src_cand = nullptr;
            if (m1 && !m1->is_finished() && extract_pending_host_f32(m1, s0)) {
                src_cand = m0;
            } else if (m0 && !m0->is_finished() && extract_pending_host_f32(m0, s0)) {
                src_cand = m1;
            }
            if (is_ready_src(src_cand)) {
                out_src = src_cand;
                out_a = s0;
                out_b = s1;
                if (ns1 == ns_add) out_mode = 0;
                else out_mode = lhs_scalar ? 2 : 1;
                return true;
            }
        }
    }
    return false;
}
#endif


#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
static inline bool parse_direct_reduce_args(
    PyObject* const* args, Py_ssize_t n, PyObject* keywords,
    bool& has_dim, int64& dim_val, bool& keepdim
) {
    has_dim = false;
    dim_val = 0;
    keepdim = false;
    bool has_keepdim = false;
    if (n > 2) return false;
    if (n >= 1) {
        PyObject* d = args[0];
        if (d == Py_None) {
            has_dim = false;
        } else if (PyLong_CheckExact(d) && !PyBool_Check(d)) {
            int overflow = 0;
            dim_val = PyLong_AsLongLongAndOverflow(d, &overflow);
            if (overflow || (dim_val == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                return false;
            }
            has_dim = true;
        } else {
            return false;
        }
    }
    if (n == 2) {
        if (!PyBool_Check(args[1])) return false;
        keepdim = (args[1] == Py_True);
        has_keepdim = true;
    }
    if (keywords) {
        static PyObject* k_dim = PyUnicode_InternFromString("dim");
        static PyObject* k_keepdim = PyUnicode_InternFromString("keepdim");
        const Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* k = PyTuple_GET_ITEM(keywords, i);
            PyObject* v = args[n + i];
            if (k == k_dim) {
                if (n >= 1) return false;
                if (v == Py_None) {
                    has_dim = false;
                } else if (PyLong_CheckExact(v) && !PyBool_Check(v)) {
                    int overflow = 0;
                    dim_val = PyLong_AsLongLongAndOverflow(v, &overflow);
                    if (overflow || (dim_val == -1 && PyErr_Occurred())) {
                        PyErr_Clear();
                        return false;
                    }
                    has_dim = true;
                } else {
                    return false;
                }
            } else if (k == k_keepdim) {
                if (has_keepdim || !PyBool_Check(v)) return false;
                keepdim = (v == Py_True);
                has_keepdim = true;
            } else {
                return false;
            }
        }
    }
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static inline PyObject* try_direct_reduce_method(
    PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords, bool is_mean
) {
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || !eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
            || runtime_flag_cuda_kernel_math() != "strict") {
        return nullptr;
    }
    bool has_dim = false;
    int64 dim_val = 0;
    bool keepdim = false;
    if (!parse_direct_reduce_args(args, n, keywords, has_dim, dim_val, keepdim))
        return nullptr;
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_disp = PyUnicode_InternFromString("_jt_op_dispatch");
        PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
        if ((fc && fc != Py_False) || PyDict_GetItem(*dict_ptr, k_disp) != nullptr)
            return nullptr;
    }
    if (has_blocking_torch_wrapper_state(self)) return nullptr;
    if (has_dim && dim_val < -1) return nullptr;
    const auto& entry = lookup_backend_op(BackendId::Cuda, BackendOpSlot::ReduceExt);
    if (!entry.py_fn) return nullptr;
    GraphEntryScope graph_entry{true};
    Var* v = GET_RAW_PTR(VarHolder, self)->var;
    if (!v || !v->is_finished() || v->num <= 0) return nullptr;
    const NanoString dt = v->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return nullptr;
    const int nd = static_cast<int>(v->shape.size());
    if (nd < 1) return nullptr;
    PyObjHolder dim_mode_hold;
    PyObject* mode_arg = Py_True;
    if (has_dim) {
        if (dim_val == -1) {
            mode_arg = Py_False;
        } else {
            if (dim_val != nd - 1) return nullptr;
            dim_mode_hold.assign(PyLong_FromLongLong(dim_val));
            if (!dim_mode_hold.obj) return nullptr;
            mode_arg = dim_mode_hold.obj;
        }
    }
    static PyObject* k_sum = PyLong_FromLong(6);
    static PyObject* k_mean = PyLong_FromLong(7);
    static PyObject* k_zero = PyFloat_FromDouble(0.0);
    PyObject* rargs[5] = {
        self,
        is_mean ? k_mean : k_sum,
        k_zero,
        keepdim ? Py_True : Py_False,
        mode_arg,
    };
    PyTensorFrontendScope frontend(Py_TYPE(self));
    return entry.py_fn(rargs, 5);
}
#elif defined(IS_ACL)
static inline PyObject* try_acl_direct_reduce_method(
    PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords, bool is_mean
) {
    if (Py_TYPE(self) != reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            || Py_TYPE(self)->tp_getattro != PyObject_GenericGetAttr
            || PyThreadState_GetID(PyThreadState_Get()) != eager_binding_thread
            || !eager_autocast_order || PyList_GET_SIZE(eager_autocast_order) != 0
            || !runtime_flag_no_grad() || amp_reg || keep_graph || save_mem
            || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl) {
        return nullptr;
    }
    bool has_dim = false;
    int64 dim_val = 0;
    bool keepdim = false;
    if (!parse_direct_reduce_args(args, n, keywords, has_dim, dim_val, keepdim))
        return nullptr;
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_disp = PyUnicode_InternFromString("_jt_op_dispatch");
        PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
        if ((fc && fc != Py_False) || PyDict_GetItem(*dict_ptr, k_disp) != nullptr)
            return nullptr;
    }
    if (has_blocking_torch_wrapper_state(self)) return nullptr;
    GraphEntryScope graph_entry{true};
    VarHolder* vh = GET_RAW_PTR(VarHolder, self);
    Var* v = vh ? vh->var : nullptr;
    if (!v || !v->is_finished() || !v->mem_ptr || v->num <= 0 || v->is_meta
            || v->flag(VarFlags::_execution_failed))
        return nullptr;
    if (!acl_eager_var_placement_ok(v)) return nullptr;
    const Device dev = allocation_device(v->allocator);
    const bool keep_implicit = !v->placement.explicit_backend;
    const NanoString dt = v->dtype();
    if (dt != ns_float32 && dt != ns_float16
            && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
        return nullptr;
    const int nd = static_cast<int>(v->shape.size());
    if (nd < 1 || nd > 8) return nullptr;
    if (!v->is_contiguous()) {
        if (v->storage_span_bytes() <= 0) return nullptr;
        for (int i = 0; i < nd; ++i) {
            if (v->storage_stride(i) < 0) return nullptr;
        }
    }
    std::vector<int64_t> dims;
    NanoVector out_shape;
    if (has_dim) {
        int64 d = dim_val < 0 ? dim_val + nd : dim_val;
        if (d < 0 || d >= nd) return nullptr;
        dims.push_back(static_cast<int64_t>(d));
        for (int i = 0; i < nd; ++i) {
            if (i == d) {
                if (keepdim) out_shape.push_back(1);
            } else {
                out_shape.push_back(v->shape[i]);
            }
        }
    } else {
        dims.reserve(static_cast<size_t>(nd));
        for (int i = 0; i < nd; ++i) {
            dims.push_back(static_cast<int64_t>(i));
            if (keepdim) out_shape.push_back(1);
        }
    }
    VarPtr out;
    {
        FastEagerCudaScope scope(dev.index, true);
        if (!scope.try_entry.owns) return nullptr;
        out = alloc_cuda_var(out_shape, dt, dev.index, out_shape.size() == 0);
        if (keep_implicit) out->placement = TensorPlacement{};
        StepTraceDirectOpScope trace(is_mean ? "acl_eager_mean" : "acl_eager_sum",
                                     dev.index, out->size);
        if (!acl_eager_reduce(v, dims, keepdim, is_mean, out.ptr))
            return nullptr;
    }
    return wrap_like(self, new VarHolder(std::move(out)));
}
#endif
#endif

PyObject* eager_mean_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return call_method_fallback(eager_mean_fallback, self, args, n, keywords);
#if defined(IS_CUDA) && !defined(IS_COREX)
    try {
        if (PyObject* direct = try_direct_reduce_method(self, args, n, keywords, true)) {
            return direct;
        }
        if (PyErr_Occurred()) return nullptr;
#if !defined(_WIN32)
        // Preserve pending FP32 affine-mean fusion for unfinished `x.mean()`.
        if (n == 0 && !keywords
                && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
                && eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
                && !save_mem && !profiler_enable
                && !graph_capture_active() && !state_capture_active()
                && async_exec_inflight.load(std::memory_order_acquire) == 0
                && runtime_flag_cuda_kernel_math() == "strict") {
            GraphEntryScope entry{true};
            auto* holder = GET_RAW_PTR(VarHolder, self);
            Var* v = holder->var;
            const int cur_dev = current_device();
            if (v->dtype() == ns_float32 && v->num > 0
                    && !v->is_finished() && !v->autograd_alias
                    && v->placement.explicit_backend
                    && v->placement.device.backend == BackendId::Cuda
                    && v->device_id == cur_dev && cur_dev >= 0 && cur_dev < 64
                    && !v->flag(VarFlags::_kept) && !v->flag(VarFlags::_execution_failed)
                    && !frontend_placement_request().explicit_backend) {
                bool force_cpu = false;
                PyObject** dict_ptr = _PyObject_GetDictPtr(self);
                if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
                    static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
                    PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
                    if (fc && fc != Py_False) force_cpu = true;
                }
                if (!force_cpu && can_replace_pending_var(self, nullptr)) {
                    Var* src = nullptr;
                    float a = 1.0f, b = 0.0f;
                    int mode = 0;
                    if (match_pending_affine_f32(v, src, a, b, mode, cur_dev)) {
                        FastEagerCudaScope scope(cur_dev, true);
                        VarPtr out_y = alloc_cuda_var(v->shape, ns_float32, cur_dev, false);
                        VarPtr out_mean = alloc_cuda_var({}, ns_float32, cur_dev, true);
                        StepTraceDirectOpScope trace(
                            "eager_affine_mean", cur_dev, out_y->size + out_mean->size);
                        if (fast_mean_nvrtc_launch_affine_mean(
                                static_cast<const float*>(src->mem_ptr),
                                static_cast<float*>(out_y->mem_ptr),
                                static_cast<float*>(out_mean->mem_ptr),
                                v->num, a, b, mode, cur_dev)) {
                            auto ver = v->peek_storage_version();
                            if (ver) out_y->set_storage_version(std::move(ver));
                            VarHolder rep_holder(std::move(out_y));
                            holder->swap(&rep_holder);
                            return make_py_var_typed(Py_TYPE(self), std::move(out_mean), false);
                        }
                    }
                }
            }
        }
#endif
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* direct = try_acl_direct_reduce_method(self, args, n, keywords, true)) {
            return direct;
        }
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    PyObjHolder method(PyMethod_New(eager_mean_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_sum_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return call_method_fallback(eager_sum_fallback, self, args, n, keywords);
#if defined(IS_CUDA) && !defined(IS_COREX)
    try {
        if (PyObject* direct = try_direct_reduce_method(self, args, n, keywords, false)) {
            return direct;
        }
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#elif defined(IS_ACL)
    try {
        if (PyObject* direct = try_acl_direct_reduce_method(self, args, n, keywords, false)) {
            return direct;
        }
        if (PyErr_Occurred()) return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
#endif
    PyObjHolder method(PyMethod_New(eager_sum_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

inline void install_eager_mean_if_ready() {
    if (!eager_tensor_type) return;
    auto* ttype = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (!ttype->tp_dict) return;
    static PyMethodDef mean_method = {
        "mean", reinterpret_cast<PyCFunction>(eager_mean_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef sum_method = {
        "sum", reinterpret_cast<PyCFunction>(eager_sum_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    if (!eager_mean_checked) {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, "mean");
        if (existing) {
            if (Py_TYPE(existing) == &PyMethodDescr_Type
                    && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &mean_method) {
                eager_mean_checked = true;
            } else if (PyFunction_Check(existing)) {
                PyObject* fname = PyObject_GetAttrString(existing, "__name__");
                bool is_method_mean = fname && PyUnicode_CheckExact(fname)
                    && strcmp(PyUnicode_AsUTF8(fname), "_method_mean") == 0;
                Py_XDECREF(fname);
                if (is_method_mean) {
                    replace_reference(eager_mean_fallback, existing);
                    PyObjHolder descr(PyDescr_NewMethod(ttype, &mean_method));
                    if (descr.obj && PyObject_SetAttrString(eager_tensor_type, "mean", descr.obj) == 0) {
                        eager_mean_checked = true;
                    } else {
                        PyErr_Clear();
                    }
                }
            }
        }
    }
    if (!eager_sum_checked) {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, "sum");
        if (existing) {
            if (Py_TYPE(existing) == &PyMethodDescr_Type
                    && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &sum_method) {
                eager_sum_checked = true;
            } else if (PyFunction_Check(existing)) {
                PyObject* fname = PyObject_GetAttrString(existing, "__name__");
                bool is_method_sum = fname && PyUnicode_CheckExact(fname)
                    && strcmp(PyUnicode_AsUTF8(fname), "_torch_var_sum") == 0;
                Py_XDECREF(fname);
                if (is_method_sum) {
                    replace_reference(eager_sum_fallback, existing);
                    PyObjHolder descr(PyDescr_NewMethod(ttype, &sum_method));
                    if (descr.obj && PyObject_SetAttrString(eager_tensor_type, "sum", descr.obj) == 0) {
                        eager_sum_checked = true;
                    } else {
                        PyErr_Clear();
                    }
                }
            }
        }
    }
}

} // namespace

namespace compat_fast_detail {
void maybe_install_eager_mean() {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked || !eager_sum_checked))
        install_eager_mean_if_ready();
}
} // namespace compat_fast_detail

namespace {

PyObject* eager_getitem_call(PyObject* self, PyObject* index) {
    if (!torch_dispatch_mode_active && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && eager_core_dict
            && PyDict_GetItem(eager_core_dict, fast_getitem_key) == eager_orig_fast_getitem) {
        try {
            GraphEntryScope entry{true};
            PyObject* fast = fast_getitem(self, index);
            if (fast != Py_NotImplemented) return fast;
            Py_DECREF(fast);
        } catch (const UserIndexError& error) {
            // This Torch-only slot bypasses the Python indexing adapter.
            if (!PyErr_Occurred()) {
                string message = error.what();
                auto location = message.rfind(" (getitem_op.cc:");
                if (location != string::npos) message.resize(location);
                PyErr_SetString(PyExc_IndexError, message.c_str());
            }
            return nullptr;
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_CallFunctionObjArgs(eager_getitem_fallback, self, index, nullptr);
}


PyObject* eager_truediv_fallback[2] = {};

template <bool Reflected>
PyObject* eager_truediv_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!torch_dispatch_mode_active && n == 1 && !keywords
            && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
            && runtime_flag_cuda_kernel_math() == "strict") {
        PyObject* other = args[0];
        if (Py_TYPE(other) == Py_TYPE(self)) {
            try {
                GraphEntryScope entry{true};
                if (!has_blocking_torch_wrapper_state(self)
                        && !has_blocking_torch_wrapper_state(other)) {
                    Var* a = GET_RAW_PTR(VarHolder, self)->var;
                    Var* b = GET_RAW_PTR(VarHolder, other)->var;
                    if (Reflected) std::swap(a, b);
                    const bool same_or_scalar1 = (a->shape == b->shape)
                        || (a->num == 1 && b->num == 1);
                    if (a->dtype() == ns_float32 && b->dtype() == ns_float32
                            && a->num > 0 && a->num <= kMaxEagerElementwiseNumel && same_or_scalar1
                            && a->is_finished() && b->is_finished()
                            && same_accelerator_placement(a, b)) {
                        const NanoVector& out_shape = (a->shape.size() >= b->shape.size())
                            ? a->shape : b->shape;
                        Var* inputs[] = {a, b};
                        if (auto out = try_eager_cuda_code(
                                out_shape, ns_float32, inputs, 2,
                                {run_eager_binary, static_cast<int>(FastBinaryOp::Div)},
                                "cuda_eager_truediv")) {
                            if (!frontend_placement_request().explicit_backend)
                                return make_py_var_typed(Py_TYPE(self), move(out), false);
                            PyObject* operands[] = {self, other};
                            PyTensorFrontendScope scope(nullptr, operands, 2, false);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                    }
                }
            } catch (const std::exception& error) {
                if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                return nullptr;
            }
        } else if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
            double val = PyFloat_CheckExact(other)
                ? PyFloat_AS_DOUBLE(other)
                : PyLong_AsDouble(other);
            if (val == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
            } else if (std::isfinite(val) && std::isfinite(static_cast<float>(val))) {
                try {
                    GraphEntryScope entry{true};
                    if (!has_blocking_torch_wrapper_state(self)) {
                        Var* a = GET_RAW_PTR(VarHolder, self)->var;
                        if (a->dtype() == ns_float32 && a->num == 1
                                && a->is_finished() && a->is_contiguous()
                                && a->placement.explicit_backend
                                && a->placement.device.backend == BackendId::Cuda) {
                            Var* inputs[] = {a};
                            if (auto out = try_eager_cuda_code(
                                    a->shape, ns_float32, inputs, 1,
                                    {run_eager_binary_scalar, Reflected ? (PyFloat_CheckExact(other) ? 6 : 5) : 4, 0, val},
                                    "cuda_eager_truediv_scalar")) {
                                if (!frontend_placement_request().explicit_backend)
                                    return make_py_var_typed(Py_TYPE(self), move(out), false);
                                PyTensorFrontendScope scope(self, nullptr, 0, false);
                                return to_py_object<VarHolder*>(new VarHolder(move(out)));
                            }
                        }
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
#endif
    PyObject* fb = eager_truediv_fallback[Reflected ? 1 : 0];
    if (n == 1 && !keywords)
        return PyObject_CallFunctionObjArgs(fb, self, args[0], nullptr);
    PyObjHolder method(PyMethod_New(fb, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

PyObject* eager_setitem_fallback = nullptr;

PyObject* eager_setitem_call(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (n == 2 && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && !graph_replay_stack_active()) {
        try {
            if (!keep_graph && !graph_capture_active() && !state_capture_active()
                    && is_plain_frontend_var(args[1])) {
                // Drain any in-flight async worker submission and surface any
                // saved worker exception (CPU-only, no GPU sync) so in-place
                // slice writes (e.g. KV-cache updates) stay finished instead
                // of demoting the cache tensor into a lazy SetitemOp chain.
                async_exec_wait();
            }
            GraphEntryScope entry{true};
            if (cuda_fast_setitem_basic_impl(self, args[0], args[1])) {
                Py_RETURN_NONE;
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    if (n == 2)
        return PyObject_CallFunctionObjArgs(eager_setitem_fallback, self, args[0], args[1], nullptr);
    PyObjHolder method(PyMethod_New(eager_setitem_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, static_cast<size_t>(n), nullptr);
}
#endif

} // namespace

void bind_eager_neox_rope(PyObject* provider, PyObject* supports, PyObject* source) {
    Py_INCREF(provider);
    Py_INCREF(supports);
    Py_INCREF(source);
    Py_XDECREF(eager_rope_provider);
    Py_XDECREF(eager_rope_supports);
    Py_XDECREF(eager_rope_source);
    eager_rope_provider = provider;
    eager_rope_supports = supports;
    eager_rope_source = source;
#if PY_VERSION_HEX >= 0x03090000
    // ROCm carries source and owner checks in the source argument so the
    // existing CUDA binding ABI remains unchanged.
    if (supports == Py_None && PyTuple_CheckExact(source) && PyTuple_GET_SIZE(source) == 6) {
        for (int i : {1, 2}) {
            auto* checks = PyTuple_GET_ITEM(source, i);
            USER_CHECK(PyTuple_CheckExact(checks)) << "invalid RoPE owner checks";
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(checks); ++j) {
                auto* row = PyTuple_GET_ITEM(checks, j);
                USER_CHECK(PyTuple_CheckExact(row) && PyTuple_GET_SIZE(row) == 3
                    && PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))) << "invalid RoPE owner";
            }
        }
        replace_reference(rocm_rope_checks, PyTuple_GET_ITEM(source, 1));
        replace_reference(rocm_cat_checks, PyTuple_GET_ITEM(source, 2));
        replace_reference(rocm_cat_provider, PyTuple_GET_ITEM(source, 3));
        replace_reference(rocm_cat_supports, PyTuple_GET_ITEM(source, 4));
        auto* slots = PyTuple_GET_ITEM(source, 5);
        USER_CHECK(PyTuple_CheckExact(slots)) << "invalid concat slots";
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(slots); ++i) {
            auto* slot = PyTuple_GET_ITEM(slots, i);
            USER_CHECK(PyTuple_CheckExact(slot) && PyTuple_GET_SIZE(slot) == 2
                && PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0))) << "invalid concat slot";
        }
        replace_reference(rocm_cat_slots, slots);
        rocm_cat_type_version = 0;
        eager_rope_source = PyTuple_GET_ITEM(source, 0);
        Py_INCREF(eager_rope_source);
        Py_DECREF(source);
    }
#endif
#if PY_VERSION_HEX >= 0x03090000
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
#endif
}

PyObject* compat_eager_arithmetic(PyObject* tensor_type, PyObject* operators,
                                  PyObject* autocast_order, PyObject* cat) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type) && PyTuple_CheckExact(operators)
        && PyTuple_GET_SIZE(operators) == 6 && PyList_CheckExact(autocast_order))
        << "invalid eager arithmetic binding";
    static PyMethodDef methods[] = {
        {"__add__", reinterpret_cast<PyCFunction>(eager_binary_call<B_ADD>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__radd__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RADD>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__sub__", reinterpret_cast<PyCFunction>(eager_binary_call<B_SUB>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rsub__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RSUB>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__mul__", reinterpret_cast<PyCFunction>(eager_binary_call<B_MUL>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rmul__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RMUL>), METH_FASTCALL | METH_KEYWORDS, nullptr},
    };
    const char* addition_keys[] = {"_jt_rope_sin", "_jt_mod_ln_mul"};
    const char* multiply_keys[] = {"_jt_silu_operand", "_jt_gelu_operand",
        "_jt_pointwise_sigmoid_mul", "_jt_plain_ln", "_jt_interleaved_rope"};
    if (!cat_dim_key) {
        cat_dim_key = PyUnicode_InternFromString("dim");
        alpha_kw_key = PyUnicode_InternFromString("alpha");
        stack_attr_key = PyUnicode_InternFromString("stack");
        fast_getitem_key = PyUnicode_InternFromString("_fast_getitem");
        ext_mutable_key = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        rope_sin_key = PyUnicode_InternFromString(addition_keys[0]);
        rotate_half_key = PyUnicode_InternFromString("_jt_rotate_half_src");
        for (size_t i = 0; i < 2; ++i) add_offers[i] = PyUnicode_InternFromString(addition_keys[i]);
        for (size_t i = 0; i < 5; ++i) mul_offers[i] = PyUnicode_InternFromString(multiply_keys[i]);
    }
    eager_mean_checked = false;
    eager_sum_checked = false;
    replace_reference(eager_tensor_type, tensor_type);
    replace_reference(eager_autocast_order, autocast_order);
    eager_binding_thread = PyThreadState_GetID(PyThreadState_Get());
    for (size_t i = 0; i < 6; ++i) {
        replace_reference(eager_binary_fallback[i], PyTuple_GET_ITEM(operators, i));
        PyObjHolder method(PyDescr_NewMethod(
            reinterpret_cast<PyTypeObject*>(tensor_type), &methods[i]));
        if (PyObject_SetAttrString(tensor_type, methods[i].ml_name, method.obj) < 0)
            return nullptr;
    }
    static PyMethodDef copy_method = {
        "copy_", reinterpret_cast<PyCFunction>(eager_copy_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef getitem_method = {
        "__getitem__", reinterpret_cast<PyCFunction>(eager_getitem_call),
        METH_O, nullptr};
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (ttype->tp_dict) {
        PyObject* existing_copy = PyDict_GetItemString(ttype->tp_dict, "copy_");
        if (existing_copy && !(Py_TYPE(existing_copy) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_copy)->d_method == &copy_method)) {
            PyObjHolder gr_mod(PyImport_ImportModule("jittor._runtime.graph_replay"));
            if (gr_mod.obj) {
                PyObjHolder st(PyObject_GetAttrString(gr_mod.obj, "_capture_state"));
                if (st.obj) replace_reference(eager_graph_replay_state, st.obj);
                else PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            replace_reference(eager_copy_fallback, existing_copy);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &copy_method));
            if (PyObject_SetAttrString(tensor_type, "copy_", descr.obj) < 0) return nullptr;
        }
        static PyMethodDef inplace_methods[9] = {
            {"add_",       reinterpret_cast<PyCFunction>(eager_inplace_call<0, 0>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__iadd__",   reinterpret_cast<PyCFunction>(eager_inplace_call<0, 1>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"sub_",       reinterpret_cast<PyCFunction>(eager_inplace_call<1, 2>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__isub__",   reinterpret_cast<PyCFunction>(eager_inplace_call<1, 3>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"mul_",       reinterpret_cast<PyCFunction>(eager_inplace_call<2, 4>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"multiply_",  reinterpret_cast<PyCFunction>(eager_inplace_call<2, 5>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__imul__",   reinterpret_cast<PyCFunction>(eager_inplace_call<2, 6>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"div_",       reinterpret_cast<PyCFunction>(eager_inplace_call<3, 7>), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__itruediv__", reinterpret_cast<PyCFunction>(eager_inplace_call<3, 8>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        };
        for (int i = 0; i < 9; ++i) {
            PyObject* existing_ip = PyDict_GetItemString(ttype->tp_dict, inplace_methods[i].ml_name);
            if (existing_ip && !(Py_TYPE(existing_ip) == &PyMethodDescr_Type
                    && reinterpret_cast<PyMethodDescrObject*>(existing_ip)->d_method == &inplace_methods[i])) {
                replace_reference(eager_inplace_fallback[i], existing_ip);
                PyObjHolder descr(PyDescr_NewMethod(ttype, &inplace_methods[i]));
                if (PyObject_SetAttrString(tensor_type, inplace_methods[i].ml_name, descr.obj) < 0)
                    return nullptr;
            }
        }
        PyObject* existing_getitem = PyDict_GetItemString(ttype->tp_dict, "__getitem__");
        if (existing_getitem && !(Py_TYPE(existing_getitem) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_getitem)->d_method == &getitem_method)) {
            PyObjHolder core_mod(PyImport_ImportModule("jittor_core"));
            if (core_mod.obj) {
                PyObject* cdict = PyModule_GetDict(core_mod.obj);
                PyObject* orig_fg = cdict ? PyDict_GetItem(cdict, fast_getitem_key) : nullptr;
                if (cdict && orig_fg) {
                    replace_reference(eager_core_dict, cdict);
                    replace_reference(eager_orig_fast_getitem, orig_fg);
                    replace_reference(eager_getitem_fallback, existing_getitem);
                    PyObjHolder descr(PyDescr_NewMethod(ttype, &getitem_method));
                    if (PyObject_SetAttrString(tensor_type, "__getitem__", descr.obj) < 0) return nullptr;
                }
            } else {
                PyErr_Clear();
            }
        }
        static PyMethodDef truediv_methods[2] = {
            {"__truediv__",  reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(eager_truediv_call<false>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
            {"__rtruediv__", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(eager_truediv_call<true>)),  METH_FASTCALL | METH_KEYWORDS, nullptr},
        };
        for (int i = 0; i < 2; ++i) {
            PyObject* existing_td = PyDict_GetItemString(ttype->tp_dict, truediv_methods[i].ml_name);
            if (existing_td && !(Py_TYPE(existing_td) == &PyMethodDescr_Type
                    && reinterpret_cast<PyMethodDescrObject*>(existing_td)->d_method == &truediv_methods[i])) {
                replace_reference(eager_truediv_fallback[i], existing_td);
                PyObjHolder descr(PyDescr_NewMethod(ttype, &truediv_methods[i]));
                if (PyObject_SetAttrString(tensor_type, truediv_methods[i].ml_name, descr.obj) < 0)
                    return nullptr;
            }
        }
        static PyMethodDef setitem_method = {
            "__setitem__", reinterpret_cast<PyCFunction>(eager_setitem_call),
            METH_FASTCALL, nullptr};
        PyObject* existing_setitem = PyDict_GetItemString(ttype->tp_dict, "__setitem__");
        if (existing_setitem && !(Py_TYPE(existing_setitem) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_setitem)->d_method == &setitem_method)) {
            replace_reference(eager_setitem_fallback, existing_setitem);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &setitem_method));
            if (PyObject_SetAttrString(tensor_type, "__setitem__", descr.obj) < 0) return nullptr;
        }
    }
    static PyMethodDef cat_method = {"cat", reinterpret_cast<PyCFunction>(eager_cat),
        METH_FASTCALL | METH_KEYWORDS,
        "cat($self, /, tensors, dim=0, out=None, axis=None)\n--\n\n"
        "Concatenate tensors along a dimension."};
    PyObjHolder thread(PyLong_FromUnsignedLongLong(eager_binding_thread));
    PyObjHolder state(PyTuple_Pack(4, tensor_type, autocast_order, cat, thread.obj));
    PyObjHolder owner(PyObject_GetAttrString(cat, "__module__"));
    return PyCFunction_NewEx(&cat_method, state.obj, owner.obj);
#else
    Py_INCREF(cat);
    return cat;
#endif
}

namespace {

// The body below as one kernel, in the same order and precision: float32
// throughout, the input widened and the result narrowed as `.float32()` and
// `.cast()` would. Taken for the output of a code operator -- a Linear's, in
// a transformer's MLP -- where the elementwise chain has nothing on its input
// side to fuse with, under no_grad on CUDA: one operator to build and launch
// instead of five.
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
            for (int k = 0; k < VEC; ++k) {
                out_e[k] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(in_e[k])));
            }
            yv[idx] = out_raw;
        }
        long long tail = nvec * VEC;
        for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
        }
    }
    __global__ static void jt_gelu(const in0_type* __restrict__ x, out0_type* __restrict__ y,
                                   long long n) {
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
        }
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

PyObject* fast_gelu(PyObject* x) {
    if (!is_var(x) || !binary_slots[B_MUL] || !binary_slots[B_RMUL] || !binary_slots[B_RADD]
            || !mark_cpu_like_fn || kernel_op_registered("nn.gelu"))
        return none();
    auto* xh = GET_RAW_PTR(VarHolder, x);
    if (PREDICT_BRANCH_NOT_TAKEN(xh->has_conj_in_view()))
        xh->refresh_conj_if_stale();
    Var* var = xh->var;
    NanoString own = var->dtype();
    if (!is_floating(own)) return none();
    bool low = own == ns_float16 || own == ns_bfloat16;
    if (PyObject* rocm_gelu = try_rocm_fast_gelu(x, var, own, low))
        return rocm_gelu;
    if (PyErr_Occurred()) return nullptr;
    if (!is_var(x)) return none();
    var = GET_RAW_PTR(VarHolder, x)->var;
    if (var->dtype() != own) return none();
    Op* producer = var->input();
    // A CUDA kernel source: only where the accelerator is CUDA (`use_cuda` is
    // also set on ACL).
    if (own != ns_float64 && !amp_reg
            && accelerator_backend_id() == BackendId::Cuda && producer
            && construction_target_backend(var) == BackendId::Cuda
            && var->num > 0 && var->is_contiguous()
            && (runtime_flag_no_grad() || var->is_stop_grad())) {
        const bool code_output = producer->is_op(op_ids::code());
        auto matmul = code_output ? nullptr : get_op_definition("cublas_matmul", false);
        if (code_output || (matmul && producer->is_op(matmul->id))) {
            PyTensorFrontendScope scope(x, nullptr, 0, false);
            static const auto& source = code_source_token("", gelu_source());
            unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(var->shape, own, {var},
                &source, {}, "")));
            out->stop_grad();
            return to_py_object<VarHolder*>(out.release());
        }
    }
    static PyObject* half = PyFloat_FromDouble(0.5);
    static PyObject* one = PyFloat_FromDouble(1.0);
    static PyObject* inv_sqrt2 = PyFloat_FromDouble(0.7071067811865476);
    // Owned references, any of which may be null (a step that declined).
    struct Ref {
        PyObject* obj = nullptr;
        ~Ref() { Py_XDECREF(obj); }
        // A declined step (None) becomes null; an error stays an error.
        bool take(PyObject* out) {
            obj = out;
            if (out && out != Py_None && is_var(out)) return true;
            Py_XDECREF(out);
            obj = nullptr;
            return false;
        }
    } compute, scaled, inner, erf, shifted, out;
    auto bail = []() { return PyErr_Occurred() ? nullptr : none(); };
    PyTensorFrontendScope frontend_scope(x, nullptr, 0, false);
    if (low) {
        compute.obj = wrap_like(x, new VarHolder(
            make_unary(GET_RAW_PTR(VarHolder, x)->var, ns_float32)));
    } else {
        Py_INCREF(x);
        compute.obj = x;
    }
    if (!compute.obj) return nullptr;
    if (!scaled.take(fast_binary(compute.obj, half, B_RMUL))) return bail();
    if (!inner.take(fast_binary(compute.obj, inv_sqrt2, B_MUL))) return bail();
    erf.obj = wrap_like(inner.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, inner.obj)->var, ns_erf)));
    if (!erf.obj) return nullptr;
    if (!shifted.take(fast_binary(erf.obj, one, B_RADD))) return bail();
    if (!out.take(fast_binary(scaled.obj, shifted.obj, B_MUL))) return bail();
    if (!low) {
        PyObject* result = out.obj;
        out.obj = nullptr;
        return result;
    }
    return wrap_like(out.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, out.obj)->var, own)));
}

PyObject* fast_silu(PyObject* x) {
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

namespace {

PyObject* storage_view(PyObject* self, const NanoVector& shape) {
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* src = holder->var;
    const bool allow_phys_data = src->allocator && src->allocator->is_cuda();
    const bool detached_or_ng = var_holder_is_non_trainable_for_view(holder);
    if (detached_or_ng && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && is_plain_frontend_var(self)
            && !has_blocking_torch_wrapper_state(self, allow_phys_data)
            && src->mem_ptr && src->is_finished() && src->allocator
            && src->is_contiguous() && src->num > 0
            && !src->flag(VarFlags::_kept) && !src->flag(VarFlags::_execution_failed)) {
        const int nd = shape.size();
        if (nd > 0 && nd <= 10) {
            int neg_idx = -1;
            int64 known = 1;
            bool ok = true;
            for (int i = 0; i < nd; ++i) {
                int64 d = shape[i];
                if (d == -1) {
                    if (neg_idx >= 0) { ok = false; break; }
                    neg_idx = i;
                } else if (d <= 0) {
                    ok = false; break;
                } else {
                    if (known > std::numeric_limits<int64>::max() / d) { ok = false; break; }
                    known *= d;
                }
            }
            if (ok) {
                int64 inferred = 0;
                if (neg_idx >= 0) {
                    if (known <= 0 || src->num % known != 0) ok = false;
                    else inferred = src->num / known;
                } else if (known != src->num) {
                    ok = false;
                }
                if (ok) {
                    NanoVector resolved;
                    for (int i = 0; i < nd; ++i)
                        resolved.push_back(i == neg_idx ? inferred : shape[i]);
                    int64 stride_buf[10];
                    int64 st = 1;
                    for (int i = nd - 1; i >= 0; --i) {
                        stride_buf[i] = st;
                        st *= resolved[i];
                    }
                    NanoVector out_strides;
                    for (int i = 0; i < nd; ++i) out_strides.push_back(stride_buf[i]);

                    VarPtr vp(resolved, src->dtype());
                    if (materialize_shared_storage_alias(
                            vp.ptr, src, 0,
                            /*share_version=*/true, /*inherit_placement=*/true)) {
                        AutogradPolicyOverride policy_scope({true, true});
                        vp->set_flag(VarFlags::_stop_fuse, 1);
                        if (autograd_policy.stop_outputs_when_inputs_stopped
                                && (vp->dtype().is_float() || vp->dtype().is_complex())) {
                            vp->flags.set(NodeFlags::_stop_grad, 0);
                        } else {
                            vp->set_stop_grad();
                        }
                        vp->finish_pending_liveness();

                        PyTypeObject* wrap_type = Py_TYPE(self);
                        if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
                                && eager_tensor_type) {
                            wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
                        }
                        PyObject* raw_res = make_py_var_typed(wrap_type, std::move(vp), false);
                        if (!raw_res) return nullptr;
                        PyObjHolder result(raw_res);
                        auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
                        out_holder->attach_view(
                            holder,
                            VarViewStep(NanoVector(resolved), NanoVector(out_strides), 0, src->dtype()));
                        return result.release();
                    }
                }
            }
        }
    }
    if (has_blocking_torch_wrapper_state(self, false)) return nullptr;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), shape)));
    out->set_storage_view_of(holder, false);
    return to_py_object<VarHolder*>(out.release());
}
} // namespace

PyObject* fast_view(PyObject* self, PyObject* shape) {
    if (!is_var(self) || !PyTuple_Check(shape)) return none();
    if (PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) return none();
    NanoVector target;
    int inferred = 0;
    if (PyTuple_GET_SIZE(shape) == 1 && Py_TYPE(PyTuple_GET_ITEM(shape, 0)) == &PyjtNanoVector) {
        const NanoVector& nv = *GET_RAW_PTR(NanoVector, PyTuple_GET_ITEM(shape, 0));
        if (nv.size() == 0 || nv.size() > 10) return none();
        for (int i = 0; i < nv.size(); ++i) {
            int64 size = nv[i];
            if (size < -1) return none();
            if (size == -1 && inferred++) return none();
            target.push_back(size);
        }
    } else {
        PyObject* items = shape;
        if (PyTuple_GET_SIZE(shape) == 1) {
            PyObject* first = PyTuple_GET_ITEM(shape, 0);
            // torch.Size is a tuple subclass. Its ordinary tuple iterator has
            // the same integer-shape contract; a user-defined iterator keeps the
            // established Python normalization path and its observable effects.
            if (PyTuple_CheckExact(first) || PyList_CheckExact(first)
                    || (PyTuple_Check(first) && Py_TYPE(first)->tp_iter == PyTuple_Type.tp_iter))
                items = first;
        }
        PyObjHolder seq(PySequence_Fast(items, "shape"));
        if (!seq.obj) return nullptr;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
        if (n == 0 || n > 10) return none();
        PyObject** values = PySequence_Fast_ITEMS(seq.obj);
        for (Py_ssize_t i = 0; i < n; i++) {
            int64 size;
            if (!exact_int(values[i], size)) { PyErr_Clear(); return none(); }
            if (size < -1) return none();
            if (size == -1 && inferred++) return none();
            target.push_back(size);
        }
    }
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    if (!var->is_contiguous() || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return none();
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return none();
    PyObject* res = storage_view(self, target);
    if (!res) {
        if (PyErr_Occurred()) return nullptr;
        return none();
    }
    return res;
}

bool try_ordered_unaliased_inplace(PyObject* self, PyObject* value) {
    const BackendId accel = accelerator_backend_id();
    if (!runtime_flag_no_grad() || graph_capture_active()
            || (accel != BackendId::Cuda && accel != BackendId::Acl)
            || !is_var(self) || !is_var(value)
            || has_blocking_torch_wrapper_state(self)
            || has_blocking_torch_wrapper_state(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    // Stay under the generated binding's graph lock, as assign does. This
    // builds new dependencies; it neither enters nor drains the executor.
    auto* target = GET_RAW_PTR(VarHolder, self);
    auto* val_holder = GET_RAW_PTR(VarHolder, value);
    if (PREDICT_BRANCH_NOT_TAKEN(target->has_conj_in_view() || val_holder->has_conj_in_view()))
        return false;
    Var* a = target->var;
    Var* b = val_holder->var;
    NanoString dtype = a->dtype();
    // WriteBack orders and copies storage without floating-point arithmetic.
    // Integer updates need the same alias/version guards, not a global drain.
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16
            && dtype != ns_int32 && dtype != ns_int64) return false;
    if (a == b || !a->mem_ptr || !a->is_finished() || !a->allocator
            || !a->allocator->is_cuda() || target->view || target->views
            || a->share_src || a->liveness.forward.count() != 1
            || a->capture_owners || a->flag(VarFlags::_kept) || b->flag(VarFlags::_kept)
            || a->flag(VarFlags::_execution_failed) || b->flag(VarFlags::_execution_failed)
            || !a->is_stop_grad() || !b->is_stop_grad()
            || !a->is_contiguous() || !b->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend ? a->placement.device.backend != accel : !runtime_use_cuda())
        return false;
    // Foreign/DLPack allocations may still have consumers in another runtime.
    // Admit only storage from this device's current ordinary allocator stack.
    if (a->allocator != get_allocator(Device{accel, a->device_id}, false))
        return false;
    Op* update = b->input();
    if (!update || !update->saved_storage_versions.empty()) return false;
    bool ok_update = update->is_op(op_ids::binary())
        || (update->is_op(op_ids::setitem())
            && !update->_inputs.empty() && update->inputs().front() == a);
    if (!ok_update) return false;
    bool consumes_target = false;
    for (Var* input : update->inputs())
        consumes_target = consumes_target || input == a;
    if (!consumes_target) return false;
    // An unexecuted native view has no physical share ring yet. Future reads
    // through that alias would not depend on the replacement holder. Also
    // decline if any live producer/consumer recorded a lazy saved storage version.
    if (a->input() && !a->input()->saved_storage_versions.empty()) return false;
    for (Op* reader : a->outputs()) {
        if (!reader->saved_storage_versions.empty()) return false;
        for (Var* output : reader->outputs())
            if (output->share_src == a) return false;
    }
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed))) return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1)) return false;
    {
        // The async executor links allocated aliases under this mutex.
        // Pending aliases were excluded above before their allocation.
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (a->share_next) return false;
    }
    static auto make_write_back = op_constructor<vector<VarPtr>, vector<Var*>&&, vector<Var*>&&>("write_back");
    auto written = make_write_back(vector<Var*>{a}, vector<Var*>{b});
    VarHolder result(move(written[0]));
    // WriteBackOp orders earlier readers and shares the destination's storage
    // and mutation token. assign advances that token exactly once.
    target->assign(&result);
    return true;
}

bool try_defer_unaliased_inplace(PyObject* self, PyObject* value, bool fresh_result,
                                 bool fresh_basic_result) {
    const BackendId accel = accelerator_backend_id();
    if (accel == BackendId::Rocm)
        return fresh_basic_result && try_defer_rocm_basic_setitem(self, value);
    if (!runtime_flag_no_grad() || graph_capture_active()
            || (accel != BackendId::Cuda && accel != BackendId::Acl)
            || !is_var(self) || !is_var(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    // The generated binding holds GraphEntryScope, as assign does. This
    // only constructs/rebinds nodes; entering the executor here would release
    // that graph lock and allow queued work to allocate the pending result.
    auto* target = GET_RAW_PTR(VarHolder, self);
    auto* replacement = GET_RAW_PTR(VarHolder, value);
    if (PREDICT_BRANCH_NOT_TAKEN(target->has_conj_in_view() || replacement->has_conj_in_view()))
        return false;
    Var* a = target->var;
    Var* b = replacement->var;
    NanoString dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    if (a == b || a->mem_ptr || a->is_finished() || target->view || target->views
            || a->share_src || a->share_next
            || !a->is_stop_grad() || !a->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend ? a->placement.device.backend != accel : !runtime_use_cuda())
        return false;
    // These providers allocate a fresh result, rather than a view or an
    // output aliased with an input. Broader producers retain the store path.
    Op* producer = a->input();
    if (!producer || a->_inputs.size() != 1
            || a->flags.get(NodeFlags::_released) || producer->flags.get(NodeFlags::_released)
            || !producer->saved_storage_versions.empty()) return false;
    // Rebinding is safe only for the sole external owner. A released holder
    // or a VarPtr still owns forward liveness even when absent from the ring.
    if (a->holder != target || target->var_holder_prev != target
            || target->var_holder_next != target) return false;
    const int producer_claim = !producer->is_stop_grad()
        && producer->liveness.forward.active();
    if (a->liveness.forward.count() != 1 + producer_claim) return false;
    // Fresh unallocated `empty()` completely overwritten by `copy_(b)` with no
    // aliases or consumers: substitute a lazy `copy(b)` instead of synchronously
    // materializing both the dead `empty` buffer and `b`.
    if (!fresh_result && producer->is_op(op_ids::empty())
            && a->_outputs.empty()
            && a->liveness.backward.count() == 1
            && b->is_contiguous()
            && !b->flag(VarFlags::_execution_failed)) {
        auto version = a->peek_storage_version();
        if (version && (version.use_count() != 2
                || version->externally_visible.load(std::memory_order_relaxed)))
            return false;
        if (a->autograd_alias && (a->autograd_alias.use_count() != 1
                || a->autograd_alias->version.use_count() != 1))
            return false;
        if (!version) version = a->storage_version_token();
        {
            static auto make_copy = op_constructor<VarPtr, Var*>("copy");
            VarHolder copied(make_copy(b));
            copied.var->set_stop_grad();
            target->assign(&copied);
        }
        target->own_holder();
        target->var->set_storage_version(move(version));
        return true;
    }
    if (!b->is_stop_grad()) return false;
    bool fresh_non_alias = false;
    if (fresh_result) {
        static OpId copy_id = has_op("copy") ? get_op_id("copy") : OpId{};
        static OpId fln_id = has_op("fast_layer_norm") ? get_op_id("fast_layer_norm") : OpId{};
        static OpId frms_id = has_op("fast_rms_norm") ? get_op_id("fast_rms_norm") : OpId{};
        static OpId fsilu_id = has_op("fast_silu") ? get_op_id("fast_silu") : OpId{};
        static OpId fcat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
        static OpId fcatn_id = has_op("fast_cat_n") ? get_op_id("fast_cat_n") : OpId{};
        fresh_non_alias = producer->is_op(op_ids::unary())
            || producer->is_op(op_ids::binary())
            || producer->is_op(op_ids::setitem())
            || producer->is_op(op_ids::empty())
            || producer->is_op(op_ids::broadcast_to())
            || producer->is_op(op_ids::code())
            || (has_op("copy") && producer->is_op(copy_id))
            || (has_op("fast_layer_norm") && producer->is_op(fln_id))
            || (has_op("fast_rms_norm") && producer->is_op(frms_id))
            || (has_op("fast_silu") && producer->is_op(fsilu_id))
            || (has_op("fast_cat2") && producer->is_op(fcat2_id))
            || (has_op("fast_cat_n") && producer->is_op(fcatn_id));
    }
    if (!fresh_non_alias && !((has_op("cublas_matmul")
                && producer->is_op(get_op_id("cublas_matmul")))
            || (has_op("cublas_batched_matmul")
                && producer->is_op(get_op_id("cublas_batched_matmul"))))) return false;
    Op* update = b->input();
    if (!update || !update->saved_storage_versions.empty()) return false;
    const bool indexed = update->is_op(op_ids::setitem())
        && !update->_inputs.empty() && update->inputs().front() == a;
    if (!indexed && !update->is_op(op_ids::binary())) return false;
    int update_readers = 0;
    for (auto* consumer : a->outputs()) {
        if (consumer == update) {
            ++update_readers;
            continue;
        }
        // For a fresh non-indexed binary replacement (e.g. `x /= x.sum(-1, keepdim=True)`),
        // rebinding `target` to `b` leaves the unaliased pre-write Var `a` untouched for
        // existing pure value-reading consumers (reduce/unary/binary).
        if (!indexed && fresh_result && (consumer->is_op(op_ids::reduce())
                || consumer->is_op(op_ids::unary())
                || consumer->is_op(op_ids::binary()))) {
            continue;
        }
        return false;
    }
    if (update_readers != 1) return false;
    // A pending producer can contribute forward liveness even for a stopped
    // tensor. The backward claims on this destination must be exactly the
    // holder and its sole indexed reader. Aliases or queued batches add claims.
    if (indexed && a->liveness.backward.count() != 2) return false;
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed))) return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1)) return false;
    if (fresh_result) {
        // Hold a liveness reference on `a` across `assign()` so releasing
        // `target`'s holder cannot destroy `a` before we detach its
        // storage_version / autograd_alias tokens.
        VarPtr keep_a(a);
        target->assign(replacement);
        a->set_storage_version(nullptr);
        a->autograd_alias.reset();
    } else {
        // copy_(rhs) must leave the destination independent of its live RHS.
        {
            static auto make_copy = op_constructor<VarPtr, Var*>("copy");
            VarHolder copied(make_copy(b));
            target->assign(&copied);
        }
        target->own_holder();
    }
    a->set_storage_version({});
    a->autograd_alias.reset();
    if (version) {
        target->var->set_storage_version(move(version));
    }
    return true;
}

PyObject* fast_contiguous(PyObject* self, PyObject* tensor_type) {
    if (!is_var(self) || !PyType_Check(tensor_type)) return none();
    auto* out_type = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!PyType_IsSubtype(out_type, &PyjtVarHolder.ht_type)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view())) return none();
    Var* v = holder->var;
#ifdef IS_ACL
    if (v && accelerator_backend_id() == BackendId::Acl
            && (out_type == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
                || out_type == &PyjtVarHolder.ht_type)
            && !v->is_contiguous()
            && runtime_flag_no_grad() && !keep_graph && !amp_reg && !save_mem
            && !profiler_enable && !step_trace_active()
            && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && is_exact_canonical_frontend_var(self)
            && !has_blocking_torch_wrapper_state(self)
            && v->is_finished() && !v->is_meta && v->mem_ptr && v->allocator && v->allocator->is_cuda()
            && v->num > 0 && !v->flag(VarFlags::_kept) && !v->flag(VarFlags::_execution_failed)
            && acl_eager_var_placement_ok(v)) {
        const int dev_id = allocation_device(v->allocator).index;
        if (dev_id >= 0 && dev_id < 64) {
            const bool keep_implicit = !v->placement.explicit_backend;
            VarPtr out;
            bool launched = false;
            {
                FastEagerCudaScope scope(dev_id, true);
                if (scope.try_entry.owns) {
                    out = alloc_cuda_var(v->shape, v->dtype(), dev_id, v->shape.size() == 0);
                    if (keep_implicit) out->placement = TensorPlacement{};
                    StepTraceDirectOpScope trace("acl_eager_contiguous", dev_id, out->size);
                    launched = acl_eager_contiguous(v, out.ptr);
                }
            }
            if (launched) {
                return make_py_var_typed(
                    reinterpret_cast<PyTypeObject*>(tensor_type), std::move(out), false);
            }
        }
    }
#endif
    TensorPlacement placement = v->placement;
    if (!placement.explicit_backend || (placement.device.backend != BackendId::Cpu
            && placement.device.backend != BackendId::Cuda)) return none();
    // As tensor_frontend(..., like=self): the owner selects the result type
    // and AD policy, while the input outranks any ambient construction device.
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope input_placement(placement);
    return to_py_object<VarHolder*>(new VarHolder(contiguous_storage(holder->grad_input())));
}

PyObject* fast_unsqueeze(PyObject* self, int64 dim) {
    if (!is_var(self)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* var = holder->var;
    int ndim = var->shape.size();
    if (dim < 0) dim += ndim + 1;
    if (dim < 0 || dim > ndim || ndim >= 10 || var->has_dynamic_shape()
            || var->has_unresolved_storage_layout() || !var->is_contiguous())
        return none();
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return none();
    NanoVector target;
    for (int i = 0; i < ndim; i++) {
        if (i == dim) target.push_back(1);
        target.push_back(var->shape[i]);
    }
    if (dim == ndim) target.push_back(1);
    PyObject* res = storage_view(self, target);
    if (!res) {
        if (PyErr_Occurred()) return nullptr;
        return none();
    }
    return res;
}

namespace {
PyObject* storage_permute_by(PyObject* self, VarHolder* holder, const NanoVector& axes) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    Var* src = holder->var;
    const bool detached_or_ng = runtime_flag_no_grad()
        || (src->is_stop_grad()
            && (!holder->view || !holder->view->base || !holder->view->base->var
                || holder->view->base->var->is_stop_grad()));
    const int nd = static_cast<int>(src->shape.size());
    if (detached_or_ng && !keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && is_plain_frontend_var(self)
            && !has_blocking_torch_wrapper_state(self)
            && src->mem_ptr && src->is_finished() && src->allocator
            && src->num > 0 && nd > 0 && nd <= 10
            && !src->flag(VarFlags::_kept) && !src->flag(VarFlags::_execution_failed)
            && (static_cast<int>(src->storage_strides.size()) == nd || src->is_contiguous())) {
        int64 src_strides[10];
        if (static_cast<int>(src->storage_strides.size()) == nd) {
            for (int i = 0; i < nd; ++i) src_strides[i] = src->storage_strides[i];
        } else {
            int64 st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                src_strides[i] = st;
                st *= src->shape[i];
            }
        }
        bool nonneg = true;
        NanoVector out_shape;
        int64 out_strides_arr[10];
        for (int i = 0; i < nd; ++i) {
            int ax = static_cast<int>(axes[i]);
            out_shape.push_back(src->shape[ax]);
            out_strides_arr[i] = src_strides[ax];
            if (out_strides_arr[i] < 0) { nonneg = false; break; }
        }
        if (nonneg) {
            NanoVector out_strides;
            for (int i = 0; i < nd; ++i) out_strides.push_back(out_strides_arr[i]);
            VarPtr vp(out_shape, src->dtype());
            vp->set_storage_strides(out_strides);
            if (vp->storage_span_bytes() > 0
                    && materialize_shared_storage_alias(
                        vp.ptr, src, 0,
                        /*share_version=*/true, /*inherit_placement=*/true)) {
                AutogradPolicyOverride policy_scope({true, true});
                vp->set_flag(VarFlags::_stop_fuse, 1);
                if (autograd_policy.stop_outputs_when_inputs_stopped
                        && (vp->dtype().is_float() || vp->dtype().is_complex())) {
                    vp->flags.set(NodeFlags::_stop_grad, 0);
                } else {
                    vp->set_stop_grad();
                }
                vp->finish_pending_liveness();

                PyTypeObject* wrap_type = Py_TYPE(self);
                if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
                        && eager_tensor_type) {
                    wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
                }
                PyObject* raw_res = make_py_var_typed(wrap_type, std::move(vp), false);
                if (!raw_res) return nullptr;
                PyObjHolder result(raw_res);
                auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
                out_holder->set_transpose_view_of(holder, axes);
                return result.release();
            }
        }
    }
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(holder->storage_permute(axes));
    out->set_transpose_view_of(holder, axes);
    return to_py_object<VarHolder*>(out.release());
}

bool read_permutation(PyObject* axes, int ndim, NanoVector& order) {
    if (ndim <= 0 || ndim > 64 || PySequence_Fast_GET_SIZE(axes) != ndim) return false;
    PyObject** items = PySequence_Fast_ITEMS(axes);
    uint64 seen = 0;
    for (int i = 0; i < ndim; i++) {
        int64 axis;
        if (!exact_int(items[i], axis)) { PyErr_Clear(); return false; }
        if (axis < 0 || axis >= ndim || (seen >> axis & 1)) return false;
        seen |= uint64(1) << axis;
        order.push_back(axis);
    }
    return true;
}
} // namespace

PyObject* fast_storage_transpose(PyObject* self, PyObject* dims) {
    if (!is_var(self) || !PyTuple_Check(dims) || PyTuple_GET_SIZE(dims) != 2)
        return none();
    int64 first, second;
    if (!exact_int(PyTuple_GET_ITEM(dims, 0), first)
            || !exact_int(PyTuple_GET_ITEM(dims, 1), second)) {
        PyErr_Clear();
        return none();
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = holder->var->shape.size();
    if (!ndim || first < -ndim || first >= ndim || second < -ndim || second >= ndim)
        return none();
    if (first < 0) first += ndim;
    if (second < 0) second += ndim;
    NanoVector axes;
    for (int i = 0; i < ndim; ++i)
        axes.push_back(i == first ? second : i == second ? first : i);
    return storage_permute_by(self, holder, axes);
}

PyObject* fast_storage_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_CheckExact(axes) || PyList_CheckExact(axes))) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!read_permutation(axes, holder->var->shape.size(), order)) return none();
    return storage_permute_by(self, holder, order);
}

namespace {
// `jittor.transpose(self, axes)` for a valid permutation.
PyObject* transpose_by(PyObject* self, VarHolder* holder, NanoVector axes) {
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    int ndim = holder->var->shape.size();
    if (kernel_op_registered("tensor.transpose")) return none();
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    // A transpose of a transpose is one transpose of the source, and none at
    // all when the two cancel; see `jittor.transpose`. Not when the
    // intermediate tracks a gradient: the result would no longer depend on
    // it, and `jt.grad(loss, intermediate)` came back zero.
    unique_ptr<VarHolder> source;
    NanoVector prior;
    if (runtime_flag_no_grad() || holder->var->is_stop_grad()) {
        prior = holder->transpose_view_axes();
        if (prior.size()) {
            source.reset(holder->transpose_view_source());
        } else {
            prior = holder->producer_transpose_axes();
            if (prior.size()) source.reset(new VarHolder(holder->var->input()->inputs().front()));
        }
    }
    VarHolder* base = holder;
    if (source && (int)prior.size() == ndim) {
        NanoVector composed;
        bool identity = true;
        for (int i = 0; i < ndim; i++) {
            composed.push_back(prior[axes[i]]);
            identity = identity && composed[i] == i;
        }
        if (identity) return to_py_object<VarHolder*>(source.release());
        base = source.get();
        axes = composed;
    }
    unique_ptr<VarHolder> out(new VarHolder(make_transpose(base->var, axes)));
    out->set_transpose_view_of(base, axes);
    return to_py_object<VarHolder*>(out.release());
}
} // namespace

// Diagonal is always a subview of the input. StridedViewOp uses an offset
// relative to that input, so slices keep their physical origin and gradient
// history without traversing Python base objects or rebuilding the allocation.
PyObject* diagonal_view(VarHolder* input, int64 offset, int64 dim1, int64 dim2) {
    input->resolve_dynamic_layout_if_needed();
    const auto& sizes = input->var->shape;
    const int rank = sizes.size();
    USER_CHECK(dim1 >= 0 && dim1 < rank && dim2 >= 0 && dim2 < rank && dim1 != dim2)
        << "diagonal requires two distinct, normalized dimensions";
    auto strides = input->get_storage_strides();
    if (!input->var->num && !input->var->storage_strides.size()) {
        // A zero extent consumes one stride position in a dense Torch layout.
        // Explicit strides, including broadcast strides, remain untouched.
        int64 dense[NanoVector::max_tensor_rank];
        dense[rank - 1] = 1;
        for (int i = rank - 1; i > 0; --i) {
            int64 extent = std::max<int64>(1, sizes[i]);
            USER_CHECK(dense[i] <= std::numeric_limits<int64>::max() / extent)
                << "empty diagonal stride overflow";
            dense[i - 1] = dense[i] * extent;
        }
        strides = NanoVector::make(dense, rank);
    }
    NanoVector shape, steps;
    for (int i = 0; i < rank; ++i) {
        if (i == dim1 || i == dim2) continue;
        shape.push_back(sizes[i]);
        steps.push_back(strides[i]);
    }
    const int64 length = offset >= 0
        ? std::min(sizes[dim1], sizes[dim2] - offset)
        : std::min(sizes[dim1] + offset, sizes[dim2]);
    shape.push_back(std::max<int64>(0, length));
    USER_CHECK(strides[dim1] <= std::numeric_limits<int64>::max() - strides[dim2])
        << "diagonal stride overflow";
    steps.push_back(strides[dim1] + strides[dim2]);

    // For an out-of-range offset even INT64_MIN must leave the origin intact.
    int64 start = 0;
    if (length > 0) {
        const int64 shift = offset < 0 ? -offset : offset;
        const int64 step = strides[offset < 0 ? dim1 : dim2];
        USER_CHECK(!shift || step <= std::numeric_limits<int64>::max() / shift)
            << "diagonal offset overflow";
        start = shift * step;
    }
    PyObjHolder result(to_py_object<VarHolder*>(
        input->strided_view(move(shape), move(steps), start)));
    if (!input->var->num && start && Py_TYPE(result.obj) != &PyjtVarHolder.ht_type) {
        // StridedViewOp cannot advance a pointer into a zero-byte allocation.
        // Preserve the logical offset in the same metadata as Torch as_strided.
        const int64 origin = input->storage_offset();
        USER_CHECK(start <= std::numeric_limits<int64>::max() - origin)
            << "diagonal storage offset overflow";
        auto* view = GET_RAW_PTR(VarHolder, result.obj);
        PyObjHolder stride_obj(to_py_object<NanoVector>(view->get_storage_strides()));
        PyObjHolder layout(Py_BuildValue("(OL)", stride_obj.obj, (long long)(origin + start)));
        if (PyObject_SetAttrString(result.obj, "_jittor_torch_meta_layout", layout.obj) < 0)
            return nullptr;
    }
    return result.release();
}

PyObject* fast_transpose(PyObject* self, int64 dim0, int64 dim1) {
    if (!is_var(self)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = holder->var->shape.size();
    if (ndim == 0) return none();
    if (dim0 < 0) dim0 += ndim;
    if (dim1 < 0) dim1 += ndim;
    if (dim0 < 0 || dim0 >= ndim || dim1 < 0 || dim1 >= ndim) return none();
    NanoVector axes;
    for (int i = 0; i < ndim; i++) axes.push_back(i == dim0 ? dim1 : i == dim1 ? dim0 : i);
    return transpose_by(self, holder, axes);
}

PyObject* fast_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_Check(axes) || PyList_Check(axes))) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!read_permutation(axes, holder->var->shape.size(), order)) return none();
    return transpose_by(self, holder, order);
}

// ============================================================================
// Direct METH_FASTCALL C++ Tensor view methods & elementwise/stack dispatchers
// ============================================================================
namespace compat_fast_detail {

PyObject* eager_param_type = nullptr;

inline bool is_plain_frontend_obj(PyObject* obj, PyObject* tensor_type, PyObject* param_type) {
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == reinterpret_cast<PyTypeObject*>(tensor_type)
        || (param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type));
}

// Zero-copy strided storage view for finished non-trainable tensors (supports
// non-contiguous views and stride-0 expanded dimensions).
PyObject* make_strided_storage_view(PyObject* self, VarHolder* holder,
                                    const NanoVector& out_shape,
                                    const NanoVector& out_strides) {
    Var* src = holder->var;
    if (!var_holder_is_non_trainable_for_view(holder)
            || keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !is_plain_frontend_var(self)
            || has_blocking_torch_wrapper_state(self)
            || !src->mem_ptr || !src->is_finished() || !src->allocator
            || src->borrowed_storage
            || src->num <= 0 || out_shape.size() <= 0 || out_shape.size() > 10
            || out_shape.size() != out_strides.size()
            || src->flag(VarFlags::_kept) || src->flag(VarFlags::_is_swapped)
            || src->flag(VarFlags::_execution_failed))
        return nullptr;
    for (int i = 0; i < (int)out_shape.size(); ++i) {
        if (out_shape[i] <= 0 || out_strides[i] < 0) return nullptr;
    }

    VarPtr vp(out_shape, src->dtype());
    vp->set_storage_strides(out_strides);
    if (vp->storage_span_bytes() <= 0
            || !materialize_shared_storage_alias(
                vp.ptr, src, /*rel_offset_bytes=*/0,
                /*share_version=*/true, /*inherit_placement=*/true))
        return nullptr;
    AutogradPolicyOverride policy_scope({true, true});
    vp->set_flag(VarFlags::_stop_fuse, 1);
    if (autograd_policy.stop_outputs_when_inputs_stopped
            && (vp->dtype().is_float() || vp->dtype().is_complex())) {
        vp->flags.set(NodeFlags::_stop_grad, 0);
    } else {
        vp->set_stop_grad();
    }
    vp->finish_pending_liveness();

    PyTypeObject* wrap_type = Py_TYPE(self);
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    PyObject* raw_res = make_py_var_typed(wrap_type, std::move(vp), false);
    if (!raw_res) return nullptr;
    PyObjHolder result(raw_res);
    auto* out_holder = GET_RAW_PTR(VarHolder, result.obj);
    out_holder->attach_view(
        holder,
        VarViewStep(NanoVector(out_shape), NanoVector(out_strides), 0, src->dtype()));
    return result.release();
}

// Compute compatible view strides (matching ReshapeOp::infer_shape 1:1).
bool compute_strided_view_strides(const Var* var, const NanoVector& yshape,
                                  NanoVector& out_strides) {
    const int in_nd = static_cast<int>(var->shape.size());
    const int out_nd = static_cast<int>(yshape.size());
    if (in_nd <= 0 || out_nd <= 0 || out_nd > 10 || var->num <= 0) return false;
    int64 sbuf[10];
    int vd = out_nd - 1;
    int64 chunk_stride = var->storage_stride(in_nd - 1);
    int64 old_count = 1, new_count = 1;
    for (int d = in_nd - 1; d >= 0; --d) {
        old_count *= var->shape[d];
        if (d && (var->shape[d - 1] == 1
                  || var->storage_stride(d - 1) == old_count * chunk_stride))
            continue;
        while (vd >= 0 && (new_count < old_count || yshape[vd] == 1)) {
            sbuf[vd] = new_count * chunk_stride;
            new_count *= yshape[vd--];
        }
        if (new_count != old_count) return false;
        if (d) chunk_stride = var->storage_stride(d - 1);
        old_count = 1;
        new_count = 1;
    }
    if (vd != -1) return false;
    out_strides.clear();
    for (int i = 0; i < out_nd; ++i) out_strides.push_back(sbuf[i]);
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
// Eagerly materialize a finished non-trainable strided CUDA view (including
// stride-0 expanded GQA tensors) directly into a dense CUDA buffer of `out_shape`.
PyObject* try_cuda_strided_materialize(PyObject* self, VarHolder* holder,
                                       const NanoVector& out_shape) {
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
    if (eager_param_type && wrap_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        wrap_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    return make_py_var_typed(wrap_type, std::move(out), false);
}
#endif

PyObject* fast_view_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n,
                             bool allow_copy, bool native_contig_ok) {
    if (!is_var(self) || n <= 0) return nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view())) return nullptr;
    NanoVector target;
    int inferred = 0;
    if (n == 1 && Py_TYPE(args[0]) == &PyjtNanoVector) {
        const NanoVector& nv = *GET_RAW_PTR(NanoVector, args[0]);
        if (nv.size() <= 0 || nv.size() > 10) return nullptr;
        for (int i = 0; i < nv.size(); ++i) {
            int64 size = nv[i];
            if (size < -1) return nullptr;
            if (size == -1 && inferred++) return nullptr;
            target.push_back(size);
        }
    } else {
        PyObject* const* items = args;
        Py_ssize_t count = n;
        PyObjHolder seq_hold;
        if (n == 1) {
            PyObject* first = args[0];
            if (PyTuple_CheckExact(first) || PyList_CheckExact(first)
                    || (PyTuple_Check(first) && Py_TYPE(first)->tp_iter == PyTuple_Type.tp_iter)) {
                seq_hold.assign(PySequence_Fast(first, "shape"));
                if (!seq_hold.obj) { PyErr_Clear(); return nullptr; }
                items = PySequence_Fast_ITEMS(seq_hold.obj);
                count = PySequence_Fast_GET_SIZE(seq_hold.obj);
            }
        }
        if (count <= 0 || count > 10) return nullptr;
        for (Py_ssize_t i = 0; i < count; ++i) {
            int64 size;
            if (!exact_int(items[i], size)) { PyErr_Clear(); return nullptr; }
            if (size < -1) return nullptr;
            if (size == -1 && inferred++) return nullptr;
            target.push_back(size);
        }
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* var = holder->var;
    if (var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    int64 num = var->num;
    int64 known = 1;
    for (int i = 0; i < target.size(); ++i) {
        int64 d = target[i];
        if (d < 0) continue;
        if (d == 0) { known = 0; break; }
        if (known > std::numeric_limits<int64>::max() / d) return nullptr;
        known *= d;
    }
    if (inferred) {
        if (known == 0 || (num % known) != 0) return nullptr;
    } else if (known != num) {
        return nullptr;
    }
    const bool allow_phys_data = var->allocator && var->allocator->is_cuda();
    if (has_blocking_torch_wrapper_state(self, allow_phys_data)) return nullptr;
    if (var->is_contiguous())
        return storage_view(self, target);
    // Non-contiguous tensor: resolve target dims, try zero-copy strided view,
    // or eager CUDA strided-to-dense copy when allow_copy (`reshape`).
    if (num <= 0) return nullptr;
    NanoVector resolved;
    for (int i = 0; i < target.size(); ++i)
        resolved.push_back(target[i] < 0 ? (num / known) : target[i]);
    NanoVector out_strides;
    if (compute_strided_view_strides(var, resolved, out_strides)) {
        if (PyObject* res = make_strided_storage_view(self, holder, resolved, out_strides))
            return res;
        if (PyErr_Occurred()) return nullptr;
        if (!has_blocking_torch_wrapper_state(self, false)) {
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), resolved)));
            out->set_storage_view_of(holder, false);
            return to_py_object<VarHolder*>(out.release());
        }
        return nullptr;
    }
    if (!allow_copy) return nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (native_contig_ok) {
        if (PyObject* res = try_cuda_strided_materialize(self, holder, resolved))
            return res;
        if (PyErr_Occurred()) return nullptr;
    }
#endif
    if (native_contig_ok && !has_blocking_torch_wrapper_state(self, false)
            && var->placement.explicit_backend
            && (var->placement.device.backend == BackendId::Cuda
                || var->placement.device.backend == BackendId::Cpu)) {
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        TensorPlacementScope place(var->placement);
        VarPtr dense = contiguous_storage(holder->grad_input());
        return to_py_object<VarHolder*>(new VarHolder(make_reshape(dense.ptr, resolved)));
    }
    return nullptr;
}

PyObject* fast_expand_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (!is_var(self) || n <= 0 || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    // Trainable expand attaches custom autograd sum-reduction grad_fn in Python.
    if (!var_holder_is_non_trainable_for_view(holder)) return nullptr;
    PyObject* const* items = args;
    Py_ssize_t count = n;
    PyObjHolder seq_hold;
    if (n == 1) {
        PyObject* first = args[0];
        if (PyTuple_CheckExact(first) || PyList_CheckExact(first)
                || (PyTuple_Check(first) && Py_TYPE(first)->tp_iter == PyTuple_Type.tp_iter)) {
            seq_hold.assign(PySequence_Fast(first, "sizes"));
            if (!seq_hold.obj) { PyErr_Clear(); return nullptr; }
            items = PySequence_Fast_ITEMS(seq_hold.obj);
            count = PySequence_Fast_GET_SIZE(seq_hold.obj);
        }
    }
    Var* var = holder->var;
    const int in_nd = static_cast<int>(var->shape.size());
    const int out_nd = static_cast<int>(count);
    if (out_nd < in_nd || out_nd <= 0 || out_nd > 10 || var->num <= 0
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    const int lead = out_nd - in_nd;
    int64 shape_buf[10];
    int64 stride_buf[10];
    int64 total_numel = 1;
    for (int i = out_nd - 1; i >= 0; --i) {
        int64 req = 0;
        if (!exact_int(items[i], req)) { PyErr_Clear(); return nullptr; }
        if (i >= lead) {
            int k = i - lead;
            int64 in_dim = var->shape[k];
            if (req == -1) req = in_dim;
            if (req <= 0) return nullptr;
            if (in_dim == req) {
                shape_buf[i] = req;
                stride_buf[i] = var->storage_stride(k);
            } else if (in_dim == 1) {
                shape_buf[i] = req;
                stride_buf[i] = 0;
            } else {
                return nullptr;
            }
        } else {
            if (req <= 0) return nullptr;
            shape_buf[i] = req;
            if (req == 1) {
                if (i + 1 < out_nd) {
                    int64 lead_st = 0;
                    if (__builtin_mul_overflow(shape_buf[i + 1], stride_buf[i + 1], &lead_st))
                        return nullptr;
                    stride_buf[i] = lead_st;
                } else {
                    stride_buf[i] = 1;
                }
            } else {
                stride_buf[i] = 0;
            }
        }
        if (__builtin_mul_overflow(total_numel, shape_buf[i], &total_numel))
            return nullptr;
    }
    NanoVector out_shape;
    NanoVector out_strides;
    for (int i = 0; i < out_nd; ++i) {
        out_shape.push_back(shape_buf[i]);
        out_strides.push_back(stride_buf[i]);
    }
    if (PyObject* res = make_strided_storage_view(self, holder, out_shape, out_strides))
        return res;
    if (PyErr_Occurred()) return nullptr;
    // BroadcastToOp intentionally leaves 1-element sources non-view so scalar
    // constants fuse; delegate explicit widening Tensor.expand on 1-element
    // tensors to Python's strided-view adapter so 0-strides persist lazily.
    if (var->num == 1 && total_numel > 1) return nullptr;
    if (!has_blocking_torch_wrapper_state(self, false)
            && var->placement.explicit_backend
            && (var->placement.device.backend == BackendId::Cuda
                || var->placement.device.backend == BackendId::Cpu)) {
        static auto make_bcast_expand = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        TensorPlacementScope place(var->placement);
        unique_ptr<VarHolder> out(new VarHolder(
            make_bcast_expand(holder->grad_input(), out_shape, NanoVector{})));
        out->set_storage_view_of(holder, false);
        return to_py_object<VarHolder*>(out.release());
    }
    return nullptr;
}

PyObject* fast_transpose_two_ints(PyObject* self, int64 first, int64 second) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = static_cast<int>(holder->var->shape.size());
    if (!ndim || first < -ndim || first >= ndim || second < -ndim || second >= ndim)
        return nullptr;
    if (first < 0) first += ndim;
    if (second < 0) second += ndim;
    NanoVector axes;
    for (int i = 0; i < ndim; ++i)
        axes.push_back(i == first ? second : i == second ? first : i);
    return storage_permute_by(self, holder, axes);
}

PyObject* fast_permute_from_vec(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    if (!is_var(self) || n <= 0 || has_blocking_torch_wrapper_state(self)) return nullptr;
    PyObject* const* items = args;
    Py_ssize_t count = n;
    PyObjHolder seq_hold;
    if (n == 1 && (PyTuple_CheckExact(args[0]) || PyList_CheckExact(args[0]))) {
        seq_hold.assign(PySequence_Fast(args[0], "axes"));
        if (!seq_hold.obj) { PyErr_Clear(); return nullptr; }
        items = PySequence_Fast_ITEMS(seq_hold.obj);
        count = PySequence_Fast_GET_SIZE(seq_hold.obj);
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = static_cast<int>(holder->var->shape.size());
    if (ndim <= 0 || ndim > 64 || count != ndim) return nullptr;
    NanoVector order;
    uint64 seen = 0;
    for (int i = 0; i < ndim; ++i) {
        int64 axis;
        if (!exact_int(items[i], axis)) { PyErr_Clear(); return nullptr; }
        if (axis < -ndim || axis >= ndim) return nullptr;
        if (axis < 0) axis += ndim;
        if ((seen >> axis) & 1) return nullptr;
        seen |= uint64(1) << axis;
        order.push_back(axis);
    }
    return storage_permute_by(self, holder, order);
}

PyObject* fast_unsqueeze_int(PyObject* self, int64 dim) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* var = holder->var;
    int ndim = static_cast<int>(var->shape.size());
    if (dim < 0) dim += ndim + 1;
    if (dim < 0 || dim > ndim || ndim >= 10
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    NanoVector target;
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) target.push_back(1);
        target.push_back(var->shape[i]);
    }
    if (dim == ndim) target.push_back(1);
    if (var->is_contiguous())
        return storage_view(self, target);
    if (var->num <= 0) return nullptr;
    NanoVector out_strides;
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) {
            int64 ins_st = 0;
            if (__builtin_mul_overflow(var->storage_stride(i), var->shape[i], &ins_st))
                return nullptr;
            out_strides.push_back(ins_st);
        }
        out_strides.push_back(var->storage_stride(i));
    }
    if (dim == ndim) out_strides.push_back(1);
    if (PyObject* res = make_strided_storage_view(self, holder, target, out_strides))
        return res;
    if (PyErr_Occurred()) return nullptr;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), target)));
    out->set_storage_view_of(holder, false);
    return to_py_object<VarHolder*>(out.release());
}

PyObject* fast_squeeze_opt(PyObject* self, PyObject* dim_obj) {
    if (!is_var(self) || has_blocking_torch_wrapper_state(self)) return nullptr;
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    int ndim = static_cast<int>(var->shape.size());
    if (ndim <= 0 || ndim > 10 || var->num <= 0
            || var->has_dynamic_shape() || var->has_unresolved_storage_layout())
        return nullptr;
    if (dim_obj && dim_obj != Py_None) {
        int64 d = 0;
        if (!exact_int(dim_obj, d)) { PyErr_Clear(); return nullptr; }
        if (d < -ndim || d >= ndim) return nullptr;
        if (d < 0) d += ndim;
        if (var->shape[d] != 1) {
            if (var->is_contiguous()) return storage_view(self, var->shape);
            return nullptr;
        }
        if (ndim == 1) return nullptr;
        if (!var->is_contiguous()) return nullptr;
        NanoVector target;
        for (int i = 0; i < ndim; ++i) {
            if (i != d) target.push_back(var->shape[i]);
        }
        return storage_view(self, target);
    }
    if (!var->is_contiguous()) return nullptr;
    NanoVector target;
    for (int i = 0; i < ndim; ++i) {
        if (var->shape[i] != 1) target.push_back(var->shape[i]);
    }
    if (target.size() == 0) return nullptr;
    return storage_view(self, target);
}

PyObject* fast_binary_plain_op(PyObject* a_obj, PyObject* b_obj, int op_kind,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id) {
#if PY_VERSION_HEX >= 0x03090000
    if (amp_reg || !autocast_order || !eager_binary_fallback[0]
            || PyThreadState_GetID(PyThreadState_Get()) != thread_id
            || PyList_GET_SIZE(autocast_order) != 0)
        return nullptr;
    if (!is_plain_frontend_obj(a_obj, tensor_type, param_type)) return nullptr;
    if (is_plain_frontend_obj(b_obj, tensor_type, param_type)) {
        switch (op_kind) {
            case 0: return eager_binary_method<B_ADD>(a_obj, b_obj);
            case 1: return eager_binary_method<B_SUB>(a_obj, b_obj);
            case 2: return eager_binary_method<B_MUL>(a_obj, b_obj);
            default: return nullptr;
        }
    }
#else
    (void)a_obj; (void)b_obj; (void)op_kind; (void)tensor_type;
    (void)param_type; (void)autocast_order; (void)thread_id;
#endif
    return nullptr;
}

} // namespace compat_fast_detail

namespace {

enum FastViewSlot {
    FV_VIEW = 0,
    FV_RESHAPE = 1,
    FV_TRANSPOSE = 2,
    FV_PERMUTE = 3,
    FV_UNSQUEEZE = 4,
    FV_SQUEEZE = 5,
    FV_CONTIGUOUS = 6,
    FV_EXPAND = 7,
    FV_COUNT = 8
};

PyObject* fast_view_fallbacks[FV_COUNT] = {};
PyObject* fast_view_tensor_type = nullptr;
PyObject* fast_view_param_type = nullptr;
PyObject* fast_view_jt_dict = nullptr;
PyObject* fast_view_native_contiguous = nullptr;

// Match _api_contiguous: an override handles copies, but dense tensors keep identity.
inline bool native_contiguous_active() {
    static PyObject* key = PyUnicode_InternFromString("contiguous");
    return key && PyDict_GetItem(fast_view_jt_dict, key) == fast_view_native_contiguous;
}

inline PyObject* call_method_fallback(PyObject* fn, PyObject* self,
                                      PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
    PyObject* stack_buf[10];
    vector<PyObject*> heap_buf;
    PyObject** argv = stack_buf;
    if (total + 1 > 10) {
        heap_buf.resize(total + 1);
        argv = heap_buf.data();
    }
    argv[0] = self;
    for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
    return PyObject_Vectorcall(fn, argv, static_cast<size_t>(n + 1), kwnames);
}

inline bool is_fast_view_self(PyObject* self) {
    PyTypeObject* tp = Py_TYPE(self);
    return tp == reinterpret_cast<PyTypeObject*>(fast_view_tensor_type)
        || (fast_view_param_type && tp == reinterpret_cast<PyTypeObject*>(fast_view_param_type));
}

template <int Slot>
PyObject* fast_tensor_view_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    try {
    if ((!torch_dispatch_mode_active && !kwnames && is_fast_view_self(self)
            && !PREDICT_BRANCH_NOT_TAKEN(GET_RAW_PTR(VarHolder, self)->has_conj_in_view()))) {
        PyObject* out = nullptr;
            if (Slot == FV_VIEW || Slot == FV_RESHAPE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_view_from_vec(
                        self, args, n, Slot == FV_RESHAPE,
                        Slot == FV_RESHAPE && native_contiguous_active());
                }
            } else if (Slot == FV_EXPAND) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_expand_from_vec(self, args, n);
                }
            } else if (Slot == FV_TRANSPOSE) {
                if (n == 2) {
                    int64 d0, d1;
                    if (exact_int(args[0], d0) && exact_int(args[1], d1)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_transpose_two_ints(self, d0, d1);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_PERMUTE) {
                if (n >= 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_permute_from_vec(self, args, n);
                }
            } else if (Slot == FV_UNSQUEEZE) {
                if (n == 1) {
                    int64 d;
                    if (exact_int(args[0], d)) {
                        GraphEntryScope entry{true};
                        out = compat_fast_detail::fast_unsqueeze_int(self, d);
                    } else {
                        PyErr_Clear();
                    }
                }
            } else if (Slot == FV_SQUEEZE) {
                if (n == 0 || n == 1) {
                    GraphEntryScope entry{true};
                    out = compat_fast_detail::fast_squeeze_opt(self, n == 1 ? args[0] : Py_None);
                }
            } else if (Slot == FV_CONTIGUOUS) {
                if (n == 0 && !has_blocking_torch_wrapper_state(self)) {
                    Var* v = GET_RAW_PTR(VarHolder, self)->var;
                    if (!v->has_dynamic_shape() && !v->has_unresolved_storage_layout()) {
                        if (v->is_contiguous()) {
                            Py_INCREF(self);
                            return self;
                        }
                        if (v->placement.explicit_backend
                                && (v->placement.device.backend == BackendId::Cpu
                                    || v->placement.device.backend == BackendId::Cuda)
                                && native_contiguous_active()) {
                            GraphEntryScope entry{true};
#if defined(IS_CUDA) && !defined(IS_COREX)
                            if (v->placement.device.backend == BackendId::Cuda) {
                                out = compat_fast_detail::try_cuda_strided_materialize(
                                    self, GET_RAW_PTR(VarHolder, self), v->shape);
                            }
#endif
                            if (!out && !PyErr_Occurred()) {
                                PyTensorFrontendScope frontend(
                                    reinterpret_cast<PyTypeObject*>(fast_view_tensor_type));
                                TensorPlacementScope place(v->placement);
                                out = to_py_object<VarHolder*>(
                                    new VarHolder(contiguous_storage(GET_RAW_PTR(VarHolder, self)->grad_input())));
                            }
                        }
                    }
                }
            }
        if (out || PyErr_Occurred()) return out;
    }
    return call_method_fallback(fast_view_fallbacks[Slot], self, args, n, kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in tensor view");
        return nullptr;
    }
}

static PyObject* kw_alpha = nullptr;
static PyObject* kw_out = nullptr;
static PyObject* kw_min = nullptr;
static PyObject* kw_max = nullptr;
static PyObject* kw_min_v = nullptr;
static PyObject* kw_max_v = nullptr;
static PyObject* kw_dim = nullptr;
static PyObject* kw_axis = nullptr;

inline void ensure_op_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!kw_alpha)) {
        kw_alpha = PyUnicode_InternFromString("alpha");
        kw_out = PyUnicode_InternFromString("out");
        kw_min = PyUnicode_InternFromString("min");
        kw_max = PyUnicode_InternFromString("max");
        kw_min_v = PyUnicode_InternFromString("min_v");
        kw_max_v = PyUnicode_InternFromString("max_v");
        kw_dim = PyUnicode_InternFromString("dim");
        kw_axis = PyUnicode_InternFromString("axis");
    }
}

PyObject* fast_add_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 2 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject* res = compat_fast_detail::fast_binary_plain_op(
                args[0], args[1], 0, ttype, ptype, ac, tid);
            if (res || PyErr_Occurred()) return res;
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in add");
        return nullptr;
    }
}

PyObject* fast_clamp_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        PyObject* ttype = PyTuple_GET_ITEM(state, 1);
        PyObject* ptype = PyTuple_GET_ITEM(state, 2);
        PyObject* ac = PyTuple_GET_ITEM(state, 3);
        uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));

        if (n >= 1 && n <= 3
                && compat_fast_detail::is_plain_frontend_obj(args[0], ttype, ptype)
                && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                && PyList_GET_SIZE(ac) == 0) {
            PyObject* x_obj = args[0];
            bool has_min = (n >= 2);
            bool has_max = (n >= 3);
            PyObject* min_v = has_min ? args[1] : Py_None;
            PyObject* max_v = has_max ? args[2] : Py_None;
            bool kw_ok = true;
            if (kwnames) {
                ensure_op_kw_interns();
                Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                    PyObject* v = args[n + i];
                    if (k == kw_min || k == kw_min_v) {
                        if (has_min) { kw_ok = false; break; }
                        has_min = true;
                        min_v = v;
                    } else if (k == kw_max || k == kw_max_v) {
                        if (has_max) { kw_ok = false; break; }
                        has_max = true;
                        max_v = v;
                    } else {
                        kw_ok = false;
                        break;
                    }
                }
            }
            auto scalar_bound_ok = [](PyObject* obj, bool x_is_float) -> bool {
                if (obj == Py_None) return true;
                if (PyLong_CheckExact(obj)) return true;
                if (PyFloat_CheckExact(obj)) return x_is_float;
                return false;
            };
            if (kw_ok && (min_v != Py_None || max_v != Py_None)
                    && !has_blocking_torch_wrapper_state(x_obj)) {
                Var* xv = GET_RAW_PTR(VarHolder, x_obj)->var;
                NanoString dt = xv->dtype();
                bool is_fl = is_floating(dt);
                bool is_si = dt == ns_int8 || dt == ns_int16 || dt == ns_int32 || dt == ns_int64;
                if ((is_fl || is_si) && scalar_bound_ok(min_v, is_fl) && scalar_bound_ok(max_v, is_fl)) {
                    // Keep the Torch compatibility wrapper in the loop for
                    // trainable inputs. It records the piecewise-constant
                    // first-gradient contract before native autograd runs.
                    // The wrapper still selects the CUDA eager/fast kernel.
                    if (GET_RAW_PTR(VarHolder, x_obj)->get_requires_grad())
                        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                    GraphEntryScope entry{true};
                    PyObject* res = fast_clamp(x_obj, min_v, max_v);
                    if (!res) return nullptr;
                    if (res != Py_NotImplemented) return res;
                    Py_DECREF(res);
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in clamp");
        return nullptr;
    }
}

PyObject* fast_where_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        if (n == 3 && !kwnames) {
            PyObject* ttype = PyTuple_GET_ITEM(state, 1);
            PyObject* ptype = PyTuple_GET_ITEM(state, 2);
            PyObject* ac = PyTuple_GET_ITEM(state, 3);
            uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
            PyObject* c_obj = args[0];
            PyObject* a_obj = args[1];
            PyObject* b_obj = args[2];
            if (!amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                    && PyList_GET_SIZE(ac) == 0
                    && compat_fast_detail::is_plain_frontend_obj(c_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(a_obj, ttype, ptype)
                    && compat_fast_detail::is_plain_frontend_obj(b_obj, ttype, ptype)
                    && !has_blocking_torch_wrapper_state(c_obj)
                    && !has_blocking_torch_wrapper_state(a_obj)
                    && !has_blocking_torch_wrapper_state(b_obj)) {
                if (runtime_flag_no_grad()
                        && (accelerator_backend_id() == BackendId::Cuda
                            || (runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl))) {
                    PyObject* eager = cuda_eager_where(c_obj, a_obj, b_obj);
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
                GraphEntryScope entry{true};
                auto* ch = GET_RAW_PTR(VarHolder, c_obj);
                auto* ah = GET_RAW_PTR(VarHolder, a_obj);
                auto* bh = GET_RAW_PTR(VarHolder, b_obj);
                if (PREDICT_BRANCH_NOT_TAKEN(ch->has_conj_in_view())) ch->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(ah->has_conj_in_view())) ah->refresh_conj_if_stale();
                if (PREDICT_BRANCH_NOT_TAKEN(bh->has_conj_in_view())) bh->refresh_conj_if_stale();
                Var* cv = ch->var;
                Var* av = ah->var;
                Var* bv = bh->var;
                if (cv->dtype() == ns_bool && av->dtype() == bv->dtype()
                        && cv->placement.explicit_backend
                        && av->placement.explicit_backend
                        && bv->placement.explicit_backend
                        && cv->placement == av->placement
                        && av->placement == bv->placement
                        && cv->device_id == av->device_id
                        && av->device_id == bv->device_id
                        && (av->placement.device.backend == BackendId::Cuda
                            || av->placement.device.backend == BackendId::Cpu)) {
                    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
                    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(ttype));
                    TensorPlacementScope place(av->placement);
                    VarPtr out = make_ternary(ch->grad_input(), ah->grad_input(), bh->grad_input());
                    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in where");
        return nullptr;
    }
}

PyObject* fast_stack_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* kwnames) {
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 0), args, size_t(n), kwnames);
    try {
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
    PyObject* ttype = PyTuple_GET_ITEM(state, 1);
    PyObject* ptype = PyTuple_GET_ITEM(state, 2);
    PyObject* ac = PyTuple_GET_ITEM(state, 3);
    uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
    if (n >= 1 && n <= 2 && !amp_reg && !graph_capture_active()
            && PyThreadState_GetID(PyThreadState_Get()) == tid
            && PyList_GET_SIZE(ac) == 0) {
        PyObject* seq_obj = args[0];
        int64 dim = 0;
        bool has_dim = (n >= 2);
        bool has_out = false;
        bool ok = (PyTuple_CheckExact(seq_obj) || PyList_CheckExact(seq_obj));
        if (ok && n == 2) {
            if (!exact_int(args[1], dim)) { PyErr_Clear(); ok = false; }
        }
        if (ok && kwnames) {
            ensure_op_kw_interns();
            Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
            for (Py_ssize_t i = 0; i < nkw; ++i) {
                PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                PyObject* v = args[n + i];
                if ((k == kw_dim || k == kw_axis) && !has_dim) {
                    has_dim = true;
                    if (!exact_int(v, dim)) { PyErr_Clear(); ok = false; break; }
                } else if (k == kw_out && !has_out && v == Py_None) {
                    has_out = true;
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            Py_ssize_t count = PySequence_Fast_GET_SIZE(seq_obj);
            if (count >= 2 && count <= 32) {
                PyObject** items = PySequence_Fast_ITEMS(seq_obj);
                bool all_plain = true;
                for (Py_ssize_t i = 0; i < count; ++i) {
                    if (!compat_fast_detail::is_plain_frontend_obj(items[i], ttype, ptype)
                            || has_blocking_torch_wrapper_state(items[i])) {
                        all_plain = false;
                        break;
                    }
                }
                if (all_plain) {
                    for (Py_ssize_t i = 0; i < count; ++i) {
                        auto* ih = GET_RAW_PTR(VarHolder, items[i]);
                        if (PREDICT_BRANCH_NOT_TAKEN(ih->has_conj_in_view()))
                            ih->refresh_conj_if_stale();
                    }
                    Var* v0 = GET_RAW_PTR(VarHolder, items[0])->var;
                    int nd = static_cast<int>(v0->shape.size());
                    int64 d = dim < 0 ? dim + nd + 1 : dim;
#ifdef IS_ACL
                    if (d >= 0 && d <= nd && v0->num > 0
                            && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                            && runtime_flag_no_grad()
                            && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl) {
                        PyObject* eager = cuda_eager_stack(seq_obj, static_cast<int>(d));
                        if (!eager) return nullptr;
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    }
#endif
                    if (d >= 0 && d <= nd && v0->num > 0
                            && !v0->has_dynamic_shape() && !v0->has_unresolved_storage_layout()
                            && v0->placement.explicit_backend
                            && (v0->placement.device.backend == BackendId::Cuda
                                || v0->placement.device.backend == BackendId::Cpu)) {
                        bool maybe_rope_tag = (count == 2 && d == nd && runtime_flag_no_grad()
                            && v0->placement.device.backend == BackendId::Cuda && !v0->is_finished());
                        bool maybe_ssm = (count >= 4 && runtime_flag_no_grad()
                            && v0->placement.device.backend == BackendId::Cuda
                            && nd == 2 && !GET_RAW_PTR(VarHolder, items[count - 1])->var->is_finished());
                        if (!maybe_rope_tag && !maybe_ssm) {
                            bool compat = true;
                            for (Py_ssize_t i = 1; i < count; ++i) {
                                Var* vi = GET_RAW_PTR(VarHolder, items[i])->var;
                                if (vi->dtype() != v0->dtype() || vi->shape != v0->shape
                                        || vi->has_dynamic_shape() || vi->has_unresolved_storage_layout()
                                        || !vi->placement.explicit_backend
                                        || vi->placement != v0->placement
                                        || vi->device_id != v0->device_id) {
                                    compat = false;
                                    break;
                                }
                            }
                            if (compat) {
                                try {
#if PY_VERSION_HEX >= 0x03090000
                                    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked))
                                        install_eager_mean_if_ready();
#endif
                                    const Py_ssize_t eager_stack_limit = (nd == 0) ? 32 : 8;
                                    if (count <= eager_stack_limit && runtime_flag_no_grad()
                                            && v0->placement.device.backend == BackendId::Cuda) {
                                        if (count <= 8) {
                                            PyObject* eager = cuda_eager_stack(seq_obj, static_cast<int>(d));
                                            if (!eager) return nullptr;
                                            if (eager != Py_None) return eager;
                                            Py_DECREF(eager);
                                        }
                                        PyObject* eager_v = cuda_eager_stack_views(seq_obj, static_cast<int>(d));
                                        if (!eager_v) return nullptr;
                                        if (eager_v != Py_None) return eager_v;
                                        Py_DECREF(eager_v);
                                    }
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
                                    if (v0->placement.device.backend == BackendId::Cuda
                                            && accelerator_backend_id() == BackendId::Cuda
                                            && !kernel_op_registered("tensor.concat")
                                            && (v0->dsize() == 1 || v0->dsize() == 2
                                                || v0->dsize() == 4 || v0->dsize() == 8)) {
                                        if (count == 2 && has_op("fast_cat2")
                                                && (all_contig || nd + 1 <= 4)) {
                                            VarPtr out = make_fast_cat2(uvars[0], uvars[1], static_cast<int>(d), false);
                                            return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
                                        }
                                        if (count >= 3 && all_contig && has_op("fast_cat_n")) {
                                            static auto make_fcn = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");
                                            VarPtr out = make_fcn(std::move(uvars), static_cast<int>(d));
                                            return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
                                        }
                                    }
                                } catch (const std::exception& error) {
                                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                                    return nullptr;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in stack");
        return nullptr;
    }
}

PyObject* make_op_cfunc(PyMethodDef* def, PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder state(PyTuple_Pack(5, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) {
        PyErr_Clear();
        owner = Py_None;
        Py_INCREF(owner);
    }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(def, state.obj, owner_hold.obj);
}

} // namespace

void install_fast_tensor_views(PyObject* tensor_type, PyObject* param_type,
                               PyObject* jt_dict, PyObject* native_contiguous) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    USER_CHECK(PyDict_Check(jt_dict)) << "jt_dict must be a dict";
    replace_reference(fast_view_jt_dict, jt_dict);
    replace_reference(fast_view_native_contiguous, native_contiguous);
    replace_reference(fast_view_tensor_type, tensor_type);
    replace_reference(fast_view_param_type, param_type == Py_None ? nullptr : param_type);
    replace_reference(eager_param_type, param_type == Py_None ? nullptr : param_type);
    static PyMethodDef view_defs[FV_COUNT] = {
        {"view",       reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_VIEW>),       METH_FASTCALL | METH_KEYWORDS,
         "view($self, /, *shape)\n--\n\nReturns a new tensor with the same data as the self tensor but of a different shape."},
        {"reshape",    reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_RESHAPE>),    METH_FASTCALL | METH_KEYWORDS,
         "reshape($self, /, *shape)\n--\n\nReturns a tensor with the same data and number of elements as self, with the specified shape."},
        {"transpose",  reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_TRANSPOSE>),  METH_FASTCALL | METH_KEYWORDS,
         "transpose($self, /, dim0, dim1)\n--\n\nReturns a tensor that is a transposed version of self."},
        {"permute",    reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_PERMUTE>),    METH_FASTCALL | METH_KEYWORDS,
         "permute($self, /, *dims)\n--\n\nReturns a view of the original tensor with its dimensions permuted."},
        {"unsqueeze",  reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_UNSQUEEZE>),  METH_FASTCALL | METH_KEYWORDS,
         "unsqueeze($self, /, dim)\n--\n\nReturns a new tensor with a dimension of size one inserted at the specified position."},
        {"squeeze",    reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_SQUEEZE>),    METH_FASTCALL | METH_KEYWORDS,
         "squeeze($self, /, dim=None)\n--\n\nReturns a tensor with all specified dimensions of input of size 1 removed."},
        {"contiguous", reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_CONTIGUOUS>), METH_FASTCALL | METH_KEYWORDS,
         "contiguous($self, /, memory_format=None)\n--\n\nReturns a contiguous in memory tensor containing the same data as self tensor."},
        {"expand",     reinterpret_cast<PyCFunction>(fast_tensor_view_call<FV_EXPAND>),     METH_FASTCALL | METH_KEYWORDS,
         "expand($self, /, *sizes)\n--\n\nReturns a new view of the self tensor with singleton dimensions expanded to a larger size."},
    };
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (!ttype->tp_dict) return;
    for (int i = 0; i < FV_COUNT; ++i) {
        PyObject* existing = PyDict_GetItemString(ttype->tp_dict, view_defs[i].ml_name);
        if (!existing) {
            PyObjHolder name_key(PyUnicode_FromString(view_defs[i].ml_name));
            if (name_key.obj) existing = _PyType_Lookup(ttype, name_key.obj);
        }
        if (existing && !(Py_TYPE(existing) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &view_defs[i])) {
            replace_reference(fast_view_fallbacks[i], existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &view_defs[i]));
            if (!descr.obj || PyObject_SetAttrString(tensor_type, view_defs[i].ml_name, descr.obj) < 0)
                return;
        }
    }
#else
    (void)tensor_type; (void)param_type; (void)jt_dict; (void)native_contiguous;
#endif
}

PyObject* make_fast_add(PyObject* fallback, PyObject* tensor_type,
                        PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"add", reinterpret_cast<PyCFunction>(fast_add_call),
        METH_FASTCALL | METH_KEYWORDS,
        "add($self, /, input, other, *, alpha=1, out=None)\n--\n\nElementwise addition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_clamp(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"clamp", reinterpret_cast<PyCFunction>(fast_clamp_call),
        METH_FASTCALL | METH_KEYWORDS,
        "clamp($self, /, input, min=None, max=None, min_v=None, max_v=None)\n--\n\nClamp elements into [min, max]."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_where(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"where", reinterpret_cast<PyCFunction>(fast_where_call),
        METH_FASTCALL | METH_KEYWORDS,
        "where($self, /, condition, input=None, other=None, *, out=None)\n--\n\nSelect elements by condition."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}

PyObject* make_fast_stack(PyObject* fallback, PyObject* tensor_type,
                          PyObject* param_type, PyObject* autocast_order) {
    static PyMethodDef def = {"stack", reinterpret_cast<PyCFunction>(fast_stack_call),
        METH_FASTCALL | METH_KEYWORDS,
        "stack($self, /, tensors, dim=0, *, axis=None, out=None)\n--\n\nConcatenate tensors along a new dimension."};
    return make_op_cfunc(&def, fallback, tensor_type, param_type, autocast_order);
}


PyObject* try_tag_rotate_half_py(PyObject* result, PyObject* negative, PyObject* positive, int64 dim) {
    if ((dim != -1 && dim != 3)
            || !is_var(result) || !is_var(negative) || !is_var(positive))
        Py_RETURN_FALSE;
    try {
        GraphEntryScope entry{true};
        Var* res_v = GET_RAW_PTR(VarHolder, result)->var;
        Var* neg_v = GET_RAW_PTR(VarHolder, negative)->var;
        Var* pos_v = GET_RAW_PTR(VarHolder, positive)->var;
        if (!res_v || !neg_v || !pos_v || res_v->is_finished()
                || res_v->shape.size() != 4 || neg_v->shape.size() != 4 || pos_v->shape.size() != 4)
            Py_RETURN_FALSE;
        Op* res_op = res_v->input();
        if (!res_op) Py_RETURN_FALSE;
        static const OpId concat_id = has_op("concat") ? get_op_id("concat") : OpId{};
        static const OpId mapped_concat_id = has_op("mapped_concat") ? get_op_id("mapped_concat") : OpId{};
        static const OpId fast_cat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
        static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
        static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
        const bool is_cat_op = (has_op("concat") && res_op->is_op(concat_id))
            || (has_op("mapped_concat") && res_op->is_op(mapped_concat_id))
            || (has_op("fast_cat2") && res_op->is_op(fast_cat2_id));
        const bool is_code_op = res_op->is_op(op_ids::code());
        const bool is_setitem_op = has_op("setitem") && res_op->is_op(setitem_id);
        const bool is_ternary_op = has_op("ternary") && res_op->is_op(ternary_id);
        if (!is_cat_op && !is_code_op && !is_setitem_op && !is_ternary_op) Py_RETURN_FALSE;
        if (res_v->dtype() != neg_v->dtype() || neg_v->dtype() != pos_v->dtype())
            Py_RETURN_FALSE;
        VarPtr src = matching_rotate_half_source_owned(neg_v, pos_v, 3);
        if (!src || src->shape != res_v->shape || src->dtype() != res_v->dtype())
            Py_RETURN_FALSE;
        if (is_cat_op) {
            if (res_op->_inputs.size() != 2) Py_RETURN_FALSE;
            Var* r0 = res_op->input(0);
            Var* r1 = res_op->input(1);
            if (!r0 || !r1) Py_RETURN_FALSE;
            const bool is_fast_cat2_neg = has_op("fast_cat2") && res_op->is_op(fast_cat2_id)
                && is_fast_cat2_neg_a_dim(res_op, 3);
            if (is_fast_cat2_neg) {
                VarPtr op_src = matching_rotate_half_slices_owned(r0, r1, 3);
                if (!op_src || op_src.ptr != src.ptr)
                    Py_RETURN_FALSE;
            } else if (r0 != neg_v || r1 != pos_v) {
                VarPtr op_src = matching_rotate_half_source_owned(r0, r1, 3);
                if (!op_src || op_src.ptr != src.ptr)
                    Py_RETURN_FALSE;
            }
        } else if (is_code_op) {
            auto* code_op = static_cast<CodeOp*>(res_op);
            if (code_op->prepared_cuda_source != &rotate_half_code_token()
                    || res_op->_inputs.size() != 1
                    || res_op->input(0) != src.ptr)
                Py_RETURN_FALSE;
        } else if (is_setitem_op) {
            if (!validate_setitem_rotate_half(res_op, src.ptr, neg_v, pos_v))
                Py_RETURN_FALSE;
        } else if (is_ternary_op) {
            if (!validate_ternary_rotate_half(res_op, src.ptr, neg_v, pos_v))
                Py_RETURN_FALSE;
        }
        const bool mark_no_grad = !src->is_stop_grad()
            && (res_v->is_stop_grad() || neg_v->is_stop_grad() || pos_v->is_stop_grad());
        PyObjHolder orig;
        {
            PyTensorFrontendScope scope(positive);
            orig.assign(to_py_object<VarHolder*>(new VarHolder(std::move(src))));
        }
        if (!orig.obj) return nullptr;
        if (!set_rotate_half_tags(result, orig.obj, mark_no_grad)) return nullptr;
        Py_RETURN_TRUE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyObject* try_tag_rope_sin_mul_py(PyObject* left, PyObject* right, PyObject* result,
                                  PyObject* concat_ok_cb) {
    if (!is_var(left) || !is_var(right) || !is_var(result))
        Py_RETURN_FALSE;
    try {
        GraphEntryScope entry{true};
        PyObject* k_src = k_rotate_half_src();
        if (!k_src) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return nullptr;
        }
        auto try_side = [&](PyObject* rot_obj, PyObject* sin_obj) -> int {
            PyObject* raw_src = arithmetic_offer(rot_obj, k_src);
            if (!raw_src || !is_var(raw_src)) return 0;
            Py_INCREF(raw_src);
            PyObjHolder src_hold(raw_src);
            Var* rot_v = GET_RAW_PTR(VarHolder, rot_obj)->var;
            Var* src_v = GET_RAW_PTR(VarHolder, src_hold.obj)->var;
            Var* sin_v0 = GET_RAW_PTR(VarHolder, sin_obj)->var;
            Var* res_v0 = GET_RAW_PTR(VarHolder, result)->var;
            if (!rot_v || !src_v || !sin_v0 || !res_v0 || res_v0->is_finished()
                    || res_v0->shape != src_v->shape)
                return 0;
            VarPtr rot_pin(rot_v);
            VarPtr src_pin(src_v);
            VarPtr sin_pin(sin_v0);
            VarPtr res_pin(res_v0);
            if (!validate_rotate_half_producer(
                    rot_v, src_v, rot_obj, src_hold.obj,
                    /*require_stamp_for_opaque=*/true,
                    /*allow_python_opaque_producers=*/true,
                    concat_ok_cb)) {
                return PyErr_Occurred() ? -1 : 0;
            }
            bool had_stamp_before = false;
            Op* rot_op_before = rot_v->input();
            if (!check_rotate_half_stamp_4(rot_obj, src_hold.obj, rot_v, src_v, had_stamp_before))
                return 0;
            bool ran_bool = false;
            if (!runtime_flag_no_grad()) {
                PyObject* k_ng = k_rotate_half_no_grad();
                PyObject* rh_ng = k_ng ? arithmetic_offer(rot_obj, k_ng) : nullptr;
                if (rh_ng) {
                    ran_bool = true;
                    Py_INCREF(rh_ng);
                    const int truth = PyObject_IsTrue(rh_ng);
                    Py_DECREF(rh_ng);
                    if (truth < 0) return -1;
                    if (truth > 0) return 0;
                }
            }
            Var* rv = GET_RAW_PTR(VarHolder, rot_obj)->var;
            Var* sv = GET_RAW_PTR(VarHolder, src_hold.obj)->var;
            Var* fv = GET_RAW_PTR(VarHolder, sin_obj)->var;
            Var* ov = GET_RAW_PTR(VarHolder, result)->var;
            if (!rv || !sv || !fv || !ov
                    || rv != rot_v || sv != src_v || fv != sin_v0 || ov != res_v0
                    || rv->is_finished() || ov->is_finished()
                    || rv->input() != rot_op_before
                    || rv->shape != sv->shape || ov->shape != sv->shape)
                return 0;
            if (ran_bool) {
                if (arithmetic_offer(rot_obj, k_src) != src_hold.obj)
                    return 0;
                bool has_st_after = false;
                if (!check_rotate_half_stamp_4(rot_obj, src_hold.obj, rv, sv, has_st_after))
                    return 0;
                if (had_stamp_before && !has_st_after)
                    return 0;
            }
            Op* out_op = ov->input();
            if (!out_op || !out_op->is_op(op_ids::binary()) || out_op->ns != ns_multiply
                    || out_op->inputs().size() < 2)
                return 0;
            Var* mul_l = rope_strip_broadcast(out_op->input(0));
            Var* mul_r = rope_strip_broadcast(out_op->input(1));
            const bool operands_match =
                (mul_l == rv && rope_var_matches_sin(mul_r, fv, ov->shape))
                || (mul_r == rv && rope_var_matches_sin(mul_l, fv, ov->shape));
            if (!operands_match) return 0;
            if (!runtime_flag_no_grad()) {
                if ((!sv->is_stop_grad() && (rv->is_stop_grad() || ov->is_stop_grad()))
                        || (!fv->is_stop_grad() && ov->is_stop_grad()))
                    return 0;
            }
            if (!set_rope_sin_tags(result, src_hold.obj, sin_obj, rot_obj))
                return -1;
            return 1;
        };
        int r = try_side(left, right);
        if (r < 0) return nullptr;
        if (r > 0) Py_RETURN_TRUE;
        r = try_side(right, left);
        if (r < 0) return nullptr;
        if (r > 0) Py_RETURN_TRUE;
        Py_RETURN_FALSE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyObject* try_neox_rope_operands_py(PyObject* cos_term, PyObject* sin_term,
                                    PyObject* concat_ok_cb) {
    if (!is_var(cos_term) || !is_var(sin_term))
        Py_RETURN_NONE;
    try {
        GraphEntryScope entry{true};
        PyObject* k_sin = k_rope_sin();
        if (!k_sin) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return nullptr;
        }
        PyObject* raw_tag = arithmetic_offer(sin_term, k_sin);
        if (!raw_tag || !PyTuple_CheckExact(raw_tag) || PyTuple_GET_SIZE(raw_tag) != 2)
            Py_RETURN_NONE;
        PyObject* src_obj = PyTuple_GET_ITEM(raw_tag, 0);
        PyObject* sin_obj = PyTuple_GET_ITEM(raw_tag, 1);
        Py_INCREF(src_obj);
        PyObjHolder hold_src(src_obj);
        Py_INCREF(sin_obj);
        PyObjHolder hold_sin(sin_obj);
        if (!is_var(src_obj) || !is_var(sin_obj))
            Py_RETURN_NONE;
        Var* cos_v = GET_RAW_PTR(VarHolder, cos_term)->var;
        Var* src_v = GET_RAW_PTR(VarHolder, src_obj)->var;
        Var* sin_v0 = GET_RAW_PTR(VarHolder, sin_obj)->var;
        if (!cos_v || !src_v || !sin_v0 || cos_v->is_finished()
                || cos_v->shape != src_v->shape)
            Py_RETURN_NONE;
        VarPtr cos_pin(cos_v);
        VarPtr src_pin(src_v);
        VarPtr sin_pin(sin_v0);
        if (!validate_rope_sin_term(sin_term, src_obj, sin_obj,
                                    /*require_stamp=*/true,
                                    /*allow_python_opaque_producers=*/true,
                                    concat_ok_cb)) {
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_NONE;
        }
        Var* cv = GET_RAW_PTR(VarHolder, cos_term)->var;
        Var* sv = GET_RAW_PTR(VarHolder, src_obj)->var;
        Var* stv = GET_RAW_PTR(VarHolder, sin_term)->var;
        Var* sinv = GET_RAW_PTR(VarHolder, sin_obj)->var;
        if (!cv || !sv || !stv || !sinv
                || cv != cos_v || sv != src_v || sinv != sin_v0
                || cv->is_finished() || cv->shape != sv->shape)
            Py_RETURN_NONE;
        if (!runtime_flag_no_grad()) {
            if (!sv->is_stop_grad() && (cv->is_stop_grad() || stv->is_stop_grad()))
                Py_RETURN_NONE;
            if (!sinv->is_stop_grad() && stv->is_stop_grad())
                Py_RETURN_NONE;
        }
        PyObject* cos_tensor = neox_rope_cosine(cos_term, src_obj);
        if (!cos_tensor) return nullptr;
        PyObjHolder hold_cos(cos_tensor);
        if (cos_tensor == Py_None || !is_var(cos_tensor))
            Py_RETURN_NONE;
        if (!runtime_flag_no_grad()) {
            Var* ct_v = GET_RAW_PTR(VarHolder, cos_tensor)->var;
            Var* cv = GET_RAW_PTR(VarHolder, cos_term)->var;
            if (!ct_v || !cv || (!ct_v->is_stop_grad() && cv->is_stop_grad()))
                Py_RETURN_NONE;
        }
        return PyTuple_Pack(3, src_obj, cos_tensor, sin_obj);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}
} // namespace jittor
