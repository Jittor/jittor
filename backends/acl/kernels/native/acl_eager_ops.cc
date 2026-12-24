// Direct eager CANN aclnn launchers for already-materialized contiguous ACL
// tensors under no_grad / stop_grad outside graph capture.
#include <acl/acl.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_exp2.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_log1p.h>
#include <aclnnop/aclnn_s_where.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_softmax.h>
#include <aclnnop/aclnn_swish.h>
#include <aclnnop/aclnn_cat.h>
#include <aclnnop/aclnn_stack.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_cumsum.h>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

#include "acl_jittor.h"
#include "acl_op_registry.h"
#include "acl_runtime.h"
#include "aclops/base_op.h"
#include "aclops/utils.h"
#include "aclnn/aclnn.h"
#include "core/var.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {
namespace {

struct AclScratchGuard {
    AclRunnerScratch* s;
    ~AclScratchGuard() { acl_scratch_release(s); }
};

struct AclScopedScalar {
    aclScalar* ptr = nullptr;
    explicit AclScopedScalar(aclScalar* p = nullptr) : ptr(p) {}
    ~AclScopedScalar() {
        if (ptr) aclDestroyScalar(ptr);
    }
    AclScopedScalar(const AclScopedScalar&) = delete;
    AclScopedScalar& operator=(const AclScopedScalar&) = delete;
};

inline bool is_acl_eager_float(NanoString dt) {
    if (dt == ns_float32 || dt == ns_float16) return true;
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    return false;
}

inline aclScalar* make_float_scalar(double val, NanoString dt) {
    if (dt == ns_float64) {
        return aclCreateScalar(&val, aclDataType::ACL_DOUBLE);
    }
    float fv = static_cast<float>(val);
    return aclCreateScalar(&fv, aclDataType::ACL_FLOAT);
}

inline const char* unary_registry_name(FastUnaryOp op) {
    switch (op) {
        case FastUnaryOp::Exp:        return "Exp";
        case FastUnaryOp::Log:        return "Log";
        case FastUnaryOp::Log2:       return "Log2";
        case FastUnaryOp::Expm1:      return "Expm1";
        case FastUnaryOp::Sqrt:       return "Sqrt";
        case FastUnaryOp::Rsqrt:      return "Rsqrt";
        case FastUnaryOp::Reciprocal: return "Reciprocal";
        case FastUnaryOp::Abs:        return "Abs";
        case FastUnaryOp::Neg:        return "Neg";
        case FastUnaryOp::Sin:        return "Sin";
        case FastUnaryOp::Cos:        return "Cos";
        case FastUnaryOp::Tan:        return "Tan";
        case FastUnaryOp::Tanh:       return "Tanh";
        case FastUnaryOp::Sigmoid:    return "Sigmoid";
        case FastUnaryOp::Relu:       return "ReLU";
        case FastUnaryOp::Erf:        return "Erf";
        case FastUnaryOp::Floor:      return "Floor";
        case FastUnaryOp::Ceil:       return "Ceil";
        case FastUnaryOp::Round:      return "Round";
        case FastUnaryOp::Trunc:      return "Trunc";
        case FastUnaryOp::Sign:       return "Sign";
        case FastUnaryOp::Asin:       return "Asin";
        case FastUnaryOp::Acos:       return "Acos";
        case FastUnaryOp::Atan:       return "Atan";
        case FastUnaryOp::Sinh:       return "Sinh";
        case FastUnaryOp::Cosh:       return "Cosh";
        case FastUnaryOp::Asinh:      return "Asinh";
        case FastUnaryOp::Acosh:      return "Acosh";
        case FastUnaryOp::Atanh:      return "Atanh";
        case FastUnaryOp::Erfinv:     return "Erfinv";
        default:                      return nullptr;
    }
}

inline const AclOpFunctions* cached_unary_entry(int op_id) {
    static constexpr int kMaxUnary = 64;
    static const AclOpFunctions* table[kMaxUnary] = {};
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        const auto& reg = acl_op_registry();
        for (int i = 0; i < kMaxUnary; ++i) {
            const char* name = unary_registry_name(static_cast<FastUnaryOp>(i));
            if (!name) continue;
            auto it = reg.find(name);
            if (it != reg.end() && it->second.supports(AclOpFunctions::QueryKind::Unary)) {
                table[i] = &it->second;
            }
        }
    });
    if (op_id < 0 || op_id >= kMaxUnary) return nullptr;
    return table[op_id];
}

inline const char* binary_registry_name(FastBinaryOp op) {
    switch (op) {
        case FastBinaryOp::Pow:       return "Pow";
        case FastBinaryOp::Atan2:     return "Atan2";
        case FastBinaryOp::Mul:       return "Mul";
        case FastBinaryOp::Div:       return "RealDiv";
        case FastBinaryOp::Maximum:   return "Maximum";
        case FastBinaryOp::Minimum:   return "Minimum";
        case FastBinaryOp::LogAddExp: return "LogAddExp";
        case FastBinaryOp::FloorDiv:  return "FloorDiv";
        case FastBinaryOp::Fmod:      return "Fmod";
        default:                      return nullptr;
    }
}

inline const AclOpFunctions* cached_binary_entry(int op_id) {
    static constexpr int kMaxBinary = 16;
    static const AclOpFunctions* table[kMaxBinary] = {};
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        const auto& reg = acl_op_registry();
        for (int i = 0; i < kMaxBinary; ++i) {
            const char* name = binary_registry_name(static_cast<FastBinaryOp>(i));
            if (!name) continue;
            auto it = reg.find(name);
            if (it != reg.end() && it->second.supports(AclOpFunctions::QueryKind::Binary)) {
                table[i] = &it->second;
            }
        }
    });
    if (op_id < 0 || op_id >= kMaxBinary) return nullptr;
    return table[op_id];
}

inline bool launch_acl_checked(
    aclnnStatus ws_ret,
    uint64_t ws_size,
    aclOpExecutor* executor,
    AclOpFunctions::Execute launcher) {
    if (ws_ret != ACL_SUCCESS) return false;
    if (ws_size > 0) mallocWorkSpace(ws_size);
    aclnnStatus launch_ret = launcher(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
    if (launch_ret != ACL_SUCCESS) {
        LOGf << "ACL eager op launch failed, return code " << launch_ret
             << " " << acl_error_to_string(launch_ret);
    }
    return true;
}

} // namespace

bool acl_eager_unary(Var* x, int op_id, double p0, double p1, int flags, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || out->num != x->num) return false;
    if (!x->is_contiguous() || !out->is_contiguous()) return false;
    const NanoString dt = x->dtype();
    if (dt != out->dtype() || !is_acl_eager_float(dt)) return false;

    const auto op = static_cast<FastUnaryOp>(op_id);
    const AclOpFunctions* grouped = cached_unary_entry(op_id);
    const bool is_direct =
        (op == FastUnaryOp::Log1p || op == FastUnaryOp::Exp2
         || op == FastUnaryOp::Silu || op == FastUnaryOp::Gelu
         || op == FastUnaryOp::GeluTanh || op == FastUnaryOp::Clamp);
    if (!grouped && !is_direct) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const std::vector<int64_t> sh{x->num};
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;

    if (grouped) {
        AclWorkspaceArguments args;
        args.x = x_t.tensor;
        args.output = out_t.tensor;
        aclnnStatus ws_ret = grouped->workspace(args, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, grouped->launcher());
    }

    if (op == FastUnaryOp::Log1p) {
        aclnnStatus ws_ret = aclnnLog1pGetWorkspaceSize(x_t.tensor, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnLog1p);
    }
    if (op == FastUnaryOp::Exp2) {
        aclnnStatus ws_ret = aclnnExp2GetWorkspaceSize(x_t.tensor, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnExp2);
    }
    if (op == FastUnaryOp::Silu) {
        if (dt == ns_bfloat16) {
            aclnnStatus ws_ret = aclnnSwishGetWorkspaceSize(x_t.tensor, nullptr, out_t.tensor, &ws_size, &executor);
            return launch_acl_checked(ws_ret, ws_size, executor, aclnnSwish);
        }
        aclnnStatus ws_ret = aclnnSiluGetWorkspaceSize(x_t.tensor, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnSilu);
    }
    if (op == FastUnaryOp::Gelu || op == FastUnaryOp::GeluTanh) {
        const int64_t approx = (op == FastUnaryOp::GeluTanh) ? 1 : 0;
        aclnnStatus ws_ret = aclnnGeluV2GetWorkspaceSize(x_t.tensor, approx, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnGeluV2);
    }
    if (op == FastUnaryOp::Clamp) {
        const bool has_min = (flags & 1) != 0;
        const bool has_max = (flags & 2) != 0;
        if (!has_min && !has_max) return false;
        AclScopedScalar min_s(has_min ? make_float_scalar(p0, dt) : nullptr);
        AclScopedScalar max_s(has_max ? make_float_scalar(p1, dt) : nullptr);
        if ((has_min && !min_s.ptr) || (has_max && !max_s.ptr)) return false;
        aclnnStatus ws_ret = aclnnClampGetWorkspaceSize(
            x_t.tensor, min_s.ptr, max_s.ptr, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnClamp);
    }
    return false;
}

bool acl_eager_binary(Var* a, Var* b, int op_id, Var* out) {
    if (!a || !b || !out || !a->mem_ptr || !b->mem_ptr || !out->mem_ptr) return false;
    if (a->num <= 0 || b->num <= 0 || out->num <= 0) return false;
    if (!a->is_contiguous() || !b->is_contiguous() || !out->is_contiguous()) return false;
    const NanoString dt = a->dtype();
    if (b->dtype() != dt || out->dtype() != dt || !is_acl_eager_float(dt)) return false;

    const auto op = static_cast<FastBinaryOp>(op_id);
    const AclOpFunctions* grouped = cached_binary_entry(op_id);
    const bool is_add_sub = (op == FastBinaryOp::Add || op == FastBinaryOp::Sub);
    if (!grouped && !is_add_sub) return false;

    const bool same_shape = (a->shape == b->shape && a->shape == out->shape);
    if (!same_shape && (a->shape.size() > 8 || b->shape.size() > 8 || out->shape.size() > 8))
        return false;

    auto make_shape = [&](const Var* v) {
        if (same_shape) return std::vector<int64_t>{v->num};
        if (v->shape.size() == 0) return std::vector<int64_t>{1};
        std::vector<int64_t> sh(v->shape.size());
        for (size_t i = 0; i < v->shape.size(); ++i) sh[i] = v->shape[i];
        return sh;
    };

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const auto a_sh = make_shape(a);
    const auto b_sh = make_shape(b);
    const auto out_sh = make_shape(out);
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor a_t{&pool, nullptr};
    ScopedRecycledTensor b_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, a_sh, a->mem_ptr, a->size, acl_dt, &a_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, b_sh, b->mem_ptr, b->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;

    if (grouped) {
        AclWorkspaceArguments args;
        args.x = a_t.tensor;
        args.y = b_t.tensor;
        args.output = out_t.tensor;
        aclnnStatus ws_ret = grouped->workspace(args, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, grouped->launcher());
    }

    float one = 1.0f;
    AclScopedScalar alpha(aclCreateScalar(&one, aclDataType::ACL_FLOAT));
    if (!alpha.ptr) return false;
    if (op == FastBinaryOp::Add) {
        aclnnStatus ws_ret = aclnnAddGetWorkspaceSize(
            a_t.tensor, b_t.tensor, alpha.ptr, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnAdd);
    }
    aclnnStatus ws_ret = aclnnSubGetWorkspaceSize(
        a_t.tensor, b_t.tensor, alpha.ptr, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnSub);
}

bool acl_eager_softmax(Var* x, int dim, bool is_log, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || x->shape != out->shape) return false;
    if (!x->is_contiguous() || !out->is_contiguous()) return false;
    const size_t nd = x->shape.size();
    if (nd == 0 || nd > 8 || dim < 0 || dim >= static_cast<int>(nd)) return false;
    const NanoString dt = x->dtype();
    if (dt != out->dtype() || !is_acl_eager_float(dt)) return false;

    std::vector<int64_t> sh(nd);
    for (size_t i = 0; i < nd; ++i) sh[i] = x->shape[i];

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    if (is_log) {
        aclnnStatus ws_ret = aclnnLogSoftmaxGetWorkspaceSize(
            x_t.tensor, static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnLogSoftmax);
    }
    aclnnStatus ws_ret = aclnnSoftmaxGetWorkspaceSize(
        x_t.tensor, static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnSoftmax);
}

bool acl_eager_where(Var* cond, Var* a, Var* b, Var* out) {
    if (!cond || !a || !b || !out) return false;
    if (!cond->mem_ptr || !a->mem_ptr || !b->mem_ptr || !out->mem_ptr) return false;
    if (a->num <= 0 || cond->shape != a->shape || a->shape != b->shape || a->shape != out->shape)
        return false;
    if (!cond->is_contiguous() || !a->is_contiguous() || !b->is_contiguous() || !out->is_contiguous())
        return false;
    if (cond->dtype() != ns_bool) return false;
    const NanoString dt = a->dtype();
    if (b->dtype() != dt || out->dtype() != dt) return false;
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
            && dt != ns_int32 && dt != ns_int64 && dt != ns_bool)
        return false;
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16()) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const std::vector<int64_t> sh{a->num};
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor c_t{&pool, nullptr};
    ScopedRecycledTensor a_t{&pool, nullptr};
    ScopedRecycledTensor b_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, sh, cond->mem_ptr, cond->size, aclDataType::ACL_BOOL, &c_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, a->mem_ptr, a->size, acl_dt, &a_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, b->mem_ptr, b->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnSWhereGetWorkspaceSize(
        c_t.tensor, a_t.tensor, b_t.tensor, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnSWhere);
}

namespace {

inline bool is_acl_cat_stack_dtype(NanoString dt) {
    if (dt == ns_float32 || dt == ns_float16 || dt == ns_int32 || dt == ns_int64
            || dt == ns_int16 || dt == ns_int8 || dt == ns_uint8 || dt == ns_bool)
        return true;
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    return false;
}

bool acl_eager_cat_or_stack(const std::vector<Var*>& inputs, int dim, Var* out, bool is_stack) {
    if (inputs.size() < 2 || !out || !out->mem_ptr || out->num <= 0 || !out->is_contiguous())
        return false;
    const NanoString dt = out->dtype();
    if (!is_acl_cat_stack_dtype(dt)) return false;
    const size_t out_nd = out->shape.size();
    if (out_nd == 0 || out_nd > 8 || dim < 0 || dim >= static_cast<int>(out_nd)) return false;
    for (Var* v : inputs) {
        if (!v || !v->mem_ptr || v->num <= 0 || !v->is_contiguous() || v->dtype() != dt)
            return false;
        if (v->shape.size() > 8) return false;
    }

    const aclDataType acl_dt = get_dtype(dt);
    // aclDestroyTensorList destroys every aclTensor* inside it, so build fresh
    // descriptors with CreateAclTensor (NOT AcquireAclTensor from the pool).
    std::vector<aclTensor*> raw_list;
    raw_list.reserve(inputs.size());
    for (Var* v : inputs) {
        std::vector<int64_t> sh(v->shape.size());
        for (size_t i = 0; i < v->shape.size(); ++i) sh[i] = v->shape[i];
        if (sh.empty()) sh.push_back(1);
        aclTensor* t = nullptr;
        if (CreateAclTensor(sh, v->mem_ptr, v->size, acl_dt, &t, false, nullptr) != ACL_SUCCESS || !t) {
            for (aclTensor* prev : raw_list) aclDestroyTensor(prev);
            return false;
        }
        raw_list.push_back(t);
    }
    struct ListGuard {
        aclTensorList* list = nullptr;
        ~ListGuard() { if (list) aclDestroyTensorList(list); }
    } list_guard{aclCreateTensorList(raw_list.data(), raw_list.size())};
    if (!list_guard.list) {
        for (aclTensor* t : raw_list) aclDestroyTensor(t);
        return false;
    }

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    std::vector<int64_t> out_sh(out_nd);
    for (size_t i = 0; i < out_nd; ++i) out_sh[i] = out->shape[i];
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    if (is_stack) {
        aclnnStatus ws_ret = aclnnStackGetWorkspaceSize(
            list_guard.list, static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnStack);
    }
    aclnnStatus ws_ret = aclnnCatGetWorkspaceSize(
        list_guard.list, static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnCat);
}

} // namespace

bool acl_eager_cat(const std::vector<Var*>& inputs, int dim, Var* out) {
    return acl_eager_cat_or_stack(inputs, dim, out, false);
}

bool acl_eager_stack(const std::vector<Var*>& inputs, int dim, Var* out) {
    return acl_eager_cat_or_stack(inputs, dim, out, true);
}

bool acl_eager_layer_norm(Var* x, Var* weight, Var* bias, double eps, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || x->shape != out->shape || !x->is_contiguous() || !out->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8) return false;
    const NanoString dt = x->dtype();
    if (out->dtype() != dt || !is_acl_eager_float(dt)) return false;
    const int64_t hidden = x->shape[nd - 1];
    if (hidden <= 0) return false;
    if (weight && (!weight->mem_ptr || !weight->is_contiguous() || weight->dtype() != dt
                   || weight->shape.size() != 1 || weight->shape[0] != hidden))
        return false;
    if (bias && (!bias->mem_ptr || !bias->is_contiguous() || bias->dtype() != dt
                 || bias->shape.size() != 1 || bias->shape[0] != hidden))
        return false;

    std::vector<int64_t> x_sh(nd);
    std::vector<int64_t> reduced_sh(nd, 1);
    size_t reduced_num = 1;
    for (size_t i = 0; i < nd; ++i) {
        x_sh[i] = x->shape[i];
        if (i + 1 < nd) {
            reduced_sh[i] = x->shape[i];
            reduced_num *= static_cast<size_t>(x->shape[i]);
        }
    }
    const size_t raw_bytes = std::max<size_t>(1, reduced_num * x->dsize());
    const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
    const int dev = acl_runtime_current_device();
    Allocator* alloc = get_allocator(Device{BackendId::Acl, dev}, false);
    if (!alloc) return false;

    ScopedDeviceScratch scratch_buf;
    scratch_buf.init(alloc, aligned_bytes * 2u, "AclEagerLayerNorm");
    void* mean_ptr = scratch_buf.ptr;
    void* rstd_ptr = static_cast<char*>(scratch_buf.ptr) + aligned_bytes;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor w_t{&pool, nullptr};
    ScopedRecycledTensor b_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    ScopedRecycledTensor mean_t{&pool, nullptr};
    ScopedRecycledTensor rstd_t{&pool, nullptr};

    if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, x_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, reduced_sh, mean_ptr, static_cast<int64_t>(raw_bytes), acl_dt, &mean_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, reduced_sh, rstd_ptr, static_cast<int64_t>(raw_bytes), acl_dt, &rstd_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    const std::vector<int64_t> w_sh{hidden};
    if (weight && AcquireAclTensor(pool, w_sh, weight->mem_ptr, weight->size, acl_dt, &w_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (bias && AcquireAclTensor(pool, w_sh, bias->mem_ptr, bias->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    int64_t norm_dim = hidden;
    struct IntArrayGuard {
        aclIntArray* p = nullptr;
        ~IntArrayGuard() { if (p) aclDestroyIntArray(p); }
    } norm_guard{aclCreateIntArray(&norm_dim, 1)};
    if (!norm_guard.p) return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnLayerNormGetWorkspaceSize(
        x_t.tensor, norm_guard.p, w_t.tensor, b_t.tensor, eps,
        out_t.tensor, mean_t.tensor, rstd_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnLayerNorm);
}

bool acl_eager_rms_norm(Var* x, Var* weight, double eps, Var* out) {
    if (!x || !weight || !out || !x->mem_ptr || !weight->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || x->shape != out->shape || !x->is_contiguous() || !weight->is_contiguous() || !out->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8) return false;
    const NanoString dt = x->dtype();
    if (weight->dtype() != dt || out->dtype() != dt || !is_acl_eager_float(dt)) return false;
    const int64_t hidden = x->shape[nd - 1];
    if (hidden <= 0 || weight->shape.size() != 1 || weight->shape[0] != hidden) return false;
    if (dt == ns_float16 && hidden < 16 && x->num > hidden
            && std::strncmp(acl_soc_name(), "Ascend310P", 10) == 0)
        return false;

    std::vector<int64_t> x_sh(nd);
    std::vector<int64_t> rstd_sh(nd, 1);
    size_t rstd_num = 1;
    for (size_t i = 0; i < nd; ++i) {
        x_sh[i] = x->shape[i];
        if (i + 1 < nd) {
            rstd_sh[i] = x->shape[i];
            rstd_num *= static_cast<size_t>(x->shape[i]);
        }
    }
    const size_t rstd_bytes = std::max<size_t>(1, rstd_num * sizeof(float));
    const int dev = acl_runtime_current_device();
    Allocator* alloc = get_allocator(Device{BackendId::Acl, dev}, false);
    if (!alloc) return false;

    ScopedDeviceScratch scratch_buf;
    scratch_buf.init(alloc, rstd_bytes, "AclEagerRmsNorm");

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);
    const std::vector<int64_t> w_sh{hidden};

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor w_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    ScopedRecycledTensor rstd_t{&pool, nullptr};

    if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, w_sh, weight->mem_ptr, weight->size, acl_dt, &w_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, x_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, rstd_sh, scratch_buf.ptr, static_cast<int64_t>(rstd_bytes), aclDataType::ACL_FLOAT, &rstd_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnRmsNormGetWorkspaceSize(
        x_t.tensor, w_t.tensor, eps, out_t.tensor, rstd_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnRmsNorm);
}

bool acl_eager_cumsum(Var* x, int dim, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || x->shape != out->shape || !x->is_contiguous() || !out->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8 || dim < 0 || dim >= static_cast<int>(nd)) return false;
    const NanoString dt = x->dtype();
    if (out->dtype() != dt || !is_acl_eager_float(dt)) return false;

    std::vector<int64_t> sh(nd);
    for (size_t i = 0; i < nd; ++i) sh[i] = x->shape[i];

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnCumsumGetWorkspaceSize(
        x_t.tensor, static_cast<int64_t>(dim), acl_dt, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnCumsum);
}

} // namespace jittor
