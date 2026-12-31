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
#include <aclnnop/aclnn_argmax.h>
#include <aclnnop/aclnn_argmin.h>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_group_norm.h>
#include <aclnnop/aclnn_scatter.h>
#if defined(__has_include)
#if __has_include(<aclnnop/aclnn_scatter_add.h>)
#include <aclnnop/aclnn_scatter_add.h>
#define JT_ACL_HAS_SCATTER_ADD 1
#endif
#endif
#include <aclnnop/aclnn_topk.h>
#if __has_include(<aclnnop/aclnn_sort.h>)
#include <aclnnop/aclnn_sort.h>
#else
#include <aclnnop/level2/aclnn_sort.h>
#endif
#include <memory>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "acl_jittor.h"
#include "acl_op_registry.h"
#include "acl_runtime.h"
#include "aclops/base_op.h"
#include "aclops/gather_scatter_op_acl.h"
#include "aclops/binary_op_acl.h"
#include "aclops/reduce_op_acl.h"
#include "aclops/utils.h"
#include "aclops/scan_op_acl.h"
#include "ops/scan_op.h"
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

// mem_ptr already includes the view offset. Compare ranges by subtraction
// so even an externally supplied pointer near UINTPTR_MAX cannot wrap.
inline bool disjoint_payload(const Var* dst, const Var* src) {
    const int64_t dst_span = dst->storage_span_bytes();
    const int64_t src_span = src->storage_span_bytes();
    if (dst_span <= 0 || src_span <= 0) return false;
    const auto d = reinterpret_cast<uintptr_t>(dst->mem_ptr);
    const auto s = reinterpret_cast<uintptr_t>(src->mem_ptr);
    return d < s ? s - d >= static_cast<uintptr_t>(dst_span)
                 : d - s >= static_cast<uintptr_t>(src_span);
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

struct ExecutorDeleter {
    void operator()(aclOpExecutor* executor) const noexcept {
        auto status = aclDestroyAclOpExecutor(executor);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "ACL executor destruction failed (%d)\n", int(status));
    }
};
using ExecutorOwner = std::unique_ptr<aclOpExecutor, ExecutorDeleter>;

// A one-shot executor transfers to CANN at phase two. Until then it belongs
// to the caller, including when workspace allocation or stream lookup throws.
inline bool launch_acl_checked(
    aclnnStatus ws_ret,
    uint64_t ws_size,
    aclOpExecutor* executor,
    AclOpFunctions::Execute launcher, bool repeatable = false) {
    ExecutorOwner pending(repeatable ? nullptr : executor);
    if (ws_ret != ACL_SUCCESS) return false;
    if (ws_size > 0) mallocWorkSpace(ws_size);
    auto* workspace = ws_size > 0 ? workspaceAddr : nullptr;
    auto stream = aclstream;
    pending.release();
    aclnnStatus launch_ret = launcher(workspace, ws_size, executor, stream);
    if (launch_ret != ACL_SUCCESS) {
        LOGf << "ACL eager op launch failed, return code " << launch_ret
             << " " << acl_error_to_string(launch_ret);
    }
    if (runtime_device_state().sync_run) {
        CHECK(aclrtSynchronizeStream(aclstream) == ACL_SUCCESS) << "ACL eager sync failed";
    }
    return true;
}

} // namespace

bool acl_eager_unary(Var* x, int op_id, double p0, double p1, int flags, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || out->num != x->num) return false;
    if (!x->is_contiguous() || !out->is_contiguous()) return false;
    const NanoString dt = x->dtype();
    const auto op = static_cast<FastUnaryOp>(op_id);
    const bool paired = dt == ns_complex64 && op == FastUnaryOp::Neg;
    if (dt != out->dtype() || (!paired && !is_acl_eager_float(dt))) return false;
    const AclOpFunctions* grouped = cached_unary_entry(op_id);
    const bool is_direct =
        (op == FastUnaryOp::Log1p || op == FastUnaryOp::Exp2
         || op == FastUnaryOp::Silu || op == FastUnaryOp::Gelu
         || op == FastUnaryOp::GeluTanh || op == FastUnaryOp::Clamp);
    if (!grouped && !is_direct) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const std::vector<int64_t> sh{x->num};
    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (paired) {
        if (!acquire_complex_unary(pool, x, out, &x_t.tensor, &out_t.tensor)) return false;
    } else {
        const aclDataType acl_dt = get_dtype(dt);
        if (AcquireAclTensor(pool, sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor) != ACL_SUCCESS
            || AcquireAclTensor(pool, sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor) != ACL_SUCCESS)
            return false;
    }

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

bool acl_eager_complex_binary(NanoString a, NanoString b, int op_id) {
    const auto op = static_cast<FastBinaryOp>(op_id);
    if (a == ns_complex64 && b == ns_complex64)
        return op == FastBinaryOp::Add || op == FastBinaryOp::Sub;
    if (a == ns_complex64 && b == ns_float32)
        return op == FastBinaryOp::Mul || op == FastBinaryOp::Div;
    return a == ns_float32 && b == ns_complex64 && op == FastBinaryOp::Mul;
}

bool acl_eager_binary(Var* a, Var* b, int op_id, Var* out) {
    if (!a || !b || !out || !a->mem_ptr || !b->mem_ptr || !out->mem_ptr) return false;
    if (a->num <= 0 || b->num <= 0 || out->num <= 0) return false;
    if (!a->is_contiguous() || !b->is_contiguous() || !out->is_contiguous()) return false;
    const NanoString dt = a->dtype();
    const auto op = static_cast<FastBinaryOp>(op_id);
    const bool paired = acl_eager_complex_binary(dt, b->dtype(), op_id);
    if (paired ? out->dtype() != ns_complex64
               : (b->dtype() != dt || out->dtype() != dt || !is_acl_eager_float(dt)))
        return false;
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
    ScopedRecycledTensor a_t{&pool, nullptr};
    ScopedRecycledTensor b_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (paired) {
        if (!acquire_complex_binary(pool, a, b, out, &a_t.tensor, &b_t.tensor, &out_t.tensor))
            return false;
    } else {
        const auto a_sh = make_shape(a);
        const auto b_sh = make_shape(b);
        const auto out_sh = make_shape(out);
        const aclDataType acl_dt = get_dtype(dt);
        if (AcquireAclTensor(pool, a_sh, a->mem_ptr, a->size, acl_dt, &a_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, b_sh, b->mem_ptr, b->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
    }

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

    aclScalar* alpha = acl_float_unit();
    if (!alpha) return false;
    if (op == FastBinaryOp::Add) {
        aclnnStatus ws_ret = aclnnAddGetWorkspaceSize(
            a_t.tensor, b_t.tensor, alpha, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnAdd);
    }
    aclnnStatus ws_ret = aclnnSubGetWorkspaceSize(
        a_t.tensor, b_t.tensor, alpha, out_t.tensor, &ws_size, &executor);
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
            && dt != ns_int32 && dt != ns_int64 && dt != ns_bool && dt != ns_complex64)
        return false;
    if (dt == ns_complex64 && (!acl_complex_layout(a) || !acl_complex_layout(b)
            || !acl_complex_layout(out, true) || !disjoint_payload(out, a)
            || !disjoint_payload(out, b) || !disjoint_payload(out, cond)))
        return false;
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16()) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const std::vector<int64_t> sh{a->num};
    const aclDataType acl_dt = acl_payload_dtype(a);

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
            || dt == ns_int16 || dt == ns_int8 || dt == ns_uint8 || dt == ns_bool
            || dt == ns_complex64)
        return true;
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    return false;
}

bool acl_eager_cat_or_stack(const std::vector<Var*>& inputs, int dim, Var* out, bool is_stack) {
    if (inputs.size() < 2 || !out || !out->mem_ptr || out->num <= 0 || !out->is_contiguous())
        return false;
    const NanoString dt = out->dtype();
    if (!is_acl_cat_stack_dtype(dt)) return false;
    if (dt == ns_complex64 && !acl_complex_layout(out, true)) return false;
    const size_t out_nd = out->shape.size();
    if (out_nd == 0 || out_nd > 8 || dim < 0 || dim >= static_cast<int>(out_nd)) return false;
    for (Var* v : inputs) {
        if (!v || !v->mem_ptr || v->num <= 0 || !v->is_contiguous() || v->dtype() != dt)
            return false;
        if (v->shape.size() > 8) return false;
        if (dt == ns_complex64 && (!acl_complex_layout(v) || !disjoint_payload(out, v)))
            return false;
    }

    const aclDataType acl_dt = acl_payload_dtype(out);
    // aclDestroyTensorList destroys every aclTensor* inside it, so build fresh
    // descriptors with CreateAclTensor (NOT AcquireAclTensor from the pool).
    struct PendingList {
        std::vector<aclTensor*> tensors;
        ~PendingList() {
            for (auto* t : tensors) aclDestroyTensor(t);
        }
    } pending;
    pending.tensors.reserve(inputs.size());
    for (Var* v : inputs) {
        std::vector<int64_t> sh(v->shape.size());
        for (size_t i = 0; i < v->shape.size(); ++i) sh[i] = v->shape[i];
        if (sh.empty()) sh.push_back(1);
        aclTensor* t = nullptr;
        if (CreateAclTensor(sh, v->mem_ptr, v->size, acl_dt, &t, false, nullptr) != ACL_SUCCESS || !t)
            return false;
        pending.tensors.push_back(t);
    }
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> list(
        aclCreateTensorList(pending.tensors.data(), pending.tensors.size()), aclDestroyTensorList);
    if (!list) return false;
    pending.tensors.clear();  // The list now owns every descriptor.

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
            list.get(), static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnStack);
    }
    aclnnStatus ws_ret = aclnnCatGetWorkspaceSize(
        list.get(), static_cast<int64_t>(dim), out_t.tensor, &ws_size, &executor);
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
    if (dt == ns_float32 || dt == ns_complex64)
        return acl_ascendc_unary_scan_run(x, dim, ScanOp::Add, false, false, out);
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

namespace {

inline bool is_acl_order_dtype(NanoString dt) {
    if (dt == ns_float32 || dt == ns_float16 || dt == ns_int32 || dt == ns_int64
            || dt == ns_int16 || dt == ns_int8 || dt == ns_uint8)
        return true;
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    return false;
}

inline bool is_acl_capability_rejection(aclnnStatus status) {
    return status == 161002 || status == 561003 || status == 561112;
}

inline bool is_acl_scatter_dtype(NanoString dt) {
    if (dt == ns_float32 || dt == ns_float16 || dt == ns_int32 || dt == ns_int64)
        return true;
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    return false;
}

constexpr int64_t kCompressedCausalMaskDim = 2048;

struct CausalMaskCache {
    std::mutex mu;
    void* ptrs[64] = {};

    void* get_or_create(int dev) {
        if (dev < 0 || dev >= 64) return nullptr;
        std::lock_guard<std::mutex> lock(mu);
        if (!acl_backend_is_alive()) return nullptr;
        if (ptrs[dev]) return ptrs[dev];
        constexpr size_t kN = static_cast<size_t>(kCompressedCausalMaskDim);
        constexpr size_t kBytes = kN * kN;
        // Allocate and populate the host mask BEFORE switching ACL device so
        // any allocation exception leaves device state completely untouched.
        std::vector<uint8_t> host(kBytes, 0);
        for (size_t r = 0; r < kN; ++r) {
            if (r + 1 < kN) {
                std::memset(host.data() + r * kN + (r + 1), 1, kN - (r + 1));
            }
        }
        struct ScopedDeviceRestore {
            int prev = -1;
            bool active = false;
            ~ScopedDeviceRestore() noexcept {
                if (active && prev >= 0) {
                    aclError rst = aclrtSetDevice(prev);
                    if (rst != ACL_SUCCESS) {
                        std::fprintf(stderr,
                            "ACL SDPA causal mask: restore device %d failed (%d)\n",
                            prev, int(rst));
                    }
                }
            }
        } restore_guard;
        int prev_dev = -1;
        const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
        if (!have_prev || prev_dev != dev) {
            if (aclrtSetDevice(dev) != ACL_SUCCESS) return nullptr;
            restore_guard.prev = prev_dev;
            restore_guard.active = have_prev && (prev_dev >= 0);
        }
        void* dev_ptr = nullptr;
        aclError st = aclrtMalloc(&dev_ptr, kBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (st == ACL_SUCCESS && dev_ptr) {
            st = aclrtMemcpy(dev_ptr, kBytes, host.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE);
            if (st != ACL_SUCCESS) {
                (void)aclrtFree(dev_ptr);
                dev_ptr = nullptr;
            }
        } else {
            dev_ptr = nullptr;
        }
        if (!dev_ptr) return nullptr;
        ptrs[dev] = dev_ptr;
        return dev_ptr;
    }

    // Called exclusively by shutdown_acl_backend() after stream drain and
    // before aclFinalize(); publish_fast_state(false, 0) has already run so
    // do not gate cleanup on acl_backend_is_alive().
    void clear_on_shutdown() noexcept {
        std::lock_guard<std::mutex> lock(mu);
        int prev_dev = -1;
        const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
        for (int dev = 0; dev < 64; ++dev) {
            if (!ptrs[dev]) continue;
            aclError set_st = aclrtSetDevice(dev);
            if (set_st != ACL_SUCCESS) {
                std::fprintf(stderr,
                    "ACL shutdown: select device %d for SDPA causal mask cleanup failed (%d)\n",
                    dev, int(set_st));
                continue;
            }
            aclError free_st = aclrtFree(ptrs[dev]);
            if (free_st != ACL_SUCCESS) {
                std::fprintf(stderr,
                    "ACL shutdown: aclrtFree SDPA causal mask on device %d failed (%d)\n",
                    dev, int(free_st));
                continue;
            }
            ptrs[dev] = nullptr;
        }
        if (have_prev && prev_dev >= 0) (void)aclrtSetDevice(prev_dev);
    }
};

std::atomic<bool> g_sdpa_mask_cache_created{false};

CausalMaskCache& sdpa_causal_mask_cache() {
    static CausalMaskCache* cache = []() {
        auto* c = new CausalMaskCache();
        g_sdpa_mask_cache_created.store(true, std::memory_order_release);
        return c;
    }();
    return *cache;
}

// One last-dimension FP32 plan per launcher on 910B. Only metadata and CANN
// descriptors survive a call. Rebind all three addresses before each launch.
// The caller validated contiguous ND storage and the output shapes, so the
// input shape, k (zero for sort) and two options determine all descriptors.
struct OrderPlan {
    aclOpExecutor* executor = nullptr;
    aclTensor* tensors[3] = {};
    uint64_t bytes = 0;
    int device = -1;
    aclrtStream stream = nullptr;
    NanoVector shape;
    int64_t k = 0;
    bool descending = false;
    bool sorted_or_stable = false;

    OrderPlan() = default;
    OrderPlan(const OrderPlan&) = delete;
    OrderPlan& operator=(const OrderPlan&) = delete;
    ~OrderPlan() {
        if (executor) {
            auto status = aclDestroyAclOpExecutor(executor);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL order executor destruction failed (%d)\n", int(status));
        }
        for (auto* tensor : tensors) {
            if (!tensor) continue;
            auto status = aclDestroyTensor(tensor);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL order tensor destruction failed (%d)\n", int(status));
        }
    }
};

// Backend teardown owns the slots. In particular, do not run a static
// executor destructor after the ACL runtime has gone away.
struct OrderPlans {
    std::unique_ptr<OrderPlan> sort, topk;
};
std::mutex order_mutex;
OrderPlans* order_plans = nullptr;

bool launch_order(Var* x, Var* values, Var* indices, int dim, int64_t k,
                  bool descending, bool sorted_or_stable) {
    auto launch = k ? aclnnTopk : aclnnSort;
    static const bool is_910b = std::strncmp(acl_soc_name(), "Ascend910B", 10) == 0;
    // CANN uses a copy for singleton axes. That executor cannot be made
    // repeatable (561000 on CANN 9.1.1), so launch it once as usual.
    // A detached contiguous slice can still start inside an allocation.
    // CANN's repeatable address setters require all bindings aligned to 32 B.
    const auto addresses = reinterpret_cast<uintptr_t>(x->mem_ptr) |
                           reinterpret_cast<uintptr_t>(values->mem_ptr) |
                           reinterpret_cast<uintptr_t>(indices->mem_ptr);
    const bool cache = is_910b && x->dtype() == ns_float32 && x->shape[dim] > 1 &&
                       dim + 1 == static_cast<int>(x->shape.size()) && !(addresses & 31);
    const char* op = k ? "aclnnTopk" : "aclnnSort";
    std::unique_lock<std::mutex> lock(order_mutex, std::defer_lock);
    std::unique_ptr<OrderPlan>* slot = nullptr;
    if (cache) {
        lock.lock();
        if (!order_plans) order_plans = new OrderPlans;
        slot = k ? &order_plans->topk : &order_plans->sort;
        auto* p = slot->get();
        if (p && p->device == acl_runtime_current_device() && p->stream == aclstream &&
                p->shape == x->shape && p->k == k && p->descending == descending &&
                p->sorted_or_stable == sorted_or_stable) {
            // Unpublish before mutation. Any exception destroys the plan
            // rather than exposing partially rebound or failed state.
            auto active = std::move(*slot);
            auto status = aclSetInputTensorAddr(p->executor, 0, p->tensors[0], x->mem_ptr);
            if (status == ACL_SUCCESS)
                status = aclSetOutputTensorAddr(p->executor, 0, p->tensors[1], values->mem_ptr);
            if (status == ACL_SUCCESS)
                status = aclSetOutputTensorAddr(p->executor, 1, p->tensors[2], indices->mem_ptr);
            USER_CHECK(status == ACL_SUCCESS) << op << "address update failed" << status;
            if (!launch_acl_checked(status, p->bytes, p->executor, launch, true)) return false;
            *slot = std::move(active);
            return true;
        }
    }

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    ScopedRecycledTensor input{&pool, nullptr}, output{&pool, nullptr}, index{&pool, nullptr};
    auto acquire = [&](Var* var, ScopedRecycledTensor& desc) {
        std::vector<int64_t> shape(var->shape.size());
        for (size_t i = 0; i < shape.size(); ++i) shape[i] = var->shape[i];
        auto status = AcquireAclTensor(pool, shape, var->mem_ptr, var->size,
                                       get_dtype(var->dtype()), &desc.tensor);
        USER_CHECK(status == ACL_SUCCESS) << "ACL order descriptor creation failed" << status;
    };
    acquire(x, input);
    acquire(values, output);
    acquire(indices, index);

    std::unique_ptr<OrderPlan> plan;
    if (cache) {
        plan.reset(new OrderPlan);
        plan->device = acl_runtime_current_device();
        plan->stream = aclstream;
        plan->shape = x->shape;
        plan->k = k;
        plan->descending = descending;
        plan->sorted_or_stable = sorted_or_stable;
    }
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    auto status = k
        ? aclnnTopkGetWorkspaceSize(input.tensor, k, dim, descending, sorted_or_stable,
                                    output.tensor, index.tensor, &bytes, &executor)
        : aclnnSortGetWorkspaceSize(input.tensor, sorted_or_stable, dim, descending,
                                    output.tensor, index.tensor, &bytes, &executor);
    ExecutorOwner pending(executor);
    if (status != ACL_SUCCESS) {
        // Decline only known parameter/kernel capability rejections.
        if (is_acl_capability_rejection(status)) return false;
        USER_CHECK(false) << op << "workspace query failed" << status;
    }
    if (!cache) return launch_acl_checked(status, bytes, pending.release(), launch);
    status = aclSetAclOpExecutorRepeatable(executor);
    USER_CHECK(status == ACL_SUCCESS) << op << "repeatable setup failed" << status;
    plan->executor = pending.release();
    plan->bytes = bytes;
    plan->tensors[0] = input.tensor;
    plan->tensors[1] = output.tensor;
    plan->tensors[2] = index.tensor;
    input.tensor = output.tensor = index.tensor = nullptr;
    if (!launch_acl_checked(status, bytes, executor, launch, true)) return false;
    *slot = std::move(plan);
    return true;
}

} // namespace

void acl_eager_plans_clear() noexcept {
    std::lock_guard<std::mutex> lock(order_mutex);
    delete order_plans;
    order_plans = nullptr;
}

void acl_eager_sdpa_cache_clear() noexcept {
    if (!g_sdpa_mask_cache_created.load(std::memory_order_acquire)) return;
    sdpa_causal_mask_cache().clear_on_shutdown();
}

bool acl_eager_scatter_inplace(
    Var* dst, int dim, Var* idx, Var* src, bool is_add, bool zero_first) {
    if (!dst || !idx || !src || !dst->mem_ptr || !idx->mem_ptr || !src->mem_ptr)
        return false;
    if (dst->num <= 0 || idx->num <= 0 || src->num <= 0) return false;
    if (!dst->is_contiguous() || !idx->is_contiguous() || !src->is_contiguous())
        return false;
    const size_t nd = dst->shape.size();
    if (nd < 1 || nd > 8 || idx->shape.size() != nd || src->shape != idx->shape)
        return false;
    if (dim < 0 || dim >= static_cast<int>(nd)) return false;
    for (size_t a = 0; a < nd; ++a) {
        if (static_cast<int>(a) != dim && idx->shape[a] > dst->shape[a])
            return false;
    }
    const NanoString dt = dst->dtype();
    if (src->dtype() != dt) return false;
    if (dt == ns_complex64) {
        if (!acl_complex_layout(dst, true) || !acl_complex_layout(src)
                || !disjoint_payload(dst, src) || !disjoint_payload(dst, idx))
            return false;
    } else if (!is_acl_scatter_dtype(dt)) {
        return false;
    }
    const NanoString idt = idx->dtype();
    if (idt != ns_int64 && idt != ns_int32) return false;

    std::vector<int64_t> dst_sh(nd), idx_sh(nd);
    for (size_t i = 0; i < nd; ++i) {
        dst_sh[i] = dst->shape[i];
        idx_sh[i] = idx->shape[i];
    }

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = acl_payload_dtype(dst);
    const aclDataType idx_dt = get_dtype(idt);

    ScopedRecycledTensor dst_t{&pool, nullptr};
    ScopedRecycledTensor idx_t{&pool, nullptr};
    ScopedRecycledTensor src_t{&pool, nullptr};
    if (dt == ns_complex64 && is_add) {
        if (!acquire_index_lanes(pool, dst, &dst_t.tensor, true)
                || !acquire_index_lanes(pool, idx, &idx_t.tensor)
                || !acquire_index_lanes(pool, src, &src_t.tensor)) return false;
    } else {
        if (AcquireAclTensor(pool, dst_sh, dst->mem_ptr, dst->size, acl_dt, &dst_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, idx_sh, idx->mem_ptr, idx->size, idx_dt, &idx_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, idx_sh, src->mem_ptr, src->size, acl_dt, &src_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
    }

#if defined(JT_ACL_HAS_SCATTER_ADD)
    // Keep sparse updates on InplaceScatter. The extra destination buffer
    // for the dense kernel should never be larger than the source.
    if (is_add && dt == ns_float32 && src->num >= dst->num && acl_soc_supports_scatter_add()) {
        // ScatterAdd has a dedicated reduction kernel. Its self and output
        // must not alias. For a pending zero, initialize the temporary as
        // self and write straight to dst. For a materialized tensor preserve
        // its storage (including any views) by copying back on the same stream.
        const int dev = acl_runtime_current_device();
        auto* allocator = get_allocator(Device{BackendId::Acl, dev}, false);
        USER_CHECK(allocator != nullptr) << "ACL scatter_add allocator unavailable";
        ScopedDeviceScratch tmp;
        tmp.init(allocator, dst->size, "AclScatterAdd");
        ScopedRecycledTensor tmp_t{&pool, nullptr};
        USER_CHECK(AcquireAclTensor(pool, dst_sh, tmp.ptr, dst->size, acl_dt,
                                   &tmp_t.tensor, false, nullptr) == ACL_SUCCESS)
            << "ACL scatter_add scratch descriptor creation failed";
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnScatterAddGetWorkspaceSize(
            zero_first ? tmp_t.tensor : dst_t.tensor, dim, idx_t.tensor, src_t.tensor,
            zero_first ? dst_t.tensor : tmp_t.tensor, &bytes, &executor);
        ExecutorOwner pending(executor);
        if (status == ACL_SUCCESS) {
            if (zero_first) {
                USER_CHECK(acl_eager_memset_zero(tmp.ptr, dst->size, dev))
                    << "ACL scatter_add initialization failed";
            }
            launch_acl_checked(status, bytes, pending.release(), aclnnScatterAdd);
            if (!zero_first) {
                auto copied = aclrtMemcpyAsync(dst->mem_ptr, dst->size, tmp.ptr, dst->size,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                USER_CHECK(copied == ACL_SUCCESS) << "ACL scatter_add writeback failed" << copied;
            }
            return true;
        }
        // Only a rejected query can retry. Scope exit releases its executor
        // and scratch before InplaceScatter sees the untouched destination.
        USER_CHECK(is_acl_capability_rejection(status))
            << "ACL scatter_add workspace query failed" << status;
    }
#endif
    // Query workspace BEFORE zeroing dst so any decline leaves dst untouched.
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnInplaceScatterGetWorkspaceSize(
        dst_t.tensor, static_cast<int64_t>(dim), idx_t.tensor, src_t.tensor,
        is_add ? 1LL : 0LL, &ws_size, &executor);
    ExecutorOwner pending(executor);
    if (ws_ret != ACL_SUCCESS) return false;
    if (zero_first) {
        if (!acl_eager_memset_zero(dst->mem_ptr, static_cast<size_t>(dst->size),
                                   acl_runtime_current_device()))
            return false;
    }
    return launch_acl_checked(ws_ret, ws_size, pending.release(), aclnnInplaceScatter);
}

bool acl_eager_topk(
    Var* x, int64_t k, int dim, bool largest, bool sorted, Var* out_vals, Var* out_idxs) {
    if (!x || !out_vals || !out_idxs || !x->mem_ptr || !out_vals->mem_ptr || !out_idxs->mem_ptr)
        return false;
    if (x->num <= 0 || !x->is_contiguous() || !out_vals->is_contiguous() || !out_idxs->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8 || dim < 0 || dim >= static_cast<int>(nd)) return false;
    if (k <= 0 || k > x->shape[dim]) return false;
    const NanoString dt = x->dtype();
    if (!is_acl_order_dtype(dt) || out_vals->dtype() != dt || out_idxs->dtype() != ns_int64)
        return false;
    if (out_vals->shape.size() != nd || out_idxs->shape != out_vals->shape) return false;
    for (size_t i = 0; i < nd; ++i) {
        if (out_vals->shape[i] != (static_cast<int>(i) == dim ? k : x->shape[i]))
            return false;
    }
    return launch_order(x, out_vals, out_idxs, dim, k, largest, sorted);
}

bool acl_eager_sort(
    Var* x, int dim, bool descending, bool stable, Var* out_vals, Var* out_idxs) {
    if (!x || !out_vals || !out_idxs || !x->mem_ptr || !out_vals->mem_ptr || !out_idxs->mem_ptr)
        return false;
    if (x->num <= 0 || !x->is_contiguous() || !out_vals->is_contiguous() || !out_idxs->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8 || dim < 0 || dim >= static_cast<int>(nd)) return false;
    const NanoString dt = x->dtype();
    if (!is_acl_order_dtype(dt) || out_vals->dtype() != dt || out_idxs->dtype() != ns_int64)
        return false;
    if (out_vals->shape != x->shape || out_idxs->shape != x->shape) return false;

    return launch_order(x, out_vals, out_idxs, dim, 0, descending, stable);
}

bool acl_eager_group_norm(
    Var* x, Var* weight, Var* bias, int64_t num_groups, double eps, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || x->shape != out->shape || !x->is_contiguous() || !out->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 2 || nd > 8 || num_groups <= 0) return false;
    if (!std::isfinite(eps) || eps <= 0.0) return false;
    const NanoString dt = x->dtype();
    if (out->dtype() != dt || !is_acl_eager_float(dt)) return false;
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (N <= 0 || C <= 0 || (C % num_groups) != 0) return false;
    int64_t spatial = 1;
    for (size_t i = 2; i < nd; ++i) {
        if (x->shape[i] <= 0) return false;
        spatial *= x->shape[i];
    }
    // Avoid the known CANN aclnnGroupNorm tile-8 performance cliff for 2 <= spatial <= 7.
    if (spatial >= 2 && spatial <= 7) return false;
    if (weight && (!weight->mem_ptr || !weight->is_contiguous() || weight->dtype() != dt
                   || weight->shape.size() != 1 || weight->shape[0] != C))
        return false;
    if (bias && (!bias->mem_ptr || !bias->is_contiguous() || bias->dtype() != dt
                 || bias->shape.size() != 1 || bias->shape[0] != C))
        return false;

    std::vector<int64_t> x_sh(nd);
    for (size_t i = 0; i < nd; ++i) x_sh[i] = x->shape[i];
    const std::vector<int64_t> stat_sh{N, num_groups};
    const size_t stat_elems = static_cast<size_t>(N) * static_cast<size_t>(num_groups);
    const size_t raw_bytes = std::max<size_t>(1, stat_elems * x->dsize());
    const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
    const int dev = acl_runtime_current_device();
    Allocator* alloc = get_allocator(Device{BackendId::Acl, dev}, false);
    if (!alloc) return false;

    ScopedDeviceScratch scratch_buf;
    scratch_buf.init(alloc, aligned_bytes * 2u, "AclEagerGroupNorm");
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
    if (AcquireAclTensor(pool, stat_sh, mean_ptr, static_cast<int64_t>(raw_bytes), acl_dt, &mean_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, stat_sh, rstd_ptr, static_cast<int64_t>(raw_bytes), acl_dt, &rstd_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    const std::vector<int64_t> w_sh{C};
    if (weight && AcquireAclTensor(pool, w_sh, weight->mem_ptr, weight->size, acl_dt, &w_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (bias && AcquireAclTensor(pool, w_sh, bias->mem_ptr, bias->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnGroupNormGetWorkspaceSize(
        x_t.tensor, w_t.tensor, b_t.tensor, N, C, spatial, num_groups, eps,
        out_t.tensor, mean_t.tensor, rstd_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnGroupNorm);
}

bool acl_eager_reduce(
    Var* x, const std::vector<int64_t>& dims, bool keepdim, bool is_mean, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || out->num <= 0 || !out->is_contiguous()) return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8 || dims.empty()) return false;
    const NanoString dt = x->dtype();
    const bool paired = !is_mean && dt == ns_complex64;
    if (out->dtype() != dt || (!paired && !is_acl_eager_float(dt))) return false;
    const bool x_contig = x->is_contiguous();
    if (!x_contig) {
        if (x->storage_span_bytes() <= 0) return false;
        for (size_t i = 0; i < nd; ++i) {
            if (x->storage_stride(static_cast<int>(i)) < 0) return false;
        }
    }
    uint8_t seen_mask = 0;
    for (int64_t d : dims) {
        if (d < 0 || d >= static_cast<int64_t>(nd)) return false;
        const uint8_t bit = static_cast<uint8_t>(1u << d);
        if (seen_mask & bit) return false;
        seen_mask |= bit;
    }
    NanoVector expected_shape;
    for (size_t i = 0; i < nd; ++i) {
        if (seen_mask & static_cast<uint8_t>(1u << i)) {
            if (keepdim) expected_shape.push_back(1);
        } else {
            expected_shape.push_back(x->shape[i]);
        }
    }
    if (out->shape != expected_shape) return false;

    std::vector<int64_t> x_sh(nd);
    for (size_t i = 0; i < nd; ++i) x_sh[i] = x->shape[i];
    std::vector<int64_t> out_sh(out->shape.size());
    for (size_t i = 0; i < out->shape.size(); ++i) out_sh[i] = out->shape[i];

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = paired ? ACL_FLOAT : get_dtype(dt);
    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    std::vector<int64_t> axes;
    if (paired) {
        if (!acquire_complex_sum(pool, x, out, dims, keepdim, axes, &x_t.tensor, &out_t.tensor))
            return false;
    } else if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor,
                                false, x_contig ? nullptr : x) != ACL_SUCCESS
            || AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor) != ACL_SUCCESS)
        return false;
    const auto& selected = paired ? axes : dims;

    struct IntArrayGuard {
        aclIntArray* p = nullptr;
        ~IntArrayGuard() { if (p) aclDestroyIntArray(p); }
    } dim_guard{aclCreateIntArray(selected.data(), selected.size())};
    if (!dim_guard.p) return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    if (is_mean) {
        aclnnStatus ws_ret = aclnnMeanGetWorkspaceSize(
            x_t.tensor, dim_guard.p, keepdim, acl_dt, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnMean);
    }
    aclnnStatus ws_ret = aclnnReduceSumGetWorkspaceSize(
        x_t.tensor, dim_guard.p, keepdim, acl_dt, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnReduceSum);
}

bool acl_eager_arg_reduce(
    Var* x, int dim, bool keepdim, bool is_min, Var* out) {
    if (!x || !out || !x->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || out->num <= 0 || !x->is_contiguous() || !out->is_contiguous())
        return false;
    const size_t nd = x->shape.size();
    if (nd < 1 || nd > 8 || dim < 0 || dim >= static_cast<int>(nd)) return false;
    const NanoString dt = x->dtype();
    if (out->dtype() != ns_int64) return false;
    if (!is_acl_eager_float(dt) && dt != ns_int32 && dt != ns_int64) return false;
    NanoVector expected_shape;
    for (size_t i = 0; i < nd; ++i) {
        if (static_cast<int>(i) == dim) {
            if (keepdim) expected_shape.push_back(1);
        } else {
            expected_shape.push_back(x->shape[i]);
        }
    }
    if (out->shape != expected_shape) return false;

    std::vector<int64_t> x_sh(nd);
    for (size_t i = 0; i < nd; ++i) x_sh[i] = x->shape[i];
    std::vector<int64_t> out_sh(out->shape.size());
    for (size_t i = 0; i < out->shape.size(); ++i) out_sh[i] = out->shape[i];

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, ACL_INT64, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    if (is_min) {
        aclnnStatus ws_ret = aclnnArgMinGetWorkspaceSize(
            x_t.tensor, static_cast<int64_t>(dim), keepdim, out_t.tensor, &ws_size, &executor);
        return launch_acl_checked(ws_ret, ws_size, executor, aclnnArgMin);
    }
    aclnnStatus ws_ret = aclnnArgMaxGetWorkspaceSize(
        x_t.tensor, static_cast<int64_t>(dim), keepdim, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnArgMax);
}

bool acl_eager_sdpa(
    Var* q, Var* k, Var* v, double scale, bool is_causal, Var* out) {
    if (!q || !k || !v || !out || !q->mem_ptr || !k->mem_ptr || !v->mem_ptr || !out->mem_ptr)
        return false;
    if (std::strncmp(acl_soc_name(), "Ascend310", 9) == 0) return false;
    if (!q->is_contiguous() || !k->is_contiguous() || !v->is_contiguous() || !out->is_contiguous())
        return false;
    if (q->shape.size() != 4 || k->shape.size() != 4 || v->shape.size() != 4
            || out->shape != q->shape)
        return false;
    const NanoString dt = q->dtype();
    if (k->dtype() != dt || v->dtype() != dt || out->dtype() != dt) return false;
    if (dt != ns_float16 && !(dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
        return false;
    const int64_t B = q->shape[0];
    const int64_t Hq = q->shape[1];
    const int64_t S = q->shape[2];
    const int64_t D = q->shape[3];
    const int64_t Hkv = k->shape[1];
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || v->shape[1] != Hkv)
        return false;
    if (k->shape[0] != B || v->shape[0] != B || k->shape[2] != S || v->shape[2] != S
            || k->shape[3] != D || v->shape[3] != D)
        return false;
    if (S <= 1 || S > kCompressedCausalMaskDim || D < 16 || D > 256 || (D % 16) != 0)
        return false;
    if (!std::isfinite(scale)) return false;

    const int dev = acl_runtime_current_device();
    void* mask_ptr = nullptr;
    if (is_causal) {
        mask_ptr = sdpa_causal_mask_cache().get_or_create(dev);
        if (!mask_ptr) return false;
    }

    Allocator* alloc = get_allocator(Device{BackendId::Acl, dev}, false);
    if (!alloc) return false;
    const std::vector<int64_t> stat_sh{B, Hq, S, 8};
    const size_t stat_bytes = static_cast<size_t>(B) * static_cast<size_t>(Hq)
        * static_cast<size_t>(S) * 8u * sizeof(float);
    const size_t aligned_stat = (stat_bytes + 511u) & ~size_t(511u);

    ScopedDeviceScratch stat_buf;
    stat_buf.init(alloc, aligned_stat * 2u, "AclEagerSDPA");
    void* smax_ptr = stat_buf.ptr;
    void* ssum_ptr = static_cast<char*>(stat_buf.ptr) + aligned_stat;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);
    const std::vector<int64_t> q_sh{B, Hq, S, D};
    const std::vector<int64_t> kv_sh{B, Hkv, S, D};
    const std::vector<int64_t> mask_sh{kCompressedCausalMaskDim, kCompressedCausalMaskDim};

    ScopedRecycledTensor q_t{&pool, nullptr};
    ScopedRecycledTensor k_t{&pool, nullptr};
    ScopedRecycledTensor v_t{&pool, nullptr};
    ScopedRecycledTensor o_t{&pool, nullptr};
    ScopedRecycledTensor m_t{&pool, nullptr};
    ScopedRecycledTensor smax_t{&pool, nullptr};
    ScopedRecycledTensor ssum_t{&pool, nullptr};

    if (AcquireAclTensor(pool, q_sh, q->mem_ptr, q->size, acl_dt, &q_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, kv_sh, k->mem_ptr, k->size, acl_dt, &k_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, kv_sh, v->mem_ptr, v->size, acl_dt, &v_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, q_sh, out->mem_ptr, out->size, acl_dt, &o_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, stat_sh, smax_ptr, static_cast<int64_t>(stat_bytes), ACL_FLOAT, &smax_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, stat_sh, ssum_ptr, static_cast<int64_t>(stat_bytes), ACL_FLOAT, &ssum_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (is_causal) {
        constexpr int64_t kMaskBytes = kCompressedCausalMaskDim * kCompressedCausalMaskDim;
        if (AcquireAclTensor(pool, mask_sh, mask_ptr, kMaskBytes, ACL_BOOL, &m_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
    }

    char layout_buf[8] = "BNSD";
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnFlashAttentionScoreGetWorkspaceSize(
        q_t.tensor, k_t.tensor, v_t.tensor,
        nullptr, nullptr, nullptr,
        is_causal ? m_t.tensor : nullptr, nullptr,
        scale, 1.0, 2147483647LL, is_causal ? 0LL : 2147483647LL,
        Hq, layout_buf, 0LL, is_causal ? 2LL : 0LL,
        smax_t.tensor, ssum_t.tensor, nullptr, o_t.tensor,
        &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnFlashAttentionScore);
}

static bool extract_acl_rope_table_shape(const Var* v, std::vector<int64_t>& out_sh,
                                         int64_t& out_bytes) {
    if (!v || !v->mem_ptr || v->num <= 0 || v->storage_offset_bytes != 0)
        return false;
    const size_t nd = v->shape.size();
    if (nd < 1 || nd > 4) return false;
    out_sh.assign(4, 1);
    if (v->is_contiguous()) {
        for (size_t i = 0; i < nd; ++i) {
            if (v->shape[i] <= 0) return false;
            out_sh[4 - nd + i] = v->shape[i];
        }
        out_bytes = v->size;
        return out_bytes > 0;
    }
    if (nd != 4 || v->storage_strides.size() != 4) return false;
    const int64_t dsize = v->dsize();
    if (dsize <= 0) return false;
    int64_t expected_stride = 1;
    for (int i = 3; i >= 0; --i) {
        const int64_t dim = v->shape[i];
        const int64_t st = v->storage_strides[i];
        if (dim <= 0 || st < 0) return false;
        if (st == 0) {
            out_sh[i] = 1;
        } else if (dim == 1) {
            out_sh[i] = 1;
        } else {
            if (st != expected_stride) return false;
            out_sh[i] = dim;
            expected_stride *= dim;
        }
    }
    const int64_t backing_bytes = expected_stride * dsize;
    if (backing_bytes <= 0 || v->storage_span_bytes() != backing_bytes)
        return false;
    out_bytes = backing_bytes;
    return true;
}

bool acl_eager_rope(Var* x, Var* cos, Var* sin, Var* out) {
    if (!x || !cos || !sin || !out) return false;
    if (!x->mem_ptr || !cos->mem_ptr || !sin->mem_ptr || !out->mem_ptr) return false;
    if (x->num <= 0 || cos->num <= 0 || sin->num <= 0 || out->num != x->num) return false;
    if (!x->is_contiguous() || !out->is_contiguous())
        return false;
    const NanoString dt = x->dtype();
    if (cos->dtype() != dt || sin->dtype() != dt || out->dtype() != dt
            || !is_acl_eager_float(dt))
        return false;
    if (x->shape.size() != 4 || out->shape != x->shape) return false;

    std::vector<int64_t> x_sh(4);
    for (int i = 0; i < 4; ++i) {
        x_sh[i] = x->shape[i];
        if (x_sh[i] <= 0) return false;
    }
    std::vector<int64_t> cos_sh, sin_sh;
    int64_t cos_bytes = 0, sin_bytes = 0;
    if (!extract_acl_rope_table_shape(cos, cos_sh, cos_bytes)
            || !extract_acl_rope_table_shape(sin, sin_sh, sin_bytes))
        return false;
    if (cos_sh != sin_sh) return false;
    const auto& cs_sh = cos_sh;

    const char* soc = acl_soc_name();
    const bool is_310p = soc && std::strncmp(soc, "Ascend310P", 10) == 0;
    if (is_310p && x_sh[2] == 1) return false;
    const int64_t D = x_sh[3];
    const int64_t align = is_310p ? 64 : (dt == ns_float32 ? 16 : 32);
    if (D > 1024 || (D % align) != 0 || cs_sh[3] != D) return false;

    const bool batch_ok = (cs_sh[0] == x_sh[0]) || (cs_sh[0] == 1 && !is_310p);
    const bool is_bnsd = batch_ok && cs_sh[1] == 1 && cs_sh[2] == x_sh[2];
    const bool is_bsnd = batch_ok && cs_sh[1] == x_sh[1] && cs_sh[2] == 1;
    const bool is_full = (cs_sh == x_sh);
    if (!(is_bnsd || is_bsnd || is_full)) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor cos_t{&pool, nullptr};
    ScopedRecycledTensor sin_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, cos_sh, cos->mem_ptr, cos_bytes, acl_dt, &cos_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, sin_sh, sin->mem_ptr, sin_bytes, acl_dt, &sin_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, x_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
        x_t.tensor, cos_t.tensor, sin_t.tensor, 0, out_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnRotaryPositionEmbedding);
}

bool acl_eager_contiguous(Var* src, Var* out) {
    if (!src || !out || !src->mem_ptr || !out->mem_ptr) return false;
    if (src->mem_ptr == out->mem_ptr) return false;
    if (src->num <= 0 || out->num != src->num) return false;
    if (src->shape != out->shape || src->dtype() != out->dtype()) return false;
    if (!out->is_contiguous() || src->is_contiguous()) return false;
    const int nd = static_cast<int>(src->shape.size());
    if (nd < 1 || nd > 8) return false;
    if (static_cast<int>(src->storage_strides.size()) != nd) return false;
    for (int i = 0; i < nd; ++i) {
        if (src->shape[i] <= 0 || src->storage_strides[i] < 0) return false;
    }
    const int64_t dsize = src->dsize();
    if (dsize <= 0 || src->storage_span_bytes() < dsize) return false;
    const NanoString dt = src->dtype();
    const bool dt_ok = (dt == ns_float32 || dt == ns_float16
        || (dt == ns_bfloat16 && acl_soc_supports_bfloat16())
        || dt == ns_int64 || dt == ns_int32 || dt == ns_int8
        || dt == ns_uint8 || dt == ns_bool || dt == ns_complex64);
    if (dt == ns_complex64 && (!acl_complex_layout(src) || !acl_complex_layout(out, true)
            || !disjoint_payload(out, src))) return false;
    if (!dt_ok) return false;

    // Detect pure dense permutation of a contiguous base tensor (zero offset,
    // all non-singleton dimensions form an exact permutation of contiguous
    // strides). Dispatching aclnnPermute uses CANN's specialized high-bandwidth
    // AICore transpose kernel rather than generic ViewCopy.
    bool is_pure_permute = (src->storage_offset_bytes == 0
                            && src->storage_span_bytes() == src->num * dsize);
    std::vector<int64_t> base_sh;
    std::vector<int64_t> perm_dims;
    if (is_pure_permute) {
        std::vector<int> non_unit;
        non_unit.reserve(nd);
        for (int i = 0; i < nd; ++i) {
            if (src->shape[i] > 1) {
                if (src->storage_strides[i] <= 0) {
                    is_pure_permute = false;
                    break;
                }
                non_unit.push_back(i);
            }
        }
        if (is_pure_permute && !non_unit.empty()) {
            std::sort(non_unit.begin(), non_unit.end(), [&](int a, int b) {
                return src->storage_strides[a] > src->storage_strides[b];
            });
            int64_t expected_stride = 1;
            for (int k = static_cast<int>(non_unit.size()) - 1; k >= 0; --k) {
                const int ax = non_unit[k];
                if (src->storage_strides[ax] != expected_stride) {
                    is_pure_permute = false;
                    break;
                }
                expected_stride *= src->shape[ax];
            }
            if (is_pure_permute && expected_stride == src->num) {
                std::vector<int> order = non_unit;
                for (int i = 0; i < nd; ++i) {
                    if (src->shape[i] == 1) order.push_back(i);
                }
                base_sh.resize(nd);
                perm_dims.resize(nd);
                for (int b_ax = 0; b_ax < nd; ++b_ax) {
                    base_sh[b_ax] = src->shape[order[b_ax]];
                    perm_dims[order[b_ax]] = b_ax;
                }
            } else {
                is_pure_permute = false;
            }
        } else {
            is_pure_permute = false;
        }
    }

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = acl_payload_dtype(src);

    std::vector<int64_t> out_sh(nd);
    for (int i = 0; i < nd; ++i) out_sh[i] = out->shape[i];

    ScopedRecycledTensor out_t{&pool, nullptr};
    if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
        return false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;

    if (is_pure_permute) {
        ScopedRecycledTensor base_t{&pool, nullptr};
        if (AcquireAclTensor(pool, base_sh, src->mem_ptr, src->size, acl_dt, &base_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        aclIntArray* dims_arr = aclCreateIntArray(perm_dims.data(), perm_dims.size());
        if (!dims_arr) return false;
        struct ArrGuard {
            aclIntArray* arr;
            ~ArrGuard() { if (arr) aclDestroyIntArray(arr); }
        } arr_guard{dims_arr};
        aclnnStatus ws_ret = aclnnPermuteGetWorkspaceSize(
            base_t.tensor, dims_arr, out_t.tensor, &ws_size, &executor);
        if (ws_ret == ACL_SUCCESS)
            return launch_acl_checked(ws_ret, ws_size, executor, aclnnPermute);
        ws_size = 0;
        executor = nullptr;
    }

    ScopedRecycledTensor src_t{&pool, nullptr};
    if (AcquireAclTensor(pool, out_sh, src->mem_ptr, src->size, acl_dt, &src_t.tensor, false, src) != ACL_SUCCESS)
        return false;
    aclnnStatus ws_ret = aclnnInplaceCopyGetWorkspaceSize(
        out_t.tensor, src_t.tensor, &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnInplaceCopy);
}

bool acl_eager_conv_transpose2d(
    Var* x, Var* w, Var* bias, Var* out,
    int sh, int sw, int ph, int pw, int oph, int opw, int dh, int dw,
    int groups, bool allow_hf32) {
    if (!x || !w || !out || !x->mem_ptr || !w->mem_ptr || !out->mem_ptr) return false;
    if (bias && !bias->mem_ptr) return false;
    const NanoString dt = x->dtype();
    if (!is_acl_eager_float(dt) || w->dtype() != dt || out->dtype() != dt) return false;
    if (bias && bias->dtype() != dt) return false;
    const int8_t cube_math_type = (dt == ns_float32 && allow_hf32) ? 1 : 0;
    if (dt == ns_float32 && cube_math_type == 0 && !acl_soc_supports_fp32_cube())
        return false;
    const char* soc = acl_soc_name();
    const bool is_supported_soc = soc
        && (std::strncmp(soc, "Ascend910B", 10) == 0 || std::strncmp(soc, "Ascend310P", 10) == 0);
    if (!is_supported_soc) return false;
    if (x->shape.size() != 4 || w->shape.size() != 4 || out->shape.size() != 4) return false;
    if (!x->is_contiguous() || !w->is_contiguous() || !out->is_contiguous()) return false;
    if (bias && (bias->shape.size() != 1 || !bias->is_contiguous())) return false;
    const int64_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    const int64_t wi = w->shape[0], wo = w->shape[1], kh = w->shape[2], kw = w->shape[3];
    int64_t oc = 0, oh = 0, ow = 0;
    if (!acl_conv_transpose2d_checked_geometry(
            N, C, H, W, wi, wo, kh, kw,
            sh, sw, ph, pw, oph, opw, dh, dw,
            groups, x->dsize(), oc, oh, ow))
        return false;
    if (out->shape[0] != N || out->shape[1] != oc || out->shape[2] != oh || out->shape[3] != ow)
        return false;
    if (bias && bias->shape[0] != oc) return false;

    AclScratchGuard guard{acl_scratch_acquire()};
    auto& pool = guard.s->descriptors;
    const aclDataType acl_dt = get_dtype(dt);

    const std::vector<int64_t> x_sh{N, C, H, W};
    const std::vector<int64_t> w_sh{wi, wo, kh, kw};
    const std::vector<int64_t> out_sh{N, oc, oh, ow};

    ScopedRecycledTensor x_t{&pool, nullptr};
    ScopedRecycledTensor w_t{&pool, nullptr};
    ScopedRecycledTensor out_t{&pool, nullptr};
    ScopedRecycledTensor b_t{&pool, nullptr};

    if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, true, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, w_sh, w->mem_ptr, w->size, acl_dt, &w_t.tensor, true, nullptr) != ACL_SUCCESS)
        return false;
    if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, true, nullptr) != ACL_SUCCESS)
        return false;
    if (bias) {
        const std::vector<int64_t> b_sh{oc};
        if (AcquireAclTensor(pool, b_sh, bias->mem_ptr, bias->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
    }

    int64_t stride_v[2] = {sh, sw};
    int64_t pad_v[2] = {ph, pw};
    int64_t dil_v[2] = {dh, dw};
    int64_t outpad_v[2] = {oph, opw};
    struct IntArrGuard {
        aclIntArray* a = nullptr;
        ~IntArrGuard() { if (a) aclDestroyIntArray(a); }
    };
    IntArrGuard strides{aclCreateIntArray(stride_v, 2)};
    IntArrGuard pads{aclCreateIntArray(pad_v, 2)};
    IntArrGuard dils{aclCreateIntArray(dil_v, 2)};
    IntArrGuard outpads{aclCreateIntArray(outpad_v, 2)};
    if (!strides.a || !pads.a || !dils.a || !outpads.a) return false;

    acl_check_fp32_cube(cube_math_type, dt, "Conv2d");
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ws_ret = aclnnConvolutionGetWorkspaceSize(
        x_t.tensor, w_t.tensor, bias ? b_t.tensor : nullptr,
        strides.a, pads.a, dils.a, /*transposed=*/true, outpads.a,
        static_cast<int64_t>(groups), out_t.tensor, cube_math_type,
        &ws_size, &executor);
    return launch_acl_checked(ws_ret, ws_size, executor, aclnnConvolution);
}

} // namespace jittor
