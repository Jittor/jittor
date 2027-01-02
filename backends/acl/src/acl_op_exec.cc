// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <exception>
#include <mutex>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "runtime/graph_capture.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/composite/arg_reduce_op.h"
#include "ops/composite/argsort_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/stack_scalars_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/fused_adamw_op.h"
#include "ops/composite/fused_sgd_op.h"
#include "ops/composite/mapped_matmul_op.h"
#include "ops/composite/mapped_concat_op.h"
#include "ops/composite/mapped_packed_matmul_op.h"
#include "ops/composite/mapped_rms_norm_op.h"
#include "ops/composite/mapped_relu_op.h"
#include "ops/composite/mapped_relu_bwd_op.h"
#include "ops/composite/mapped_gelu_op.h"
#include "ops/composite/mapped_gelu_bwd_op.h"
#include "ops/composite/mapped_softmax_op.h"
#include "ops/composite/mapped_softmax_bwd_op.h"
#include "ops/composite/mapped_conv2d_op.h"
#include "ops/composite/mapped_conv2d_bwd_op.h"
#include "ops/composite/mapped_layer_norm_op.h"
#include "ops/composite/mapped_layer_norm_bwd_op.h"
#include "ops/composite/mapped_max_pool2d_op.h"
#include "ops/composite/mapped_max_pool2d_bwd_op.h"
#include "ops/composite/write_back_op.h"
#include "ops/composite/indexed_storage_write_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "runtime/rng_state.h"
#include "runtime/backend_fallback.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "aclops/aclops.h"
#include "aclops/native_indexing_op_acl.h"
#include "aclops/tile_contraction_op_acl.h"
#include "aclops/reindex_op_acl.h"
#include "aclops/scan_op_acl.h"
#include "aclops/segmented_op_acl.h"
#include "acl_fused_ascendc.h"
#include "acl_sequence_planner.h"
namespace jittor
{
    // FP32 cube ops (matmul/bmm/conv) down-convert through aclnn
    // ALLOW_FP32_DOWN_PRECISION only when explicitly enabled. Inference SoCs
    // (Ascend310P) have no FP32 cube path at all, so there KEEP_DTYPE fails;
    // this flag is the opt-in, mirroring torch.npu.matmul.allow_hf32. The
    // storage lives in src/runtime/init.cc: the flags binding generator only
    // scans the core source tree, and a DEFINE here would leave
    // `jt.flags.acl_allow_hf32` unbound.
    DECLARE_FLAG(int, acl_allow_hf32);
    DECLARE_FLAG(int, enable_tuner);

    void free_var_mem(Var *v);

    class AclScalarHostCache
    {
        static constexpr size_t capacity() { return 1 << 20; }
        std::mutex mutex;
        std::unordered_map<std::string, const void *> values;
        void *storage = nullptr;
        size_t storage_size = 0;
        size_t offset = 0;
        // Storage replaced while a recorded graph lived: its copies read
        // from here. Freed with the last graph (acl_live_graphs).
        std::vector<void *> retired;

        void reset()
        {
            if (storage == nullptr)
                return;
            auto ret = aclrtSynchronizeStream(aclstream);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtSynchronizeStream failed: " +
                    acl_error_to_string(ret));
            ret = aclrtFreeHost(storage);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtFreeHost failed: " + acl_error_to_string(ret));
            storage = nullptr;
            storage_size = 0;
            offset = 0;
            values.clear();
        }

    public:
        ~AclScalarHostCache()
        {
            if (storage != nullptr || !retired.empty())
                aclrtSynchronizeStream(aclstream);
            if (storage != nullptr)
                aclrtFreeHost(storage);
            for (auto *block : retired)
                aclrtFreeHost(block);
        }

        void release_retired()
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (retired.empty())
                return;
            auto ret = aclrtSynchronizeStream(aclstream);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtSynchronizeStream failed: " +
                    acl_error_to_string(ret));
            for (auto *block : retired)
            {
                ret = aclrtFreeHost(block);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "aclrtFreeHost failed: " + acl_error_to_string(ret));
            }
            retired.clear();
        }

        const void *get(const void *data, size_t size)
        {
            std::string key(static_cast<const char *>(data), size);
            std::lock_guard<std::mutex> lock(mutex);
            auto iter = values.find(key);
            if (iter != values.end())
                return iter->second;

            size_t aligned_size = (size + 63) / 64 * 64;
            if (storage == nullptr || offset + aligned_size > storage_size)
            {
                if (storage != nullptr && acl_live_graphs() > 0)
                {
                    // Kept, and nothing waited on: the stream may be the
                    // one recording.
                    retired.push_back(storage);
                    storage = nullptr;
                    storage_size = 0;
                    offset = 0;
                    values.clear();
                }
                reset();
                storage_size = std::max(capacity(), aligned_size);
                auto ret = aclrtMallocHost(&storage, storage_size);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "aclrtMallocHost failed: " +
                        acl_error_to_string(ret));
            }
            void *copy = static_cast<char *>(storage) + offset;
            std::memcpy(copy, data, size);
            offset += aligned_size;
            values.emplace(std::move(key), copy);
            return copy;
        }
    };

    static AclScalarHostCache &scalar_host_cache()
    {
        // Async H2D copies may outlive temporary scalar buffers owned by an op.
        // Immortal singleton avoids static-destruction ordering races with Finalizer.
        static AclScalarHostCache *cache = new AclScalarHostCache();
        return *cache;
    }

    const void *persistent_acl_scalar_data(const void *data, size_t size)
    {
        return scalar_host_cache().get(data, size);
    }

    void acl_scalar_cache_release_retired()
    {
        scalar_host_cache().release_retired();
        acl_binary_scalar_pool_release_retired();
    }

    unordered_map<uint32, string> opname_map = {
        // unary op
        {ns_cast, "Cast"},
        {ns_negative, "Neg"},
        {ns_abs, "Abs"},
        {ns_exp, "Exp"},
        {ns_log, "Log"},
        {ns_sqrt, "Sqrt"},
        {ns_ceil, "Ceil"},
        {ns_floor, "Floor"},
        {ns_round, "Round"},
        // m(round_int)
        // m(floor_int)
        // m(ceil_int)
        {ns_sin, "Sin"},
        {ns_cos, "Cos"},
        {ns_tan, "Tan"},
        {ns_asin, "Asin"},
        {ns_acos, "Acos"},
        {ns_atan, "Atan"},
        {ns_sinh, "Sinh"},
        {ns_cosh, "Cosh"},
        {ns_tanh, "Tanh"},
        {ns_asinh, "Asinh"},
        {ns_acosh, "Acosh"},
        {ns_atanh, "Atanh"},
        {ns_sigmoid, "Sigmoid"},
        {ns_erf, "Erf"},
        {ns_erfinv, "Erfinv"},
        {ns_logical_not, "LogicalNot"},
        {ns_bitwise_not, "BitwiseNot"},
        {ns_imag, "Imag"},
        // binary op
        {ns_pow, "Pow"},
        {ns_maximum, "Maximum"},
        {ns_minimum, "Minimum"},
        {ns_add, "Add"},
        {ns_subtract, "Sub"},
        {ns_multiply, "Mul"},
        {ns_divide, "RealDiv"},
        {ns_floor_divide, "FloorDiv"},
        {ns_mod, "Mod"},
        {ns_fmod, "Fmod"},
        {ns_less, "Less"},
        {ns_less_equal, "LessEqual"},
        {ns_greater, "Greater"},
        {ns_greater_equal, "GreaterEqual"},
        {ns_equal, "Equal"},
        {ns_not_equal, "NotEqual"},
        {ns_left_shift, "LeftShift"},
        {ns_right_shift, "RightShift"},
        {ns_logical_and, "LogicalAnd"},
        {ns_logical_or, "LogicalOr"},
        {ns_logical_xor, "LogicalXor"},
        {ns_bitwise_and, "BitwiseAnd"},
        {ns_bitwise_or, "BitwiseOr"},
        {ns_bitwise_xor, "BitwiseXor"},
    };

    class AclCpuFallbackScope
    {
        ExecutionBackendScope execution_scope{BackendId::Cpu};
        HostExecutionScope host_execution;
        Allocator *prev_allocator = nullptr;
        Allocator *prev_temp_allocator = nullptr;
        FusedOp *fused = nullptr;
        FusedOpContext *context = nullptr;
        loop_options_t tuned;
        loop_options_t *options = nullptr;

    public:
        AclCpuFallbackScope(const AclCpuFallbackScope &) = delete;
        AclCpuFallbackScope &operator=(const AclCpuFallbackScope &) = delete;

        explicit AclCpuFallbackScope(Op *op)
        {
            auto &exec = runtime_executor();
            prev_allocator = exec.allocator;
            prev_temp_allocator = exec.temp_allocator;
            exec.allocator = get_allocator(Device{BackendId::Cpu, 0}, false);
            exec.temp_allocator = get_allocator(Device{BackendId::Cpu, 0}, true);
            if (op->name() == string("fused"))
            {
                fused = static_cast<FusedOp *>(op);
                context = fused->context;
                tuned = fused->loop_options_tuned;
                options = fused->loop_options;
            }
        }

        ~AclCpuFallbackScope()
        {
            auto &exec = runtime_executor();
            exec.allocator = prev_allocator;
            exec.temp_allocator = prev_temp_allocator;
            if (fused)
            {
                fused->context = context;
                fused->loop_options_tuned.swap(tuned);
                fused->loop_options = options;
            }
        }
    };

    template<class Execute, class Fallback, class Cleanup>
    static void dispatch_acl_checked(const string &unsupported,
                                     Execute execute, Fallback fallback, Cleanup cleanup)
    {
        if (!unsupported.empty())
        {
            fallback(unsupported);
            return;
        }
        try
        {
            execute();
        }
        catch (...)
        {
            const auto original = std::current_exception();
            try { cleanup(); }
            catch (...) { std::fprintf(stderr, "ACL cleanup failed; preserving execution error\n"); }
            std::rethrow_exception(original);
        }
    }

    template<class Runner, bool UsesRegistry = true>
    class AclExecutionRunner : public Runner
    {
    public:
        using Runner::Runner;
        bool need_input_grad = true;
        bool need_weight_grad = true;
        bool need_bias_grad = true;

        void run()
        {
            auto entry = acl_op_registry().end();
            if (UsesRegistry)
            {
                entry = acl_op_registry().find(this->name);
                INTERNAL_ASSERT(entry != acl_op_registry().end())
                    << "ACL launcher disappeared after preflight:" << this->name;
            }
            try
            {
                this->set_gradient_mask(need_input_grad, need_weight_grad, need_bias_grad);
                this->setupInputDesc();
                this->setupOutputDesc();
                this->executeOp(entry);
                this->cleanupDesc();
            }
            catch (...)
            {
                // setup may have constructed only some descriptors; cleanupDesc
                // assumes complete vectors, so use the actual constructed set.
                aclrtSynchronizeStream(aclstream);
                for (auto *tensor : this->inputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                for (auto *tensor : this->outputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                throw;
            }
        }
    };

    void fallback_cpu(Op *op, const string &reason)
    {
        check_backend_fallback(op->name(), accelerator_backend_id(), BackendId::Cpu, reason);
        USER_CHECK(op->definition().implementations.count(BackendId::Cpu))
            << "No CPU implementation for fallback of" << op->name();
        if (op->name() == string("code"))
            USER_CHECK(!static_cast<CodeOp *>(op)->cpu_src.empty())
                << "No CPU source for unsupported ACL code operator";
        AclCpuFallbackScope restore(op);
        Allocator *host_allocator = runtime_executor().allocator;
        for (auto v : op->inputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, host_allocator);
            }
        }
        for (auto v : op->outputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, host_allocator);
            }
        }
        op->do_run();
    }

    static inline OpId optional_op_id(const char *name) {
        return has_op(name) ? get_op_id(name) : OpId(0);
    }
    static inline bool matches_optional_op(const Op *op, OpId id) {
        return id != 0 && op->is_op(id);
    }
    static inline OpId op_id_ternary() {
        static const OpId id = optional_op_id("ternary");
        return id;
    }
    static inline OpId op_id_fuse_transpose() {
        static const OpId id = optional_op_id("fuse_transpose");
        return id;
    }
    static inline OpId op_id_argsort() {
        static const OpId id = optional_op_id("argsort");
        return id;
    }
    static inline OpId op_id_arg_reduce() {
        static const OpId id = optional_op_id("arg_reduce");
        return id;
    }
    static inline OpId op_id_random() {
        static const OpId id = optional_op_id("random");
        return id;
    }
    static inline OpId op_id_curand_random() {
        static const OpId id = optional_op_id("curand_random");
        return id;
    }
    static inline OpId op_id_reindex() {
        static const OpId id = optional_op_id("reindex");
        return id;
    }
    static inline OpId op_id_reindex_reduce() {
        static const OpId id = optional_op_id("reindex_reduce");
        return id;
    }
    static inline OpId op_id_scan() {
        static const OpId id = optional_op_id("scan");
        return id;
    }
    static inline OpId op_id_segmented() {
        static const OpId id = optional_op_id("segmented");
        return id;
    }

    static const char *binary_acl_cstr(BinaryOp *op)
    {
        if (op->x->dtype() == ns_bool && op->y->dtype() == ns_bool)
        {
            if (op->ns == ns_bitwise_or) return "LogicalOr";
            if (op->ns == ns_bitwise_and) return "LogicalAnd";
            if (op->ns == ns_bitwise_xor) return "LogicalXor";
        }
        if (op->ns == ns_mod || op->ns == ns_fmod)
        {
            auto ok_mod = [](NanoString dt) {
                return dt == ns_int32 || dt == ns_int64 || dt == ns_float16
                    || dt == ns_bfloat16 || dt == ns_float32;
            };
            if (!ok_mod(op->x->dtype()) || !ok_mod(op->y->dtype()) || !ok_mod(op->z->dtype()))
                return nullptr;
        }
        auto found = opname_map.find(op->ns);
        return found == opname_map.end() ? nullptr : found->second.c_str();
    }

    static const char *fused_acl_cstr(Op *op)
    {
        if (op->is_op(op_ids::contiguous())) return "Cast";
        if (op->is_op(op_ids::unary()))
        {
            auto found = opname_map.find(op->ns);
            return found == opname_map.end() ? nullptr : found->second.c_str();
        }
        if (op->is_op(op_ids::binary())) return binary_acl_cstr(static_cast<BinaryOp *>(op));
        if (matches_optional_op(op, op_id_ternary())) return "Select";
        if (op->is_op(op_ids::broadcast_to())) return "Expand";
        if (matches_optional_op(op, op_id_fuse_transpose())) return "Transpose";
        if (op->is_op(op_ids::reduce()))
        {
            if (op->ns == ns_add) return "ReduceSum";
            if (op->ns == ns_mean) return "ReduceMean";
            if (op->ns == ns_maximum) return "ReduceMax";
            if (op->ns == ns_minimum) return "ReduceMin";
            if (op->ns == ns_multiply) return "ReduceProd";
        }
        return nullptr;
    }

    string fused_acl_name(Op *op)
    {
        const char *name = fused_acl_cstr(op);
        return name ? string(name) : string();
    }

    static inline bool acl_has_dtype(NanoString dtype)
    {
        return dtype == ns_bfloat16 || dtype == ns_float32 || dtype == ns_float16
            || dtype == ns_int64 || dtype == ns_int32 || dtype == ns_int8
            || dtype == ns_int16 || dtype == ns_uint8 || dtype == ns_uint16
            || dtype == ns_uint32 || dtype == ns_bool || dtype == ns_complex64;
    }

    static AclOpRegistry::const_iterator find_acl_registry_cstr(const char *name)
    {
        // Avoid constructing a temporary heap string on every check by caching
        // the small fixed set of literal/opname_map pointers to their immutable
        // AclOpRegistry iterators.
        static const auto &reg = acl_op_registry();
        static thread_local std::unordered_map<const char *, AclOpRegistry::const_iterator> cache;
        auto hit = cache.find(name);
        if (hit != cache.end()) return hit->second;
        auto it = reg.find(string(name));
        cache.emplace(name, it);
        return it;
    }

    static string single_acl_unsupported(Op *op, AclOpRegistry::const_iterator *out_entry = nullptr,
                                         const char **out_name = nullptr)
    {
        if (op->is_op(op_ids::array())) return {};
        if (matches_optional_op(op, op_id_reindex())) return acl_reindex_unsupported_reason(op);
        if (matches_optional_op(op, op_id_reindex_reduce())) return acl_reindex_reduce_unsupported_reason(op);
        const char *cname = fused_acl_cstr(op);
        if (!cname)
            return string("unregistered fused operator variant: ") + op->name() + "/" + string(op->ns.to_cstring());
        auto found = find_acl_registry_cstr(cname);
        if (found == acl_op_registry().end())
            return string("unregistered ACL launcher: ") + cname;
        INTERNAL_ASSERT(found->second.launcher()) << "Empty registered ACL launcher:" << cname;
        if (op->is_op(op_ids::unary()) || op->is_op(op_ids::contiguous()))
        {
            if (std::strcmp(cname, "Imag") == 0)
            {
                if (op->input(0)->dtype() != ns_complex64 || op->output(0)->dtype() != ns_float32)
                    return string("Imag only supports complex64 -> float32 on ACL");
            }
            else
            {
                INTERNAL_ASSERT(found->second.supports(std::strcmp(cname, "Cast") == 0
                    ? AclOpFunctions::QueryKind::Cast : AclOpFunctions::QueryKind::Unary))
                    << "Wrong registered unary launcher signature:" << cname;
            }
        }
        if (op->is_op(op_ids::binary()))
            INTERNAL_ASSERT(found->second.supports(
                std::strcmp(cname, "Add") == 0 || std::strcmp(cname, "Sub") == 0
                ? AclOpFunctions::QueryKind::Add : AclOpFunctions::QueryKind::Binary))
                << "Wrong registered binary launcher signature:" << cname;
        for (auto *input : op->inputs())
            if (!acl_has_dtype(input->dtype()))
                return string(cname) + " does not support input dtype " + string(input->dtype().to_cstring());
        for (auto *output : op->outputs())
            if (!acl_has_dtype(output->dtype()))
                return string(cname) + " does not support output dtype " + string(output->dtype().to_cstring());
        if (op->is_op(op_ids::binary())
            && (op->ns == ns_add || op->ns == ns_subtract
                || ((op->ns == ns_multiply || op->ns == ns_divide)
                    && op->input(0)->dtype() != op->input(1)->dtype()))
            && (op->input(0)->dtype() == ns_complex64
                || op->input(1)->dtype() == ns_complex64
                || op->output(0)->dtype() == ns_complex64))
        {
            if (auto reason = acl_complex_binary_error(op->ns, op->input(0), op->input(1), op->output(0)))
                return reason;
        }
        if (op->is_op(op_ids::reduce()) && op->input(0)->dtype() == ns_complex64
            && (op->ns != ns_add || op->output(0)->dtype() != ns_complex64))
            return "ACL complex64 reduction requires Sum";
        if (out_entry) *out_entry = found;
        if (out_name) *out_name = cname;
        return {};
    }

    static string fused_acl_unsupported(const vector<Op *> &ops)
    {
        for (auto *op : ops)
        {
            string reason = single_acl_unsupported(op);
            if (!reason.empty()) return reason;
        }
        return {};
    }

    template<class Runner>
    class AclResolvedRunner : public Runner
    {
    public:
        using Runner::Runner;

        void run_entry(AclOpRegistry::const_iterator entry)
        {
            try
            {
                this->setupInputDesc();
                this->setupOutputDesc();
                this->executeOp(entry);
                this->cleanupDesc();
            }
            catch (...)
            {
                aclrtSynchronizeStream(aclstream);
                for (auto *tensor : this->inputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                for (auto *tensor : this->outputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                throw;
            }
        }
    };

    bool acl_matches_ternary(const Op *op)
    {
        return matches_optional_op(op, op_id_ternary());
    }

    bool acl_matches_fuse_transpose(const Op *op)
    {
        return matches_optional_op(op, op_id_fuse_transpose());
    }

    bool acl_matches_reindex(const Op *op)
    {
        return matches_optional_op(op, op_id_reindex());
    }

    bool acl_matches_reindex_reduce(const Op *op)
    {
        return matches_optional_op(op, op_id_reindex_reduce());
    }

    bool acl_dtype_supported(NanoString dtype)
    {
        return acl_has_dtype(dtype);
    }

    string acl_single_op_unsupported(Op *op)
    {
        return single_acl_unsupported(op);
    }

    string acl_named_launcher_unsupported(
        const char *cname,
        AclOpFunctions::QueryKind expected_kind,
        NanoString in_dtype,
        NanoString out_dtype)
    {
        auto found = find_acl_registry_cstr(cname);
        if (found == acl_op_registry().end())
            return string("unregistered ACL launcher: ") + cname;
        INTERNAL_ASSERT(found->second.launcher()) << "Empty registered ACL launcher:" << cname;
        INTERNAL_ASSERT(found->second.supports(expected_kind))
            << "Wrong registered ACL launcher signature:" << cname;
        if (!acl_has_dtype(in_dtype))
            return string(cname) + " does not support input dtype " + string(in_dtype.to_cstring());
        if (!acl_has_dtype(out_dtype))
            return string(cname) + " does not support output dtype " + string(out_dtype.to_cstring());
        return {};
    }

    void dispatch_acl_sequence_checked(
        Op *op,
        const string &unsupported_reason,
        const std::function<void()> &execute,
        const std::function<void()> &cleanup)
    {
        dispatch_acl_checked(unsupported_reason,
            execute,
            [&](const string &reason) { fallback_cpu(op, reason); },
            cleanup);
    }

    void exec_fused_acl(Op *op)
    {
        auto *fused = static_cast<FusedOp *>(op);
        // One generated AscendC kernel for the whole group when it is a
        // float32 elementwise chain this backend can reproduce exactly;
        // otherwise the per-node launcher sequence below, unchanged.
        if (exec_fused_ascendc(fused)) return;
        exec_acl_sequence(op, fused->ops);
    }

    static void exec_single_acl(Op *op)
    {
        AclOpRegistry::const_iterator entry = acl_op_registry().end();
        const char *acl_name = nullptr;
        const string unsupported = single_acl_unsupported(op, &entry, &acl_name);
        dispatch_acl_checked(unsupported, [&]
        {
            for (auto *in : op->inputs())
            {
                ASSERT(in->mem_ptr)
                    << "current operator input is not allocated:"
                    << op->name() << in;
            }
            for (auto *out : op->outputs())
            {
                if (!out->mem_ptr)
                    INTERNAL_ASSERT(out->alloc(runtime_executor().allocator))
                        << "ACL output allocation returned no storage";
            }
            if (op->is_op(op_ids::binary()))
            {
                auto *bop = static_cast<BinaryOp *>(op);
                AclResolvedRunner<BinaryOpRunner> runner;
                runner.add(bop->x, true);
                runner.add(bop->y, true);
                runner.add(bop->z, false);
                runner.name = acl_name;
                runner.jt_name = bop->name();
                runner.run_entry(entry);
            }
            else if (op->is_op(op_ids::unary()))
            {
                auto *uop = static_cast<UnaryOp *>(op);
                AclResolvedRunner<UnaryOpRunner> runner;
                runner.add(uop->x, true);
                runner.add(uop->y, false);
                runner.name = acl_name;
                runner.jt_name = uop->name();
                runner.run_entry(entry);
            }
            else if (op->is_op(op_ids::contiguous()))
            {
                AclResolvedRunner<UnaryOpRunner> runner;
                runner.add(op->inputs().front(), true);
                runner.add(op->outputs().front(), false);
                runner.name = "Cast";
                runner.jt_name = op->name();
                runner.run_entry(entry);
            }
            else if (op->is_op(op_ids::reduce()))
            {
                auto *rop = static_cast<ReduceOp *>(op);
                AclResolvedRunner<ReduceOpRunner> runner;
                runner.name = acl_name;
                if (rop->ns == ns_add) runner.op_idx = 9;
                else if (rop->ns == ns_multiply) runner.op_idx = 13;
                else if (rop->ns == ns_maximum) runner.op_idx = 11;
                else if (rop->ns == ns_minimum) runner.op_idx = 12;
                else if (rop->ns == ns_mean) runner.op_idx = 10;
                else LOGf << "op " << rop->ns << " not supported";
                runner.add(rop->x, true);
                auto *attr = new ReduceAttr();
                for (int i = 0; i < rop->x->shape.size(); i++)
                    if (rop->reduce_mask & (1 << i))
                        attr->axes.push_back(i);
                attr->keepdims = (rop->x->shape.size() == rop->y->shape.size());
                runner.op_attr.reset(attr);
                runner.add(rop->y, false);
                runner.run_entry(entry);
            }
            else if (op->is_op(op_ids::broadcast_to()))
            {
                auto *bop = static_cast<BroadcastToOp *>(op);
                AclResolvedRunner<ExpandOpRunner> runner;
                runner.name = acl_name;
                runner.jt_name = "expand";
                NanoVector xshape;
                NanoVector zshape = bop->z->shape;
                for (int i = 0; i < zshape.size(); i++)
                    xshape.push_back((bop->bcast_mask & (1 << i)) ? 1 : zshape[i]);
                runner.setInputShapeOverride(xshape, bop->bcast_mask, bop->keepdims_mask);
                runner.add(bop->x, true);
                runner.add(bop->z, false);
                if (!bop->z->num) return;
                if (bop->x->dtype() == ns_complex64 && bop->x->num == 1
                    && bop->z->is_contiguous() && !bop->x->is_finished()) {
                    auto *producer = bop->x->input();
                    if (producer && producer->is_op(op_ids::array())) {
                        auto *literal = static_cast<ArrayOp *>(producer);
                        if (literal->host_value_known())
                            runner.setHostPayload(literal->ptr<void>());
                    }
                }
                runner.run_entry(entry);
            }
            else if (matches_optional_op(op, op_id_ternary()))
            {
                auto *top = static_cast<TernaryOp *>(op);
                AclResolvedRunner<TernaryOpRunner> runner;
                runner.name = acl_name;
                runner.add(top->cond, true);
                runner.add(top->x, true);
                runner.add(top->y, true);
                runner.add(top->z, false);
                runner.run_entry(entry);
            }
            else if (matches_optional_op(op, op_id_fuse_transpose()))
            {
                auto *top = static_cast<TransposeOp *>(op);
                AclResolvedRunner<TransposeOpRunner> runner;
                runner.name = acl_name;
                runner.add(top->x, true);
                runner.add(top->y, false);
                runner.jt_name = "transpose";
                auto *attr = new ReduceAttr();
                for (int i = 0; i < top->axes.size(); i++)
                    attr->axes.push_back(top->axes[i]);
                runner.op_attr.reset(attr);
                runner.run_entry(entry);
            }
            else if (op->is_op(op_ids::array()))
            {
                auto *aop = static_cast<ArrayOp *>(op);
                const void *source = aop->ptr<void>();
                if (aop->output->num == 1)
                    source = persistent_acl_scalar_data(source, aop->output->size);
                auto ret = aclrtMemcpyAsync(
                    aop->output->mem_ptr, aop->output->size,
                    source, aop->output->size,
                    ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "aclrtMemcpyAsync failed: " + acl_error_to_string(ret));
            }
            else
            {
                LOGf << "op " << op->name() << " not supported";
            }
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            auto status = aclrtSynchronizeStream(aclstream);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL failure cleanup drain returned %d\n", int(status));
        });
    }

    static void exec_acl_random(Op *op)
    {
        auto _op = (RandomOp *)op;
        auto out = op->output(0);
        if (_op->gen) {
            USER_CHECK(_op->from_acl_generator && _op->gen->backend == BackendId::Acl
                       && out->device_id == _op->gen->device_id
                       && _op->type == ns_uniform && out->dtype() == ns_float32
                       && out->numel() == _op->acl_span)
                << "Invalid private ACL random reservation or output";
            exec_acl_private_uniform(out, _op->acl_seed, _op->acl_offset, _op->acl_span);
            return;
        }
        AclExecutionRunner<RandomOpRunner> runner(
            _op->type == ns_uniform ? "RandomUniform" : "RandomNormal");
        const auto rng = reserve_acl_random(out->device_id, out->numel());
        RandomAttr *attr = new RandomAttr();
        attr->seed = rng.seed;
        attr->offset = rng.offset;
        runner.jt_name = "random";
        runner.op_attr.reset(attr);

        runner.add(out, false);
        runner.run();
    }

    static void exec_acl_stack_scalars(Op *op)
    {
        auto *stack = static_cast<StackScalarsOp *>(op);
        auto *y = stack->y;
        const size_t bytes = y->dsize();
        USER_CHECK(bytes && y->num > 0 && size_t(y->num) == stack->xs.size()
                   && stack->xs.size() <= size_t(INT64_MAX) / bytes
                   && y->size == int64_t(stack->xs.size() * bytes)
                   && y->mem_ptr && y->is_contiguous()
                   && y->storage_capacity_bytes >= y->size
                   && y->storage_offset_bytes <= size_t(y->storage_capacity_bytes - y->size))
            << "Invalid ACL stack_scalars destination";
        for (auto *x : stack->xs) {
            USER_CHECK(x && x->mem_ptr && x->num == 1 && x->dtype() == y->dtype()
                       && x->size == int64_t(bytes) && x->storage_span_bytes() == x->size
                       && (!x->allocator || !x->allocator->is_cuda() || x->device_id == y->device_id))
                << "Invalid ACL stack_scalars input";
        }
        char *dst = static_cast<char *>(y->mem_ptr);
        for (auto *x : stack->xs) {
            const bool device = x->allocator && x->allocator->is_cuda();
            const void *src = device ? x->mem_ptr : persistent_acl_scalar_data(x->mem_ptr, bytes);
            auto status = aclrtMemcpyAsync(dst, bytes, src, bytes,
                device ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
            USER_CHECK(status == ACL_SUCCESS) << "ACL stack_scalars copy failed" << acl_error_to_string(status);
            dst += bytes;
        }
        if (runtime_device_state().sync_run) {
            auto status = aclrtSynchronizeStream(aclstream);
            USER_CHECK(status == ACL_SUCCESS) << "ACL stack_scalars sync failed" << acl_error_to_string(status);
        }
    }

    static unordered_map<string, std::function<void(Op *)>> acl_ops = {
        {"stack_scalars", exec_acl_stack_scalars},
        {"getitem", exec_native_acl_getitem},
        {"tile_contraction", exec_acl_tile_contraction},
        {"reindex", exec_acl_reindex},
        {"reindex_reduce", exec_acl_reindex_reduce},
        {"scan", exec_acl_scan},
        {"segmented", exec_acl_segmented},
        {"setitem", [](Op *op)
         {
             exec_native_acl_setitem(op);
         }},
        // jittor's own transpose op is one aclnnPermute -- exactly what the ACL
        // CodeOp override used to build, but through jt.code: several us of
        // python plus a 26-entry string->double attribute map per node, against
        // ~1 us here. TransposeOpRunner reads both extra fields of ReduceAttr,
        // so both are set even though a permute uses neither.
        {"transpose", [](Op *op)
         {
             auto *_op = (TransposeOp *)op;
             AclExecutionRunner<TransposeOpRunner> runner;
             ReduceAttr *attr = new ReduceAttr();
             attr->axes.reserve(_op->axes.size());
             for (int i = 0; i < _op->axes.size(); ++i)
                 attr->axes.push_back(_op->axes[i]);
             attr->prod_dim = 0;
             attr->keepdims = false;
             runner.jt_name = "transpose";
             runner.op_attr.reset(attr);
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"fused_adamw", [](Op *op)
         {
             auto _op = (FusedAdamwOp *)op;
             if (acl_try_fused_adamw_op(op))
                 return;
             AclExecutionRunner<AdamWListOpRunner, false> runner;
             AdamWAttr *attr = new AdamWAttr();
             attr->tensorCount = _op->parameters.size();
             attr->lr = _op->lr;
             attr->beta1 = _op->beta1;
             attr->beta2 = _op->beta2;
             attr->weightDecay = _op->weight_decay;
             attr->eps = _op->eps;
             runner.jt_name = "fused_adamw";
             runner.op_attr.reset(attr);
             for (auto value : _op->parameters) runner.add(value, true);
             for (auto value : _op->moments) runner.add(value, true);
             for (auto value : _op->variances) runner.add(value, true);
             for (auto value : _op->gradients) runner.add(value, true);
             runner.add(_op->step, true);
             for (auto value : _op->new_parameters) runner.add(value, false);
             for (auto value : _op->new_moments) runner.add(value, false);
             for (auto value : _op->new_variances) runner.add(value, false);
             runner.run();
         }},
        {"fused_sgd", [](Op *op)
         {
             auto _op = (FusedSgdOp *)op;
             AclExecutionRunner<FusedSgdOpRunner, false> runner;
             FusedSgdAttr *attr = new FusedSgdAttr();
             attr->tensorCount = _op->parameters.size();
             attr->lr = _op->lr;
             attr->momentum = _op->momentum;
             attr->weightDecay = _op->weight_decay;
             attr->dampening = _op->dampening;
             attr->nesterov = _op->nesterov;
             attr->maximize = _op->maximize;
             // jittor-core-gaps.md §3.3: the velocity buffer is zero-
             // initialized at optimizer construction and only holds real
             // running momentum from its SECOND touch onward -- the caller
             // (fused_sgd_acl, from SGD.step()'s per-group step counter)
             // says whether this call is the first, and the kernel below
             // must seed from the raw gradient then, not fold a dampened
             // recurrence into the zero buffer.
             attr->isFirstStep = _op->first_step;
             runner.jt_name = "fused_sgd";
             runner.op_attr.reset(attr);
             for (auto value : _op->parameters) runner.add(value, true);
             for (auto value : _op->velocities) runner.add(value, true);
             for (auto value : _op->gradients) runner.add(value, true);
             for (auto value : _op->new_parameters) runner.add(value, false);
             for (auto value : _op->new_velocities) runner.add(value, false);
             runner.run();
         }},
        {"mapped_matmul", [](Op *op)
         {
             auto *_op = (MappedMatmulOp *)op;
             // aclnn's cubeMathType: 0 = KEEP_DTYPE (true float32), 1 =
             // ALLOW_FP32_DOWN_PRECISION (HF32), the arithmetic torch_npu uses
             // by default and what `jt.acl_allow_hf32` selects.
             const int cube_math_type = _op->allow_reduced_precision ? 1 : 0;
             // aclnnMatmul takes the plain matrices; aclnnBatchMatMul takes a
             // rank-3 stack, and BatchMatMulOpRunner folds any further leading
             // axes into its descriptor, so attention's rank-4 operands arrive
             // here as one node and leave as one launch. Both runners call
             // their aclnn entry point directly and never read the registry
             // iterator, hence UsesRegistry=false.
             if (!_op->c->num) return;
             if (!_op->bias.empty())
             {
                 const int64_t k_dim = _op->trans_a ? _op->a->shape[0] : _op->a->shape[1];
                 if (k_dim == 0)
                 {
                     // Empty contraction (M x 0) @ (0 x N) + bias == broadcast(bias, [M, N]).
                     AclExecutionRunner<ExpandOpRunner> runner;
                     runner.name = "Expand";
                     runner.jt_name = "expand";
                     NanoVector xshape;
                     xshape.push_back(1);
                     xshape.push_back(_op->c->shape[1]);
                     runner.setInputShapeOverride(xshape, 1u, 0u);
                     runner.add(_op->bias[0], true);
                     runner.add(_op->c, false);
                     runner.run();
                     return;
                 }
                 AclExecutionRunner<AddmmOpRunner, false> runner;
                 runner.jt_name = "addmm";
                 runner.cube_math_type = cube_math_type;
                 runner.trans_a = _op->trans_a;
                 runner.trans_b = _op->trans_b;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->bias[0], true);
                 runner.add(_op->c, false);
                 runner.run();
             }
             else if (_op->a->shape.size() == 2
                      || (_op->a->shape.size() > 3
                          && (!_op->a->is_contiguous() || !_op->b->is_contiguous())))
             {
                 AclExecutionRunner<MatMulOpRunner, false> runner;
                 runner.jt_name = _op->trans_b ? "matmul_trans_1"
                     : _op->trans_a ? "matmul_trans_0" : "matmul";
                 runner.cube_math_type = cube_math_type;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->c, false);
                 runner.run();
             }
             else
             {
                 AclExecutionRunner<BatchMatMulOpRunner, false> runner;
                 runner.jt_name = _op->trans_b ? "bmm_trans_1"
                     : _op->trans_a ? "bmm_trans_0" : "bmm";
                 runner.cube_math_type = cube_math_type;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->c, false);
                 runner.run();
             }
         }},
        {"mapped_rms_norm", [](Op *op)
         {
             auto *_op = static_cast<MappedRmsNormOp *>(op);
             AclExecutionRunner<RmsNormOpRunner, false> runner;
             runner.jt_name = "rmsnorm";
             auto attr = std::unique_ptr<RmsNormAttr>(new RmsNormAttr());
             // Preserve the existing CodeOp bridge's float epsilon rounding.
             attr->eps = _op->eps;
             runner.op_attr = std::move(attr);
             runner.add(_op->x, true);
             runner.add(_op->weight, true);
             runner.add(_op->y, false);
             auto *scratch = _op->rstd_scratch.ptr;
             scratch->device_id = _op->y->device_id;
             scratch->placement = _op->y->placement;
             // The op owns this allocation for its whole lifetime, including
             // device-graph replay. It must not come from a per-launch pool.
             INTERNAL_ASSERT(scratch->alloc(runtime_executor().allocator))
                 << "Unable to allocate RMSNorm auxiliary scratch";
             runner.add(scratch, false);
             runner.run();
         }},
        {"mapped_relu", [](Op *op)
         {
             auto *_op = static_cast<MappedReluOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<UnaryOpRunner> runner;
             runner.name = "ReLU";
             runner.jt_name = "relu";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"mapped_relu_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedReluBwdOp *>(op);
             if (!_op->dx->num) return;
             AclExecutionRunner<LeakyReLUBackwardOpRunner, false> runner;
             auto *attr = new LeakyReluAttr();
             attr->negativeSlope = 0.0f;
             attr->selfIsResult = false;
             runner.op_attr.reset(attr);
             runner.jt_name = "relubackward";
             runner.add(_op->dout, true);
             runner.add(_op->x, true);
             runner.add(_op->dx, false);
             runner.run();
         }},
        {"mapped_gelu", [](Op *op)
         {
             auto *_op = static_cast<MappedGeluOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<GeluOpRunner, false> runner;
             auto *attr = new GeluAttr();
             attr->approximate = _op->tanh_approx ? 1 : 0;
             runner.op_attr.reset(attr);
             runner.jt_name = "gelu";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"mapped_gelu_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedGeluBwdOp *>(op);
             if (!_op->dx->num) return;
             AclExecutionRunner<GeluBackwardOpRunner, false> runner;
             auto *attr = new GeluAttr();
             attr->approximate = _op->tanh_approx ? 1 : 0;
             runner.op_attr.reset(attr);
             runner.jt_name = "gelubackward";
             runner.add(_op->dout, true);
             runner.add(_op->x, true);
             runner.add(_op->dx, false);
             runner.run();
         }},
        {"mapped_softmax", [](Op *op)
         {
             auto *_op = static_cast<MappedSoftmaxOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<SoftmaxOpRunner, false> runner;
             auto *attr = new SoftmaxAttr();
             attr->dim = _op->dim;
             runner.op_attr.reset(attr);
             runner.jt_name = "softmax";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"mapped_softmax_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedSoftmaxBwdOp *>(op);
             if (!_op->dx->num) return;
             AclExecutionRunner<SoftmaxBackwardOpRunner, false> runner;
             auto *attr = new SoftmaxAttr();
             attr->dim = _op->dim;
             runner.op_attr.reset(attr);
             runner.jt_name = "softmaxbackward";
             runner.add(_op->dout, true);
             runner.add(_op->y, true);
             runner.add(_op->dx, false);
             runner.run();
         }},
        {"mapped_conv2d", [](Op *op)
         {
             auto *_op = static_cast<MappedConv2dOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<Conv2dOpRunner, false> runner;
             auto *attr = new ConvAttr();
             const size_t spatial = _op->stride.size();
             attr->convStrides.resize(spatial);
             attr->convPads.resize(spatial);
             attr->convDilations.resize(spatial);
             attr->convOutPads.assign(spatial, 0);
             for (size_t i = 0; i < spatial; ++i)
             {
                 attr->convStrides[i] = _op->stride[i];
                 attr->convPads[i] = _op->padding[i];
                 attr->convDilations[i] = _op->dilation[i];
             }
             attr->group = _op->groups;
             attr->is_transposed = false;
             runner.cube_math_type = _op->allow_reduced_precision ? 1 : 0;
             runner.jt_name = "conv2d";
             runner.op_attr.reset(attr);
             runner.add(_op->x, true);
             runner.add(_op->weight, true);
             if (!_op->bias.empty())
                 runner.add(_op->bias[0], true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"mapped_conv2d_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedConv2dBwdOp *>(op);
             auto zero_var = [](Var *v, const char *ctx)
             {
                 if (!v || !v->mem_ptr || v->size <= 0)
                     return;
                 auto ret = aclrtMemsetAsync(v->mem_ptr, v->size, 0, v->size, aclstream);
                 if (ret != ACL_SUCCESS)
                     throw std::runtime_error(
                         std::string(ctx) + ": aclrtMemsetAsync failed: " + acl_error_to_string(ret));
             };
             if (!_op->dout->num || !_op->x->num)
             {
                 if (_op->need_input_grad)
                     zero_var(_op->dx, "mapped_conv2d_bwd(dx)");
                 if (_op->need_weight_grad)
                     zero_var(_op->dw, "mapped_conv2d_bwd(dw)");
                 if (_op->need_bias_grad)
                     zero_var(_op->db, "mapped_conv2d_bwd(db)");
                 return;
             }
             AclExecutionRunner<Conv2dBackwardOpRunner, false> runner;
             auto *attr = new ConvAttr();
             const size_t spatial = _op->stride.size();
             attr->convStrides.resize(spatial);
             attr->convPads.resize(spatial);
             attr->convDilations.resize(spatial);
             attr->convOutPads.assign(spatial, 0);
             for (size_t i = 0; i < spatial; ++i)
             {
                 attr->convStrides[i] = _op->stride[i];
                 attr->convPads[i] = _op->padding[i];
                 attr->convDilations[i] = _op->dilation[i];
             }
             attr->group = _op->groups;
             attr->is_transposed = false;
             runner.cube_math_type = _op->allow_reduced_precision ? 1 : 0;
             runner.need_input_grad = _op->need_input_grad;
             runner.need_weight_grad = _op->need_weight_grad;
             runner.need_bias_grad = _op->need_bias_grad;
             runner.jt_name = "conv2dbackward";
             runner.op_attr.reset(attr);
             runner.add(_op->dout, true);
             runner.add(_op->x, true);
             runner.add(_op->weight, true);
             if (!_op->bias.empty())
                 runner.add(_op->bias[0], true);
             runner.add(_op->dx, false);
             runner.add(_op->dw, false);
             if (_op->db)
                 runner.add(_op->db, false);
             runner.run();
         }},
        {"mapped_layer_norm", [](Op *op)
         {
             auto *_op = static_cast<MappedLayerNormOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<LayerNormOpRunner, false> runner;
             auto *attr = new LayerNormAttr();
             attr->eps = _op->eps;
             attr->size = static_cast<int>(_op->normalized_shape.size());
             attr->normalizedShape.resize(attr->size);
             for (int i = 0; i < attr->size; ++i)
                 attr->normalizedShape[i] = _op->normalized_shape[i];
             runner.jt_name = "layernorm";
             runner.op_attr.reset(attr);
             runner.add(_op->x, true);
             runner.add(_op->weight, true);
             runner.add(_op->bias, true);
             runner.add(_op->y, false);
             if (_op->mean && _op->rstd)
             {
                 runner.add(_op->mean, false);
                 runner.add(_op->rstd, false);
             }
             runner.run();
         }},
        {"mapped_layer_norm_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedLayerNormBwdOp *>(op);
             if (!_op->dx->num)
             {
                 if (_op->dweight && _op->dweight->size > 0)
                 {
                     auto ret = aclrtMemsetAsync(_op->dweight->mem_ptr, _op->dweight->size, 0, _op->dweight->size, aclstream);
                     if (ret != ACL_SUCCESS)
                         throw std::runtime_error(
                             "mapped_layer_norm_bwd(dweight): aclrtMemsetAsync failed: " + acl_error_to_string(ret));
                 }
                 if (_op->dbias && _op->dbias->size > 0)
                 {
                     auto ret = aclrtMemsetAsync(_op->dbias->mem_ptr, _op->dbias->size, 0, _op->dbias->size, aclstream);
                     if (ret != ACL_SUCCESS)
                         throw std::runtime_error(
                             "mapped_layer_norm_bwd(dbias): aclrtMemsetAsync failed: " + acl_error_to_string(ret));
                 }
                 return;
             }
             Var *dsum_v = _op->dsum.empty() ? nullptr : _op->dsum[0];
             {
                 AclExecutionRunner<LayerNormBackwardOpRunner, false> runner;
                 auto *attr = new LayerNormAttr();
                 attr->eps = _op->eps;
                 attr->size = static_cast<int>(_op->normalized_shape.size());
                 attr->normalizedShape.resize(attr->size);
                 for (int i = 0; i < attr->size; ++i)
                     attr->normalizedShape[i] = _op->normalized_shape[i];
                 runner.jt_name = "layernormbackward";
                 runner.op_attr.reset(attr);
                 runner.add(_op->dout, true);
                 runner.add(_op->x, true);
                 runner.add(_op->mean, true);
                 runner.add(_op->rstd, true);
                 runner.add(_op->weight, true);
                 runner.add(_op->bias, true);
                 runner.add(_op->dx, false);
                 runner.add(_op->dweight, false);
                 runner.add(_op->dbias, false);
                 runner.run();
             }
             if (dsum_v)
             {
                 AclExecutionRunner<BinaryOpRunner> add_runner;
                 add_runner.name = "Add";
                 add_runner.jt_name = "binary";
                 add_runner.add(_op->dx, true);
                 add_runner.add(dsum_v, true);
                 add_runner.add(_op->dx, false);
                 add_runner.run();
             }
         }},
        {"mapped_max_pool2d", [](Op *op)
         {
             auto *_op = static_cast<MappedMaxPool2dOp *>(op);
             if (!_op->y->num) return;
             const int64_t ks[2] = {_op->kernel_size[0], _op->kernel_size[1]};
             const int64_t st[2] = {_op->stride[0], _op->stride[1]};
             const int64_t pd[2] = {_op->padding[0], _op->padding[1]};
             const int64_t dl[2] = {_op->dilation[0], _op->dilation[1]};
             AclExecutionRunner<MaxpoolOpRunner, false> runner;
             auto *attr = new PoolAttr();
             attr->kernel_size = {ks[0], ks[1]};
             attr->poolStrides = {st[0], st[1]};
             attr->poolPads = {pd[0], pd[1]};
             attr->poolDilations = {dl[0], dl[1]};
             attr->poolCeil = _op->ceil_mode;
             runner.jt_name = "mapped_max_pool2d";
             runner.op_attr.reset(attr);
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             if (_op->indices)
                 runner.add(_op->indices, false);
             runner.run();
         }},
        {"mapped_max_pool2d_bwd", [](Op *op)
         {
             auto *_op = static_cast<MappedMaxPool2dBwdOp *>(op);
             if (!_op->dx->num) return;
             if (!_op->dout->num)
             {
                 if (_op->dx->size > 0)
                 {
                     auto ret = aclrtMemsetAsync(
                         _op->dx->mem_ptr, _op->dx->size, 0, _op->dx->size, aclstream);
                     if (ret != ACL_SUCCESS)
                         throw std::runtime_error(
                             "mapped_max_pool2d_bwd(dx): aclrtMemsetAsync failed: "
                             + acl_error_to_string(ret));
                 }
                 return;
             }
             const int64_t ks[2] = {_op->kernel_size[0], _op->kernel_size[1]};
             const int64_t st[2] = {_op->stride[0], _op->stride[1]};
             const int64_t pd[2] = {_op->padding[0], _op->padding[1]};
             const int64_t dl[2] = {_op->dilation[0], _op->dilation[1]};
             AclExecutionRunner<MaxpoolBackwardOpRunner, false> runner;
             auto *attr = new PoolAttr();
             attr->kernel_size = {ks[0], ks[1]};
             attr->poolStrides = {st[0], st[1]};
             attr->poolPads = {pd[0], pd[1]};
             attr->poolDilations = {dl[0], dl[1]};
             attr->poolCeil = _op->ceil_mode;
             runner.jt_name = "mapped_max_pool2d_bwd";
             runner.op_attr.reset(attr);
             runner.add(_op->dout, true);
             runner.add(_op->x, true);
             runner.add(_op->indices, true);
             runner.add(_op->dx, false);
             runner.run();
         }},
        {"mapped_packed_matmul", [](Op *op)
         {
             auto *_op = static_cast<MappedPackedMatmulOp *>(op);
             // Empty leading dimensions still have a valid ND output shape,
             // but CANN need not construct or launch a zero-row matrix product.
             if (!_op->c->num) return;
             AclExecutionRunner<PackedMatMulOpRunner, false> runner;
             runner.jt_name = "mapped_packed_matmul";
             runner.add(_op->a, true);
             runner.add(_op->b, true);
             runner.add(_op->c, false);
             runner.run();
         }},
        {"mapped_concat", [](Op *op)
         {
             auto *_op = static_cast<MappedConcatOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<ConcatOpRunner, false> runner;
             auto *attr = new ConcatAttr();
             attr->dim = _op->dim;
             attr->tensorNum = 0;
             runner.jt_name = "mapped_concat";
             runner.op_attr.reset(attr);
             // Empty extents contribute no elements. Omitting them also keeps
             // the vendor descriptor list valid when only one input is nonempty.
             for (auto *value : _op->tensors) {
                 if (!value->num) continue;
                 runner.add(value, true);
                 ++attr->tensorNum;
             }
             runner.add(_op->y, false);
             runner.run();
         }},
        {"argsort", [](Op *op)
         {
             // CANN Sort writes (values, indices); ArgsortOp holds the
             // indices in y and the sorted values in y_key.
             auto *_op = static_cast<ArgsortOp *>(op);
             AclExecutionRunner<SortOpRunner, false> runner(false, _op->dim, _op->descending);
             runner.jt_name = "argsort";
             runner.add(_op->x, true);
             runner.add(_op->y_key, false);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"arg_reduce", [](Op *op)
         {
             auto _op = (ArgReduceOp *)op;
             AclExecutionRunner<ArgReduceOpRunner, false> runner(
                 _op->op == ns_maximum, _op->dim, _op->keepdims);
             runner.jt_name = "arg_reduce";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.add(_op->y_key, false);
             runner.run();
         }},
        {"curand_random", exec_acl_random},
        // `curand_random` is the accelerator capability op the CUDA-family
        // backends publish. ACL has no separate capability op, so the core
        // `random` op reaches the same launcher under its own name.
        {"random", exec_acl_random},
        {"write_back", [](Op *op)
         {
             // Each entry is a plain device-to-device copy: `values[i]` into
             // the storage `written[i]` shares with `targets[i]` (set up in
             // WriteBackOp::infer_shape, backend-agnostic). CUDA batches all
             // entries into one fused kernel; ACL has no such primitive, so
             // each entry is its own aclrtMemcpyAsync on the current ACL
             // stream -- ordered with the rest of a captured step the same
             // way every other op here is. dtype/shape were already
             // USER_CHECKed at construction.
             auto *_op = (WriteBackOp *)op;
             for (uint i = 0; i < _op->targets.size(); ++i)
             {
                 const int64 bytes = _op->targets[i]->size;
                 if (!bytes || _op->written[i]->mem_ptr == _op->values[i]->mem_ptr)
                     continue;
                 auto ret = aclrtMemcpyAsync(
                     _op->written[i]->mem_ptr, bytes,
                     _op->values[i]->mem_ptr, bytes,
                     ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                 if (ret != ACL_SUCCESS)
                     throw std::runtime_error(
                         "aclrtMemcpyAsync failed: " +
                         acl_error_to_string(ret));
             }
         }},
        {"indexed_storage_write", [](Op *op)
         {
             auto *_op = static_cast<IndexedStorageWriteOp *>(op);
             if (!_op->values->num || _op->indices.empty() || !_op->indices[0]->num)
                 return;
             CHECK(_op->indices.size() == 1 && _op->axes.size() == 1)
                 << "ACL indexed_storage_write supports single-axis writes only";
             AclExecutionRunner<IndexCopyOpRunner, false> runner;
             auto *attr = new GatherAttr();
             runner.op_attr.reset(attr);
             attr->dim = _op->axes[0];
             runner.jt_name = "indexed_storage_write";
             runner.add(_op->x, true);
             runner.add(_op->indices[0], true);
             runner.add(_op->values, true);
             runner.add(_op->out, false);
             runner.run();
         }},
    };

    static const std::function<void(Op *)> *lookup_mapped_acl_fn(Op *op)
    {
        static constexpr size_t kCacheSlots = 256;
        static std::atomic<const std::function<void(Op *)> *> fn_cache[kCacheSlots];
        static std::atomic<uint8_t> fn_state[kCacheSlots]; // 0=unknown, 1=hit, 2=miss
        const OpId id = op->type_id();
        if (id < kCacheSlots)
        {
            const uint8_t st = fn_state[id].load(std::memory_order_acquire);
            if (st == 1) return fn_cache[id].load(std::memory_order_relaxed);
            if (st == 2) return nullptr;
        }
        auto iter = acl_ops.find(op->name());
        const std::function<void(Op *)> *fn = (iter == acl_ops.end()) ? nullptr : &iter->second;
        if (id < kCacheSlots)
        {
            fn_cache[id].store(fn, std::memory_order_relaxed);
            fn_state[id].store(fn ? 1 : 2, std::memory_order_release);
        }
        return fn;
    }

    static string mapped_acl_unsupported(Op *op, bool throw_invalid_variant,
                                         const std::function<void(Op *)> **out_fn = nullptr)
    {
        const auto *fn = lookup_mapped_acl_fn(op);
        if (!fn)
            return string("no registered ACL implementation for ") + op->name();
        INTERNAL_ASSERT(*fn) << "Empty ACL implementation for" << op->name();
        if (out_fn) *out_fn = fn;
        string unsupported;
        for (auto *input : op->inputs())
            if (!acl_has_dtype(input->dtype()))
                unsupported = string(op->name()) + " does not support input dtype " + string(input->dtype().to_cstring());
        for (auto *output : op->outputs())
            if (!acl_has_dtype(output->dtype()))
                unsupported = string(op->name()) + " does not support output dtype " + string(output->dtype().to_cstring());
        if (unsupported.empty() && op->is_op(op_ids::getitem()))
            unsupported = acl_getitem_unsupported_reason(op, /*check_storage=*/throw_invalid_variant);
        else if (unsupported.empty() && op->is_op(op_ids::setitem()))
            unsupported = acl_setitem_unsupported_reason(op, /*check_storage=*/throw_invalid_variant);
        else if (unsupported.empty() && matches_optional_op(op, op_id_reindex()))
            unsupported = acl_reindex_unsupported_reason(op);
        else if (unsupported.empty() && matches_optional_op(op, op_id_reindex_reduce()))
            unsupported = acl_reindex_reduce_unsupported_reason(op);
        else if (unsupported.empty() && matches_optional_op(op, op_id_scan()))
            unsupported = acl_scan_unsupported_reason(op);
        else if (unsupported.empty() && matches_optional_op(op, op_id_segmented()))
            unsupported = acl_segmented_unsupported_reason(op);
        else if (matches_optional_op(op, op_id_argsort()))
        {
            auto *sort = static_cast<ArgsortOp *>(op);
            const auto dtype = sort->x->dtype();
            if (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32 &&
                dtype != ns_int8 && dtype != ns_int16 &&
                dtype != ns_int32 && dtype != ns_int64 && dtype != ns_uint8)
                unsupported = "argsort requires a CANN Sort input dtype";
            if (sort->y->dtype() != ns_int64)
                unsupported = "argsort ACL indices must be int64 before output cast";
        }
        else if (matches_optional_op(op, op_id_arg_reduce()))
        {
            auto *reduce = static_cast<ArgReduceOp *>(op);
            if (throw_invalid_variant)
                USER_CHECK(reduce->op == ns_maximum || reduce->op == ns_minimum)
                    << "arg_reduce requires min or max";
            else if (reduce->op != ns_maximum && reduce->op != ns_minimum)
                unsupported = "arg_reduce requires min or max";
        }
        else if (matches_optional_op(op, op_id_random()) || matches_optional_op(op, op_id_curand_random()))
        {
            auto *random = static_cast<RandomOp *>(op);
            if (throw_invalid_variant)
                USER_CHECK(random->type == ns_uniform || random->type == ns_normal)
                    << "random requires uniform or normal";
            else if (random->type != ns_uniform && random->type != ns_normal)
                unsupported = "random requires uniform or normal";
            const auto dtype = random->output->dtype();
            if (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32)
                unsupported = "random requires float16, bfloat16 or float32 output";
            const char *cname = random->type == ns_uniform ? "RandomUniform" : "RandomNormal";
            if (find_acl_registry_cstr(cname) == acl_op_registry().end())
                unsupported = string("unregistered ACL launcher: ") + cname;
        }
        return unsupported;
    }

    static void exec_mapped_acl_ops(Op *op)
    {
        const std::function<void(Op *)> *fn = nullptr;
        const string unsupported = mapped_acl_unsupported(op, /*throw_invalid_variant=*/true, &fn);
        dispatch_acl_checked(unsupported, [&]
        {
            LOGv << "exec acl op " << op->name() << op;
            (*fn)(op);
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            aclrtSynchronizeStream(aclstream);
        });
    }

    bool acl_op_may_fallback(Op *op)
    {
        if (!op || op->is_storage_view() || op->is_op(op_ids::array()))
            return false;
        if (op->is_op(op_ids::code()))
            return static_cast<const CodeOp *>(op)->backend != "acl";
        if (op->is_op(op_ids::fused()))
            return !fused_acl_unsupported(static_cast<FusedOp *>(op)->ops).empty();
        const auto &impl = op->implementation_on(BackendId::Acl);
        if (impl.kernel.fallback_only)
            return true;
        if (impl.kernel.native == exec_single_acl)
            return !single_acl_unsupported(op).empty();
        if (impl.kernel.native == exec_mapped_acl_ops)
            return !mapped_acl_unsupported(op, /*throw_invalid_variant=*/false).empty();
        return false;
    }

    static bool acl_fused_may_relay(const FusedOp *fop)
    {
        if (!fop || !enable_tuner) return false;
        // Only MatmulTuner and ConvTuner create relay groups, and only when
        // the backend registers the corresponding OpCapability.
        const bool has_matmul = has_op_capability(BackendId::Acl, OpCapability::Matmul);
        const bool has_conv = has_op_capability(BackendId::Acl, OpCapability::Conv2d)
            || has_op_capability(BackendId::Acl, OpCapability::Conv2dBackwardInput)
            || has_op_capability(BackendId::Acl, OpCapability::Conv2dBackwardWeight);
        if (!has_matmul && !has_conv) return false;
        bool has_reduce_add = false;
        bool has_mul = false;
        for (Op *sub : fop->ops)
        {
            if (sub->is_op(op_ids::reduce()) && sub->ns == ns_add) has_reduce_add = true;
            else if (sub->is_op(op_ids::binary()) && sub->ns == ns_multiply) has_mul = true;
        }
        return has_reduce_add && has_mul;
    }

    static jit_op_entry_t compile_acl_fused(Op *op)
    {
        LOGv << "compile" << op;
        auto *fop = static_cast<FusedOp *>(op);
        // Segments executed by exec_fused_acl (including exec_fused_ascendc)
        // never use generated CUDA/CPU C++ source or KernelIR tuning; skip
        // OpCompiler/post_pass/TunerManager unless a relay tuner can apply.
        if (!acl_fused_may_relay(fop))
            return &exec_fused_acl;
        OpCompiler oc(op);
        string *src = &oc.src;
        for (auto op_type : get_op_types())
            op_type->post_pass(&oc);
        string src_after_passes;
        // if is fused op
        if (oc.op)
        {
            TunerManager tm(&oc);
            src_after_passes = tm.tune();
            src = &src_after_passes;
        }
        op->optimize_generated_source(*src);
        // Tuning creates relay groups. Choose the executable only after the
        // registered passes have finished, preserving their source and key.
        if (!fop->context->vrm.relay_groups.empty())
        {
            LOGv << "relay fused op";
            return oc.compile(op->get_jit_key(get_jk()), *src);
        }
        return &exec_fused_acl;
    }

    static void exec_unsupported_acl(Op *op)
    {
        fallback_cpu(op, string("no registered ACL implementation for ") + op->name());
    }

    static jit_op_entry_t compile_acl_unsupported(Op *) { return &exec_unsupported_acl; }
    static jit_op_entry_t compile_acl_mapped(Op *) { return &exec_mapped_acl_ops; }
    static jit_op_entry_t compile_acl_single(Op *) { return &exec_single_acl; }

    static void exec_unmarked_acl_code(Op *op)
    {
        fallback_cpu(op, "accelerator source is not explicitly marked backend=acl");
    }

    static jit_op_entry_t compile_acl_code(Op *op)
    {
        const auto *code = static_cast<CodeOp *>(op);
        if (code->backend != "acl") return &exec_unmarked_acl_code;
        // Diagnostic marker for an ACL CodeOp compile, as before the registered
        // execution refactor. Tests capture acl_op_exec.cc at verbosity 100 and
        // look for it; a source without it makes every such capture silent.
        LOGv << "compile acl op";
        return compile_registered_source(op);
    }

    static OpImplementation compose_acl_implementation(
        const OpDef &definition, const OpImplementation &original)
    {
        // The same launcher sequence handles fused graphs and a standalone
        // primitive. Unsupported implementations stay explicit fallback entries;
        // other backends' OpDefs and constructors are never removed.
        static const set<string> primitives = {
            "unary", "binary", "ternary", "broadcast_to", "fuse_transpose", "reduce", "contiguous"};
        auto implementation = original;
        const auto &name = definition.name;
        // Backend-native extensions such as HCCL declare their own compiler
        // through configure_accelerator_kernel at registration.
        if (implementation.kernel.compile) return implementation;
        if (name == "fused")
            implementation.kernel.compile = compile_acl_fused;
        else if (name == "code")
            implementation.kernel.compile = compile_acl_code;
        else if (acl_ops.count(name))
        {
            implementation.kernel.compile = compile_acl_mapped;
            implementation.kernel.native = exec_mapped_acl_ops;
        }
        else if (primitives.count(name))
        {
            implementation.kernel.compile = compile_acl_single;
            implementation.kernel.native = exec_single_acl;
        }
        else
        {
            implementation.kernel.compile = compile_acl_unsupported;
            implementation.kernel.fallback_only = !implementation.kernel.native;
        }
        return implementation;
    }

    void init_acl_ops()
    {
        register_backend_implementation_composer(
            BackendId::Acl, compose_acl_implementation, "acl-native-v1");
        // Random's CPU OpDef deliberately does not advertise every accelerator;
        // the composer cannot create an entry missing from its backend mask.
        // Keep the generated jit callback: Op::run_jit uses it to enter the
        // provider's compiler even when native execution is also available.
        auto implementation = get_op_definition("random")->implementations.at(BackendId::Cpu);
        implementation.kernel.native = exec_mapped_acl_ops;
        implementation.kernel.compile = compile_acl_mapped;
        implementation.kernel.fallback_only = false;
        register_op_implementation("random", BackendId::Acl, implementation,
            "acl-native-random-v1");
    }

} // jittor
