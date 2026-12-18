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
#include "ops/composite/mapped_add_layer_norm_op.h"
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
#include "acl_fused_ascendc.h"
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

    static const void *persistent_acl_scalar_data(const void *data, size_t size)
    {
        return scalar_host_cache().get(data, size);
    }

    void acl_scalar_cache_release_retired()
    {
        scalar_host_cache().release_retired();
        acl_binary_scalar_pool_release_retired();
        acl_weight_nz_cache_release_retired();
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

    static string fused_acl_name(Op *op)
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
        if ((std::strcmp(cname, "Add") == 0 || std::strcmp(cname, "Sub") == 0)
            && (op->input(0)->dtype() == ns_complex64
                || op->input(1)->dtype() == ns_complex64
                || op->output(0)->dtype() == ns_complex64))
            return string(cname) + " has no complex alpha-scalar implementation";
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

    struct SmallOpQueue
    {
        SmallVector<Op *, 32> buf;
        size_t head = 0;
        bool empty() const { return head >= buf.size(); }
        Op *front() const { return buf[head]; }
        void pop() { ++head; }
        void push(Op *op) { buf.push_back(op); }
    };

    static void exec_acl_sequence(Op *op, const vector<Op *> &ops)
    {
        const int len = static_cast<int>(ops.size());
        SmallVector<int, 32> op_indeg;
        SmallVector<SmallVector<int, 4>, 32> out_edges;
        op_indeg.reserve(len);
        out_edges.reserve(len);
        for (int i = 0; i < len; ++i) {
            op_indeg.push_back(0);
            out_edges.emplace_back();
        }
        SmallVector<Var *, 32> internal_vars;
        SmallVector<int, 32> var_outdeg;
        SmallVector<int, 32> var_producer;
        SmallVector<uint8_t, 32> var_alloced;
        SmallOpQueue queue;

        auto find_op_idx = [&](Op *target) -> int {
            for (int i = 0; i < len; ++i)
                if (ops[i] == target) return i;
            return -1;
        };
        auto find_internal_var = [&](Var *v) -> int {
            for (size_t i = 0; i < internal_vars.size(); ++i)
                if (internal_vars[i] == v) return static_cast<int>(i);
            return -1;
        };

        for (int u = 0; u < len; ++u)
        {
            for (auto *out : ops[u]->outputs())
            {
                int vid = -1;
                for (int v = 0; v < len; ++v)
                {
                    for (auto *in : ops[v]->inputs())
                    {
                        if (in == out)
                        {
                            if (vid < 0)
                            {
                                vid = find_internal_var(out);
                                if (vid < 0)
                                {
                                    vid = static_cast<int>(internal_vars.size());
                                    internal_vars.push_back(out);
                                    var_outdeg.push_back(0);
                                    var_producer.push_back(u);
                                    var_alloced.push_back(0);
                                }
                            }
                            ++op_indeg[v];
                            ++var_outdeg[vid];
                            out_edges[u].push_back(v);
                        }
                    }
                }
            }
        }

        // Fold (1) ArrayOp(host scalar) -> [BroadcastToOp] -> BinaryOp into a
        // direct CANN scalar binary launch (aclnnAdds/Subs/Muls/Divs/*Scalar),
        // and (2) internal BroadcastToOp(1-elem) -> BinaryOp into direct 1-elem
        // broadcasting, avoiding H2D scalar copies and HBM aclnnExpand passes.
        struct ScalarBinaryFold
        {
            bool active = false;
            bool reverse_scalar = false;
            bool is_identity = false;
            int tensor_port = 0;
            int cast_op = -1;
            int bcast_op = -1;
            int array_op = -1;
            NanoString eff_ns = ns_add;
            NanoString scalar_dtype = ns_float32;
            alignas(8) char scalar_bytes[8] = {};
        };
        struct BcastBinaryFold
        {
            bool active = false;
            int folded_port = -1;
            int bcast_op = -1;
            Var *scalar_src = nullptr;
        };
        SmallVector<ScalarBinaryFold, 32> scalar_folds;
        SmallVector<BcastBinaryFold, 32> bcast_folds;
        SmallVector<uint8_t, 32> skip_op;
        SmallVector<uint8_t, 32> bcast_used_by_fold2;
        SmallVector<Var *, 32> silu_folds;
        scalar_folds.reserve(len);
        bcast_folds.reserve(len);
        skip_op.reserve(len);
        bcast_used_by_fold2.reserve(len);
        silu_folds.reserve(len);
        for (int i = 0; i < len; ++i)
        {
            scalar_folds.push_back(ScalarBinaryFold{});
            bcast_folds.push_back(BcastBinaryFold{});
            skip_op.push_back(0);
            bcast_used_by_fold2.push_back(0);
            silu_folds.push_back(nullptr);
        }

        auto scalar_binary_eff_ns = [](NanoString ns, int scalar_port, NanoString dtype,
                                       NanoString out_dtype, NanoString &eff,
                                       bool &reverse_scalar) -> bool {
            reverse_scalar = false;
            const bool is_float_dt =
                dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16;
            if (!is_float_dt && dtype != ns_int32 && dtype != ns_int64)
                return false;
            if (ns == ns_add || ns == ns_multiply)
            {
                if (out_dtype != dtype) return false;
                eff = ns;
                return true;
            }
            if (ns == ns_subtract)
            {
                if (out_dtype != dtype) return false;
                eff = ns_subtract;
                reverse_scalar = (scalar_port == 0);
                return true;
            }
            if (ns == ns_divide)
            {
                if (scalar_port != 1 || !is_float_dt || out_dtype != dtype) return false;
                eff = ns_divide;
                return true;
            }
            if (ns == ns_mod)
            {
                if (scalar_port != 1 || out_dtype != dtype || dtype == ns_bfloat16) return false;
                eff = ns_mod;
                return true;
            }
            if (out_dtype != ns_bool) return false;
            if (ns == ns_equal || ns == ns_not_equal) { eff = ns; return true; }
            if (ns == ns_less) { eff = scalar_port == 1 ? ns_less : ns_greater; return true; }
            if (ns == ns_less_equal) { eff = scalar_port == 1 ? ns_less_equal : ns_greater_equal; return true; }
            if (ns == ns_greater) { eff = scalar_port == 1 ? ns_greater : ns_less; return true; }
            if (ns == ns_greater_equal) { eff = scalar_port == 1 ? ns_greater_equal : ns_less_equal; return true; }
            return false;
        };

        auto float32_to_fp16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
            int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x007FFFFFu;
            if ((u & 0x7F800000u) == 0x7F800000u)
                return static_cast<uint16_t>(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
            if (exp <= 0) {
                if (exp < -10) return sign;
                mant |= 0x00800000u;
                int shift = 14 - exp;
                uint32_t half_m = mant >> shift;
                uint32_t rem = mant & ((1u << shift) - 1u);
                uint32_t halfway = 1u << (shift - 1);
                if (rem > halfway || (rem == halfway && (half_m & 1u))) half_m++;
                return static_cast<uint16_t>(sign | half_m);
            }
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            uint32_t round_bit = (mant >> 12) & 1u;
            uint32_t sticky = mant & 0x0FFFu;
            uint32_t half_m = mant >> 13;
            if (round_bit && (sticky || (half_m & 1u))) {
                half_m++;
                if (half_m == 0x0400u) {
                    half_m = 0;
                    exp++;
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
        };

        auto convert_host_scalar_ptr = [&](const void *ptr, NanoString src_dt, int src_dsize,
                                           NanoString dst_dt, char out_bytes[8]) -> bool {
            if (!ptr) return false;
            if (src_dt == dst_dt)
            {
                std::memcpy(out_bytes, ptr, src_dsize);
                return true;
            }
            double fval = 0.0;
            int64_t ival = 0;
            bool is_int_src = false;
            if (src_dt == ns_int32)
            {
                int32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                ival = v;
                fval = static_cast<double>(v);
                is_int_src = true;
            }
            else if (src_dt == ns_int64)
            {
                std::memcpy(&ival, ptr, sizeof(ival));
                fval = static_cast<double>(ival);
                is_int_src = true;
            }
            else if (src_dt == ns_bool)
            {
                uint8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                ival = v ? 1 : 0;
                fval = v ? 1.0 : 0.0;
                is_int_src = true;
            }
            else if (src_dt == ns_float32)
            {
                float v = 0.0f;
                std::memcpy(&v, ptr, sizeof(v));
                fval = static_cast<double>(v);
            }
            else if (src_dt == ns_float64)
            {
                std::memcpy(&fval, ptr, sizeof(fval));
            }
            else
            {
                return false;
            }
            if (dst_dt == ns_int64)
            {
                int64_t dst = 0;
                if (is_int_src)
                {
                    dst = ival;
                }
                else
                {
                    if (!std::isfinite(fval)
                        || fval < -9223372036854775808.0
                        || fval >= 9223372036854775808.0)
                        return false;
                    dst = static_cast<int64_t>(fval);
                }
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_int32)
            {
                int32_t dst = 0;
                if (is_int_src)
                {
                    if (ival < std::numeric_limits<int32_t>::min()
                        || ival > std::numeric_limits<int32_t>::max())
                        return false;
                    dst = static_cast<int32_t>(ival);
                }
                else
                {
                    if (!std::isfinite(fval)
                        || fval < -2147483648.0
                        || fval > 2147483647.0)
                        return false;
                    dst = static_cast<int32_t>(fval);
                }
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_float32)
            {
                float dst = static_cast<float>(fval);
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_float16)
            {
                uint16_t h = float32_to_fp16_bits(static_cast<float>(fval));
                std::memcpy(out_bytes, &h, sizeof(h));
                return true;
            }
            if (dst_dt == ns_bfloat16)
            {
                float f = static_cast<float>(fval);
                uint32_t u = 0;
                std::memcpy(&u, &f, sizeof(u));
                uint16_t bf = 0;
                if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
                    bf = static_cast<uint16_t>((u >> 16) | 0x0040u);
                else
                    bf = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                std::memcpy(out_bytes, &bf, sizeof(bf));
                return true;
            }
            return false;
        };

        auto convert_host_scalar = [&](ArrayOp *aop, NanoString dst_dt, char out_bytes[8]) -> bool {
            if (!aop || aop->output->num != 1 || !aop->host_value_known())
                return false;
            return convert_host_scalar_ptr(
                aop->ptr<void>(), aop->output->dtype(), aop->output->dsize(), dst_dt, out_bytes);
        };

        auto is_identity_scalar = [&](NanoString eff_ns, bool rev_scalar, NanoString dt,
                                      const char bytes[8]) -> bool {
            if (eff_ns == ns_multiply || (eff_ns == ns_divide && !rev_scalar))
            {
                if (dt == ns_float32) {
                    uint32_t u = 0; std::memcpy(&u, bytes, 4);
                    return u == 0x3F800000u;
                }
                if (dt == ns_float16) {
                    uint16_t h = 0; std::memcpy(&h, bytes, 2);
                    return h == 0x3C00u;
                }
                if (dt == ns_bfloat16) {
                    uint16_t bf = 0; std::memcpy(&bf, bytes, 2);
                    return bf == 0x3F80u;
                }
                if (dt == ns_int32) {
                    int32_t v = 0; std::memcpy(&v, bytes, 4);
                    return v == 1;
                }
                if (dt == ns_int64) {
                    int64_t v = 0; std::memcpy(&v, bytes, 8);
                    return v == 1;
                }
                return false;
            }
            // Integer +/- 0 is exact; do NOT elide floating +/- 0.0 (-0.0 + 0.0 == +0.0).
            if (eff_ns == ns_add || (eff_ns == ns_subtract && !rev_scalar))
            {
                if (dt == ns_int32) {
                    int32_t v = 0; std::memcpy(&v, bytes, 4);
                    return v == 0;
                }
                if (dt == ns_int64) {
                    int64_t v = 0; std::memcpy(&v, bytes, 8);
                    return v == 0;
                }
            }
            return false;
        };

        // Fast general algebraic FusedOp dispatch (single output, standard float dtypes):
        //   1) SiLU: x * sigmoid(x) -> aclnnSilu
        //   2) Tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) -> aclnnGeluV2(1)
        if (op->outputs().size() == 1 && len >= 2 && len <= 24)
        {
            Var *out_v = op->outputs().front();
            const NanoString out_dt = out_v->dtype();
            const bool valid_act_dt = (out_dt == ns_float16 || out_dt == ns_bfloat16 || out_dt == ns_float32);
            if (valid_act_dt && out_v->num > 0 && out_v->shape.size() <= 8)
            {
                auto producer_op_of = [&](Var *v) -> Op * {
                    const int vid = find_internal_var(v);
                    if (vid >= 0) return ops[var_producer[vid]];
                    for (int u = len - 1; u >= 0; --u)
                        for (auto *o : ops[u]->outputs())
                            if (o == v) return ops[u];
                    return nullptr;
                };
                auto apply_const_cast_f64 = [&](double in_val, NanoString dst_dt, double &out_val) -> bool {
                    if (!std::isfinite(in_val)) return false;
                    if (dst_dt == ns_float64) { out_val = in_val; return true; }
                    if (dst_dt == ns_float32) { out_val = static_cast<double>(static_cast<float>(in_val)); return true; }
                    if (dst_dt == ns_float16) {
                        uint16_t h = float32_to_fp16_bits(static_cast<float>(in_val));
                        uint32_t sign = uint32_t(h & 0x8000u) << 16;
                        uint32_t exp = (h >> 10) & 0x1fu;
                        uint32_t mant = h & 0x3ffu;
                        uint32_t fbits = 0;
                        if (exp == 0) {
                            if (mant != 0) {
                                exp = 127 - 14;
                                while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                                mant &= 0x3ffu;
                                fbits = sign | (exp << 23) | (mant << 13);
                            } else {
                                fbits = sign;
                            }
                        } else if (exp == 31) {
                            fbits = sign | 0x7f800000u | (mant << 13);
                        } else {
                            fbits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
                        }
                        float f = 0.0f;
                        std::memcpy(&f, &fbits, sizeof(f));
                        out_val = static_cast<double>(f);
                        return true;
                    }
                    if (dst_dt == ns_bfloat16) {
                        float f = static_cast<float>(in_val);
                        uint32_t bits = 0;
                        std::memcpy(&bits, &f, sizeof(bits));
                        if ((bits & 0x7F800000u) != 0x7F800000u) {
                            uint32_t lsb = (bits >> 16) & 1u;
                            bits += 0x7FFFu + lsb;
                        }
                        bits &= 0xFFFF0000u;
                        std::memcpy(&f, &bits, sizeof(f));
                        out_val = static_cast<double>(f);
                        return true;
                    }
                    if (dst_dt == ns_int32) {
                        if (!std::isfinite(in_val) || in_val < -2147483648.0 || in_val > 2147483647.0)
                            return false;
                        out_val = static_cast<double>(static_cast<int32_t>(in_val));
                        return true;
                    }
                    if (dst_dt == ns_int64) {
                        if (!std::isfinite(in_val) || in_val < -9223372036854775808.0 || in_val >= 9223372036854775808.0)
                            return false;
                        out_val = static_cast<double>(static_cast<int64_t>(in_val));
                        return true;
                    }
                    return false;
                };
                auto extract_const_f64 = [&](Var *v, double &val_out) -> bool {
                    Var *c = v;
                    NanoString pending_casts[4];
                    int n_casts = 0;
                    bool got = false;
                    double raw_val = 0.0;
                    for (int hop = 0; hop < 4 && c; ++hop)
                    {
                        Op *p = producer_op_of(c);
                        if (!p && !c->is_finished()) p = c->input();
                        if (!p)
                        {
                            if (!(acl_live_graphs() > 0 || graph_capture_active())
                                && c->is_finished() && c->num == 1 && c->mem_ptr
                                && c->allocator && !c->allocator->is_cuda())
                            {
                                const NanoString dt = c->dtype();
                                if (dt == ns_float32) { float f = 0; std::memcpy(&f, c->mem_ptr, 4); raw_val = f; got = true; }
                                else if (dt == ns_float64) { std::memcpy(&raw_val, c->mem_ptr, 8); got = true; }
                                else if (dt == ns_int32) { int32_t i = 0; std::memcpy(&i, c->mem_ptr, 4); raw_val = i; got = true; }
                                else if (dt == ns_int64) { int64_t i = 0; std::memcpy(&i, c->mem_ptr, 8); raw_val = static_cast<double>(i); got = true; }
                            }
                            break;
                        }
                        if (p->is_op(op_ids::array()))
                        {
                            auto *aop = static_cast<ArrayOp *>(p);
                            if (aop->output->num != 1 || !aop->host_value_known()) return false;
                            const NanoString dt = aop->output->dtype();
                            if (dt == ns_float32) { float f = 0; std::memcpy(&f, aop->ptr<void>(), 4); raw_val = f; got = true; }
                            else if (dt == ns_float64) { std::memcpy(&raw_val, aop->ptr<void>(), 8); got = true; }
                            else if (dt == ns_int32) { int32_t i = 0; std::memcpy(&i, aop->ptr<void>(), 4); raw_val = i; got = true; }
                            else if (dt == ns_int64) { int64_t i = 0; std::memcpy(&i, aop->ptr<void>(), 8); raw_val = static_cast<double>(i); got = true; }
                            break;
                        }
                        if (p->is_op(op_ids::broadcast_to()))
                        {
                            auto *bc = static_cast<BroadcastToOp *>(p);
                            if (bc->inputs().size() != 1 || bc->x->num != 1) return false;
                            c = bc->x;
                            continue;
                        }
                        if (p->is_op(op_ids::unary()) && static_cast<UnaryOp *>(p)->ns == ns_cast)
                        {
                            auto *uop = static_cast<UnaryOp *>(p);
                            if (n_casts >= 1 || !uop->y) return false;
                            pending_casts[n_casts++] = uop->y->dtype();
                            c = uop->x;
                            continue;
                        }
                        return false;
                    }
                    if (!got) return false;
                    double cur_val = raw_val;
                    for (int ci = n_casts - 1; ci >= 0; --ci)
                    {
                        if (!apply_const_cast_f64(cur_val, pending_casts[ci], cur_val))
                            return false;
                    }
                    val_out = cur_val;
                    return true;
                };
                auto is_ext_matching_x = [&](Var *cand) -> bool {
                    return cand && find_internal_var(cand) < 0 && cand->mem_ptr
                           && cand->allocator && cand->allocator->is_cuda()
                           && cand->dtype() == out_dt && cand->shape == out_v->shape;
                };

                // Pattern 1: SiLU = x * sigmoid(x) (exact 2-op FusedOp)
                if (len == 2)
                {
                    Op *out_op = producer_op_of(out_v);
                    if (out_op && out_op->is_op(op_ids::binary()))
                    {
                        auto *mul_op = static_cast<BinaryOp *>(out_op);
                        if (mul_op->ns == ns_multiply)
                        {
                            Var *x_cand = nullptr;
                            for (int side = 0; side < 2; ++side)
                            {
                                Var *a = side == 0 ? mul_op->x : mul_op->y;
                                Var *b = side == 0 ? mul_op->y : mul_op->x;
                                Op *bp = producer_op_of(b);
                                if (bp && bp->is_op(op_ids::unary()))
                                {
                                    auto *uop = static_cast<UnaryOp *>(bp);
                                    if (uop->ns == ns_sigmoid && uop->x == a && is_ext_matching_x(a))
                                    {
                                        x_cand = a;
                                        break;
                                    }
                                }
                            }
                            if (x_cand)
                            {
                                dispatch_acl_checked(fused_acl_unsupported(ops), [&]
                                {
                                    if (!out_v->mem_ptr)
                                        INTERNAL_ASSERT(out_v->alloc(runtime_executor().allocator))
                                            << "ACL fused SiLU output allocation returned no storage";
                                    AclExecutionRunner<UnaryOpRunner> runner;
                                    runner.name = "SiLU";
                                    runner.jt_name = "silu";
                                    runner.add(x_cand, true);
                                    runner.add(out_v, false);
                                    runner.run();
                                }, [&](const string &reason)
                                {
                                    fallback_cpu(op, reason);
                                }, [&]
                                {
                                    aclrtSynchronizeStream(aclstream);
                                });
                                return;
                            }
                        }
                    }
                }

                // Pattern 2: Tanh-approx GELU = 0.5 * x * (1.0 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                if (len >= 9)
                {
                    auto match_mul_const = [&](Var *v, double target, double tol, Var *&other_out) -> bool {
                        Op *p = producer_op_of(v);
                        if (!p || !p->is_op(op_ids::binary())) return false;
                        auto *b = static_cast<BinaryOp *>(p);
                        if (b->ns != ns_multiply) return false;
                        double cv = 0.0;
                        if (extract_const_f64(b->x, cv) && std::fabs(cv - target) <= tol)
                        {
                            other_out = b->y;
                            return true;
                        }
                        if (extract_const_f64(b->y, cv) && std::fabs(cv - target) <= tol)
                        {
                            other_out = b->x;
                            return true;
                        }
                        return false;
                    };
                    auto match_add_const = [&](Var *v, double target, double tol, Var *&other_out) -> bool {
                        Op *p = producer_op_of(v);
                        if (!p || !p->is_op(op_ids::binary())) return false;
                        auto *b = static_cast<BinaryOp *>(p);
                        if (b->ns != ns_add) return false;
                        double cv = 0.0;
                        if (extract_const_f64(b->x, cv) && std::fabs(cv - target) <= tol)
                        {
                            other_out = b->y;
                            return true;
                        }
                        if (extract_const_f64(b->y, cv) && std::fabs(cv - target) <= tol)
                        {
                            other_out = b->x;
                            return true;
                        }
                        return false;
                    };
                    auto match_x_cubed = [&](Var *v, Var *x) -> bool {
                        Op *p = producer_op_of(v);
                        if (!p || !p->is_op(op_ids::binary())) return false;
                        auto *b = static_cast<BinaryOp *>(p);
                        if (b->ns == ns_pow)
                        {
                            double exp_v = 0.0;
                            return b->x == x && extract_const_f64(b->y, exp_v)
                                   && std::fabs(exp_v - 3.0) <= 1e-6;
                        }
                        if (b->ns == ns_multiply)
                        {
                            for (int side = 0; side < 2; ++side)
                            {
                                Var *a = side == 0 ? b->x : b->y;
                                Var *sq = side == 0 ? b->y : b->x;
                                if (a != x) continue;
                                Op *sqp = producer_op_of(sq);
                                if (sqp && sqp->is_op(op_ids::binary()))
                                {
                                    auto *sqb = static_cast<BinaryOp *>(sqp);
                                    if (sqb->ns == ns_multiply && sqb->x == x && sqb->y == x)
                                        return true;
                                }
                            }
                        }
                        return false;
                    };
                    auto match_one_plus_tanh_branch = [&](Var *v, Var *x) -> bool {
                        Var *tanh_v = nullptr;
                        if (!match_add_const(v, 1.0, 1e-6, tanh_v)) return false;
                        Op *tp = producer_op_of(tanh_v);
                        if (!tp || !tp->is_op(op_ids::unary())) return false;
                        auto *tu = static_cast<UnaryOp *>(tp);
                        if (tu->ns != ns_tanh) return false;
                        Var *poly_v = nullptr;
                        if (!match_mul_const(tu->x, 0.7978845608028654, 1e-5, poly_v))
                            return false;
                        Op *pp = producer_op_of(poly_v);
                        if (!pp || !pp->is_op(op_ids::binary())) return false;
                        auto *pb = static_cast<BinaryOp *>(pp);
                        if (pb->ns != ns_add) return false;
                        Var *cubic_term = nullptr;
                        if (pb->x == x) cubic_term = pb->y;
                        else if (pb->y == x) cubic_term = pb->x;
                        else return false;
                        Var *x3_v = nullptr;
                        if (!match_mul_const(cubic_term, 0.044715, 1e-6, x3_v))
                            return false;
                        return match_x_cubed(x3_v, x);
                    };

                    Var *gelu_x = nullptr;
                    Op *root = producer_op_of(out_v);
                    if (root && root->is_op(op_ids::binary())
                        && static_cast<BinaryOp *>(root)->ns == ns_multiply)
                    {
                        auto *rb = static_cast<BinaryOp *>(root);
                        // Form A: (0.5 * x) * (1 + tanh(...))
                        for (int s = 0; s < 2 && !gelu_x; ++s)
                        {
                            Var *lhs = s == 0 ? rb->x : rb->y;
                            Var *rhs = s == 0 ? rb->y : rb->x;
                            Var *xc = nullptr;
                            if (match_mul_const(lhs, 0.5, 1e-6, xc)
                                && is_ext_matching_x(xc)
                                && match_one_plus_tanh_branch(rhs, xc))
                            {
                                gelu_x = xc;
                            }
                        }
                        // Form B: 0.5 * (x * (1 + tanh(...)))
                        if (!gelu_x)
                        {
                            Var *prod = nullptr;
                            if (match_mul_const(out_v, 0.5, 1e-6, prod))
                            {
                                Op *pp = producer_op_of(prod);
                                if (pp && pp->is_op(op_ids::binary())
                                    && static_cast<BinaryOp *>(pp)->ns == ns_multiply)
                                {
                                    auto *pb = static_cast<BinaryOp *>(pp);
                                    for (int s = 0; s < 2 && !gelu_x; ++s)
                                    {
                                        Var *xc = s == 0 ? pb->x : pb->y;
                                        Var *rhs = s == 0 ? pb->y : pb->x;
                                        if (is_ext_matching_x(xc) && match_one_plus_tanh_branch(rhs, xc))
                                            gelu_x = xc;
                                    }
                                }
                            }
                        }
                        // Form C: x * (0.5 * (1 + tanh(...)))
                        if (!gelu_x)
                        {
                            for (int s = 0; s < 2 && !gelu_x; ++s)
                            {
                                Var *xc = s == 0 ? rb->x : rb->y;
                                Var *rhs = s == 0 ? rb->y : rb->x;
                                Var *inner = nullptr;
                                if (is_ext_matching_x(xc)
                                    && match_mul_const(rhs, 0.5, 1e-6, inner)
                                    && match_one_plus_tanh_branch(inner, xc))
                                {
                                    gelu_x = xc;
                                }
                            }
                        }
                    }
                    if (gelu_x)
                    {
                        dispatch_acl_checked(fused_acl_unsupported(ops), [&]
                        {
                            if (!out_v->mem_ptr)
                                INTERNAL_ASSERT(out_v->alloc(runtime_executor().allocator))
                                    << "ACL fused Tanh-GELU output allocation returned no storage";
                            AclExecutionRunner<GeluOpRunner, false> runner;
                            auto *attr = new GeluAttr();
                            attr->approximate = 1;
                            runner.op_attr.reset(attr);
                            runner.jt_name = "gelu";
                            runner.add(gelu_x, true);
                            runner.add(out_v, false);
                            runner.run();
                        }, [&](const string &reason)
                        {
                            fallback_cpu(op, reason);
                        }, [&]
                        {
                            aclrtSynchronizeStream(aclstream);
                        });
                        return;
                    }
                }
            }
        }

        auto is_fused_output = [&](Var *v) -> bool {
            for (auto *o : op->outputs())
                if (o == v) return true;
            return false;
        };

        for (int u = 0; u < len; ++u)
        {
            if (!ops[u]->is_op(op_ids::binary())) continue;
            auto *bop = static_cast<BinaryOp *>(ops[u]);
            if (bop->z->shape.size() == 0) continue;
            // Fold 1: host-known scalar ArrayOp (-> optional Cast / BroadcastToOp) -> BinaryOp
            for (int sp = 1; sp >= 0; --sp)
            {
                Var *sv = sp == 1 ? bop->y : bop->x;
                Var *tv = sp == 1 ? bop->x : bop->y;
                if (tv == sv || tv->shape != bop->z->shape || tv->dtype() != sv->dtype())
                    continue;
                NanoString eff = ns_add;
                bool rev_scalar = false;
                if (!scalar_binary_eff_ns(bop->ns, sp, tv->dtype(), bop->z->dtype(), eff, rev_scalar))
                    continue;
                Var *cur = sv;
                int cast_idx = -1;
                int bc_idx = -1;
                int arr_idx = -1;
                ArrayOp *ext_aop = nullptr;
                Var *ext_host_var = nullptr;
                bool crossed_boundary = false;
                int cast_hops = 0;
                for (int depth = 0; depth < 4 && cur; ++depth)
                {
                    const int vid = find_internal_var(cur);
                    if (vid >= 0 && !crossed_boundary)
                    {
                        const int prod = var_producer[vid];
                        if (ops[prod]->is_op(op_ids::array()))
                        {
                            arr_idx = prod;
                            break;
                        }
                        if (bc_idx < 0 && ops[prod]->is_op(op_ids::broadcast_to()))
                        {
                            auto *bc = static_cast<BroadcastToOp *>(ops[prod]);
                            if (bc->inputs().size() != 1 || bc->x->num != 1 || bc->x->dtype() != cur->dtype())
                                break;
                            bc_idx = prod;
                            cur = bc->x;
                            continue;
                        }
                        if (cast_idx < 0 && cast_hops < 1 && ops[prod]->is_op(op_ids::unary()))
                        {
                            auto *uop = static_cast<UnaryOp *>(ops[prod]);
                            if (uop->ns != ns_cast)
                                break;
                            cast_idx = prod;
                            ++cast_hops;
                            cur = uop->x;
                            continue;
                        }
                        break;
                    }
                    // Cross-boundary peek: read host-known scalar from external pending
                    // ArrayOp/BroadcastTo/Cast or finished 1-element host Var without
                    // ever marking external ops in skip_op.
                    crossed_boundary = true;
                    if (cur->is_finished())
                    {
                        if (!(acl_live_graphs() > 0 || graph_capture_active())
                            && cur->num == 1 && cur->mem_ptr && cur->allocator && !cur->allocator->is_cuda())
                            ext_host_var = cur;
                        break;
                    }
                    Op *ext_op = cur->input();
                    if (!ext_op) break;
                    if (ext_op->is_op(op_ids::array()))
                    {
                        ext_aop = static_cast<ArrayOp *>(ext_op);
                        break;
                    }
                    if (ext_op->is_op(op_ids::broadcast_to()))
                    {
                        auto *bc = static_cast<BroadcastToOp *>(ext_op);
                        if (bc->inputs().size() != 1 || bc->x->num != 1 || bc->x->dtype() != cur->dtype())
                            break;
                        cur = bc->x;
                        continue;
                    }
                    if (cast_hops < 1 && ext_op->is_op(op_ids::unary()))
                    {
                        auto *uop = static_cast<UnaryOp *>(ext_op);
                        if (uop->ns != ns_cast)
                            break;
                        ++cast_hops;
                        cur = uop->x;
                        continue;
                    }
                    break;
                }
                ScalarBinaryFold fold;
                bool converted = false;
                if (arr_idx >= 0)
                    converted = convert_host_scalar(static_cast<ArrayOp *>(ops[arr_idx]), tv->dtype(), fold.scalar_bytes);
                else if (ext_aop)
                    converted = convert_host_scalar(ext_aop, tv->dtype(), fold.scalar_bytes);
                else if (ext_host_var)
                    converted = convert_host_scalar_ptr(
                        ext_host_var->mem_ptr, ext_host_var->dtype(), ext_host_var->dsize(),
                        tv->dtype(), fold.scalar_bytes);
                if (converted)
                {
                    fold.active = true;
                    fold.reverse_scalar = rev_scalar;
                    fold.is_identity = is_identity_scalar(eff, rev_scalar, tv->dtype(), fold.scalar_bytes);
                    fold.tensor_port = 1 - sp;
                    fold.cast_op = cast_idx;
                    fold.bcast_op = bc_idx;
                    fold.array_op = arr_idx;
                    fold.eff_ns = eff;
                    fold.scalar_dtype = tv->dtype();
                    scalar_folds[u] = fold;
                    break;
                }
            }
            if (scalar_folds[u].active) continue;
            // Fold 2: internal 1-element BroadcastToOp -> BinaryOp
            for (int fp = 1; fp >= 0; --fp)
            {
                Var *bv = fp == 1 ? bop->y : bop->x;
                Var *tv = fp == 1 ? bop->x : bop->y;
                if (tv == bv || tv->shape != bop->z->shape) continue;
                const int vid = find_internal_var(bv);
                if (vid < 0) continue;
                const int prod = var_producer[vid];
                if (!ops[prod]->is_op(op_ids::broadcast_to())) continue;
                auto *bc = static_cast<BroadcastToOp *>(ops[prod]);
                if (bc->inputs().size() == 1 && !bc->z->mem_ptr && !is_fused_output(bc->z)
                    && bc->x->num == 1 && bc->x->is_contiguous()
                    && bc->x->dtype() == bc->z->dtype())
                {
                    bcast_folds[u] = BcastBinaryFold{true, fp, prod, bc->x};
                    break;
                }
            }
        }

        auto reads_as_tensor_operand = [&](int c, Var *prod_out) -> bool {
            if (!ops[c]->is_op(op_ids::binary()))
                return false;
            auto *cbop = static_cast<BinaryOp *>(ops[c]);
            if (scalar_folds[c].active)
            {
                Var *tv = scalar_folds[c].tensor_port == 0 ? cbop->x : cbop->y;
                return tv == prod_out;
            }
            if (bcast_folds[c].active)
            {
                Var *tv = bcast_folds[c].folded_port == 0 ? cbop->y : cbop->x;
                return tv == prod_out;
            }
            return false;
        };

        // Pass 1: elide internal Cast ops directly consumed by scalar_folds (Array->Bcast->Cast->Binary).
        for (int ci = 0; ci < len; ++ci)
        {
            if (!ops[ci]->is_op(op_ids::unary()) || out_edges[ci].empty()) continue;
            auto *uop = static_cast<UnaryOp *>(ops[ci]);
            if (uop->ns != ns_cast || uop->y->mem_ptr || is_fused_output(uop->y)) continue;
            bool all_fold1 = true;
            for (int c : out_edges[ci])
            {
                if (reads_as_tensor_operand(c, uop->y)
                    || !(scalar_folds[c].active && scalar_folds[c].cast_op == ci))
                {
                    all_fold1 = false;
                    break;
                }
            }
            if (all_fold1)
                skip_op[ci] = 1;
        }

        // Pass 2: elide internal BroadcastToOps when all consumers fold them uniformly.
        for (int bi = 0; bi < len; ++bi)
        {
            if (!ops[bi]->is_op(op_ids::broadcast_to()) || out_edges[bi].empty()) continue;
            auto *bc = static_cast<BroadcastToOp *>(ops[bi]);
            if (bc->inputs().size() != 1 || bc->z->mem_ptr || is_fused_output(bc->z))
            {
                for (int c : out_edges[bi])
                    if (bcast_folds[c].active && bcast_folds[c].bcast_op == bi)
                        bcast_folds[c].active = false;
                continue;
            }
            bool all_fold1 = true;
            bool all_fold2 = true;
            for (int c : out_edges[bi])
            {
                if (reads_as_tensor_operand(c, bc->z))
                {
                    all_fold1 = false;
                    all_fold2 = false;
                    continue;
                }
                const bool via_cast = skip_op[c] && !bcast_used_by_fold2[c];
                if (!via_cast && !(scalar_folds[c].active && scalar_folds[c].bcast_op == bi))
                    all_fold1 = false;
                if (!(bcast_folds[c].active && bcast_folds[c].bcast_op == bi))
                    all_fold2 = false;
            }
            if (all_fold1)
            {
                skip_op[bi] = 1;
            }
            else if (all_fold2)
            {
                skip_op[bi] = 1;
                bcast_used_by_fold2[bi] = 1;
                const int xvid = find_internal_var(bc->x);
                if (xvid >= 0)
                    var_outdeg[xvid] += static_cast<int>(out_edges[bi].size()) - 1;
            }
            else
            {
                // Partially folded BroadcastToOp still runs; keep its Fold-2
                // consumers reading bc->z so lifetime accounting stays simple.
                for (int c : out_edges[bi])
                    if (bcast_folds[c].active && bcast_folds[c].bcast_op == bi)
                        bcast_folds[c].active = false;
            }
        }

        // Pass 3: elide internal Cast ops feeding skipped BroadcastToOps (Array->Cast->Bcast->Binary).
        for (int ci = 0; ci < len; ++ci)
        {
            if (skip_op[ci] || !ops[ci]->is_op(op_ids::unary()) || out_edges[ci].empty()) continue;
            auto *uop = static_cast<UnaryOp *>(ops[ci]);
            if (uop->ns != ns_cast || uop->y->mem_ptr || is_fused_output(uop->y)) continue;
            bool all_skipped = true;
            for (int c : out_edges[ci])
            {
                if (reads_as_tensor_operand(c, uop->y))
                {
                    all_skipped = false;
                    break;
                }
                const bool via_bcast = skip_op[c] && !bcast_used_by_fold2[c];
                const bool direct = scalar_folds[c].active && scalar_folds[c].cast_op == ci;
                if (!via_bcast && !direct)
                {
                    all_skipped = false;
                    break;
                }
            }
            if (all_skipped)
                skip_op[ci] = 1;
        }

        // Pass 4: elide internal ArrayOps when all consumers fold their host scalar.
        for (int ai = 0; ai < len; ++ai)
        {
            if (!ops[ai]->is_op(op_ids::array()) || out_edges[ai].empty()) continue;
            auto *aop = static_cast<ArrayOp *>(ops[ai]);
            if (aop->output->mem_ptr || is_fused_output(aop->output)) continue;
            bool all_folded = true;
            for (int c : out_edges[ai])
            {
                if (reads_as_tensor_operand(c, aop->output))
                {
                    all_folded = false;
                    break;
                }
                const bool via_skipped = skip_op[c] && !bcast_used_by_fold2[c];
                const bool direct = scalar_folds[c].active
                    && scalar_folds[c].array_op == ai
                    && scalar_folds[c].bcast_op == -1
                    && scalar_folds[c].cast_op == -1;
                if (!via_skipped && !direct)
                {
                    all_folded = false;
                    break;
                }
            }
            if (all_folded)
                skip_op[ai] = 1;
        }

        std::vector<Var *> cast_override_in(len, nullptr);
        // Pass 5: fold intra-FusedOp SiLU (x * sigmoid(x)) when sigmoid output is
        // solely consumed by that multiply and not a fused output.
        for (int u = 0; u < len; ++u)
        {
            if (skip_op[u] || scalar_folds[u].active || bcast_folds[u].active
                || !ops[u]->is_op(op_ids::binary()))
                continue;
            auto *bop = static_cast<BinaryOp *>(ops[u]);
            if (bop->ns != ns_multiply || bop->z->num == 0 || bop->z->shape.size() > 8)
                continue;
            const NanoString dt = bop->z->dtype();
            if (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32)
                continue;
            for (int side = 0; side < 2; ++side)
            {
                Var *x_cand = side == 0 ? bop->x : bop->y;
                Var *sig_v = side == 0 ? bop->y : bop->x;
                if (!x_cand || !sig_v || x_cand == sig_v
                    || x_cand->dtype() != dt || x_cand->shape != bop->z->shape)
                    continue;
                const int svid = find_internal_var(sig_v);
                if (svid < 0 || sig_v->mem_ptr || is_fused_output(sig_v))
                    continue;
                const int sprod = var_producer[svid];
                if (skip_op[sprod] || !ops[sprod]->is_op(op_ids::unary())
                    || out_edges[sprod].size() != 1 || out_edges[sprod][0] != u)
                    continue;
                auto *uop = static_cast<UnaryOp *>(ops[sprod]);
                if (uop->ns == ns_sigmoid && uop->x == x_cand)
                {
                    skip_op[sprod] = 1;
                    silu_folds[u] = x_cand;
                    // sprod is skipped (and will call release_consumed_var(x_cand)
                    // once), while u also calls release_consumed_var for its inputs
                    // (x_cand and sig_v), matching var_outdeg[x_cand] == 2 exactly.
                    break;
                }
            }
        }

        // Pass 6: collapse lossless int32 -> int64 -> float* cast chains
        // (e.g. argmax -> int64 -> float32) inside a FusedOp when the intermediate
        // int64 tensor is single-consumer and not a fused output.
        for (int u = 0; u < len; ++u)
        {
            if (skip_op[u] || !ops[u]->is_op(op_ids::unary()))
                continue;
            auto *uop = static_cast<UnaryOp *>(ops[u]);
            if (uop->ns != ns_cast || !uop->y || uop->y->num == 0)
                continue;
            Var *mid = uop->x;
            const NanoString out_dt = uop->y->dtype();
            if (!mid || mid->dtype() != ns_int64)
                continue;
            if (out_dt != ns_float32 && out_dt != ns_float16 && out_dt != ns_bfloat16)
                continue;
            const int mvid = find_internal_var(mid);
            if (mvid < 0 || mid->mem_ptr || is_fused_output(mid))
                continue;
            const int mprod = var_producer[mvid];
            if (mprod < 0 || skip_op[mprod] || !ops[mprod]->is_op(op_ids::unary())
                || out_edges[mprod].size() != 1 || out_edges[mprod][0] != u)
                continue;
            auto *puop = static_cast<UnaryOp *>(ops[mprod]);
            if (puop->ns != ns_cast || !puop->x || puop->x->dtype() != ns_int32)
                continue;
            skip_op[mprod] = 1;
            bcast_used_by_fold2[mprod] = 1;
            cast_override_in[u] = puop->x;
        }

        for (int i = 0; i < len; ++i)
        {
            if (op_indeg[i] == 0)
                queue.push(ops[i]);
        }

        auto release_consumed_var = [&](Var *v) {
            const int vid = find_internal_var(v);
            if (vid >= 0 && --var_outdeg[vid] == 0 && var_alloced[vid])
            {
                var_alloced[vid] = 0;
                free_var_mem(v);
            }
        };
        auto alloc_outputs = [&](Op *target) {
            for (auto out : target->outputs())
            {
                if (out->mem_ptr)
                    continue;
                int vid = find_internal_var(out);
                if (vid < 0)
                {
                    vid = static_cast<int>(internal_vars.size());
                    internal_vars.push_back(out);
                    var_outdeg.push_back(0);
                    var_producer.push_back(-1);
                    var_alloced.push_back(1);
                }
                else
                {
                    var_alloced[vid] = 1;
                }
                INTERNAL_ASSERT(out->alloc(runtime_executor().allocator))
                    << "ACL fused output allocation returned no storage";
            }
        };

        int total = 0;
        dispatch_acl_checked(fused_acl_unsupported(ops), [&]
        {
            while (!queue.empty())
            {
                total++;
                auto *current_op = queue.front();
                queue.pop();
                const int cur_idx = find_op_idx(current_op);
                for (int next_idx : out_edges[cur_idx])
                {
                    if (--op_indeg[next_idx] == 0)
                        queue.push(ops[next_idx]);
                }
                if (skip_op[cur_idx])
                {
                    if (!bcast_used_by_fold2[cur_idx])
                    {
                        for (auto *in : current_op->inputs())
                            release_consumed_var(in);
                    }
                    continue;
                }
                if (cast_override_in[cur_idx] != nullptr)
                {
                    Var *cx = cast_override_in[cur_idx];
                    auto *uop = static_cast<UnaryOp *>(current_op);
                    ASSERT(cx->mem_ptr)
                        << "current collapsed cast input is not allocated:"
                        << current_op->name() << cx;
                    alloc_outputs(current_op);
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.name = "Cast";
                    runner.jt_name = uop->name();
                    runner.add(cx, true);
                    runner.add(uop->y, false);
                    runner.run();
                    release_consumed_var(cx);
                    continue;
                }
                if (silu_folds[cur_idx] != nullptr)
                {
                    Var *sx = silu_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    ASSERT(sx->mem_ptr)
                        << "current fused SiLU input is not allocated:"
                        << current_op->name() << sx;
                    alloc_outputs(current_op);
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.name = "SiLU";
                    runner.jt_name = "silu";
                    runner.add(sx, true);
                    runner.add(bop->z, false);
                    runner.run();
                    for (auto *in : current_op->inputs())
                        release_consumed_var(in);
                    continue;
                }
                if (scalar_folds[cur_idx].active)
                {
                    const auto &sf = scalar_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    Var *tv = sf.tensor_port == 0 ? bop->x : bop->y;
                    ASSERT(tv->mem_ptr)
                        << "current fused scalar-binary input is not allocated:"
                        << current_op->name() << tv;
                    alloc_outputs(current_op);
                    if (sf.is_identity && tv->dtype() == bop->z->dtype()
                        && tv->shape == bop->z->shape
                        && tv->is_contiguous() && bop->z->is_contiguous()
                        && tv->size == bop->z->size
                        && tv->allocator && tv->allocator->is_cuda())
                    {
                        if (tv->size > 0 && bop->z->mem_ptr != tv->mem_ptr)
                        {
                            auto cpy_ret = aclrtMemcpyAsync(
                                bop->z->mem_ptr, bop->z->size,
                                tv->mem_ptr, tv->size,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                            if (cpy_ret != ACL_SUCCESS)
                                LOGf << "ACL identity scalar D2D copy failed, return code " << cpy_ret
                                     << " " << acl_error_to_string(cpy_ret);
                            if (runtime_device_state().sync_run)
                            {
                                auto sret = aclrtSynchronizeStream(aclstream);
                                if (sret != ACL_SUCCESS)
                                    LOGf << "ACL identity scalar D2D sync failed, return code " << sret
                                         << " " << acl_error_to_string(sret);
                            }
                        }
                        for (auto *in : current_op->inputs())
                            release_consumed_var(in);
                        continue;
                    }
                    AclExecutionRunner<BinaryScalarOpRunner, false> runner;
                    runner.op_ns = sf.eff_ns;
                    runner.reverse_scalar = sf.reverse_scalar;
                    if (sf.eff_ns == ns_add) runner.name = "Adds";
                    else if (sf.eff_ns == ns_subtract) runner.name = sf.reverse_scalar ? "Rsubs" : "Subs";
                    else if (sf.eff_ns == ns_multiply) runner.name = "Muls";
                    else if (sf.eff_ns == ns_divide) runner.name = "Divs";
                    else if (sf.eff_ns == ns_mod) runner.name = "RemainderTensorScalar";
                    else if (sf.eff_ns == ns_less) runner.name = "LtScalar";
                    else if (sf.eff_ns == ns_less_equal) runner.name = "LeScalar";
                    else if (sf.eff_ns == ns_greater) runner.name = "GtScalar";
                    else if (sf.eff_ns == ns_greater_equal) runner.name = "GeScalar";
                    else if (sf.eff_ns == ns_equal) runner.name = "EqScalar";
                    else if (sf.eff_ns == ns_not_equal) runner.name = "NeScalar";
                    runner.scalar_dtype = sf.scalar_dtype;
                    std::memcpy(runner.scalar_bytes, sf.scalar_bytes, sizeof(runner.scalar_bytes));
                    runner.jt_name = bop->name();
                    runner.add(tv, true);
                    runner.add(bop->z, false);
                    runner.run();
                    for (auto *in : current_op->inputs())
                        release_consumed_var(in);
                    continue;
                }
                if (bcast_folds[cur_idx].active)
                {
                    const auto &bf = bcast_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    Var *in0 = bf.folded_port == 0 ? bf.scalar_src : bop->x;
                    Var *in1 = bf.folded_port == 1 ? bf.scalar_src : bop->y;
                    ASSERT(in0->mem_ptr && in1->mem_ptr)
                        << "current fused broadcast-binary input is not allocated:"
                        << current_op->name();
                    alloc_outputs(current_op);
                    AclExecutionRunner<BinaryOpRunner> runner;
                    runner.add(in0, true);
                    runner.add(in1, true);
                    runner.add(bop->z, false);
                    runner.name = fused_acl_name(current_op);
                    runner.jt_name = bop->name();
                    runner.run();
                    release_consumed_var(in0);
                    release_consumed_var(in1);
                    continue;
                }
                for (auto in : current_op->inputs())
                {
                    ASSERT(in->mem_ptr)
                        << "current fused operator input is not allocated:"
                        << current_op->name() << in;
                }
                alloc_outputs(current_op);
                if (current_op->is_op(op_ids::contiguous()))
                {
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.add(current_op->inputs().front(), true);
                    runner.add(current_op->outputs().front(), false);
                    runner.name = "Cast";
                    runner.jt_name = current_op->name();
                    runner.run();
                }
                else if (current_op->is_op(op_ids::unary()))
                {
                    auto uop = (UnaryOp *)current_op;
                    AclExecutionRunner<UnaryOpRunner> op;
                    op.add(uop->x, true);
                    op.add(uop->y, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = uop->name();
                    op.run();
                }
                else if (current_op->is_op(op_ids::binary()))
                {
                    auto bop = (BinaryOp *)current_op;
                    AclExecutionRunner<BinaryOpRunner> op;
                    op.add(bop->x, true);
                    op.add(bop->y, true);
                    op.add(bop->z, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = bop->name();
                    op.run();
                }
                else if (matches_optional_op(current_op, op_id_ternary()))
                {
                    auto top = (TernaryOp *)current_op;
                    AclExecutionRunner<TernaryOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->cond, true);
                    op.add(top->x, true);
                    op.add(top->y, true);
                    op.add(top->z, false);
                    op.run();
                }
                else if (current_op->is_op(op_ids::array()))
                {
                    auto aop = (ArrayOp *)current_op;
                    // The fused allocator can reuse a consumed constant's
                    // buffer before earlier ACL kernels finish. Queue the H2D
                    // copy on aclstream so reuse stays ordered with consumers.
                    const void *source = aop->ptr<void>();
                    // ArrayOp force-fuses every one-element tensor, including
                    // rank-1 integer indices such as chunk's [i]. Their host
                    // allocation can be recycled before this queued copy runs.
                    if (aop->output->num == 1)
                        source = persistent_acl_scalar_data(
                            source, aop->output->size);
                    auto ret = aclrtMemcpyAsync(
                        aop->output->mem_ptr, aop->output->size,
                        source, aop->output->size,
                        ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
                    if (ret != ACL_SUCCESS)
                        throw std::runtime_error(
                            "aclrtMemcpyAsync failed: " +
                            acl_error_to_string(ret));
                }
                else if (current_op->is_op(op_ids::reduce()))
                {
                    auto rop = (ReduceOp *)current_op;
                    AclExecutionRunner<ReduceOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    if (rop->ns == ns_add)
                        op.op_idx = 9;
                    else if (rop->ns == ns_multiply)
                        op.op_idx = 13;
                    else if (rop->ns == ns_maximum)
                        op.op_idx = 11;
                    else if (rop->ns == ns_minimum)
                        op.op_idx = 12;
                    else if (rop->ns == ns_mean)
                        op.op_idx = 10;
                    else
                        LOGf << "op " << rop->ns << " not supported";
                    op.add(rop->x, true);

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < rop->x->shape.size(); i++)
                        if (rop->reduce_mask & (1 << i))
                            attr->axes.push_back(i);
                    if (rop->x->shape.size() == rop->y->shape.size())
                        attr->keepdims = true;
                    else
                        attr->keepdims = false;

                    op.op_attr.reset(attr);
                    op.add(rop->y, false);
                    op.run();
                    // sync removed: aclstream is in-order and the shared
                    // workspace is guarded in mallocWorkSpace(). Draining here
                    // stalled the pipeline on every reduce (LayerNorm/softmax
                    // backward/Adam), which dominated NPU step time.
                }
                else if (current_op->is_op(op_ids::broadcast_to()))
                {
                    auto bop = (BroadcastToOp *)current_op;
                    AclExecutionRunner<ExpandOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.jt_name = "expand";
                    NanoVector xshape;
                    NanoVector zshape = bop->z->shape;
                    for (int i = 0; i < zshape.size(); i++)
                    {
                        if (bop->bcast_mask & (1 << i))
                        {
                            xshape.push_back(1);
                        }
                        else
                        {
                            xshape.push_back(zshape[i]);
                        }
                    }
                    op.setInputShapeOverride(xshape, bop->bcast_mask, bop->keepdims_mask);
                    op.add(bop->x, true);
                    op.add(bop->z, false);
                    op.run();
                }
                else if (matches_optional_op(current_op, op_id_fuse_transpose()))
                {
                    // replace fuse_transpose with transpose
                    auto top = (TransposeOp *)current_op;
                    AclExecutionRunner<TransposeOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->x, true);
                    op.add(top->y, false);
                    op.jt_name = "transpose";

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < top->axes.size(); i++)
                        attr->axes.push_back(top->axes[i]);
                    op.op_attr.reset(attr);

                    op.run();
                }
                else
                {
                    LOGf << "op " << current_op->name() << " not supported";
                }

                for (auto in : current_op->inputs())
                {
                    const int vid = find_internal_var(in);
                    if (vid >= 0 && --var_outdeg[vid] == 0 && var_alloced[vid])
                    {
                        var_alloced[vid] = 0;
                        free_var_mem(in);
                    }
                }
            }
            INTERNAL_ASSERT(total == len) << "ACL fused graph has unresolved dependencies";
            for (size_t vid = 0; vid < internal_vars.size(); ++vid)
            {
                if (var_alloced[vid])
                {
                    var_alloced[vid] = 0;
                    free_var_mem(internal_vars[vid]);
                }
            }
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            // Only an abandoned execution is drained. No SDK/kernel exception
            // is interpreted as permission to run a different backend.
            auto status = aclrtSynchronizeStream(aclstream);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL failure cleanup drain returned %d\n", int(status));
            for (size_t vid = 0; vid < internal_vars.size(); ++vid)
            {
                if (!var_alloced[vid]) continue;
                try { if (internal_vars[vid]->allocator) free_var_mem(internal_vars[vid]); }
                catch (...) { std::fprintf(stderr, "ACL temporary cleanup failed\n"); }
            }
        });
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
        AclExecutionRunner<RandomOpRunner> runner(
            _op->type == ns_uniform ? "RandomUniform" : "RandomNormal");
        auto out = op->output(0);
        const auto rng = reserve_acl_random(out->device_id, out->numel());
        RandomAttr *attr = new RandomAttr();
        attr->seed = rng.seed;
        attr->offset = rng.offset;
        runner.jt_name = "random";
        runner.op_attr.reset(attr);

        runner.add(out, false);
        runner.run();
    }

    static unordered_map<string, std::function<void(Op *)>> acl_ops = {
        {"getitem", exec_native_acl_getitem},
        {"setitem", [](Op *op)
         {
             exec_native_acl_setitem(op);
             const int dev = acl_runtime_current_device();
             for (auto *o : op->outputs())
                 if (o && o->mem_ptr) {
                     const int64 span = o->storage_span_bytes();
                     acl_weight_nz_cache_invalidate(
                         dev, o->mem_ptr, span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(o->size));
                 }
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
             {
                 const int dev = acl_runtime_current_device();
                 for (auto value : _op->new_parameters)
                     if (value && value->mem_ptr) {
                         const int64 span = value->storage_span_bytes();
                         acl_weight_nz_cache_invalidate(
                             dev, value->mem_ptr,
                             span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                     }
                 for (auto value : _op->parameters)
                     if (value && value->mem_ptr) {
                         const int64 span = value->storage_span_bytes();
                         acl_weight_nz_cache_invalidate(
                             dev, value->mem_ptr,
                             span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                     }
                 return;
             }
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
             const int dev = acl_runtime_current_device();
             for (auto value : _op->new_parameters)
                 if (value && value->mem_ptr) {
                     const int64 span = value->storage_span_bytes();
                     acl_weight_nz_cache_invalidate(
                         dev, value->mem_ptr,
                         span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                 }
             for (auto value : _op->parameters)
                 if (value && value->mem_ptr) {
                     const int64 span = value->storage_span_bytes();
                     acl_weight_nz_cache_invalidate(
                         dev, value->mem_ptr,
                         span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                 }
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
             const int dev = acl_runtime_current_device();
             for (auto value : _op->new_parameters)
                 if (value && value->mem_ptr) {
                     const int64 span = value->storage_span_bytes();
                     acl_weight_nz_cache_invalidate(
                         dev, value->mem_ptr,
                         span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                 }
             for (auto value : _op->parameters)
                 if (value && value->mem_ptr) {
                     const int64 span = value->storage_span_bytes();
                     acl_weight_nz_cache_invalidate(
                         dev, value->mem_ptr,
                         span > 0 ? static_cast<size_t>(span) : static_cast<size_t>(value->size));
                 }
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
                 runner.inference_mode = _op->constructed_no_grad;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->bias[0], true);
                 runner.add(_op->c, false);
                 runner.run();
             }
             else if (_op->a->shape.size() == 2)
             {
                 AclExecutionRunner<MatMulOpRunner, false> runner;
                 runner.jt_name = _op->trans_b ? "matmul_trans_1"
                     : _op->trans_a ? "matmul_trans_0" : "matmul";
                 runner.cube_math_type = cube_math_type;
                 runner.inference_mode = _op->constructed_no_grad;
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
                 if (!v || v->size <= 0)
                     return;
                 auto ret = aclrtMemsetAsync(v->mem_ptr, v->size, 0, v->size, aclstream);
                 if (ret != ACL_SUCCESS)
                     throw std::runtime_error(
                         std::string(ctx) + ": aclrtMemsetAsync failed: " + acl_error_to_string(ret));
             };
             if (!_op->dout->num || !_op->x->num)
             {
                 zero_var(_op->dx, "mapped_conv2d_bwd(dx)");
                 zero_var(_op->dw, "mapped_conv2d_bwd(dw)");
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
             if (_op->normalized_shape.size() == 1
                 && try_run_ascendc_layer_norm_fwd(
                     _op->x, nullptr, _op->weight, _op->bias,
                     _op->y, _op->mean, _op->rstd, nullptr, _op->eps))
                 return;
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
        {"mapped_add_layer_norm", [](Op *op)
         {
             auto *_op = static_cast<MappedAddLayerNormOp *>(op);
             if (!_op->y->num) return;
             const bool need_xout = (_op->mean != nullptr) || _op->x_out->is_result_needed();
             if (_op->normalized_shape.size() == 1
                 && try_run_ascendc_layer_norm_fwd(
                     _op->a, _op->b, _op->weight, _op->bias,
                     _op->y, _op->mean, _op->rstd,
                     need_xout ? _op->x_out : nullptr, _op->eps))
                 return;
             {
                 AclExecutionRunner<BinaryOpRunner> add_runner;
                 add_runner.name = "Add";
                 add_runner.jt_name = "binary";
                 add_runner.add(_op->a, true);
                 add_runner.add(_op->b, true);
                 add_runner.add(_op->x_out, false);
                 add_runner.run();
             }
             AclExecutionRunner<LayerNormOpRunner, false> runner;
             auto *attr = new LayerNormAttr();
             attr->eps = _op->eps;
             attr->size = static_cast<int>(_op->normalized_shape.size());
             attr->normalizedShape.resize(attr->size);
             for (int i = 0; i < attr->size; ++i)
                 attr->normalizedShape[i] = _op->normalized_shape[i];
             runner.jt_name = "layernorm";
             runner.op_attr.reset(attr);
             runner.add(_op->x_out, true);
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
             if (_op->normalized_shape.size() == 1
                 && try_run_ascendc_layer_norm_bwd(
                     _op->dout, _op->x, _op->mean, _op->rstd, _op->weight, dsum_v,
                     _op->dx, _op->dweight, _op->dbias))
                 return;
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
             if (try_run_ascendc_max_pool2d_fwd(
                     _op->x, _op->y, _op->indices, ks, st, pd, dl, _op->ceil_mode))
                 return;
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
             if (try_run_ascendc_max_pool2d_bwd(
                     _op->dout, _op->x, _op->indices, _op->dx, ks, st, pd, dl, _op->ceil_mode))
                 return;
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
                 acl_weight_nz_cache_invalidate(
                     acl_runtime_current_device(), _op->written[i]->mem_ptr,
                     static_cast<size_t>(bytes));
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
             acl_weight_nz_cache_invalidate(
                 acl_runtime_current_device(), _op->out->mem_ptr,
                 static_cast<size_t>(_op->out->size));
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
