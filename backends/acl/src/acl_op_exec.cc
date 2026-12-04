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
#include <cstring>
#include <cstdio>
#include <exception>
#include <mutex>
#include <cmath>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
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
#include "ops/composite/mapped_activation_op.h"
#include "ops/composite/mapped_layer_norm_op.h"
#include "ops/composite/mapped_batch_norm_op.h"
#include "ops/composite/mapped_convolution_op.h"
#include "ops/composite/mapped_pool_op.h"
#include "ops/composite/mapped_cross_entropy_op.h"
#include "ops/composite/mapped_embedding_op.h"
#include "ops/composite/write_back_op.h"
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
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "ops/composite/mapped_atan2_op.h"
#include "ops/composite/mapped_cross_op.h"
#include "ops/composite/mapped_logsumexp_op.h"
#include "ops/composite/mapped_pad_op.h"
#include "ops/composite/mapped_triangular_op.h"
#include <aclnnop/aclnn_atan2.h>
#include <aclnnop/aclnn_avgpool3d.h>
#include <aclnnop/aclnn_avgpool3d_backward.h>
#include <aclnnop/aclnn_constant_pad_nd.h>
#include <aclnnop/aclnn_hardsigmoid.h>
#include <aclnnop/aclnn_hardsigmoid_backward.h>
#include <aclnnop/aclnn_hardswish.h>
#include <aclnnop/aclnn_hardswish_backward_v2.h>
#include <aclnnop/aclnn_hardtanh.h>
#include <aclnnop/aclnn_linalg_cross.h>
#include <aclnnop/aclnn_logsoftmax.h>
#include <aclnnop/aclnn_logsoftmax_backward.h>
#include <aclnnop/aclnn_logsumexp.h>
#include <aclnnop/aclnn_max_pool3d_with_argmax.h>
#include <aclnnop/aclnn_max_pool3d_with_argmax_backward.h>
#include <aclnnop/aclnn_pad2d_backward.h>
#include <aclnnop/aclnn_reflection_pad1d.h>
#include <aclnnop/aclnn_reflection_pad1d_backward.h>
#include <aclnnop/aclnn_reflection_pad2d.h>
#include <aclnnop/aclnn_reflection_pad3d.h>
#include <aclnnop/aclnn_reflection_pad3d_backward.h>
#include <aclnnop/aclnn_replication_pad1d.h>
#include <aclnnop/aclnn_replication_pad1d_backward.h>
#include <aclnnop/aclnn_replication_pad2d.h>
#include <aclnnop/aclnn_replication_pad3d.h>
#include <aclnnop/aclnn_replication_pad3d_backward.h>
#include <aclnnop/aclnn_tril.h>
#include <aclnnop/aclnn_triu.h>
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
        static AclScalarHostCache cache;
        return cache;
    }

    const void *persistent_acl_scalar_data(const void *data, size_t size)
    {
        return scalar_host_cache().get(data, size);
    }

    void acl_scalar_cache_release_retired()
    {
        scalar_host_cache().release_retired();
    }

    static const std::pair<NanoString, const char *> pointwise_names[] = {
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
        int previous_mode;
        FusedOp *fused = nullptr;
        FusedOpContext *context = nullptr;
        loop_options_t tuned;
        loop_options_t *options = nullptr;

    public:
        AclCpuFallbackScope(const AclCpuFallbackScope &) = delete;
        AclCpuFallbackScope &operator=(const AclCpuFallbackScope &) = delete;

        explicit AclCpuFallbackScope(Op *op)
            : previous_mode(runtime_device_state().use_cuda)
        {
            if (op->name() == string("fused"))
            {
                fused = static_cast<FusedOp *>(op);
                context = fused->context;
                tuned = fused->loop_options_tuned;
                options = fused->loop_options;
            }
            runtime_device_state().use_cuda = 0;
        }

        ~AclCpuFallbackScope()
        {
            if (fused)
            {
                fused->context = context;
                fused->loop_options_tuned.swap(tuned);
                fused->loop_options = options;
            }
            runtime_device_state().use_cuda = previous_mode;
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
            run(entry);
        }

        void run(AclOpRegistry::const_iterator entry)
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
        for (auto v : op->inputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, runtime_executor().allocator);
            }
        }
        for (auto v : op->outputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, runtime_executor().allocator);
            }
        }
        op->do_run();
    }

    enum class Primitive { Binary, Unary, Reduce, Expand, Ternary, Contiguous, Transpose, Array, Unknown };

    static Primitive primitive(Op *op)
    {
        const char *name = op->name();
        if (!std::strcmp(name, "binary")) return Primitive::Binary;
        if (!std::strcmp(name, "unary")) return Primitive::Unary;
        if (!std::strcmp(name, "reduce")) return Primitive::Reduce;
        if (!std::strcmp(name, "broadcast_to")) return Primitive::Expand;
        if (!std::strcmp(name, "ternary")) return Primitive::Ternary;
        if (!std::strcmp(name, "contiguous")) return Primitive::Contiguous;
        if (!std::strcmp(name, "fuse_transpose")) return Primitive::Transpose;
        if (!std::strcmp(name, "array")) return Primitive::Array;
        return Primitive::Unknown;
    }

    // The ACL registry is immutable. Index its entries once rather than
    // hashing a variant and its spelling during every native dispatch.
    struct PrimitiveLaunch
    {
        const char *name = nullptr;
        AclOpRegistry::const_iterator entry;
    };

    struct PrimitiveLaunchers
    {
        PrimitiveLaunch pointwise[ns_max_size], reductions[ns_max_size];
        PrimitiveLaunch fixed[int(Primitive::Unknown) + 1];
        PrimitiveLaunch logical_and, logical_or, logical_xor, not_equal;

        PrimitiveLaunchers()
        {
            auto lookup = [](const char *name) -> PrimitiveLaunch {
                return {name, acl_op_registry().find(name)};
            };
            for (auto &item : pointwise_names)
                pointwise[item.first.index()] = lookup(item.second);
            reductions[ns_add.index()] = lookup("ReduceSum");
            reductions[ns_mean.index()] = lookup("ReduceMean");
            reductions[ns_maximum.index()] = lookup("ReduceMax");
            reductions[ns_minimum.index()] = lookup("ReduceMin");
            reductions[ns_multiply.index()] = lookup("ReduceProd");
            fixed[int(Primitive::Contiguous)] = lookup("Cast");
            fixed[int(Primitive::Ternary)] = lookup("Select");
            fixed[int(Primitive::Expand)] = lookup("Expand");
            fixed[int(Primitive::Transpose)] = lookup("Transpose");
            logical_and = lookup("LogicalAnd");
            logical_or = lookup("LogicalOr");
            logical_xor = lookup("LogicalXor");
            not_equal = lookup("NotEqual");
        }

        const PrimitiveLaunch &get(Op *op, Primitive kind) const
        {
            if (kind == Primitive::Binary)
            {
                auto *binary = static_cast<BinaryOp *>(op);
                if (binary->x->dtype() == ns_bool && binary->y->dtype() == ns_bool)
                {
                    if (op->ns == ns_subtract) return not_equal;
                    if (op->ns == ns_bitwise_or) return logical_or;
                    if (op->ns == ns_bitwise_and) return logical_and;
                    if (op->ns == ns_bitwise_xor) return logical_xor;
                }
            }
            if (kind == Primitive::Binary || kind == Primitive::Unary)
                return pointwise[op->ns.index()];
            if (kind == Primitive::Reduce) return reductions[op->ns.index()];
            return fixed[int(kind)];
        }
    };

    static bool acl_has_dtype(NanoString dtype)
    {
        return dtype == ns_bfloat16 || dtype == ns_float32 || dtype == ns_float16
            || dtype == ns_int64 || dtype == ns_int32 || dtype == ns_int8
            || dtype == ns_int16 || dtype == ns_uint8 || dtype == ns_uint16
            || dtype == ns_uint32 || dtype == ns_bool || dtype == ns_complex64;
    }

    struct SequenceNode
    {
        Primitive kind;
        AclOpRegistry::const_iterator entry;
        Var *scalar_input = nullptr;
        aclScalar *scalar = nullptr;
        NanoString scalar_op;
    };

    static string prepare_node(Op *op, SequenceNode &node)
    {
        node.kind = primitive(op);
        if (node.kind == Primitive::Array) return {};
        static const PrimitiveLaunchers launchers;
        const auto &launch = launchers.get(op, node.kind);
        if (!launch.name) return string("unregistered fused operator variant: ") + op->name() + "/" + op->ns.to_cstring();
        node.entry = launch.entry;
        if (node.entry == acl_op_registry().end()) return string("unregistered ACL launcher: ") + launch.name;
        const auto &name = node.entry->first;
        using Query = AclOpFunctions::QueryKind;
        if (node.kind == Primitive::Unary || node.kind == Primitive::Contiguous)
            INTERNAL_ASSERT(node.entry->second.supports(name == "Cast" ? Query::Cast : Query::Unary));
        if (node.kind == Primitive::Binary)
            INTERNAL_ASSERT(node.entry->second.supports(name == "Add" || name == "Sub" ? Query::Add : Query::Binary));
        for (auto *input : op->inputs())
            if (!acl_has_dtype(input->dtype())) return name + " does not support input dtype " + input->dtype().to_cstring();
        for (auto *output : op->outputs())
            if (!acl_has_dtype(output->dtype())) return name + " does not support output dtype " + output->dtype().to_cstring();
        if ((name == "Add" || name == "Sub") && op->input(0)->dtype() == ns_complex64)
            return name + " has no complex alpha-scalar implementation";
        return {};
    }

    static NanoVector aligned_shape(BroadcastToOp *op)
    {
        NanoVector shape;
        for (size_t i = 0; i < op->z->shape.size(); ++i)
            shape.push_back((op->bcast_mask & (1u << i)) ? 1 : op->z->shape[i]);
        return shape;
    }

    struct SequenceValue
    {
        BroadcastToOp *broadcast = nullptr;
        ArrayOp *constant = nullptr;
        NanoVector shape;
        int uses = 0;
        bool allocated = false;
        bool kept = false;
    };

    struct SequenceValues
    {
        FusedOp *fused;
        SmallVector<SequenceValue, 32> values;

        explicit SequenceValues(FusedOp *fused) : fused(fused) { values.resize(fused->vars.size()); }
        SequenceValue &operator[](Var *v) { return values[fused->var_index.get(v)]; }
        Var *storage(Var *v)
        {
            auto *broadcast = (*this)[v].broadcast;
            return broadcast ? broadcast->x : v;
        }
    };

    // Keep the join of the compact shapes equal to the declared output. Two
    // constants explicitly expanded along the same axis cannot both lose it.
    static bool can_broadcast(Op *op, Primitive kind, SequenceValues &values)
    {
        if (kind != Primitive::Binary && kind != Primitive::Ternary) return false;
        auto *out = op->output(0);
        if (!out->num || out->shape.size() > 8 || !acl_foldable_dtype(out->dtype())) return false;
        unsigned covered = 0;
        const int count = kind == Primitive::Binary ? 2 : 3;
        for (int slot = 0; slot < count; ++slot)
        {
            auto *v = op->input(slot);
            if (!acl_foldable_dtype(v->dtype())) return false;
            const auto &state = values[v];
            const auto &shape = state.broadcast ? state.shape : v->shape;
            if (shape.size() > out->shape.size()) return false;
            int lead = int(out->shape.size() - shape.size());
            for (size_t i = 0; i < out->shape.size(); ++i)
                if (out->shape[i] == 1 || (int(i) >= lead && shape[i-lead] == out->shape[i]))
                    covered |= 1u << i;
        }
        return covered == (1u << out->shape.size()) - 1;
    }

    // Scalar arguments can outlive dispatch, including in recorded graphs.
    // Keep a bounded set of immutable typed values. On saturation a new value
    // takes the ordinary broadcast tensor path without evicting live scalars.
    static aclScalar *constant_scalar(aclDataType dtype, uint64_t bits)
    {
        struct Cache {
            std::mutex mutex;
            struct Value { uint64_t bits; aclScalar *scalar; };
            std::map<std::pair<aclDataType, uint64_t>, Value> entries;
            ~Cache() { for (const auto &item : entries) aclDestroyScalar(item.second.scalar); }
        };
        static Cache cache;
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto key = std::make_pair(dtype, bits);
        auto it = cache.entries.lower_bound(key);
        if (it != cache.entries.end() && it->first == key) return it->second.scalar;
        if (cache.entries.size() >= 256) return nullptr;
        it = cache.entries.emplace_hint(it, key, Cache::Value{bits, nullptr});
        it->second.scalar = aclCreateScalar(&it->second.bits, dtype);
        if (!it->second.scalar)
        {
            cache.entries.erase(it);
            LOGf << "Failed to create ACL scalar";
        }
        return it->second.scalar;
    }

    static void plan_scalar(BinaryOp *op, SequenceValues &values, SequenceNode &node)
    {
        if (!op->z->num || op->z->shape.size() > 8 || op->x == op->y) return;
        // Scalar and tensor overloads have distinct promotion rules. Retain
        // the tensor overload whenever the operands differ in dtype.
        auto dtype = op->x->dtype();
        if (dtype != op->y->dtype() || !acl_foldable_dtype(dtype)) return;
        for (Var *input : {op->y, op->x})
        {
            auto *constant = values[values.storage(input)].constant;
            if (!constant) continue;
            auto *tensor = input == op->x ? op->y : op->x;
            if (values[tensor].broadcast || tensor->shape != op->z->shape) continue;
            NanoString ns = op->ns;
            if (dtype == ns_bool && ns == ns_subtract) ns = ns_not_equal;
            bool left = input == op->x;
            if (ns == ns_divide && !dtype.is_float()) continue;
            if (ns == ns_divide && left)
            {
                // CANN has no scalar/tensor Div. Its FP32 reciprocal implements
                // the exact 1/x adjoint used by mean cross entropy.
                if (dtype != ns_float32 || *constant->ptr<float>() != 1.f) continue;
                node.scalar_op = ns_divide;
                node.scalar_input = input;
                return;
            }
            if (left)
            {
                if (ns == ns_less) ns = ns_greater;
                else if (ns == ns_greater) ns = ns_less;
                else if (ns == ns_less_equal) ns = ns_greater_equal;
                else if (ns == ns_greater_equal) ns = ns_less_equal;
            }
            if (!(ns == ns_add || ns == ns_subtract || ns == ns_multiply || ns == ns_divide ||
                  ns == ns_less || ns == ns_greater || ns == ns_less_equal || ns == ns_greater_equal ||
                  ns == ns_equal || ns == ns_not_equal)) continue;
            uint64_t bits = 0;
            std::memcpy(&bits, constant->ptr<void>(), constant->output->dsize());
            if (ns == ns_divide && dtype == ns_float32)
            {
                float value;
                std::memcpy(&value, &bits, sizeof(value));
                int exponent;
                if (std::frexp(value, &exponent) == 0.5f && exponent >= -125 && exponent <= 127)
                {
                    float reciprocal = std::ldexp(1.f, 1-exponent);
                    std::memcpy(&bits, &reciprocal, sizeof(reciprocal));
                    ns = ns_multiply;
                }
            }
            node.scalar = constant_scalar(get_dtype(dtype), bits);
            if (node.scalar)
            {
                node.scalar_op = ns;
                node.scalar_input = input;
            }
            return;
        }
    }

    static void execute_node(Op *current_op, const SequenceNode &node, SequenceValues *values)
    {
        LOGvv << "ACL sequence launch" << current_op->name() << (node.scalar_input ? "scalar" : "tensor");
        auto add_input = [&](BaseOpRunner &runner, Var *v) {
            if (v == node.scalar_input) return;
            if (values && (*values)[v].broadcast)
                runner.add_broadcast_input((*values)[v].broadcast->x, (*values)[v].shape);
            else
                runner.add(v, true);
        };
        if (node.kind == Primitive::Contiguous)
        {
            AclExecutionRunner<UnaryOpRunner> runner;
            runner.add(current_op->inputs().front(), true);
            runner.add(current_op->outputs().front(), false);
            runner.name = node.entry->first;
            runner.jt_name = current_op->name();
            runner.run(node.entry);
        }
        else if (node.kind == Primitive::Unary)
        {
            auto *uop = static_cast<UnaryOp *>(current_op);
            AclExecutionRunner<UnaryOpRunner> op;
            op.add(uop->x, true);
            op.add(uop->y, false);
            op.name = node.entry->first;
            op.jt_name = uop->name();
            op.run(node.entry);
        }
        else if (node.kind == Primitive::Binary)
        {
            auto *bop = static_cast<BinaryOp *>(current_op);
            AclExecutionRunner<BinaryOpRunner> op;
            op.scalar = node.scalar;
            op.scalar_op = node.scalar_op;
            op.scalar_left = node.scalar_input == bop->x;
            add_input(op, bop->x);
            add_input(op, bop->y);
            op.add(bop->z, false);
            op.name = node.entry->first;
            op.jt_name = bop->name();
            op.run(node.entry);
        }
        else if (node.kind == Primitive::Ternary)
        {
            auto *top = static_cast<TernaryOp *>(current_op);
            AclExecutionRunner<TernaryOpRunner> op;
            op.name = node.entry->first;
            add_input(op, top->cond);
            add_input(op, top->x);
            add_input(op, top->y);
            op.add(top->z, false);
            op.run(node.entry);
        }
        else if (node.kind == Primitive::Array)
        {
            auto *aop = static_cast<ArrayOp *>(current_op);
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
        else if (node.kind == Primitive::Reduce)
        {
            auto *rop = static_cast<ReduceOp *>(current_op);
            AclExecutionRunner<ReduceOpRunner> op;
            op.name = node.entry->first;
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

            op.reduce_mask = rop->reduce_mask;
            op.keepdims = rop->x->shape.size() == rop->y->shape.size();
            op.add(rop->y, false);
            op.run(node.entry);
        }
        else if (node.kind == Primitive::Expand)
        {
            auto *bop = static_cast<BroadcastToOp *>(current_op);
            AclExecutionRunner<ExpandOpRunner> op;
            op.name = node.entry->first;
            op.jt_name = "expand";
            auto shape = aligned_shape(bop);
            op.add_broadcast_input(bop->x, shape);
            op.add(bop->z, false);
            op.run(node.entry);
        }
        else if (node.kind == Primitive::Transpose)
        {
            auto *top = static_cast<TransposeOp *>(current_op);
            AclExecutionRunner<TransposeOpRunner> op;
            op.name = node.entry->first;
            op.add(top->x, true);
            op.add(top->y, false);
            op.jt_name = "transpose";

            op.set_axes(top->axes);
            op.run(node.entry);
        }
        else
        {
            LOGf << "op " << current_op->name() << " not supported";
        }
    }

    static void exec_single_node(Op *owner, Op *current_op)
    {
        SequenceNode node;
        Var *allocated = nullptr;
        dispatch_acl_checked(prepare_node(current_op, node), [&] {
            for (auto *v : current_op->inputs())
                ASSERT(v->mem_ptr) << "current fused operator input is not allocated:" << current_op->name() << v;
            auto *out = current_op->output(0);
            if (!out->mem_ptr)
            {
                INTERNAL_ASSERT(out->alloc(runtime_executor().allocator));
                allocated = out;
            }
            execute_node(current_op, node, nullptr);
        }, [&](const string &reason) { fallback_cpu(owner, reason); }, [&] {
            aclrtSynchronizeStream(aclstream);
            if (allocated && allocated->allocator) free_var_mem(allocated);
        });
    }

    static void exec_acl_sequence(FusedOp *fused)
    {
        const auto &ops = fused->ops;
        if (ops.size() == 1) return exec_single_node(fused, ops.front());
        SmallVector<SequenceNode, 16> nodes;
        nodes.resize(ops.size());
        SequenceValues values(fused);
        const bool fold = acl_910b_broadcast();
        for (size_t i = 0; i < ops.size(); ++i)
        {
            auto *op = ops[i];
            auto &node = nodes[i];
            auto unsupported = prepare_node(op, node);
            if (!unsupported.empty()) return fallback_cpu(fused, unsupported);
            auto *out = op->output(0);
            const int index = fused->var_index.get(out);
            auto &state = values.values[index];
            state.kept = fused->vars[index].type != 1;
            if (!fold || state.kept || out->mem_ptr) continue;
            if (node.kind == Primitive::Array && out->num == 1)
            {
                auto *array = static_cast<ArrayOp *>(op);
                if (array->host_value_known()) state.constant = array;
            }
            if (node.kind == Primitive::Expand)
            {
                auto *bop = static_cast<BroadcastToOp *>(op);
                if (bop->x->is_contiguous() && out->num && out->shape.size() <= 8)
                {
                    state.broadcast = bop;
                    state.shape = aligned_shape(bop);
                }
            }
        }
        for (size_t i = 0; i < ops.size(); ++i)
        {
            auto *op = ops[i];
            for (auto *v : op->inputs())
                if (values[v].broadcast && !can_broadcast(op, nodes[i].kind, values))
                    values[v].broadcast = nullptr;
        }
        // ExecPlan topologically sorts the shared prefix and the segment.
        // Count physical reads after folding so a producer's buffer survives
        // through every consumer of its folded broadcast.
        for (size_t i = 0; i < ops.size(); ++i)
        {
            auto *op = ops[i];
            if (values[op->output(0)].broadcast) continue;
            if (fold && nodes[i].kind == Primitive::Binary)
                plan_scalar(static_cast<BinaryOp *>(op), values, nodes[i]);
            for (auto *v : op->inputs())
                if (v != nodes[i].scalar_input) ++values[values.storage(v)].uses;
        }
        dispatch_acl_checked({}, [&] {
            for (size_t i = 0; i < ops.size(); ++i)
            {
                auto *current_op = ops[i];
                auto *out = current_op->output(0);
                auto &state = values[out];
                auto &node = nodes[i];
                if (state.broadcast || (state.constant && !state.uses)) continue;
                for (auto *v : current_op->inputs())
                    ASSERT(v == node.scalar_input || values.storage(v)->mem_ptr)
                        << "current fused operator input is not allocated:" << current_op->name() << v;
                if (!out->mem_ptr)
                {
                    INTERNAL_ASSERT(out->alloc(runtime_executor().allocator));
                    state.allocated = true;
                }
                execute_node(current_op, node, &values);
                for (auto *v : current_op->inputs())
                {
                    if (v == node.scalar_input) continue;
                    auto *storage = values.storage(v);
                    auto &input = values[storage];
                    if (--input.uses == 0 && input.allocated && !input.kept)
                    {
                        free_var_mem(storage);
                        input.allocated = false;
                    }
                }
                if (!state.uses && state.allocated && !state.kept)
                {
                    free_var_mem(out);
                    state.allocated = false;
                }
            }
        }, [&](const string &reason) { fallback_cpu(fused, reason); }, [&] {
            auto status = aclrtSynchronizeStream(aclstream);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL failure cleanup drain returned %d\n", int(status));
            for (auto &info : fused->vars)
            {
                if (!values[info.var].allocated || !info.var->allocator) continue;
                try { free_var_mem(info.var); }
                catch (...) { std::fprintf(stderr, "ACL temporary cleanup failed\n"); }
            }
        });
    }

    void exec_fused_acl(Op *op)
    {
        auto *fused = static_cast<FusedOp *>(op);
        if (exec_fused_ascendc(fused)) return;
        exec_acl_sequence(fused);
    }

    static void exec_single_acl(Op *op)
    {
        exec_single_node(op, op);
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


    // Both phases store their arguments in the vendor signature's order.
    // Control edges inserted by the executor are never tensor descriptors.
    template<class Runner, class NeuralOp>
    static void launch_neural(Runner &runner, NeuralOp *op)
    {
        runner.jt_name = op->name();
        for (Var *v : op->operands) runner.add(v, true);
        for (Var *v : op->results) runner.add(v, false);
        runner.run();
    }

    template<class Forward, class Backward, class NeuralOp, class Configure>
    static void launch_neural_pair(NeuralOp *op, Configure configure)
    {
        if (op->backward) {
            AclExecutionRunner<Backward, false> runner;
            configure(runner);
            launch_neural(runner, op);
        } else {
            AclExecutionRunner<Forward, false> runner;
            configure(runner);
            launch_neural(runner, op);
        }
    }

    static std::vector<int64_t> acl_dimensions(const NanoVector &shape)
    {
        std::vector<int64_t> dims(shape.size());
        for (int i = 0; i < shape.size(); ++i) dims[i] = shape[i];
        return dims;
    }

    // Typed queries share the normal scratch, stride descriptors, workspace
    // and capture-aware launch lifecycle with the existing native runners.
    template<class Query>
    struct MappedQueryRunner : BaseOpRunner {
        Query query;
        AclOpFunctions::Execute execute;
        MappedQueryRunner(const char* name, Query query, AclOpFunctions::Execute execute)
            : BaseOpRunner(name), query(query), execute(execute) {}
        void executeOp(AclOpRegistry::const_iterator&) override {
            auto status = query(inputTensors, outputTensors, &workspaceSize, &executor);
            launch(status, execute);
        }
    };

    template<class Query>
    static void launch_mapped_query(const char* name, const vector<Var*>& inputs, Var* output,
                                    Query query, AclOpFunctions::Execute execute) {
        if (!output->num) return;
        auto first_output = [&](auto& in, auto& out, auto* size, auto** executor) {
            return query(in, out[0], size, executor);
        };
        AclExecutionRunner<MappedQueryRunner<decltype(first_output)>, false> runner(name, first_output, execute);
        runner.jt_name = name;
        for (auto* input : inputs) runner.add(input, true);
        runner.add(output, false);
        runner.run();
    }

    static void exec_mapped_atan2(Op* base) {
        auto* op = static_cast<MappedAtan2Op*>(base);
        launch_mapped_query(op->name(), {op->y, op->x}, op->result,
            [&](auto& inputs, auto* out, auto* size, auto** executor) {
                return aclnnAtan2GetWorkspaceSize(inputs[0], inputs[1], out, size, executor);
            }, aclnnAtan2);
    }

    static void exec_mapped_logsumexp(Op* base) {
        auto* op = static_cast<MappedLogsumexpOp*>(base);
        auto axes = acl_dimensions(op->axes);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> dims(
            aclCreateIntArray(axes.data(), axes.size()), aclDestroyIntArray);
        CHECK(dims) << "failed to create logsumexp dimensions";
        launch_mapped_query(op->name(), {op->input}, op->result,
            [&](auto& inputs, auto* out, auto* size, auto** executor) {
                return aclnnLogSumExpGetWorkspaceSize(inputs[0], dims.get(), true, out, size, executor);
            }, aclnnLogSumExp);
    }

    static void exec_mapped_cross(Op* base) {
        auto* op = static_cast<MappedCrossOp*>(base);
        launch_mapped_query(op->name(), {op->a, op->b}, op->result,
            [&](auto& inputs, auto* out, auto* size, auto** executor) {
                return aclnnLinalgCrossGetWorkspaceSize(inputs[0], inputs[1], op->axis, out, size, executor);
            }, aclnnLinalgCross);
    }

    static void exec_mapped_triangular(Op* base) {
        auto* op = static_cast<MappedTriangularOp*>(base);
        auto query = op->upper ? aclnnTriuGetWorkspaceSize : aclnnTrilGetWorkspaceSize;
        auto execute = op->upper ? aclnnTriu : aclnnTril;
        // The mask is constant beyond these bounds. Clamp in 64 bits before
        // handing the offset to device kernels with narrower index arithmetic.
        const auto& shape = op->input->shape;
        int64 diagonal = std::max(-shape[shape.size()-2], std::min(op->diagonal, shape[shape.size()-1]));
        launch_mapped_query(op->name(), {op->input}, op->result,
            [&](auto& inputs, auto* out, auto* size, auto** executor) {
                return query(inputs[0], diagonal, out, size, executor);
            }, execute);
    }

    static void exec_mapped_pad(Op* base) {
        auto* op = static_cast<MappedPadOp*>(base);
        auto widths = acl_dimensions(op->widths);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> pad(
            aclCreateIntArray(widths.data(), widths.size()), aclDestroyIntArray);
        CHECK(pad) << "failed to create padding descriptor";
        if (op->mode == "constant") {
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> value(
                (op->result->dtype().is_int() ? aclCreateScalar(&op->integer_value, ACL_INT64) :
                 aclCreateScalar(&op->value, ACL_DOUBLE)), aclDestroyScalar);
            CHECK(value) << "failed to create padding scalar";
            launch_mapped_query(op->name(), op->operands, op->result,
                [&](auto& inputs, auto* out, auto* size, auto** executor) {
                    return aclnnConstantPadNdGetWorkspaceSize(inputs[0], pad.get(), value.get(), out, size, executor);
                }, aclnnConstantPadNd);
            return;
        }
        const auto dim = widths.size() / 2 - 1;
        const bool reflect = op->mode == "reflect";
        if (op->backward) {
            using Query = decltype(&aclnnReflectionPad1dBackwardGetWorkspaceSize);
            static constexpr Query queries[][3] = {
                {aclnnReplicationPad1dBackwardGetWorkspaceSize, aclnnReplicationPad2dBackwardGetWorkspaceSize, aclnnReplicationPad3dBackwardGetWorkspaceSize},
                {aclnnReflectionPad1dBackwardGetWorkspaceSize, aclnnReflectionPad2dBackwardGetWorkspaceSize, aclnnReflectionPad3dBackwardGetWorkspaceSize}};
            static constexpr AclOpFunctions::Execute execute[][3] = {
                {aclnnReplicationPad1dBackward, aclnnReplicationPad2dBackward, aclnnReplicationPad3dBackward},
                {aclnnReflectionPad1dBackward, aclnnReflectionPad2dBackward, aclnnReflectionPad3dBackward}};
            const Query query = queries[reflect][dim];
            launch_mapped_query(op->name(), op->operands, op->result,
                [query, &pad](auto& inputs, auto* out, auto* size, auto** executor) {
                    return query(inputs[0], inputs[1], pad.get(), out, size, executor);
                }, execute[reflect][dim]);
        } else {
            using Query = decltype(&aclnnReflectionPad1dGetWorkspaceSize);
            static constexpr Query queries[][3] = {
                {aclnnReplicationPad1dGetWorkspaceSize, aclnnReplicationPad2dGetWorkspaceSize, aclnnReplicationPad3dGetWorkspaceSize},
                {aclnnReflectionPad1dGetWorkspaceSize, aclnnReflectionPad2dGetWorkspaceSize, aclnnReflectionPad3dGetWorkspaceSize}};
            static constexpr AclOpFunctions::Execute execute[][3] = {
                {aclnnReplicationPad1d, aclnnReplicationPad2d, aclnnReplicationPad3d},
                {aclnnReflectionPad1d, aclnnReflectionPad2d, aclnnReflectionPad3d}};
            const Query query = queries[reflect][dim];
            launch_mapped_query(op->name(), op->operands, op->result,
                [query, &pad](auto& inputs, auto* out, auto* size, auto** executor) {
                    return query(inputs[0], pad.get(), out, size, executor);
                }, execute[reflect][dim]);
        }
    }

    static void exec_mapped_activation(Op *base)
    {
        auto *op = static_cast<MappedActivationOp *>(base);
        if (op->kind == "gelu") {
            launch_neural_pair<GeluOpRunner, GeluBackwardOpRunner>(op, [&](auto &runner) {
                auto attr = std::make_unique<GeluAttr>();
                attr->approximate = op->option;
                runner.op_attr = move(attr);
            });
        } else if (op->kind == "silu") {
            if (!op->results[0]->num) return;
            launch_neural_pair<SiLUOpRunner, SiLUBackwardOpRunner>(op, [](auto&) {});
        } else if (op->kind == "softmax") {
            launch_neural_pair<SoftmaxOpRunner, SoftmaxBackwardOpRunner>(op, [&](auto &runner) {
                auto attr = std::make_unique<SoftmaxAttr>();
                attr->dim = op->option;
                runner.op_attr = move(attr);
            });
        } else if (op->kind == "log_softmax") {
            if (op->backward) {
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        return aclnnLogSoftmaxBackwardGetWorkspaceSize(inputs[0], inputs[1], op->option, out, size, executor);
                    }, aclnnLogSoftmaxBackward);
            } else {
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        return aclnnLogSoftmaxGetWorkspaceSize(inputs[0], op->option, out, size, executor);
                    }, aclnnLogSoftmax);
            }
        } else if (op->kind == "hardswish" || op->kind == "hardsigmoid") {
            const bool swish = op->kind == "hardswish";
            if (op->backward) {
                auto query = swish ? aclnnHardswishBackwardV2GetWorkspaceSize : aclnnHardsigmoidBackwardGetWorkspaceSize;
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        return query(inputs[0], inputs[1], out, size, executor);
                    }, swish ? aclnnHardswishBackwardV2 : aclnnHardsigmoidBackward);
            } else {
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        if (swish) return aclnnHardswishGetWorkspaceSize(inputs[0], out, size, executor);
                        return aclnnHardsigmoidGetWorkspaceSize(inputs[0], out, size, executor);
                    }, swish ? aclnnHardswish : aclnnHardsigmoid);
            }
        } else if (op->kind == "hardtanh" && op->backward) {
            // Saved x contributes a zero Hessian. Only the mask, zero and
            // incoming cotangent are needed by the device selection.
            launch_mapped_query(op->name(), {op->operands[2], op->operands[3], op->operands[0]}, op->results[0],
                [&](auto& inputs, auto* out, auto* size, auto** executor) {
                    return aclnnSWhereGetWorkspaceSize(inputs[0], inputs[1], inputs[2], out, size, executor);
                }, aclnnSWhere);
        } else if (op->kind == "hardtanh") {
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> first(aclCreateScalar(&op->first, ACL_DOUBLE), aclDestroyScalar);
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> second(aclCreateScalar(&op->second, ACL_DOUBLE), aclDestroyScalar);
            CHECK(first && second) << "failed to create activation parameters";
            launch_mapped_query(op->name(), op->operands, op->results[0],
                [&](auto& inputs, auto* out, auto* size, auto** executor) {
                    return aclnnHardtanhGetWorkspaceSize(inputs[0], first.get(), second.get(), out, size, executor);
                }, aclnnHardtanh);
        } else if (op->backward) {
            AclExecutionRunner<LeakyReLUBackwardOpRunner, false> runner;
            auto attr = std::make_unique<LeakyReluAttr>();
            attr->negativeSlope = 0;
            attr->selfIsResult = false;
            runner.op_attr = move(attr);
            launch_neural(runner, op);
        } else {
            AclExecutionRunner<UnaryOpRunner> runner;
            runner.name = "ReLU";
            launch_neural(runner, op);
        }
    }

    static void exec_mapped_layer_norm(Op *base)
    {
        auto *op = static_cast<MappedLayerNormOp *>(base);
        launch_neural_pair<LayerNormOpRunner, LayerNormBackwardOpRunner>(op, [&](auto &runner) {
            auto attr = std::make_unique<LayerNormAttr>();
            attr->eps = op->eps;
            attr->normalizedShape = acl_dimensions(op->normalized_shape);
            attr->size = attr->normalizedShape.size();
            runner.op_attr = move(attr);
        });
    }

    static void exec_mapped_batch_norm(Op *base)
    {
        auto *op = static_cast<MappedBatchNormOp *>(base);
        launch_neural_pair<BatchNormOpRunner, BatchNormBackwardOpRunner>(op, [&](auto &runner) {
            auto attr = std::make_unique<BatchNormAttr>();
            attr->is_train = op->training;
            attr->momentum = op->momentum;
            attr->eps = op->eps;
            runner.op_attr = move(attr);
        });
    }

    static void exec_mapped_convolution(Op *base)
    {
        auto *op = static_cast<MappedConvolutionOp *>(base);
        if (op->output_padding.size() && !op->operands[op->backward ? 1 : 0]->num) {
            // An empty batch contributes an empty sum to every weight and
            // bias gradient. CANN convolution requires a nonempty batch.
            for (auto* out : op->results) {
                if (!out->size) continue;
                auto ret = aclrtMemsetAsync(out->mem_ptr, out->size, 0, out->size, aclstream);
                CHECK(ret == ACL_SUCCESS) << "empty convolution gradient fill failed" << ret;
            }
            if (runtime_device_state().sync_run) CHECK(aclrtSynchronizeStream(aclstream) == ACL_SUCCESS);
            return;
        }
        launch_neural_pair<Conv2dOpRunner, Conv2dBackwardOpRunner>(op, [&](auto &runner) {
            auto attr = std::make_unique<ConvAttr>();
            attr->group = op->groups;
            attr->convStrides = acl_dimensions(op->stride);
            attr->convPads = acl_dimensions(op->padding);
            attr->convDilations = acl_dimensions(op->dilation);
            attr->is_transposed = op->output_padding.size() != 0;
            if (attr->is_transposed) attr->convOutPads = acl_dimensions(op->output_padding);
            else attr->convOutPads.assign(op->stride.size(), 0);
            runner.cube_math_type = op->hf32;
            runner.op_attr = move(attr);
        });
    }

    // Vendor pool values can lose the sign of the first winning zero. The
    // int32 indices retain that winner (including PyTorch's last NaN). Read
    // its original bits on device, using the same spatial index for the VJP.
    class PoolWinnerRunner : public BaseOpRunner {
        void describe(Var* v, aclTensor** tensor) {
            CHECK(v->is_contiguous());
            int64_t planes = v->shape[0] * v->shape[1];
            std::vector<int64_t> shape{planes, v->num / planes};
            CHECK(AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                   get_dtype(v->dtype()), tensor) == ACL_SUCCESS);
        }
    public:
        PoolWinnerRunner() : BaseOpRunner("PoolWinner") {}
        void setupInputDesc() override {
            inputTensors.assign(2, nullptr);
            describe(in_[0], &inputTensors[0]);
            describe(in_[1], &inputTensors[1]);
        }
        void setupOutputDesc() override {
            outputTensors.assign(1, nullptr);
            describe(out_[0], &outputTensors[0]);
        }
        void executeOp(AclOpRegistry::const_iterator&) override {
            auto status = aclnnGatherGetWorkspaceSize(inputTensors[0], 1, inputTensors[1],
                                                       outputTensors[0], &workspaceSize, &executor);
            launch(status, aclnnGather);
        }
    };

    static void gather_pool_winners(MappedPoolOp* op) {
        AclExecutionRunner<PoolWinnerRunner, false> runner;
        runner.jt_name = op->name();
        runner.add(op->operands[0], true);
        runner.add(op->gather_only() ? op->operands[1] : op->results[1], true);
        runner.add(op->results[0], false);
        runner.run();
    }

    static void exec_mapped_pool(Op *base)
    {
        auto *op = static_cast<MappedPoolOp *>(base);
        if (!op->results[0]->num) return;
        if (op->gather_only()) {
            gather_pool_winners(op);
            return;
        }
        if (op->kernel.size() == 3 || op->indexed_values) {
            auto int_array = [](const NanoVector& shape) {
                auto dims = acl_dimensions(shape);
                std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> result(
                    aclCreateIntArray(dims.data(), dims.size()), aclDestroyIntArray);
                CHECK(result) << "failed to create pooling dimensions";
                return result;
            };
            auto kernel = int_array(op->kernel), stride = int_array(op->stride), padding = int_array(op->padding);
            if (op->maximum) {
                const bool volume = op->kernel.size() == 3;
                auto dilation = int_array(volume ? NanoVector{1, 1, 1} : NanoVector{1, 1});
                if (op->backward) {
                    auto query = volume ? aclnnMaxPool3dWithArgmaxBackwardGetWorkspaceSize
                                        : aclnnMaxPool2dWithIndicesBackwardGetWorkspaceSize;
                    launch_mapped_query(op->name(), op->operands, op->results[0],
                        [&](auto& in, auto* out, auto* size, auto** executor) {
                            return query(in[0], in[1], in[2], kernel.get(), stride.get(), padding.get(),
                                         dilation.get(), op->ceil_mode, out, size, executor);
                        }, volume ? aclnnMaxPool3dWithArgmaxBackward : aclnnMaxPool2dWithIndicesBackward);
                } else {
                    auto forward = volume ? aclnnMaxPool3dWithArgmaxGetWorkspaceSize
                                          : aclnnMaxPool2dWithIndicesGetWorkspaceSize;
                    auto query = [&](auto& in, auto& out, auto* size, auto** executor) {
                        return forward(in[0], kernel.get(), stride.get(), padding.get(), dilation.get(),
                                       op->ceil_mode, out[0], out[1], size, executor);
                    };
                    AclExecutionRunner<MappedQueryRunner<decltype(query)>, false> runner(op->name(), query,
                        volume ? aclnnMaxPool3dWithArgmax : aclnnMaxPool2dWithIndices);
                    launch_neural(runner, op);
                    gather_pool_winners(op);
                }
                return;
            }
            if (op->backward) {
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        return aclnnAvgPool3dBackwardGetWorkspaceSize(inputs[0], inputs[1], kernel.get(), stride.get(),
                            padding.get(), op->ceil_mode, op->include_pad, 0, out, size, executor);
                    }, aclnnAvgPool3dBackward);
            } else {
                launch_mapped_query(op->name(), op->operands, op->results[0],
                    [&](auto& inputs, auto* out, auto* size, auto** executor) {
                        return aclnnAvgPool3dGetWorkspaceSize(inputs[0], kernel.get(), stride.get(), padding.get(),
                            op->ceil_mode, op->include_pad, 0, out, size, executor);
                    }, aclnnAvgPool3d);
            }
            return;
        }
        auto configure = [&](auto &runner) {
            auto attr = std::make_unique<PoolAttr>();
            attr->kernel_size = acl_dimensions(op->kernel);
            attr->poolStrides = acl_dimensions(op->stride);
            attr->poolPads = acl_dimensions(op->padding);
            attr->poolDilations = {1, 1};
            attr->poolCeil = op->ceil_mode;
            attr->countIncludePad = op->include_pad;
            runner.op_attr = move(attr);
        };
        if (op->maximum) {
            launch_neural_pair<MaxpoolOpRunner, MaxpoolBackwardOpRunner>(op, configure);
        } else {
            launch_neural_pair<AvgpoolOpRunner, AvgpoolBackwardOpRunner>(op, configure);
        }
    }

    static void exec_mapped_embedding(Op *base)
    {
        auto *op = static_cast<MappedEmbeddingOp *>(base);
        if (op->backward) {
            AclExecutionRunner<EmbeddingBackwardOpRunner, false> runner;
            auto attr = std::make_unique<EmbeddingAttr>();
            attr->numEmbeddings = op->num_embeddings;
            attr->paddingIdx = op->padding_idx;
            attr->scaleGradByFreq = op->scale_grad_by_freq;
            runner.op_attr = move(attr);
            launch_neural(runner, op);
        } else {
            AclExecutionRunner<EmbeddingOpRunner, false> runner;
            launch_neural(runner, op);
        }
    }

    static void exec_mapped_cross_entropy(Op *base)
    {
        auto *op = static_cast<MappedCrossEntropyOp *>(base);
        launch_neural_pair<CrossEntropyLossOpRunner, CrossEntropyLossBackwardOpRunner>(op, [](auto &) {});
    }

    static const unordered_map<string, jit_op_entry_t> acl_ops = {
        {"mapped_atan2", exec_mapped_atan2},
        {"mapped_logsumexp", exec_mapped_logsumexp},
        {"mapped_cross", exec_mapped_cross},
        {"mapped_triangular", exec_mapped_triangular},
        {"mapped_pad", exec_mapped_pad},
        {"mapped_activation", exec_mapped_activation},
        {"mapped_layer_norm", exec_mapped_layer_norm},
        {"mapped_batch_norm", exec_mapped_batch_norm},
        {"mapped_convolution", exec_mapped_convolution},
        {"mapped_pool", exec_mapped_pool},
        {"mapped_cross_entropy", exec_mapped_cross_entropy},
        {"mapped_embedding", exec_mapped_embedding},
        {"getitem", exec_native_acl_getitem},
        {"setitem", exec_native_acl_setitem},
        {"transpose", [](Op *op)
         {
             auto *_op = static_cast<TransposeOp *>(op);
             AclExecutionRunner<TransposeOpRunner> runner;
             runner.set_axes(_op->axes);
             runner.jt_name = "transpose";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"fused_adamw", [](Op *op)
         {
             auto _op = (FusedAdamwOp *)op;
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
             if (!_op->rate.empty()) runner.rate = _op->rate[0];
             runner.op_attr.reset(attr);
             for (auto value : _op->parameters) runner.add(value, true);
             for (auto value : _op->velocities) runner.add(value, true);
             for (auto value : _op->gradients) runner.add(value, true);
             for (auto value : _op->new_parameters) runner.add(value, false);
             for (auto value : _op->new_velocities) runner.add(value, false);
             if (!runner.tryInplaceUpdate(*attr)) runner.run();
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
             if (_op->bias || _op->a->shape.size() == 2)
             {
                 AclExecutionRunner<MatMulOpRunner, false> runner;
                 runner.jt_name = "matmul";
                 runner.trans_a = _op->trans_a;
                 runner.trans_b = _op->trans_b;
                 runner.cube_math_type = cube_math_type;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 if (_op->bias) runner.add(_op->bias, true);
                 runner.add(_op->c, false);
                 runner.run();
             }
             else
             {
                 AclExecutionRunner<BatchMatMulOpRunner, false> runner;
                 runner.jt_name = "bmm";
                 runner.trans_a = _op->trans_a;
                 runner.trans_b = _op->trans_b;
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
    };

    static void exec_mapped_acl_ops(Op *op)
    {
        const string name = op->name();
        auto iter = acl_ops.find(name);
        string unsupported;
        if (iter == acl_ops.end())
            unsupported = string("no registered ACL implementation for ") + op->name();
        else
        {
            INTERNAL_ASSERT(iter->second) << "Empty ACL implementation for" << op->name();
            for (auto *input : op->inputs())
                if (!acl_has_dtype(input->dtype()))
                    unsupported = string(op->name()) + " does not support input dtype " + string(input->dtype().to_cstring());
            for (auto *output : op->outputs())
                if (!acl_has_dtype(output->dtype()))
                    unsupported = string(op->name()) + " does not support output dtype " + string(output->dtype().to_cstring());
            if (unsupported.empty() && name == "getitem")
                unsupported = acl_getitem_unsupported_reason(op);
            if (unsupported.empty() && name == "setitem")
                unsupported = acl_setitem_unsupported_reason(op);
            if (name == "argsort")
            {
                auto *sort = static_cast<ArgsortOp *>(op);
                const auto dtype = sort->x->dtype();
                if (dtype != ns_float16 && dtype != ns_float32 &&
                    dtype != ns_int8 && dtype != ns_int16 &&
                    dtype != ns_int32 && dtype != ns_int64 && dtype != ns_uint8)
                    unsupported = "argsort requires a CANN Sort input dtype";
                if (sort->y->dtype() != ns_int64)
                    unsupported = "argsort ACL indices must be int64 before output cast";
            }
            if (name == "arg_reduce")
            {
                auto *reduce = static_cast<ArgReduceOp *>(op);
                USER_CHECK(reduce->op == ns_maximum || reduce->op == ns_minimum)
                    << "arg_reduce requires min or max";
            }
            if (name == "random" || name == "curand_random")
            {
                auto *random = static_cast<RandomOp *>(op);
                USER_CHECK(random->type == ns_uniform || random->type == ns_normal)
                    << "random requires uniform or normal";
                const auto dtype = random->output->dtype();
                if (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32)
                    unsupported = "random requires float16, bfloat16 or float32 output";
                const string name = random->type == ns_uniform ? "RandomUniform" : "RandomNormal";
                if (!acl_op_registry().count(name)) unsupported = "unregistered ACL launcher: " + name;
            }
        }
        dispatch_acl_checked(unsupported, [&]
        {
            LOGv << "exec acl op " << op->name() << op;
            iter->second(op);
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            aclrtSynchronizeStream(aclstream);
        });
    }

    static jit_op_entry_t compile_acl_fused(Op *op)
    {
        LOGv << "compile" << op;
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
        auto *fop = static_cast<FusedOp *>(op);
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
