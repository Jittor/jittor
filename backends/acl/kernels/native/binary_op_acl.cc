#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include "bindings/pyjt/gil.h"
#include <algorithm>
#include <array>
#include <limits>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <queue>
#include <set>
#include <unordered_map>
#include <vector>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "runtime/async_exec.h"
#include "runtime/graph_capture.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include <aclnnop/aclnn_copy.h>
#include "binary_op_acl.h"

namespace jittor
{
    // ACL reads the alpha scalar as raw bytes in the tensor's dtype, so the
    // float16 unit scalar needs a two-byte host value. `__fp16` is an ARM-only
    // compiler extension and `_Float16` does not exist on x86-64 before
    // GCC 12, so an x86-64 host build cannot name a 16-bit float type. Carry
    // the IEEE binary16 encoding instead; 0x3c00 is 1.0.
    struct Float16Unit
    {
        uint16_t bits;

        explicit Float16Unit(int value) : bits(0x3c00)
        {
            ASSERT(value == 1) << "Float16Unit only encodes the unit scalar";
        }
    };

    template <typename T, aclDataType DType>
    struct UnitScalarHolder
    {
        T value = static_cast<T>(1);
        aclScalar *scalar = aclCreateScalar(&value, DType);

        ~UnitScalarHolder()
        {
            if (scalar && acl_backend_is_alive()) aclDestroyScalar(scalar);
        }
    };

    template <typename T, aclDataType DType>
    static aclScalar *getUnitScalar()
    {
        // aclnn launches asynchronously and may still read the scalar after
        // the execute launcher returns. Cache one immutable scalar per dtype so its
        // lifetime covers every queued Add/Sub invocation.
        static UnitScalarHolder<T, DType> holder;
        return holder.scalar;
    }

    BinaryOpRunner::BinaryOpRunner() : BaseOpRunner("binary")
    {
        use_nchw = false;
        is_group_op = true;
    }

    namespace
    {
        void check_graph_binary(aclError status, const string& name, const char* action)
        {
            if (status != ACL_SUCCESS)
            {
                const char* recent = aclGetRecentErrMsg();
                LOGf << "ACL operator" << name << action << "failed"
                     << status << acl_error_to_string(status)
                     << (recent ? recent : "unavailable");
            }
        }

    }

    void BinaryOpRunner::executeGraphBinary()
    {
        USER_CHECK(!graph_capture_recording)
            << name << " graph compilation is not supported during ACL stream recording";
        auto* output = out_[0];
        if (!output->num)
            return;
        const auto dtype = get_dtype(output->dtype());
        ASSERT(output->is_contiguous()) << name << "requires a dense output";
        ASSERT(inputShapes[0] == outputShapes[0] && inputShapes[1] == outputShapes[0])
            << name << "must receive operands expanded to the result shape";
        ASSERT(in_[0]->dtype() == output->dtype() && in_[1]->dtype() == output->dtype())
            << name << "requires matching operand and output dtypes";

        constexpr size_t alignment = 512;
        std::array<size_t, 2> offsets {};
        size_t packed_bytes = 0;
        for (size_t i = 0; i < offsets.size(); ++i)
        {
            if (in_[i]->is_contiguous())
                continue;
            const auto bytes = static_cast<size_t>(in_[i]->size);
            USER_CHECK(bytes <= std::numeric_limits<size_t>::max() - packed_bytes - (alignment - 1))
                << name << " dense input allocation size overflow";
            offsets[i] = packed_bytes;
            packed_bytes += (bytes + alignment - 1) & ~(alignment - 1);
        }

        // This workspace is owned by the current device and submit stream.
        // A later operation may overwrite it on that stream. Replacing or
        // releasing it drains the stream first, retaining it on wait failure.
        auto* packed = static_cast<char*>(reserve_acl_graph_binary_inputs(packed_bytes));
        void* storage[] = {in_[0]->mem_ptr, in_[1]->mem_ptr, output->mem_ptr};
        for (size_t i = 0; i < offsets.size(); ++i)
        {
            const auto* input = in_[i];
            if (input->is_contiguous())
                continue;
            auto* dense = packed + offsets[i];
            aclTensor* descriptor = nullptr;
            const auto desc_status = CreateAclTensor(inputShapes[i], dense, input->size, dtype, &descriptor);
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> typed(descriptor, aclDestroyTensor);
            check_graph_binary(desc_status, name, "dense input descriptor");
            workspaceSize = 0;
            const auto copy_status = aclnnInplaceCopyGetWorkspaceSize(
                typed.get(), inputTensors[i], &workspaceSize, &executor);
            launch(copy_status, aclnnInplaceCopy, false);
            storage[i] = dense;
        }

        // All buffers use the same logical shape. Give rank-zero tensors an
        // equivalent one-element ND descriptor for the graph compiler.
        const auto& shape = outputShapes[0];
        const int64_t scalar_dim = 1;
        const auto* dims = shape.empty() ? &scalar_dim : shape.data();
        const int rank = shape.empty() ? 1 : static_cast<int>(shape.size());
        const auto describe = [&]()
        {
            return std::unique_ptr<aclTensorDesc, decltype(&aclDestroyTensorDesc)>(
                aclCreateTensorDesc(dtype, rank, dims, ACL_FORMAT_ND), aclDestroyTensorDesc);
        };
        auto left_desc = describe(), right_desc = describe(), result_desc = describe();
        ASSERT(left_desc && right_desc && result_desc)
            << name << "failed to create dense graph descriptors";
        std::unique_ptr<aclDataBuffer, decltype(&aclDestroyDataBuffer)> left(
            aclCreateDataBuffer(storage[0], in_[0]->size), aclDestroyDataBuffer);
        std::unique_ptr<aclDataBuffer, decltype(&aclDestroyDataBuffer)> right(
            aclCreateDataBuffer(storage[1], in_[1]->size), aclDestroyDataBuffer);
        std::unique_ptr<aclDataBuffer, decltype(&aclDestroyDataBuffer)> result(
            aclCreateDataBuffer(storage[2], output->size), aclDestroyDataBuffer);
        ASSERT(left && right && result) << name << "failed to create graph buffers";
        const aclTensorDesc* input_desc[] = {left_desc.get(), right_desc.get()};
        const aclTensorDesc* output_desc[] = {result_desc.get()};
        const aclDataBuffer* inputs[] = {left.get(), right.get()};
        aclDataBuffer* outputs[] = {result.get()};
        aclError status;
        {
            // The compiler initializes a Python bridge which may detach a
            // caller holding the GIL. Preserve our thread state across that
            // native call and restore it before reporting errors or returning.
            // Drop any graph lock before another Python thread takes the GIL.
            GraphLockSuspend graph;
            GILReleaseScope gil_release;
            status = aclopCompileAndExecute(name.c_str(), 2, input_desc, inputs,
                1, output_desc, outputs, nullptr, ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr, aclstream);
        }
        check_graph_binary(status, name, "graph launch");
        syncRun();
    }

    void BinaryOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (it->second.supports(AclOpFunctions::QueryKind::GraphBinary))
        {
            executeGraphBinary();
            return;
        }
        aclScalar *alpha = nullptr;

        if (name == string("Add") || name == string("Sub"))
        {
            if (get_dtype(in_[0]->dtype()) == ACL_FLOAT)
            {
                alpha = getUnitScalar<float, ACL_FLOAT>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_FLOAT16)
            {
                alpha = getUnitScalar<Float16Unit, ACL_FLOAT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_BF16)
            {
                alpha = getUnitScalar<float, ACL_FLOAT>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT64)
            {
                alpha = getUnitScalar<int64_t, ACL_INT64>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT32)
            {
                alpha = getUnitScalar<int, ACL_INT32>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT8)
            {
                alpha = getUnitScalar<int8_t, ACL_INT8>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT16)
            {
                alpha = getUnitScalar<int16_t, ACL_INT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT8)
            {
                alpha = getUnitScalar<uint8_t, ACL_UINT8>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT16)
            {
                alpha = getUnitScalar<uint16_t, ACL_UINT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT32)
            {
                alpha = getUnitScalar<uint32_t, ACL_UINT32>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_BOOL)
            {
                alpha = getUnitScalar<bool, ACL_BOOL>();
            }
            else
            {
                LOGf << "Not supported dtype: " << in_[0]->dtype();
            }

            if (!alpha) LOGf << name << ": failed to create binary scalar alpha";
        }
        AclWorkspaceArguments args;
        args.x = inputTensors[0];
        args.y = inputTensors[1];
        args.output = outputTensors[0];
        args.alpha = alpha;
        ret = it->second.workspace(args, &workspaceSize, &executor);
        launch(ret, it->second.launcher(), true);

        return;
    }

    namespace
    {
        static bool exact_pow2_recip_f32(float f, float &inv_out)
        {
            if (!std::isfinite(f) || f == 0.0f) return false;
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            const uint32_t mant = bits & 0x7fffffu;
            const uint32_t exp = (bits >> 23) & 0xffu;
            if (mant != 0u || exp < 2u || exp > 253u) return false;
            inv_out = 1.0f / f;
            return true;
        }

        struct BinaryScalarKey
        {
            int dtype;
            uint64_t bits;
            bool operator==(const BinaryScalarKey &o) const noexcept
            {
                return dtype == o.dtype && bits == o.bits;
            }
        };

        struct BinaryScalarKeyHash
        {
            size_t operator()(const BinaryScalarKey &k) const noexcept
            {
                return std::hash<uint64_t>{}(k.bits ^ (static_cast<uint64_t>(k.dtype) * 0x9e3779b97f4a7c15ULL));
            }
        };

        // Bounded, async- and aclmdlRI-safe cache for scalar operands passed to
        // CANN's aclnn*s / *Scalar entry points. Keeping scalars alive across
        // queued async launches and recorded device graphs avoids both UAF and
        // per-launch aclCreateScalar/aclDestroyScalar churn.
        class BinaryScalarPool
        {
            static constexpr size_t kMaxCachedScalars = 4096;
            std::mutex mutex;
            std::unordered_map<BinaryScalarKey, aclScalar *, BinaryScalarKeyHash> entries;
            std::vector<aclScalar *> retired;
            std::set<int> used_devices;

            bool sync_all_devices_locked() noexcept
            {
                if (!acl_backend_is_alive())
                    return false;
                int32_t prev_dev = -1;
                const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
                int32_t cur_dev = prev_dev;
                if (used_devices.empty())
                    return aclrtSynchronizeDevice() == ACL_SUCCESS;
                bool all_ok = true;
                for (int dev : used_devices)
                {
                    if (cur_dev != dev)
                    {
                        if (aclrtSetDevice(dev) != ACL_SUCCESS)
                        {
                            all_ok = false;
                            continue;
                        }
                        cur_dev = dev;
                    }
                    if (aclrtSynchronizeDevice() != ACL_SUCCESS)
                        all_ok = false;
                }
                if (have_prev && cur_dev != prev_dev)
                {
                    if (aclrtSetDevice(prev_dev) != ACL_SUCCESS)
                        all_ok = false;
                }
                return all_ok;
            }

            void drain_retired_locked()
            {
                if (retired.empty()) return;
                if (!acl_backend_is_alive())
                {
                    retired.clear();
                    return;
                }
                if (!sync_all_devices_locked())
                    return;
                for (aclScalar *s : retired)
                    if (s) aclDestroyScalar(s);
                retired.clear();
            }

        public:
            ~BinaryScalarPool()
            {
                if (!acl_backend_is_alive()) return;
                std::lock_guard<std::mutex> lock(mutex);
                if ((!entries.empty() || !retired.empty()) && !sync_all_devices_locked())
                    return;
                for (auto &kv : entries)
                    if (kv.second) aclDestroyScalar(kv.second);
                for (aclScalar *s : retired)
                    if (s) aclDestroyScalar(s);
                entries.clear();
                retired.clear();
                used_devices.clear();
            }

            void clear_on_shutdown() noexcept
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (auto &kv : entries)
                    if (kv.second) aclDestroyScalar(kv.second);
                for (aclScalar *s : retired)
                    if (s) aclDestroyScalar(s);
                entries.clear();
                retired.clear();
                used_devices.clear();
            }

            void release_retired()
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (acl_live_graphs() == 0)
                    drain_retired_locked();
            }

            aclScalar *get(aclDataType dtype, const void *val_ptr, size_t nbytes)
            {
                uint64_t bits = 0;
                std::memcpy(&bits, val_ptr, nbytes);
                BinaryScalarKey key{static_cast<int>(dtype), bits};
                const int dev = acl_runtime_current_device();
                std::lock_guard<std::mutex> lock(mutex);
                used_devices.insert(dev);
                auto it = entries.find(key);
                if (it != entries.end())
                    return it->second;

                if (entries.size() >= kMaxCachedScalars)
                {
                    retired.reserve(retired.size() + entries.size());
                    for (auto &kv : entries)
                        retired.push_back(kv.second);
                    entries.clear();
                    if (acl_live_graphs() == 0)
                        drain_retired_locked();
                }

                aclScalar *scalar = aclCreateScalar(const_cast<void *>(val_ptr), dtype);
                if (scalar)
                    entries.emplace(key, scalar);
                return scalar;
            }
        };

        std::atomic<bool> g_binary_scalar_pool_created{false};

        static BinaryScalarPool &binary_scalar_pool()
        {
            // Immortal singleton: cleared explicitly by shutdown_acl_backend()
            // before aclFinalize(), avoiding static-destruction order inversion.
            static BinaryScalarPool *pool = []() {
                auto *p = new BinaryScalarPool();
                g_binary_scalar_pool_created.store(true, std::memory_order_release);
                return p;
            }();
            return *pool;
        }
    } // namespace

    void acl_binary_scalar_pool_release_retired()
    {
        if (!g_binary_scalar_pool_created.load(std::memory_order_acquire))
            return;
        binary_scalar_pool().release_retired();
    }

    void acl_binary_scalar_pool_clear() noexcept
    {
        if (!g_binary_scalar_pool_created.load(std::memory_order_acquire))
            return;
        binary_scalar_pool().clear_on_shutdown();
    }

    BinaryScalarOpRunner::BinaryScalarOpRunner() : BaseOpRunner("Adds")
    {
        use_nchw = false;
        is_group_op = false;
    }

    void BinaryScalarOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        aclScalar *other = nullptr;
        bool use_mul_recip = false;
        if (scalar_dtype == ns_float32 || scalar_dtype == ns_float16 || scalar_dtype == ns_bfloat16)
        {
            float val = 0.0f;
            if (scalar_dtype == ns_float32)
            {
                std::memcpy(&val, scalar_bytes, sizeof(val));
            }
            else if (scalar_dtype == ns_float16)
            {
                uint16_t h = 0;
                std::memcpy(&h, scalar_bytes, sizeof(h));
                uint32_t sign = uint32_t(h & 0x8000u) << 16;
                uint32_t exp = (h >> 10) & 0x1fu;
                uint32_t mant = h & 0x3ffu;
                uint32_t fbits = 0;
                if (exp == 0)
                {
                    if (mant != 0)
                    {
                        exp = 127 - 14;
                        while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                        mant &= 0x3ffu;
                        fbits = sign | (exp << 23) | (mant << 13);
                    }
                    else
                    {
                        fbits = sign;
                    }
                }
                else if (exp == 31)
                {
                    fbits = sign | 0x7f800000u | (mant << 13);
                }
                else
                {
                    fbits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
                }
                std::memcpy(&val, &fbits, sizeof(val));
            }
            else
            {
                uint16_t bf = 0;
                std::memcpy(&bf, scalar_bytes, sizeof(bf));
                uint32_t fbits = uint32_t(bf) << 16;
                std::memcpy(&val, &fbits, sizeof(val));
            }
            if (op_ns == ns_divide)
            {
                float inv = 0.0f;
                if (exact_pow2_recip_f32(val, inv)
                    && (scalar_dtype != ns_float16
                        || (std::fabs(inv) >= 1e-4f && std::fabs(inv) <= 32768.0f)))
                {
                    val = inv;
                    use_mul_recip = true;
                }
            }
            other = binary_scalar_pool().get(ACL_FLOAT, &val, sizeof(val));
        }
        else if (scalar_dtype == ns_int32)
        {
            int32_t val = 0;
            std::memcpy(&val, scalar_bytes, sizeof(val));
            other = binary_scalar_pool().get(ACL_INT32, &val, sizeof(val));
        }
        else if (scalar_dtype == ns_int64)
        {
            int64_t val = 0;
            std::memcpy(&val, scalar_bytes, sizeof(val));
            other = binary_scalar_pool().get(ACL_INT64, &val, sizeof(val));
        }
        else
        {
            LOGf << "BinaryScalarOpRunner: unsupported scalar dtype " << scalar_dtype;
        }
        if (!other) LOGf << name << ": failed to create binary scalar operand";

        if (op_ns == ns_add || op_ns == ns_subtract)
        {
            aclScalar *alpha = nullptr;
            const aclDataType dt = get_dtype(in_[0]->dtype());
            if (dt == ACL_FLOAT || dt == ACL_BF16) alpha = getUnitScalar<float, ACL_FLOAT>();
            else if (dt == ACL_FLOAT16) alpha = getUnitScalar<Float16Unit, ACL_FLOAT16>();
            else if (dt == ACL_INT32) alpha = getUnitScalar<int, ACL_INT32>();
            else if (dt == ACL_INT64) alpha = getUnitScalar<int64_t, ACL_INT64>();
            else LOGf << "BinaryScalarOpRunner: unsupported add/sub dtype " << in_[0]->dtype();
            if (op_ns == ns_add)
            {
                ret = aclnnAddsGetWorkspaceSize(inputTensors[0], other, alpha, outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnAdds, true);
            }
            else if (reverse_scalar)
            {
                ret = aclnnRsubsGetWorkspaceSize(inputTensors[0], other, alpha, outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnRsubs, true);
            }
            else
            {
                ret = aclnnSubsGetWorkspaceSize(inputTensors[0], other, alpha, outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnSubs, true);
            }
        }
        else if (op_ns == ns_multiply || use_mul_recip)
        {
            ret = aclnnMulsGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnMuls, true);
        }
        else if (op_ns == ns_divide)
        {
            ret = aclnnDivsGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnDivs, true);
        }
        else if (op_ns == ns_mod && !reverse_scalar)
        {
            ret = aclnnRemainderTensorScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnRemainderTensorScalar, true);
        }
        else if (op_ns == ns_less)
        {
            ret = aclnnLtScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnLtScalar, true);
        }
        else if (op_ns == ns_less_equal)
        {
            ret = aclnnLeScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnLeScalar, true);
        }
        else if (op_ns == ns_greater)
        {
            ret = aclnnGtScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnGtScalar, true);
        }
        else if (op_ns == ns_greater_equal)
        {
            ret = aclnnGeScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnGeScalar, true);
        }
        else if (op_ns == ns_equal)
        {
            ret = aclnnEqScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnEqScalar, true);
        }
        else if (op_ns == ns_not_equal)
        {
            ret = aclnnNeScalarGetWorkspaceSize(inputTensors[0], other, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnNeScalar, true);
        }
        else
        {
            LOGf << "BinaryScalarOpRunner: unsupported op " << op_ns;
        }
    }
}
