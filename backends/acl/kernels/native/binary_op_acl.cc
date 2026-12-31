#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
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
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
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

    aclScalar *acl_float_unit()
    {
        return getUnitScalar<float, ACL_FLOAT>();
    }

    struct FloatLaneDesc
    {
        int64_t shape[8], stride[8];

        bool acquire(std::vector<aclTensor *> &pool, Var *v, int rank, aclTensor **tensor) const
        {
            // mem_ptr already includes storage_offset_bytes. The storage size
            // is the accessible span in floats, not the logical element count.
            const int64_t lanes = v->storage_span_bytes() / sizeof(float);
            return AcquireAclTensorLayout(pool, shape, rank, ACL_FLOAT, stride,
                                          aclFormat::ACL_FORMAT_ND, &lanes, 1,
                                          v->mem_ptr, tensor) == ACL_SUCCESS;
        }
    };

    static const char *complex_binary_layout(const Var *a, const Var *b, const Var *out,
                                             FloatLaneDesc (&desc)[3], int &rank, bool allocated)
    {
        const Var *vars[] = {a, b, out};
        rank = 0;
        if (out->dtype() != ns_complex64 || (a->dtype() != ns_complex64 && b->dtype() != ns_complex64))
            return "Expected a complex64 operand and result";
        bool flat = true;
        const int ndim = out->shape.size();
        for (const Var *v : vars)
        {
            if (!acl_float_lane_layout(v, v == out, allocated) || int(v->shape.size()) > ndim)
                return "Invalid or unresolved ACL float lane layout";
            flat = flat && v->dtype() == ns_complex64 && v->shape == out->shape && v->is_contiguous();
        }
        if (!out->num) return nullptr;
        for (const Var *v : {a, b})
        {
            if (!v->num) return "Empty input to nonempty complex operation";
            if (!allocated) continue;
            const auto src = reinterpret_cast<uintptr_t>(v->mem_ptr);
            const auto dst = reinterpret_cast<uintptr_t>(out->mem_ptr);
            if (src <= dst ? dst - src < uintptr_t(v->storage_span_bytes())
                           : src - dst < uintptr_t(out->storage_span_bytes()))
                return "Overlapping complex input and output";
        }

        for (int i = 0; !flat && i < ndim; ++i)
        {
            const int64_t extent = out->shape[i];
            int64_t dims[3], strides[3];
            bool merge = ndim >= 8 && rank > 0;
            for (int j = 0; j < 3; ++j)
            {
                const Var *v = vars[j];
                const int axis = i + int(v->shape.size()) - ndim;
                dims[j] = axis < 0 ? 1 : v->shape[axis];
                if (dims[j] != 1 && dims[j] != extent) return "Invalid ACL broadcast extent";
                const int64_t step = axis < 0 ? 0 : v->storage_stride(axis);
                const int lanes = v->dtype() == ns_complex64 ? 2 : 1;
                if (step > INT64_MAX / lanes) return "ACL float lane stride overflow";
                strides[j] = step * lanes;
                // A merged axis must be wholly broadcast or wholly present,
                // and advance affinely for all three descriptors.
                if (merge && !((desc[j].shape[rank-1] == 1 && dims[j] == 1)
                    || (desc[j].shape[rank-1] != 1 && dims[j] != 1
                        && strides[j] <= INT64_MAX / dims[j]
                        && desc[j].stride[rank-1] == strides[j] * dims[j])))
                    merge = false;
            }
            if (dims[0] != extent && dims[1] != extent) return "Invalid ACL output extent";
            if (ndim >= 8 && extent == 1) continue;
            if (!merge && rank == 7) return "Complex broadcast needs more than eight ACL axes";
            if (!merge) ++rank;
            for (int j = 0; j < 3; ++j)
            {
                desc[j].shape[rank-1] = merge ? desc[j].shape[rank-1] * dims[j] : dims[j];
                desc[j].stride[rank-1] = strides[j];
            }
        }
        for (int j = 0; j < 3; ++j)
        {
            desc[j].shape[rank] = flat ? 2 * out->num : (vars[j]->dtype() == ns_complex64 ? 2 : 1);
            desc[j].stride[rank] = 1;
        }
        ++rank;
        return nullptr;
    }

    const char *acl_complex_binary_error(NanoString op, const Var *a, const Var *b, const Var *out)
    {
        const bool x = a->dtype() == ns_complex64, y = b->dtype() == ns_complex64;
        if (op == ns_add || op == ns_subtract)
        {
            if (!x || !y) return "Add/Sub requires matching complex64 dtypes on ACL";
        }
        else if (!(x && b->dtype() == ns_float32 && (op == ns_multiply || op == ns_divide))
                 && !(y && a->dtype() == ns_float32 && op == ns_multiply))
            return "Unsupported complex64 scaling on ACL";
        FloatLaneDesc desc[3];
        int rank;
        return complex_binary_layout(a, b, out, desc, rank, false);
    }

    bool acquire_complex_binary(std::vector<aclTensor *> &pool, Var *a, Var *b, Var *out,
                                aclTensor **x, aclTensor **y, aclTensor **z)
    {
        FloatLaneDesc desc[3];
        int rank;
        if (complex_binary_layout(a, b, out, desc, rank, true)) return false;
        return !rank || (desc[0].acquire(pool, a, rank, x) && desc[1].acquire(pool, b, rank, y)
                         && desc[2].acquire(pool, out, rank, z));
    }

    bool acquire_complex_unary(std::vector<aclTensor *> &pool, Var *a, Var *out,
                               aclTensor **x, aclTensor **z)
    {
        FloatLaneDesc desc[3];
        int rank;
        if (a->shape != out->shape || complex_binary_layout(a, a, out, desc, rank, true)) return false;
        return !rank || (desc[0].acquire(pool, a, rank, x) && desc[2].acquire(pool, out, rank, z));
    }

    void BinaryOpRunner::setupInputDesc()
    {
        const bool x = in_[0]->dtype() == ns_complex64, y = in_[1]->dtype() == ns_complex64;
        paired = ((name == "Add" || name == "Sub") && x && y)
            || (name == "Mul" && x != y) || (name == "RealDiv" && x && !y);
        if (!paired) return BaseOpRunner::setupInputDesc();
        // Choose one layout for all three tensors before acquiring any descriptor.
        inputTensors.resize(2, nullptr);
        outputTensors.resize(1, nullptr);
        if (!acquire_complex_binary(scratch->descriptors, in_[0], in_[1], out_[0],
                                    &inputTensors[0], &inputTensors[1], &outputTensors[0]))
            LOGf << name << ": failed to prepare complex64 float lanes";
    }

    void BinaryOpRunner::setupOutputDesc()
    {
        if (!paired) BaseOpRunner::setupOutputDesc();
    }

    BinaryOpRunner::BinaryOpRunner() : BaseOpRunner("binary")
    {
        use_nchw = false;
        is_group_op = true;
    }

    void BinaryOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (paired && !out_[0]->num) return;
        aclScalar *alpha = nullptr;

        if (name == string("Add") || name == string("Sub"))
        {
            if (paired || get_dtype(in_[0]->dtype()) == ACL_FLOAT)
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

    void BinaryScalarOpRunner::setupInputDesc()
    {
        if (in_[0]->dtype() != ns_complex64) return BaseOpRunner::setupInputDesc();
        inputTensors.resize(1, nullptr);
        outputTensors.resize(1, nullptr);
        if (scalar_dtype != ns_float32 || (op_ns != ns_multiply && (op_ns != ns_divide || reverse_scalar))
            || !acquire_complex_unary(scratch->descriptors, in_[0], out_[0],
                                      &inputTensors[0], &outputTensors[0]))
            LOGf << name << ": invalid complex64 scalar operation";
    }

    void BinaryScalarOpRunner::setupOutputDesc()
    {
        if (in_[0]->dtype() != ns_complex64) BaseOpRunner::setupOutputDesc();
    }

    void BinaryScalarOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (in_[0]->dtype() == ns_complex64 && !out_[0]->num) return;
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
