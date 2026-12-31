#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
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
#include "getitem_op_acl.h"
#include "gather_scatter_op_acl.h"
#include "acl_runtime.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace jittor
{
    MaskedSelectOpRunner::MaskedSelectOpRunner() : BaseOpRunner("MaskedSelect")
    {
        payload_copy = true;
    }

    void MaskedSelectOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "ACL MaskedSelect payload dtype mismatch";
        USER_CHECK(in_[1]->dtype() == ns_bool) << "Expected bool mask";
        ret = aclnnMaskedSelectGetWorkspaceSize(inputTensors[0], inputTensors[1], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnMaskedSelect, true);
        return;
    }

    IndexOpRunner::IndexOpRunner() : BaseOpRunner("Index")
    {
        payload_copy = true;
    }

    void IndexOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "ACL Index payload dtype mismatch";
        for (size_t i = 1; i < in_.size(); ++i) {
            const auto dt = in_[i]->dtype();
            USER_CHECK(dt == ns_int32 || dt == ns_int64 || dt == ns_bool) << "Invalid ACL Index dtype";
        }
        auto indices = take_index_list(inputTensors, 1);
        ret = aclnnIndexGetWorkspaceSize(inputTensors[0], indices.get(), outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnIndex, true);
        return;
    }

    GatherV2OpRunner::GatherV2OpRunner() : BaseOpRunner("GatherV2")
    {
        payload_copy = true;
    }

    void GatherV2OpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "ACL GatherV2 payload dtype mismatch";
        USER_CHECK(in_[1]->dtype() == ns_int32 || in_[1]->dtype() == ns_int64) << "Expected integer index";
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        USER_CHECK(attr && in_.size() == 2 && inputShapes[1].size() == 1)
            << "ACL single-axis GatherV2 requires a one-dimensional index";
        ret = aclnnGatherV2GetWorkspaceSize(
            inputTensors[0], attr->dim, inputTensors[1], outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnGatherV2, true);
    }

    namespace
    {
        static uint16_t f32_to_bf16_bits(float v)
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            if ((bits & 0x7fffffffu) > 0x7f800000u)
                return static_cast<uint16_t>((bits >> 16) | 0x0040u);
            uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7fffu + lsb;
            return static_cast<uint16_t>(bits >> 16);
        }

        static uint16_t f32_to_f16_bits(float v)
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            uint32_t sign = (bits >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
            uint32_t mant = bits & 0x7fffffu;
            if (((bits >> 23) & 0xffu) == 0xffu)
                return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
            if (exp <= 0)
            {
                if (exp < -10) return static_cast<uint16_t>(sign);
                mant = (mant | 0x800000u) >> (1 - exp);
                return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
            }
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
            uint32_t round_bit = (mant >> 12) & 1u;
            uint32_t sticky = (mant & 0xfffu) != 0 ? 1u : 0u;
            uint32_t m10 = (mant >> 13);
            if (round_bit && (sticky || (m10 & 1u)))
            {
                ++m10;
                if (m10 == 0x400u) { m10 = 0; ++exp; }
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m10);
        }

        template <typename T, aclDataType DType>
        struct ZeroPadScalarHolder
        {
            T v = T{};
            aclScalar *s = aclCreateScalar(&v, DType);
            ~ZeroPadScalarHolder()
            {
                if (s && acl_backend_is_alive()) aclDestroyScalar(s);
            }
        };

        struct PadScalarCache
        {
            std::mutex mu;
            std::unordered_map<uint64_t, aclScalar *> cache;
            std::vector<aclScalar *> overflow;
            ~PadScalarCache()
            {
                if (!acl_backend_is_alive()) return;
                for (auto &kv : cache)
                    if (kv.second) aclDestroyScalar(kv.second);
                for (aclScalar *s : overflow)
                    if (s) aclDestroyScalar(s);
            }
            aclScalar *get(aclDataType dt, const void *bytes, size_t nbytes)
            {
                uint64_t key = static_cast<uint64_t>(dt) * 1099511628211ull;
                uint64_t raw = 0;
                std::memcpy(&raw, bytes, nbytes);
                key ^= raw + 0x9e3779b97f4a7c15ull;
                std::lock_guard<std::mutex> lock(mu);
                auto it = cache.find(key);
                if (it != cache.end()) return it->second;
                aclScalar *s = aclCreateScalar(const_cast<void *>(bytes), dt);
                if (cache.size() < 256) cache.emplace(key, s);
                else if (s) overflow.push_back(s);
                return s;
            }
        };

        static PadScalarCache &pad_scalar_cache()
        {
            static PadScalarCache inst;
            return inst;
        }
    }

    ConstantPadNdOpRunner::ConstantPadNdOpRunner() : BaseOpRunner("ConstantPadNd")
    {
    }

    void ConstantPadNdOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> pad_arr(
            aclCreateIntArray(pads.data(), pads.size()), aclDestroyIntArray);
        if (!pad_arr) LOGf << name << ": aclCreateIntArray failed";

        const NanoString dt = in_[0]->dtype();
        if (dt == ns_bfloat16)
        {
            uint16_t bf_bits = (value == 0.0) ? 0u : f32_to_bf16_bits(static_cast<float>(value));
            aclScalar *scalar = nullptr;
            if (bf_bits == 0u)
            {
                static ZeroPadScalarHolder<uint16_t, ACL_BF16> zero_bf16;
                scalar = zero_bf16.s;
            }
            else
            {
                scalar = pad_scalar_cache().get(ACL_BF16, &bf_bits, sizeof(bf_bits));
            }
            ret = aclnnConstantPadNdGetWorkspaceSize(
                inputTensors[0], pad_arr.get(), scalar, outputTensors[0],
                &workspaceSize, &executor);
            launch(ret, aclnnConstantPadNd, true);
            return;
        }
        if (dt == ns_bool)
        {
            uint8_t v8 = (value != 0.0) ? 1u : 0u;
            aclScalar *scalar = pad_scalar_cache().get(ACL_UINT8, &v8, sizeof(v8));
            ScopedRecycledTensor src_u8{&scratch->descriptors, nullptr};
            ScopedRecycledTensor dst_u8{&scratch->descriptors, nullptr};
            auto r0 = AcquireAclTensor(
                scratch->descriptors, inputShapes[0], in_[0]->mem_ptr, in_[0]->size,
                ACL_UINT8, &src_u8.tensor, false, in_[0]);
            auto r1 = AcquireAclTensor(
                scratch->descriptors, outputShapes[0], out_[0]->mem_ptr, out_[0]->size,
                ACL_UINT8, &dst_u8.tensor, false, out_[0]);
            if (r0 != ACL_SUCCESS || r1 != ACL_SUCCESS)
                LOGf << name << ": ConstantPadNd bool/uint8 tensor creation failed";
            ret = aclnnConstantPadNdGetWorkspaceSize(
                src_u8.tensor, pad_arr.get(), scalar, dst_u8.tensor,
                &workspaceSize, &executor);
            launch(ret, aclnnConstantPadNd, true);
            return;
        }

        aclScalar *scalar = nullptr;
        if (dt == ns_float32)
        {
            float vf = static_cast<float>(value);
            if (vf == 0.0f)
            {
                static ZeroPadScalarHolder<float, ACL_FLOAT> zero_f32;
                scalar = zero_f32.s;
            }
            else
            {
                scalar = pad_scalar_cache().get(ACL_FLOAT, &vf, sizeof(vf));
            }
        }
        else if (dt == ns_float16)
        {
            uint16_t f16 = (value == 0.0) ? 0u : f32_to_f16_bits(static_cast<float>(value));
            if (f16 == 0u)
            {
                static ZeroPadScalarHolder<uint16_t, ACL_FLOAT16> zero_f16;
                scalar = zero_f16.s;
            }
            else
            {
                scalar = pad_scalar_cache().get(ACL_FLOAT16, &f16, sizeof(f16));
            }
        }
        else if (dt == ns_int32)
        {
            int32_t vi = static_cast<int32_t>(value);
            scalar = pad_scalar_cache().get(ACL_INT32, &vi, sizeof(vi));
        }
        else if (dt == ns_int64)
        {
            int64_t vl = static_cast<int64_t>(value);
            scalar = pad_scalar_cache().get(ACL_INT64, &vl, sizeof(vl));
        }
        else if (dt == ns_uint8)
        {
            uint8_t vu = static_cast<uint8_t>(value);
            scalar = pad_scalar_cache().get(ACL_UINT8, &vu, sizeof(vu));
        }
        else
        {
            LOGf << name << ": unsupported ConstantPadNd dtype " << dt;
        }

        ret = aclnnConstantPadNdGetWorkspaceSize(
            inputTensors[0], pad_arr.get(), scalar, outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnConstantPadNd, true);
        return;
    }

    SliceV2OpRunner::SliceV2OpRunner() : BaseOpRunner("SliceV2")
    {
        payload_copy = true;
    }

    void SliceV2OpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "ACL SliceV2 payload dtype mismatch";
        auto attr = dynamic_cast<StrideAttr *>(op_attr.get());
        USER_CHECK(attr && attr->begins.size() == attr->axes.size()
                   && attr->ends.size() == attr->axes.size()
                   && attr->steps.size() == attr->axes.size())
            << "ACL slice requires one begin, end and step per axis";
        auto begins = make_acl_int_array(attr->begins);
        auto ends = make_acl_int_array(attr->ends);
        auto steps = make_acl_int_array(attr->steps);
        auto axes = make_acl_int_array(attr->axes);
        ret = aclnnSliceV2GetWorkspaceSize(inputTensors[0], begins.get(), ends.get(), axes.get(), steps.get(), outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSliceV2, true);

        return;
    }

    IndexPutImplAccumulateOpRunner::IndexPutImplAccumulateOpRunner() : BaseOpRunner("IndexPutImplAccumulate")
    {
        payload_copy = true;
    }

    void IndexPutImplAccumulateOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs: values(0), index0(1), index1(2), ...
        // output: out(0)  -- scatter-accumulate `values` into a zeroed `out` at
        // the indices. We zero `out` ourselves (aclrtMemsetAsync on aclstream)
        // instead of relying on an externally-zeroed output buffer: that buffer
        // was a write-only `output` whose zero-fill Jittor did not track as a
        // dependency, so it could be ordered after this accumulate or reuse a
        // stale buffer -> wrong, run-order-dependent gradients.
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "IndexPut gradient dtype mismatch";
        const bool pair = out_[0]->dtype() == ns_complex64;
        auto& pool = scratch->descriptors;
        ScopedRecycledTensor src{&pool}, dst{&pool};
        if (pair) {
            if (!out_[0]->num) return;
            for (auto* input : in_) {
                USER_CHECK(!out_[0]->shares_allocation_with(input))
                    << "Complex IndexPut gradient aliases an input";
            }
            USER_CHECK(out_[0]->is_contiguous()
                       && acquire_index_lanes(pool, in_[0], &src.tensor)
                       && acquire_index_lanes(pool, out_[0], &dst.tensor, true))
                << "Invalid complex IndexPut gradient layout";
        }
        auto indexTensorListInput = take_index_list(inputTensors, 1);
        zeroOutput(0);
        ret = aclnnIndexPutImplGetWorkspaceSize(pair ? dst.tensor : outputTensors[0],
            indexTensorListInput.get(), pair ? src.tensor : inputTensors[0], accumulate, /*unsafe=*/false, &workspaceSize, &executor);

        launch(ret, aclnnIndexPutImpl, true);

        return;
    }

    StridedSliceAssignV2OpRunner::StridedSliceAssignV2OpRunner() : BaseOpRunner("StridedSliceAssignV2")
    {
        payload_copy = true;
    }

    SpatialPadOpRunner::SpatialPadOpRunner() : BaseOpRunner("ReflectionPad2d")
    {
        use_nchw = false;
    }

    void SpatialPadOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SpatialPadAttr *>(op_attr.get());
        USER_CHECK(attr != nullptr) << "SpatialPad requires SpatialPadAttr";
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> pad_arr(
            aclCreateIntArray(attr->padding.data(), attr->padding.size()),
            aclDestroyIntArray);
        if (!pad_arr) LOGf << name << ": aclCreateIntArray failed";
        if (attr->mode == 0)
        {
            if (attr->dims == 1)
            {
                ret = aclnnReflectionPad1dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReflectionPad1d, true);
            }
            else if (attr->dims == 2)
            {
                ret = aclnnReflectionPad2dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReflectionPad2d, true);
            }
            else
            {
                ret = aclnnReflectionPad3dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReflectionPad3d, true);
            }
        }
        else if (attr->mode == 1)
        {
            if (attr->dims == 1)
            {
                ret = aclnnReplicationPad1dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReplicationPad1d, true);
            }
            else if (attr->dims == 2)
            {
                ret = aclnnReplicationPad2dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReplicationPad2d, true);
            }
            else
            {
                ret = aclnnReplicationPad3dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReplicationPad3d, true);
            }
        }
        else
        {
            if (attr->dims == 2)
            {
                ret = aclnnCircularPad2dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnCircularPad2d, true);
            }
            else
            {
                ret = aclnnCircularPad3dGetWorkspaceSize(
                    inputTensors[0], pad_arr.get(), outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnCircularPad3d, true);
            }
        }
    }

    SpatialPadBackwardOpRunner::SpatialPadBackwardOpRunner()
        : BaseOpRunner("ReflectionPad3dBackward")
    {
        use_nchw = false;
    }

    void SpatialPadBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SpatialPadAttr *>(op_attr.get());
        USER_CHECK(attr != nullptr) << "SpatialPadBackward requires SpatialPadAttr";
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> pad_arr(
            aclCreateIntArray(attr->padding.data(), attr->padding.size()),
            aclDestroyIntArray);
        if (!pad_arr) LOGf << name << ": aclCreateIntArray failed";
        if (attr->mode == 0)
        {
            if (attr->dims == 1)
            {
                ret = aclnnReflectionPad1dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReflectionPad1dBackward, true);
            }
            else
            {
                ret = aclnnReflectionPad3dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReflectionPad3dBackward, true);
            }
        }
        else if (attr->mode == 1)
        {
            if (attr->dims == 1)
            {
                ret = aclnnReplicationPad1dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReplicationPad1dBackward, true);
            }
            else
            {
                ret = aclnnReplicationPad3dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReplicationPad3dBackward, true);
            }
        }
        else
        {
            if (attr->dims == 2)
            {
                ret = aclnnCircularPad2dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnCircularPad2dBackward, true);
            }
            else
            {
                ret = aclnnCircularPad3dBackwardGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], pad_arr.get(),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnCircularPad3dBackward, true);
            }
        }
    }

    void StridedSliceAssignV2OpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype()) << "ACL StridedSliceAssignV2 payload dtype mismatch";
        auto attr = dynamic_cast<StrideAttr *>(op_attr.get());
        if (!out_[0]->num) return;
        USER_CHECK(attr && attr->begins.size() == attr->axes.size()
                   && attr->ends.size() == attr->axes.size()
                   && attr->steps.size() == attr->axes.size())
            << "ACL slice requires one begin, end and step per axis";
        if (jt_name == "stridedsliceassignv2_grad")
        {
            zeroOutput(0);
        }
        else
        {
            CHECK(in_.size() == 2);
            CHECK(inputShapes[1] == outputShapes[0]);
            CHECK(in_[1]->dtype() == out_[0]->dtype());
            CHECK(in_[1]->is_contiguous());
            CHECK(in_[1]->size == out_[0]->size);
            // Forward partial assignment reads the full base as a tracked
            // dense input; untouched elements must survive the slice write.
            if (in_[1]->mem_ptr != out_[0]->mem_ptr)
            {
                ret = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                    in_[1]->mem_ptr, in_[1]->size,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                if (ret != ACL_SUCCESS) LOGf << name << ": base copy failed. ERROR:" << ret;
            }
        }
        // Fast path: aclnnStridedSliceAssignV2 runs at ~2.6 GB/s on 910B3 for
        // common slice backwards (e.g. qkv[:, :, 0]). For positive-step slices
        // whose target shape matches inputShapes[0], describe the destination
        // slice as a strided aclTensor view over out_[0] and use aclnnInplaceCopy
        // (>500 GB/s). Negative steps / broadcast writes fall back below.
        const size_t rank = outputShapes[0].size();
        bool can_strided_copy =
            out_[0]->is_contiguous()
            && in_[0]->dtype() == out_[0]->dtype()
            && (!out_[0]->dtype().is_complex() || out_[0]->dtype() == ns_complex64)
            && rank >= 1 && rank <= 8
            && inputShapes[0].size() == rank;
        vector<int64_t> view_shape;
        vector<int64_t> view_strides;
        int64_t view_offset = 0;
        if (can_strided_copy)
        {
            view_shape = outputShapes[0];
            vector<int64_t> out_strides(rank, 1);
            for (int i = static_cast<int>(rank) - 2; i >= 0; --i)
                out_strides[i] = out_strides[i + 1] * outputShapes[0][i + 1];
            view_strides = out_strides;
            vector<bool> seen_axis(rank, false);
            for (size_t k = 0; k < attr->axes.size(); ++k)
            {
                int64_t ax = attr->axes[k];
                if (ax < 0) ax += static_cast<int64_t>(rank);
                int64_t step = attr->steps[k];
                if (ax < 0 || ax >= static_cast<int64_t>(rank) || seen_axis[ax] || step <= 0)
                {
                    can_strided_copy = false;
                    break;
                }
                seen_axis[ax] = true;
                int64_t dim_sz = outputShapes[0][ax];
                int64_t b = attr->begins[k];
                if (b < 0) b += dim_sz;
                if (b < 0) b = 0;
                if (b > dim_sz) b = dim_sz;
                int64_t e = attr->ends[k];
                if (e < 0) e += dim_sz;
                if (e < 0) e = 0;
                if (e > dim_sz) e = dim_sz;
                int64_t len = (e > b) ? (1 + (e - b - 1) / step) : 0;
                if (!len || step > INT64_MAX / out_strides[ax]) {
                    can_strided_copy = false;
                    break;
                }
                view_offset += b * out_strides[ax];
                view_shape[ax] = len;
                view_strides[ax] = out_strides[ax] * step;
            }
            if (can_strided_copy && view_shape != inputShapes[0])
                can_strided_copy = false;
        }
        if (can_strided_copy)
        {
            if (in_[0]->num == 0)
                return;
            int64_t storage_len = out_[0]->num;
            std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> dst_view(
                aclCreateTensor(view_shape.data(), rank, acl_payload_dtype(out_[0]),
                                view_strides.data(), view_offset, aclFormat::ACL_FORMAT_ND,
                                &storage_len, 1, out_[0]->mem_ptr), aclDestroyTensor);
            if (dst_view)
            {
                ret = aclnnInplaceCopyGetWorkspaceSize(
                    dst_view.get(), inputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, true);
                return;
            }
        }
        auto begins = make_acl_int_array(attr->begins);
        auto ends = make_acl_int_array(attr->ends);
        auto steps = make_acl_int_array(attr->steps);
        auto axes = make_acl_int_array(attr->axes);
        ret = aclnnStridedSliceAssignV2GetWorkspaceSize(
            outputTensors[0], inputTensors[0], begins.get(), ends.get(), steps.get(), axes.get(),
            &workspaceSize, &executor);
        launch(ret, aclnnStridedSliceAssignV2, true);
        return;
    }
}
