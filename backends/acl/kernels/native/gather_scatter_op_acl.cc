#pragma once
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
#include "acl_runtime.h"
#include "aclops/matmul_op_acl.h"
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
#include <aclnnop/aclnn_index_copy.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_index_add.h>
#include <aclnnop/aclnn_zero.h>
#if defined(__has_include)
#if __has_include(<aclnnop/aclnn_scatter_add.h>)
#include <aclnnop/aclnn_scatter_add.h>
#define JT_ACL_HAS_SCATTER_ADD 1
#endif
#endif
#include <aclnnop/aclnn_scatter.h>
#include "gather_scatter_op_acl.h"

namespace jittor
{
    namespace
    {
        void check_index_payload(Var* x, Var* index, Var* out, int64_t axis, Var* src = nullptr)
        {
            USER_CHECK(index->dtype() == ns_int32 || index->dtype() == ns_int64)
                << "ACL indexing requires int32 or int64 indices";
            USER_CHECK(x->dtype() == out->dtype() && (!src || src->dtype() == x->dtype()))
                << "ACL indexing payload dtype mismatch";
            const int rank = x->shape.size();
            USER_CHECK(axis >= -rank && axis < rank && rank <= 8) << "Invalid ACL indexing axis";
            if (axis < 0) axis += rank;
            USER_CHECK(!index->num || x->shape[axis] > 0) << "Cannot index an empty axis";
        }
    }

    bool acquire_index_lanes(std::vector<aclTensor*>& pool, Var* v, aclTensor** tensor, bool write)
    {
        const bool pair = v->dtype() == ns_complex64;
        const int rank = v->shape.size();
        if (rank > 7 || !v->mem_ptr || v->num <= 0) return false;
        if (pair) {
            if (!acl_complex_layout(v, write)) return false;
        } else {
            if (write || (v->dtype() != ns_int32 && v->dtype() != ns_int64)) return false;
            const int bytes = v->dtype() == ns_int32 ? 4 : 8;
            if (v->dsize() != bytes || v->num > INT64_MAX / bytes || v->size != v->num * bytes
                || v->storage_offset_bytes % bytes || reinterpret_cast<uintptr_t>(v->mem_ptr) % bytes
                || (v->storage_strides.size() && v->storage_strides.size() != rank)) return false;
            int64_t count = 1;
            for (int i = 0; i < rank; ++i) {
                if (v->shape[i] <= 0 || count > v->num / v->shape[i]) return false;
                count *= v->shape[i];
            }
            if (count != v->num) return false;
        }

        const int64_t span = v->storage_span_bytes();
        if (span <= 0 || span % v->dsize() || span > v->storage_capacity_bytes
            || v->storage_offset_bytes > static_cast<size_t>(v->storage_capacity_bytes - span)
            || reinterpret_cast<uintptr_t>(v->mem_ptr) > UINTPTR_MAX - (span - 1)) return false;
        const int64_t storage = span / (pair ? 4 : v->dsize());
        int64_t shape[8], strides[8];
        for (int i = 0; i < rank; ++i) {
            const int64_t stride = v->storage_stride(i);
            if (stride < 0 || (pair && stride > INT64_MAX / 2)) return false;
            shape[i] = v->shape[i];
            strides[i] = pair ? 2 * stride : stride;
        }
        shape[rank] = 2;
        strides[rank] = pair ? 1 : 0;
        return AcquireAclTensorLayout(pool, shape, rank + 1, pair ? ACL_FLOAT : get_dtype(v->dtype()),
                                      strides, ACL_FORMAT_ND, &storage, 1, v->mem_ptr, tensor)
            == ACL_SUCCESS && *tensor;
    }

    GatherOpRunner::GatherOpRunner() : BaseOpRunner("Gather")
    {
        payload_copy = true;
    }

    void GatherOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        check_index_payload(in_[0], in_[1], out_[0], attr->dim);
        USER_CHECK(in_[1]->shape == out_[0]->shape && in_[0]->shape.size() == in_[1]->shape.size())
            << "Invalid ACL gather shape";
        const int rank = in_[0]->shape.size();
        const int axis = attr->dim < 0 ? attr->dim + rank : attr->dim;
        for (int i = 0; i < rank; ++i) {
            USER_CHECK(i == axis || in_[1]->shape[i] <= in_[0]->shape[i])
                << "ACL gather index exceeds non-axis dimension";
        }
        if (!out_[0]->num) return;
        ret = aclnnGatherGetWorkspaceSize(inputTensors[0], attr->dim, inputTensors[1], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnGather, true);
        return;
    }

    IndexCopyOpRunner::IndexCopyOpRunner() : BaseOpRunner("IndexCopy")
    {
        payload_copy = true;
    }

    void IndexCopyOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        check_index_payload(in_[0], in_[1], out_[0], attr->dim, in_[2]);
        USER_CHECK(out_[0]->is_contiguous() && out_[0]->shape == in_[0]->shape)
            << "ACL IndexCopy requires matching dense base storage";
        // Some CANN IndexCopy paths also update selfRef (observed for dim=0
        // on 310P). Own the copy explicitly when out != in; skip self-copy
        // for explicit in-place outputs.
        CHECK(in_[0]->is_contiguous());
        CHECK(in_[0]->size == out_[0]->size);
        if (out_[0]->mem_ptr != in_[0]->mem_ptr)
        {
            auto copied = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                in_[0]->mem_ptr, in_[0]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            CHECK(copied == ACL_SUCCESS) << "IndexCopy base copy failed: " << copied;
        }
        ret = aclnnInplaceIndexCopyGetWorkspaceSize(outputTensors[0], attr->dim,
            inputTensors[1], inputTensors[2], &workspaceSize, &executor);
        launch(ret, aclnnInplaceIndexCopy, true);
    }

    ScatterOpRunner::ScatterOpRunner() : BaseOpRunner("Scatter")
    {
        payload_copy = true;
    }

    namespace
    {
        struct IndexAddFloat16Unit
        {
            uint16_t bits = 0x3c00u;
        };

        template <typename T, aclDataType DType>
        struct IndexAddUnitHolder
        {
            T value;
            aclScalar *scalar;

            IndexAddUnitHolder(T v) : value(v), scalar(aclCreateScalar(&value, DType)) {}
            ~IndexAddUnitHolder()
            {
                if (scalar && acl_backend_is_alive()) aclDestroyScalar(scalar);
            }
        };

        static aclScalar *index_add_unit_scalar(aclDataType dt)
        {
            if (dt == ACL_FLOAT16)
            {
                static IndexAddUnitHolder<IndexAddFloat16Unit, ACL_FLOAT16> holder(IndexAddFloat16Unit{});
                return holder.scalar;
            }
            if (dt == ACL_INT32)
            {
                static IndexAddUnitHolder<int32_t, ACL_INT32> holder(1);
                return holder.scalar;
            }
            if (dt == ACL_INT64)
            {
                static IndexAddUnitHolder<int64_t, ACL_INT64> holder(1);
                return holder.scalar;
            }
            static IndexAddUnitHolder<float, ACL_FLOAT> holder(1.0f);
            return holder.scalar;
        }
    }

    void ScatterOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<ScatterAttr *>(op_attr.get());
        check_index_payload(in_[0], in_[1], out_[0], attr->axis, in_[2]);
        USER_CHECK(in_[0]->shape == out_[0]->shape) << "ACL scatter base shape mismatch";
        if (in_[0]->dtype() == ns_complex64 && attr->reduction != 0) {
            const int rank = in_[0]->shape.size();
            const int axis = attr->axis < 0 ? attr->axis + rank : attr->axis;
            USER_CHECK(attr->reduction == 1 && in_[1]->shape.size() == rank
                       && in_[1]->shape == in_[2]->shape) << "Invalid complex scatter-add";
            for (int i = 0; i < rank; ++i) {
                USER_CHECK(i == axis || in_[1]->shape[i] <= in_[0]->shape[i])
                    << "Complex scatter index exceeds non-axis dimension";
            }
            if (!out_[0]->num) return;
            auto& pool = scratch->descriptors;
            ScopedRecycledTensor base{&pool}, index{&pool}, source{&pool}, out{&pool};
            USER_CHECK(!out_[0]->shares_allocation_with(in_[0])
                       && !out_[0]->shares_allocation_with(in_[1])
                       && !out_[0]->shares_allocation_with(in_[2])
                       && acquire_index_lanes(pool, in_[0], &base.tensor)
                       && acquire_index_lanes(pool, in_[1], &index.tensor)
                       && acquire_index_lanes(pool, in_[2], &source.tensor)
                       && acquire_index_lanes(pool, out_[0], &out.tensor, true))
                << "Invalid complex scatter-add storage";
            ret = aclnnScatterGetWorkspaceSize(base.tensor, axis, index.tensor, source.tensor,
                                               1, out.tensor, &workspaceSize, &executor);
            launch(ret, aclnnScatter, true);
            return;
        }
        // Plain copy-scatter (reduction == 0) on 1-byte bool tensors is ~4.2x
        // faster in CANN when reinterpreted as 1-byte uint8 (zero casts/copies).
        if (attr->reduction == 0
            && in_[0]->dtype() == ns_bool
            && in_[2]->dtype() == ns_bool
            && out_[0]->dtype() == ns_bool)
        {
            ScopedRecycledTensor self_u8{&scratch->descriptors, nullptr};
            ScopedRecycledTensor src_u8{&scratch->descriptors, nullptr};
            ScopedRecycledTensor out_u8{&scratch->descriptors, nullptr};
            auto r0 = AcquireAclTensor(
                scratch->descriptors, inputShapes[0], in_[0]->mem_ptr, in_[0]->size,
                ACL_UINT8, &self_u8.tensor, false, in_[0]);
            auto r1 = AcquireAclTensor(
                scratch->descriptors, inputShapes[2], in_[2]->mem_ptr, in_[2]->size,
                ACL_UINT8, &src_u8.tensor, false, in_[2]);
            auto r2 = AcquireAclTensor(
                scratch->descriptors, outputShapes[0], out_[0]->mem_ptr, out_[0]->size,
                ACL_UINT8, &out_u8.tensor, false, out_[0]);
            if (r0 == ACL_SUCCESS && r1 == ACL_SUCCESS && r2 == ACL_SUCCESS)
            {
                ret = aclnnScatterGetWorkspaceSize(
                    self_u8.tensor, attr->axis, inputTensors[1], src_u8.tensor,
                    attr->reduction, out_u8.tensor, &workspaceSize, &executor);
                launch(ret, aclnnScatter, true);
                return;
            }
        }
#if defined(JT_ACL_HAS_SCATTER_ADD)
        if (attr->reduction == 1 && acl_soc_supports_scatter_add())
        {
            const auto dt = in_[0]->dtype();
            const auto idx_dt = in_[1]->dtype();
            if ((dt == ns_float32 || dt == ns_float16 || dt == ns_int32
                    || dt == ns_int8 || dt == ns_uint8)
                    && in_[2]->dtype() == dt && out_[0]->dtype() == dt
                    && (idx_dt == ns_int64 || idx_dt == ns_int32))
            {
                ret = aclnnScatterAddGetWorkspaceSize(
                    inputTensors[0], attr->axis, inputTensors[1], inputTensors[2],
                    outputTensors[0], &workspaceSize, &executor);
                if (ret == ACL_SUCCESS)
                {
                    launch(ret, aclnnScatterAdd, true);
                    return;
                }
                // Only fall back to generic aclnnScatter for recognized
                // unsupported-op / parameter-rejection workspace-query codes;
                // propagate unexpected runtime or internal errors unchanged.
                const bool scatter_add_unsupported =
                    (ret == 161002 /* ACLNN_ERR_PARAM_INVALID */)
                    || (ret == 561003 /* ACLNN_ERR_INNER_FIND_KERNEL_ERROR */)
                    || (ret == 561112 /* ACLNN_ERR_INNER_OPP_KERNEL_PKG_NOT_FOUND */);
                if (!scatter_add_unsupported)
                {
                    launch(ret, aclnnScatterAdd, true);
                    return;
                }
                workspaceSize = 0;
                executor = nullptr;
            }
        }
#endif
        ret = aclnnScatterGetWorkspaceSize(inputTensors[0], attr->axis, inputTensors[1], inputTensors[2], attr->reduction, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnScatter, true);
        return;
    }

    IndexSelectOpRunner::IndexSelectOpRunner() : BaseOpRunner("IndexSelect")
    {
        payload_copy = true;
    }

    void IndexSelectOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        check_index_payload(in_[0], in_[1], out_[0], attr->dim);
        if (!out_[0]->num) return;
        ret = aclnnIndexSelectGetWorkspaceSize(
            inputTensors[0], attr->dim, inputTensors[1], outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnIndexSelect, true);
        return;
    }

    IndexSelectBackwardOpRunner::IndexSelectBackwardOpRunner()
        : BaseOpRunner("IndexSelectBackward")
    {
        payload_copy = true;
    }

    void IndexSelectBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        auto* source = in_.size() == 3 ? in_[2] : in_[0];
        auto* dst = out_[0];
        const bool pair = dst->dtype() == ns_complex64;
        check_index_payload(dst, in_[1], dst, attr->dim, source);
        const int rank = dst->shape.size();
        const int axis = attr->dim < 0 ? attr->dim + rank : attr->dim;
        auto& pool = scratch->descriptors;
        ScopedRecycledTensor src_pair{&pool}, dst_pair{&pool};
        if (pair) {
            USER_CHECK(in_[1]->shape.size() == 1 && source->shape.size() == rank
                       && dst->is_contiguous() && !dst->shares_allocation_with(source)
                       && !dst->shares_allocation_with(in_[1]))
                << "Invalid complex index-add layout";
            for (int i = 0; i < rank; ++i) {
                USER_CHECK(source->shape[i] == (i == axis ? in_[1]->num : dst->shape[i]))
                    << "Complex index-add shape mismatch";
            }
            if (in_.size() == 3) {
                USER_CHECK(in_[0]->dtype() == ns_complex64 && in_[0]->shape == dst->shape
                           && (in_[0]->mem_ptr == dst->mem_ptr || !dst->shares_allocation_with(in_[0])))
                    << "Invalid complex index-add base";
            }
            if (!dst->num) return;
            USER_CHECK(acquire_index_lanes(pool, source, &src_pair.tensor)
                       && acquire_index_lanes(pool, dst, &dst_pair.tensor, true))
                << "Invalid complex index-add storage";
        }
        aclScalar *alpha = index_add_unit_scalar(pair ? ACL_FLOAT : get_dtype(dst->dtype()));
        aclTensor* out = pair ? dst_pair.tensor : outputTensors[0];
        aclTensor* src = pair ? src_pair.tensor : inputTensors[in_.size() == 3 ? 2 : 0];
        if (in_.size() == 3)
        {
            // Direct index_add: inputs: self(0), index(1), source(2); output: out(0).
            // CANN aclnnIndexAdd mutates self in place even when out != self.
            // Copy self -> out first and pass out as both self and out so the
            // input buffer stays untouched (skipping copy when aliased in-place).
            CHECK(in_[0]->is_contiguous());
            CHECK(in_[0]->size == out_[0]->size);
            if (out_[0]->mem_ptr != in_[0]->mem_ptr && out_[0]->size > 0)
            {
                auto copied = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                    in_[0]->mem_ptr, in_[0]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                CHECK(copied == ACL_SUCCESS) << "IndexAdd base copy failed: " << copied;
            }
        } else {
            // IndexSelect backward: inputs: dout(0), index(1); output: dx(0)
            zeroOutput(0);
        }
        ret = aclnnIndexAddGetWorkspaceSize(
            out, axis, inputTensors[1], src, alpha, out, &workspaceSize, &executor);
        launch(ret, aclnnIndexAdd, true);
        return;
    }

    bool acl_eager_memset_zero(void* ptr, size_t size, int dev_id)
    {
        if (!ptr || size == 0) return true;
        const int prev_dev = acl_runtime_current_device();
        const int target_dev = (dev_id >= 0) ? dev_id : prev_dev;
        struct DeviceRestoreGuard {
            int prev = -1;
            bool active = false;
            ~DeviceRestoreGuard() {
                if (active && prev >= 0) aclrtSetDevice(prev);
            }
        } dev_guard;
        if (target_dev >= 0 && target_dev != prev_dev)
        {
            auto dret = aclrtSetDevice(target_dev);
            if (dret != ACL_SUCCESS)
                LOGf << "ACL memset zero aclrtSetDevice(" << target_dev << ") failed, return code "
                     << dret << " " << acl_error_to_string(dret);
            dev_guard.prev = prev_dev;
            dev_guard.active = true;
        }
        aclrtStream stream = acl_current_stream();
        // aclrtMemsetAsync on Ascend 910B3 incurs ~650 us host driver stall;
        // aclnnInplaceZero enqueues an async AI Core zero-fill in ~15 us.
        if (target_dev == acl_runtime_current_device())
        {
            const bool use_f32 = ((size & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u);
            const int64_t count = use_f32 ? static_cast<int64_t>(size >> 2) : static_cast<int64_t>(size);
            const aclDataType dt = use_f32 ? ACL_FLOAT : ACL_UINT8;
            struct ScratchGuard {
                AclRunnerScratch* s;
                ~ScratchGuard() { acl_scratch_release(s); }
            } guard{acl_scratch_acquire()};
            auto& pool = guard.s->descriptors;
            const std::vector<int64_t> sh{count};
            ScopedRecycledTensor t{&pool, nullptr};
            if (AcquireAclTensor(pool, sh, ptr, static_cast<int64_t>(size), dt, &t.tensor, false, nullptr) == ACL_SUCCESS)
            {
                uint64_t ws_size = 0;
                aclOpExecutor* executor = nullptr;
                auto ws_ret = aclnnInplaceZeroGetWorkspaceSize(t.tensor, &ws_size, &executor);
                if (ws_ret == ACL_SUCCESS)
                {
                    if (ws_size > 0) mallocWorkSpace(ws_size);
                    auto lret = aclnnInplaceZero(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, stream);
                    if (lret == ACL_SUCCESS)
                    {
                        if (runtime_device_state().sync_run)
                        {
                            auto sret = aclrtSynchronizeStream(stream);
                            if (sret != ACL_SUCCESS)
                                LOGf << "ACL InplaceZero sync failed, return code " << sret
                                     << " " << acl_error_to_string(sret);
                        }
                        return true;
                    }
                }
            }
        }
        auto mret = aclrtMemsetAsync(ptr, size, 0, size, stream);
        if (mret != ACL_SUCCESS)
            LOGf << "ACL memset zero failed, return code " << mret
                 << " " << acl_error_to_string(mret);
        if (runtime_device_state().sync_run)
        {
            auto sret = aclrtSynchronizeStream(stream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL memset zero sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }

    bool acl_eager_gather(Var* x, int dim, Var* idx, Var* out)
    {
        if (!x || !idx || !out || !x->mem_ptr || !idx->mem_ptr || !out->mem_ptr)
            return false;
        const size_t ndim = x->shape.size();
        if (ndim < 1 || ndim > 8 || idx->shape.size() != ndim || out->shape != idx->shape)
            return false;
        if (dim < 0 || dim >= static_cast<int>(ndim))
            return false;
        for (size_t a = 0; a < ndim; ++a) {
            if (static_cast<int>(a) != dim && idx->shape[a] > x->shape[a])
                return false;
        }
        if (x->num <= 0 || idx->num <= 0 || out->num <= 0)
            return false;
        if (!x->is_contiguous() || !idx->is_contiguous() || !out->is_contiguous())
            return false;
        const NanoString dt = x->dtype();
        if (dt != out->dtype())
            return false;
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
            && dt != ns_int32 && dt != ns_int64 && dt != ns_int16
            && dt != ns_int8 && dt != ns_uint8 && dt != ns_bool && dt != ns_complex64)
            return false;
        if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            return false;
        if (dt == ns_complex64 && (!acl_complex_layout(x) || !acl_complex_layout(out, true)
                || x->shares_allocation_with(out) || idx->shares_allocation_with(out)))
            return false;
        const NanoString idt = idx->dtype();
        if (idt != ns_int32 && idt != ns_int64)
            return false;
        struct ScratchGuard {
            AclRunnerScratch* s;
            ~ScratchGuard() { acl_scratch_release(s); }
        } guard{acl_scratch_acquire()};
        auto& pool = guard.s->descriptors;

        auto make_shape = [](const Var* v) {
            std::vector<int64_t> sh(v->shape.size());
            for (size_t i = 0; i < v->shape.size(); ++i) sh[i] = v->shape[i];
            return sh;
        };
        const auto x_sh = make_shape(x);
        const auto idx_sh = make_shape(idx);
        const auto out_sh = make_shape(out);
        const aclDataType x_acl_dt = acl_payload_dtype(x);
        const aclDataType idx_acl_dt = get_dtype(idx->dtype());
        const aclDataType out_acl_dt = acl_payload_dtype(out);

        ScopedRecycledTensor x_t{&pool, nullptr};
        ScopedRecycledTensor idx_t{&pool, nullptr};
        ScopedRecycledTensor out_t{&pool, nullptr};
        if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, x_acl_dt, &x_t.tensor, false, x) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, idx_sh, idx->mem_ptr, idx->size, idx_acl_dt, &idx_t.tensor, false, idx) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, out_acl_dt, &out_t.tensor, false, out) != ACL_SUCCESS)
            return false;

        uint64_t ws_size = 0;
        aclOpExecutor* executor = nullptr;
        auto ws_ret = aclnnGatherGetWorkspaceSize(
            x_t.tensor, static_cast<int64_t>(dim), idx_t.tensor, out_t.tensor,
            &ws_size, &executor);
        if (ws_ret != ACL_SUCCESS)
            return false;
        if (ws_size > 0)
            mallocWorkSpace(ws_size);
        auto launch_ret = aclnnGather(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
        if (launch_ret != ACL_SUCCESS)
            LOGf << "ACL Gather launch failed, return code " << launch_ret
                 << " " << acl_error_to_string(launch_ret);
        if (runtime_device_state().sync_run) {
            auto sret = aclrtSynchronizeStream(aclstream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL Gather sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }

} // namespace jittor
