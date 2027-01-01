#include <stdexcept>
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
#include "embedding_op_acl.h"
#include "acl_runtime.h"
#include "runtime/graph_capture.h"
#include "mem/allocator/foreign_allocator.h"
#include "ops/composite/contiguous_op.h"

namespace jittor
{
    namespace {
    // No buffer or Var ownership. Reuse a proof only for the same dense
    // byte range, index width, table size and shared mutation generation.
    struct CheckedIndices {
        uint64 identity, version;
        const void* address;
        int64 count, rows;
        uint32 dtype;
    };

    template<class T>
    void check_rows(const void* data, int64 count, int64 rows) {
        const auto* ids = static_cast<const T*>(data);
        for (int64 i = 0; i < count; ++i) {
            USER_CHECK(ids[i] >= 0 && ids[i] < rows)
                << "embedding index out of range:" << ids[i] << "for" << rows << "rows";
        }
    }

    void validate_indices(Var* ids, int64 rows) {
        if (!ids->num) return;
        USER_CHECK(rows > 0) << "embedding index out of range for empty weight";
        USER_CHECK(ids->dtype() == ns_int32 || ids->dtype() == ns_int64)
            << "embedding requires int32 or int64 indices";
        // A host check made while recording would not be replayed when
        // dynamic ids change. Never record an unchecked lookup.
        if (graph_capture_active() || acl_graph_capture_active()) {
            const char* reason = "ACL embedding bounds validation requires execution outside graph capture";
            graph_capture_refuse(reason, false);
            throw std::runtime_error(reason);
        }
        const bool dense = ids->is_contiguous();
        auto token = ids->storage_version_token();
        const auto start = reinterpret_cast<uintptr_t>(ids->mem_ptr);
        // A kept producer can overwrite the same output allocation on each
        // replay without an in-place version bump. Only cache finished leaves
        // with no producer or storage alias that could recompute their bytes.
        const bool reusable = dense && ids->is_finished() && !ids->flag(VarFlags::_kept) &&
            ids->_inputs.empty() && !ids->share_src && !ids->share_next &&
            !ids->borrowed_storage && !ids->capture_owners &&
            !token->externally_visible.load(std::memory_order_acquire) && !acl_live_graphs() &&
            !foreign_allocation_overlaps(acl_runtime_current_device(), start, start + ids->size);
        static thread_local CheckedIndices recent[16] = {};
        static thread_local size_t next = 0;
        const uint64 version = token->value.load(std::memory_order_acquire);
        if (reusable) {
            for (const auto& entry : recent) {
                if (entry.identity == token->identity && entry.version == version &&
                        entry.address == ids->mem_ptr && entry.count == ids->num &&
                        entry.rows == rows && entry.dtype == ids->dtype().data)
                    return;
            }
        }

        const auto span = dense ? ids->size : ids->storage_span_bytes();
        USER_CHECK(span > 0) << "Invalid embedding index storage span";
        Allocation host(cpu_allocator, span);
        auto status = aclrtSynchronizeStream(aclstream);
        USER_CHECK(status == ACL_SUCCESS) << "ACL embedding index synchronization failed" << status;
        status = aclrtMemcpy(host.ptr, span, ids->mem_ptr, span, ACL_MEMCPY_DEVICE_TO_HOST);
        USER_CHECK(status == ACL_SUCCESS) << "ACL embedding index read failed" << status;
        auto check = [&](const void* data) {
            if (ids->dtype() == ns_int32) check_rows<int32_t>(data, ids->num, rows);
            else check_rows<int64_t>(data, ids->num, rows);
        };
        if (!dense) {
            Allocation packed(cpu_allocator, ids->size);
            pack_strided_cpu(ids, host.ptr, packed.ptr);
            check(packed.ptr);
            return;
        }
        check(host.ptr);
        if (reusable)
            recent[next++ % 16] = {token->identity, version, ids->mem_ptr, ids->num,
                                     rows, ids->dtype().data};
    }
    } // namespace

    EmbeddingOpRunner::EmbeddingOpRunner() : BaseOpRunner("Embedding")
    {
    }

    void EmbeddingOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        validate_indices(in_[1], in_[0]->shape[0]);
        ret = aclnnEmbeddingGetWorkspaceSize(inputTensors[0], inputTensors[1], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnEmbedding, true);

        return;
    }

    EmbeddingBackwardOpRunner::EmbeddingBackwardOpRunner() : BaseOpRunner("EmbeddingBackward")
    {
    }

    void EmbeddingBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<EmbeddingAttr *>(op_attr.get());
        auto numEmbeddings = attr->numEmbeddings;
        auto paddingIdx = attr->paddingIdx;
        auto scaleGradByFreq = attr->scaleGradByFreq;
        validate_indices(in_[1], numEmbeddings);
        ret = aclnnEmbeddingDenseBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], numEmbeddings, paddingIdx,
            scaleGradByFreq, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnEmbeddingDenseBackward, true);

        return;
    }

}
