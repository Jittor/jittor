#include "acl_fused_ascendc.h"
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

    // One AIV owns the status and scans bounded UB tiles. In particular there
    // are no racing stores of a 64-bit diagnostic from different blocks.
    constexpr const char* bounds_source = R"ASCENDC(
#include "kernel_operator.h"
using namespace AscendC;

template<HardEvent event>
__aicore__ inline void fence(TPipe& pipe) {
    auto id = static_cast<event_t>(pipe.FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template<class T>
__aicore__ inline void clamp_ids(GM_ADDR src, GM_ADDR dst, GM_ADDR status,
                                 uint64_t count, int64_t rows) {
    constexpr uint32_t tile = 512;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, tile * sizeof(T));
    auto ids = buf.Get<T>();
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer((__gm__ T*)src);
    output.SetGlobalBuffer((__gm__ T*)dst);
    bool invalid = false;
    int64_t bad = 0;
    for (uint64_t offset = 0; offset < count; offset += tile) {
        uint32_t n = count - offset < tile ? count - offset : tile;
        DataCopyExtParams copy{1, n * (uint32_t)sizeof(T), 0, 0, 0};
        DataCopyPad(ids, input[offset], copy, DataCopyPadExtParams<T>{});
        fence<HardEvent::MTE2_S>(pipe);
        for (uint32_t i = 0; i < n; ++i) {
            int64_t value = ids.GetValue(i);
            if (value < 0 || value >= rows) {
                invalid = true;
                bad = value;
                ids.SetValue(i, 0);
            }
        }
        fence<HardEvent::S_MTE3>(pipe);
        DataCopyPad(output[offset], ids, copy);
        // Finish reading this tile before reusing UB for input or status.
        PipeBarrier<PIPE_ALL>();
    }
    // A valid launch must not erase a prior error in an unsynchronized batch.
    if (invalid) {
        GlobalTensor<int64_t> flag;
        flag.SetGlobalBuffer((__gm__ int64_t*)status);
        auto record = buf.Get<int64_t>();
        record.SetValue(0, 1);
        record.SetValue(1, bad);
        record.SetValue(2, rows);
        fence<HardEvent::S_MTE3>(pipe);
        DataCopyPad(flag, record, DataCopyExtParams{1, 24, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void jt_embedding_kernel(
    GM_ADDR src, GM_ADDR dst, GM_ADDR status, uint64_t n, int64_t rows, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (width == 4) clamp_ids<int32_t>(src, dst, status, n, rows);
    else clamp_ids<int64_t>(src, dst, status, n, rows);
}

extern "C" void jt_embedding_bounds(void* src, void* dst, void* status, uint64_t n,
                                    int64_t rows, uint32_t width, void* stream) {
    jt_embedding_kernel<<<1, nullptr, stream>>>(
        (uint8_t*)src, (uint8_t*)dst, (uint8_t*)status, n, rows, width);
}
)ASCENDC";

    void capture_indices(BaseOpRunner& runner, uint64_t& bytes, aclOpExecutor*& exec,
                         Var* ids, int64 rows,
                         const std::vector<int64_t>& shape, aclTensor*& desc) {
        using Launch = void (*)(void*, void*, void*, uint64_t, int64_t, uint32_t, void*);
        static auto launch = reinterpret_cast<Launch>(acl_compile_ascendc_kernel(
            "acl_embedding_bounds", bounds_source, "jt_embedding_bounds"));
        USER_CHECK(launch) << "Cannot compile ACL embedding bounds check";
        auto scratch = acl_capture_embedding_scratch(ids->size);
        aclTensor* dense = nullptr;
        auto ret = CreateAclTensor(shape, scratch.ids, ids->size, get_dtype(ids->dtype()), &dense);
        USER_CHECK(ret == ACL_SUCCESS && dense) << "Cannot create safe embedding descriptor" << ret;
        std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> guard(dense, aclDestroyTensor);
        void* input = ids->mem_ptr;
        if (!ids->is_contiguous()) {
            // Pack into the scratch descriptor, then clamp each tile in place.
            ret = aclnnInplaceCopyGetWorkspaceSize(dense, desc, &bytes, &exec);
            USER_CHECK(ret == ACL_SUCCESS && exec)
                << "ACL embedding index pack workspace query failed" << ret;
            auto checked_copy = [](void* ws, uint64_t ws_size, aclOpExecutor* e, aclrtStream s) -> aclnnStatus {
                const auto st = aclnnInplaceCopy(ws, ws_size, e, s);
                USER_CHECK(st == ACL_SUCCESS)
                    << "ACL embedding index pack launch failed" << st;
                return st;
            };
            runner.launch(ret, checked_copy, false);
            input = scratch.ids;
        }
        launch(input, scratch.ids, scratch.status, ids->num, rows, ids->dsize(), aclstream);
        const auto error = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        USER_CHECK(error == ACL_SUCCESS) << "ACL embedding bounds launch failed" << error;
        aclDestroyTensor(desc);
        desc = guard.release();
    }

    void validate_indices(Var* ids, int64 rows, BaseOpRunner& runner,
                          uint64_t& bytes, aclOpExecutor*& exec,
                          const std::vector<int64_t>& shape, aclTensor*& desc) {
        if (!ids->num) return;
        USER_CHECK(rows > 0) << "embedding index out of range for empty weight";
        USER_CHECK(ids->dtype() == ns_int32 || ids->dtype() == ns_int64)
            << "embedding requires int32 or int64 indices";
        if (graph_capture_active() || acl_graph_capture_active())
            return capture_indices(runner, bytes, exec, ids, rows, shape, desc);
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
        validate_indices(in_[1], in_[0]->shape[0], *this, workspaceSize, executor,
                         inputShapes[1], inputTensors[1]);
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
        validate_indices(in_[1], numEmbeddings, *this, workspaceSize, executor,
                         inputShapes[1], inputTensors[1]);
        ret = aclnnEmbeddingDenseBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], numEmbeddings, paddingIdx,
            scaleGradByFreq, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnEmbeddingDenseBackward, true);

        return;
    }

}
