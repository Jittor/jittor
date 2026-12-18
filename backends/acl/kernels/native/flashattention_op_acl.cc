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
#include "runtime/rng_state.h"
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
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include "acl_runtime.h"
#include "runtime/graph_capture.h"
#include <aclnnop/aclnn_prompt_flash_attention_v3.h>
#include <aclnnop/aclnn_fused_infer_attention_score_v2.h>
#include "flashattention_op_acl.h"

namespace jittor
{
    FlashAttentionOpRunner::FlashAttentionOpRunner() : BaseOpRunner("FlashAttention")
    {
    }

    void FlashAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<FlashAttentionAttr *>(op_attr.get());
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> prefix(
            attr->prefix.empty() ? nullptr : aclCreateIntArray(attr->prefix.data(), attr->prefix.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> qstart(
            attr->qStartIdx.empty() ? nullptr : aclCreateIntArray(attr->qStartIdx.data(), attr->qStartIdx.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> kvstart(
            attr->kvStartIdx.empty() ? nullptr : aclCreateIntArray(attr->kvStartIdx.data(), attr->kvStartIdx.size()),
            aclDestroyIntArray);
        char *layout = const_cast<char *>(attr->inputLayout.data());
        aclTensor *drop_mask_tensor = attr->hasDropmask ? inputTensors[4] : nullptr;
        if (!attr->hasDropmask && attr->keepProb < 1.0 && attr->keepProb > 0.0
                && outputTensors.size() >= 4)
        {
            int64_t b = 0, n = attr->headNum, sq = 0, sk = 0;
            if (attr->inputLayout == "BNSD")
            {
                b = inputShapes[0][0]; n = inputShapes[0][1]; sq = inputShapes[0][2]; sk = inputShapes[1][2];
            }
            else if (attr->inputLayout == "BSND")
            {
                b = inputShapes[0][0]; sq = inputShapes[0][1]; n = inputShapes[0][2]; sk = inputShapes[1][1];
            }
            else if (attr->inputLayout == "BSH")
            {
                b = inputShapes[0][0]; sq = inputShapes[0][1]; sk = inputShapes[1][1];
            }
            else if (attr->inputLayout == "SBH")
            {
                sq = inputShapes[0][0]; b = inputShapes[0][1]; sk = inputShapes[1][0];
            }
            else
            {
                USER_CHECK(false) << "FlashAttention: unsupported inputLayout " << attr->inputLayout;
            }
            int64_t mask_dims[4] = {b, n, sq, sk};
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> mask_shape(
                aclCreateIntArray(mask_dims, 4), aclDestroyIntArray);
            const int64_t total_elems = b * n * sq * sk;
            const auto rng = reserve_acl_random(acl_runtime_current_device(), total_elems);
            ret = aclnnDropoutGenMaskV2GetWorkspaceSize(
                mask_shape.get(), 1.0 - attr->keepProb, rng.seed, rng.offset,
                get_dtype(in_[0]->dtype()), outputTensors[3],
                &workspaceSize, &executor);
            launch(ret, aclnnDropoutGenMaskV2, false);
            workspaceSize = 0;
            executor = nullptr;
            drop_mask_tensor = outputTensors[3];
        }
        auto all_zero_vec = [](const std::vector<int64_t> &v) {
            for (int64_t x : v) if (x != 0) return false;
            return true;
        };
        const NanoString q_dt = in_.empty() ? ns_float32 : in_[0]->dtype();
        const bool is_310p = (std::strncmp(acl_soc_name(), "Ascend310", 9) == 0);
        int64_t fa_sq = 0, fa_sk = 0, fa_d = 0;
        if (inputShapes.size() >= 2)
        {
            if (attr->inputLayout == "BNSD" && inputShapes[0].size() == 4 && inputShapes[1].size() == 4)
            {
                fa_sq = inputShapes[0][2]; fa_sk = inputShapes[1][2]; fa_d = inputShapes[0][3];
            }
            else if (attr->inputLayout == "BSND" && inputShapes[0].size() == 4 && inputShapes[1].size() == 4)
            {
                fa_sq = inputShapes[0][1]; fa_sk = inputShapes[1][1]; fa_d = inputShapes[0][3];
            }
            else if (attr->inputLayout == "BSH" && inputShapes[0].size() == 3 && inputShapes[1].size() == 3
                     && attr->headNum > 0 && (inputShapes[0][2] % attr->headNum) == 0)
            {
                fa_sq = inputShapes[0][1]; fa_sk = inputShapes[1][1]; fa_d = inputShapes[0][2] / attr->headNum;
            }
            else if (attr->inputLayout == "SBH" && inputShapes[0].size() == 3 && inputShapes[1].size() == 3
                     && attr->headNum > 0 && (inputShapes[0][2] % attr->headNum) == 0)
            {
                fa_sq = inputShapes[0][0]; fa_sk = inputShapes[1][0]; fa_d = inputShapes[0][2] / attr->headNum;
            }
        }
        const bool can_use_fa_v1 = (
            !is_310p
            && attr->psetype == 0
            && !attr->hasRealshift
            && !drop_mask_tensor
            && attr->keepProb == 1.0
            && (attr->sparseMode == 0 || attr->sparseMode == 2)
            && (!attr->hasAttentmask || attr->sparseMode == 2)
            && fa_sq > 1 && fa_sq == fa_sk && fa_sq <= 2048
            && fa_d > 0 && fa_d <= 256 && (fa_d % 16) == 0
            && all_zero_vec(attr->prefix)
            && all_zero_vec(attr->qStartIdx)
            && all_zero_vec(attr->kvStartIdx)
            && (q_dt == ns_float16 || q_dt == ns_bfloat16)
            && outputTensors.size() >= 3
        );
        if (can_use_fa_v1)
        {
            ret = aclnnFlashAttentionScoreGetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2],
                nullptr, nullptr, nullptr,
                attr->hasAttentmask ? inputTensors[6] : nullptr, nullptr,
                attr->scale, attr->keepProb, attr->preToken, attr->nextToken,
                attr->headNum, layout, attr->innerPrecise, attr->sparseMode,
                outputTensors[0], outputTensors[1], nullptr, outputTensors[2],
                &workspaceSize, &executor);
            launch(ret, aclnnFlashAttentionScore, true);
            return;
        }
        ret = aclnnFlashAttentionScoreV2GetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], attr->hasRealshift ? inputTensors[3] : nullptr, drop_mask_tensor, nullptr, attr->hasAttentmask ? inputTensors[6] : nullptr, prefix.get(), qstart.get(), kvstart.get(), attr->scale, attr->keepProb, attr->preToken, attr->nextToken, attr->headNum, layout, attr->innerPrecise, attr->sparseMode, attr->psetype, outputTensors[0], outputTensors[1], nullptr, outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnFlashAttentionScoreV2, true);
        return;
    }

    FlashAttentionBackwardOpRunner::FlashAttentionBackwardOpRunner() : BaseOpRunner("FlashAttentionBackward")
    {
    }

    void FlashAttentionBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<FlashAttentionAttr *>(op_attr.get());
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> prefix(
            attr->prefix.empty() ? nullptr : aclCreateIntArray(attr->prefix.data(), attr->prefix.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> qstart(
            attr->qStartIdx.empty() ? nullptr : aclCreateIntArray(attr->qStartIdx.data(), attr->qStartIdx.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> kvstart(
            attr->kvStartIdx.empty() ? nullptr : aclCreateIntArray(attr->kvStartIdx.data(), attr->kvStartIdx.size()),
            aclDestroyIntArray);
        char *layout = const_cast<char *>(attr->inputLayout.data());
        const bool use_dropmask = attr->hasDropmask || (attr->keepProb < 1.0 && attr->keepProb > 0.0);
        ret = aclnnFlashAttentionScoreGradV2GetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3], attr->hasRealshift ? inputTensors[4] : nullptr, use_dropmask ? inputTensors[5] : nullptr, nullptr, attr->hasAttentmask ? inputTensors[7] : nullptr, inputTensors[8], inputTensors[9], nullptr, inputTensors[10], prefix.get(), qstart.get(), kvstart.get(), attr->scale, attr->keepProb, attr->preToken, attr->nextToken, attr->headNum, layout, attr->innerPrecise, attr->sparseMode, attr->psetype, outputTensors[0], outputTensors[1], outputTensors[2], nullptr, &workspaceSize, &executor);

        launch(ret, aclnnFlashAttentionScoreGradV2, true);
        return;
    }

    PromptFlashAttentionOpRunner::PromptFlashAttentionOpRunner() : BaseOpRunner("PromptFlashAttention")
    {
    }

    void PromptFlashAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<PromptFlashAttentionAttr *>(op_attr.get());
        CHECK(attr != nullptr && (in_.size() == 3 || in_.size() == 4) && out_.size() == 1);
        const bool has_mask = in_.size() == 4;
        const bool is_310p = std::strncmp(acl_soc_name(), "Ascend310P", 10) == 0;
        const auto q_dtype = in_[0]->dtype();
        CHECK(in_[1]->dtype() == q_dtype && in_[2]->dtype() == q_dtype
              && (!has_mask || in_[3]->dtype() == ns_bool));
        CHECK(inputShapes[0].size() == 4 && inputShapes[1].size() == 4
              && inputShapes[2] == inputShapes[1] && outputShapes[0] == inputShapes[0]);
        CHECK(inputShapes[0][0] == inputShapes[1][0] && inputShapes[0][3] == inputShapes[1][3]);
        const int64 length = inputShapes[0][2];
        CHECK(length > 0 && inputShapes[1][2] > 0 && attr->headNum == inputShapes[0][1]);
        int64_t kv_heads = 0;
        if (is_310p) {
            CHECK(!attr->causal || has_mask);
            CHECK(q_dtype == ns_float16);
            CHECK(inputShapes[0][1] == inputShapes[1][1]);
            if (has_mask) {
                CHECK(inputShapes[1] == inputShapes[0] && length % 128 == 0);
                CHECK(inputShapes[3] == std::vector<int64_t>({length, length}));
            } else {
                CHECK(!attr->causal && (inputShapes[0][3] == 64 || inputShapes[0][3] == 128));
            }
        } else {
            CHECK(q_dtype == ns_float16 || q_dtype == ns_bfloat16);
            CHECK(inputShapes[1][1] > 0 && inputShapes[0][1] % inputShapes[1][1] == 0);
            kv_heads = attr->keyValueHeadNum > 0 ? attr->keyValueHeadNum : inputShapes[1][1];
            CHECK(kv_heads == inputShapes[1][1]);
            if (attr->sparseMode == 2) {
                CHECK(has_mask);
            }
        }
        char layout[] = "BNSD";
        const int64_t next_tokens = (attr->causal || attr->sparseMode == 2) ? 0LL : 2147483647LL;
        ret = aclnnPromptFlashAttentionV3GetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], nullptr, has_mask ? inputTensors[3] : nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            attr->headNum, attr->scale, 2147483647LL,
            next_tokens, layout, kv_heads, attr->sparseMode, attr->innerPrecise,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnPromptFlashAttentionV3, true);
    }

    FusedInferAttentionOpRunner::FusedInferAttentionOpRunner() : BaseOpRunner("FusedInferAttention")
    {
    }

    void FusedInferAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<FusedInferAttentionAttr *>(op_attr.get());
        CHECK(attr != nullptr && in_.size() >= 3 && out_.size() == 1);
        aclTensor *keyTensor = inputTensors[1];
        aclTensor *valTensor = inputTensors[2];
        aclTensor *pseTensor = nullptr;
        aclTensor *maskTensor = nullptr;
        size_t next_idx = 3;
        if (attr->hasPse) {
            CHECK(next_idx < inputTensors.size());
            pseTensor = inputTensors[next_idx++];
        }
        if (attr->hasAttenMask) {
            CHECK(next_idx < inputTensors.size());
            maskTensor = inputTensors[next_idx++];
        }
        CHECK(next_idx == inputTensors.size());
        auto keyList = aclCreateTensorList(&keyTensor, 1);
        auto valList = aclCreateTensorList(&valTensor, 1);
        aclIntArray *seqQ = attr->actualSeqLengths.empty()
            ? nullptr
            : aclCreateIntArray(attr->actualSeqLengths.data(), attr->actualSeqLengths.size());
        aclIntArray *seqKv = attr->actualSeqLengthsKv.empty()
            ? nullptr
            : aclCreateIntArray(attr->actualSeqLengthsKv.data(), attr->actualSeqLengthsKv.size());
        char *layout = const_cast<char *>(attr->inputLayout.data());
        ret = aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
            inputTensors[0], keyList, valList, pseTensor, maskTensor,
            seqQ, seqKv, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            attr->headNum, attr->scale, attr->preToken, attr->nextToken,
            layout, attr->keyValueHeadNum, attr->sparseMode, attr->innerPrecise,
            /*blockSize=*/0, /*antiquantMode=*/0, /*softmaxLseFlag=*/false,
            /*keyAntiquantMode=*/0, /*valueAntiquantMode=*/0,
            outputTensors[0], nullptr, &workspaceSize, &executor);
        launch(ret, aclnnFusedInferAttentionScoreV2, true);
        if (seqQ) aclDestroyIntArray(seqQ);
        if (seqKv) aclDestroyIntArray(seqKv);
    }

    IncreFlashAttentionOpRunner::IncreFlashAttentionOpRunner() : BaseOpRunner("IncreFlashAttention")
    {
    }

    void IncreFlashAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<IncreFlashAttentionAttr *>(op_attr.get());
        aclTensor *keyTensor = nullptr;
        aclTensor *valueTensor = nullptr;
        aclTensor *blockTable = nullptr;
        aclTensor *attenMask = nullptr;
        aclTensor *keyView = nullptr;
        aclTensor *valueView = nullptr;
        if (attr->hasBlockTable)
        {
            CHECK(inputShapes.size() == 3 || inputShapes.size() == 4);
            CHECK(inputShapes[1].size() == 5);
            auto &cacheShape = inputShapes[1];
            int64_t blocks = 0, blockSize = 0, width = 0, valueOffset = 0;
            std::vector<int64_t> viewStrides;
            if (cacheShape[1] == 2)
            {
                blocks = cacheShape[0];
                blockSize = cacheShape[2];
                width = cacheShape[3] * cacheShape[4];
                viewStrides = {2 * blockSize * width, width, 1};
                valueOffset = blockSize * width;
            }
            else
            {
                CHECK(cacheShape[0] == 2);
                blocks = cacheShape[1];
                blockSize = cacheShape[2];
                width = cacheShape[3] * cacheShape[4];
                viewStrides = {blockSize * width, width, 1};
                valueOffset = blocks * blockSize * width;
            }
            std::vector<int64_t> viewDims{blocks, blockSize, width};
            keyView = aclCreateTensor(
                viewDims.data(), viewDims.size(), get_dtype(in_[1]->dtype()),
                viewStrides.data(), 0, aclFormat::ACL_FORMAT_ND,
                cacheShape.data(), cacheShape.size(), in_[1]->mem_ptr);
            valueView = aclCreateTensor(
                viewDims.data(), viewDims.size(), get_dtype(in_[1]->dtype()),
                viewStrides.data(), valueOffset, aclFormat::ACL_FORMAT_ND,
                cacheShape.data(), cacheShape.size(), in_[1]->mem_ptr);
            CHECK(keyView != nullptr);
            CHECK(valueView != nullptr);
            keyTensor = keyView;
            valueTensor = valueView;
            blockTable = inputTensors[2];
            if (inputShapes.size() == 4)
            {
                CHECK(in_[3]->dtype() == ns_bool);
                attenMask = inputTensors[3];
            }
        }
        else
        {
            CHECK(inputTensors.size() == 3 || inputTensors.size() == 4);
            keyTensor = inputTensors[1];
            valueTensor = inputTensors[2];
            if (inputTensors.size() == 4)
            {
                CHECK(in_[3]->dtype() == ns_bool);
                attenMask = inputTensors[3];
            }
        }
        // The executor retains these lists through the execute call.
        auto key = aclCreateTensorList(&keyTensor, 1);
        auto value = aclCreateTensorList(&valueTensor, 1);
        aclIntArray *actualSeqLengths = nullptr;
        if (!attr->actualSeqLengths.empty())
        {
            actualSeqLengths = aclCreateIntArray(
                attr->actualSeqLengths.data(), attr->actualSeqLengths.size());
        }
        char *layout = const_cast<char *>(attr->inputLayout.data());
        ret = aclnnIncreFlashAttentionV4GetWorkspaceSize(
            inputTensors[0], key, value, nullptr, attenMask, actualSeqLengths,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            blockTable, nullptr, attr->headNum, attr->scale, layout,
            attr->keyValueHeadNum, attr->blockSize, attr->innerPrecise, outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnIncreFlashAttentionV4, true);
        if (actualSeqLengths != nullptr)
            aclDestroyIntArray(actualSeqLengths);
        if (keyView != nullptr)
            aclDestroyTensor(keyView);
        if (valueView != nullptr)
            aclDestroyTensor(valueView);
        return;
    }

    KVCacheMemcpyOpRunner::KVCacheMemcpyOpRunner()
        : BaseOpRunner("KVCacheMemcpy")
    {
    }

    void KVCacheMemcpyOpRunner::run()
    {
        // Cache writes use aclrtMemcpyAsync and have no aclnn workspace or
        // launcher. Keep this exception local to the concrete copy runner;
        // BaseOpRunner still rejects every unregistered operator.
        auto entry = acl_op_registry().end();
        try
        {
            setupInputDesc();
            setupOutputDesc();
            executeOp(entry);
            cleanupDesc();
        }
        catch (...)
        {
            // A failed setup may have constructed only part of either vector.
            // Drain queued copies before releasing descriptors and preserve
            // the original exception, including the original copy error.
            aclrtSynchronizeStream(aclstream);
            for (auto *&tensor : inputTensors)
                if (tensor) { aclDestroyTensor(tensor); tensor = nullptr; }
            for (auto *&tensor : outputTensors)
                if (tensor) { aclDestroyTensor(tensor); tensor = nullptr; }
            throw;
        }
    }

    void KVCacheMemcpyOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<KVCacheMemcpyAttr *>(op_attr.get());
        CHECK(in_.size() == 3);
        CHECK(out_.size() == 1);
        // The input edge materializes the old cache before this partial write.
        // outputs= requests sharing, but a materialized broadcast initializer
        // can have a different buffer. Preserve its untouched rows explicitly.
        CHECK(inputShapes[2] == outputShapes[0]);
        CHECK(in_[2]->is_contiguous());
        CHECK(in_[2]->size == out_[0]->size);
        if (in_[2]->mem_ptr != out_[0]->mem_ptr)
        {
            ret = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                in_[2]->mem_ptr, in_[2]->size,
                ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            if (ret != ACL_SUCCESS)
                LOGf << name << ": previous cache copy failed. ERROR:" << ret;
        }
        CHECK(inputShapes[0].size() == 3);
        CHECK(inputShapes[1] == inputShapes[0]);
        CHECK(outputShapes[0].size() == 5);
        CHECK(outputShapes[0][1] == 2);
        CHECK(outputShapes[0][2] == attr->blockSize);
        CHECK(outputShapes[0][3] == inputShapes[0][1]);
        CHECK(outputShapes[0][4] == inputShapes[0][2]);
        CHECK(attr->slots.size() >= size_t(inputShapes[0][0]));
        CHECK(in_[0]->size == in_[1]->size);

        int64_t tokens = inputShapes[0][0];
        int64_t tokenBytes = tokens > 0 ? in_[0]->size / tokens : 0;
        int64_t capacity = outputShapes[0][0] * attr->blockSize;
        auto *cache = static_cast<char *>(out_[0]->mem_ptr);
        auto *key = static_cast<char *>(in_[0]->mem_ptr);
        auto *value = static_cast<char *>(in_[1]->mem_ptr);
        for (int64_t token = 0; token < tokens; ++token)
        {
            int64_t slot = attr->slots[token];
            if (slot < 0 || slot >= capacity)
                continue;
            int64_t block = slot / attr->blockSize;
            int64_t offset = slot % attr->blockSize;
            int64_t keyRow = block * 2 * attr->blockSize + offset;
            int64_t valueRow = keyRow + attr->blockSize;
            int64_t keyOffset = keyRow * tokenBytes;
            int64_t valueOffset = valueRow * tokenBytes;
            int64_t sourceOffset = token * tokenBytes;
            ret = aclrtMemcpyAsync(
                cache + keyOffset, out_[0]->size - keyOffset,
                key + sourceOffset, tokenBytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            if (ret != ACL_SUCCESS) LOGf << name << ": key cache memcpy failed. ERROR:" << ret;
            ret = aclrtMemcpyAsync(
                cache + valueOffset, out_[0]->size - valueOffset,
                value + sourceOffset, tokenBytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            if (ret != ACL_SUCCESS) LOGf << name << ": value cache memcpy failed. ERROR:" << ret;
        }
    }

    void acl_eager_group_norm_scratch_clear() noexcept;

    namespace
    {
        constexpr int64_t kEagerSdpaCausalMaskDim = 2048;

        struct EagerSdpaDeviceScratch
        {
            void *causal_mask_ptr = nullptr;
            void *smax_ptr = nullptr;
            void *ssum_ptr = nullptr;
            size_t stat_cap_bytes = 0;
        };

        struct EagerSdpaScratchState
        {
            std::mutex mu;
            std::unordered_map<int, EagerSdpaDeviceScratch> by_device;
        };

        EagerSdpaScratchState &eager_sdpa_scratch_state()
        {
            static auto *state = new EagerSdpaScratchState();
            return *state;
        }

        void *ensure_eager_sdpa_causal_mask_locked(EagerSdpaDeviceScratch &slot)
        {
            if (slot.causal_mask_ptr)
                return slot.causal_mask_ptr;
            if (acl_live_graphs() > 0 || graph_capture_active())
                return nullptr;
            const size_t bytes = static_cast<size_t>(
                kEagerSdpaCausalMaskDim * kEagerSdpaCausalMaskDim);
            void *d_mask = nullptr;
            if (aclrtMalloc(&d_mask, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d_mask)
                return nullptr;
            std::vector<uint8_t> h_mask(bytes, 0);
            for (int64_t r = 0; r < kEagerSdpaCausalMaskDim; ++r)
            {
                uint8_t *row = h_mask.data() + static_cast<size_t>(r * kEagerSdpaCausalMaskDim);
                if (r + 1 < kEagerSdpaCausalMaskDim)
                    std::memset(row + r + 1, 1, static_cast<size_t>(kEagerSdpaCausalMaskDim - r - 1));
            }
            if (aclrtMemcpy(d_mask, bytes, h_mask.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
            {
                aclrtFree(d_mask);
                return nullptr;
            }
            slot.causal_mask_ptr = d_mask;
            return slot.causal_mask_ptr;
        }

        bool ensure_eager_sdpa_stat_buffers_locked(
            EagerSdpaDeviceScratch &slot, size_t needed_bytes, void *&smax_out, void *&ssum_out)
        {
            const size_t alloc_bytes = std::max<size_t>((needed_bytes + 255u) & ~size_t(255u), 256u);
            if (alloc_bytes > slot.stat_cap_bytes)
            {
                if (acl_live_graphs() > 0 || graph_capture_active())
                    return false;
                void *new_smax = nullptr;
                void *new_ssum = nullptr;
                if (aclrtMalloc(&new_smax, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
                    return false;
                if (aclrtMalloc(&new_ssum, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
                {
                    aclrtFree(new_smax);
                    return false;
                }
                if (slot.smax_ptr || slot.ssum_ptr)
                {
                    if (aclrtSynchronizeStream(aclstream) != ACL_SUCCESS)
                    {
                        aclrtFree(new_smax);
                        aclrtFree(new_ssum);
                        return false;
                    }
                    if (slot.smax_ptr) aclrtFree(slot.smax_ptr);
                    if (slot.ssum_ptr) aclrtFree(slot.ssum_ptr);
                }
                slot.smax_ptr = new_smax;
                slot.ssum_ptr = new_ssum;
                slot.stat_cap_bytes = alloc_bytes;
            }
            smax_out = slot.smax_ptr;
            ssum_out = slot.ssum_ptr;
            return true;
        }
    } // namespace

    void acl_eager_ops_scratch_clear() noexcept
    {
        acl_eager_group_norm_scratch_clear();
        auto &st = eager_sdpa_scratch_state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.by_device.empty()) return;
        const bool alive = acl_backend_is_alive();
        int32_t prev_dev = -1;
        const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
        int32_t cur_dev = prev_dev;
        for (auto &kv : st.by_device)
        {
            bool dev_ok = (cur_dev == kv.first) || (aclrtSetDevice(kv.first) == ACL_SUCCESS);
            if (dev_ok)
            {
                cur_dev = kv.first;
                bool sync_ok = true;
                if (alive)
                {
                    aclrtStream cs = acl_current_stream();
                    if (cs) sync_ok = (aclrtSynchronizeStream(cs) == ACL_SUCCESS);
                }
                if (sync_ok)
                {
                    if (kv.second.causal_mask_ptr) aclrtFree(kv.second.causal_mask_ptr);
                    if (kv.second.smax_ptr) aclrtFree(kv.second.smax_ptr);
                    if (kv.second.ssum_ptr) aclrtFree(kv.second.ssum_ptr);
                }
            }
            kv.second.causal_mask_ptr = nullptr;
            kv.second.smax_ptr = nullptr;
            kv.second.ssum_ptr = nullptr;
            kv.second.stat_cap_bytes = 0;
        }
        st.by_device.clear();
        if (have_prev && cur_dev != prev_dev && prev_dev >= 0)
            aclrtSetDevice(prev_dev);
    }

    bool acl_eager_sdpa(
        Var *q, Var *k, Var *v, double scale, bool is_causal, bool is_bsnd, Var *out)
    {
        if (!q || !k || !v || !out || !q->mem_ptr || !k->mem_ptr || !v->mem_ptr || !out->mem_ptr)
            return false;
        if (!std::isfinite(scale))
            return false;
        if (!q->is_contiguous() || !k->is_contiguous() || !v->is_contiguous() || !out->is_contiguous())
            return false;
        if (std::strncmp(acl_soc_name(), "Ascend310", 9) == 0)
            return false;
        if (q->shape.size() != 4 || k->shape.size() != 4 || v->shape.size() != 4 || out->shape != q->shape)
            return false;
        const NanoString dt = q->dtype();
        if (dt != ns_float16 && dt != ns_bfloat16)
            return false;
        if (k->dtype() != dt || v->dtype() != dt || out->dtype() != dt)
            return false;
        if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            return false;

        int64_t B = 0, Hq = 0, Hkv = 0, Sq = 0, Sk = 0, D = 0;
        if (is_bsnd)
        {
            B = q->shape[0]; Sq = q->shape[1]; Hq = q->shape[2]; D = q->shape[3];
            if (k->shape[0] != B || v->shape[0] != B || k->shape[1] != v->shape[1]
                || k->shape[2] != v->shape[2] || k->shape[3] != D || v->shape[3] != D)
                return false;
            Sk = k->shape[1]; Hkv = k->shape[2];
        }
        else
        {
            B = q->shape[0]; Hq = q->shape[1]; Sq = q->shape[2]; D = q->shape[3];
            if (k->shape[0] != B || v->shape[0] != B || k->shape[1] != v->shape[1]
                || k->shape[2] != v->shape[2] || k->shape[3] != D || v->shape[3] != D)
                return false;
            Hkv = k->shape[1]; Sk = k->shape[2];
        }
        if (B <= 0 || Hq <= 0 || Hkv <= 0 || Sq <= 0 || Sk <= 0 || D <= 0)
            return false;
        if ((Hq % Hkv) != 0 || D < 16 || D > 512 || (D % 16) != 0)
            return false;
        if (is_causal && Sq != Sk)
            return false;

        const bool use_fa_v1 = (Sq > 1 && Sq == Sk && Sq <= kEagerSdpaCausalMaskDim && D <= 256);
        if (!use_fa_v1)
        {
            if (is_bsnd && D != 64 && D != 128 && D != 192)
                return false;
            if (Sq == 1 && !is_causal)
                return false; // Let IFA_V4 handle single-token decode cleanly.
        }

        const int dev = acl_runtime_current_device();
        const bool need_causal_mask = is_causal && Sq > 1;
        auto &sdpa_st = eager_sdpa_scratch_state();
        std::unique_lock<std::mutex> scratch_lk(sdpa_st.mu, std::defer_lock);
        EagerSdpaDeviceScratch *slot_ptr = nullptr;
        if (need_causal_mask || use_fa_v1)
        {
            scratch_lk.lock();
            slot_ptr = &sdpa_st.by_device[dev];
        }
        void *mask_ptr = nullptr;
        if (need_causal_mask)
        {
            mask_ptr = ensure_eager_sdpa_causal_mask_locked(*slot_ptr);
            if (!mask_ptr) return false;
        }

        struct ScratchGuard {
            AclRunnerScratch *s;
            ~ScratchGuard() { acl_scratch_release(s); }
        } guard{acl_scratch_acquire()};
        auto &pool = guard.s->descriptors;

        auto make_shape = [](const Var *var) {
            return std::vector<int64_t>{var->shape[0], var->shape[1], var->shape[2], var->shape[3]};
        };
        const auto q_sh = make_shape(q);
        const auto k_sh = make_shape(k);
        const auto v_sh = make_shape(v);
        const auto out_sh = make_shape(out);
        const std::vector<int64_t> mask_sh{kEagerSdpaCausalMaskDim, kEagerSdpaCausalMaskDim};
        const aclDataType acl_dt = get_dtype(dt);
        char layout_str[5];
        std::memcpy(layout_str, is_bsnd ? "BSND" : "BNSD", 5);
        const int64_t sparse_mode = need_causal_mask ? 2 : 0;
        const int64_t next_tokens = need_causal_mask ? 0LL : 2147483647LL;

        ScopedRecycledTensor q_t{&pool, nullptr};
        ScopedRecycledTensor out_t{&pool, nullptr};
        ScopedRecycledTensor mask_t{&pool, nullptr};
        if (AcquireAclTensor(pool, q_sh, q->mem_ptr, q->size, acl_dt, &q_t.tensor, false, q) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, out) != ACL_SUCCESS)
            return false;
        if (need_causal_mask)
        {
            const int64_t mask_bytes = kEagerSdpaCausalMaskDim * kEagerSdpaCausalMaskDim;
            if (AcquireAclTensor(pool, mask_sh, mask_ptr, mask_bytes, ACL_BOOL, &mask_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
        }

        if (use_fa_v1)
        {
            const size_t stat_elems = static_cast<size_t>(B) * static_cast<size_t>(Hq)
                * static_cast<size_t>(Sq) * 8u;
            const size_t stat_bytes = stat_elems * sizeof(float);
            void *smax_ptr = nullptr;
            void *ssum_ptr = nullptr;
            if (!ensure_eager_sdpa_stat_buffers_locked(*slot_ptr, stat_bytes, smax_ptr, ssum_ptr))
                return false;
            const std::vector<int64_t> stat_sh{B, Hq, Sq, 8};

            ScopedRecycledTensor k_t{&pool, nullptr};
            ScopedRecycledTensor v_t{&pool, nullptr};
            ScopedRecycledTensor smax_t{&pool, nullptr};
            ScopedRecycledTensor ssum_t{&pool, nullptr};
            if (AcquireAclTensor(pool, k_sh, k->mem_ptr, k->size, acl_dt, &k_t.tensor, false, k) != ACL_SUCCESS)
                return false;
            if (AcquireAclTensor(pool, v_sh, v->mem_ptr, v->size, acl_dt, &v_t.tensor, false, v) != ACL_SUCCESS)
                return false;
            if (AcquireAclTensor(pool, stat_sh, smax_ptr, static_cast<int64_t>(stat_bytes), ACL_FLOAT, &smax_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
            if (AcquireAclTensor(pool, stat_sh, ssum_ptr, static_cast<int64_t>(stat_bytes), ACL_FLOAT, &ssum_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;

            uint64_t ws_size = 0;
            aclOpExecutor *executor = nullptr;
            auto ws_ret = aclnnFlashAttentionScoreGetWorkspaceSize(
                q_t.tensor, k_t.tensor, v_t.tensor,
                nullptr, nullptr, nullptr,
                need_causal_mask ? mask_t.tensor : nullptr, nullptr,
                scale, 1.0, 2147483647LL, next_tokens,
                Hq, layout_str, /*innerPrecise=*/0, sparse_mode,
                smax_t.tensor, ssum_t.tensor, nullptr, out_t.tensor,
                &ws_size, &executor);
            if (ws_ret != ACL_SUCCESS)
                LOGf << "ACL FlashAttentionScore(V1) workspace query failed, return code " << ws_ret
                     << " " << acl_error_to_string(ws_ret);
            if (ws_size > 0)
                mallocWorkSpace(ws_size);
            auto launch_ret = aclnnFlashAttentionScore(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
            if (launch_ret != ACL_SUCCESS)
                LOGf << "ACL FlashAttentionScore(V1) launch failed, return code " << launch_ret
                     << " " << acl_error_to_string(launch_ret);
            if (runtime_device_state().sync_run)
            {
                auto sret = aclrtSynchronizeStream(aclstream);
                if (sret != ACL_SUCCESS)
                    LOGf << "ACL FlashAttentionScore(V1) sync failed, return code " << sret
                         << " " << acl_error_to_string(sret);
            }
            return true;
        }

        // FIA_V2 path (Sq > 2048 or Sq != Sk): allocate fresh non-pooled aclTensors
        // for k/v because aclDestroyTensorList destroys the aclTensor* elements it owns.
        aclTensor *k_raw = nullptr;
        aclTensor *v_raw = nullptr;
        if (CreateAclTensor(k_sh, k->mem_ptr, k->size, acl_dt, &k_raw, false, k) != ACL_SUCCESS)
            return false;
        if (CreateAclTensor(v_sh, v->mem_ptr, v->size, acl_dt, &v_raw, false, v) != ACL_SUCCESS)
        {
            aclDestroyTensor(k_raw);
            return false;
        }
        aclTensorList *k_list_raw = aclCreateTensorList(&k_raw, 1);
        if (!k_list_raw)
        {
            aclDestroyTensor(k_raw);
            aclDestroyTensor(v_raw);
            return false;
        }
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> k_list(
            k_list_raw, aclDestroyTensorList);
        aclTensorList *v_list_raw = aclCreateTensorList(&v_raw, 1);
        if (!v_list_raw)
        {
            aclDestroyTensor(v_raw);
            return false;
        }
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> v_list(
            v_list_raw, aclDestroyTensorList);

        uint64_t ws_size = 0;
        aclOpExecutor *executor = nullptr;
        auto ws_ret = aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
            q_t.tensor, k_list.get(), v_list.get(),
            nullptr, need_causal_mask ? mask_t.tensor : nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            Hq, scale, 2147483647LL, next_tokens, layout_str, Hkv,
            sparse_mode, /*innerPrecise=*/0, /*blockSize=*/0, /*antiquantMode=*/0,
            /*softmaxLseFlag=*/false, /*keyAntiquantMode=*/0, /*valueAntiquantMode=*/0,
            out_t.tensor, nullptr, &ws_size, &executor);
        if (ws_ret != ACL_SUCCESS)
            LOGf << "ACL FusedInferAttentionScoreV2 workspace query failed, return code " << ws_ret
                 << " " << acl_error_to_string(ws_ret);
        if (ws_size > 0)
            mallocWorkSpace(ws_size);
        auto launch_ret = aclnnFusedInferAttentionScoreV2(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
        if (launch_ret != ACL_SUCCESS)
            LOGf << "ACL FusedInferAttentionScoreV2 launch failed, return code " << launch_ret
                 << " " << acl_error_to_string(launch_ret);
        if (runtime_device_state().sync_run)
        {
            auto sret = aclrtSynchronizeStream(aclstream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL FusedInferAttentionScoreV2 sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }

}
