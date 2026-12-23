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
        if (attr->inputLayout == "TND") {
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> query_lengths(
                aclCreateIntArray(attr->actualSeqQLen.data(), attr->actualSeqQLen.size()),
                aclDestroyIntArray);
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> key_lengths(
                aclCreateIntArray(attr->actualSeqKvLen.data(), attr->actualSeqKvLen.size()),
                aclDestroyIntArray);
            ret = aclnnFlashAttentionVarLenScoreV2GetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2],
                attr->hasRealshift ? inputTensors[3] : nullptr,
                drop_mask_tensor, nullptr,
                attr->hasAttentmask ? inputTensors[6] : nullptr,
                nullptr, query_lengths.get(), key_lengths.get(), nullptr, nullptr,
                attr->scale, attr->keepProb, attr->preToken, attr->nextToken,
                attr->headNum, layout, attr->innerPrecise, attr->sparseMode, attr->psetype,
                outputTensors[0], outputTensors[1], nullptr, outputTensors[2],
                &workspaceSize, &executor);
            launch(ret, aclnnFlashAttentionVarLenScoreV2, true);
            return;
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
        if (attr->inputLayout == "TND") {
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> query_lengths(
                aclCreateIntArray(attr->actualSeqQLen.data(), attr->actualSeqQLen.size()),
                aclDestroyIntArray);
            std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> key_lengths(
                aclCreateIntArray(attr->actualSeqKvLen.data(), attr->actualSeqKvLen.size()),
                aclDestroyIntArray);
            ret = aclnnFlashAttentionUnpaddingScoreGradV2GetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
                attr->hasRealshift ? inputTensors[4] : nullptr,
                use_dropmask ? inputTensors[5] : nullptr, nullptr,
                attr->hasAttentmask ? inputTensors[7] : nullptr,
                inputTensors[8], inputTensors[9], nullptr, inputTensors[10],
                nullptr, query_lengths.get(), key_lengths.get(), nullptr, nullptr,
                attr->scale, attr->keepProb, attr->preToken, attr->nextToken,
                attr->headNum, layout, attr->innerPrecise, attr->sparseMode, attr->psetype,
                outputTensors[0], outputTensors[1], outputTensors[2], nullptr,
                &workspaceSize, &executor);
            launch(ret, aclnnFlashAttentionUnpaddingScoreGradV2, true);
            return;
        }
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

} // namespace jittor
