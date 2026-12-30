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
#include <climits>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#ifndef _WIN32
#include <dlfcn.h>
#endif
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

    namespace {
    using PackedLengths = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

    PackedLengths packed_lengths(const vector<int64_t>& ends) {
        PackedLengths lengths(aclCreateIntArray(ends.data(), ends.size()), aclDestroyIntArray);
        CHECK(lengths != nullptr) << "Failed to create packed attention sequence endpoints";
        return lengths;
    }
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
            auto query_lengths = packed_lengths(attr->actualSeqQLen);
            auto key_lengths = packed_lengths(attr->actualSeqKvLen);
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
            auto query_lengths = packed_lengths(attr->actualSeqQLen);
            auto key_lengths = packed_lengths(attr->actualSeqKvLen);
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

    namespace
    {
        // Build zero-copy 3D {NB, BS, Hkv * D} key/value descriptors from either
        // a unified 5D KV cache ([2, NB, BS, Hkv, D] or [NB, 2, BS, Hkv, D]) or
        // separate 4D key/value caches ([NB, BS, Hkv, D]).
        void build_paged_kv_views(
            const std::vector<Var *> &in,
            const std::vector<std::vector<int64_t>> &shapes,
            const std::vector<aclTensor *> &tensors,
            int64_t expectedBlockSize,
            int64_t kvAxis,
            bool requireContiguousKv,
            aclTensor *&keyTensor,
            aclTensor *&valTensor,
            aclTensor *&keyView,
            aclTensor *&valView,
            size_t &next_idx)
        {
            if (shapes[1].size() == 5)
            {
                CHECK(in[1]->is_contiguous());
                const auto &cacheShape = shapes[1];
                const bool axis0_kv = (cacheShape[0] == 2);
                const bool axis1_kv = (cacheShape[1] == 2);
                bool use_axis1 = false;
                if (kvAxis == 0)
                {
                    CHECK(axis0_kv)
                        << "Invalid 5D paged kv_cache shape ["
                        << cacheShape[0] << ", " << cacheShape[1]
                        << ", ...] for kv_axis=0 (expected dim 0 == 2)";
                    use_axis1 = false;
                }
                else if (kvAxis == 1)
                {
                    CHECK(axis1_kv)
                        << "Invalid 5D paged kv_cache shape ["
                        << cacheShape[0] << ", " << cacheShape[1]
                        << ", ...] for kv_axis=1 (expected dim 1 == 2)";
                    use_axis1 = true;
                }
                else
                {
                    CHECK(kvAxis == -1) << "Invalid kvAxis=" << kvAxis << " (expected -1, 0, or 1)";
                    CHECK(axis0_kv != axis1_kv)
                        << "Ambiguous or invalid 5D paged kv_cache shape ["
                        << cacheShape[0] << ", " << cacheShape[1] << ", ...]; "
                        << "specify kv_axis=0/1 or pass separate 4D (key_cache, value_cache) tensors when num_blocks == 2";
                    use_axis1 = axis1_kv;
                }
                int64_t blocks = 0, blockSize = 0, width = 0, valueOffset = 0;
                std::vector<int64_t> viewStrides;
                if (use_axis1)
                {
                    blocks = cacheShape[0];
                    blockSize = cacheShape[2];
                    width = cacheShape[3] * cacheShape[4];
                    CHECK(!requireContiguousKv || blocks <= 1)
                        << "FusedInferAttention requires contiguous paged K/V caches when num_blocks > 1; "
                        << "use kv_axis=0 ([2, NB, BS, Hkv, D]) or separate 4D (key_cache, value_cache) tensors";
                    viewStrides = {(blocks > 1 ? 2 : 1) * blockSize * width, width, 1};
                    valueOffset = blockSize * width;
                }
                else
                {
                    blocks = cacheShape[1];
                    blockSize = cacheShape[2];
                    width = cacheShape[3] * cacheShape[4];
                    viewStrides = {blockSize * width, width, 1};
                    valueOffset = blocks * blockSize * width;
                }
                CHECK(expectedBlockSize <= 0 || blockSize == expectedBlockSize)
                    << "Paged FIA block_size mismatch: attr=" << expectedBlockSize
                    << " cache=" << blockSize;
                std::vector<int64_t> viewDims{blocks, blockSize, width};
                keyView = aclCreateTensor(
                    viewDims.data(), viewDims.size(), get_dtype(in[1]->dtype()),
                    viewStrides.data(), 0, aclFormat::ACL_FORMAT_ND,
                    cacheShape.data(), cacheShape.size(), in[1]->mem_ptr);
                CHECK(keyView != nullptr) << "aclCreateTensor(keyView) failed";
                valView = aclCreateTensor(
                    viewDims.data(), viewDims.size(), get_dtype(in[1]->dtype()),
                    viewStrides.data(), valueOffset, aclFormat::ACL_FORMAT_ND,
                    cacheShape.data(), cacheShape.size(), in[1]->mem_ptr);
                if (valView == nullptr)
                {
                    aclDestroyTensor(keyView);
                    keyView = nullptr;
                    CHECK(false) << "aclCreateTensor(valView) failed";
                }
                keyTensor = keyView;
                valTensor = valView;
                next_idx = 2;
                return;
            }
            CHECK(in.size() >= 3);
            if (shapes[1].size() == 4)
            {
                CHECK(shapes[2] == shapes[1]);
                CHECK(in[1]->is_contiguous() && in[2]->is_contiguous());
                const auto &ks = shapes[1];
                int64_t blocks = ks[0], blockSize = ks[1], width = ks[2] * ks[3];
                CHECK(expectedBlockSize <= 0 || blockSize == expectedBlockSize)
                    << "Paged FIA block_size mismatch: attr=" << expectedBlockSize
                    << " cache=" << blockSize;
                std::vector<int64_t> viewDims{blocks, blockSize, width};
                std::vector<int64_t> viewStrides{blockSize * width, width, 1};
                keyView = aclCreateTensor(
                    viewDims.data(), viewDims.size(), get_dtype(in[1]->dtype()),
                    viewStrides.data(), 0, aclFormat::ACL_FORMAT_ND,
                    viewDims.data(), viewDims.size(), in[1]->mem_ptr);
                CHECK(keyView != nullptr) << "aclCreateTensor(keyView) failed";
                valView = aclCreateTensor(
                    viewDims.data(), viewDims.size(), get_dtype(in[2]->dtype()),
                    viewStrides.data(), 0, aclFormat::ACL_FORMAT_ND,
                    viewDims.data(), viewDims.size(), in[2]->mem_ptr);
                if (valView == nullptr)
                {
                    aclDestroyTensor(keyView);
                    keyView = nullptr;
                    CHECK(false) << "aclCreateTensor(valView) failed";
                }
                keyTensor = keyView;
                valTensor = valView;
                next_idx = 3;
                return;
            }
            keyTensor = tensors[1];
            valTensor = tensors[2];
            next_idx = 3;
        }

        void cleanup_partial_descs(
            std::vector<aclTensor *> &inputTensors,
            std::vector<aclTensor *> &outputTensors) noexcept
        {
            aclrtSynchronizeStream(aclstream);
            for (auto *&tensor : inputTensors)
            {
                if (tensor)
                {
                    aclDestroyTensor(tensor);
                    tensor = nullptr;
                }
            }
            for (auto *&tensor : outputTensors)
            {
                if (tensor)
                {
                    aclDestroyTensor(tensor);
                    tensor = nullptr;
                }
            }
        }

        void *resolve_optional_aclnn_symbol(const char *sym)
        {
#ifdef _WIN32
            (void)sym;
            return nullptr;
#else
            void *p = dlsym(RTLD_DEFAULT, sym);
            if (p != nullptr) return p;
            static void *opapi_handle = dlopen("libopapi.so", RTLD_LAZY | RTLD_GLOBAL);
            if (opapi_handle != nullptr)
                p = dlsym(opapi_handle, sym);
            return p;
#endif
        }

        using LightningIndexerGetWSFn = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *,
            char *, char *, int64_t, int64_t, int64_t, int64_t, bool,
            const aclTensor *, const aclTensor *, uint64_t *, aclOpExecutor **);

        using SparseFlashAttentionGetWSFn = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *,
            double, int64_t, char *, char *, int64_t, int64_t, int64_t,
            int64_t, bool, const aclTensor *, const aclTensor *,
            const aclTensor *, uint64_t *, aclOpExecutor **);

        struct OptionalSparseAttnApi
        {
            LightningIndexerGetWSFn li_ws = nullptr;
            AclExecuteLauncher li_exec = nullptr;
            SparseFlashAttentionGetWSFn sfa_ws = nullptr;
            AclExecuteLauncher sfa_exec = nullptr;
            OptionalSparseAttnApi()
            {
                li_ws = reinterpret_cast<LightningIndexerGetWSFn>(
                    resolve_optional_aclnn_symbol("aclnnLightningIndexerGetWorkspaceSize"));
                li_exec = reinterpret_cast<AclExecuteLauncher>(
                    resolve_optional_aclnn_symbol("aclnnLightningIndexer"));
                sfa_ws = reinterpret_cast<SparseFlashAttentionGetWSFn>(
                    resolve_optional_aclnn_symbol("aclnnSparseFlashAttentionGetWorkspaceSize"));
                sfa_exec = reinterpret_cast<AclExecuteLauncher>(
                    resolve_optional_aclnn_symbol("aclnnSparseFlashAttention"));
            }
        };

        const OptionalSparseAttnApi &optional_sparse_attn_api()
        {
            static const OptionalSparseAttnApi api;
            return api;
        }
    } // namespace

    FusedInferAttentionOpRunner::FusedInferAttentionOpRunner() : BaseOpRunner("FusedInferAttention")
    {
    }

    void FusedInferAttentionOpRunner::run()
    {
        auto entry = acl_op_registry().find(name);
        if (entry == acl_op_registry().end())
            LOGf << "No ACL op registered for " << name;
        try
        {
            setupInputDesc();
            setupOutputDesc();
            executeOp(entry);
            cleanupDesc();
        }
        catch (...)
        {
            cleanup_partial_descs(inputTensors, outputTensors);
            throw;
        }
    }

    void FusedInferAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<FusedInferAttentionAttr *>(op_attr.get());
        CHECK(attr != nullptr && in_.size() >= 2 && out_.size() == 1);
        aclTensor *keyTensor = nullptr;
        aclTensor *valTensor = nullptr;
        aclTensor *keyView = nullptr;
        aclTensor *valView = nullptr;
        aclTensor *pseTensor = nullptr;
        aclTensor *maskTensor = nullptr;
        aclTensor *blockTable = nullptr;
        aclTensorList *keyList = nullptr;
        aclTensorList *valList = nullptr;
        aclIntArray *seqQ = nullptr;
        aclIntArray *seqKv = nullptr;
        auto cleanup = [&]() noexcept {
            if (seqQ) { aclDestroyIntArray(seqQ); seqQ = nullptr; }
            if (seqKv) { aclDestroyIntArray(seqKv); seqKv = nullptr; }
            if (keyList) { aclDestroyTensorList(keyList); keyList = nullptr; }
            if (valList) { aclDestroyTensorList(valList); valList = nullptr; }
            if (keyView) { aclDestroyTensor(keyView); keyView = nullptr; }
            if (valView) { aclDestroyTensor(valView); valView = nullptr; }
        };
        try
        {
            size_t next_idx = 3;
            if (attr->hasBlockTable)
            {
                build_paged_kv_views(
                    in_, inputShapes, inputTensors, attr->blockSize, attr->kvAxis,
                    /*requireContiguousKv=*/true,
                    keyTensor, valTensor, keyView, valView, next_idx);
            }
            else
            {
                CHECK(in_.size() >= 3);
                keyTensor = inputTensors[1];
                valTensor = inputTensors[2];
                next_idx = 3;
            }
            if (attr->hasPse) {
                CHECK(next_idx < inputTensors.size());
                pseTensor = inputTensors[next_idx++];
            }
            if (attr->hasAttenMask) {
                CHECK(next_idx < inputTensors.size());
                maskTensor = inputTensors[next_idx++];
            }
            if (attr->hasBlockTable) {
                CHECK(next_idx < inputTensors.size());
                blockTable = inputTensors[next_idx++];
            }
            CHECK(next_idx == inputTensors.size());
            // Transfer ownership of keyTensor/valTensor into keyList/valList so
            // aclDestroyTensorList releases them without double-freeing in cleanupDesc.
            keyList = aclCreateTensorList(&keyTensor, 1);
            CHECK(keyList != nullptr) << "aclCreateTensorList(key) failed";
            if (keyTensor == keyView) keyView = nullptr;
            else if (inputTensors.size() > 1 && inputTensors[1] == keyTensor) inputTensors[1] = nullptr;

            valList = aclCreateTensorList(&valTensor, 1);
            CHECK(valList != nullptr) << "aclCreateTensorList(val) failed";
            if (valTensor == valView) valView = nullptr;
            else if (inputTensors.size() > 2 && inputTensors[2] == valTensor) inputTensors[2] = nullptr;

            if (!attr->actualSeqLengths.empty()) {
                seqQ = aclCreateIntArray(attr->actualSeqLengths.data(), attr->actualSeqLengths.size());
                CHECK(seqQ != nullptr) << "aclCreateIntArray(actualSeqLengths) failed";
            }
            if (!attr->actualSeqLengthsKv.empty()) {
                seqKv = aclCreateIntArray(attr->actualSeqLengthsKv.data(), attr->actualSeqLengthsKv.size());
                CHECK(seqKv != nullptr) << "aclCreateIntArray(actualSeqLengthsKv) failed";
            }

            char *layout = const_cast<char *>(attr->inputLayout.data());
            ret = aclnnFusedInferAttentionScoreV2GetWorkspaceSize(
                inputTensors[0], keyList, valList, pseTensor, maskTensor,
                seqQ, seqKv, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, blockTable, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr,
                attr->headNum, attr->scale, attr->preToken, attr->nextToken,
                layout, attr->keyValueHeadNum, attr->sparseMode, attr->innerPrecise,
                attr->blockSize, /*antiquantMode=*/0, /*softmaxLseFlag=*/false,
                /*keyAntiquantMode=*/0, /*valueAntiquantMode=*/0,
                outputTensors[0], nullptr, &workspaceSize, &executor);
            launch(ret, aclnnFusedInferAttentionScoreV2, true);
            cleanup();
        }
        catch (...)
        {
            cleanup();
            throw;
        }
    }

    LightningIndexerOpRunner::LightningIndexerOpRunner() : BaseOpRunner("LightningIndexer")
    {
    }

    void LightningIndexerOpRunner::run()
    {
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
            cleanup_partial_descs(inputTensors, outputTensors);
            throw;
        }
    }

    void LightningIndexerOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        const auto &api = optional_sparse_attn_api();
        if (!api.li_ws || !api.li_exec)
            LOGf << "LightningIndexer requires CANN 8.5+ aclnnLightningIndexer symbol";
        auto attr = dynamic_cast<LightningIndexerAttr *>(op_attr.get());
        CHECK(attr != nullptr && in_.size() >= 5 && out_.size() == 2);
        size_t next_idx = 5;
        aclTensor *blockTable = nullptr;
        if (attr->hasBlockTable)
        {
            CHECK(next_idx < inputTensors.size());
            blockTable = inputTensors[next_idx++];
        }
        if (attr->hasDepToken)
        {
            CHECK(next_idx < inputTensors.size());
            ++next_idx;
        }
        CHECK(next_idx == inputTensors.size());
        int64_t preTokens = attr->preTokens < 0 ? INT64_MAX : attr->preTokens;
        int64_t nextTokens = attr->nextTokens < 0 ? INT64_MAX : attr->nextTokens;
        char *layoutQ = const_cast<char *>(attr->layoutQuery.data());
        char *layoutK = const_cast<char *>(attr->layoutKey.data());
        ret = api.li_ws(
            inputTensors[0], inputTensors[1], inputTensors[2],
            inputTensors[3], inputTensors[4], blockTable,
            layoutQ, layoutK, attr->sparseCount, attr->sparseMode,
            preTokens, nextTokens, attr->returnValues,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, api.li_exec, true);
    }

    SparseFlashAttentionOpRunner::SparseFlashAttentionOpRunner() : BaseOpRunner("SparseFlashAttention")
    {
    }

    void SparseFlashAttentionOpRunner::run()
    {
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
            cleanup_partial_descs(inputTensors, outputTensors);
            throw;
        }
    }

    void SparseFlashAttentionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        const auto &api = optional_sparse_attn_api();
        if (!api.sfa_ws || !api.sfa_exec)
            LOGf << "SparseFlashAttention requires CANN 8.5+ aclnnSparseFlashAttention symbol";
        auto attr = dynamic_cast<SparseFlashAttentionAttr *>(op_attr.get());
        CHECK(attr != nullptr && in_.size() >= 6 && out_.size() == 3);
        size_t next_idx = 6;
        aclTensor *blockTable = nullptr;
        aclTensor *queryRope = nullptr;
        aclTensor *keyRope = nullptr;
        if (attr->hasBlockTable)
        {
            CHECK(next_idx < inputTensors.size());
            blockTable = inputTensors[next_idx++];
        }
        if (attr->hasQueryRope)
        {
            CHECK(next_idx < inputTensors.size());
            queryRope = inputTensors[next_idx++];
        }
        if (attr->hasKeyRope)
        {
            CHECK(next_idx < inputTensors.size());
            keyRope = inputTensors[next_idx++];
        }
        if (attr->hasDepToken)
        {
            CHECK(next_idx < inputTensors.size());
            ++next_idx;
        }
        CHECK(next_idx == inputTensors.size());
        int64_t preTokens = attr->preTokens < 0 ? INT64_MAX : attr->preTokens;
        int64_t nextTokens = attr->nextTokens < 0 ? INT64_MAX : attr->nextTokens;
        char *layoutQ = const_cast<char *>(attr->layoutQuery.data());
        char *layoutKv = const_cast<char *>(attr->layoutKv.data());
        ret = api.sfa_ws(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            blockTable, inputTensors[4], inputTensors[5], queryRope, keyRope,
            attr->scale, attr->sparseBlockSize, layoutQ, layoutKv,
            attr->sparseMode, preTokens, nextTokens,
            attr->attentionMode, attr->returnSoftmaxLse,
            outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, api.sfa_exec, true);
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
            size_t next_idx = 2;
            build_paged_kv_views(
                in_, inputShapes, inputTensors, attr->blockSize, attr->kvAxis,
                /*requireContiguousKv=*/false,
                keyTensor, valueTensor, keyView, valueView, next_idx);
            blockTable = inputTensors[next_idx];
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
