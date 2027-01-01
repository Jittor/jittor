#include <atomic>
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <aclnnop/aclnn_add_rms_norm.h>
#include <aclnnop/aclnn_add.h>
#if __has_include(<aclnnop/aclnn_fast_batch_norm_backward.h>)
#include <aclnnop/aclnn_fast_batch_norm_backward.h>
#define JT_ACL_HAS_FAST_BN_BACKWARD 1
#endif
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_fused_ascendc.h"
#include "runtime/graph_capture.h"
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
#include "aclnnop/aclnn_rms_norm_grad.h"
#include "norms_op_acl.h"

namespace jittor
{
    static std::atomic<int64> bn_inference_launches{0};
    static std::atomic<int64> fast_bn_backward_launches{0};

    int64 acl_fast_bn_backward_count() noexcept
    {
        return fast_bn_backward_launches.load(std::memory_order_relaxed);
    }

    int64 acl_bn_inference_count() noexcept
    {
        return bn_inference_launches.load(std::memory_order_relaxed);
    }

    static void setupNormTensorDescs(
        const string &name,
        std::vector<aclTensor *> &pool,
        const vector<Var *> &vars,
        vector<vector<int64_t>> &shapes,
        vector<aclTensor *> &tensors,
        int nchwPrefix)
    {
        shapes.resize(vars.size());
        for (size_t idx = 0; idx < vars.size(); idx++)
        {
            auto &shape = shapes[idx];
            const auto &var_shape = vars[idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
                shape[j] = var_shape[j];
        }
        tensors.resize(vars.size(), nullptr);
        for (size_t idx = 0; idx < vars.size(); idx++)
        {
            tensors[idx] = nullptr;
            auto ret = AcquireAclTensor(
                pool, shapes[idx], vars[idx]->mem_ptr, vars[idx]->size,
                get_dtype(vars[idx]->dtype()), &tensors[idx],
                int(idx) < nchwPrefix, vars[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": normalization input tensor creation failed. ERROR:" << ret;
        }
    }

    BatchNormOpRunner::BatchNormOpRunner() : BaseOpRunner("BatchNorm")
    {
    }

    void BatchNormOpRunner::setupInputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, in_, inputShapes, inputTensors, 1);
    }

    void BatchNormOpRunner::setupOutputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, out_, outputShapes, outputTensors, 1);
    }

    namespace {
    constexpr const char* bn_inference_source = R"ASCENDC(
#include "kernel_operator.h"
#include <cstdint>
using namespace AscendC;

extern "C" __global__ __aicore__ void jt_bn_eval_kernel(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR m, GM_ADDR v, GM_ADDR y,
    uint32_t n, uint32_t c, uint32_t spatial, uint32_t group, float eps, float inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Two FP16 queues with two slots each and five FP32 arrays use
    // 28 bytes per element. The four channel vectors use another 2 KiB.
    constexpr uint32_t tile = 6400;
    constexpr uint32_t channels = 128;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<TPosition::VECCALC> data, buf;
    pipe.InitBuffer(in, 2, tile * sizeof(half));
    pipe.InitBuffer(out, 2, tile * sizeof(half));
    pipe.InitBuffer(data, 5 * tile * sizeof(float));
    pipe.InitBuffer(buf, 4 * channels * sizeof(float));
    GlobalTensor<half> gx, gw, gb, gm, gv, gy;
    gx.SetGlobalBuffer((__gm__ half*)x);
    gw.SetGlobalBuffer((__gm__ half*)w);
    gb.SetGlobalBuffer((__gm__ half*)b);
    gm.SetGlobalBuffer((__gm__ half*)m);
    gv.SetGlobalBuffer((__gm__ half*)v);
    gy.SetGlobalBuffer((__gm__ half*)y);

    auto work = data.Get<float>();
    auto mean = work[tile];
    auto scale = work[2 * tile];
    auto bias = work[3 * tile];
    auto index = work[4 * tile].ReinterpretCast<int32_t>();
    auto offsets = index.ReinterpretCast<uint32_t>();
    const uint32_t len = group * spatial;
    const uint32_t count = len > tile ? tile : len;
    // Byte offsets of channel parameters for one contiguous NCHW tile.
    // Use the centre of each unit interval so FP32 reciprocal rounding
    // cannot move a boundary element into the preceding channel.
    CreateVecIndex(work, 0.5f, count);
    Muls(work, work, inverse, count);
    Cast(index, work, RoundMode::CAST_FLOOR, count);
    Muls(index, index, 4, count);

    // A job reuses the expanded channel vectors for several samples.
    // Split the batch when there are fewer channel groups than cores.
    const uint32_t groups = c / group;
    const uint32_t blocks = GetBlockNum();
    const uint32_t splits = (blocks + groups - 1) / groups;
    for (uint32_t job = GetBlockIdx(); job < groups * splits; job += blocks) {
        const uint32_t start = (job % groups) * group;
        const uint32_t base = start & ~15u;
        const uint32_t width = group < 16 ? 16 : group;
        auto p = in.AllocTensor<half>();
        DataCopy(p, gw[base], width);
        DataCopy(p[channels], gb[base], width);
        DataCopy(p[2 * channels], gm[base], width);
        DataCopy(p[3 * channels], gv[base], width);
        in.EnQue(p);
        p = in.DeQue<half>();
        auto a = buf.Get<float>();
        Cast(a, p, RoundMode::CAST_NONE, width);
        Cast(a[channels], p[channels], RoundMode::CAST_NONE, width);
        Cast(a[2 * channels], p[2 * channels], RoundMode::CAST_NONE, width);
        Cast(a[3 * channels], p[3 * channels], RoundMode::CAST_NONE, width);
        in.FreeTensor(p);
        auto var = a[3 * channels];
        Adds(var, var, eps, width);
        Sqrt(var, var, width);
        Div(a, a, var, width);
        const uint32_t shift = (start - base) * sizeof(float);
        Gather(scale, a, offsets, shift, count);
        Gather(bias, a[channels], offsets, shift, count);
        Gather(mean, a[2 * channels], offsets, shift, count);
        for (uint32_t sample = job / groups; sample < n; sample += splits) {
            for (uint32_t pos = 0; pos < len; pos += tile) {
                const uint32_t offset = (sample * c + start) * spatial + pos;
                const uint32_t size = len - pos < tile ? len - pos : tile;
                auto input = in.AllocTensor<half>();
                DataCopy(input, gx[offset], size);
                in.EnQue(input);
                input = in.DeQue<half>();
                Cast(work, input, RoundMode::CAST_NONE, size);
                in.FreeTensor(input);
                Sub(work, work, mean, size);
                Mul(work, work, scale, size);
                Add(work, work, bias, size);
                auto output = out.AllocTensor<half>();
                Cast(output, work, RoundMode::CAST_RINT, size);
                out.EnQue(output);
                output = out.DeQue<half>();
                DataCopy(gy[offset], output, size);
                out.FreeTensor(output);
            }
        }
    }
}

extern "C" void jt_bn_eval_launch(
    void *x, void *w, void *b, void *m, void *v, void *y,
    uint32_t n, uint32_t c, uint32_t spatial, uint32_t group, float eps,
    uint32_t cores, void *stream)
{
    jt_bn_eval_kernel<<<cores, nullptr, stream>>>(
        (uint8_t*)x, (uint8_t*)w, (uint8_t*)b, (uint8_t*)m, (uint8_t*)v, (uint8_t*)y,
        n, c, spatial, group, eps, 1.0f / static_cast<float>(spatial));
}
)ASCENDC";

    bool try_bn_inference(const vector<Var*>& inputs, Var* y, double eps)
    {
        Var* x = inputs[0];
        if (std::strncmp(acl_soc_name(), "Ascend910B", 10) != 0 ||
            x->shape.size() != 4 || x->num < 262144 || x->num > UINT32_MAX ||
            y->shape != x->shape || y->dtype() != ns_float16 || !y->is_contiguous() ||
            (reinterpret_cast<uintptr_t>(y->mem_ptr) & 31u) ||
            !std::isfinite(eps) || eps <= 0 || graph_capture_active() || acl_graph_capture_active())
            return false;
        const uint32_t n = x->shape[0], c = x->shape[1];
        if (n < 8 || !c || c % 16) return false;
        for (Var* input : inputs) {
            if (input->dtype() != ns_float16 || !input->is_contiguous() ||
                (reinterpret_cast<uintptr_t>(input->mem_ptr) & 31u) ||
                (input != x && (input->shape.size() != 1 || input->num != c)))
                return false;
        }
        // Aligned, whole-channel tiles. Larger planes are streamed in
        // aligned pieces, always using a single channel's coefficients.
        const uint32_t spatial = x->num / n / c;
        if (spatial < 32) return false;
        uint32_t group = 1;
        while (group < 128 && spatial <= 6400 / (2 * group) && c % (2 * group) == 0)
            group *= 2;
        if ((spatial * group) % 16) return false;
        using Launch = void (*)(void*, void*, void*, void*, void*, void*,
                                uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, void*);
        static auto launch = reinterpret_cast<Launch>(acl_compile_ascendc_kernel(
            "acl_bn_eval", bn_inference_source, "jt_bn_eval_launch"));
        const int cores = acl_ascendc_vector_cores();
        if (!launch || cores <= 0) return false;
        launch(x->mem_ptr, inputs[1]->mem_ptr, inputs[2]->mem_ptr, inputs[3]->mem_ptr,
               inputs[4]->mem_ptr, y->mem_ptr, n, c, spatial, group, static_cast<float>(eps),
               cores, aclstream);
        acl_ascendc_maybe_sync();
        bn_inference_launches.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    } // namespace

    void BatchNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<BatchNormAttr *>(op_attr.get());
        if (inference_only && !attr->is_train && try_bn_inference(in_, out_[0], attr->eps))
            return;
        ret = aclnnBatchNormGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3], inputTensors[4], attr->is_train, attr->momentum, attr->eps, outputTensors[0], outputTensors[1], outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnBatchNorm, true);

        return;
    }

    BatchNormBackwardOpRunner::BatchNormBackwardOpRunner() : BaseOpRunner("BatchNormBackward")
    {
    }

    void BatchNormBackwardOpRunner::setupInputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, in_, inputShapes, inputTensors, 2);
    }

    void BatchNormBackwardOpRunner::setupOutputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, out_, outputShapes, outputTensors, 1);
    }

    void BatchNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<BatchNormAttr *>(op_attr.get());
        bool outputMask[3] = {true, true, true};
        aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);
        CHECK(outMask);
#ifdef JT_ACL_HAS_FAST_BN_BACKWARD
        // For dense FP32 training the 910B fast kernel consumes the same saved
        // statistics and emits all three gradients in the original layout.
        const auto dense_f32 = [](const Var *v) {
            return v->dtype() == ns_float32 && v->num > 0 && v->is_contiguous();
        };
        if (attr->is_train && inputShapes[1].size() == 4 &&
            std::strncmp(acl_soc_name(), "Ascend910B", 10) == 0 &&
            !graph_capture_active() && !acl_graph_capture_active() &&
            std::all_of(in_.begin(), in_.end(), dense_f32) &&
            std::all_of(out_.begin(), out_.end(), dense_f32))
        {
            std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> mask(
                outMask, aclDestroyBoolArray);
            ret = aclnnFastBatchNormBackwardGetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
                inputTensors[4], inputTensors[5], inputTensors[6], true, attr->eps,
                mask.get(), /*version=*/0, outputTensors[0], outputTensors[1],
                outputTensors[2], &workspaceSize, &executor);
            launch(ret, aclnnFastBatchNormBackward, true);
            fast_bn_backward_launches.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#endif
        ret = aclnnBatchNormBackwardGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3], inputTensors[4], inputTensors[5], inputTensors[6], attr->is_train, attr->eps, outMask, outputTensors[0], outputTensors[1], outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnBatchNormBackward, true);
        aclDestroyBoolArray(outMask);

        return;
    }

    LayerNormOpRunner::LayerNormOpRunner() : BaseOpRunner("LayerNorm")
    {
    }

    void LayerNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<LayerNormAttr *>(op_attr.get());

        ASSERT(out_.size() == 1 || out_.size() == 3)
            << "LayerNormOpRunner expects 1 or 3 outputs, got " << out_.size();

        ScopedDeviceScratch scratch_buf;
        ScopedRecycledTensor mean_guard{&scratch->descriptors, nullptr};
        ScopedRecycledTensor rstd_guard{&scratch->descriptors, nullptr};
        aclTensor *mean_tensor = nullptr;
        aclTensor *rstd_tensor = nullptr;

        if (out_.size() == 3)
        {
            mean_tensor = outputTensors[1];
            rstd_tensor = outputTensors[2];
        }
        else
        {
            Var *x_var = in_[0];
            const int rank = static_cast<int>(x_var->shape.size());
            std::vector<int64_t> reduced_shape(rank, 1);
            size_t reduced_num = 1;
            for (int i = 0; i < rank - attr->size; ++i)
            {
                reduced_shape[i] = x_var->shape[i];
                reduced_num *= static_cast<size_t>(x_var->shape[i]);
            }
            const size_t raw_bytes = std::max<size_t>(1, reduced_num * x_var->dsize());
            const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
            const int dev = acl_runtime_current_device();
            Allocator *alloc = runtime_executor().allocator;
            if (!alloc || alloc->device() != dev)
                alloc = get_allocator(dev, false);
            INTERNAL_ASSERT(alloc && alloc->device() == dev)
                << "LayerNorm: device scratch allocator unavailable for device " << dev;
            scratch_buf.init(alloc, aligned_bytes * 2u, "LayerNorm");
            void *mean_ptr = scratch_buf.ptr;
            void *rstd_ptr = static_cast<char *>(scratch_buf.ptr) + aligned_bytes;
            const aclDataType dt = get_dtype(x_var->dtype());
            auto r1 = AcquireAclTensor(
                scratch->descriptors, reduced_shape, mean_ptr,
                static_cast<int64_t>(raw_bytes), dt, &mean_guard.tensor,
                /*use_nchw=*/false, /*storage=*/nullptr);
            if (r1 != ACL_SUCCESS)
                LOGf << name << ": LayerNorm mean scratch tensor creation failed. ERROR:" << r1;
            auto r2 = AcquireAclTensor(
                scratch->descriptors, reduced_shape, rstd_ptr,
                static_cast<int64_t>(raw_bytes), dt, &rstd_guard.tensor,
                /*use_nchw=*/false, /*storage=*/nullptr);
            if (r2 != ACL_SUCCESS)
                LOGf << name << ": LayerNorm rstd scratch tensor creation failed. ERROR:" << r2;
            mean_tensor = mean_guard.tensor;
            rstd_tensor = rstd_guard.tensor;
        }

        aclIntArray *normalizedShape = aclCreateIntArray(attr->normalizedShape.data(), attr->size);
        ScopedIntArrayGuard norm_shape_guard{normalizedShape};
        ret = aclnnLayerNormGetWorkspaceSize(
            inputTensors[0], normalizedShape, inputTensors[1], inputTensors[2], attr->eps,
            outputTensors[0], mean_tensor, rstd_tensor, &workspaceSize, &executor);

        launch(ret, aclnnLayerNorm, true);
        aclDestroyIntArray(normalizedShape);
        normalizedShape = nullptr;
        return;
    }

    LayerNormBackwardOpRunner::LayerNormBackwardOpRunner() : BaseOpRunner("LayerNormBackward")
    {
    }

    void LayerNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs : gradOut(0), input(1), mean(2), rstd(3), weight(4), bias(5)
        // outputs: gradInput(0), gradWeight(1), gradBias(2)
        auto attr = dynamic_cast<LayerNormAttr *>(op_attr.get());
        aclIntArray *normalizedShape = aclCreateIntArray(attr->normalizedShape.data(), attr->size);
        bool outputMask[3] = {true, true, true};
        aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);

        ret = aclnnLayerNormBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], normalizedShape, inputTensors[2],
            inputTensors[3], inputTensors[4], inputTensors[5], outMask,
            outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);

        launch(ret, aclnnLayerNormBackward, true);
        aclDestroyIntArray(normalizedShape);
        aclDestroyBoolArray(outMask);

        return;
    }

    GroupNormOpRunner::GroupNormOpRunner() : BaseOpRunner("GroupNorm")
    {
    }

    void GroupNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GroupNormAttr *>(op_attr.get());
        ret = aclnnGroupNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2],
            attr->batch, attr->channels, attr->spatialSize, attr->groups,
            attr->eps, outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, aclnnGroupNorm, true);
    }

    GroupNormBackwardOpRunner::GroupNormBackwardOpRunner()
        : BaseOpRunner("GroupNormBackward")
    {
    }

    void GroupNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GroupNormAttr *>(op_attr.get());
        bool outputMaskValues[3] = {true, true, true};
        std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> outputMask(
            aclCreateBoolArray(outputMaskValues, 3), aclDestroyBoolArray);
        if (!outputMask) LOGf << name << ": aclCreateBoolArray failed";
        ret = aclnnGroupNormBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            inputTensors[4], attr->batch, attr->channels, attr->spatialSize,
            attr->groups, outputMask.get(), outputTensors[0], outputTensors[1],
            outputTensors[2], &workspaceSize, &executor);
        launch(ret, aclnnGroupNormBackward, true);
    }

    RmsNormOpRunner::RmsNormOpRunner() : BaseOpRunner("RmsNorm")
    {
    }

    void RmsNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        const auto *input = in_[0];
        const auto rank = input->shape.size();
        if (input->dtype() == ns_float16 && rank
                && input->shape[rank - 1] > 0 && input->shape[rank - 1] < 16
                && input->num > input->shape[rank - 1]
                && std::strncmp(acl_soc_name(), "Ascend310P", 10) == 0)
            LOGf << "RmsNorm on Ascend310P rejects float16 normalized widths below 16"
                 << "with multiple rows: the vendor kernel can return incorrect rows;"
                 << "use the portable RMSNorm path";
        auto attr = dynamic_cast<RmsNormAttr *>(op_attr.get());
        if (inputTensors.size() == 3 && outputTensors.size() == 3)
        {
            // Fused AddRmsNorm: in0=x, in1=residual, in2=gamma; out0=yOut, out1=xOut(x+res), out2=rstdOut.
            bool try_fused = (std::strncmp(acl_soc_name(), "Ascend310", 9) != 0);
            if (try_fused)
            {
                ret = aclnnAddRmsNormGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], inputTensors[2], attr->eps,
                    outputTensors[0], outputTensors[2], outputTensors[1],
                    &workspaceSize, &executor);
                if (ret == ACL_SUCCESS)
                {
                    launch(ret, aclnnAddRmsNorm, true);
                    return;
                }
            }
            // Portable fallback: out1 = in0 + in1, then RmsNorm(out1, in2) -> (out0, out2)
            float one = 1.0f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
                aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
            CHECK(alpha != nullptr);
            ret = aclnnAddGetWorkspaceSize(
                inputTensors[0], inputTensors[1], alpha.get(), outputTensors[1],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, false);
            ret = aclnnRmsNormGetWorkspaceSize(
                outputTensors[1], inputTensors[2], attr->eps,
                outputTensors[0], outputTensors[2], &workspaceSize, &executor);
            launch(ret, aclnnRmsNorm, true);
            return;
        }
        ret = aclnnRmsNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], attr->eps,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);

        launch(ret, aclnnRmsNorm, true);

        return;
    }

    GemmaRmsNormOpRunner::GemmaRmsNormOpRunner() : BaseOpRunner("GemmaRmsNorm")
    {
    }

    void GemmaRmsNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (inputTensors.size() == 3 && outputTensors.size() == 3)
        {
            // Fused Add + GemmaRmsNorm: in0=x, in1=residual, in2=gamma; out0=yOut, out1=xOut(x+res), out2=rstdOut.
            float one = 1.0f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
                aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
            CHECK(alpha != nullptr);
            ret = aclnnAddGetWorkspaceSize(
                inputTensors[0], inputTensors[1], alpha.get(), outputTensors[1],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, false);
            ret = aclnnGemmaRmsNormGetWorkspaceSize(
                outputTensors[1], inputTensors[2], eps,
                outputTensors[0], outputTensors[2], &workspaceSize, &executor);
            launch(ret, aclnnGemmaRmsNorm, true);
            return;
        }
        ret = aclnnGemmaRmsNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], eps,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnGemmaRmsNorm, true);
    }

    RmsNormGradOpRunner::RmsNormGradOpRunner() : BaseOpRunner("RmsNormGrad")
    {
    }

    void RmsNormGradOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        aclTensor *dsum_tensor = inputTensors.size() >= 5 ? inputTensors[4] : nullptr;
        auto add_dsum_inplace = [&]() {
            if (!dsum_tensor) return;
            float one = 1.0f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
                aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
            CHECK(alpha != nullptr);
            workspaceSize = 0;
            executor = nullptr;
            ret = aclnnAddGetWorkspaceSize(
                outputTensors[0], dsum_tensor, alpha.get(), outputTensors[0],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, true);
        };
        if (out_[1]->dtype() == ns_float32)
        {
            ret = aclnnRmsNormGradGetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
                outputTensors[0], outputTensors[1], &workspaceSize, &executor);

            launch(ret, aclnnRmsNormGrad, dsum_tensor == nullptr);
            add_dsum_inplace();
            return;
        }

        // aclnnRmsNormGrad accumulates dgamma in float32; when out_[1] matches a
        // reduced-precision weight (bf16/fp16), write into tiny 1D FP32 scratch
        // and cast into out_[1] in the same runner (avoiding jt.Function + Cast op).
        Var *dg_var = out_[1];
        const size_t raw_bytes = std::max<size_t>(1, static_cast<size_t>(dg_var->num) * sizeof(float));
        const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
        const int dev = acl_runtime_current_device();
        Allocator *alloc = runtime_executor().allocator;
        if (!alloc || alloc->device() != dev)
            alloc = get_allocator(dev, false);
        INTERNAL_ASSERT(alloc && alloc->device() == dev)
            << "RmsNormGrad: device scratch allocator unavailable for device " << dev;
        ScopedDeviceScratch scratch_buf;
        scratch_buf.init(alloc, aligned_bytes, "RmsNormGrad");
        ScopedRecycledTensor dgamma_fp32{&scratch->descriptors, nullptr};
        auto r = AcquireAclTensor(
            scratch->descriptors, outputShapes[1], scratch_buf.ptr,
            static_cast<int64_t>(raw_bytes), ACL_FLOAT, &dgamma_fp32.tensor,
            /*use_nchw=*/false, /*storage=*/nullptr);
        if (r != ACL_SUCCESS)
            LOGf << name << ": RmsNormGrad dgamma scratch tensor creation failed. ERROR:" << r;

        ret = aclnnRmsNormGradGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            outputTensors[0], dgamma_fp32.tensor, &workspaceSize, &executor);
        launch(ret, aclnnRmsNormGrad, true);

        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnCastGetWorkspaceSize(
            dgamma_fp32.tensor, get_dtype(dg_var->dtype()), outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnCast, dsum_tensor == nullptr);
        add_dsum_inplace();

        return;
    }


    namespace
    {
        using AddLayerNormWsFn = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, double, bool, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, uint64_t *, aclOpExecutor **);
        using AddLayerNormExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

        using AddLayerNormGradWsFn = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *,
            uint64_t *, aclOpExecutor **);
        using AddLayerNormGradExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

        struct AddLayerNormApi
        {
            AddLayerNormWsFn fwd_ws = nullptr;
            AddLayerNormExecFn fwd_exec = nullptr;
            AddLayerNormGradWsFn bwd_ws = nullptr;
            AddLayerNormGradExecFn bwd_exec = nullptr;
        };

        const AddLayerNormApi &add_layer_norm_api()
        {
            static const AddLayerNormApi api = []() {
                AddLayerNormApi a;
                a.fwd_ws = reinterpret_cast<AddLayerNormWsFn>(
                    dlsym(RTLD_DEFAULT, "aclnnAddLayerNormGetWorkspaceSize"));
                a.fwd_exec = reinterpret_cast<AddLayerNormExecFn>(
                    dlsym(RTLD_DEFAULT, "aclnnAddLayerNorm"));
                a.bwd_ws = reinterpret_cast<AddLayerNormGradWsFn>(
                    dlsym(RTLD_DEFAULT, "aclnnAddLayerNormGradGetWorkspaceSize"));
                a.bwd_exec = reinterpret_cast<AddLayerNormGradExecFn>(
                    dlsym(RTLD_DEFAULT, "aclnnAddLayerNormGrad"));
                return a;
            }();
            return api;
        }
    } // namespace

    AddLayerNormOpRunner::AddLayerNormOpRunner() : BaseOpRunner("LayerNorm")
    {
    }

    void AddLayerNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs : x1(0), x2(1), gamma(2), beta(3)
        // outputs: yOut(0), xOut(1), meanOut(2), rstdOut(3)
        ASSERT(inputTensors.size() == 4 && outputTensors.size() == 4)
            << "AddLayerNormOpRunner expects 4 inputs and 4 outputs";
        const auto &api = add_layer_norm_api();
        const bool try_fused = api.fwd_ws && api.fwd_exec
            && (std::strncmp(acl_soc_name(), "Ascend310", 9) != 0);
        if (try_fused)
        {
            ret = api.fwd_ws(
                inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
                /*biasOptional=*/nullptr, eps, additional_output,
                outputTensors[0], outputTensors[2], outputTensors[3], outputTensors[1],
                &workspaceSize, &executor);
            if (ret == ACL_SUCCESS)
            {
                launch(ret, api.fwd_exec, true);
                return;
            }
        }
        // Portable NPU fallback: xOut = x1 + x2, then LayerNorm(xOut, gamma, beta)
        float one = 1.0f;
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
            aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
        CHECK(alpha != nullptr);
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnAddGetWorkspaceSize(
            inputTensors[0], inputTensors[1], alpha.get(), outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnAdd, false);
        int64_t hidden = in_[2]->shape[0];
        aclIntArray *norm_shape = aclCreateIntArray(&hidden, 1);
        ScopedIntArrayGuard norm_guard{norm_shape};
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnLayerNormGetWorkspaceSize(
            outputTensors[1], norm_shape, inputTensors[2], inputTensors[3], eps,
            outputTensors[0], outputTensors[2], outputTensors[3],
            &workspaceSize, &executor);
        launch(ret, aclnnLayerNorm, true);
    }

    AddLayerNormGradOpRunner::AddLayerNormGradOpRunner() : BaseOpRunner("LayerNormBackward")
    {
    }

    void AddLayerNormGradOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs : dy(0), x1(1), x2(2), rstd(3), mean(4), gamma(5), [dsum(6)]
        // outputs: dxOut(0), dgammaOut(1), dbetaOut(2)
        ASSERT((inputTensors.size() == 6 || inputTensors.size() == 7) && outputTensors.size() == 3)
            << "AddLayerNormGradOpRunner expects 6 or 7 inputs and 3 outputs";
        aclTensor *dsum_tensor = inputTensors.size() == 7 ? inputTensors[6] : nullptr;
        const auto &api = add_layer_norm_api();
        const bool try_fused = api.bwd_ws && api.bwd_exec
            && (std::strncmp(acl_soc_name(), "Ascend310", 9) != 0);
        if (try_fused)
        {
            if (out_[1]->dtype() == ns_float32 && out_[2]->dtype() == ns_float32)
            {
                ret = api.bwd_ws(
                    inputTensors[0], inputTensors[1], inputTensors[2],
                    inputTensors[3], inputTensors[4], inputTensors[5], dsum_tensor,
                    outputTensors[0], outputTensors[1], outputTensors[2],
                    &workspaceSize, &executor);
                if (ret == ACL_SUCCESS)
                {
                    launch(ret, api.bwd_exec, true);
                    return;
                }
            }
            else
            {
                // aclnnAddLayerNormGrad writes dgamma/dbeta in FP32 when inputs are fp16/bf16.
                Var *dg_var = out_[1];
                const size_t raw_bytes = std::max<size_t>(1, static_cast<size_t>(dg_var->num) * sizeof(float));
                const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
                const int dev = acl_runtime_current_device();
                Allocator *alloc = runtime_executor().allocator;
                if (!alloc || alloc->device() != dev)
                    alloc = get_allocator(dev, false);
                INTERNAL_ASSERT(alloc && alloc->device() == dev)
                    << "AddLayerNormGrad: device scratch allocator unavailable for device " << dev;
                ScopedDeviceScratch scratch_buf;
                scratch_buf.init(alloc, aligned_bytes * 2u, "AddLayerNormGrad");
                void *dg_ptr = scratch_buf.ptr;
                void *db_ptr = static_cast<char *>(scratch_buf.ptr) + aligned_bytes;
                ScopedRecycledTensor dg_fp32{&scratch->descriptors, nullptr};
                ScopedRecycledTensor db_fp32{&scratch->descriptors, nullptr};
                auto r1 = AcquireAclTensor(
                    scratch->descriptors, outputShapes[1], dg_ptr,
                    static_cast<int64_t>(raw_bytes), ACL_FLOAT, &dg_fp32.tensor,
                    /*use_nchw=*/false, /*storage=*/nullptr);
                auto r2 = AcquireAclTensor(
                    scratch->descriptors, outputShapes[2], db_ptr,
                    static_cast<int64_t>(raw_bytes), ACL_FLOAT, &db_fp32.tensor,
                    /*use_nchw=*/false, /*storage=*/nullptr);
                if (r1 == ACL_SUCCESS && r2 == ACL_SUCCESS)
                {
                    ret = api.bwd_ws(
                        inputTensors[0], inputTensors[1], inputTensors[2],
                        inputTensors[3], inputTensors[4], inputTensors[5], dsum_tensor,
                        outputTensors[0], dg_fp32.tensor, db_fp32.tensor,
                        &workspaceSize, &executor);
                    if (ret == ACL_SUCCESS)
                    {
                        launch(ret, api.bwd_exec, false);
                        workspaceSize = 0; executor = nullptr;
                        ret = aclnnCastGetWorkspaceSize(
                            dg_fp32.tensor, get_dtype(out_[1]->dtype()), outputTensors[1],
                            &workspaceSize, &executor);
                        launch(ret, aclnnCast, false);
                        workspaceSize = 0; executor = nullptr;
                        ret = aclnnCastGetWorkspaceSize(
                            db_fp32.tensor, get_dtype(out_[2]->dtype()), outputTensors[2],
                            &workspaceSize, &executor);
                        launch(ret, aclnnCast, true);
                        return;
                    }
                }
            }
        }
        // Portable NPU fallback: x_sum = x1 + x2 -> aclnnLayerNormBackward (+ dsum)
        const int dev = acl_runtime_current_device();
        Allocator *alloc = runtime_executor().allocator;
        if (!alloc || alloc->device() != dev)
            alloc = get_allocator(dev, false);
        INTERNAL_ASSERT(alloc && alloc->device() == dev)
            << "AddLayerNormGrad fallback: allocator unavailable";
        ScopedDeviceScratch sum_buf;
        sum_buf.init(alloc, std::max<size_t>(32, static_cast<size_t>(in_[1]->size)), "AddLayerNormGradSum");
        ScopedRecycledTensor xsum_t{&scratch->descriptors, nullptr};
        auto rsum = AcquireAclTensor(
            scratch->descriptors, inputShapes[1], sum_buf.ptr, in_[1]->size,
            get_dtype(in_[1]->dtype()), &xsum_t.tensor, false, nullptr);
        CHECK(rsum == ACL_SUCCESS);
        float one = 1.0f;
        std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
            aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
        CHECK(alpha != nullptr);
        workspaceSize = 0; executor = nullptr;
        ret = aclnnAddGetWorkspaceSize(
            inputTensors[1], inputTensors[2], alpha.get(), xsum_t.tensor,
            &workspaceSize, &executor);
        launch(ret, aclnnAdd, false);
        int64_t hidden = in_[5]->shape[0];
        aclIntArray *norm_shape = aclCreateIntArray(&hidden, 1);
        ScopedIntArrayGuard norm_guard{norm_shape};
        bool mask_vals[3] = {true, true, true};
        std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> out_mask(
            aclCreateBoolArray(mask_vals, 3), aclDestroyBoolArray);
        workspaceSize = 0; executor = nullptr;
        ret = aclnnLayerNormBackwardGetWorkspaceSize(
            inputTensors[0], xsum_t.tensor, norm_shape, inputTensors[4], inputTensors[3],
            inputTensors[5], /*bias=*/nullptr, out_mask.get(),
            outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, aclnnLayerNormBackward, dsum_tensor == nullptr);
        if (dsum_tensor)
        {
            workspaceSize = 0; executor = nullptr;
            ret = aclnnAddGetWorkspaceSize(
                outputTensors[0], dsum_tensor, alpha.get(), outputTensors[0],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, true);
        }
    }

} // namespace jittor
