#include "upsample_op_acl.h"
#include <atomic>
#include "acl_fused_ascendc.h"
#include "acl_runtime.h"
#include "core/var.h"
#include "runtime/graph_capture.h"
#include <aclnnop/aclnn_upsample_bicubic_2d.h>

namespace jittor
{
    static std::atomic<int64> bilinear_double_launches{0};

    int64 acl_bilinear_double_count() noexcept
    {
        return bilinear_double_launches.load(std::memory_order_relaxed);
    }

    UpsampleNearest2dOpRunner::UpsampleNearest2dOpRunner()
        : BaseOpRunner("UpsampleNearest2d")
    {
        use_nchw = true;
    }

    void UpsampleNearest2dOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<UpsampleNearest2dAttr *>(op_attr.get());
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> outputSize(
            aclCreateIntArray(attr->outputSize.data(), attr->outputSize.size()),
            aclDestroyIntArray);
        if (!outputSize) LOGf << name << ": aclCreateIntArray failed";
        ret = aclnnUpsampleNearest2dGetWorkspaceSize(
            inputTensors[0], outputSize.get(), outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnUpsampleNearest2d, true);
    }

    UpsampleBicubic2dOpRunner::UpsampleBicubic2dOpRunner()
        : BaseOpRunner("UpsampleBicubic2d")
    {
        use_nchw = true;
    }

    void UpsampleBicubic2dOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // The geometry is shared with nearest resize; this runner admits only
        // align_corners=false, size-based sampling and no antialiasing.
        auto attr = dynamic_cast<UpsampleNearest2dAttr *>(op_attr.get());
        USER_CHECK(attr && inputShapes[0].size() == 4 && attr->outputSize.size() == 2)
            << "ACL bicubic resize requires NCHW input and two output dimensions";
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> outputSize(
            aclCreateIntArray(attr->outputSize.data(), attr->outputSize.size()),
            aclDestroyIntArray);
        if (!outputSize) LOGf << name << ": aclCreateIntArray failed";
        ret = aclnnUpsampleBicubic2dGetWorkspaceSize(
            inputTensors[0], outputSize.get(), false, 0.0, 0.0, outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnUpsampleBicubic2d, true);
    }

    namespace {
    // Half-pixel centres at 2x have separable weights (3/4, 1/4).
    // Work in NCHW throughout, without an NC1HWC0 conversion on either side.
    constexpr const char* bilinear_source = R"ASCENDC(
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void jt_resize_linear_kernel(
    GM_ADDR x, GM_ADDR y, uint32_t planes, uint32_t h, uint32_t w)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 2048;
    const uint32_t rows = tile / w - 2;
    const uint32_t chunks = (h + rows - 1) / rows;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(in, 2, tile * sizeof(half));
    pipe.InitBuffer(out, 2, 4 * tile * sizeof(half));
    pipe.InitBuffer(buf, 11 * tile * sizeof(float));
    GlobalTensor<half> src, dst;
    src.SetGlobalBuffer((__gm__ half*)x);
    dst.SetGlobalBuffer((__gm__ half*)y);
    auto data = buf.Get<float>();
    auto centre = data[tile];
    auto side = data[3 * tile];
    auto vertical = data[5 * tile];
    auto near = data[7 * tile].ReinterpretCast<uint32_t>();
    auto far = data[9 * tile].ReinterpretCast<uint32_t>();

    // Reuse the horizontal byte offsets for every plane on this core.
    for (uint32_t r = 0; r < rows + 2; ++r) {
        for (uint32_t c = 0; c < w; ++c) {
            const uint32_t i = r * w + c;
            near.SetValue(2 * i, 4 * i);
            near.SetValue(2 * i + 1, 4 * i);
            far.SetValue(2 * i, 4 * (c ? i - 1 : i));
            far.SetValue(2 * i + 1, 4 * (c + 1 < w ? i + 1 : i));
        }
    }
    for (uint32_t job = GetBlockIdx(); job < planes * chunks; job += GetBlockNum()) {
        const uint32_t row = (job % chunks) * rows;
        const uint32_t n = h - row < rows ? h - row : rows;
        const uint32_t start = ((job / chunks) * h + row) * w;
        const uint32_t width = 2 * w;
        const uint32_t len = n * width;
        // One halo row on either side, clamped within the same plane.
        auto input = in.AllocTensor<half>();
        DataCopy(input, src[row ? start - w : start], w);
        DataCopy(input[w], src[start], n * w);
        DataCopy(input[(n + 1) * w], src[start + (row + n < h ? n : n - 1) * w], w);
        in.EnQue(input);
        input = in.DeQue<half>();
        Cast(data, input, RoundMode::CAST_NONE, (n + 2) * w);
        in.FreeTensor(input);
        const uint32_t size = (n + 2) * width;
        Gather(centre, data, near, 0u, size);
        Gather(side, data, far, 0u, size);
        Muls(centre, centre, 0.75f, size);
        Muls(side, side, 0.25f, size);
        Add(centre, centre, side, size);
        Muls(side, centre, 0.25f, size);
        Muls(centre, centre, 0.75f, size);
        auto output = out.AllocTensor<half>();
        Add(vertical, centre[width], side, len);
        Cast(output, vertical, RoundMode::CAST_RINT, len);
        Add(vertical, centre[width], side[2 * width], len);
        Cast(output[len], vertical, RoundMode::CAST_RINT, len);
        out.EnQue(output);
        output = out.DeQue<half>();
        // Interleave the even and odd rows as part of the output DMA.
        const uint16_t blocks = width / 16;
        DataCopyParams copy{static_cast<uint16_t>(n), blocks, 0, blocks};
        DataCopy(dst[4 * start], output, copy);
        DataCopy(dst[4 * start + width], output[len], copy);
        out.FreeTensor(output);
    }
}

extern "C" void jt_resize_linear(void* x, void* y, uint32_t planes,
    uint32_t h, uint32_t w, uint32_t cores, void* stream)
{
    jt_resize_linear_kernel<<<cores, nullptr, stream>>>(
        (uint8_t*)x, (uint8_t*)y, planes, h, w);
}
)ASCENDC";

    bool try_bilinear_double(Var* x, Var* y)
    {
        // Rows and halo copies use whole 32-byte blocks. Reserve space for
        // two halo rows and at least two work rows in each input tile.
        if (x->dtype() != ns_float16 || y->dtype() != ns_float16 ||
            x->shape.size() != 4 || y->shape.size() != 4 ||
            x->num < 262144 || x->num > UINT32_MAX / 4 || y->num != 4 * x->num ||
            x->shape[2] < 2 || x->shape[3] <= 0 || x->shape[3] > 512 || x->shape[3] % 16 ||
            y->shape[2] != 2 * x->shape[2] || y->shape[3] != 2 * x->shape[3] ||
            !x->is_contiguous() || !y->is_contiguous() ||
            ((reinterpret_cast<uintptr_t>(x->mem_ptr) | reinterpret_cast<uintptr_t>(y->mem_ptr)) & 31u) ||
            graph_capture_active() || acl_graph_capture_active() ||
            std::strncmp(acl_soc_name(), "Ascend910B", 10) != 0)
            return false;
        using Launch = void (*)(void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void*);
        static auto launch = reinterpret_cast<Launch>(acl_compile_ascendc_kernel(
            "acl_resize_linear", bilinear_source, "jt_resize_linear"));
        const int cores = acl_ascendc_vector_cores();
        if (!launch || cores <= 0) return false;
        launch(x->mem_ptr, y->mem_ptr, x->shape[0] * x->shape[1], x->shape[2],
               x->shape[3], cores, aclstream);
        const auto error = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        USER_CHECK(error == ACL_SUCCESS)
            << "ACL bilinear resize launch failed, error " << error;
        acl_ascendc_maybe_sync();
        bilinear_double_launches.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    } // namespace

    UpsampleBilinear2dOpRunner::UpsampleBilinear2dOpRunner()
        : BaseOpRunner("UpsampleBilinear2d")
    {
        use_nchw = true;
    }

    void UpsampleBilinear2dOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<UpsampleBilinear2dAttr *>(op_attr.get());
        USER_CHECK(attr && inputShapes[0].size() == 4 && attr->outputSize.size() == 2)
            << "ACL bilinear resize requires NCHW input and two output dimensions";
        if (!attr->alignCorners && try_bilinear_double(in_[0], out_[0]))
            return;
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> outputSize(
            aclCreateIntArray(attr->outputSize.data(), attr->outputSize.size()),
            aclDestroyIntArray);
        if (!outputSize) LOGf << name << ": aclCreateIntArray failed";
        ret = aclnnUpsampleBilinear2dGetWorkspaceSize(
            inputTensors[0], outputSize.get(), attr->alignCorners, 0.0, 0.0,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnUpsampleBilinear2d, true);
    }

    UpsampleNearest2dBackwardOpRunner::UpsampleNearest2dBackwardOpRunner()
        : BaseOpRunner("UpsampleNearest2dBackward")
    {
        use_nchw = true;
    }

    void UpsampleNearest2dBackwardOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<UpsampleNearest2dAttr *>(op_attr.get());
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> outputSize(
            aclCreateIntArray(attr->outputSize.data(), attr->outputSize.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> inputSize(
            aclCreateIntArray(attr->inputSize.data(), attr->inputSize.size()),
            aclDestroyIntArray);
        if (!outputSize || !inputSize) LOGf << name << ": aclCreateIntArray failed";
        ret = aclnnUpsampleNearest2dBackwardGetWorkspaceSize(
            inputTensors[0], outputSize.get(), inputSize.get(), 0.0, 0.0,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnUpsampleNearest2dBackward, true);
    }

    UpsampleBilinear2dBackwardOpRunner::UpsampleBilinear2dBackwardOpRunner()
        : BaseOpRunner("UpsampleBilinear2dBackward")
    {
        use_nchw = true;
    }

    void UpsampleBilinear2dBackwardOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<UpsampleBilinear2dAttr *>(op_attr.get());
        USER_CHECK(attr && attr->outputSize.size() == 2 && attr->inputSize.size() == 4)
            << "ACL bilinear resize backward requires NCHW inputSize and 2D outputSize";
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> outputSize(
            aclCreateIntArray(attr->outputSize.data(), attr->outputSize.size()),
            aclDestroyIntArray);
        std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> inputSize(
            aclCreateIntArray(attr->inputSize.data(), attr->inputSize.size()),
            aclDestroyIntArray);
        if (!outputSize || !inputSize) LOGf << name << ": aclCreateIntArray failed";
        ret = aclnnUpsampleBilinear2dBackwardGetWorkspaceSize(
            inputTensors[0], outputSize.get(), inputSize.get(), attr->alignCorners,
            0.0, 0.0, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnUpsampleBilinear2dBackward, true);
    }
}
