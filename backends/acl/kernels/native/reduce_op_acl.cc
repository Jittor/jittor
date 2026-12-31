#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "acl_fused_ascendc.h"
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
#include "aclnnop/aclnn_prod.h"
#include "reduce_op_acl.h"

namespace jittor
{
    ReduceOpRunner::ReduceOpRunner() : BaseOpRunner("reduce")
    {
        use_nchw = false;
    }

    ReduceOpRunner::~ReduceOpRunner()
    {
        if (dim != nullptr)
            aclDestroyIntArray(dim);
    }

    bool acquire_complex_sum(std::vector<aclTensor *> &pool, Var *x, Var *out,
                             const std::vector<int64_t> &dims, bool keep,
                             std::vector<int64_t> &axes, aclTensor **src, aclTensor **dst,
                             ComplexSumSlices *slices)
    {
        if (!acl_complex_layout(x) || !acl_complex_layout(out, true)
            || !out->is_contiguous() || !x->num || !out->num) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(x->mem_ptr);
        const uintptr_t b = reinterpret_cast<uintptr_t>(out->mem_ptr);
        if (a <= b ? b - a < static_cast<uintptr_t>(x->storage_span_bytes())
                   : a - b < static_cast<uintptr_t>(out->size)) return false;

        // Merge only adjacent axes with the same reduction status and a
        // single affine stride. The component axis never enters the mask.
        const int rank = x->shape.size();
        std::vector<bool> reduce(rank, dims.empty());
        for (auto d : dims) {
            if (d < 0 || d >= rank || reduce[d]) return false;
            reduce[d] = true;
        }
        std::vector<int64_t> shape, strides, result;
        std::vector<bool> groups;
        for (int i = 0; i < rank; ++i) {
            const int64_t n = x->shape[i];
            if (n == 1) continue;
            const int64_t st = x->storage_stride(i);
            if (st < 0 || st > INT64_MAX / 2) return false;
            if (!shape.empty() && groups.back() == reduce[i]
                && st <= INT64_MAX / 2 / n && strides.back() == 2 * st * n) {
                shape.back() *= n;
                strides.back() = 2 * st;
            } else {
                shape.push_back(n);
                strides.push_back(2 * st);
                groups.push_back(reduce[i]);
            }
        }
        // Alternating masks can leave eight groups. Slice the outermost
        // retained group so each launch writes a disjoint dense output slab.
        // Direct eager declines before writing and lets the graph do this.
        int64_t offset = 0, slab = 0, count = 1;
        if (shape.size() == 8 && slices) {
            auto first = std::find(groups.begin(), groups.end(), false);
            if (first == groups.end()) return false;
            const auto i = first - groups.begin();
            count = slices->count = shape[i];
            offset = slices->index * strides[i];
            slab = slices->index * (out->size / count);
            shape.erase(shape.begin() + i);
            strides.erase(strides.begin() + i);
            groups.erase(first);
        }
        axes.clear();
        for (size_t i = 0; i < shape.size(); ++i) {
            if (groups[i]) {
                axes.push_back(i);
                if (keep) result.push_back(1);
            } else {
                result.push_back(shape[i]);
                count *= shape[i];
            }
        }
        // Empty ACL axes means reduce everything, including the pair.
        // A scalar or a reduction over singleton axes needs a dummy axis.
        if (axes.empty()) {
            axes.push_back(shape.size());
            shape.push_back(1);
            strides.push_back(2);
            if (keep) result.push_back(1);
        }
        if (shape.size() > 7 || count != out->num) return false;
        shape.push_back(2);
        strides.push_back(1);
        result.push_back(2);
        const int64_t span = x->storage_span_bytes() / 4 - offset;
        return AcquireAclTensorLayout(pool, shape.data(), shape.size(), ACL_FLOAT,
                   strides.data(), ACL_FORMAT_ND, &span, 1,
                   static_cast<float *>(x->mem_ptr) + offset, src) == ACL_SUCCESS
            && AcquireAclTensor(pool, result, static_cast<char *>(out->mem_ptr) + slab,
                                out->size / (slices ? slices->count : 1), ACL_FLOAT, dst) == ACL_SUCCESS;
    }

    void ReduceOpRunner::setupInputDesc()
    {
        if (in_[0]->dtype() == ns_complex64) {
            USER_CHECK(op_idx == 9 && out_[0]->dtype() == ns_complex64)
                << "ACL complex64 reduction requires Sum";
            inputTensors.resize(1, nullptr);
            outputTensors.resize(1, nullptr);
            if (!out_[0]->num) return;
            if (!in_[0]->num) {
                USER_CHECK(acl_complex_layout(in_[0]) && acl_complex_layout(out_[0], true)
                           && out_[0]->is_contiguous()) << "Invalid empty complex sum";
                USER_CHECK(AcquireAclTensor(scratch->descriptors, {2 * out_[0]->num},
                           out_[0]->mem_ptr, out_[0]->size, ACL_FLOAT, &outputTensors[0]) == ACL_SUCCESS)
                    << "Failed to prepare empty complex sum output";
                return;
            }
            attr = dynamic_cast<ReduceAttr *>(op_attr.get());
            keepdims = attr->keepdims;
            USER_CHECK(acquire_complex_sum(scratch->descriptors, in_[0], out_[0], attr->axes,
                                           keepdims, shifted_axes_, &inputTensors[0], &outputTensors[0], &slices_))
                << "Unsupported ACL complex64 Sum layout";
            dim = aclCreateIntArray(shifted_axes_.data(), shifted_axes_.size());
            USER_CHECK(dim) << "ACL complex64 Sum axes creation failed";
            return;
        }
        auto input_num = in_.size();
        inputShapes.resize(input_num);
        for (size_t input_idx = 0; input_idx < input_num; input_idx++)
        {
            auto &shape = inputShapes[input_idx];
            const auto &var_shape = in_[input_idx]->shape;
            // ACL reduce kernels (aclnnAmax/Amin/...) reject 1-D inputs with
            // ERROR 161002. Pad a 1-D input to 2-D (1, N); axes are shifted by
            // +1 in setupOutputDesc so the reduction result is unchanged.
            if (input_idx == 0 && var_shape.size() == 1)
            {
                shape.resize(2);
                shape[0] = 1;
                shape[1] = var_shape[0];
                input_padded_1d = true;
            }
            else
            {
                shape.resize(var_shape.size());
                for (int j = 0; j < var_shape.size(); j++)
                    shape[j] = var_shape[j];
            }
        }

        inputTensors.resize(input_num, nullptr);
        for (size_t idx = 0; idx < input_num; idx++)
        {
            inputTensors[idx] = nullptr;
            auto ret = AcquireAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << ret;
        }
    }

    void ReduceOpRunner::setupOutputDesc()
    {
        if (in_[0]->dtype() == ns_complex64) return;
        auto output_num = out_.size();
        outputShapes.resize(output_num);
        for (size_t output_idx = 1; output_idx < output_num; output_idx++)
        {
            auto &shape = outputShapes[output_idx];
            const auto &var_shape = out_[output_idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
                shape[j] = var_shape[j];
        }

        attr = dynamic_cast<ReduceAttr *>(op_attr.get());
        keepdims = attr->keepdims;
        // A 1-D reduce is always a full reduce producing a single element.
        // When the input was padded to (1, N) we reduce over all padded axes
        // and force a scalar output (keepdims off): ACL rejects the (1,)/keepdims
        // combination with ERROR 161002 but accepts a true scalar.
        shifted_axes_.assign(attr->axes.begin(), attr->axes.end());
        if (input_padded_1d)
        {
            shifted_axes_.clear();
            for (int64_t ax = 0; ax < (int64_t)inputShapes[0].size(); ax++)
                shifted_axes_.push_back(ax);
            keepdims = false;
        }
        dim = aclCreateIntArray(shifted_axes_.data(), shifted_axes_.size());

        // Jittor's broadcast backward may keep only some reduced axes. CANN
        // accepts one keepdims boolean, so describe its canonical result over
        // the same flat output storage; retained singleton axes change no data.
        outputShapes[0].clear();
        for (size_t axis = 0; axis < inputShapes[0].size(); ++axis)
        {
            const bool reduced = std::find(shifted_axes_.begin(),
                shifted_axes_.end(), axis) != shifted_axes_.end();
            if (!reduced)
                outputShapes[0].push_back(inputShapes[0][axis]);
            else if (keepdims)
                outputShapes[0].push_back(1);
        }

        if (op_idx <= 13)
        {
            // Sum/mean/extrema require the retained singleton axes when
            // keepdims is true. The full-product API has no keepdims argument
            // and always consumes a scalar descriptor over the same storage.
            if (input_padded_1d ||
                (attr->axes.size() == in_[0]->shape.size() &&
                 (!keepdims || op_idx == 13)))
                outputShapes[0].clear();
        }

        outputTensors.resize(output_num, nullptr);
        for (size_t idx = 0; idx < output_num; idx++)
        {
            outputTensors[idx] = nullptr;
            auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[idx], out_[idx]->mem_ptr, out_[idx]->size, get_dtype(out_[idx]->dtype()), &outputTensors[idx], use_nchw, out_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << ret;
        }
    }

    void ReduceOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        switch (op_idx)
        {
        case 9:
        {
            if (!out_[0]->num) return;
            if (in_[0]->dtype() == ns_complex64 && !in_[0]->num) {
                ret = aclnnInplaceZeroGetWorkspaceSize(outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnInplaceZero, true);
                return;
            }
            const auto dtype = out_[0]->dtype() == ns_complex64 ? ACL_FLOAT : get_dtype(out_[0]->dtype());
            for (; slices_.index < slices_.count; ++slices_.index) {
                if (slices_.index) {
                    auto &pool = scratch->descriptors;
                    RecycleAclTensor(pool, inputTensors[0]);
                    RecycleAclTensor(pool, outputTensors[0]);
                    inputTensors[0] = outputTensors[0] = nullptr;
                    USER_CHECK(acquire_complex_sum(pool, in_[0], out_[0], attr->axes, keepdims,
                               shifted_axes_, &inputTensors[0], &outputTensors[0], &slices_))
                        << "Invalid complex Sum slab";
                }
                ret = aclnnReduceSumGetWorkspaceSize(inputTensors[0], dim, keepdims, dtype,
                                                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnReduceSum, true);
            }
            break;
        }
        case 10:
        {
            ret = aclnnMeanGetWorkspaceSize(inputTensors[0], dim, keepdims, get_dtype(out_[0]->dtype()), outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnMean, true);
            break;
        }
        case 11:
        {
            ret = aclnnAmaxGetWorkspaceSize(inputTensors[0], dim, keepdims, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnAmax, true);
            break;
        }
        case 12:
        {
            ret = aclnnAminGetWorkspaceSize(inputTensors[0], dim, keepdims, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnAmin, true);
            break;
        }
        case 13:
        {
            const bool reduce_all = attr->axes.size() == in_[0]->shape.size();
            if (input_padded_1d || reduce_all)
            {
                ret = aclnnProdGetWorkspaceSize(
                    inputTensors[0], get_dtype(out_[0]->dtype()),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnProd, true);
            }
            else if (shifted_axes_.size() == 1)
            {
                ret = aclnnProdDimGetWorkspaceSize(
                    inputTensors[0], shifted_axes_[0], keepdims,
                    get_dtype(out_[0]->dtype()), outputTensors[0],
                    &workspaceSize, &executor);
                launch(ret, aclnnProdDim, true);
            }
            else
            {
                std::vector<int64_t> axes = shifted_axes_;
                if (!keepdims)
                    std::sort(axes.rbegin(), axes.rend());

                std::vector<int64_t> current_shape = inputShapes[0];
                aclTensor *current_tensor = inputTensors[0];
                std::vector<aclTensor *> intermediate_tensors;
                std::vector<void *> intermediate_buffers;

                for (size_t index = 0; index < axes.size(); index++)
                {
                    const int64_t axis = axes[index];
                    std::vector<int64_t> next_shape = current_shape;
                    if (keepdims)
                        next_shape[axis] = 1;
                    else
                        next_shape.erase(next_shape.begin() + axis);

                    const bool is_last = index + 1 == axes.size();
                    aclTensor *next_tensor = outputTensors[0];
                    if (!is_last)
                    {
                        uint64_t buffer_size = out_[0]->dsize();
                        for (int64_t extent : next_shape)
                            buffer_size *= extent;

                        void *buffer = nullptr;
                        ret = aclrtMalloc(
                            &buffer, buffer_size, ACL_MEM_MALLOC_HUGE_FIRST);
                        if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate allocation failed. ERROR:" << ret;
                        intermediate_buffers.push_back(buffer);

                        next_tensor = nullptr;
                        ret = CreateAclTensor(
                            next_shape, buffer, buffer_size,
                            get_dtype(out_[0]->dtype()), &next_tensor, use_nchw);
                        if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate tensor creation failed. ERROR:" << ret;
                        intermediate_tensors.push_back(next_tensor);
                    }

                    ret = aclnnProdDimGetWorkspaceSize(
                        current_tensor, axis, keepdims,
                        get_dtype(out_[0]->dtype()), next_tensor,
                        &workspaceSize, &executor);
                    launch(ret, aclnnProdDim, false);

                    current_shape = std::move(next_shape);
                    current_tensor = next_tensor;
                }

                ret = aclrtSynchronizeStream(aclstream);
                if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate synchronization failed. ERROR:" << ret;
                for (aclTensor *tensor : intermediate_tensors)
                    aclDestroyTensor(tensor);
                for (void *buffer : intermediate_buffers)
                    aclrtFree(buffer);
                // The staged path already synchronised unconditionally above,
                // before the intermediates were freed. This keeps the extra
                // diagnostic synchronisation the hand-rolled tail also ran here.
                syncRun();
            }
            break;
        }
        default:
        {
            LOGir << "no such reduce!!";
            exit(-1);
        }
        }
        return;
    }

    namespace
    {
        struct ScopedIntArray
        {
            aclIntArray *ptr = nullptr;
            explicit ScopedIntArray(const vector<int64_t> &v)
            {
                ptr = aclCreateIntArray(v.empty() ? nullptr : v.data(), v.size());
            }
            ~ScopedIntArray() { if (ptr) aclDestroyIntArray(ptr); }
            ScopedIntArray(const ScopedIntArray &) = delete;
            ScopedIntArray &operator=(const ScopedIntArray &) = delete;
        };
    }

    LogSumExpOpRunner::LogSumExpOpRunner() : BaseOpRunner("LogSumExp") {}
    void LogSumExpOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "LogSumExpOpRunner missing StatReduceAttr";
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnLogSumExpGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnLogSumExp, true);
    }

    namespace
    {
        typedef void (*VarStdLaunchFn)(const void *, void *, uint32_t, uint32_t, float, uint32_t, void *);

        string build_var_std_ascendc_src(NanoString dtype, bool take_sqrt)
        {
            const bool is_f32 = (dtype == ns_float32);
            const char *CT = is_f32 ? "float" : (dtype == ns_float16 ? "half" : "bfloat16_t");
            const int dsize = is_f32 ? 4 : 2;
            const int lane = is_f32 ? 8 : 16;

            std::ostringstream ss;
            ss << "// generated by jittor backends/acl/kernels/native/reduce_op_acl.cc\n"
               << "#include \"kernel_operator.h\"\n"
               << "#include <acl/acl.h>\n"
               << "using namespace AscendC;\n\n"
               << "constexpr uint32_t JT_VS_TILE = 4096;\n"
               << "constexpr uint32_t JT_VS_OUT_CHUNK = 256;\n"
               << "constexpr uint32_t JT_VS_LANE = " << lane << ";\n"
               << "constexpr uint32_t JT_VS_DSIZE = " << dsize << ";\n\n"
               << "extern \"C\" __global__ __aicore__ void jt_acl_var_std_kernel(\n"
               << "    GM_ADDR gx, GM_ADDR gy, uint32_t rows, uint32_t width, float correction)\n"
               << "{\n"
               << "    uint32_t blocks = GetBlockNum();\n"
               << "    uint32_t bid = GetBlockIdx();\n"
               << "    uint32_t rows_per_blk = (rows + blocks - 1u) / blocks;\n"
               << "    uint32_t r_start = bid * rows_per_blk;\n"
               << "    if (r_start >= rows) return;\n"
               << "    uint32_t r_end = r_start + rows_per_blk;\n"
               << "    if (r_end > rows) r_end = rows;\n"
               << "    uint64_t width64 = (uint64_t)width;\n"
               << "    float wf = (float)(int32_t)width;\n"
               << "    float denom = wf - correction;\n\n"
               << "    TPipe pipe;\n"
               << "    TBuf<QuePosition::VECCALC> bx_f, bd_v, bwork, bs, bout_f;\n"
               << "    pipe.InitBuffer(bx_f, JT_VS_TILE * 4);\n"
               << "    pipe.InitBuffer(bd_v, JT_VS_TILE * 4);\n"
               << "    pipe.InitBuffer(bwork, JT_VS_TILE * 4);\n"
               << "    pipe.InitBuffer(bs, 32);\n"
               << "    pipe.InitBuffer(bout_f, JT_VS_OUT_CHUNK * 4);\n";
            if (!is_f32)
            {
                ss << "    TBuf<QuePosition::VECCALC> bx_raw, bout_raw;\n"
                   << "    pipe.InitBuffer(bx_raw, JT_VS_TILE * 2);\n"
                   << "    pipe.InitBuffer(bout_raw, JT_VS_OUT_CHUNK * 2);\n";
            }
            ss << "    GlobalTensor<" << CT << "> mx;\n"
               << "    mx.SetGlobalBuffer((__gm__ " << CT << "*)gx, (uint64_t)rows * width64);\n"
               << "    GlobalTensor<" << CT << "> my;\n"
               << "    my.SetGlobalBuffer((__gm__ " << CT << "*)gy, (uint64_t)rows);\n\n"
               << "    LocalTensor<float> x_f = bx_f.Get<float>();\n"
               << "    LocalTensor<float> d_v = bd_v.Get<float>();\n"
               << "    LocalTensor<float> work_v = bwork.Get<float>();\n"
               << "    LocalTensor<float> s_v = bs.Get<float>();\n"
               << "    LocalTensor<float> out_f = bout_f.Get<float>();\n";
            if (!is_f32)
            {
                ss << "    LocalTensor<" << CT << "> x_raw = bx_raw.Get<" << CT << ">();\n"
                   << "    LocalTensor<" << CT << "> out_raw = bout_raw.Get<" << CT << ">();\n";
            }
            // Helper macro-like inline store logic repeated for each branch
            auto emit_store_chunk = [&](const char *ind) {
                ss << ind << "PipeBarrier<PIPE_ALL>();\n";
                if (take_sqrt)
                {
                    ss << ind << "Sqrt(out_f, out_f, cnt);\n"
                       << ind << "PipeBarrier<PIPE_V>();\n";
                }
                if (!is_f32)
                {
                    ss << ind << "Cast(out_raw, out_f, RoundMode::CAST_RINT, cnt);\n"
                       << ind << "PipeBarrier<PIPE_ALL>();\n"
                       << ind << "if (r % JT_VS_LANE == 0u && cnt % JT_VS_LANE == 0u)\n"
                       << ind << "    DataCopy(my[r], out_raw, cnt);\n"
                       << ind << "else {\n"
                       << ind << "    DataCopyExtParams oep{1, cnt * JT_VS_DSIZE, 0, 0, 0};\n"
                       << ind << "    DataCopyPad(my[r], out_raw, oep);\n"
                       << ind << "}\n";
                }
                else
                {
                    ss << ind << "if (r % JT_VS_LANE == 0u && cnt % JT_VS_LANE == 0u)\n"
                       << ind << "    DataCopy(my[r], out_f, cnt);\n"
                       << ind << "else {\n"
                       << ind << "    DataCopyExtParams oep{1, cnt * JT_VS_DSIZE, 0, 0, 0};\n"
                       << ind << "    DataCopyPad(my[r], out_f, oep);\n"
                       << ind << "}\n";
                }
                ss << ind << "PipeBarrier<PIPE_ALL>();\n";
            };

            // Branch 1a: Batched-row burst DMA for aligned widths <= 512
            ss << "\n    if (width <= 512u && (width % JT_VS_LANE == 0u)) {\n"
               << "        uint32_t max_b = JT_VS_TILE / width;\n"
               << "        if (max_b > JT_VS_OUT_CHUNK) max_b = JT_VS_OUT_CHUNK;\n"
               << "        for (uint32_t r = r_start; r < r_end; r += max_b) {\n"
               << "            uint32_t cnt = (r_end - r < max_b) ? (r_end - r) : max_b;\n"
               << "            uint32_t elems = cnt * width;\n"
               << "            PipeBarrier<PIPE_ALL>();\n"
               << "            DataCopy(" << (is_f32 ? "x_f" : "x_raw") << ", mx[(uint64_t)r * width64], elems);\n"
               << "            PipeBarrier<PIPE_ALL>();\n";
            if (!is_f32)
            {
                ss << "            Cast(x_f, x_raw, RoundMode::CAST_NONE, elems);\n"
                   << "            PipeBarrier<PIPE_V>();\n";
            }
            ss << "            for (uint32_t b = 0; b < cnt; ++b) {\n"
               << "                LocalTensor<float> row = x_f[b * width];\n"
               << "                ReduceSum(s_v, row, work_v, (int32_t)width);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                float mean = s_v.GetValue(0) / wf;\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                Adds(d_v, row, -mean, width);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                Mul(d_v, d_v, d_v, width);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                ReduceSum(s_v, d_v, work_v, (int32_t)width);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                float m2 = s_v.GetValue(0);\n"
               << "                float v = (denom <= 0.0f) ? __builtin_nanf(\"\") : (m2 / denom);\n"
               << "                out_f.SetValue(b, v);\n"
               << "            }\n";
            emit_store_chunk("            ");
            ss << "        }\n"
               << "        return;\n"
               << "    }\n\n";

            // Branch 1b: Single-read per row in UB for general width <= JT_VS_TILE (4096)
            ss << "    if (width <= JT_VS_TILE) {\n"
               << "        for (uint32_t r = r_start; r < r_end; r += JT_VS_OUT_CHUNK) {\n"
               << "            uint32_t cnt = (r_end - r < JT_VS_OUT_CHUNK) ? (r_end - r) : JT_VS_OUT_CHUNK;\n"
               << "            for (uint32_t b = 0; b < cnt; ++b) {\n"
               << "                uint64_t row_base = (uint64_t)(r + b) * width64;\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                if ((row_base % JT_VS_LANE == 0u) && (width % JT_VS_LANE == 0u))\n"
               << "                    DataCopy(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base], width);\n"
               << "                else {\n"
               << "                    DataCopyExtParams ep{1, width * JT_VS_DSIZE, 0, 0, 0};\n"
               << "                    DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
               << "                    DataCopyPad(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base], ep, pp);\n"
               << "                }\n"
               << "                PipeBarrier<PIPE_ALL>();\n";
            if (!is_f32)
            {
                ss << "                Cast(x_f, x_raw, RoundMode::CAST_NONE, width);\n"
                   << "                PipeBarrier<PIPE_V>();\n";
            }
            ss << "                ReduceSum(s_v, x_f, work_v, (int32_t)width);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                float mean = s_v.GetValue(0) / wf;\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                Adds(d_v, x_f, -mean, width);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                Mul(d_v, d_v, d_v, width);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                ReduceSum(s_v, d_v, work_v, (int32_t)width);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                float m2 = s_v.GetValue(0);\n"
               << "                float v = (denom <= 0.0f) ? __builtin_nanf(\"\") : (m2 / denom);\n"
               << "                out_f.SetValue(b, v);\n"
               << "            }\n";
            emit_store_chunk("            ");
            ss << "        }\n"
               << "        return;\n"
               << "    }\n\n";

            // Branch 2: Tiled 2-pass shifted-FP32 for wide rows (width > 4096)
            ss << "    for (uint32_t r = r_start; r < r_end; r += JT_VS_OUT_CHUNK) {\n"
               << "        uint32_t cnt = (r_end - r < JT_VS_OUT_CHUNK) ? (r_end - r) : JT_VS_OUT_CHUNK;\n"
               << "        for (uint32_t b = 0; b < cnt; ++b) {\n"
               << "            uint64_t row_base = (uint64_t)(r + b) * width64;\n"
               << "            bool has_full = false;\n"
               << "            float tail_sum = 0.0f;\n"
               << "            for (uint32_t off = 0; off < width; off += JT_VS_TILE) {\n"
               << "                uint32_t cur = (width - off < JT_VS_TILE) ? (width - off) : JT_VS_TILE;\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                if (((row_base + off) % JT_VS_LANE == 0u) && (cur % JT_VS_LANE == 0u))\n"
               << "                    DataCopy(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base + off], cur);\n"
               << "                else {\n"
               << "                    DataCopyExtParams ep{1, cur * JT_VS_DSIZE, 0, 0, 0};\n"
               << "                    DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
               << "                    DataCopyPad(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base + off], ep, pp);\n"
               << "                }\n"
               << "                PipeBarrier<PIPE_ALL>();\n";
            if (!is_f32)
            {
                ss << "                Cast(x_f, x_raw, RoundMode::CAST_NONE, cur);\n"
                   << "                PipeBarrier<PIPE_V>();\n";
            }
            ss << "                if (cur == JT_VS_TILE) {\n"
               << "                    if (!has_full) { Muls(d_v, x_f, 1.0f, JT_VS_TILE); has_full = true; }\n"
               << "                    else { Add(d_v, d_v, x_f, JT_VS_TILE); }\n"
               << "                    PipeBarrier<PIPE_V>();\n"
               << "                } else {\n"
               << "                    ReduceSum(s_v, x_f, work_v, (int32_t)cur);\n"
               << "                    PipeBarrier<PIPE_ALL>();\n"
               << "                    tail_sum += s_v.GetValue(0);\n"
               << "                    PipeBarrier<PIPE_ALL>();\n"
               << "                }\n"
               << "            }\n"
               << "            float total_sum = tail_sum;\n"
               << "            if (has_full) {\n"
               << "                ReduceSum(s_v, d_v, work_v, (int32_t)JT_VS_TILE);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                total_sum += s_v.GetValue(0);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "            }\n"
               << "            float mean = total_sum / wf;\n"
               << "            has_full = false;\n"
               << "            float tail_m2 = 0.0f;\n"
               << "            for (uint32_t off = 0; off < width; off += JT_VS_TILE) {\n"
               << "                uint32_t cur = (width - off < JT_VS_TILE) ? (width - off) : JT_VS_TILE;\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                if (((row_base + off) % JT_VS_LANE == 0u) && (cur % JT_VS_LANE == 0u))\n"
               << "                    DataCopy(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base + off], cur);\n"
               << "                else {\n"
               << "                    DataCopyExtParams ep{1, cur * JT_VS_DSIZE, 0, 0, 0};\n"
               << "                    DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
               << "                    DataCopyPad(" << (is_f32 ? "x_f" : "x_raw") << ", mx[row_base + off], ep, pp);\n"
               << "                }\n"
               << "                PipeBarrier<PIPE_ALL>();\n";
            if (!is_f32)
            {
                ss << "                Cast(x_f, x_raw, RoundMode::CAST_NONE, cur);\n"
                   << "                PipeBarrier<PIPE_V>();\n";
            }
            ss << "                Adds(x_f, x_f, -mean, cur);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                Mul(x_f, x_f, x_f, cur);\n"
               << "                PipeBarrier<PIPE_V>();\n"
               << "                if (cur == JT_VS_TILE) {\n"
               << "                    if (!has_full) { Muls(d_v, x_f, 1.0f, JT_VS_TILE); has_full = true; }\n"
               << "                    else { Add(d_v, d_v, x_f, JT_VS_TILE); }\n"
               << "                    PipeBarrier<PIPE_V>();\n"
               << "                } else {\n"
               << "                    ReduceSum(s_v, x_f, work_v, (int32_t)cur);\n"
               << "                    PipeBarrier<PIPE_ALL>();\n"
               << "                    tail_m2 += s_v.GetValue(0);\n"
               << "                    PipeBarrier<PIPE_ALL>();\n"
               << "                }\n"
               << "            }\n"
               << "            float total_m2 = tail_m2;\n"
               << "            if (has_full) {\n"
               << "                ReduceSum(s_v, d_v, work_v, (int32_t)JT_VS_TILE);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "                total_m2 += s_v.GetValue(0);\n"
               << "                PipeBarrier<PIPE_ALL>();\n"
               << "            }\n"
               << "            float v = (denom <= 0.0f) ? __builtin_nanf(\"\") : (total_m2 / denom);\n"
               << "            out_f.SetValue(b, v);\n"
               << "        }\n";
            emit_store_chunk("        ");
            ss << "    }\n}\n\n"
               << "extern \"C\" void jt_acl_var_std_launch(\n"
               << "    const void *x, void *y, uint32_t rows, uint32_t width,\n"
               << "    float correction, uint32_t bd, void *stream)\n"
               << "{\n"
               << "    jt_acl_var_std_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n"
               << "        (GM_ADDR)x, (GM_ADDR)y, rows, width, correction);\n"
               << "}\n";
            return ss.str();
        }

        VarStdLaunchFn get_var_std_launcher(NanoString dtype, bool take_sqrt)
        {
            static std::mutex mu;
            static std::unordered_map<int, VarStdLaunchFn> cache;
            int key = (dtype == ns_float32 ? 0 : (dtype == ns_float16 ? 2 : 4)) + (take_sqrt ? 1 : 0);
            std::lock_guard<std::mutex> lk(mu);
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            string src = build_var_std_ascendc_src(dtype, take_sqrt);
            string tag = string("acl_varstd_") + (take_sqrt ? "std_" : "var_") + dtype.to_cstring();
            void *sym = acl_compile_ascendc_kernel(tag, src, "jt_acl_var_std_launch");
            VarStdLaunchFn fn = reinterpret_cast<VarStdLaunchFn>(sym);
            cache[key] = fn;
            return fn;
        }

        bool try_stat_reduce_trailing_ascendc(
            Var *x, Var *y, const std::vector<int64_t> &dims,
            double correction, bool take_sqrt, aclrtStream stream)
        {
            if (!x || !y || !x->is_contiguous() || !y->is_contiguous()
                || x->storage_offset_bytes != 0 || y->storage_offset_bytes != 0)
                return false;
            if (x->dtype() != y->dtype()) return false;
            const int nd = (int)x->shape.size();
            if (nd < 1 || x->num <= 0) return false;
            // Verify dims forms a contiguous trailing suffix {k, k+1, ..., nd-1}
            std::vector<int> norm;
            if (dims.empty())
            {
                for (int i = 0; i < nd; ++i) norm.push_back(i);
            }
            else
            {
                norm.reserve(dims.size());
                for (int64_t d : dims)
                {
                    int di = (int)d;
                    if (di < 0) di += nd;
                    if (di < 0 || di >= nd) return false;
                    norm.push_back(di);
                }
                std::sort(norm.begin(), norm.end());
                norm.erase(std::unique(norm.begin(), norm.end()), norm.end());
            }
            const int k = nd - (int)norm.size();
            if (k < 0) return false;
            for (size_t i = 0; i < norm.size(); ++i)
                if (norm[i] != k + (int)i) return false;
            int64 rows = 1, width = 1;
            for (int i = 0; i < k; ++i) rows *= x->shape[i];
            for (int i = k; i < nd; ++i) width *= x->shape[i];
            if (y->num != rows) return false;
            return acl_launch_var_std_ascendc(
                x->mem_ptr, y->mem_ptr, rows, width, correction, take_sqrt, x->dtype(), stream);
        }
    } // namespace

    bool acl_launch_var_std_ascendc(
        const void *x_ptr, void *out_ptr, int64 rows, int64 width,
        double correction, bool take_sqrt, NanoString dtype, aclrtStream stream)
    {
        if (!x_ptr || !out_ptr || rows < 1 || width < 1 || width > 65536) return false;
        if (rows > (int64)0x7fffffff) return false;
        if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
        if (!std::isfinite(correction)) return false;
        if (((reinterpret_cast<uintptr_t>(x_ptr) & 31u) != 0u)
            || ((reinterpret_cast<uintptr_t>(out_ptr) & 31u) != 0u))
            return false;
        // For huge single-row reductions (> 65536 already rejected above); on Ascend 310P
        // or if AscendC toolchain is unavailable, acl_ascendc_vector_cores() returns 0/fallback.
        int ncores = acl_ascendc_vector_cores();
        if (ncores <= 0) return false;
        VarStdLaunchFn fn = get_var_std_launcher(dtype, take_sqrt);
        if (!fn) return false;
        uint32_t bd = (uint32_t)std::min<int64>(rows, (int64)ncores);
        if (bd == 0) bd = 1;
        fn(x_ptr, out_ptr, (uint32_t)rows, (uint32_t)width, (float)correction, bd, stream);
        return true;
    }

    bool acl_try_var_std_ascendc(
        const void *x_ptr, void *out_ptr, int64 rows, int64 width,
        double correction, bool take_sqrt, NanoString dtype)
    {
        return acl_launch_var_std_ascendc(
            x_ptr, out_ptr, rows, width, correction, take_sqrt, dtype, aclstream);
    }

    StdOpRunner::StdOpRunner() : BaseOpRunner("Std") {}
    void StdOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "StdOpRunner missing StatReduceAttr";
        if (in_.size() == 1 && out_.size() == 1
            && try_stat_reduce_trailing_ascendc(
                in_[0], out_[0], attr->dims, (double)attr->correction, true, aclstream))
            return;
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnStdGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->correction, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnStd, true);
    }

    VarCorrectionOpRunner::VarCorrectionOpRunner() : BaseOpRunner("VarCorrection") {}
    void VarCorrectionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "VarCorrectionOpRunner missing StatReduceAttr";
        if (in_.size() == 1 && out_.size() == 1
            && try_stat_reduce_trailing_ascendc(
                in_[0], out_[0], attr->dims, (double)attr->correction, false, aclstream))
            return;
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnVarCorrectionGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->correction, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnVarCorrection, true);
    }
}
