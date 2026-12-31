#include <acl/acl.h>
#include "aclops/binary_op_acl.h"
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

#include "unary_op_acl.h"

namespace jittor
{
    UnaryOpRunner::UnaryOpRunner() : BaseOpRunner("unary")
    {
        use_nchw = false;
        is_group_op = true;
    }

    bool UnaryOpRunner::stridedHighRankCast() const
    {
        return name == "Cast" && in_[0]->shape.size() > 8
            && (!in_[0]->is_contiguous() || !out_[0]->is_contiguous());
    }

    void UnaryOpRunner::setupInputDesc()
    {
        if (name == "Neg" && in_[0]->dtype() == ns_complex64) {
            inputTensors.resize(1, nullptr);
            outputTensors.resize(1, nullptr);
            if (!in_[0]->num && !out_[0]->num) return;
            USER_CHECK(acquire_complex_unary(scratch->descriptors, in_[0], out_[0],
                                             &inputTensors[0], &outputTensors[0]))
                << "Invalid ACL complex64 Neg layout";
            return;
        }
        payload_copy = name == "Cast" && in_[0]->dtype() == ns_complex64
            && out_[0]->dtype() == ns_complex64;
        if (payload_copy && stridedHighRankCast()) {
            USER_CHECK(acl_complex_layout(in_[0]) && acl_complex_layout(out_[0], true))
                << "Invalid ACL contiguous layout";
        }
        if (!stridedHighRankCast()) { BaseOpRunner::setupInputDesc(); return; }
        inputTensors.resize(1, nullptr);
    }

    void UnaryOpRunner::setupOutputDesc()
    {
        if (name == "Neg" && in_[0]->dtype() == ns_complex64) return;
        if (!stridedHighRankCast()) { BaseOpRunner::setupOutputDesc(); return; }
        outputTensors.resize(1, nullptr);
    }

    void UnaryOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (name == "Neg" && in_[0]->dtype() == ns_complex64 && !in_[0]->num) return;
        // On-device complex64 -> float32 extraction (.real via Cast, .imag via
        // Imag): interleaved (re, im) float32 pairs are copied via a stride-2
        // ACL_FLOAT view with offset 0 (real) or 1 (imag) at full HBM bandwidth,
        // avoiding both CPU fallback on Imag and CANN's slow complex64 Cast.
        if ((name == "Imag" || name == "Cast")
            && in_[0]->dtype() == ns_complex64
            && out_[0]->dtype() == ns_float32)
        {
            auto *input = in_[0];
            auto *output = out_[0];
            if (input->num == 0) return;
            const int64_t offset_f32 = (name == "Imag") ? 1 : 0;
            const int64_t storage_len = std::max<int64_t>(
                input->storage_span_bytes() / static_cast<int64_t>(sizeof(float)),
                offset_f32 + 1);
            const bool flatten_1d = input->is_contiguous() && output->is_contiguous();
            vector<int64_t> src_shape;
            vector<int64_t> src_strides;
            if (flatten_1d)
            {
                src_shape = {input->num};
                src_strides = {2};
            }
            else if (input->shape.size() == 0)
            {
                src_shape = {1};
                src_strides = {2};
            }
            else
            {
                USER_CHECK(input->shape.size() <= 8)
                    << "ACL complex64 view requires rank <= 8 for non-contiguous tensors, got "
                    << input->shape.size();
                src_shape.resize(input->shape.size());
                src_strides.resize(input->shape.size());
                for (size_t i = 0; i < input->shape.size(); ++i)
                {
                    const int64_t st = input->storage_stride(i);
                    USER_CHECK(st >= 0)
                        << "ACL complex64 view requires non-negative strides, got " << st;
                    src_shape[i] = input->shape[i];
                    src_strides[i] = st * 2;
                }
            }
            using ScopedAclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
            ScopedAclTensor src_view(
                aclCreateTensor(
                    src_shape.data(), src_shape.size(), aclDataType::ACL_FLOAT,
                    src_strides.data(), offset_f32, aclFormat::ACL_FORMAT_ND,
                    &storage_len, 1, input->mem_ptr),
                aclDestroyTensor);
            USER_CHECK(src_view != nullptr) << "ACL complex64 view creation failed";
            ScopedAclTensor owned_dst(nullptr, aclDestroyTensor);
            aclTensor *dst_view = outputTensors[0];
            if (flatten_1d)
            {
                int64_t out_shape_1d = output->num;
                int64_t out_stride_1d = 1;
                int64_t out_storage = output->num;
                owned_dst.reset(aclCreateTensor(
                    &out_shape_1d, 1, aclDataType::ACL_FLOAT,
                    &out_stride_1d, 0, aclFormat::ACL_FORMAT_ND,
                    &out_storage, 1, output->mem_ptr));
                USER_CHECK(owned_dst != nullptr) << "ACL complex64 dst view creation failed";
                dst_view = owned_dst.get();
            }
            ret = aclnnInplaceCopyGetWorkspaceSize(dst_view, src_view.get(), &workspaceSize, &executor);
            launch(ret, aclnnInplaceCopy, true);
            return;
        }
        auto execute = [&] {
            if (payload_copy) {
                if (!out_[0]->num) return;
                ret = aclnnInplaceCopyGetWorkspaceSize(outputTensors[0], inputTensors[0],
                                                       &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, false);
                return;
            }
            AclWorkspaceArguments args;
            args.x = inputTensors[0];
            args.output = outputTensors[0];
            if (name == "Cast") args.dtype = get_dtype(out_[0]->dtype());
            ret = it->second.workspace(args, &workspaceSize, &executor);
            launch(ret, it->second.launcher(), false);
        };
        if (!stridedHighRankCast()) { execute(); return; }

        // CANN limits Cast to eight logical axes. Flattening a view would
        // discard its strides. Iterate its leading coordinates instead,
        // retaining the last eight axes and both operands' physical strides.
        // All chunks stay on the same device stream; no host tensor copy or
        // graph replay is involved. Dense high-rank tensors keep one launch.
        auto* input = in_[0];
        auto* output = out_[0];
        if (!input->num) return;
        const int prefix = input->shape.size() - 8;
        vector<int64_t> shape(8), input_strides(8), output_strides(8);
        int64_t elements = 1;
        for (int i = 0; i < 8; ++i) {
            shape[i] = input->shape[prefix + i];
            input_strides[i] = input->storage_stride(prefix + i);
            output_strides[i] = output->storage_stride(prefix + i);
            elements *= shape[i];
        }
        for (int64_t chunk = 0; chunk < input->num / elements; ++chunk) {
            int64_t remaining = chunk, input_offset = 0, output_offset = 0;
            for (int i = prefix - 1; i >= 0; --i) {
                auto coordinate = remaining % input->shape[i];
                remaining /= input->shape[i];
                input_offset += coordinate * input->storage_stride(i);
                output_offset += coordinate * output->storage_stride(i);
            }
            int64_t input_span = input->storage_span_bytes() / input->dsize() - input_offset;
            int64_t output_span = output->storage_span_bytes() / output->dsize() - output_offset;
            inputTensors[0] = aclCreateTensor(shape.data(), 8, payload_copy ? ACL_INT64 : get_dtype(input->dtype()),
                input_strides.data(), 0, aclFormat::ACL_FORMAT_ND, &input_span, 1,
                static_cast<char*>(input->mem_ptr) + input_offset * input->dsize());
            outputTensors[0] = aclCreateTensor(shape.data(), 8, payload_copy ? ACL_INT64 : get_dtype(output->dtype()),
                output_strides.data(), 0, aclFormat::ACL_FORMAT_ND, &output_span, 1,
                static_cast<char*>(output->mem_ptr) + output_offset * output->dsize());
            USER_CHECK(inputTensors[0] && outputTensors[0])
                << "ACL Cast could not describe a strided high-rank chunk";
            execute();
            cleanupDesc();
        }
    }
}
