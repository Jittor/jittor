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
#include "matmul_op_acl.h"

namespace jittor
{
    MatMulOpRunner::MatMulOpRunner() : BaseOpRunner("MatMul")
    {
    }
    void MatMulOpRunner::setupInputDesc()
    {
        auto input_num = in_.size();
        inputShapes.resize(input_num);
        for (size_t input_idx = 0; input_idx < input_num; input_idx++)
        {
            auto &shape = inputShapes[input_idx];
            const auto &var_shape = in_[input_idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
            {
                shape[j] = var_shape[j];
            }
        }
        inputTensors.resize(input_num, nullptr);
        for (size_t idx = 0; idx < input_num; idx++)
        {
            inputTensors[idx] = nullptr;
            if ((jt_name == "matmul_trans_1" && idx == 1) || (jt_name == "matmul_trans_0" && idx == 0))
            {
                auto ret = AcquireFakeTransAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
                if (ret != ACL_SUCCESS) LOGf << name << ": transposed input tensor creation failed. ERROR:" << ret;
            }
            else
            {
                auto ret = AcquireAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
                if (ret != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << ret;
            }
        }
    }
    void MatMulOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        acl_check_fp32_cube(cube_math_type, in_[0]->dtype(), "MatMul");
        ret = aclnnMatmulGetWorkspaceSize(inputTensors[0], inputTensors[1], outputTensors[0], cube_math_type, &workspaceSize, &executor);
        launch(ret, aclnnMatmul, true);
    }

    namespace
    {
        struct AddmmUnitFloat16
        {
            uint16_t bits = 0x3c00; // IEEE binary16 1.0
        };

        template <typename T, aclDataType DType>
        struct AddmmUnitScalarHolder
        {
            T value;
            aclScalar *scalar = nullptr;
            AddmmUnitScalarHolder() : value{}
            {
                scalar = aclCreateScalar(&value, DType);
            }
            ~AddmmUnitScalarHolder()
            {
                if (scalar && acl_backend_is_alive()) aclDestroyScalar(scalar);
            }
        };

        template <>
        AddmmUnitScalarHolder<float, ACL_FLOAT>::AddmmUnitScalarHolder() : value(1.0f)
        {
            scalar = aclCreateScalar(&value, ACL_FLOAT);
        }

        static aclScalar *addmm_unit_scalar(NanoString dtype)
        {
            if (dtype == ns_float16)
            {
                static AddmmUnitScalarHolder<AddmmUnitFloat16, ACL_FLOAT16> holder;
                return holder.scalar;
            }
            static AddmmUnitScalarHolder<float, ACL_FLOAT> holder;
            return holder.scalar;
        }
    } // namespace

    AddmmOpRunner::AddmmOpRunner() : BaseOpRunner("Addmm") {}

    void AddmmOpRunner::setupInputDesc()
    {
        CHECK(in_.size() == 3);
        inputShapes.resize(3);
        inputTensors.resize(3, nullptr);
        for (size_t idx = 0; idx < 2; ++idx)
        {
            auto &shape = inputShapes[idx];
            const auto &var_shape = in_[idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); ++j)
                shape[j] = var_shape[j];
            const bool is_trans = (idx == 0 && trans_a) || (idx == 1 && trans_b);
            auto status = is_trans
                ? AcquireFakeTransAclTensor(scratch->descriptors, shape, in_[idx]->mem_ptr,
                                            in_[idx]->size, get_dtype(in_[idx]->dtype()),
                                            &inputTensors[idx], use_nchw, in_[idx])
                : AcquireAclTensor(scratch->descriptors, shape, in_[idx]->mem_ptr,
                                   in_[idx]->size, get_dtype(in_[idx]->dtype()),
                                   &inputTensors[idx], use_nchw, in_[idx]);
            if (status != ACL_SUCCESS)
                LOGf << name << ": input tensor creation failed. ERROR:" << status;
        }
        // Describe 1-D bias [N] as 2-D [1, N] without copying: CANN 9.1.0's
        // FP32 aclnnAddmm takes a fast cube-epilogue path for [1, N] and a
        // ~5x slower fallback for 1-D [N] on wide GEMMs (e.g. 256x4096x4096).
        Var *bias = in_[2];
        CHECK(bias->shape.size() == 1);
        inputShapes[2] = {1, bias->shape[0]};
        if (bias->is_contiguous())
        {
            auto status = AcquireAclTensor(scratch->descriptors, inputShapes[2],
                                           bias->mem_ptr, bias->size,
                                           get_dtype(bias->dtype()), &inputTensors[2],
                                           use_nchw, nullptr);
            if (status != ACL_SUCCESS)
                LOGf << name << ": bias tensor creation failed. ERROR:" << status;
        }
        else
        {
            int64_t strides[2] = {0, bias->storage_stride(0)};
            int64_t packed_storage = bias->storage_span_bytes() / bias->dsize();
            inputTensors[2] = aclCreateTensor(
                inputShapes[2].data(), 2, get_dtype(bias->dtype()),
                strides, 0, ACL_FORMAT_ND, &packed_storage, 1, bias->mem_ptr);
            if (!inputTensors[2])
                LOGf << name << ": strided bias tensor creation failed.";
        }
    }

    void AddmmOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        acl_check_fp32_cube(cube_math_type, in_[0]->dtype(), "Addmm");
        aclScalar *one = addmm_unit_scalar(in_[0]->dtype());
        if (!one) LOGf << name << ": failed to create unit scalar";
        ret = aclnnAddmmGetWorkspaceSize(
            inputTensors[2], inputTensors[0], inputTensors[1],
            one, one, outputTensors[0], cube_math_type,
            &workspaceSize, &executor);
        launch(ret, aclnnAddmm, true);
    }

    PackedMatMulOpRunner::PackedMatMulOpRunner() : BaseOpRunner("PackedMatMul") {}

    void PackedMatMulOpRunner::setupInputDesc()
    {
        CHECK(in_.size() == 2 && out_.size() == 1);
        auto *x = in_[0], *weight = in_[1], *y = out_[0];
        CHECK(x->shape.size() >= 1 && y->shape.size() == x->shape.size());
        CHECK(weight->shape.size() == 4);
        CHECK(x->dtype() == ns_float16 && weight->dtype() == ns_float16
              && y->dtype() == ns_float16);
        const int64 k = x->shape[x->shape.size()-1], n = y->shape[y->shape.size()-1];
        CHECK(k > 0 && n > 0);
        CHECK(x->is_contiguous() && weight->is_contiguous() && y->is_contiguous());
        CHECK(x->num / k == y->num / n);
        CHECK(weight->shape[0] == (k - 1) / 16 + 1
              && weight->shape[1] == (n - 1) / 16 + 1
              && weight->shape[2] == 16 && weight->shape[3] == 16);
        inputShapes.resize(2);
        // Flatten only in the CANN descriptor. The graph retains its ND
        // shape, and its dense-input boundary has materialized storage views.
        inputShapes[0] = {x->num / k, k};
        inputShapes[1] = {k, n};
        inputTensors.resize(2, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, inputShapes[0], x->mem_ptr, x->size,
            ACL_FLOAT16, &inputTensors[0], false, x);
        CHECK(status == ACL_SUCCESS) << "PackedMatMul input descriptor failed: " << status;
        // NZ packs the original weight [N,K]; [1,K] describes its logical
        // transpose without transposing or repacking the stored coefficients.
        int64_t strides[2] = {1, k};
        int64_t storage[4] = {weight->shape[0], weight->shape[1], 16, 16};
        inputTensors[1] = aclCreateTensor(inputShapes[1].data(), 2, ACL_FLOAT16,
            strides, 0, ACL_FORMAT_FRACTAL_NZ,
            storage, 4, weight->mem_ptr);
        CHECK(inputTensors[1] != nullptr) << "PackedMatMul NZ descriptor failed";
    }

    void PackedMatMulOpRunner::setupOutputDesc()
    {
        auto *y = out_[0];
        const int64 n = y->shape[y->shape.size()-1];
        outputShapes.resize(1);
        outputShapes[0] = {y->num / n, n};
        outputTensors.resize(1, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, outputShapes[0],
            y->mem_ptr, y->size, ACL_FLOAT16, &outputTensors[0], false, y);
        CHECK(status == ACL_SUCCESS) << "PackedMatMul output descriptor failed: " << status;
    }

    void PackedMatMulOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto destroy_nz = [&]() {
            // inputTensors[1] is ACL_FORMAT_FRACTAL_NZ; destroy it directly
            // rather than returning it to the shared ND descriptor pool.
            if (inputTensors.size() > 1 && inputTensors[1])
            {
                aclDestroyTensor(inputTensors[1]);
                inputTensors[1] = nullptr;
            }
        };
        try
        {
            ret = aclnnMatmulGetWorkspaceSize(inputTensors[0], inputTensors[1],
                outputTensors[0], 0, &workspaceSize, &executor);
            launch(ret, aclnnMatmul, true);
        }
        catch (...)
        {
            destroy_nz();
            throw;
        }
        destroy_nz();
    }
}
