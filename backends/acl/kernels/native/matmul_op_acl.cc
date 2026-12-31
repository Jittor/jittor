#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <set>
#include <utility>
#include <vector>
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
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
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
    PackedMatMulOpRunner::~PackedMatMulOpRunner()
    {
        if (inputTensors.size() > 1 && inputTensors[1])
        {
            if (acl_backend_is_alive())
                aclDestroyTensor(inputTensors[1]);
            inputTensors[1] = nullptr;
        }
    }

    void PackedMatMulOpRunner::setupInputDesc()
    {
        CHECK(in_.size() == 2 && out_.size() == 1);
        auto *x = in_[0], *weight = in_[1], *y = out_[0];
        CHECK(x->shape.size() >= 1 && y->shape.size() == x->shape.size());
        CHECK(weight->shape.size() == 4);
        const NanoString dt = x->dtype();
        CHECK((dt == ns_float16 || (dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
              && weight->dtype() == dt && y->dtype() == dt);
        const aclDataType acl_dt = get_dtype(dt);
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
            acl_dt, &inputTensors[0], false, x);
        CHECK(status == ACL_SUCCESS) << "PackedMatMul input descriptor failed: " << status;
        // NZ packs the original weight [N,K]; [1,K] describes its logical
        // transpose without transposing or repacking the stored coefficients.
        int64_t strides[2] = {1, k};
        int64_t storage[4] = {weight->shape[0], weight->shape[1], 16, 16};
        inputTensors[1] = aclCreateTensor(inputShapes[1].data(), 2, acl_dt,
            strides, 0, ACL_FORMAT_FRACTAL_NZ,
            storage, 4, weight->mem_ptr);
        CHECK(inputTensors[1] != nullptr) << "PackedMatMul NZ descriptor failed";
    }

    void PackedMatMulOpRunner::setupOutputDesc()
    {
        auto *y = out_[0];
        const aclDataType acl_dt = get_dtype(y->dtype());
        const int64 n = y->shape[y->shape.size()-1];
        outputShapes.resize(1);
        outputShapes[0] = {y->num / n, n};
        outputTensors.resize(1, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, outputShapes[0],
            y->mem_ptr, y->size, acl_dt, &outputTensors[0], false, y);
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

    WeightQuantMatMulNzOpRunner::WeightQuantMatMulNzOpRunner()
        : BaseOpRunner("WeightQuantMatMulNz") {}

    WeightQuantMatMulNzOpRunner::~WeightQuantMatMulNzOpRunner()
    {
        if (inputTensors.size() > 1 && inputTensors[1])
        {
            if (acl_backend_is_alive())
                aclDestroyTensor(inputTensors[1]);
            inputTensors[1] = nullptr;
        }
    }

    void WeightQuantMatMulNzOpRunner::setupInputDesc()
    {
        CHECK((in_.size() == 3 || in_.size() == 4) && out_.size() == 1);
        auto *x = in_[0], *weight = in_[1], *scale = in_[2], *y = out_[0];
        CHECK(x->shape.size() >= 1 && y->shape.size() == x->shape.size());
        CHECK(weight->shape.size() == 4);
        const NanoString dt = x->dtype();
        CHECK((dt == ns_float16 || (dt == ns_bfloat16 && acl_soc_supports_bfloat16()))
              && weight->dtype() == ns_int8 && scale->dtype() == dt && y->dtype() == dt);
        const aclDataType acl_dt = get_dtype(dt);
        const int64 k = x->shape[x->shape.size()-1], n = y->shape[y->shape.size()-1];
        CHECK(k > 0 && n > 0);
        CHECK(x->is_contiguous() && weight->is_contiguous() && scale->is_contiguous() && y->is_contiguous());
        CHECK(x->num / k == y->num / n);
        CHECK(weight->shape[0] == (k - 1) / 32 + 1
              && weight->shape[1] == (n - 1) / 16 + 1
              && weight->shape[2] == 16 && weight->shape[3] == 32);
        CHECK(scale->num == n);

        const size_t n_in = in_.size();
        inputShapes.resize(n_in);
        inputShapes[0] = {x->num / k, k};
        inputShapes[1] = {k, n};
        inputShapes[2] = {n};
        if (n_in == 4)
        {
            CHECK(in_[3]->dtype() == dt && in_[3]->is_contiguous() && in_[3]->num == n);
            inputShapes[3] = {n};
        }

        inputTensors.resize(n_in, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, inputShapes[0], x->mem_ptr, x->size,
            acl_dt, &inputTensors[0], false, x);
        CHECK(status == ACL_SUCCESS) << "WeightQuantMatMulNz x descriptor failed: " << status;

        int64_t strides[2] = {1, k};
        int64_t storage[4] = {weight->shape[0], weight->shape[1], 16, 32};
        inputTensors[1] = aclCreateTensor(inputShapes[1].data(), 2, ACL_INT8,
            strides, 0, ACL_FORMAT_FRACTAL_NZ,
            storage, 4, weight->mem_ptr);
        CHECK(inputTensors[1] != nullptr) << "WeightQuantMatMulNz NZ weight descriptor failed";

        status = AcquireAclTensor(scratch->descriptors, inputShapes[2], scale->mem_ptr, scale->size,
            acl_dt, &inputTensors[2], false, scale);
        CHECK(status == ACL_SUCCESS) << "WeightQuantMatMulNz scale descriptor failed: " << status;

        if (n_in == 4)
        {
            status = AcquireAclTensor(scratch->descriptors, inputShapes[3], in_[3]->mem_ptr, in_[3]->size,
                acl_dt, &inputTensors[3], false, in_[3]);
            CHECK(status == ACL_SUCCESS) << "WeightQuantMatMulNz offset descriptor failed: " << status;
        }
    }

    void WeightQuantMatMulNzOpRunner::setupOutputDesc()
    {
        auto *y = out_[0];
        const aclDataType acl_dt = get_dtype(y->dtype());
        const int64 n = y->shape[y->shape.size()-1];
        outputShapes.resize(1);
        outputShapes[0] = {y->num / n, n};
        outputTensors.resize(1, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, outputShapes[0],
            y->mem_ptr, y->size, acl_dt, &outputTensors[0], false, y);
        CHECK(status == ACL_SUCCESS) << "WeightQuantMatMulNz output descriptor failed: " << status;
    }

    void WeightQuantMatMulNzOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto destroy_nz = [&]() {
            if (inputTensors.size() > 1 && inputTensors[1])
            {
                aclDestroyTensor(inputTensors[1]);
                inputTensors[1] = nullptr;
            }
        };
        try
        {
            aclTensor *offset_t = (inputTensors.size() == 4) ? inputTensors[3] : nullptr;
            ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2], offset_t,
                nullptr, nullptr, nullptr, antiquant_group_size,
                outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnWeightQuantBatchMatmulV2, true);
        }
        catch (...)
        {
            destroy_nz();
            throw;
        }
        destroy_nz();
    }

    bool acl_eager_matmul(
        Var *a, Var *b, Var *out, bool trans_a, bool trans_b, bool allow_hf32)
    {
        if (!a || !b || !out || !a->mem_ptr || !b->mem_ptr || !out->mem_ptr)
            return false;
        const NanoString dt = a->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            return false;
        if (b->dtype() != dt || out->dtype() != dt)
            return false;
        if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            return false;
        const size_t rank = a->shape.size();
        const size_t b_rank = b->shape.size();
        const bool nd_x_2d = (rank >= 3 && b_rank == 2 && !trans_a);
        if (rank < 2 || (!nd_x_2d && b_rank != rank) || out->shape.size() != rank)
            return false;
        if (a->num <= 0 || b->num <= 0 || out->num <= 0)
            return false;
        if (!a->is_contiguous() || !b->is_contiguous() || !out->is_contiguous())
            return false;
        const int8_t cube_math_type = (dt == ns_float32 && allow_hf32) ? 1 : 0;
        if (dt == ns_float32 && cube_math_type == 0 && !acl_soc_supports_fp32_cube())
            return false;

        int64_t batch_total = 1;
        for (size_t i = 0; i + 2 < rank; ++i)
        {
            if ((!nd_x_2d && a->shape[i] != b->shape[i]) || a->shape[i] != out->shape[i] || a->shape[i] <= 0)
                return false;
            batch_total *= a->shape[i];
        }
        const int64_t a0 = a->shape[rank - 2];
        const int64_t a1 = a->shape[rank - 1];
        const int64_t b0 = b->shape[b_rank - 2];
        const int64_t b1 = b->shape[b_rank - 1];
        const int64_t M = trans_a ? a1 : a0;
        const int64_t Ka = trans_a ? a0 : a1;
        const int64_t Kb = trans_b ? b1 : b0;
        const int64_t N = trans_b ? b0 : b1;
        if (M <= 0 || N <= 0 || Ka <= 0 || Ka != Kb)
            return false;
        if (out->shape[rank - 2] != M || out->shape[rank - 1] != N)
            return false;

        struct ScratchGuard {
            AclRunnerScratch *s;
            ~ScratchGuard() { acl_scratch_release(s); }
        } guard{acl_scratch_acquire()};
        auto &pool = guard.s->descriptors;

        const bool use_2d_mm = (rank == 2 || nd_x_2d);
        const int64_t flat_M = nd_x_2d ? (batch_total * M) : M;
        std::vector<int64_t> a_sh = use_2d_mm
            ? std::vector<int64_t>{nd_x_2d ? flat_M : a0, a1}
            : std::vector<int64_t>{batch_total, a0, a1};
        std::vector<int64_t> b_sh = use_2d_mm
            ? std::vector<int64_t>{b0, b1}
            : std::vector<int64_t>{batch_total, b0, b1};
        const std::vector<int64_t> out_sh = use_2d_mm
            ? std::vector<int64_t>{flat_M, N}
            : std::vector<int64_t>{batch_total, M, N};
        const aclDataType acl_dt = get_dtype(dt);

        ScopedRecycledTensor a_t{&pool, nullptr};
        ScopedRecycledTensor b_t{&pool, nullptr};
        ScopedRecycledTensor out_t{&pool, nullptr};
        // Passing storage=nullptr is safe because callers strictly require contiguous vars.
        if (trans_a)
        {
            if (AcquireFakeTransAclTensor(pool, a_sh, a->mem_ptr, a->size, acl_dt, &a_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
        }
        else
        {
            if (AcquireAclTensor(pool, a_sh, a->mem_ptr, a->size, acl_dt, &a_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
        }
        if (trans_b)
        {
            if (AcquireFakeTransAclTensor(pool, b_sh, b->mem_ptr, b->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
        }
        else
        {
            if (AcquireAclTensor(pool, b_sh, b->mem_ptr, b->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
        }
        if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;

        acl_check_fp32_cube(cube_math_type, dt, use_2d_mm ? "MatMul" : "BatchMatMul");

        uint64_t ws_size = 0;
        aclOpExecutor *executor = nullptr;
        if (use_2d_mm)
        {
            auto ws_ret = aclnnMatmulGetWorkspaceSize(
                a_t.tensor, b_t.tensor, out_t.tensor, cube_math_type, &ws_size, &executor);
            if (ws_ret != ACL_SUCCESS)
                LOGf << "ACL MatMul workspace query failed, return code " << ws_ret
                     << " " << acl_error_to_string(ws_ret);
            if (ws_size > 0)
                mallocWorkSpace(ws_size);
            auto launch_ret = aclnnMatmul(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
            if (launch_ret != ACL_SUCCESS)
                LOGf << "ACL MatMul launch failed, return code " << launch_ret
                     << " " << acl_error_to_string(launch_ret);
        }
        else
        {
            auto ws_ret = aclnnBatchMatMulGetWorkspaceSize(
                a_t.tensor, b_t.tensor, out_t.tensor, cube_math_type, &ws_size, &executor);
            if (ws_ret != ACL_SUCCESS)
                LOGf << "ACL BatchMatMul workspace query failed, return code " << ws_ret
                     << " " << acl_error_to_string(ws_ret);
            if (ws_size > 0)
                mallocWorkSpace(ws_size);
            auto launch_ret = aclnnBatchMatMul(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
            if (launch_ret != ACL_SUCCESS)
                LOGf << "ACL BatchMatMul launch failed, return code " << launch_ret
                     << " " << acl_error_to_string(launch_ret);
        }
        if (runtime_device_state().sync_run)
        {
            auto sret = aclrtSynchronizeStream(aclstream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL MatMul sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }

    bool acl_eager_linear(
        Var *x, Var *w, Var *bias, Var *out, bool allow_hf32)
    {
        if (!x || !w || !out || !x->mem_ptr || !w->mem_ptr || !out->mem_ptr)
            return false;
        if (bias && !bias->mem_ptr)
            return false;
        const NanoString dt = x->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            return false;
        if (w->dtype() != dt || out->dtype() != dt || (bias && bias->dtype() != dt))
            return false;
        if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            return false;
        const int8_t cube_math_type = (dt == ns_float32 && allow_hf32) ? 1 : 0;
        if (dt == ns_float32 && cube_math_type == 0 && !acl_soc_supports_fp32_cube())
            return false;

        const size_t xdim = x->shape.size();
        if (xdim < 1 || w->shape.size() != 2 || out->shape.size() != xdim)
            return false;
        const int64_t N = w->shape[0];
        const int64_t K = w->shape[1];
        if (N <= 0 || K <= 0 || x->shape[xdim - 1] != K || out->shape[xdim - 1] != N)
            return false;
        if (x->num <= 0 || w->num <= 0 || out->num <= 0)
            return false;
        int64_t M = 1;
        for (size_t i = 0; i + 1 < xdim; ++i)
        {
            if (x->shape[i] != out->shape[i] || x->shape[i] <= 0)
                return false;
            M *= x->shape[i];
        }
        if (M <= 0 || x->num != M * K || out->num != M * N)
            return false;
        if (bias && (bias->shape.size() != 1 || bias->shape[0] != N || !bias->is_contiguous()))
            return false;
        if (!x->is_contiguous() || !w->is_contiguous() || !out->is_contiguous())
            return false;

        struct ScratchGuard {
            AclRunnerScratch *s;
            ~ScratchGuard() { acl_scratch_release(s); }
        } guard{acl_scratch_acquire()};
        auto &pool = guard.s->descriptors;

        const std::vector<int64_t> x_sh{M, K};
        std::vector<int64_t> w_sh{N, K};
        const std::vector<int64_t> out_sh{M, N};
        const aclDataType acl_dt = get_dtype(dt);

        ScopedRecycledTensor x_t{&pool, nullptr};
        ScopedRecycledTensor w_t{&pool, nullptr};
        ScopedRecycledTensor out_t{&pool, nullptr};
        ScopedRecycledTensor b_t{&pool, nullptr};

        if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireFakeTransAclTensor(pool, w_sh, w->mem_ptr, w->size, acl_dt, &w_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, out_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;

        uint64_t ws_size = 0;
        aclOpExecutor *executor = nullptr;
        if (bias)
        {
            const std::vector<int64_t> b_sh{1, N};
            if (AcquireAclTensor(pool, b_sh, bias->mem_ptr, bias->size, acl_dt, &b_t.tensor, false, nullptr) != ACL_SUCCESS)
                return false;
            acl_check_fp32_cube(cube_math_type, dt, "Addmm");
            aclScalar *one = addmm_unit_scalar(dt);
            if (!one) return false;
            auto ws_ret = aclnnAddmmGetWorkspaceSize(
                b_t.tensor, x_t.tensor, w_t.tensor,
                one, one, out_t.tensor, cube_math_type,
                &ws_size, &executor);
            if (ws_ret != ACL_SUCCESS) return false;
            if (ws_size > 0) mallocWorkSpace(ws_size);
            auto launch_ret = aclnnAddmm(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
            if (launch_ret != ACL_SUCCESS)
                LOGf << "ACL Eager Linear Addmm launch failed, return code " << launch_ret
                     << " " << acl_error_to_string(launch_ret);
        }
        else
        {
            acl_check_fp32_cube(cube_math_type, dt, "MatMul");
            auto ws_ret = aclnnMatmulGetWorkspaceSize(
                x_t.tensor, w_t.tensor, out_t.tensor, cube_math_type,
                &ws_size, &executor);
            if (ws_ret != ACL_SUCCESS) return false;
            if (ws_size > 0) mallocWorkSpace(ws_size);
            auto launch_ret = aclnnMatmul(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
            if (launch_ret != ACL_SUCCESS)
                LOGf << "ACL Eager Linear MatMul launch failed, return code " << launch_ret
                     << " " << acl_error_to_string(launch_ret);
        }
        if (runtime_device_state().sync_run)
        {
            auto sret = aclrtSynchronizeStream(aclstream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL Eager Linear sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }
}
