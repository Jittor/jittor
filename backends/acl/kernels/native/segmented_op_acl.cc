// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/executor.h"
#include "core/op.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/segmented_op.h"
#include "runtime/cuda_fast_ops/segmented.h"
#include "runtime/device_state.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "acl_fused_ascendc.h"
#include "aclnn/aclnn.h"
#include <aclnnop/aclnn_cast.h>
#include "aclops/utils.h"
#include "aclops/segmented_op_acl.h"

namespace jittor {
namespace {

using AclExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);
using InplaceCopyWsFn = aclnnStatus (*)(
    aclTensor *, const aclTensor *, uint64_t *, aclOpExecutor **);

struct SegAclSymbols {
    InplaceCopyWsFn copy_ws = nullptr;
    AclExecFn copy = nullptr;

    SegAclSymbols() {
        auto load = [](const char *name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, name);
            if (!sym) {
                if (void *h = dlopen("libopapi.so", RTLD_LAZY | RTLD_NOLOAD)) {
                    sym = dlsym(h, name);
                    dlclose(h);
                }
            }
            return sym;
        };
        copy_ws = reinterpret_cast<InplaceCopyWsFn>(load("aclnnInplaceCopyGetWorkspaceSize"));
        copy    = reinterpret_cast<AclExecFn>(load("aclnnInplaceCopy"));
    }
};

const SegAclSymbols &syms() {
    static SegAclSymbols s;
    return s;
}

struct TensorGuard {
    aclTensor *t = nullptr;
    explicit TensorGuard(aclTensor *ptr = nullptr) : t(ptr) {}
    ~TensorGuard() { if (t) aclDestroyTensor(t); }
    TensorGuard(const TensorGuard &) = delete;
    TensorGuard &operator=(const TensorGuard &) = delete;
};

std::vector<int64_t> contig_strides(const std::vector<int64_t> &shape) {
    std::vector<int64_t> st(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        st[i] = st[i + 1] * shape[i + 1];
    return st;
}

int64_t numel_of(const std::vector<int64_t> &shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

aclTensor *make_contig_tensor(const std::vector<int64_t> &shape, void *ptr, aclDataType dt) {
    const auto st = contig_strides(shape);
    int64_t sdim = numel_of(shape);
    aclTensor *t = aclCreateTensor(
        shape.data(), shape.size(), dt,
        st.data(), /*offset=*/0, aclFormat::ACL_FORMAT_ND,
        &sdim, 1, ptr);
    INTERNAL_ASSERT(t != nullptr) << "segmented(acl): aclCreateTensor failed";
    return t;
}

void exec_aclnn(aclnnStatus ws_ret, uint64_t ws_size, aclOpExecutor *exec,
                AclExecFn launcher, const char *ctx) {
    USER_CHECK(ws_ret == ACL_SUCCESS)
        << "segmented(acl): " << ctx << " GetWorkspaceSize failed: "
        << acl_error_to_string(ws_ret);
    void *ws = ws_size > 0 ? mallocWorkSpace(ws_size) : nullptr;
    aclnnStatus run_ret = launcher(ws, ws_size, exec, aclstream);
    USER_CHECK(run_ret == ACL_SUCCESS)
        << "segmented(acl): " << ctx << " launch failed: "
        << acl_error_to_string(run_ret);
}

void *ensure_contiguous(Var *v, ScopedDeviceScratch &scratch, Allocator *alloc, const char *ctx) {
    if (!v || v->num <= 0) return v ? v->mem_ptr : nullptr;
    if (v->is_contiguous() && v->storage_offset_bytes == 0) return v->mem_ptr;
    const size_t bytes = static_cast<size_t>(v->num) * v->dtype().dsize();
    scratch.init(alloc, bytes, ctx);
    std::vector<int64_t> shape(v->shape.size());
    for (size_t i = 0; i < shape.size(); ++i) shape[i] = v->shape[i];
    aclTensor *src_raw = nullptr;
    auto cret = CreateAclTensor(shape, v->mem_ptr, v->size, get_dtype(v->dtype()), &src_raw, false, v);
    USER_CHECK(cret == ACL_SUCCESS) << "segmented(acl): CreateAclTensor failed";
    TensorGuard src(src_raw);
    TensorGuard dst(make_contig_tensor(shape, scratch.ptr, get_dtype(v->dtype())));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(syms().copy_ws(dst.t, src.t, &ws, &exec), ws, exec, syms().copy, "InplaceCopy");
    return scratch.ptr;
}

void cast_i32_to_i64(void *src_ptr, void *dst_ptr, int64_t count) {
    if (count <= 0) return;
    std::vector<int64_t> shape{count};
    TensorGuard src(make_contig_tensor(shape, src_ptr, ACL_INT32));
    TensorGuard dst(make_contig_tensor(shape, dst_ptr, ACL_INT64));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnCastGetWorkspaceSize(src.t, ACL_INT64, dst.t, &ws, &exec),
               ws, exec, aclnnCast, "Cast(offsets_i32_to_i64)");
}

// =========================================================================
// Native Ascend C AIV Kernels for Packed Ragged SegmentedOp:
//   Zero padding, zero D2H sync (reads device cu_seqlens directly in kernel),
//   FP32 accumulation across FP32 / FP16 / BF16, exact IEEE NaN & tie rules.
//
// Two regimes:
//   - Wide   (width >= 8): 256-bit SIMD over DTILE=1024 (128-aligned for Compare/Select),
//                          parallelized over (segment, d_tile) across 40 AIVs.
//   - Narrow (1 <= width < 8): contiguous token chunks (2048 elems/DMA) in UB SRAM,
//                          parallelized over segments across 40 AIVs.
// =========================================================================
using SegLaunchFn = void (*)(
    void *in_ptr, void *off_ptr, void *saved0_ptr, void *saved1_ptr, void *out_ptr,
    uint32_t segments, uint32_t width, uint32_t init_bits,
    uint32_t bd, void *stream);

int dtype_code_of(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

const char *ctype_for_code(int dt_code) {
    if (dt_code == 1) return "half";
    if (dt_code == 2) return "bfloat16_t";
    return "float";
}

int dsize_for_code(int dt_code) {
    return (dt_code == 0) ? 4 : 2;
}

std::string build_segmented_wide_src(int dt_code, int mode, bool backward) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    const bool is_minmax = (mode == SegMax || mode == SegMin);
    const bool is_softmax = (mode == SegSoftmax);
    const bool is_summean = (mode == SegSum || mode == SegMean);

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t DTILE = 1024;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_seg_wide_kernel(\n";
    s += "    GM_ADDR g_in, GM_ADDR g_off, GM_ADDR g_s0, GM_ADDR g_s1, GM_ADDR g_out,\n";
    s += "    uint32_t S, uint32_t D, uint32_t init_bits)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    uint32_t n_d = (D + DTILE - 1u) / DTILE;\n";
    s += "    uint32_t total = S * n_d;\n";
    s += "    if (bid >= total) return;\n";
    s += "    union { uint32_t u; float f; } cvt; cvt.u = init_bits;\n";
    s += "    float init_val = cvt.f;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_off;\n";
    s += "    pipe.InitBuffer(b_off, 32);\n";
    s += "    LocalTensor<int64_t> off_ub = b_off.Get<int64_t>();\n";
    s += "    TBuf<QuePosition::VECCALC> b_a, b_v, b_t, b_t2;\n";
    s += "    pipe.InitBuffer(b_a, DTILE * 4);\n";
    s += "    pipe.InitBuffer(b_v, DTILE * 4);\n";
    s += "    pipe.InitBuffer(b_t, DTILE * 4);\n";
    s += "    pipe.InitBuffer(b_t2, DTILE * 4);\n";
    s += "    LocalTensor<float> acc_f = b_a.Get<float>();\n";
    s += "    LocalTensor<float> v_f = b_v.Get<float>();\n";
    s += "    LocalTensor<float> tmp_f = b_t.Get<float>();\n";
    s += "    LocalTensor<float> tmp2_f = b_t2.Get<float>();\n";

    if ((!backward && (is_minmax || is_softmax)) || (backward && is_minmax)) {
        s += "    TBuf<QuePosition::VECCALC> b_m0, b_m1, b_m2;\n";
        s += "    pipe.InitBuffer(b_m0, DTILE);\n";
        s += "    pipe.InitBuffer(b_m1, DTILE);\n";
        s += "    pipe.InitBuffer(b_m2, DTILE);\n";
        s += "    LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>();\n";
        s += "    LocalTensor<uint8_t> m1 = b_m1.Get<uint8_t>();\n";
        s += "    LocalTensor<uint8_t> m2 = b_m2.Get<uint8_t>();\n";
    }
    if (!backward && is_softmax) {
        s += "    TBuf<QuePosition::VECCALC> b_sum;\n";
        s += "    pipe.InitBuffer(b_sum, DTILE * 4);\n";
        s += "    LocalTensor<float> sum_f = b_sum.Get<float>();\n";
    }
    if (backward && is_minmax) {
        s += "    TBuf<QuePosition::VECCALC> b_best, b_dy, b_one, b_zero;\n";
        s += "    pipe.InitBuffer(b_best, DTILE * 4);\n";
        s += "    pipe.InitBuffer(b_dy, DTILE * 4);\n";
        s += "    pipe.InitBuffer(b_one, DTILE * 4);\n";
        s += "    pipe.InitBuffer(b_zero, DTILE * 4);\n";
        s += "    LocalTensor<float> best_f = b_best.Get<float>();\n";
        s += "    LocalTensor<float> dy_f = b_dy.Get<float>();\n";
        s += "    LocalTensor<float> one_f = b_one.Get<float>();\n";
        s += "    LocalTensor<float> zero_f = b_zero.Get<float>();\n";
        s += "    Duplicate(one_f, 1.0f, DTILE);\n";
        s += "    Duplicate(zero_f, 0.0f, DTILE);\n";
    }
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_raw, b_raw2, b_oraw;\n";
        s += "    pipe.InitBuffer(b_raw, DTILE * 2);\n";
        s += "    pipe.InitBuffer(b_raw2, DTILE * 2);\n";
        s += "    pipe.InitBuffer(b_oraw, DTILE * 2);\n";
        s += std::string("    LocalTensor<") + CT + "> raw_t = b_raw.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> raw2_t = b_raw2.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> out_raw = b_oraw.Get<" + CT + ">();\n";
    }

    s += std::string("    GlobalTensor<") + CT + "> gm_in, gm_s0, gm_s1, gm_out;\n";
    s += "    GlobalTensor<int64_t> gm_off;\n";
    s += std::string("    gm_in.SetGlobalBuffer((__gm__ ") + CT + "*)g_in);\n";
    s += "    gm_off.SetGlobalBuffer((__gm__ int64_t*)g_off);\n";
    s += std::string("    gm_s0.SetGlobalBuffer((__gm__ ") + CT + "*)g_s0);\n";
    s += std::string("    gm_s1.SetGlobalBuffer((__gm__ ") + CT + "*)g_s1);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + CT + "*)g_out);\n\n";

    auto emit_load_f32 = [&](const char *dst_f, const char *raw_buf, const char *gm_expr, const char *indent) {
        if (narrow) {
            s += std::string(indent) + "DataCopyPad(" + raw_buf + ", " + gm_expr + ", ep, pp);\n";
            s += std::string(indent) + "SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += std::string(indent) + "Cast(" + dst_f + ", " + raw_buf + ", RoundMode::CAST_NONE, dc);\n";
            s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
            s += std::string(indent) + "SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
        } else {
            s += std::string(indent) + "DataCopyPad(" + dst_f + ", " + gm_expr + ", ep, pp);\n";
            s += std::string(indent) + "SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
        }
    };
    auto emit_store_f32 = [&](const char *src_f, const char *gm_expr, const char *indent) {
        if (narrow) {
            s += std::string(indent) + "Cast(out_raw, " + src_f + ", RoundMode::CAST_RINT, dc);\n";
            s += std::string(indent) + "SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
            s += std::string(indent) + "DataCopyPad(" + gm_expr + ", out_raw, ep);\n";
            s += std::string(indent) + "SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        } else {
            s += std::string(indent) + "SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
            s += std::string(indent) + "DataCopyPad(" + gm_expr + ", " + src_f + ", ep);\n";
            s += std::string(indent) + "SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        }
    };
    auto emit_nan_minmax = [&](const char *cmp_fn, const char *indent) {
        // On dav-c220, CMPMODE::EQ returns 1 for non-NaN and 0 for NaN (whereas CMPMODE::NE is ordered and returns 0 on NaN).
        s += std::string(indent) + "Compare(m0, acc_f, acc_f, CMPMODE::EQ, dc_al);\n";
        s += std::string(indent) + "Compare(m1, v_f, v_f, CMPMODE::EQ, dc_al);\n";
        s += std::string(indent) + cmp_fn + "(tmp_f, acc_f, v_f, dc_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
        s += std::string(indent) + "Select(tmp2_f, m1, tmp_f, v_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
        s += std::string(indent) + "Select(acc_f, m0, tmp2_f, acc_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
    };

    s += "    for (uint32_t tid = bid; tid < total; tid += blocks) {\n";
    s += "        uint32_t seg = tid / n_d;\n";
    s += "        uint32_t db = tid - seg * n_d;\n";
    s += "        uint32_t d0 = db * DTILE;\n";
    s += "        uint32_t dc = (D - d0) < DTILE ? (D - d0) : DTILE;\n";
    s += "        uint32_t dc_al = (dc + 127u) & ~127u;\n";
    s += "        DataCopyExtParams ep_off{1, 16u, 0, 0, 0};\n";
    s += "        DataCopyPadExtParams<int64_t> pp_off{false, 0, 0, 0};\n";
    s += "        DataCopyPad(off_ub, gm_off[seg], ep_off, pp_off);\n";
    s += "        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);\n";
    s += "        int64_t first = off_ub.GetValue(0);\n";
    s += "        int64_t last = off_ub.GetValue(1);\n";
    s += "        int64_t len = last - first;\n";
    s += "        SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);\n";
    s += "        DataCopyExtParams ep{1, dc * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";

    if (!backward) {
        if (is_summean) {
            s += "        Duplicate(acc_f, 0.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Add(acc_f, acc_f, v_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            if (mode == SegMean) {
                s += "        if (len > 0) {\n";
                s += "            Duplicate(tmp_f, (float)(int32_t)len, dc_al);\n";
                s += "            PipeBarrier<PIPE_V>();\n";
                s += "            Div(acc_f, acc_f, tmp_f, dc);\n";
                s += "            PipeBarrier<PIPE_V>();\n";
                s += "        }\n";
            }
            emit_store_f32("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D + d0]", "        ");
        } else if (is_minmax) {
            const char *cmp_fn = (mode == SegMax) ? "Max" : "Min";
            s += "        Duplicate(acc_f, init_val, dc_al);\n";
            s += "        Duplicate(v_f, init_val, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            emit_nan_minmax(cmp_fn, "            ");
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            emit_store_f32("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D + d0]", "        ");
        } else {
            // SegSoftmax forward: 3-pass numerically stable max -> sum(exp) -> exp/sum
            s += "        if (len <= 0) { PipeBarrier<PIPE_ALL>(); continue; }\n";
            s += "        Duplicate(acc_f, init_val, dc_al);\n";
            s += "        Duplicate(v_f, init_val, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            emit_nan_minmax("Max", "            ");
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            s += "        Duplicate(sum_f, 0.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Sub(tmp_f, v_f, acc_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Exp(tmp_f, tmp_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Add(sum_f, sum_f, tmp_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            s += "        Duplicate(tmp2_f, 1.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Div(sum_f, tmp2_f, sum_f, dc);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Sub(tmp_f, v_f, acc_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Exp(tmp_f, tmp_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Mul(tmp_f, tmp_f, sum_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            emit_store_f32("tmp_f", "gm_out[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
        }
    } else {
        // BACKWARD
        s += "        if (len <= 0) { PipeBarrier<PIPE_ALL>(); continue; }\n";
        if (is_summean) {
            emit_load_f32("acc_f", "raw_t", "gm_in[(uint64_t)seg * (uint64_t)D + d0]", "        ");
            if (mode == SegMean) {
                s += "        Duplicate(tmp_f, (float)(int32_t)len, dc_al);\n";
                s += "        PipeBarrier<PIPE_V>();\n";
                s += "        Div(acc_f, acc_f, tmp_f, dc);\n";
                s += "        PipeBarrier<PIPE_V>();\n";
            }
            if (narrow) {
                s += "        Cast(out_raw, acc_f, RoundMode::CAST_RINT, dc);\n";
                s += "        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
                s += "        for (int64_t i = first; i < last; ++i) {\n";
                s += "            DataCopyPad(gm_out[(uint64_t)i * (uint64_t)D + d0], out_raw, ep);\n";
                s += "        }\n";
                s += "        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
            } else {
                s += "        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
                s += "        for (int64_t i = first; i < last; ++i) {\n";
                s += "            DataCopyPad(gm_out[(uint64_t)i * (uint64_t)D + d0], acc_f, ep);\n";
                s += "        }\n";
                s += "        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
            }
        } else if (is_minmax) {
            // saved0 = y [S, D], saved1 = x [N, D], in = dy [S, D]
            s += "        Duplicate(best_f, 0.0f, dc_al);\n";
            s += "        Duplicate(dy_f, 0.0f, dc_al);\n";
            s += "        Duplicate(v_f, 0.0f, dc_al);\n";
            s += "        Duplicate(acc_f, 0.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            emit_load_f32("best_f", "raw_t", "gm_s0[(uint64_t)seg * (uint64_t)D + d0]", "        ");
            emit_load_f32("dy_f", "raw2_t", "gm_in[(uint64_t)seg * (uint64_t)D + d0]", "        ");
            s += "        Compare(m2, best_f, best_f, CMPMODE::EQ, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_s1[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Compare(m0, v_f, best_f, CMPMODE::EQ, dc_al);\n";
            s += "            Compare(m1, v_f, v_f, CMPMODE::EQ, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Select(tmp_f, m0, one_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            Select(tmp2_f, m1, zero_f, one_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Add(acc_f, acc_f, tmp_f, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            // Safe denominator on tail lanes [dc..dc_al): clamp min 1.0f
            s += "        Maxs(acc_f, acc_f, 1.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Div(dy_f, dy_f, acc_f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_s1[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Compare(m0, v_f, best_f, CMPMODE::EQ, dc_al);\n";
            s += "            Compare(m1, v_f, v_f, CMPMODE::EQ, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Select(tmp_f, m0, dy_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            Select(tmp2_f, m1, zero_f, dy_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, dc_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            emit_store_f32("tmp_f", "gm_out[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
        } else {
            // SegSoftmax backward: saved0 = y [N, D], in = dy [N, D]
            s += "        Duplicate(acc_f, 0.0f, dc_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_s0[(uint64_t)i * (uint64_t)D + d0]", "            ");
            emit_load_f32("tmp_f", "raw2_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Mul(tmp2_f, v_f, tmp_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Add(acc_f, acc_f, tmp2_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
            s += "        for (int64_t i = first; i < last; ++i) {\n";
            emit_load_f32("v_f", "raw_t", "gm_s0[(uint64_t)i * (uint64_t)D + d0]", "            ");
            emit_load_f32("tmp_f", "raw2_t", "gm_in[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            Sub(tmp2_f, tmp_f, acc_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Mul(tmp2_f, v_f, tmp2_f, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            emit_store_f32("tmp2_f", "gm_out[(uint64_t)i * (uint64_t)D + d0]", "            ");
            s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
            s += "        }\n";
        }
    }
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_seg_wide_launch(void* in_p, void* off_p, void* s0, void* s1, void* out_p, uint32_t S, uint32_t D, uint32_t init_bits, uint32_t bd, void* stream)\n{\n";
    s += "    jt_seg_wide_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)in_p, (GM_ADDR)off_p, (GM_ADDR)s0, (GM_ADDR)s1, (GM_ADDR)out_p, S, D, init_bits);\n}\n";
    return s;
}

std::string build_segmented_narrow_src(int dt_code, int mode, bool backward) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    const bool is_minmax = (mode == SegMax || mode == SegMin);
    const bool is_softmax = (mode == SegSoftmax);
    const bool is_summean = (mode == SegSum || mode == SegMean);

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t MAX_ELEMS = 2048;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_seg_narrow_kernel(\n";
    s += "    GM_ADDR g_in, GM_ADDR g_off, GM_ADDR g_s0, GM_ADDR g_s1, GM_ADDR g_out,\n";
    s += "    uint32_t S, uint32_t D, uint32_t init_bits)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    if (bid >= S) return;\n";
    s += "    uint32_t tc_max = MAX_ELEMS / D;\n";
    s += "    if (tc_max < 1u) tc_max = 1u;\n";
    s += "    union { uint32_t u; float f; } cvt; cvt.u = init_bits;\n";
    s += "    float init_val = cvt.f;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_off, b_f0, b_f1, b_out;\n";
    s += "    pipe.InitBuffer(b_off, 32);\n";
    s += "    pipe.InitBuffer(b_f0, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_f1, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_out, MAX_ELEMS * 4);\n";
    s += "    LocalTensor<int64_t> off_ub = b_off.Get<int64_t>();\n";
    s += "    LocalTensor<float> f0 = b_f0.Get<float>();\n";
    s += "    LocalTensor<float> f1 = b_f1.Get<float>();\n";
    s += "    LocalTensor<float> fo = b_out.Get<float>();\n";
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_r0, b_r1, b_ro;\n";
        s += "    pipe.InitBuffer(b_r0, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_r1, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_ro, MAX_ELEMS * 2);\n";
        s += std::string("    LocalTensor<") + CT + "> r0 = b_r0.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> r1 = b_r1.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> ro = b_ro.Get<" + CT + ">();\n";
    }
    s += std::string("    GlobalTensor<") + CT + "> gm_in, gm_s0, gm_s1, gm_out;\n";
    s += "    GlobalTensor<int64_t> gm_off;\n";
    s += std::string("    gm_in.SetGlobalBuffer((__gm__ ") + CT + "*)g_in);\n";
    s += "    gm_off.SetGlobalBuffer((__gm__ int64_t*)g_off);\n";
    s += std::string("    gm_s0.SetGlobalBuffer((__gm__ ") + CT + "*)g_s0);\n";
    s += std::string("    gm_s1.SetGlobalBuffer((__gm__ ") + CT + "*)g_s1);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + CT + "*)g_out);\n\n";

    auto emit_chunk_load = [&](const char *dst_f, const char *raw_b, const char *gm_expr, const char *elems_expr, const char *indent) {
        s += std::string(indent) + "{\n";
        s += std::string(indent) + "    DataCopyExtParams ep{1, (" + elems_expr + ") * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string(indent) + "    DataCopyPadExtParams<" + CT + "> pp{false, 0, 0, 0};\n";
        if (narrow) {
            s += std::string(indent) + "    DataCopyPad(" + raw_b + ", " + gm_expr + ", ep, pp);\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    Cast(" + dst_f + ", " + raw_b + ", RoundMode::CAST_NONE, " + elems_expr + ");\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        } else {
            s += std::string(indent) + "    DataCopyPad(" + dst_f + ", " + gm_expr + ", ep, pp);\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        }
        s += std::string(indent) + "}\n";
    };
    auto emit_chunk_store = [&](const char *src_f, const char *gm_expr, const char *elems_expr, const char *indent) {
        s += std::string(indent) + "{\n";
        s += std::string(indent) + "    DataCopyExtParams ep{1, (" + elems_expr + ") * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        if (narrow) {
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    Cast(ro, " + src_f + ", RoundMode::CAST_RINT, " + elems_expr + ");\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    DataCopyPad(" + gm_expr + ", ro, ep);\n";
        } else {
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    DataCopyPad(" + gm_expr + ", " + src_f + ", ep);\n";
        }
        s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        s += std::string(indent) + "}\n";
    };

    s += "    float acc[8], aux[8], aux2[8];\n";
    s += "    for (uint32_t seg = bid; seg < S; seg += blocks) {\n";
    s += "        DataCopyExtParams ep_off{1, 16u, 0, 0, 0};\n";
    s += "        DataCopyPadExtParams<int64_t> pp_off{false, 0, 0, 0};\n";
    s += "        DataCopyPad(off_ub, gm_off[seg], ep_off, pp_off);\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "        int64_t first = off_ub.GetValue(0);\n";
    s += "        int64_t last = off_ub.GetValue(1);\n";
    s += "        int64_t len = last - first;\n";

    if (!backward) {
        if (is_summean || is_minmax) {
            s += "        for (uint32_t d = 0; d < D; ++d) acc[d] = init_val;\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) {\n";
            s += "                    float v = f0.GetValue(base + d);\n";
            if (is_summean) {
                s += "                    acc[d] += v;\n";
            } else if (mode == SegMax) {
                s += "                    if (acc[d] == acc[d] && (v != v || v > acc[d])) acc[d] = v;\n";
            } else {
                s += "                    if (acc[d] == acc[d] && (v != v || v < acc[d])) acc[d] = v;\n";
            }
            s += "                }\n";
            s += "            }\n";
            s += "        }\n";
            s += "        for (uint32_t d = 0; d < D; ++d) {\n";
            if (mode == SegMean) {
                s += "            float outv = (len > 0) ? (acc[d] / (float)(int32_t)len) : 0.0f;\n";
                s += "            fo.SetValue(d, outv);\n";
            } else {
                s += "            fo.SetValue(d, acc[d]);\n";
            }
            s += "        }\n";
            emit_chunk_store("fo", "gm_out[(uint64_t)seg * (uint64_t)D]", "D", "        ");
        } else {
            // SegSoftmax forward: Pass 1 max, Pass 2 vector Exp + sum, Pass 3 vector Exp / sum
            s += "        if (len <= 0) continue;\n";
            s += "        for (uint32_t d = 0; d < D; ++d) { acc[d] = init_val; aux[d] = 0.0f; }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) {\n";
            s += "                    float v = f0.GetValue(base + d);\n";
            s += "                    if (acc[d] == acc[d] && (v != v || v > acc[d])) acc[d] = v;\n";
            s += "                }\n";
            s += "            }\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d)\n";
            s += "                    f1.SetValue(base + d, f0.GetValue(base + d) - acc[d]);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Exp(f1, f1, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) aux[d] += f1.GetValue(base + d);\n";
            s += "            }\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d)\n";
            s += "                    f1.SetValue(base + d, f0.GetValue(base + d) - acc[d]);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Exp(f1, f1, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d)\n";
            s += "                    fo.SetValue(base + d, f1.GetValue(base + d) / aux[d]);\n";
            s += "            }\n";
            emit_chunk_store("fo", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "        }\n";
        }
    } else {
        // BACKWARD (Narrow)
        s += "        if (len <= 0) continue;\n";
        if (is_summean) {
            emit_chunk_load("f0", "r0", "gm_in[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            s += "        for (uint32_t d = 0; d < D; ++d) {\n";
            if (mode == SegMean)
                s += "            acc[d] = f0.GetValue(d) / (float)(int32_t)len;\n";
            else
                s += "            acc[d] = f0.GetValue(d);\n";
            s += "        }\n";
            s += "        uint32_t fill_cnt = (len < (int64_t)tc_max) ? (uint32_t)len : tc_max;\n";
            s += "        for (uint32_t j = 0; j < fill_cnt; ++j) {\n";
            s += "            uint32_t base = j * D;\n";
            s += "            for (uint32_t d = 0; d < D; ++d) fo.SetValue(base + d, acc[d]);\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_store("fo", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "        }\n";
        } else if (is_minmax) {
            emit_chunk_load("f0", "r0", "gm_s0[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            emit_chunk_load("f1", "r1", "gm_in[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            s += "        for (uint32_t d = 0; d < D; ++d) {\n";
            s += "            acc[d] = f0.GetValue(d); // best\n";
            s += "            aux[d] = f1.GetValue(d); // dy\n";
            s += "            aux2[d] = 0.0f;          // count\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_s1[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) {\n";
            s += "                    float v = f0.GetValue(base + d);\n";
            s += "                    float b = acc[d];\n";
            s += "                    if (v == b || (v != v && b != b)) aux2[d] += 1.0f;\n";
            s += "                }\n";
            s += "            }\n";
            s += "        }\n";
            s += "        for (uint32_t d = 0; d < D; ++d) aux[d] = (aux2[d] > 0.0f) ? (aux[d] / aux2[d]) : 0.0f;\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_s1[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) {\n";
            s += "                    float v = f0.GetValue(base + d);\n";
            s += "                    float b = acc[d];\n";
            s += "                    fo.SetValue(base + d, (v == b || (v != v && b != b)) ? aux[d] : 0.0f);\n";
            s += "                }\n";
            s += "            }\n";
            emit_chunk_store("fo", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "        }\n";
        } else {
            // SegSoftmax backward
            s += "        for (uint32_t d = 0; d < D; ++d) acc[d] = 0.0f;\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_s0[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            emit_chunk_load("f1", "r1", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d)\n";
            s += "                    acc[d] += f0.GetValue(base + d) * f1.GetValue(base + d);\n";
            s += "            }\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tc_max) {\n";
            s += "            uint32_t cnt = (uint32_t)((last - i0) < (int64_t)tc_max ? (last - i0) : (int64_t)tc_max);\n";
            s += "            uint32_t elems = cnt * D;\n";
            emit_chunk_load("f0", "r0", "gm_s0[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            emit_chunk_load("f1", "r1", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
            s += "                uint32_t base = j * D;\n";
            s += "                for (uint32_t d = 0; d < D; ++d) {\n";
            s += "                    float yv = f0.GetValue(base + d);\n";
            s += "                    float dyv = f1.GetValue(base + d);\n";
            s += "                    fo.SetValue(base + d, yv * (dyv - acc[d]));\n";
            s += "                }\n";
            s += "            }\n";
            emit_chunk_store("fo", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "        }\n";
        }
    }
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_seg_narrow_launch(void* in_p, void* off_p, void* s0, void* s1, void* out_p, uint32_t S, uint32_t D, uint32_t init_bits, uint32_t bd, void* stream)\n{\n";
    s += "    jt_seg_narrow_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)in_p, (GM_ADDR)off_p, (GM_ADDR)s0, (GM_ADDR)s1, (GM_ADDR)out_p, S, D, init_bits);\n}\n";
    return s;
}


// =========================================================================
// Regime 2: Batched-Token Burst DMA SIMD (8 <= D <= 512 && D % 8 == 0)
//   Packs up to tb_max = 8192 / D consecutive tokens per DataCopyPad burst.
//   When len <= tb_max, multi-pass modes (SegSoftmax fwd/bwd, SegMax/Min bwd)
//   keep the entire segment resident in UB SRAM (1 HBM read + 1 HBM write).
// =========================================================================
std::string build_segmented_batched_src(int dt_code, int mode, bool backward) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    const bool is_minmax = (mode == SegMax || mode == SegMin);
    const bool is_softmax = (mode == SegSoftmax);
    const bool is_summean = (mode == SegSum || mode == SegMean);
    const bool need_buf2 = (backward && is_softmax);
    const bool need_burst_out = backward || is_softmax;

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t MAX_ELEMS = 8192;\n";
    s += "constexpr uint32_t MAX_D = 512;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_seg_batched_kernel(\n";
    s += "    GM_ADDR g_in, GM_ADDR g_off, GM_ADDR g_s0, GM_ADDR g_s1, GM_ADDR g_out,\n";
    s += "    uint32_t S, uint32_t D, uint32_t init_bits)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    if (bid >= S) return;\n";
    s += "    uint32_t tb_max = MAX_ELEMS / D;\n";
    s += "    if (tb_max < 1u) tb_max = 1u;\n";
    s += "    uint32_t d_al = (D + 63u) & ~63u;\n";
    s += "    union { uint32_t u; float f; } cvt; cvt.u = init_bits;\n";
    s += "    float init_val = cvt.f;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_off, b_buf, b_acc, b_t, b_t2;\n";
    s += "    pipe.InitBuffer(b_off, 32u);\n";
    s += "    pipe.InitBuffer(b_buf, (MAX_ELEMS + 64u) * 4u);\n";
    s += "    pipe.InitBuffer(b_acc, MAX_D * 4u);\n";
    s += "    pipe.InitBuffer(b_t, MAX_D * 4u);\n";
    s += "    pipe.InitBuffer(b_t2, MAX_D * 4u);\n";
    s += "    LocalTensor<int64_t> off_ub = b_off.Get<int64_t>();\n";
    s += "    LocalTensor<float> buf_f = b_buf.Get<float>();\n";
    s += "    LocalTensor<float> acc_f = b_acc.Get<float>();\n";
    s += "    LocalTensor<float> tmp_f = b_t.Get<float>();\n";
    s += "    LocalTensor<float> tmp2_f = b_t2.Get<float>();\n";
    if (need_buf2) {
        s += "    TBuf<QuePosition::VECCALC> b_buf2;\n";
        s += "    pipe.InitBuffer(b_buf2, (MAX_ELEMS + 64u) * 4u);\n";
        s += "    LocalTensor<float> buf2_f = b_buf2.Get<float>();\n";
    }
    if ((!backward && (is_minmax || is_softmax)) || (backward && is_minmax)) {
        s += "    TBuf<QuePosition::VECCALC> b_m0, b_m1, b_m2;\n";
        s += "    pipe.InitBuffer(b_m0, 128u);\n";
        s += "    pipe.InitBuffer(b_m1, 128u);\n";
        s += "    pipe.InitBuffer(b_m2, 128u);\n";
        s += "    LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>();\n";
        s += "    LocalTensor<uint8_t> m1 = b_m1.Get<uint8_t>();\n";
        s += "    LocalTensor<uint8_t> m2 = b_m2.Get<uint8_t>();\n";
    }
    if (!backward && is_softmax) {
        s += "    TBuf<QuePosition::VECCALC> b_sum;\n";
        s += "    pipe.InitBuffer(b_sum, MAX_D * 4u);\n";
        s += "    LocalTensor<float> sum_f = b_sum.Get<float>();\n";
    }
    if (backward && is_minmax) {
        s += "    TBuf<QuePosition::VECCALC> b_best, b_dy, b_one, b_zero;\n";
        s += "    pipe.InitBuffer(b_best, MAX_D * 4u);\n";
        s += "    pipe.InitBuffer(b_dy, MAX_D * 4u);\n";
        s += "    pipe.InitBuffer(b_one, MAX_D * 4u);\n";
        s += "    pipe.InitBuffer(b_zero, MAX_D * 4u);\n";
        s += "    LocalTensor<float> best_f = b_best.Get<float>();\n";
        s += "    LocalTensor<float> dy_f = b_dy.Get<float>();\n";
        s += "    LocalTensor<float> one_f = b_one.Get<float>();\n";
        s += "    LocalTensor<float> zero_f = b_zero.Get<float>();\n";
        s += "    Duplicate(one_f, 1.0f, MAX_D);\n";
        s += "    Duplicate(zero_f, 0.0f, MAX_D);\n";
    }
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_raw, b_oraw;\n";
        s += "    pipe.InitBuffer(b_raw, MAX_ELEMS * 2u);\n";
        s += std::string("    pipe.InitBuffer(b_oraw, ") + (need_burst_out ? "MAX_ELEMS" : "MAX_D") + " * 2u);\n";
        s += std::string("    LocalTensor<") + CT + "> raw_t = b_raw.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> out_raw = b_oraw.Get<" + CT + ">();\n";
        if (need_buf2) {
            s += "    TBuf<QuePosition::VECCALC> b_raw2;\n";
            s += "    pipe.InitBuffer(b_raw2, MAX_ELEMS * 2u);\n";
            s += std::string("    LocalTensor<") + CT + "> raw2_t = b_raw2.Get<" + CT + ">();\n";
        }
    }

    s += std::string("    GlobalTensor<") + CT + "> gm_in, gm_s0, gm_s1, gm_out;\n";
    s += "    GlobalTensor<int64_t> gm_off;\n";
    s += std::string("    gm_in.SetGlobalBuffer((__gm__ ") + CT + "*)g_in);\n";
    s += "    gm_off.SetGlobalBuffer((__gm__ int64_t*)g_off);\n";
    s += std::string("    gm_s0.SetGlobalBuffer((__gm__ ") + CT + "*)g_s0);\n";
    s += std::string("    gm_s1.SetGlobalBuffer((__gm__ ") + CT + "*)g_s1);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + CT + "*)g_out);\n\n";

    auto emit_burst_load = [&](const char *dst_f, const char *raw_b, const char *gm_expr,
                               const char *elems_expr, const char *indent) {
        s += std::string(indent) + "{\n";
        s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        s += std::string(indent) + "    DataCopyExtParams ep_l{1, (uint32_t)(" + elems_expr + ") * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string(indent) + "    DataCopyPadExtParams<" + CT + "> pp_l{false, 0, 0, 0};\n";
        if (narrow) {
            s += std::string(indent) + "    DataCopyPad(" + raw_b + ", " + gm_expr + ", ep_l, pp_l);\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    Cast(" + dst_f + ", " + raw_b + ", RoundMode::CAST_NONE, " + elems_expr + ");\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_V>();\n";
        } else {
            s += std::string(indent) + "    DataCopyPad(" + dst_f + ", " + gm_expr + ", ep_l, pp_l);\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        }
        s += std::string(indent) + "}\n";
    };

    auto emit_burst_store = [&](const char *src_f, const char *gm_expr,
                                const char *elems_expr, const char *indent) {
        s += std::string(indent) + "{\n";
        s += std::string(indent) + "    DataCopyExtParams ep_s{1, (uint32_t)(" + elems_expr + ") * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        if (narrow) {
            s += std::string(indent) + "    Cast(out_raw, " + src_f + ", RoundMode::CAST_RINT, " + elems_expr + ");\n";
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    DataCopyPad(" + gm_expr + ", out_raw, ep_s);\n";
        } else {
            s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
            s += std::string(indent) + "    DataCopyPad(" + gm_expr + ", " + src_f + ", ep_s);\n";
        }
        s += std::string(indent) + "    PipeBarrier<PIPE_ALL>();\n";
        s += std::string(indent) + "}\n";
    };

    auto emit_nan_minmax_row = [&](const char *cmp_fn, const char *v_expr, const char *indent) {
        s += std::string(indent) + cmp_fn + "(tmp_f, acc_f, " + v_expr + ", d_al);\n";
        s += std::string(indent) + "Compare(m0, acc_f, acc_f, CMPMODE::EQ, d_al);\n";
        s += std::string(indent) + "Compare(m1, " + v_expr + ", " + v_expr + ", CMPMODE::EQ, d_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
        s += std::string(indent) + "Select(tmp2_f, m0, tmp_f, acc_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
        s += std::string(indent) + "Select(tmp_f, m1, tmp2_f, " + v_expr + ", SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
        s += std::string(indent) + "DataCopy(acc_f, tmp_f, d_al);\n";
        s += std::string(indent) + "PipeBarrier<PIPE_V>();\n";
    };

    s += "    DataCopyExtParams ep_off{1, 16u, 0, 0, 0};\n";
    s += "    DataCopyPadExtParams<int64_t> pp_off{false, 0, 0, 0};\n\n";
    s += "    for (uint32_t seg = bid; seg < S; seg += blocks) {\n";
    s += "        DataCopyPad(off_ub, gm_off[(uint64_t)seg], ep_off, pp_off);\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "        int64_t first = off_ub.GetValue(0);\n";
    s += "        int64_t last  = off_ub.GetValue(1);\n";
    s += "        int64_t len   = last - first;\n\n";

    if (!backward) {
        if (is_summean) {
            s += "        if (len <= 0) {\n";
            s += "            Duplicate(acc_f, init_val, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            emit_burst_store("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D]", "D", "            ");
            s += "            continue;\n";
            s += "        }\n";
            s += "        Duplicate(acc_f, 0.0f, d_al);\n";
            s += "        PipeBarrier<PIPE_ALL>();\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "            uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "            uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                Add(acc_f, acc_f, buf_f[j * D], D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            s += "        }\n";
            if (mode == SegMean) {
                s += "        float inv_len = 1.0f / (float)(int32_t)len;\n";
                s += "        Muls(acc_f, acc_f, inv_len, D);\n";
                s += "        PipeBarrier<PIPE_V>();\n";
            }
            emit_burst_store("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D]", "D", "        ");
        } else if (is_minmax) {
            const char *cmp_fn = (mode == SegMax) ? "Max" : "Min";
            s += "        Duplicate(acc_f, init_val, d_al);\n";
            s += "        PipeBarrier<PIPE_ALL>();\n";
            s += "        if (len <= 0) {\n";
            emit_burst_store("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D]", "D", "            ");
            s += "            continue;\n";
            s += "        }\n";
            s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "            uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "            uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            emit_nan_minmax_row(cmp_fn, "buf_f[j * D]", "                ");
            s += "            }\n";
            s += "        }\n";
            emit_burst_store("acc_f", "gm_out[(uint64_t)seg * (uint64_t)D]", "D", "        ");
        } else {
            // SegSoftmax forward
            s += "        if (len <= 0) { PipeBarrier<PIPE_ALL>(); continue; }\n";
            s += "        Duplicate(acc_f, init_val, d_al);\n";
            s += "        Duplicate(sum_f, 0.0f, d_al);\n";
            s += "        PipeBarrier<PIPE_ALL>();\n";
            s += "        if (len <= (int64_t)tb_max) {\n";
            s += "            uint32_t tb = (uint32_t)len;\n";
            s += "            uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            emit_nan_minmax_row("Max", "buf_f[j * D]", "                ");
            s += "            }\n";
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Sub(buf_f[off], buf_f[off], acc_f, D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Exp(buf_f[off], buf_f[off], D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Add(sum_f, sum_f, buf_f[off], D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            s += "            Duplicate(tmp2_f, 1.0f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Div(sum_f, tmp2_f, sum_f, D);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Mul(buf_f[off], buf_f[off], sum_f, D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            emit_burst_store("buf_f", "gm_out[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "        } else {\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            emit_nan_minmax_row("Max", "buf_f[j * D]", "                    ");
            s += "                }\n";
            s += "            }\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    Sub(tmp_f, buf_f[j * D], acc_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Exp(tmp_f, tmp_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Add(sum_f, sum_f, tmp_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            s += "            }\n";
            s += "            Duplicate(tmp2_f, 1.0f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Div(sum_f, tmp2_f, sum_f, D);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    uint32_t off = j * D;\n";
            s += "                    Sub(buf_f[off], buf_f[off], acc_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Exp(buf_f[off], buf_f[off], D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Mul(buf_f[off], buf_f[off], sum_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            emit_burst_store("buf_f", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "            }\n";
            s += "        }\n";
        }
    } else {
        // BACKWARD
        s += "        if (len <= 0) { PipeBarrier<PIPE_ALL>(); continue; }\n";
        if (is_summean) {
            emit_burst_load("acc_f", "raw_t", "gm_in[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            if (mode == SegMean) {
                s += "        float inv_len = 1.0f / (float)(int32_t)len;\n";
                s += "        Muls(acc_f, acc_f, inv_len, D);\n";
                s += "        PipeBarrier<PIPE_V>();\n";
            }
            s += "        uint32_t fill_tb = (uint32_t)(len < (int64_t)tb_max ? len : (int64_t)tb_max);\n";
            s += "        for (uint32_t j = 0; j < fill_tb; ++j) {\n";
            s += "            DataCopy(buf_f[j * D], acc_f, D);\n";
            s += "        }\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            if (narrow) {
                s += "        Cast(out_raw, buf_f, RoundMode::CAST_RINT, fill_tb * D);\n";
                s += "        PipeBarrier<PIPE_ALL>();\n";
                s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)fill_tb) {\n";
                s += "            uint32_t tb = (uint32_t)((last - i0) < (int64_t)fill_tb ? (last - i0) : (int64_t)fill_tb);\n";
                s += "            DataCopyExtParams ep_s{1, tb * D * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
                s += "            DataCopyPad(gm_out[(uint64_t)i0 * (uint64_t)D], out_raw, ep_s);\n";
                s += "        }\n";
                s += "        PipeBarrier<PIPE_ALL>();\n";
            } else {
                s += "        PipeBarrier<PIPE_ALL>();\n";
                s += "        for (int64_t i0 = first; i0 < last; i0 += (int64_t)fill_tb) {\n";
                s += "            uint32_t tb = (uint32_t)((last - i0) < (int64_t)fill_tb ? (last - i0) : (int64_t)fill_tb);\n";
                s += "            DataCopyExtParams ep_s{1, tb * D * 4u, 0, 0, 0};\n";
                s += "            DataCopyPad(gm_out[(uint64_t)i0 * (uint64_t)D], buf_f, ep_s);\n";
                s += "        }\n";
                s += "        PipeBarrier<PIPE_ALL>();\n";
            }
        } else if (is_minmax) {
            s += "        Duplicate(best_f, 0.0f, d_al);\n";
            s += "        Duplicate(dy_f, 0.0f, d_al);\n";
            s += "        Duplicate(acc_f, 0.0f, d_al);\n";
            s += "        PipeBarrier<PIPE_ALL>();\n";
            emit_burst_load("best_f", "raw_t", "gm_s0[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            emit_burst_load("dy_f", "raw_t", "gm_in[(uint64_t)seg * (uint64_t)D]", "D", "        ");
            s += "        Compare(m2, best_f, best_f, CMPMODE::EQ, d_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        if (len <= (int64_t)tb_max) {\n";
            s += "            uint32_t tb = (uint32_t)len;\n";
            s += "            uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s1[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Compare(m0, buf_f[off], best_f, CMPMODE::EQ, d_al);\n";
            s += "                Compare(m1, buf_f[off], buf_f[off], CMPMODE::EQ, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Select(tmp_f, m0, one_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                Select(tmp2_f, m1, zero_f, one_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Add(acc_f, acc_f, tmp_f, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            s += "            Maxs(acc_f, acc_f, 1.0f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Div(dy_f, dy_f, acc_f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Compare(m0, buf_f[off], best_f, CMPMODE::EQ, d_al);\n";
            s += "                Compare(m1, buf_f[off], buf_f[off], CMPMODE::EQ, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Select(tmp_f, m0, dy_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                Select(tmp2_f, m1, zero_f, dy_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                DataCopy(buf_f[off], tmp_f, D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            emit_burst_store("buf_f", "gm_out[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "        } else {\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s1[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    uint32_t off = j * D;\n";
            s += "                    Compare(m0, buf_f[off], best_f, CMPMODE::EQ, d_al);\n";
            s += "                    Compare(m1, buf_f[off], buf_f[off], CMPMODE::EQ, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Select(tmp_f, m0, one_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    Select(tmp2_f, m1, zero_f, one_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Add(acc_f, acc_f, tmp_f, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            s += "            }\n";
            s += "            Maxs(acc_f, acc_f, 1.0f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            Div(dy_f, dy_f, acc_f, d_al);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s1[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    uint32_t off = j * D;\n";
            s += "                    Compare(m0, buf_f[off], best_f, CMPMODE::EQ, d_al);\n";
            s += "                    Compare(m1, buf_f[off], buf_f[off], CMPMODE::EQ, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Select(tmp_f, m0, dy_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    Select(tmp2_f, m1, zero_f, dy_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Select(tmp_f, m2, tmp_f, tmp2_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, d_al);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    DataCopy(buf_f[off], tmp_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            emit_burst_store("buf_f", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "            }\n";
            s += "        }\n";
        } else {
            // SegSoftmax backward: s0 = y [N, D], in = dy [N, D]
            s += "        Duplicate(acc_f, 0.0f, d_al);\n";
            s += "        PipeBarrier<PIPE_ALL>();\n";
            s += "        if (len <= (int64_t)tb_max) {\n";
            s += "            uint32_t tb = (uint32_t)len;\n";
            s += "            uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s0[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            emit_burst_load("buf2_f", "raw2_t", "gm_in[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Mul(tmp_f, buf_f[off], buf2_f[off], D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Add(acc_f, acc_f, tmp_f, D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            s += "            for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                uint32_t off = j * D;\n";
            s += "                Sub(buf2_f[off], buf2_f[off], acc_f, D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "                Mul(buf2_f[off], buf_f[off], buf2_f[off], D);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
            s += "            }\n";
            emit_burst_store("buf2_f", "gm_out[(uint64_t)first * (uint64_t)D]", "elems", "            ");
            s += "        } else {\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s0[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            emit_burst_load("buf2_f", "raw2_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    uint32_t off = j * D;\n";
            s += "                    Mul(tmp_f, buf_f[off], buf2_f[off], D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Add(acc_f, acc_f, tmp_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            s += "            }\n";
            s += "            for (int64_t i0 = first; i0 < last; i0 += (int64_t)tb_max) {\n";
            s += "                uint32_t tb = (uint32_t)((last - i0) < (int64_t)tb_max ? (last - i0) : (int64_t)tb_max);\n";
            s += "                uint32_t elems = tb * D;\n";
            emit_burst_load("buf_f", "raw_t", "gm_s0[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            emit_burst_load("buf2_f", "raw2_t", "gm_in[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "                for (uint32_t j = 0; j < tb; ++j) {\n";
            s += "                    uint32_t off = j * D;\n";
            s += "                    Sub(buf2_f[off], buf2_f[off], acc_f, D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                    Mul(buf2_f[off], buf_f[off], buf2_f[off], D);\n";
            s += "                    PipeBarrier<PIPE_V>();\n";
            s += "                }\n";
            emit_burst_store("buf2_f", "gm_out[(uint64_t)i0 * (uint64_t)D]", "elems", "                ");
            s += "            }\n";
            s += "        }\n";
        }
    }
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_seg_batched_launch(void* in_p, void* off_p, void* s0, void* s1, void* out_p, uint32_t S, uint32_t D, uint32_t init_bits, uint32_t bd, void* stream)\n{\n";
    s += "    jt_seg_batched_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)in_p, (GM_ADDR)off_p, (GM_ADDR)s0, (GM_ADDR)s1, (GM_ADDR)out_p, S, D, init_bits);\n}\n";
    return s;
}

int choose_seg_regime(int64_t width) {
    if (width < 8) return 0; // narrow scalar
    if (width <= 512 && (width % 8) == 0) return 2; // batched-token burst DMA
    return 1; // wide tiled SIMD
}

SegLaunchFn get_seg_kernel(int regime, int dt_code, int mode, bool backward) {
    // 3 * 3 * 5 * 2 = 90 slots (0=narrow, 1=wide, 2=batched)
    static SegLaunchFn cache[90] = {};
    static bool tried[90] = {};
    const int key = ((regime * 3 + dt_code) * 5 + mode) * 2 + (backward ? 1 : 0);
    if (!tried[key]) {
        tried[key] = true;
        static const char *rnames[3] = {"narrow_", "wide_", "batched_"};
        static const char *syms[3] = {
            "jt_seg_narrow_launch", "jt_seg_wide_launch", "jt_seg_batched_launch"};
        static const char *dnames[3] = {"f32", "f16", "bf16"};
        static const char *mnames[5] = {"sum", "mean", "max", "min", "softmax"};
        std::string tag = std::string("acl_seg_") + rnames[regime]
            + dnames[dt_code] + "_" + mnames[mode] + (backward ? "_bwd" : "_fwd");
        std::string code = (regime == 0) ? build_segmented_narrow_src(dt_code, mode, backward)
            : (regime == 1) ? build_segmented_wide_src(dt_code, mode, backward)
                            : build_segmented_batched_src(dt_code, mode, backward);
        cache[key] = reinterpret_cast<SegLaunchFn>(
            acl_compile_ascendc_kernel(tag, code, syms[regime]));
    }
    return cache[key];
}

} // namespace

std::string acl_segmented_unsupported_reason(Op *base) {
    auto *op = static_cast<SegmentedOp *>(base);
    if (!op || !op->input || !op->offsets || !op->result)
        return "null segmented operand";
    const NanoString dt = op->input->dtype();
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
        return "bfloat16 segmented unsupported on this Ascend SoC";
    const int dt_code = dtype_code_of(dt);
    if (dt_code < 0)
        return "segmented ACL requires fp32/fp16/bf16, got " + std::string(dt.to_cstring());
    if (op->offsets->dtype() != ns_int32 && op->offsets->dtype() != ns_int64)
        return "segmented offsets must be int32 or int64";
    if (op->mode < SegSum || op->mode > SegSoftmax)
        return "invalid segmented mode";
    if (!syms().copy_ws || !syms().copy)
        return "aclnnInplaceCopy unavailable";

    const int64_t segments = op->offsets->shape[0] - 1;
    int64_t width = 1;
    for (size_t i = 1; i < op->packed.size(); ++i) width *= op->packed[i];
    if (width == 0 || segments == 0 || (op->backward && op->packed[0] == 0))
        return {};
    if (segments > 0x7fffffffLL || width > 0x7fffffffLL)
        return "segmented dimensions exceed uint32 kernel limit";
    const int regime = choose_seg_regime(width);
    if (!get_seg_kernel(regime, dt_code, op->mode, op->backward))
        return "AscendC segmented kernel unavailable";
    return {};
}

void exec_acl_segmented(Op *base) {
    auto *op = static_cast<SegmentedOp *>(base);
    std::string reason = acl_segmented_unsupported_reason(base);
    USER_CHECK(reason.empty()) << "Unsupported ACL segmented: " << reason;
    if (!op->result->mem_ptr && op->result->size > 0)
        INTERNAL_ASSERT(op->result->alloc(runtime_executor().allocator))
            << "ACL segmented output allocation failed";

    const int64_t segments = op->offsets->shape[0] - 1;
    int64_t width = 1;
    for (size_t i = 1; i < op->packed.size(); ++i) width *= op->packed[i];
    if (width == 0 || segments == 0 || (op->backward && op->packed[0] == 0))
        return;

    Allocator *alloc = runtime_executor().temp_allocator;
    ScopedDeviceScratch in_c, off_c, off64_c, s0_c, s1_c;
    void *in_ptr = op->input->num ? ensure_contiguous(op->input, in_c, alloc, "seg_in_c") : nullptr;
    void *off_raw = ensure_contiguous(op->offsets, off_c, alloc, "seg_off_c");
    void *off_ptr = off_raw;
    if (op->offsets->dtype() == ns_int32) {
        off64_c.init(alloc, static_cast<size_t>(segments + 1) * 8, "seg_off_i64");
        cast_i32_to_i64(off_raw, off64_c.ptr, segments + 1);
        off_ptr = off64_c.ptr;
    }
    void *s0_ptr = (!op->saved.empty() && op->saved[0] && op->saved[0]->num)
        ? ensure_contiguous(op->saved[0], s0_c, alloc, "seg_s0_c") : nullptr;
    void *s1_ptr = (op->saved.size() == 2 && op->saved[1] && op->saved[1]->num)
        ? ensure_contiguous(op->saved[1], s1_c, alloc, "seg_s1_c") : nullptr;
    void *out_ptr = op->result->num ? op->result->mem_ptr : nullptr;
    // Empty packed forward (N == 0, S > 0): pass out_ptr as dummy non-null GM_ADDR for in_ptr
    if (!in_ptr) in_ptr = out_ptr ? out_ptr : off_ptr;
    if (!s0_ptr) s0_ptr = in_ptr;
    if (!s1_ptr) s1_ptr = in_ptr;
    if (!out_ptr) return;

    float init_f = 0.0f;
    if (op->mode == SegMax || op->mode == SegSoftmax)
        init_f = -std::numeric_limits<float>::infinity();
    else if (op->mode == SegMin)
        init_f = std::numeric_limits<float>::infinity();
    uint32_t init_bits = 0;
    std::memcpy(&init_bits, &init_f, sizeof(init_bits));

    const int dt_code = dtype_code_of(op->input->dtype());
    const int regime = choose_seg_regime(width);
    auto launcher = get_seg_kernel(regime, dt_code, op->mode, op->backward);
    INTERNAL_ASSERT(launcher != nullptr);

    const int ncores = std::max(1, acl_ascendc_vector_cores());
    const uint64_t work_units = (regime == 1)
        ? static_cast<uint64_t>(segments) * static_cast<uint64_t>((width + 1023) / 1024)
        : static_cast<uint64_t>(segments);
    const uint32_t bd = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(ncores), work_units)));

    launcher(in_ptr, off_ptr, s0_ptr, s1_ptr, out_ptr,
             static_cast<uint32_t>(segments),
             static_cast<uint32_t>(width),
             init_bits, bd, aclstream);
    acl_ascendc_maybe_sync();
}

} // namespace jittor
