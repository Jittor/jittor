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
#include "ops/scan_op.h"
#include "runtime/device_state.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "acl_fused_ascendc.h"
#include "aclnn/aclnn.h"
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_cumsum.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include "aclops/utils.h"
#include "aclops/scan_op_acl.h"

namespace jittor {
namespace {

using AclExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

using CumsumV2WsFn = aclnnStatus (*)(
    const aclTensor *, int64_t, bool, bool, aclTensor *,
    uint64_t *, aclOpExecutor **);
using CumprodWsFn = aclnnStatus (*)(
    const aclTensor *, const aclScalar *, const aclDataType, aclTensor *,
    uint64_t *, aclOpExecutor **);
using CummaxMinWsFn = aclnnStatus (*)(
    const aclTensor *, int64_t, aclTensor *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using FlipWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using SliceV2WsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, const aclIntArray *,
    const aclIntArray *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ConstantPadNdWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, const aclScalar *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using InplaceCopyWsFn = aclnnStatus (*)(
    aclTensor *, const aclTensor *, uint64_t *, aclOpExecutor **);

struct ScanAclSymbols {
    CumsumV2WsFn cumsum_v2_ws = nullptr;
    AclExecFn cumsum_v2 = nullptr;
    CumprodWsFn cumprod_ws = nullptr;
    AclExecFn cumprod = nullptr;
    CummaxMinWsFn cummax_ws = nullptr;
    AclExecFn cummax = nullptr;
    CummaxMinWsFn cummin_ws = nullptr;
    AclExecFn cummin = nullptr;
    FlipWsFn flip_ws = nullptr;
    AclExecFn flip = nullptr;
    SliceV2WsFn slice_v2_ws = nullptr;
    AclExecFn slice_v2 = nullptr;
    ConstantPadNdWsFn pad_nd_ws = nullptr;
    AclExecFn pad_nd = nullptr;
    InplaceCopyWsFn copy_ws = nullptr;
    AclExecFn copy = nullptr;

    ScanAclSymbols() {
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
        cumsum_v2_ws = reinterpret_cast<CumsumV2WsFn>(load("aclnnCumsumV2GetWorkspaceSize"));
        cumsum_v2    = reinterpret_cast<AclExecFn>(load("aclnnCumsumV2"));
        cumprod_ws   = reinterpret_cast<CumprodWsFn>(load("aclnnCumprodGetWorkspaceSize"));
        cumprod      = reinterpret_cast<AclExecFn>(load("aclnnCumprod"));
        cummax_ws    = reinterpret_cast<CummaxMinWsFn>(load("aclnnCummaxGetWorkspaceSize"));
        cummax       = reinterpret_cast<AclExecFn>(load("aclnnCummax"));
        cummin_ws    = reinterpret_cast<CummaxMinWsFn>(load("aclnnCumminGetWorkspaceSize"));
        cummin       = reinterpret_cast<AclExecFn>(load("aclnnCummin"));
        flip_ws      = reinterpret_cast<FlipWsFn>(load("aclnnFlipGetWorkspaceSize"));
        flip         = reinterpret_cast<AclExecFn>(load("aclnnFlip"));
        slice_v2_ws  = reinterpret_cast<SliceV2WsFn>(load("aclnnSliceV2GetWorkspaceSize"));
        slice_v2     = reinterpret_cast<AclExecFn>(load("aclnnSliceV2"));
        pad_nd_ws    = reinterpret_cast<ConstantPadNdWsFn>(load("aclnnConstantPadNdGetWorkspaceSize"));
        pad_nd       = reinterpret_cast<AclExecFn>(load("aclnnConstantPadNd"));
        copy_ws      = reinterpret_cast<InplaceCopyWsFn>(load("aclnnInplaceCopyGetWorkspaceSize"));
        copy         = reinterpret_cast<AclExecFn>(load("aclnnInplaceCopy"));
    }
};

const ScanAclSymbols &syms() {
    static ScanAclSymbols s;
    return s;
}

struct TensorGuard {
    aclTensor *t = nullptr;
    explicit TensorGuard(aclTensor *ptr = nullptr) : t(ptr) {}
    ~TensorGuard() { if (t) aclDestroyTensor(t); }
    TensorGuard(const TensorGuard &) = delete;
    TensorGuard &operator=(const TensorGuard &) = delete;
};

struct ScalarGuard {
    aclScalar *s = nullptr;
    explicit ScalarGuard(aclScalar *p = nullptr) : s(p) {}
    ~ScalarGuard() { if (s) aclDestroyScalar(s); }
    ScalarGuard(const ScalarGuard &) = delete;
    ScalarGuard &operator=(const ScalarGuard &) = delete;
};

struct IntArrayGuard {
    aclIntArray *a = nullptr;
    explicit IntArrayGuard(aclIntArray *p = nullptr) : a(p) {}
    ~IntArrayGuard() { if (a) aclDestroyIntArray(a); }
    IntArrayGuard(const IntArrayGuard &) = delete;
    IntArrayGuard &operator=(const IntArrayGuard &) = delete;
};

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        uint32_t m = mant | 0x800000u;
        int shift = 14 - new_exp;
        uint32_t half = (1u << (shift - 1)) - 1u + ((m >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((m + half) >> shift));
    }
    uint32_t round_bias = 0xfffu + ((mant >> 13) & 1u);
    uint32_t rounded = mant + round_bias;
    if (rounded & 0x800000u) {
        rounded = 0;
        ++new_exp;
        if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded >> 13));
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + rounding) >> 16);
}

aclScalar *make_scan_identity(aclDataType dt, int kind) {
    if (dt == ACL_FLOAT) {
        float v = 0.0f;
        if (kind == ScanOp::Mul) v = 1.0f;
        else if (kind == ScanOp::Max) v = -std::numeric_limits<float>::infinity();
        else if (kind == ScanOp::Min) v = std::numeric_limits<float>::infinity();
        return aclCreateScalar(&v, ACL_FLOAT);
    }
    if (dt == ACL_FLOAT16) {
        float fv = 0.0f;
        if (kind == ScanOp::Mul) fv = 1.0f;
        else if (kind == ScanOp::Max) fv = -std::numeric_limits<float>::infinity();
        else if (kind == ScanOp::Min) fv = std::numeric_limits<float>::infinity();
        uint16_t v = f32_to_f16_bits(fv);
        return aclCreateScalar(&v, ACL_FLOAT16);
    }
    if (dt == ACL_BF16) {
        float fv = 0.0f;
        if (kind == ScanOp::Mul) fv = 1.0f;
        else if (kind == ScanOp::Max) fv = -std::numeric_limits<float>::infinity();
        else if (kind == ScanOp::Min) fv = std::numeric_limits<float>::infinity();
        uint16_t v = f32_to_bf16_bits(fv);
        return aclCreateScalar(&v, ACL_BF16);
    }
    if (dt == ACL_INT32) {
        int32_t v = 0;
        if (kind == ScanOp::Mul) v = 1;
        else if (kind == ScanOp::Max) v = std::numeric_limits<int32_t>::lowest();
        else if (kind == ScanOp::Min) v = std::numeric_limits<int32_t>::max();
        return aclCreateScalar(&v, ACL_INT32);
    }
    if (dt == ACL_INT64) {
        int64_t v = 0;
        if (kind == ScanOp::Mul) v = 1;
        else if (kind == ScanOp::Max) v = std::numeric_limits<int64_t>::lowest();
        else if (kind == ScanOp::Min) v = std::numeric_limits<int64_t>::max();
        return aclCreateScalar(&v, ACL_INT64);
    }
    LOGf << "scan(acl): unsupported identity aclDataType " << static_cast<int>(dt);
    return nullptr;
}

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
    INTERNAL_ASSERT(t != nullptr) << "scan(acl): aclCreateTensor failed";
    return t;
}

void exec_aclnn(aclnnStatus ws_ret, uint64_t ws_size, aclOpExecutor *exec,
                AclExecFn launcher, const char *ctx) {
    USER_CHECK(ws_ret == ACL_SUCCESS)
        << "scan(acl): " << ctx << " GetWorkspaceSize failed: "
        << acl_error_to_string(ws_ret);
    void *ws = ws_size > 0 ? mallocWorkSpace(ws_size) : nullptr;
    aclnnStatus run_ret = launcher(ws, ws_size, exec, aclstream);
    USER_CHECK(run_ret == ACL_SUCCESS)
        << "scan(acl): " << ctx << " launch failed: "
        << acl_error_to_string(run_ret);
}

void maybe_sync() {
    if (runtime_device_state().sync_run) {
        auto sret = aclrtSynchronizeStream(aclstream);
        USER_CHECK(sret == ACL_SUCCESS)
            << "scan(acl): aclrtSynchronizeStream failed: "
            << acl_error_to_string(sret);
    }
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
    USER_CHECK(cret == ACL_SUCCESS) << "scan(acl): CreateAclTensor failed";
    TensorGuard src(src_raw);
    TensorGuard dst(make_contig_tensor(shape, scratch.ptr, get_dtype(v->dtype())));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(syms().copy_ws(dst.t, src.t, &ws, &exec), ws, exec, syms().copy, "InplaceCopy");
    return scratch.ptr;
}

void cast_buf(void *src_ptr, aclDataType src_dt, void *dst_ptr, aclDataType dst_dt,
              const std::vector<int64_t> &shape) {
    if (numel_of(shape) <= 0) return;
    TensorGuard src(make_contig_tensor(shape, src_ptr, src_dt));
    TensorGuard dst(make_contig_tensor(shape, dst_ptr, dst_dt));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnCastGetWorkspaceSize(src.t, dst_dt, dst.t, &ws, &exec),
               ws, exec, aclnnCast, "Cast");
}

void flip_axis(void *src_ptr, void *dst_ptr, const std::vector<int64_t> &shape,
               int64_t dim, aclDataType dt) {
    TensorGuard src(make_contig_tensor(shape, src_ptr, dt));
    TensorGuard dst(make_contig_tensor(shape, dst_ptr, dt));
    IntArrayGuard dim_a(aclCreateIntArray(&dim, 1));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(syms().flip_ws(src.t, dim_a.a, dst.t, &ws, &exec),
               ws, exec, syms().flip, "Flip");
}

// Shift forward along `dim` by +1 (exclusive prefix): dst[..., 0] = identity,
// dst[..., 1:] = src[..., :-1].
void exclusive_shift_right(void *src_ptr, void *dst_ptr, const std::vector<int64_t> &shape,
                           int64_t dim, aclDataType dt, int kind, Allocator *alloc, size_t dsize) {
    const auto &s = syms();
    const int64_t L = shape[dim];
    ScalarGuard id_s(make_scan_identity(dt, kind));
    if (L == 1) {
        std::vector<int64_t> flat{numel_of(shape)};
        TensorGuard dst(make_contig_tensor(flat, dst_ptr, dt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnInplaceFillScalarGetWorkspaceSize(dst.t, id_s.s, &ws, &exec),
                   ws, exec, aclnnInplaceFillScalar, "InplaceFillScalar");
        return;
    }
    std::vector<int64_t> sl_shape = shape;
    sl_shape[dim] = L - 1;
    ScopedDeviceScratch sl_guard;
    sl_guard.init(alloc, static_cast<size_t>(numel_of(sl_shape)) * dsize, "scan_excl_slice");
    {
        int64_t st = 0, en = L - 1, ax = dim, sp = 1;
        TensorGuard src(make_contig_tensor(shape, src_ptr, dt));
        TensorGuard sl(make_contig_tensor(sl_shape, sl_guard.ptr, dt));
        IntArrayGuard st_a(aclCreateIntArray(&st, 1));
        IntArrayGuard en_a(aclCreateIntArray(&en, 1));
        IntArrayGuard ax_a(aclCreateIntArray(&ax, 1));
        IntArrayGuard sp_a(aclCreateIntArray(&sp, 1));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.slice_v2_ws(src.t, st_a.a, en_a.a, ax_a.a, sp_a.a, sl.t, &ws, &exec),
                   ws, exec, s.slice_v2, "SliceV2(excl)");
    }
    {
        const int r = static_cast<int>(shape.size());
        std::vector<int64_t> pads(static_cast<size_t>(2 * r), 0);
        const int rev = (r - 1 - static_cast<int>(dim)) * 2;
        pads[rev] = 1;
        pads[rev + 1] = 0;
        TensorGuard sl(make_contig_tensor(sl_shape, sl_guard.ptr, dt));
        TensorGuard dst(make_contig_tensor(shape, dst_ptr, dt));
        IntArrayGuard pa(aclCreateIntArray(pads.data(), pads.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.pad_nd_ws(sl.t, pa.a, id_s.s, dst.t, &ws, &exec),
                   ws, exec, s.pad_nd, "ConstantPadNd(excl)");
    }
}

// =========================================================================
// Native Ascend C AIV Kernels for Binary Affine Scan (Mamba / SSM):
//   Forward: h[0] = a[0]*0 + b[0], h[t] = a[t] * h[t-1] + b[t]
//   Reverse: h[L-1] = b[L-1],      h[t] = a[t+1] * h[t+1] + b[t]
//
// Three specialized regimes (all with exact FP32 accumulation & in-UB FP16/BF16 cast):
//   0: Batched-Time SIMD (D % 16 == 0 && D <= 512) -> batches tc=4096/D timesteps per DMA
//   1: Wide-D SIMD (D >= 8, general D)             -> tiles D by 2048 floats across 40 AIVs
//   2: Narrow-D Contiguous-Time (1 <= D < 8)       -> batches tc=2048/D timesteps in UB
// =========================================================================
using AffineScanLaunchFn = void (*)(
    void *a_ptr, void *b_ptr, void *y_ptr,
    uint32_t outer, uint32_t length, uint32_t inner,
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

std::string build_affine_batched_src(int dt_code, bool reverse) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t MAX_ELEMS = 4096;\n";
    s += "constexpr uint32_t MAX_D = 512;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_affine_batched_kernel(\n";
    s += "    GM_ADDR ga, GM_ADDR gb, GM_ADDR gy,\n";
    s += "    uint32_t outer, uint32_t L, uint32_t D)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    if (bid >= outer) return;\n";
    s += "    uint32_t tc_max = MAX_ELEMS / D;\n";
    s += "    if (tc_max < 1u) tc_max = 1u;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_af, b_bf, b_yf, b_hf;\n";
    s += "    pipe.InitBuffer(b_af, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_bf, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_yf, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_hf, MAX_D * 4);\n";
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_ar, b_br, b_yr;\n";
        s += "    pipe.InitBuffer(b_ar, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_br, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_yr, MAX_ELEMS * 2);\n";
        s += std::string("    LocalTensor<") + CT + "> a_raw = b_ar.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> b_raw = b_br.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> y_raw = b_yr.Get<" + CT + ">();\n";
    }
    s += "    LocalTensor<float> a_f = b_af.Get<float>();\n";
    s += "    LocalTensor<float> b_f = b_bf.Get<float>();\n";
    s += "    LocalTensor<float> y_f = b_yf.Get<float>();\n";
    s += "    LocalTensor<float> h_f = b_hf.Get<float>();\n";
    s += std::string("    GlobalTensor<") + CT + "> gm_a, gm_b, gm_y;\n";
    s += std::string("    gm_a.SetGlobalBuffer((__gm__ ") + CT + "*)ga);\n";
    s += std::string("    gm_b.SetGlobalBuffer((__gm__ ") + CT + "*)gb);\n";
    s += std::string("    gm_y.SetGlobalBuffer((__gm__ ") + CT + "*)gy);\n\n";
    s += "    for (uint32_t row = bid; row < outer; row += blocks) {\n";
    s += "        uint64_t row_base = (uint64_t)row * (uint64_t)L * (uint64_t)D;\n";
    s += "        Duplicate(h_f, 0.0f, D);\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    if (!reverse) {
        s += "        for (uint32_t t0 = 0; t0 < L; t0 += tc_max) {\n";
        s += "            uint32_t cnt = (L - t0) < tc_max ? (L - t0) : tc_max;\n";
        s += "            uint32_t elems = cnt * D;\n";
        s += "            uint64_t g_off = row_base + (uint64_t)t0 * (uint64_t)D;\n";
        s += "            DataCopyExtParams ep{1, elems * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string("            DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";
        if (narrow) {
            s += "            DataCopyPad(a_raw, gm_a[g_off], ep, pp);\n";
            s += "            DataCopyPad(b_raw, gm_b[g_off], ep, pp);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(a_f, a_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            Cast(b_f, b_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
        } else {
            s += "            DataCopyPad(a_f, gm_a[g_off], ep, pp);\n";
            s += "            DataCopyPad(b_f, gm_b[g_off], ep, pp);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        }
        s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
        s += "                uint32_t off = j * D;\n";
        s += "                Mul(h_f, h_f, a_f[off], D);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "                Add(h_f, h_f, b_f[off], D);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "                Muls(y_f[off], h_f, 1.0f, D);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "            }\n";
        if (narrow) {
            s += "            Cast(y_raw, y_f, RoundMode::CAST_RINT, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_raw, ep);\n";
        } else {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_f, ep);\n";
        }
        s += "            PipeBarrier<PIPE_ALL>();\n";
        s += "        }\n";
    } else {
        s += "        for (uint32_t k0 = 0; k0 < L; k0 += tc_max) {\n";
        s += "            uint32_t t_end = L - k0;\n";
        s += "            uint32_t cnt = t_end < tc_max ? t_end : tc_max;\n";
        s += "            uint32_t t0 = t_end - cnt;\n";
        s += "            uint32_t elems = cnt * D;\n";
        s += "            uint64_t g_off = row_base + (uint64_t)t0 * (uint64_t)D;\n";
        s += "            uint32_t a_end = (t_end < L) ? (t_end + 1u) : L;\n";
        s += "            uint32_t a_cnt = (t0 + 1u < a_end) ? (a_end - (t0 + 1u)) : 0u;\n";
        s += "            DataCopyExtParams ep_b{1, elems * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string("            DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";
        if (narrow) {
            s += "            DataCopyPad(b_raw, gm_b[g_off], ep_b, pp);\n";
            s += "            if (a_cnt > 0u) {\n";
            s += "                DataCopyExtParams ep_a{1, a_cnt * D * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
            s += "                DataCopyPad(a_raw, gm_a[row_base + (uint64_t)(t0 + 1u) * (uint64_t)D], ep_a, pp);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(b_f, b_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            if (a_cnt > 0u) Cast(a_f, a_raw, RoundMode::CAST_NONE, a_cnt * D);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
        } else {
            s += "            DataCopyPad(b_f, gm_b[g_off], ep_b, pp);\n";
            s += "            if (a_cnt > 0u) {\n";
            s += "                DataCopyExtParams ep_a{1, a_cnt * D * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
            s += "                DataCopyPad(a_f, gm_a[row_base + (uint64_t)(t0 + 1u) * (uint64_t)D], ep_a, pp);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        }
        s += "            for (int32_t j = (int32_t)cnt - 1; j >= 0; --j) {\n";
        s += "                uint32_t t = t0 + (uint32_t)j;\n";
        s += "                uint32_t off = (uint32_t)j * D;\n";
        s += "                if (t == L - 1u) {\n";
        s += "                    Muls(h_f, b_f[off], 1.0f, D);\n";
        s += "                    PipeBarrier<PIPE_V>();\n";
        s += "                } else {\n";
        s += "                    Mul(h_f, h_f, a_f[off], D);\n";
        s += "                    PipeBarrier<PIPE_V>();\n";
        s += "                    Add(h_f, h_f, b_f[off], D);\n";
        s += "                    PipeBarrier<PIPE_V>();\n";
        s += "                }\n";
        s += "                Muls(y_f[off], h_f, 1.0f, D);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "            }\n";
        if (narrow) {
            s += "            Cast(y_raw, y_f, RoundMode::CAST_RINT, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_raw, ep_b);\n";
        } else {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_f, ep_b);\n";
        }
        s += "            PipeBarrier<PIPE_ALL>();\n";
        s += "        }\n";
    }
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_affine_batched_launch(void* a, void* b, void* y, uint32_t O, uint32_t L, uint32_t D, uint32_t bd, void* stream)\n{\n";
    s += "    jt_affine_batched_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)y, O, L, D);\n}\n";
    return s;
}

std::string build_affine_wide_src(int dt_code, bool reverse) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t DTILE = 2048;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_affine_wide_kernel(\n";
    s += "    GM_ADDR ga, GM_ADDR gb, GM_ADDR gy,\n";
    s += "    uint32_t outer, uint32_t L, uint32_t D)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    uint32_t n_d = (D + DTILE - 1u) / DTILE;\n";
    s += "    uint32_t total = outer * n_d;\n";
    s += "    if (bid >= total) return;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_af, b_bf, b_hf;\n";
    s += "    pipe.InitBuffer(b_af, DTILE * 4);\n";
    s += "    pipe.InitBuffer(b_bf, DTILE * 4);\n";
    s += "    pipe.InitBuffer(b_hf, DTILE * 4);\n";
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_ar, b_br, b_yr;\n";
        s += "    pipe.InitBuffer(b_ar, DTILE * 2);\n";
        s += "    pipe.InitBuffer(b_br, DTILE * 2);\n";
        s += "    pipe.InitBuffer(b_yr, DTILE * 2);\n";
        s += std::string("    LocalTensor<") + CT + "> a_raw = b_ar.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> b_raw = b_br.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> y_raw = b_yr.Get<" + CT + ">();\n";
    }
    s += "    LocalTensor<float> a_f = b_af.Get<float>();\n";
    s += "    LocalTensor<float> b_f = b_bf.Get<float>();\n";
    s += "    LocalTensor<float> h_f = b_hf.Get<float>();\n";
    s += std::string("    GlobalTensor<") + CT + "> gm_a, gm_b, gm_y;\n";
    s += std::string("    gm_a.SetGlobalBuffer((__gm__ ") + CT + "*)ga);\n";
    s += std::string("    gm_b.SetGlobalBuffer((__gm__ ") + CT + "*)gb);\n";
    s += std::string("    gm_y.SetGlobalBuffer((__gm__ ") + CT + "*)gy);\n\n";
    s += "    for (uint32_t tid = bid; tid < total; tid += blocks) {\n";
    s += "        uint32_t row = tid / n_d;\n";
    s += "        uint32_t db = tid - row * n_d;\n";
    s += "        uint32_t d0 = db * DTILE;\n";
    s += "        uint32_t dc = (D - d0) < DTILE ? (D - d0) : DTILE;\n";
    s += "        uint32_t dc_al = (dc + 7u) & ~7u;\n";
    s += "        uint64_t row_base = (uint64_t)row * (uint64_t)L * (uint64_t)D + (uint64_t)d0;\n";
    s += "        Duplicate(h_f, 0.0f, dc_al);\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "        DataCopyExtParams ep{1, dc * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";
    s += "        for (uint32_t k = 0; k < L; ++k) {\n";
    if (!reverse) {
        s += "            uint32_t t = k;\n";
        s += "            uint64_t off_t = row_base + (uint64_t)t * (uint64_t)D;\n";
        if (narrow) {
            s += "            DataCopyPad(a_raw, gm_a[off_t], ep, pp);\n";
            s += "            DataCopyPad(b_raw, gm_b[off_t], ep, pp);\n";
            s += "            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "            Cast(a_f, a_raw, RoundMode::CAST_NONE, dc);\n";
            s += "            Cast(b_f, b_raw, RoundMode::CAST_NONE, dc);\n";
            s += "            PipeBarrier<PIPE_V>();\n";
        } else {
            s += "            DataCopyPad(a_f, gm_a[off_t], ep, pp);\n";
            s += "            DataCopyPad(b_f, gm_b[off_t], ep, pp);\n";
            s += "            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
        }
        s += "            Mul(h_f, h_f, a_f, dc);\n";
        s += "            PipeBarrier<PIPE_V>();\n";
        s += "            Add(h_f, h_f, b_f, dc);\n";
        s += "            PipeBarrier<PIPE_V>();\n";
    } else {
        s += "            uint32_t t = L - 1u - k;\n";
        s += "            uint64_t off_t = row_base + (uint64_t)t * (uint64_t)D;\n";
        s += "            if (k == 0u) {\n";
        if (narrow) {
            s += "                DataCopyPad(b_raw, gm_b[off_t], ep, pp);\n";
            s += "                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                Cast(h_f, b_raw, RoundMode::CAST_NONE, dc);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
        } else {
            s += "                DataCopyPad(h_f, gm_b[off_t], ep, pp);\n";
            s += "                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
        }
        s += "            } else {\n";
        s += "                uint64_t off_a = row_base + (uint64_t)(t + 1u) * (uint64_t)D;\n";
        if (narrow) {
            s += "                DataCopyPad(a_raw, gm_a[off_a], ep, pp);\n";
            s += "                DataCopyPad(b_raw, gm_b[off_t], ep, pp);\n";
            s += "                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                Cast(a_f, a_raw, RoundMode::CAST_NONE, dc);\n";
            s += "                Cast(b_f, b_raw, RoundMode::CAST_NONE, dc);\n";
            s += "                PipeBarrier<PIPE_V>();\n";
        } else {
            s += "                DataCopyPad(a_f, gm_a[off_a], ep, pp);\n";
            s += "                DataCopyPad(b_f, gm_b[off_t], ep, pp);\n";
            s += "                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
            s += "                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);\n";
        }
        s += "                Mul(h_f, h_f, a_f, dc);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "                Add(h_f, h_f, b_f, dc);\n";
        s += "                PipeBarrier<PIPE_V>();\n";
        s += "            }\n";
    }
    if (narrow) {
        s += "            Cast(y_raw, h_f, RoundMode::CAST_RINT, dc);\n";
        s += "            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
        s += "            DataCopyPad(gm_y[off_t], y_raw, ep);\n";
        s += "            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
    } else {
        s += "            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
        s += "            DataCopyPad(gm_y[off_t], h_f, ep);\n";
        s += "            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);\n";
        s += "            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
        s += "            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);\n";
    }
    s += "        }\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_affine_wide_launch(void* a, void* b, void* y, uint32_t O, uint32_t L, uint32_t D, uint32_t bd, void* stream)\n{\n";
    s += "    jt_affine_wide_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)y, O, L, D);\n}\n";
    return s;
}

std::string build_affine_narrow_src(int dt_code, bool reverse) {
    const char *CT = ctype_for_code(dt_code);
    const int dsz = dsize_for_code(dt_code);
    const bool narrow = (dt_code != 0);
    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t MAX_ELEMS = 2048;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_affine_narrow_kernel(\n";
    s += "    GM_ADDR ga, GM_ADDR gb, GM_ADDR gy,\n";
    s += "    uint32_t outer, uint32_t L, uint32_t D)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    if (bid >= outer) return;\n";
    s += "    uint32_t tc_max = MAX_ELEMS / D;\n";
    s += "    if (tc_max < 1u) tc_max = 1u;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_af, b_bf, b_yf;\n";
    s += "    pipe.InitBuffer(b_af, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_bf, MAX_ELEMS * 4);\n";
    s += "    pipe.InitBuffer(b_yf, MAX_ELEMS * 4);\n";
    if (narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_ar, b_br, b_yr;\n";
        s += "    pipe.InitBuffer(b_ar, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_br, MAX_ELEMS * 2);\n";
        s += "    pipe.InitBuffer(b_yr, MAX_ELEMS * 2);\n";
        s += std::string("    LocalTensor<") + CT + "> a_raw = b_ar.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> b_raw = b_br.Get<" + CT + ">();\n";
        s += std::string("    LocalTensor<") + CT + "> y_raw = b_yr.Get<" + CT + ">();\n";
    }
    s += "    LocalTensor<float> a_f = b_af.Get<float>();\n";
    s += "    LocalTensor<float> b_f = b_bf.Get<float>();\n";
    s += "    LocalTensor<float> y_f = b_yf.Get<float>();\n";
    s += std::string("    GlobalTensor<") + CT + "> gm_a, gm_b, gm_y;\n";
    s += std::string("    gm_a.SetGlobalBuffer((__gm__ ") + CT + "*)ga);\n";
    s += std::string("    gm_b.SetGlobalBuffer((__gm__ ") + CT + "*)gb);\n";
    s += std::string("    gm_y.SetGlobalBuffer((__gm__ ") + CT + "*)gy);\n\n";
    s += "    float h[8];\n";
    s += "    for (uint32_t row = bid; row < outer; row += blocks) {\n";
    s += "        uint64_t row_base = (uint64_t)row * (uint64_t)L * (uint64_t)D;\n";
    s += "        for (uint32_t d = 0; d < D; ++d) h[d] = 0.0f;\n";
    if (!reverse) {
        s += "        for (uint32_t t0 = 0; t0 < L; t0 += tc_max) {\n";
        s += "            uint32_t cnt = (L - t0) < tc_max ? (L - t0) : tc_max;\n";
        s += "            uint32_t elems = cnt * D;\n";
        s += "            uint64_t g_off = row_base + (uint64_t)t0 * (uint64_t)D;\n";
        s += "            DataCopyExtParams ep{1, elems * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string("            DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";
        if (narrow) {
            s += "            DataCopyPad(a_raw, gm_a[g_off], ep, pp);\n";
            s += "            DataCopyPad(b_raw, gm_b[g_off], ep, pp);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(a_f, a_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            Cast(b_f, b_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        } else {
            s += "            DataCopyPad(a_f, gm_a[g_off], ep, pp);\n";
            s += "            DataCopyPad(b_f, gm_b[g_off], ep, pp);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        }
        s += "            for (uint32_t j = 0; j < cnt; ++j) {\n";
        s += "                uint32_t base = j * D;\n";
        s += "                for (uint32_t d = 0; d < D; ++d) {\n";
        s += "                    float av = a_f.GetValue(base + d);\n";
        s += "                    float bv = b_f.GetValue(base + d);\n";
        s += "                    h[d] = av * h[d] + bv;\n";
        s += "                    y_f.SetValue(base + d, h[d]);\n";
        s += "                }\n";
        s += "            }\n";
        if (narrow) {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(y_raw, y_f, RoundMode::CAST_RINT, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_raw, ep);\n";
        } else {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_f, ep);\n";
        }
        s += "            PipeBarrier<PIPE_ALL>();\n";
        s += "        }\n";
    } else {
        s += "        for (uint32_t k0 = 0; k0 < L; k0 += tc_max) {\n";
        s += "            uint32_t t_end = L - k0;\n";
        s += "            uint32_t cnt = t_end < tc_max ? t_end : tc_max;\n";
        s += "            uint32_t t0 = t_end - cnt;\n";
        s += "            uint32_t elems = cnt * D;\n";
        s += "            uint64_t g_off = row_base + (uint64_t)t0 * (uint64_t)D;\n";
        s += "            uint32_t a_end = (t_end < L) ? (t_end + 1u) : L;\n";
        s += "            uint32_t a_cnt = (t0 + 1u < a_end) ? (a_end - (t0 + 1u)) : 0u;\n";
        s += "            DataCopyExtParams ep_b{1, elems * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
        s += std::string("            DataCopyPadExtParams<") + CT + "> pp{false, 0, 0, 0};\n";
        if (narrow) {
            s += "            DataCopyPad(b_raw, gm_b[g_off], ep_b, pp);\n";
            s += "            if (a_cnt > 0u) {\n";
            s += "                DataCopyExtParams ep_a{1, a_cnt * D * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
            s += "                DataCopyPad(a_raw, gm_a[row_base + (uint64_t)(t0 + 1u) * (uint64_t)D], ep_a, pp);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(b_f, b_raw, RoundMode::CAST_NONE, elems);\n";
            s += "            if (a_cnt > 0u) Cast(a_f, a_raw, RoundMode::CAST_NONE, a_cnt * D);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        } else {
            s += "            DataCopyPad(b_f, gm_b[g_off], ep_b, pp);\n";
            s += "            if (a_cnt > 0u) {\n";
            s += "                DataCopyExtParams ep_a{1, a_cnt * D * " + std::to_string(dsz) + "u, 0, 0, 0};\n";
            s += "                DataCopyPad(a_f, gm_a[row_base + (uint64_t)(t0 + 1u) * (uint64_t)D], ep_a, pp);\n";
            s += "            }\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
        }
        s += "            for (int32_t j = (int32_t)cnt - 1; j >= 0; --j) {\n";
        s += "                uint32_t t = t0 + (uint32_t)j;\n";
        s += "                uint32_t base = (uint32_t)j * D;\n";
        s += "                for (uint32_t d = 0; d < D; ++d) {\n";
        s += "                    float av = (t == L - 1u) ? 0.0f : a_f.GetValue(base + d);\n";
        s += "                    float bv = b_f.GetValue(base + d);\n";
        s += "                    h[d] = av * h[d] + bv;\n";
        s += "                    y_f.SetValue(base + d, h[d]);\n";
        s += "                }\n";
        s += "            }\n";
        if (narrow) {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            Cast(y_raw, y_f, RoundMode::CAST_RINT, elems);\n";
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_raw, ep_b);\n";
        } else {
            s += "            PipeBarrier<PIPE_ALL>();\n";
            s += "            DataCopyPad(gm_y[g_off], y_f, ep_b);\n";
        }
        s += "            PipeBarrier<PIPE_ALL>();\n";
        s += "        }\n";
    }
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_affine_narrow_launch(void* a, void* b, void* y, uint32_t O, uint32_t L, uint32_t D, uint32_t bd, void* stream)\n{\n";
    s += "    jt_affine_narrow_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)a, (GM_ADDR)b, (GM_ADDR)y, O, L, D);\n}\n";
    return s;
}

AffineScanLaunchFn get_affine_kernel(int regime, int dt_code, bool reverse) {
    // regime: 0=batched, 1=wide, 2=narrow; dt_code: 0=f32, 1=f16, 2=bf16; reverse: 0/1
    static AffineScanLaunchFn cache[18] = {};
    static bool tried[18] = {};
    const int key = (regime * 6) + (dt_code * 2) + (reverse ? 1 : 0);
    if (!tried[key]) {
        tried[key] = true;
        static const char *rnames[3] = {"batched", "wide", "narrow"};
        static const char *dnames[3] = {"f32", "f16", "bf16"};
        static const char *lnames[3] = {
            "jt_affine_batched_launch", "jt_affine_wide_launch", "jt_affine_narrow_launch"};
        std::string tag = std::string("acl_scan_affine_") + rnames[regime] + "_"
            + dnames[dt_code] + (reverse ? "_rev" : "_fwd");
        std::string code = (regime == 0) ? build_affine_batched_src(dt_code, reverse)
            : (regime == 1) ? build_affine_wide_src(dt_code, reverse)
                            : build_affine_narrow_src(dt_code, reverse);
        cache[key] = reinterpret_cast<AffineScanLaunchFn>(
            acl_compile_ascendc_kernel(tag, code, lnames[regime]));
    }
    return cache[key];
}

int choose_affine_regime(int64_t inner) {
    if (inner < 8) return 2;
    if (inner <= 512 && (inner % 16) == 0) return 0;
    return 1;
}

void exec_unary_scan_acl(ScanOp *op) {
    const auto &s = syms();
    Allocator *alloc = runtime_executor().temp_allocator;
    const NanoString dt = op->x->dtype();
    const aclDataType orig_dt = get_dtype(dt);
    const int64_t dim = op->dim;

    std::vector<int64_t> shape(op->x->shape.size());
    for (size_t i = 0; i < shape.size(); ++i) shape[i] = op->x->shape[i];
    if (op->y->num == 0) return;

    ScopedDeviceScratch x_contig_guard;
    void *x_ptr = ensure_contiguous(op->x, x_contig_guard, alloc, "scan_x_contig");

    // Promote FP16/BF16 -> FP32 for Add/Mul to preserve wide FP32 accumulation.
    const bool widen_f32 = (op->kind == ScanOp::Add || op->kind == ScanOp::Mul)
        && (dt == ns_float16 || dt == ns_bfloat16);
    const aclDataType work_dt = widen_f32 ? ACL_FLOAT : orig_dt;
    const size_t work_dsize = widen_f32 ? 4 : dt.dsize();
    const size_t work_bytes = static_cast<size_t>(op->y->num) * work_dsize;

    ScopedDeviceScratch in_f32_guard, out_f32_guard;
    void *in_ptr = x_ptr;
    void *out_ptr = op->y->mem_ptr;
    if (widen_f32) {
        in_f32_guard.init(alloc, work_bytes, "scan_in_f32");
        cast_buf(x_ptr, orig_dt, in_f32_guard.ptr, ACL_FLOAT, shape);
        in_ptr = in_f32_guard.ptr;
        out_f32_guard.init(alloc, work_bytes, "scan_out_f32");
        out_ptr = out_f32_guard.ptr;
    }

    if (op->kind == ScanOp::Add) {
        TensorGuard src(make_contig_tensor(shape, in_ptr, work_dt));
        TensorGuard dst(make_contig_tensor(shape, out_ptr, work_dt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.cumsum_v2_ws(src.t, dim, op->exclusive, op->reverse, dst.t, &ws, &exec),
                   ws, exec, s.cumsum_v2, "CumsumV2");
    } else {
        // Mul / Max / Min: optional flip -> cum{prod,max,min} -> optional exclusive shift -> optional flip
        ScopedDeviceScratch flip_in_guard, scan_tmp_guard, excl_tmp_guard, idx_guard;
        void *cur_in = in_ptr;
        if (op->reverse) {
            flip_in_guard.init(alloc, work_bytes, "scan_flip_in");
            flip_axis(in_ptr, flip_in_guard.ptr, shape, dim, work_dt);
            cur_in = flip_in_guard.ptr;
        }

        const bool need_post = op->exclusive || op->reverse;
        void *scan_dst = out_ptr;
        if (need_post) {
            scan_tmp_guard.init(alloc, work_bytes, "scan_tmp");
            scan_dst = scan_tmp_guard.ptr;
        }

        if (op->kind == ScanOp::Mul) {
            int32_t dim32 = static_cast<int32_t>(dim);
            ScalarGuard dim_s(aclCreateScalar(&dim32, ACL_INT32));
            TensorGuard src(make_contig_tensor(shape, cur_in, work_dt));
            TensorGuard dst(make_contig_tensor(shape, scan_dst, work_dt));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(s.cumprod_ws(src.t, dim_s.s, work_dt, dst.t, &ws, &exec),
                       ws, exec, s.cumprod, "Cumprod");
        } else {
            idx_guard.init(alloc, static_cast<size_t>(op->y->num) * 8, "scan_cum_idx");
            TensorGuard src(make_contig_tensor(shape, cur_in, work_dt));
            TensorGuard dst(make_contig_tensor(shape, scan_dst, work_dt));
            TensorGuard idx(make_contig_tensor(shape, idx_guard.ptr, ACL_INT64));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            if (op->kind == ScanOp::Max) {
                exec_aclnn(s.cummax_ws(src.t, dim, dst.t, idx.t, &ws, &exec),
                           ws, exec, s.cummax, "Cummax");
            } else {
                exec_aclnn(s.cummin_ws(src.t, dim, dst.t, idx.t, &ws, &exec),
                           ws, exec, s.cummin, "Cummin");
            }
        }

        void *cur_out = scan_dst;
        if (op->exclusive) {
            void *excl_dst = op->reverse ? nullptr : out_ptr;
            if (op->reverse) {
                excl_tmp_guard.init(alloc, work_bytes, "scan_excl_tmp");
                excl_dst = excl_tmp_guard.ptr;
            }
            exclusive_shift_right(cur_out, excl_dst, shape, dim, work_dt,
                                  op->kind, alloc, work_dsize);
            cur_out = excl_dst;
        }
        if (op->reverse) {
            flip_axis(cur_out, out_ptr, shape, dim, work_dt);
        }
    }

    if (widen_f32) {
        cast_buf(out_ptr, ACL_FLOAT, op->y->mem_ptr, orig_dt, shape);
    }
    maybe_sync();
}

void exec_affine_scan_acl(ScanOp *op) {
    Allocator *alloc = runtime_executor().temp_allocator;
    if (op->y->num == 0) return;

    int64_t inner = 1;
    const int64_t length = op->x->shape[op->dim];
    for (size_t i = static_cast<size_t>(op->dim) + 1; i < op->x->shape.size(); ++i)
        inner *= op->x->shape[i];
    const int64_t outer = op->x->num / (length * inner);

    ScopedDeviceScratch a_contig, b_contig;
    void *a_ptr = ensure_contiguous(op->x, a_contig, alloc, "scan_a_contig");
    void *b_ptr = ensure_contiguous(op->b, b_contig, alloc, "scan_b_contig");

    const int dt_code = dtype_code_of(op->x->dtype());
    const int regime = choose_affine_regime(inner);
    auto launcher = get_affine_kernel(regime, dt_code, op->reverse);
    INTERNAL_ASSERT(launcher != nullptr);

    const int ncores = std::max(1, acl_ascendc_vector_cores());
    uint64_t work_units = static_cast<uint64_t>(outer);
    if (regime == 1) {
        work_units = static_cast<uint64_t>(outer) * static_cast<uint64_t>((inner + 2047) / 2048);
    }
    const uint32_t bd = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(ncores), work_units)));

    launcher(a_ptr, b_ptr, op->y->mem_ptr,
             static_cast<uint32_t>(outer),
             static_cast<uint32_t>(length),
             static_cast<uint32_t>(inner),
             bd, aclstream);
    acl_ascendc_maybe_sync();
}

} // namespace

std::string acl_scan_unsupported_reason(Op *base) {
    auto *op = static_cast<ScanOp *>(base);
    if (!op || !op->x || !op->y) return "null scan operand";
    if (op->x->shape.size() == 0 || op->x->shape.size() > 8)
        return "scan rank out of [1, 8] for ACL";
    const NanoString dt = op->x->dtype();
    if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
        return "bfloat16 scan unsupported on this Ascend SoC";
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16
        && dt != ns_int32 && dt != ns_int64)
        return "unsupported ACL scan dtype: " + std::string(dt.to_cstring());

    const auto &s = syms();
    if (!s.copy_ws || !s.copy) return "aclnnInplaceCopy unavailable";

    if (op->kind == ScanOp::Affine) {
        if (!op->b || op->b->dtype() != dt) return "affine scan requires matching float inputs";
        const int dt_code = dtype_code_of(dt);
        if (dt_code < 0) return "affine scan requires fp32/fp16/bf16 on ACL";
        if (op->y->num == 0) return {};
        int64_t inner = 1;
        const int64_t length = op->x->shape[op->dim];
        for (size_t i = static_cast<size_t>(op->dim) + 1; i < op->x->shape.size(); ++i)
            inner *= op->x->shape[i];
        const int64_t outer = op->x->num / (length * inner);
        if (outer > 0x7fffffffLL || length > 0x7fffffffLL || inner > 0x7fffffffLL)
            return "affine scan dimensions exceed uint32 kernel limit";
        const int regime = choose_affine_regime(inner);
        if (!get_affine_kernel(regime, dt_code, op->reverse))
            return "AscendC affine scan kernel unavailable";
        return {};
    }

    if (op->kind == ScanOp::Add) {
        if (!s.cumsum_v2_ws || !s.cumsum_v2) return "aclnnCumsumV2 unavailable";
        return {};
    }
    if (op->kind == ScanOp::Mul) {
        if (!s.cumprod_ws || !s.cumprod) return "aclnnCumprod unavailable";
    } else if (op->kind == ScanOp::Max) {
        if (!s.cummax_ws || !s.cummax) return "aclnnCummax unavailable";
    } else if (op->kind == ScanOp::Min) {
        if (!s.cummin_ws || !s.cummin) return "aclnnCummin unavailable";
    } else {
        return "unknown scan kind";
    }
    if (op->reverse && (!s.flip_ws || !s.flip)) return "aclnnFlip unavailable";
    if (op->exclusive && (!s.slice_v2_ws || !s.slice_v2 || !s.pad_nd_ws || !s.pad_nd))
        return "aclnnSliceV2/ConstantPadNd unavailable";
    return {};
}

void exec_acl_scan(Op *base) {
    auto *op = static_cast<ScanOp *>(base);
    std::string reason = acl_scan_unsupported_reason(base);
    USER_CHECK(reason.empty()) << "Unsupported ACL scan: " << reason;
    if (!op->y->mem_ptr && op->y->size > 0)
        INTERNAL_ASSERT(op->y->alloc(runtime_executor().allocator))
            << "ACL scan output allocation failed";
    if (op->kind == ScanOp::Affine)
        exec_affine_scan_acl(op);
    else
        exec_unary_scan_acl(op);
}

} // namespace jittor
