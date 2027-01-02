// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/executor.h"
#include "core/op.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/tile_contraction_op.h"
#include "ops/tile_contraction_act_bwd_op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "acl_fused_ascendc.h"
#include <algorithm>
#include "aclnn/aclnn.h"
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_gelu_backward_v2.h>
#include "aclops/utils.h"
#include "aclops/tile_contraction_op_acl.h"

namespace jittor {
namespace {

using Tile = TileContractionOp;

// Dynamic CANN 9.1+ symbols resolved once from libopapi.so so older CANN
// headers compile cleanly while 910B/910C execute natively on Cube hardware.
using GmmV5WsFn = aclnnStatus (*)(
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensorList *, const aclTensor *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    int64_t, int64_t, int64_t, int64_t, aclIntArray *,
    aclTensorList *, aclTensorList *, aclTensorList *,
    uint64_t *, aclOpExecutor **);
using GmmV4WsFn = aclnnStatus (*)(
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    const aclTensorList *, const aclTensorList *, const aclTensor *,
    const aclTensorList *, const aclTensorList *, const aclTensorList *,
    int64_t, int64_t, int64_t, int64_t,
    aclTensorList *, aclTensorList *, aclTensorList *,
    uint64_t *, aclOpExecutor **);
using GmmExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

using GroupedBiasGradV2WsFn = aclnnStatus (*)(
    const aclTensor *, const aclTensor *, int64_t, aclTensor *,
    uint64_t *, aclOpExecutor **);
using GroupedBiasGradWsFn = aclnnStatus (*)(
    const aclTensor *, const aclTensor *, aclTensor *,
    uint64_t *, aclOpExecutor **);

struct TileAclSymbols {
    GmmV5WsFn gmm_v5_ws = nullptr;
    GmmExecFn gmm_v5 = nullptr;
    GmmV4WsFn gmm_v4_ws = nullptr;
    GmmExecFn gmm_v4 = nullptr;
    GroupedBiasGradV2WsFn gbg_v2_ws = nullptr;
    GmmExecFn gbg_v2 = nullptr;
    GroupedBiasGradWsFn gbg_ws = nullptr;
    GmmExecFn gbg = nullptr;

    TileAclSymbols() {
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
        gmm_v5_ws = reinterpret_cast<GmmV5WsFn>(load("aclnnGroupedMatmulV5GetWorkspaceSize"));
        gmm_v5    = reinterpret_cast<GmmExecFn>(load("aclnnGroupedMatmulV5"));
        gmm_v4_ws = reinterpret_cast<GmmV4WsFn>(load("aclnnGroupedMatmulV4GetWorkspaceSize"));
        gmm_v4    = reinterpret_cast<GmmExecFn>(load("aclnnGroupedMatmulV4"));
        gbg_v2_ws = reinterpret_cast<GroupedBiasGradV2WsFn>(load("aclnnGroupedBiasAddGradV2GetWorkspaceSize"));
        gbg_v2    = reinterpret_cast<GmmExecFn>(load("aclnnGroupedBiasAddGradV2"));
        gbg_ws    = reinterpret_cast<GroupedBiasGradWsFn>(load("aclnnGroupedBiasAddGradGetWorkspaceSize"));
        gbg       = reinterpret_cast<GmmExecFn>(load("aclnnGroupedBiasAddGrad"));
    }
};

const TileAclSymbols &tile_acl_syms() {
    static TileAclSymbols syms;
    return syms;
}

struct TensorGuard {
    aclTensor *t = nullptr;
    TensorGuard() = default;
    explicit TensorGuard(aclTensor *ptr) : t(ptr) {}
    ~TensorGuard() { if (t) aclDestroyTensor(t); }
    TensorGuard(const TensorGuard &) = delete;
    TensorGuard &operator=(const TensorGuard &) = delete;
    aclTensor *release() { aclTensor *p = t; t = nullptr; return p; }
};

struct TensorListGuard {
    aclTensorList *list = nullptr;
    explicit TensorListGuard(aclTensorList *p = nullptr) : list(p) {}
    ~TensorListGuard() { if (list) aclDestroyTensorList(list); }
    TensorListGuard(const TensorListGuard &) = delete;
    TensorListGuard &operator=(const TensorListGuard &) = delete;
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

aclTensor *make_tensor_desc(
    const std::vector<int64_t> &shape,
    const std::vector<int64_t> &strides,
    int64_t storage_elems,
    void *ptr,
    aclDataType dt
) {
    int64_t sdim = storage_elems;
    aclTensor *t = aclCreateTensor(
        shape.data(), shape.size(), dt,
        strides.data(), /*offset=*/0, aclFormat::ACL_FORMAT_ND,
        &sdim, 1, ptr);
    INTERNAL_ASSERT(t != nullptr) << "tile_contraction(acl): aclCreateTensor failed";
    return t;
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
    return make_tensor_desc(shape, contig_strides(shape), numel_of(shape), ptr, dt);
}

// Create a logical transposed view of the last two axes of a contiguous 2D/3D buffer
// whose physical shape is [B?, rows, cols] -> logical shape [B?, cols, rows].
aclTensor *make_trans2d_tensor(const std::vector<int64_t> &phys_shape, void *ptr, aclDataType dt) {
    const size_t r = phys_shape.size();
    INTERNAL_ASSERT(r == 2 || r == 3);
    std::vector<int64_t> shape = phys_shape;
    std::swap(shape[r - 2], shape[r - 1]);
    std::vector<int64_t> strides(r);
    if (r == 2) {
        strides[0] = 1;
        strides[1] = phys_shape[1];
    } else {
        strides[0] = phys_shape[1] * phys_shape[2];
        strides[1] = 1;
        strides[2] = phys_shape[2];
    }
    return make_tensor_desc(shape, strides, numel_of(phys_shape), ptr, dt);
}

void exec_aclnn(aclnnStatus ws_ret, uint64_t ws_size, aclOpExecutor *exec,
                GmmExecFn launcher, const char *ctx) {
    USER_CHECK(ws_ret == ACL_SUCCESS)
        << "tile_contraction(acl): " << ctx << " GetWorkspaceSize failed: "
        << acl_error_to_string(ws_ret);
    void *ws = ws_size > 0 ? mallocWorkSpace(ws_size) : nullptr;
    aclnnStatus run_ret = launcher(ws, ws_size, exec, aclstream);
    USER_CHECK(run_ret == ACL_SUCCESS)
        << "tile_contraction(acl): " << ctx << " launch failed: "
        << acl_error_to_string(run_ret);
}

void zero_device_buf(void *ptr, size_t bytes, const char *ctx) {
    if (!bytes) return;
    auto ret = aclrtMemsetAsync(ptr, bytes, 0, bytes, aclstream);
    USER_CHECK(ret == ACL_SUCCESS)
        << "tile_contraction(acl): " << ctx << " memset failed: "
        << acl_error_to_string(ret);
}

// Materialize a possibly-strided Var into a dense device buffer when needed.
void *ensure_contiguous(Var *v, ScopedDeviceScratch &scratch, Allocator *alloc, const char *ctx) {
    if (!v) return nullptr;
    if (v->is_contiguous() && v->storage_offset_bytes == 0) return v->mem_ptr;
    const size_t bytes = static_cast<size_t>(v->num) * v->dtype().dsize();
    scratch.init(alloc, bytes, ctx);
    std::vector<int64_t> shape(v->shape.size());
    for (size_t i = 0; i < shape.size(); ++i) shape[i] = v->shape[i];
    aclTensor *src_raw = nullptr;
    auto cret = CreateAclTensor(shape, v->mem_ptr, v->size, get_dtype(v->dtype()), &src_raw, false, v);
    USER_CHECK(cret == ACL_SUCCESS) << "tile_contraction(acl): CreateAclTensor failed";
    TensorGuard src(src_raw);
    TensorGuard dst(make_contig_tensor(shape, scratch.ptr, get_dtype(v->dtype())));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnInplaceCopyGetWorkspaceSize(dst.t, src.t, &ws, &exec),
               ws, exec, aclnnInplaceCopy, "InplaceCopy");
    return scratch.ptr;
}

void cast_buffer(void *src_ptr, aclDataType src_dt, void *dst_ptr, aclDataType dst_dt,
                 int64_t numel) {
    std::vector<int64_t> shape{numel};
    TensorGuard src(make_contig_tensor(shape, src_ptr, src_dt));
    TensorGuard dst(make_contig_tensor(shape, dst_ptr, dst_dt));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnCastGetWorkspaceSize(src.t, dst_dt, dst.t, &ws, &exec),
               ws, exec, aclnnCast, "Cast");
}

void add_inplace(const std::vector<int64_t> &self_shape, void *self_ptr,
                 const std::vector<int64_t> &other_shape, void *other_ptr,
                 aclDataType dt) {
    TensorGuard self_t(make_contig_tensor(self_shape, self_ptr, dt));
    TensorGuard other_t(make_contig_tensor(other_shape, other_ptr, dt));
    float one = 1.0f;
    ScalarGuard alpha(aclCreateScalar(&one, ACL_FLOAT));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnInplaceAddGetWorkspaceSize(self_t.t, other_t.t, alpha.s, &ws, &exec),
               ws, exec, aclnnInplaceAdd, "InplaceAdd");
}

// Compute forward activation or activation derivative on flat contiguous buffers.
// `pre_ptr` holds the pre-activation tensor (may alias `out_ptr` for forward).

// =========================================================================
// Native Ascend C AIV Zero-Scratch Activation Epilogue (ReLU / SiLU / GELU)
//   Executes FP32 math in UB SRAM directly from/to FP32/FP16/BF16 HBM with
//   ZERO intermediate FP32 HBM scratch allocations and ZERO Cast passes.
// =========================================================================
using TileActLaunchFn = void (*)(
    void *pre_ptr, void *up_ptr, void *out_ptr,
    uint64_t total, uint32_t bd, void *stream);

int tile_acl_dt_code(aclDataType dt) {
    if (dt == ACL_FLOAT) return 0;
    if (dt == ACL_FLOAT16) return 1;
    if (dt == ACL_BF16) return 2;
    return -1;
}

const char *tile_ctype(int dt_code) {
    if (dt_code == 1) return "half";
    if (dt_code == 2) return "bfloat16_t";
    return "float";
}

int tile_dsize(int dt_code) {
    return (dt_code == 0) ? 4 : 2;
}

std::string build_tile_act_src(int pre_dt, int out_dt, int act, bool is_bwd) {
    const char *PT = tile_ctype(pre_dt);
    const char *OT = tile_ctype(out_dt);
    const int psz = tile_dsize(pre_dt);
    const int osz = tile_dsize(out_dt);
    const bool pre_narrow = (pre_dt != 0);
    const bool out_narrow = (out_dt != 0);

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t CHUNK = 4096;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_tile_act_kernel(\n";
    s += "    GM_ADDR g_pre, GM_ADDR g_up, GM_ADDR g_out, uint64_t total)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    uint64_t n_chunks = (total + (uint64_t)CHUNK - 1ULL) / (uint64_t)CHUNK;\n";
    s += "    if ((uint64_t)bid >= n_chunks) return;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_x, b_y, b_t0, b_t1, b_t2;\n";
    s += "    pipe.InitBuffer(b_x, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_y, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_t0, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_t1, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_t2, CHUNK * 4u);\n";
    s += "    LocalTensor<float> x_f = b_x.Get<float>();\n";
    s += "    LocalTensor<float> y_f = b_y.Get<float>();\n";
    s += "    LocalTensor<float> t0 = b_t0.Get<float>();\n";
    s += "    LocalTensor<float> t1 = b_t1.Get<float>();\n";
    s += "    LocalTensor<float> t2 = b_t2.Get<float>();\n";
    if (is_bwd) {
        s += "    TBuf<QuePosition::VECCALC> b_u;\n";
        s += "    pipe.InitBuffer(b_u, CHUNK * 4u);\n";
        s += "    LocalTensor<float> u_f = b_u.Get<float>();\n";
    }
    if (act == Tile::Relu || act == Tile::Gelu) {
        s += "    TBuf<QuePosition::VECCALC> b_z, b_m0, b_m1;\n";
        s += "    pipe.InitBuffer(b_z, CHUNK * 4u);\n";
        s += "    pipe.InitBuffer(b_m0, 640u);\n";
        s += "    pipe.InitBuffer(b_m1, 640u);\n";
        s += "    LocalTensor<float> zero_f = b_z.Get<float>();\n";
        s += "    LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>();\n";
        s += "    LocalTensor<uint8_t> m1 = b_m1.Get<uint8_t>();\n";
        s += "    Duplicate(zero_f, 0.0f, CHUNK);\n";
    }
    if (pre_narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_pr;\n";
        s += "    pipe.InitBuffer(b_pr, CHUNK * 2u);\n";
        s += std::string("    LocalTensor<") + PT + "> pre_raw = b_pr.Get<" + PT + ">();\n";
    }
    if (out_narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_or;\n";
        s += "    pipe.InitBuffer(b_or, CHUNK * 2u);\n";
        s += std::string("    LocalTensor<") + OT + "> out_raw = b_or.Get<" + OT + ">();\n";
        if (is_bwd) {
            s += "    TBuf<QuePosition::VECCALC> b_ur;\n";
            s += "    pipe.InitBuffer(b_ur, CHUNK * 2u);\n";
            s += std::string("    LocalTensor<") + OT + "> up_raw = b_ur.Get<" + OT + ">();\n";
        }
    }
    s += std::string("    GlobalTensor<") + PT + "> gm_pre;\n";
    s += std::string("    GlobalTensor<") + OT + "> gm_up, gm_out;\n";
    s += std::string("    gm_pre.SetGlobalBuffer((__gm__ ") + PT + "*)g_pre);\n";
    s += std::string("    gm_up.SetGlobalBuffer((__gm__ ") + OT + "*)g_up);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + OT + "*)g_out);\n";
    s += "    PipeBarrier<PIPE_ALL>();\n\n";

    s += "    for (uint64_t ci = (uint64_t)bid; ci < n_chunks; ci += (uint64_t)blocks) {\n";
    s += "        uint64_t off = ci * (uint64_t)CHUNK;\n";
    s += "        uint32_t cnt = (uint32_t)((total - off) < (uint64_t)CHUNK ? (total - off) : (uint64_t)CHUNK);\n";
    s += "        uint32_t cnt_al = (cnt + 63u) & ~63u;\n";
    s += "        DataCopyExtParams ep_p{1, cnt * " + std::to_string(psz) + "u, 0, 0, 0};\n";
    s += "        DataCopyExtParams ep_o{1, cnt * " + std::to_string(osz) + "u, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + PT + "> pp_p{false, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + OT + "> pp_o{false, 0, 0, 0};\n";

    if (pre_narrow) {
        s += "        DataCopyPad(pre_raw, gm_pre[off], ep_p, pp_p);\n";
    } else {
        s += "        DataCopyPad(x_f, gm_pre[off], ep_p, pp_p);\n";
    }
    if (is_bwd) {
        if (out_narrow) {
            s += "        DataCopyPad(up_raw, gm_up[off], ep_o, pp_o);\n";
        } else {
            s += "        DataCopyPad(u_f, gm_up[off], ep_o, pp_o);\n";
        }
    }
    s += "        PipeBarrier<PIPE_ALL>();\n";
    if (pre_narrow) {
        s += "        Cast(x_f, pre_raw, RoundMode::CAST_NONE, cnt);\n";
    }
    if (is_bwd && out_narrow) {
        s += "        Cast(u_f, up_raw, RoundMode::CAST_NONE, cnt);\n";
    }
    if (pre_narrow || (is_bwd && out_narrow)) {
        s += "        PipeBarrier<PIPE_V>();\n";
    }

    if (act == Tile::Identity) {
        if (is_bwd) {
            s += "        DataCopy(y_f, u_f, cnt_al);\n";
        } else {
            s += "        DataCopy(y_f, x_f, cnt_al);\n";
        }
        s += "        PipeBarrier<PIPE_V>();\n";
    } else if (act == Tile::Relu) {
        if (!is_bwd) {
            s += "        Compare(m0, x_f, x_f, CMPMODE::EQ, cnt_al);\n";
            s += "        Maxs(t0, x_f, 0.0f, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Select(y_f, m0, t0, x_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
        } else {
            s += "        Compare(m0, x_f, zero_f, CMPMODE::GT, cnt_al);\n";
            s += "        Compare(m1, x_f, x_f, CMPMODE::EQ, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Select(t0, m0, u_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Select(y_f, m1, t0, x_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
        }
    } else if (act == Tile::Silu) {
        s += "        Muls(t0, x_f, -1.0f, cnt);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
        s += "        Exp(t0, t0, cnt);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t0, t0, 1.0f, cnt);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
        if (!is_bwd) {
            s += "        Duplicate(t1, 1.0f, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Div(t1, t1, t0, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Mul(y_f, x_f, t1, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
        } else {
            s += "        Duplicate(t1, 1.0f, cnt_al);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Div(t1, t1, t0, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Muls(t2, t1, -1.0f, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Adds(t2, t2, 1.0f, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Mul(t2, x_f, t2, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Adds(t2, t2, 1.0f, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Mul(t2, t1, t2, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
            s += "        Mul(y_f, u_f, t2, cnt);\n";
            s += "        PipeBarrier<PIPE_V>();\n";
        }
    } else if (act == Tile::Gelu) {
        s += "        Abs(t0, x_f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t0, t0, 0.7071067811865475f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t1, t0, 0.3275911f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t1, t1, 1.0f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Duplicate(t2, 1.0f, cnt_al); PipeBarrier<PIPE_V>();\n";
        s += "        Div(t1, t2, t1, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t2, t1, 1.061405429f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t2, t2, -1.453152027f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t2, t2, t1, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t2, t2, 1.421413741f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t2, t2, t1, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t2, t2, -0.284496736f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t2, t2, t1, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t2, t2, 0.254829592f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t2, t2, t1, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t0, t0, t0, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t0, t0, -1.0f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Exp(t0, t0, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Mul(t2, t2, t0, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t2, t2, -1.0f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t2, t2, 1.0f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Compare(m0, x_f, zero_f, CMPMODE::LT, cnt_al);\n";
        s += "        Muls(y_f, t2, -1.0f, cnt);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
        s += "        Select(t1, m0, y_f, t2, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
        s += "        Adds(t1, t1, 1.0f, cnt); PipeBarrier<PIPE_V>();\n";
        s += "        Muls(t1, t1, 0.5f, cnt); PipeBarrier<PIPE_V>();\n";
        if (!is_bwd) {
            s += "        Mul(y_f, x_f, t1, cnt); PipeBarrier<PIPE_V>();\n";
        } else {
            s += "        Muls(t0, t0, 0.3989422804014327f, cnt); PipeBarrier<PIPE_V>();\n";
            s += "        Mul(t0, x_f, t0, cnt); PipeBarrier<PIPE_V>();\n";
            s += "        Add(t1, t1, t0, cnt); PipeBarrier<PIPE_V>();\n";
            s += "        Mul(y_f, u_f, t1, cnt); PipeBarrier<PIPE_V>();\n";
        }
    }

    if (out_narrow) {
        s += "        Cast(out_raw, y_f, RoundMode::CAST_RINT, cnt);\n";
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], out_raw, ep_o);\n";
    } else {
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], y_f, ep_o);\n";
    }
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_tile_act_launch(void* pre, void* up, void* out, uint64_t total, uint32_t bd, void* stream)\n{\n";
    s += "    jt_tile_act_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)pre, (GM_ADDR)up, (GM_ADDR)out, total);\n}\n";
    return s;
}

TileActLaunchFn get_tile_act_kernel(int pre_dt, int out_dt, int act, bool is_bwd) {
    static TileActLaunchFn cache[72] = {};
    static bool tried[72] = {};
    const int key = (((pre_dt * 3 + out_dt) * 4) + act) * 2 + (is_bwd ? 1 : 0);
    if (!tried[key]) {
        tried[key] = true;
        static const char *dnames[3] = {"f32", "f16", "bf16"};
        static const char *anames[4] = {"id", "relu", "gelu", "silu"};
        std::string tag = std::string("acl_tile_act_") + dnames[pre_dt] + "_to_"
            + dnames[out_dt] + "_" + anames[act] + (is_bwd ? "_bwd" : "_fwd");
        std::string code = build_tile_act_src(pre_dt, out_dt, act, is_bwd);
        cache[key] = reinterpret_cast<TileActLaunchFn>(
            acl_compile_ascendc_kernel(tag, code, "jt_tile_act_launch"));
    }
    return cache[key];
}

bool try_run_ascendc_tile_act(
    void *pre_ptr, void *up_ptr, void *out_ptr,
    int64_t total, aclDataType pre_acl_dt, aclDataType out_acl_dt, int act) {
    if (total <= 0) return true;
    const int pre_dt = tile_acl_dt_code(pre_acl_dt);
    const int out_dt = tile_acl_dt_code(out_acl_dt);
    if (pre_dt < 0 || out_dt < 0) return false;
    if (act < Tile::Identity || act > Tile::Silu) return false;
    const bool is_bwd = (up_ptr != nullptr);
    auto launcher = get_tile_act_kernel(pre_dt, out_dt, act, is_bwd);
    if (!launcher) return false;
    const int ncores = std::max(1, acl_ascendc_vector_cores());
    const uint64_t n_chunks = (static_cast<uint64_t>(total) + 4095ULL) / 4096ULL;
    const uint32_t bd = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(ncores), n_chunks)));
    launcher(pre_ptr, up_ptr, out_ptr, static_cast<uint64_t>(total), bd, aclstream);
    acl_ascendc_maybe_sync();
    return true;
}

using TileReluSaveLaunchFn = void (*)(
    void *pre_ptr, void *out_ptr, void *mask_ptr,
    uint64_t total, uint32_t bd, void *stream);

std::string build_tile_relu_save_src(int pre_dt, int out_dt) {
    const char *PT = tile_ctype(pre_dt);
    const char *OT = tile_ctype(out_dt);
    const int psz = tile_dsize(pre_dt);
    const int osz = tile_dsize(out_dt);
    const bool pre_narrow = (pre_dt != 0);
    const bool out_narrow = (out_dt != 0);

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t CHUNK = 4096;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_tile_relu_save_kernel(\n";
    s += "    GM_ADDR g_pre, GM_ADDR g_out, GM_ADDR g_mask, uint64_t total)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    uint64_t n_chunks = (total + (uint64_t)CHUNK - 1ULL) / (uint64_t)CHUNK;\n";
    s += "    if ((uint64_t)bid >= n_chunks) return;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_x, b_y, b_t0, b_t1, b_z, b_o, b_m0, b_m1, b_mh, b_mu;\n";
    s += "    pipe.InitBuffer(b_x, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_y, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_t0, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_t1, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_z, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_o, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_m0, 640u);\n";
    s += "    pipe.InitBuffer(b_m1, 640u);\n";
    s += "    pipe.InitBuffer(b_mh, CHUNK * 2u);\n";
    s += "    pipe.InitBuffer(b_mu, CHUNK * 1u);\n";
    s += "    LocalTensor<float> x_f = b_x.Get<float>();\n";
    s += "    LocalTensor<float> y_f = b_y.Get<float>();\n";
    s += "    LocalTensor<float> t0 = b_t0.Get<float>();\n";
    s += "    LocalTensor<float> t1 = b_t1.Get<float>();\n";
    s += "    LocalTensor<float> zero_f = b_z.Get<float>();\n";
    s += "    LocalTensor<float> one_f = b_o.Get<float>();\n";
    s += "    LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>();\n";
    s += "    LocalTensor<uint8_t> m1 = b_m1.Get<uint8_t>();\n";
    s += "    LocalTensor<half> mask_h = b_mh.Get<half>();\n";
    s += "    LocalTensor<uint8_t> mask_u8 = b_mu.Get<uint8_t>();\n";
    s += "    Duplicate(zero_f, 0.0f, CHUNK);\n";
    s += "    Duplicate(one_f, 1.0f, CHUNK);\n";
    if (pre_narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_pr;\n";
        s += "    pipe.InitBuffer(b_pr, CHUNK * 2u);\n";
        s += std::string("    LocalTensor<") + PT + "> pre_raw = b_pr.Get<" + PT + ">();\n";
    }
    if (out_narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_or;\n";
        s += "    pipe.InitBuffer(b_or, CHUNK * 2u);\n";
        s += std::string("    LocalTensor<") + OT + "> out_raw = b_or.Get<" + OT + ">();\n";
    }
    s += std::string("    GlobalTensor<") + PT + "> gm_pre;\n";
    s += std::string("    GlobalTensor<") + OT + "> gm_out;\n";
    s += "    GlobalTensor<uint8_t> gm_mask;\n";
    s += std::string("    gm_pre.SetGlobalBuffer((__gm__ ") + PT + "*)g_pre);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + OT + "*)g_out);\n";
    s += "    gm_mask.SetGlobalBuffer((__gm__ uint8_t*)g_mask);\n";
    s += "    PipeBarrier<PIPE_ALL>();\n\n";
    s += "    for (uint64_t ci = (uint64_t)bid; ci < n_chunks; ci += (uint64_t)blocks) {\n";
    s += "        uint64_t off = ci * (uint64_t)CHUNK;\n";
    s += "        uint32_t cnt = (uint32_t)((total - off) < (uint64_t)CHUNK ? (total - off) : (uint64_t)CHUNK);\n";
    s += "        uint32_t cnt_al = (cnt + 127u) & ~127u;\n";
    s += "        DataCopyExtParams ep_p{1, cnt * " + std::to_string(psz) + "u, 0, 0, 0};\n";
    s += "        DataCopyExtParams ep_o{1, cnt * " + std::to_string(osz) + "u, 0, 0, 0};\n";
    s += "        DataCopyExtParams ep_m{1, cnt, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + PT + "> pp_p{false, 0, 0, 0};\n";
    if (pre_narrow) {
        s += "        DataCopyPad(pre_raw, gm_pre[off], ep_p, pp_p);\n";
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        Cast(x_f, pre_raw, RoundMode::CAST_NONE, cnt);\n";
        s += "        PipeBarrier<PIPE_V>();\n";
    } else {
        s += "        DataCopyPad(x_f, gm_pre[off], ep_p, pp_p);\n";
        s += "        PipeBarrier<PIPE_ALL>();\n";
    }
    s += "        Compare(m0, x_f, x_f, CMPMODE::EQ, cnt_al);\n";
    s += "        Maxs(t0, x_f, 0.0f, cnt);\n";
    s += "        Compare(m1, x_f, zero_f, CMPMODE::LE, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        Select(y_f, m0, t0, x_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
    s += "        Select(t1, m1, zero_f, one_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        Cast(mask_h, t1, RoundMode::CAST_RINT, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        Cast(mask_u8, mask_h, RoundMode::CAST_RINT, cnt_al);\n";
    if (out_narrow) {
        s += "        Cast(out_raw, y_f, RoundMode::CAST_RINT, cnt);\n";
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], out_raw, ep_o);\n";
    } else {
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], y_f, ep_o);\n";
    }
    s += "        DataCopyPad(gm_mask[off], mask_u8, ep_m);\n";
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_tile_relu_save_launch(void* pre, void* out, void* mask, uint64_t total, uint32_t bd, void* stream)\n{\n";
    s += "    jt_tile_relu_save_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)pre, (GM_ADDR)out, (GM_ADDR)mask, total);\n}\n";
    return s;
}

TileReluSaveLaunchFn get_tile_relu_save_kernel(int pre_dt, int out_dt) {
    static TileReluSaveLaunchFn cache[9] = {};
    static bool tried[9] = {};
    const int key = pre_dt * 3 + out_dt;
    if (!tried[key]) {
        tried[key] = true;
        static const char *dnames[3] = {"f32", "f16", "bf16"};
        std::string tag = std::string("acl_tile_relu_save_") + dnames[pre_dt] + "_to_" + dnames[out_dt];
        std::string code = build_tile_relu_save_src(pre_dt, out_dt);
        cache[key] = reinterpret_cast<TileReluSaveLaunchFn>(
            acl_compile_ascendc_kernel(tag, code, "jt_tile_relu_save_launch"));
    }
    return cache[key];
}

bool try_run_ascendc_relu_save(
    void *pre_ptr, void *out_ptr, void *mask_ptr,
    int64_t total, aclDataType pre_acl_dt, aclDataType out_acl_dt) {
    if (total <= 0) return true;
    const int pre_dt = tile_acl_dt_code(pre_acl_dt);
    const int out_dt = tile_acl_dt_code(out_acl_dt);
    if (pre_dt < 0 || out_dt < 0) return false;
    auto launcher = get_tile_relu_save_kernel(pre_dt, out_dt);
    if (!launcher) return false;
    const int ncores = std::max(1, acl_ascendc_vector_cores());
    const uint64_t n_chunks = (static_cast<uint64_t>(total) + 4095ULL) / 4096ULL;
    const uint32_t bd = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(ncores), n_chunks)));
    launcher(pre_ptr, out_ptr, mask_ptr, static_cast<uint64_t>(total), bd, aclstream);
    acl_ascendc_maybe_sync();
    return true;
}

std::string build_tile_relu_mask_bwd_src(int out_dt) {
    const char *OT = tile_ctype(out_dt);
    const int osz = tile_dsize(out_dt);
    const bool out_narrow = (out_dt != 0);

    std::string s;
    s += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    s += "constexpr uint32_t CHUNK = 4096;\n\n";
    s += "extern \"C\" __global__ __aicore__ void jt_tile_relu_mask_bwd_kernel(\n";
    s += "    GM_ADDR g_mask, GM_ADDR g_up, GM_ADDR g_out, uint64_t total)\n{\n";
    s += "    uint32_t blocks = GetBlockNum();\n";
    s += "    uint32_t bid = GetBlockIdx();\n";
    s += "    uint64_t n_chunks = (total + (uint64_t)CHUNK - 1ULL) / (uint64_t)CHUNK;\n";
    s += "    if ((uint64_t)bid >= n_chunks) return;\n";
    s += "    TPipe pipe;\n";
    s += "    TBuf<QuePosition::VECCALC> b_u, b_y, b_z, b_mr, b_mh, b_mf, b_mb;\n";
    s += "    pipe.InitBuffer(b_u, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_y, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_z, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_mr, CHUNK * 1u);\n";
    s += "    pipe.InitBuffer(b_mh, CHUNK * 2u);\n";
    s += "    pipe.InitBuffer(b_mf, CHUNK * 4u);\n";
    s += "    pipe.InitBuffer(b_mb, 640u);\n";
    s += "    LocalTensor<float> u_f = b_u.Get<float>();\n";
    s += "    LocalTensor<float> y_f = b_y.Get<float>();\n";
    s += "    LocalTensor<float> zero_f = b_z.Get<float>();\n";
    s += "    LocalTensor<uint8_t> m_raw = b_mr.Get<uint8_t>();\n";
    s += "    LocalTensor<half> m_h = b_mh.Get<half>();\n";
    s += "    LocalTensor<float> m_f = b_mf.Get<float>();\n";
    s += "    LocalTensor<uint8_t> m_bit = b_mb.Get<uint8_t>();\n";
    s += "    Duplicate(zero_f, 0.0f, CHUNK);\n";
    if (out_narrow) {
        s += "    TBuf<QuePosition::VECCALC> b_ur, b_or;\n";
        s += "    pipe.InitBuffer(b_ur, CHUNK * 2u);\n";
        s += "    pipe.InitBuffer(b_or, CHUNK * 2u);\n";
        s += std::string("    LocalTensor<") + OT + "> up_raw = b_ur.Get<" + OT + ">();\n";
        s += std::string("    LocalTensor<") + OT + "> out_raw = b_or.Get<" + OT + ">();\n";
    }
    s += "    GlobalTensor<uint8_t> gm_mask;\n";
    s += std::string("    GlobalTensor<") + OT + "> gm_up, gm_out;\n";
    s += "    gm_mask.SetGlobalBuffer((__gm__ uint8_t*)g_mask);\n";
    s += std::string("    gm_up.SetGlobalBuffer((__gm__ ") + OT + "*)g_up);\n";
    s += std::string("    gm_out.SetGlobalBuffer((__gm__ ") + OT + "*)g_out);\n";
    s += "    PipeBarrier<PIPE_ALL>();\n\n";
    s += "    for (uint64_t ci = (uint64_t)bid; ci < n_chunks; ci += (uint64_t)blocks) {\n";
    s += "        uint64_t off = ci * (uint64_t)CHUNK;\n";
    s += "        uint32_t cnt = (uint32_t)((total - off) < (uint64_t)CHUNK ? (total - off) : (uint64_t)CHUNK);\n";
    s += "        uint32_t cnt_al = (cnt + 127u) & ~127u;\n";
    s += "        DataCopyExtParams ep_m{1, cnt, 0, 0, 0};\n";
    s += "        DataCopyExtParams ep_o{1, cnt * " + std::to_string(osz) + "u, 0, 0, 0};\n";
    s += "        DataCopyPadExtParams<uint8_t> pp_m{false, 0, 0, 0};\n";
    s += std::string("        DataCopyPadExtParams<") + OT + "> pp_o{false, 0, 0, 0};\n";
    s += "        DataCopyPad(m_raw, gm_mask[off], ep_m, pp_m);\n";
    if (out_narrow) {
        s += "        DataCopyPad(up_raw, gm_up[off], ep_o, pp_o);\n";
    } else {
        s += "        DataCopyPad(u_f, gm_up[off], ep_o, pp_o);\n";
    }
    s += "        PipeBarrier<PIPE_ALL>();\n";
    if (out_narrow) {
        s += "        Cast(u_f, up_raw, RoundMode::CAST_NONE, cnt);\n";
    }
    s += "        Cast(m_h, m_raw, RoundMode::CAST_NONE, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        Cast(m_f, m_h, RoundMode::CAST_NONE, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        CompareScalar(m_bit, m_f, 0.0f, CMPMODE::NE, cnt_al);\n";
    s += "        PipeBarrier<PIPE_V>();\n";
    s += "        Select(y_f, m_bit, u_f, zero_f, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt_al);\n";
    if (out_narrow) {
        s += "        PipeBarrier<PIPE_V>();\n";
        s += "        Cast(out_raw, y_f, RoundMode::CAST_RINT, cnt);\n";
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], out_raw, ep_o);\n";
    } else {
        s += "        PipeBarrier<PIPE_ALL>();\n";
        s += "        DataCopyPad(gm_out[off], y_f, ep_o);\n";
    }
    s += "        PipeBarrier<PIPE_ALL>();\n";
    s += "    }\n}\n\n";
    s += "extern \"C\" void jt_tile_relu_mask_bwd_launch(void* mask, void* up, void* out, uint64_t total, uint32_t bd, void* stream)\n{\n";
    s += "    jt_tile_relu_mask_bwd_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)mask, (GM_ADDR)up, (GM_ADDR)out, total);\n}\n";
    return s;
}

TileActLaunchFn get_tile_relu_mask_bwd_kernel(int out_dt) {
    static TileActLaunchFn cache[3] = {};
    static bool tried[3] = {};
    if (!tried[out_dt]) {
        tried[out_dt] = true;
        static const char *dnames[3] = {"f32", "f16", "bf16"};
        std::string tag = std::string("acl_tile_relu_mask_bwd_") + dnames[out_dt];
        std::string code = build_tile_relu_mask_bwd_src(out_dt);
        cache[out_dt] = reinterpret_cast<TileActLaunchFn>(
            acl_compile_ascendc_kernel(tag, code, "jt_tile_relu_mask_bwd_launch"));
    }
    return cache[out_dt];
}

bool try_run_ascendc_relu_mask_bwd(
    void *mask_ptr, void *up_ptr, void *out_ptr,
    int64_t total, aclDataType out_acl_dt) {
    if (total <= 0) return true;
    const int out_dt = tile_acl_dt_code(out_acl_dt);
    if (out_dt < 0) return false;
    auto launcher = get_tile_relu_mask_bwd_kernel(out_dt);
    if (!launcher) return false;
    const int ncores = std::max(1, acl_ascendc_vector_cores());
    const uint64_t n_chunks = (static_cast<uint64_t>(total) + 4095ULL) / 4096ULL;
    const uint32_t bd = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(ncores), n_chunks)));
    launcher(mask_ptr, up_ptr, out_ptr, static_cast<uint64_t>(total), bd, aclstream);
    acl_ascendc_maybe_sync();
    return true;
}

void save_acl_relu_mask_aclnn(void *pre_ptr, aclDataType pre_dt, void *mask_ptr,
                              int64_t total, Allocator *alloc) {
    std::vector<int64_t> shape{total};
    ScopedDeviceScratch le_sc, not_le_sc;
    le_sc.init(alloc, static_cast<size_t>(total), "ReluSave.le");
    not_le_sc.init(alloc, static_cast<size_t>(total), "ReluSave.not_le");
    TensorGuard pre_t(make_contig_tensor(shape, pre_ptr, pre_dt));
    TensorGuard le_t(make_contig_tensor(shape, le_sc.ptr, ACL_BOOL));
    TensorGuard not_le_t(make_contig_tensor(shape, not_le_sc.ptr, ACL_BOOL));
    TensorGuard mask_t(make_contig_tensor(shape, mask_ptr, ACL_UINT8));
    float zero_val = 0.0f;
    ScalarGuard zero_s(aclCreateScalar(&zero_val, ACL_FLOAT));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnLeScalarGetWorkspaceSize(pre_t.t, zero_s.s, le_t.t, &ws, &exec),
               ws, exec, aclnnLeScalar, "ReluMaskLeScalar");
    ws = 0; exec = nullptr;
    exec_aclnn(aclnnLogicalNotGetWorkspaceSize(le_t.t, not_le_t.t, &ws, &exec),
               ws, exec, aclnnLogicalNot, "ReluMaskLogicalNot");
    ws = 0; exec = nullptr;
    exec_aclnn(aclnnCastGetWorkspaceSize(not_le_t.t, ACL_UINT8, mask_t.t, &ws, &exec),
               ws, exec, aclnnCast, "ReluMaskCastU8");
}

void run_relu_mask_bwd_aclnn(void *mask_ptr, void *up_ptr, void *out_ptr,
                             int64_t total, aclDataType dt, size_t elem_bytes,
                             Allocator *alloc) {
    std::vector<int64_t> shape{total};
    ScopedDeviceScratch cond_sc, zbuf_sc;
    cond_sc.init(alloc, static_cast<size_t>(total), "ReluBwd.cond");
    zbuf_sc.init(alloc, elem_bytes, "ReluBwd.zero");
    zero_device_buf(zbuf_sc.ptr, elem_bytes, "ReluBwd.zero");
    TensorGuard mask_t(make_contig_tensor(shape, mask_ptr, ACL_UINT8));
    TensorGuard cond_t(make_contig_tensor(shape, cond_sc.ptr, ACL_BOOL));
    TensorGuard up_t(make_contig_tensor(shape, up_ptr, dt));
    TensorGuard zero_t(make_contig_tensor({1}, zbuf_sc.ptr, dt));
    TensorGuard out_t(make_contig_tensor(shape, out_ptr, dt));
    uint8_t zero_u8 = 0;
    ScalarGuard zero_s(aclCreateScalar(&zero_u8, ACL_UINT8));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnNeScalarGetWorkspaceSize(mask_t.t, zero_s.s, cond_t.t, &ws, &exec),
               ws, exec, aclnnNeScalar, "ReluMaskBwdNeScalar");
    ws = 0; exec = nullptr;
    exec_aclnn(aclnnSWhereGetWorkspaceSize(cond_t.t, up_t.t, zero_t.t, out_t.t, &ws, &exec),
               ws, exec, aclnnSWhere, "ReluMaskBwdSWhere");
}

int8_t &gmm_packed_cap(int dt_code, bool tb, bool has_bias, int act) {
    static int8_t table[3 * 2 * 2 * 4] = {};
    int idx = (((dt_code * 2 + (tb ? 1 : 0)) * 2 + (has_bias ? 1 : 0)) * 4) + act;
    return table[idx];
}

int8_t &gmm_wg_ta_cap(int dt_code) {
    static int8_t table[3] = {};
    return table[dt_code];
}

void run_activation_op(void *pre_ptr, void *up_ptr, void *out_ptr,
                       int64_t numel, aclDataType dt, int act) {
    std::vector<int64_t> shape{numel};
    TensorGuard pre_t(make_contig_tensor(shape, pre_ptr, dt));
    TensorGuard out_t(make_contig_tensor(shape, out_ptr, dt));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;

    if (!up_ptr) {
        if (act == Tile::Identity) {
            if (pre_ptr != out_ptr) {
                exec_aclnn(aclnnInplaceCopyGetWorkspaceSize(out_t.t, pre_t.t, &ws, &exec),
                           ws, exec, aclnnInplaceCopy, "CopyIdentity");
            }
            return;
        }
        if (act == Tile::Relu) {
            exec_aclnn(aclnnReluGetWorkspaceSize(pre_t.t, out_t.t, &ws, &exec),
                       ws, exec, aclnnRelu, "Relu");
            return;
        }
        if (act == Tile::Gelu) {
            // approximate = 0 selects exact erf GELU matching CPU/CUDA TileContractionOp.
            exec_aclnn(aclnnGeluV2GetWorkspaceSize(pre_t.t, /*approximate=*/0, out_t.t, &ws, &exec),
                       ws, exec, aclnnGeluV2, "GeluV2");
            return;
        }
        if (act == Tile::Silu) {
            exec_aclnn(aclnnSiluGetWorkspaceSize(pre_t.t, out_t.t, &ws, &exec),
                       ws, exec, aclnnSilu, "Silu");
            return;
        }
        USER_ERROR << "tile_contraction(acl): unknown activation " << act;
    }

    TensorGuard up_t(make_contig_tensor(shape, up_ptr, dt));
    if (act == Tile::Identity) {
        if (up_ptr != out_ptr) {
            exec_aclnn(aclnnInplaceCopyGetWorkspaceSize(out_t.t, up_t.t, &ws, &exec),
                       ws, exec, aclnnInplaceCopy, "CopyUpstream");
        }
        return;
    }
    if (act == Tile::Relu) {
        float slope = 0.0f;
        ScalarGuard s(aclCreateScalar(&slope, ACL_FLOAT));
        exec_aclnn(aclnnLeakyReluBackwardGetWorkspaceSize(
                       up_t.t, pre_t.t, s.s, /*selfIsResult=*/false, out_t.t, &ws, &exec),
                   ws, exec, aclnnLeakyReluBackward, "ReluBackward");
        return;
    }
    if (act == Tile::Gelu) {
        static char exact_mode[] = "none";
        exec_aclnn(aclnnGeluBackwardV2GetWorkspaceSize(
                       up_t.t, pre_t.t, exact_mode, out_t.t, &ws, &exec),
                   ws, exec, aclnnGeluBackwardV2, "GeluBackwardV2");
        return;
    }
    if (act == Tile::Silu) {
        exec_aclnn(aclnnSiluBackwardGetWorkspaceSize(up_t.t, pre_t.t, out_t.t, &ws, &exec),
                   ws, exec, aclnnSiluBackward, "SiluBackward");
        return;
    }
    USER_ERROR << "tile_contraction(acl): unknown activation backward " << act;
}

// Build device int64[G] cumulative end-offset tensor from offsets[G+1].
void *prepare_group_list_i64(Var *offsets, int64_t groups,
                             ScopedDeviceScratch &contig_scratch,
                             ScopedDeviceScratch &i64_scratch,
                             Allocator *alloc) {
    void *off_ptr = ensure_contiguous(offsets, contig_scratch, alloc, "offsets");
    if (offsets->dtype() == ns_int64) {
        return static_cast<char *>(off_ptr) + sizeof(int64_t);
    }
    i64_scratch.init(alloc, static_cast<size_t>(groups) * sizeof(int64_t), "groupList_i64");
    void *src_i32 = static_cast<char *>(off_ptr) + sizeof(int32_t);
    cast_buffer(src_i32, ACL_INT32, i64_scratch.ptr, ACL_INT64, groups);
    return i64_scratch.ptr;
}

int64_t map_gmm_act(int act) {
    if (act == Tile::Relu) return 1; // GMM_ACT_TYPE_RELU
    if (act == Tile::Gelu) return 3; // GMM_ACT_TYPE_GELU_ERR_FUNC
    if (act == Tile::Silu) return 5; // GMM_ACT_TYPE_SILU
    return 0;                        // GMM_ACT_TYPE_NONE
}

// Try executing aclnnGroupedMatmulV5 (or V4 fallback). Returns status without throwing
// if `allow_fail` is true (e.g., probing optional fused actType support).
aclnnStatus try_grouped_matmul(
    aclTensor *x_t, aclTensor *w_t, aclTensor *bias_t,
    aclTensor *group_list_t, aclTensor *out_t,
    int64_t split_item, int64_t group_type, int64_t act_type,
    bool allow_fail
) {
    const auto &syms = tile_acl_syms();
    USER_CHECK((syms.gmm_v5_ws && syms.gmm_v5) || (syms.gmm_v4_ws && syms.gmm_v4))
        << "tile_contraction(acl): aclnnGroupedMatmulV5/V4 not available in libopapi.so";

    // aclDestroyTensorList destroys its member descriptors, so wrap in TensorListGuard.
    aclTensor *x_arr[1] = {x_t};
    aclTensor *w_arr[1] = {w_t};
    aclTensor *o_arr[1] = {out_t};
    TensorListGuard x_list(aclCreateTensorList(x_arr, 1));
    TensorListGuard w_list(aclCreateTensorList(w_arr, 1));
    TensorListGuard o_list(aclCreateTensorList(o_arr, 1));
    TensorListGuard b_list;
    if (bias_t) {
        aclTensor *b_arr[1] = {bias_t};
        b_list.list = aclCreateTensorList(b_arr, 1);
    }

    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    aclnnStatus st = ACL_ERROR_FAILURE;
    GmmExecFn launcher = nullptr;
    if (syms.gmm_v5_ws && syms.gmm_v5) {
        st = syms.gmm_v5_ws(
            x_list.list, w_list.list, b_list.list,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            group_list_t, nullptr, nullptr, nullptr,
            split_item, group_type, /*groupListType=*/0, act_type,
            /*tuningConfigOptional=*/nullptr,
            o_list.list, nullptr, nullptr, &ws, &exec);
        launcher = syms.gmm_v5;
    } else {
        st = syms.gmm_v4_ws(
            x_list.list, w_list.list, b_list.list,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            group_list_t, nullptr, nullptr, nullptr,
            split_item, group_type, /*groupListType=*/0, act_type,
            o_list.list, nullptr, nullptr, &ws, &exec);
        launcher = syms.gmm_v4;
    }
    if (st != ACL_SUCCESS) {
        if (allow_fail) return st;
        USER_ERROR << "tile_contraction(acl): aclnnGroupedMatmul GetWorkspaceSize failed: "
                   << acl_error_to_string(st);
    }
    void *ws_ptr = ws > 0 ? mallocWorkSpace(ws) : nullptr;
    aclnnStatus run_st = launcher(ws_ptr, ws, exec, aclstream);
    if (run_st != ACL_SUCCESS) {
        if (allow_fail) return run_st;
        USER_ERROR << "tile_contraction(acl): aclnnGroupedMatmul launch failed: "
                   << acl_error_to_string(run_st);
    }
    return ACL_SUCCESS;
}

} // namespace

void exec_acl_tile_contraction(Op *op) {
    auto *p = static_cast<Tile *>(op);
    if (!p->y->num) return;

    Allocator *alloc = runtime_executor().allocator;
    for (auto *in : p->inputs()) {
        ASSERT(in->mem_ptr || in->num == 0)
            << "tile_contraction(acl): input not allocated: " << in;
    }
    if (!p->y->mem_ptr) {
        INTERNAL_ASSERT(p->y->alloc(alloc))
            << "tile_contraction(acl): output allocation failed";
    }
    if (p->saved && !p->saved->mem_ptr && p->saved->num > 0) {
        INTERNAL_ASSERT(p->saved->alloc(alloc))
            << "tile_contraction(acl): saved preactivation allocation failed";
    }

    const NanoString dt_ns = p->a->dtype();
    const aclDataType dt = get_dtype(dt_ns);
    const size_t elem_bytes = dt_ns.dsize();

    // 1. ColumnSum: [m, n] -> [n]
    if (p->mode == Tile::ColumnSum) {
        if (p->m == 0) {
            zero_device_buf(p->y->mem_ptr, static_cast<size_t>(p->y->size), "ColumnSum");
            return;
        }
        ScopedDeviceScratch a_sc;
        void *a_ptr = ensure_contiguous(p->a, a_sc, alloc, "ColumnSum.a");
        TensorGuard a_t(make_contig_tensor({p->m, p->n}, a_ptr, dt));
        TensorGuard y_t(make_contig_tensor({p->n}, p->y->mem_ptr, dt));
        int64_t dim0 = 0;
        IntArrayGuard dims(aclCreateIntArray(&dim0, 1));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnReduceSumGetWorkspaceSize(a_t.t, dims.a, /*keepDim=*/false, dt, y_t.t, &ws, &exec),
                   ws, exec, aclnnReduceSum, "ReduceSum");
        return;
    }

    // 2. PackedSum: [m, n] + offsets[G+1] -> [G, n]
    if (p->mode == Tile::PackedSum) {
        if (p->m == 0) {
            zero_device_buf(p->y->mem_ptr, static_cast<size_t>(p->y->size), "PackedSum");
            return;
        }
        const auto &syms = tile_acl_syms();
        ScopedDeviceScratch a_sc, off_sc;
        void *a_ptr = ensure_contiguous(p->a, a_sc, alloc, "PackedSum.a");
        void *off_ptr = ensure_contiguous(p->offsets, off_sc, alloc, "PackedSum.offsets");
        const aclDataType off_dt = get_dtype(p->offsets->dtype());
        void *end_ptr = static_cast<char *>(off_ptr) + p->offsets->dtype().dsize();

        TensorGuard a_t(make_contig_tensor({p->m, p->n}, a_ptr, dt));
        TensorGuard g_t(make_contig_tensor({p->groups}, end_ptr, off_dt));
        TensorGuard y_t(make_contig_tensor({p->groups, p->n}, p->y->mem_ptr, dt));

        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        if (syms.gbg_v2_ws && syms.gbg_v2) {
            exec_aclnn(syms.gbg_v2_ws(a_t.t, g_t.t, /*groupIdxType=*/0, y_t.t, &ws, &exec),
                       ws, exec, syms.gbg_v2, "GroupedBiasAddGradV2");
        } else if (syms.gbg_ws && syms.gbg) {
            exec_aclnn(syms.gbg_ws(a_t.t, g_t.t, y_t.t, &ws, &exec),
                       ws, exec, syms.gbg, "GroupedBiasAddGrad");
        } else {
            USER_ERROR << "tile_contraction(acl): aclnnGroupedBiasAddGrad(V2) unavailable";
        }
        return;
    }

    // 3. WeightGrad: a[K, M]^T @ b[K, N] split along K by offsets[G+1] -> y[G, M, N]
    if (p->mode == Tile::WeightGrad) {
        if (p->k == 0) {
            zero_device_buf(p->y->mem_ptr, static_cast<size_t>(p->y->size), "WeightGrad");
            return;
        }
        ScopedDeviceScratch a_sc, b_sc, off_sc, gl_sc;
        void *a_ptr = ensure_contiguous(p->a, a_sc, alloc, "WeightGrad.a");
        void *b_ptr = ensure_contiguous(p->b, b_sc, alloc, "WeightGrad.b");
        void *gl_ptr = prepare_group_list_i64(p->offsets, p->groups, off_sc, gl_sc, alloc);
        TensorGuard gl_t(make_contig_tensor({p->groups}, gl_ptr, ACL_INT64));

        // Probe transposed A descriptor once per dtype and cache support.
        const int wg_dt_code = tile_acl_dt_code(dt);
        if (wg_dt_code < 0 || gmm_wg_ta_cap(wg_dt_code) >= 0) {
            aclTensor *x_t = make_trans2d_tensor({p->k, p->m}, a_ptr, dt);
            aclTensor *w_t = make_contig_tensor({p->k, p->n}, b_ptr, dt);
            aclTensor *o_t = make_contig_tensor({p->groups, p->m, p->n}, p->y->mem_ptr, dt);
            aclnnStatus st = try_grouped_matmul(
                x_t, w_t, nullptr, gl_t.t, o_t,
                /*splitItem=*/3, /*groupType=*/2, /*actType=*/0, /*allow_fail=*/true);
            if (wg_dt_code >= 0) gmm_wg_ta_cap(wg_dt_code) = (st == ACL_SUCCESS) ? 1 : -1;
            if (st == ACL_SUCCESS) return;
        }

        // If transposed x descriptor is rejected for this dtype/SoC, materialize a^T cleanly.
        ScopedDeviceScratch at_sc;
        at_sc.init(alloc, static_cast<size_t>(p->m) * static_cast<size_t>(p->k) * elem_bytes, "WeightGrad.aT");
        {
            TensorGuard src_a(make_contig_tensor({p->k, p->m}, a_ptr, dt));
            TensorGuard dst_at(make_contig_tensor({p->m, p->k}, at_sc.ptr, dt));
            int64_t perm[2] = {1, 0};
            IntArrayGuard dims(aclCreateIntArray(perm, 2));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(aclnnPermuteGetWorkspaceSize(src_a.t, dims.a, dst_at.t, &ws, &exec),
                       ws, exec, aclnnPermute, "PermuteWeightGradA");
        }
        aclTensor *x2_t = make_contig_tensor({p->m, p->k}, at_sc.ptr, dt);
        aclTensor *w2_t = make_contig_tensor({p->k, p->n}, b_ptr, dt);
        aclTensor *o2_t = make_contig_tensor({p->groups, p->m, p->n}, p->y->mem_ptr, dt);
        try_grouped_matmul(
            x2_t, w2_t, nullptr, gl_t.t, o2_t,
            /*splitItem=*/3, /*groupType=*/2, /*actType=*/0, /*allow_fail=*/false);
        return;
    }

    // 4. Packed MoE: a[M, K] @ op(b)[G, K, N] + optional bias[G, N] + optional epilogue/upstream -> y[M, N]
    if (p->mode == Tile::Packed) {
        ScopedDeviceScratch a_sc, b_sc, off_sc, gl_sc, bias_sc, bias32_sc, up_sc, bt_sc;
        void *a_ptr = ensure_contiguous(p->a, a_sc, alloc, "Packed.a");
        void *b_ptr = ensure_contiguous(p->b, b_sc, alloc, "Packed.b");
        void *gl_ptr = prepare_group_list_i64(p->offsets, p->groups, off_sc, gl_sc, alloc);
        void *bias_ptr = ensure_contiguous(p->bias, bias_sc, alloc, "Packed.bias");
        void *up_ptr = ensure_contiguous(p->upstream, up_sc, alloc, "Packed.upstream");
        TensorGuard gl_t(make_contig_tensor({p->groups}, gl_ptr, ACL_INT64));

        // CANN GroupedMatmulV5/V4 requires FLOAT32 bias when inputs are BFLOAT16.
        aclDataType gmm_bias_dt = dt;
        void *gmm_bias_ptr = bias_ptr;
        if (bias_ptr && dt == ACL_BF16) {
            bias32_sc.init(alloc, static_cast<size_t>(p->groups) * p->n * sizeof(float), "Packed.bias32");
            cast_buffer(bias_ptr, ACL_BF16, bias32_sc.ptr, ACL_FLOAT, p->groups * p->n);
            gmm_bias_ptr = bias32_sc.ptr;
            gmm_bias_dt = ACL_FLOAT;
        }
        auto make_bias_desc = [&]() -> aclTensor * {
            return gmm_bias_ptr ? make_contig_tensor({p->groups, p->n}, gmm_bias_ptr, gmm_bias_dt) : nullptr;
        };

        auto make_w_desc = [&]() -> aclTensor * {
            if (!p->tb) return make_contig_tensor({p->groups, p->k, p->n}, b_ptr, dt);
            if (bt_sc.ptr) return make_contig_tensor({p->groups, p->k, p->n}, bt_sc.ptr, dt);
            return make_trans2d_tensor({p->groups, p->n, p->k}, b_ptr, dt);
        };
        auto materialize_bt = [&]() {
            if (!p->tb || bt_sc.ptr) return;
            bt_sc.init(alloc, static_cast<size_t>(p->groups) * p->k * p->n * elem_bytes, "Packed.bT");
            TensorGuard src_b(make_contig_tensor({p->groups, p->n, p->k}, b_ptr, dt));
            TensorGuard dst_b(make_contig_tensor({p->groups, p->k, p->n}, bt_sc.ptr, dt));
            int64_t perm[3] = {0, 2, 1};
            IntArrayGuard dims(aclCreateIntArray(perm, 3));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(aclnnPermuteGetWorkspaceSize(src_b.t, dims.a, dst_b.t, &ws, &exec),
                       ws, exec, aclnnPermute, "PermutePackedW");
        };

        const int pk_dt_code = tile_acl_dt_code(dt);
        const bool has_bias = (gmm_bias_ptr != nullptr);
        if (p->tb && pk_dt_code >= 0 && gmm_packed_cap(pk_dt_code, true, has_bias, Tile::Identity) < 0) {
            materialize_bt();
        }
        const bool use_tb_desc = p->tb && !bt_sc.ptr;

        const bool can_try_fused_act = !up_ptr && !p->saved && (p->act == Tile::Identity || dt == ACL_FLOAT);
        if (can_try_fused_act && p->k > 0) {
            const bool allow_probe = (pk_dt_code < 0)
                || (gmm_packed_cap(pk_dt_code, use_tb_desc, has_bias, p->act) >= 0);
            if (allow_probe) {
                aclTensor *x_t = make_contig_tensor({p->m, p->k}, a_ptr, dt);
                aclTensor *w_t = make_w_desc();
                aclTensor *b_t = make_bias_desc();
                aclTensor *o_t = make_contig_tensor({p->m, p->n}, p->y->mem_ptr, dt);
                aclnnStatus st = try_grouped_matmul(
                    x_t, w_t, b_t, gl_t.t, o_t,
                    /*splitItem=*/3, /*groupType=*/0, map_gmm_act(p->act), /*allow_fail=*/true);
                if (pk_dt_code >= 0) {
                    gmm_packed_cap(pk_dt_code, use_tb_desc, has_bias, p->act) = (st == ACL_SUCCESS) ? 1 : -1;
                }
                if (st == ACL_SUCCESS) return;
            }
            if (use_tb_desc && p->act == Tile::Identity) {
                materialize_bt();
                aclTensor *x2_t = make_contig_tensor({p->m, p->k}, a_ptr, dt);
                aclTensor *w2_t = make_w_desc();
                aclTensor *b2_t = make_bias_desc();
                aclTensor *o2_t = make_contig_tensor({p->m, p->n}, p->y->mem_ptr, dt);
                if (try_grouped_matmul(x2_t, w2_t, b2_t, gl_t.t, o2_t, 3, 0, 0, true) == ACL_SUCCESS)
                    return;
            }
        }

        const int64_t total = p->m * p->n;
        ScopedDeviceScratch pre_sc;
        void *pre_ptr = (p->saved && p->act != Tile::Relu && dt == ACL_FLOAT)
            ? p->saved->mem_ptr
            : p->y->mem_ptr;
        if (up_ptr && pre_ptr == up_ptr) {
            pre_sc.init(alloc, static_cast<size_t>(total) * elem_bytes, "Packed.pre");
            pre_ptr = pre_sc.ptr;
        }
        if (p->k == 0) {
            zero_device_buf(pre_ptr, static_cast<size_t>(total) * elem_bytes, "Packed.k0");
            if (bias_ptr) {
                ScopedDeviceScratch dummy_a, dummy_w;
                dummy_a.init(alloc, static_cast<size_t>(p->m) * elem_bytes, "Packed.k0.a");
                dummy_w.init(alloc, static_cast<size_t>(p->groups) * p->n * elem_bytes, "Packed.k0.w");
                zero_device_buf(dummy_a.ptr, static_cast<size_t>(p->m) * elem_bytes, "Packed.k0.a");
                zero_device_buf(dummy_w.ptr, static_cast<size_t>(p->groups) * p->n * elem_bytes, "Packed.k0.w");
                aclTensor *x_t = make_contig_tensor({p->m, 1}, dummy_a.ptr, dt);
                aclTensor *w_t = make_contig_tensor({p->groups, 1, p->n}, dummy_w.ptr, dt);
                aclTensor *b_t = make_bias_desc();
                aclTensor *o_t = make_contig_tensor({p->m, p->n}, pre_ptr, dt);
                try_grouped_matmul(x_t, w_t, b_t, gl_t.t, o_t, 3, 0, 0, false);
            }
        } else {
            const bool cur_tb_desc = p->tb && !bt_sc.ptr;
            aclTensor *x_t = make_contig_tensor({p->m, p->k}, a_ptr, dt);
            aclTensor *w_t = make_w_desc();
            aclTensor *b_t = make_bias_desc();
            aclTensor *o_t = make_contig_tensor({p->m, p->n}, pre_ptr, dt);
            aclnnStatus st = try_grouped_matmul(x_t, w_t, b_t, gl_t.t, o_t, 3, 0, 0, cur_tb_desc);
            if (cur_tb_desc && pk_dt_code >= 0) {
                gmm_packed_cap(pk_dt_code, true, has_bias, Tile::Identity) = (st == ACL_SUCCESS) ? 1 : -1;
            }
            if (st != ACL_SUCCESS) {
                materialize_bt();
                aclTensor *x2_t = make_contig_tensor({p->m, p->k}, a_ptr, dt);
                aclTensor *w2_t = make_w_desc();
                aclTensor *b2_t = make_bias_desc();
                aclTensor *o2_t = make_contig_tensor({p->m, p->n}, pre_ptr, dt);
                try_grouped_matmul(x2_t, w2_t, b2_t, gl_t.t, o2_t, 3, 0, 0, false);
            }
        }

        if (p->act == Tile::Identity && !up_ptr) {
            if (pre_ptr != p->y->mem_ptr) {
                run_activation_op(pre_ptr, nullptr, p->y->mem_ptr, total, dt, Tile::Identity);
            }
            return;
        }
        if (p->saved && p->act == Tile::Relu) {
            if (try_run_ascendc_relu_save(pre_ptr, p->y->mem_ptr, p->saved->mem_ptr, total, dt, dt)) {
                return;
            }
            save_acl_relu_mask_aclnn(pre_ptr, dt, p->saved->mem_ptr, total, alloc);
        } else if (p->saved && p->act != Tile::Relu && dt != ACL_FLOAT) {
            cast_buffer(pre_ptr, dt, p->saved->mem_ptr, ACL_FLOAT, total);
            if (try_run_ascendc_tile_act(p->saved->mem_ptr, nullptr, p->y->mem_ptr, total, ACL_FLOAT, dt, p->act)) {
                return;
            }
            ScopedDeviceScratch out32;
            out32.init(alloc, static_cast<size_t>(total) * sizeof(float), "Packed.out32");
            run_activation_op(p->saved->mem_ptr, nullptr, out32.ptr, total, ACL_FLOAT, p->act);
            cast_buffer(out32.ptr, ACL_FLOAT, p->y->mem_ptr, dt, total);
            return;
        }
        if (try_run_ascendc_tile_act(pre_ptr, up_ptr, p->y->mem_ptr, total, dt, dt, p->act)) {
            return;
        }
        if (dt == ACL_FLOAT) {
            run_activation_op(pre_ptr, up_ptr, p->y->mem_ptr, total, ACL_FLOAT, p->act);
        } else {
            ScopedDeviceScratch pre32, up32, out32;
            const size_t f32_bytes = static_cast<size_t>(total) * sizeof(float);
            pre32.init(alloc, f32_bytes, "Packed.pre32");
            out32.init(alloc, f32_bytes, "Packed.out32");
            cast_buffer(pre_ptr, dt, pre32.ptr, ACL_FLOAT, total);
            if (up_ptr) {
                up32.init(alloc, f32_bytes, "Packed.up32");
                cast_buffer(up_ptr, dt, up32.ptr, ACL_FLOAT, total);
            }
            run_activation_op(pre32.ptr, up32.ptr, out32.ptr, total, ACL_FLOAT, p->act);
            cast_buffer(out32.ptr, ACL_FLOAT, p->y->mem_ptr, dt, total);
        }
        return;
    }

    // 5. Dense: [B?, M, K] @ [B?, K, N] + optional bias[N] + optional residual + optional act/upstream
    USER_CHECK(p->mode == Tile::Dense);
    acl_check_fp32_cube(/*cube_math_type=*/0, dt_ns, "tile_contraction");
    ScopedDeviceScratch a_sc, b_sc, bias_sc, res_sc, up_sc;
    void *a_ptr = ensure_contiguous(p->a, a_sc, alloc, "Dense.a");
    void *b_ptr = ensure_contiguous(p->b, b_sc, alloc, "Dense.b");
    void *bias_ptr = ensure_contiguous(p->bias, bias_sc, alloc, "Dense.bias");
    void *res_ptr = ensure_contiguous(p->residual, res_sc, alloc, "Dense.residual");
    void *up_ptr = ensure_contiguous(p->upstream, up_sc, alloc, "Dense.upstream");

    const bool batched = (p->a->shape.size() == 3);
    const std::vector<int64_t> out_shape = batched
        ? std::vector<int64_t>{p->groups, p->m, p->n}
        : std::vector<int64_t>{p->m, p->n};
    const int64_t total = p->groups * p->m * p->n;

    const bool has_epilogue = (bias_ptr != nullptr) || (res_ptr != nullptr)
                              || (p->act != Tile::Identity) || (up_ptr != nullptr);
    const bool save_f32_direct = (p->saved != nullptr && p->act != Tile::Relu);
    void *pre_ptr = (save_f32_direct && dt == ACL_FLOAT) ? p->saved->mem_ptr : p->y->mem_ptr;
    ScopedDeviceScratch pre_sc;
    if (has_epilogue && (pre_ptr == res_ptr || pre_ptr == up_ptr)) {
        pre_sc.init(alloc, static_cast<size_t>(total) * elem_bytes, "Dense.pre");
        pre_ptr = pre_sc.ptr;
    }

    ScopedDeviceScratch pre32;
    void *pre32_ptr = (save_f32_direct && dt != ACL_FLOAT) ? p->saved->mem_ptr : nullptr;
    auto ensure_pre32_ptr = [&]() -> void * {
        if (!pre32_ptr) {
            pre32.init(alloc, static_cast<size_t>(total) * sizeof(float), "Dense.pre32");
            pre32_ptr = pre32.ptr;
        }
        return pre32_ptr;
    };
    bool pre32_ready = false;
    if (p->k == 0) {
        if (has_epilogue && dt != ACL_FLOAT) {
            void *p32 = ensure_pre32_ptr();
            zero_device_buf(p32, static_cast<size_t>(total) * sizeof(float), "Dense.k0.f32");
            pre32_ready = true;
        } else {
            zero_device_buf(pre_ptr, static_cast<size_t>(total) * elem_bytes, "Dense.k0");
        }
    } else {
        std::vector<int64_t> a_phys = batched
            ? std::vector<int64_t>{p->groups, p->ta ? p->k : p->m, p->ta ? p->m : p->k}
            : std::vector<int64_t>{p->ta ? p->k : p->m, p->ta ? p->m : p->k};
        std::vector<int64_t> b_phys = batched
            ? std::vector<int64_t>{p->groups, p->tb ? p->n : p->k, p->tb ? p->k : p->n}
            : std::vector<int64_t>{p->tb ? p->n : p->k, p->tb ? p->k : p->n};
        TensorGuard a_t(p->ta ? make_trans2d_tensor(a_phys, a_ptr, dt) : make_contig_tensor(a_phys, a_ptr, dt));
        TensorGuard b_t(p->tb ? make_trans2d_tensor(b_phys, b_ptr, dt) : make_contig_tensor(b_phys, b_ptr, dt));

        // When half/bf16 has a fused epilogue, accumulate directly to FP32 output
        // from Cube L0C FixPipe (no intermediate BF16 rounding before bias/res/ReLU).
        if (has_epilogue && dt != ACL_FLOAT) {
            void *p32 = ensure_pre32_ptr();
            TensorGuard o32_t(make_contig_tensor(out_shape, p32, ACL_FLOAT));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            aclnnStatus st = batched
                ? aclnnBatchMatMulGetWorkspaceSize(a_t.t, b_t.t, o32_t.t, /*cubeMathType=*/0, &ws, &exec)
                : aclnnMatmulGetWorkspaceSize(a_t.t, b_t.t, o32_t.t, /*cubeMathType=*/0, &ws, &exec);
            if (st == ACL_SUCCESS) {
                exec_aclnn(st, ws, exec, batched ? aclnnBatchMatMul : aclnnMatmul, "MatmulF32Out");
                pre32_ready = true;
            }
        }
        if (!pre32_ready) {
            TensorGuard o_t(make_contig_tensor(out_shape, pre_ptr, dt));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            if (batched) {
                exec_aclnn(aclnnBatchMatMulGetWorkspaceSize(a_t.t, b_t.t, o_t.t, /*cubeMathType=*/0, &ws, &exec),
                           ws, exec, aclnnBatchMatMul, "BatchMatMul");
            } else {
                exec_aclnn(aclnnMatmulGetWorkspaceSize(a_t.t, b_t.t, o_t.t, /*cubeMathType=*/0, &ws, &exec),
                           ws, exec, aclnnMatmul, "Matmul");
            }
        }
    }

    if (!has_epilogue) return;

    if (dt == ACL_FLOAT) {
        if (bias_ptr) add_inplace(out_shape, pre_ptr, {p->n}, bias_ptr, ACL_FLOAT);
        if (res_ptr)  add_inplace(out_shape, pre_ptr, out_shape, res_ptr, ACL_FLOAT);
        if (p->saved && p->act == Tile::Relu) {
            if (try_run_ascendc_relu_save(pre_ptr, p->y->mem_ptr, p->saved->mem_ptr, total, ACL_FLOAT, ACL_FLOAT)) {
                return;
            }
            save_acl_relu_mask_aclnn(pre_ptr, ACL_FLOAT, p->saved->mem_ptr, total, alloc);
        }
        run_activation_op(pre_ptr, up_ptr, p->y->mem_ptr, total, ACL_FLOAT, p->act);
    } else {
        ScopedDeviceScratch bias32, res32, up32, out32;
        const size_t f32_bytes = static_cast<size_t>(total) * sizeof(float);
        void *p32 = ensure_pre32_ptr();
        if (!pre32_ready) {
            cast_buffer(pre_ptr, dt, p32, ACL_FLOAT, total);
        }
        if (bias_ptr) {
            bias32.init(alloc, static_cast<size_t>(p->n) * sizeof(float), "Dense.bias32");
            cast_buffer(bias_ptr, dt, bias32.ptr, ACL_FLOAT, p->n);
            add_inplace(out_shape, p32, {p->n}, bias32.ptr, ACL_FLOAT);
        }
        if (res_ptr) {
            res32.init(alloc, f32_bytes, "Dense.res32");
            cast_buffer(res_ptr, dt, res32.ptr, ACL_FLOAT, total);
            add_inplace(out_shape, p32, out_shape, res32.ptr, ACL_FLOAT);
        }
        if (p->act == Tile::Identity && !up_ptr) {
            cast_buffer(p32, ACL_FLOAT, p->y->mem_ptr, dt, total);
        } else if (p->saved && p->act == Tile::Relu) {
            if (try_run_ascendc_relu_save(p32, p->y->mem_ptr, p->saved->mem_ptr, total, ACL_FLOAT, dt)) {
                return;
            }
            save_acl_relu_mask_aclnn(p32, ACL_FLOAT, p->saved->mem_ptr, total, alloc);
            if (!try_run_ascendc_tile_act(p32, nullptr, p->y->mem_ptr, total, ACL_FLOAT, dt, p->act)) {
                out32.init(alloc, f32_bytes, "Dense.out32");
                run_activation_op(p32, nullptr, out32.ptr, total, ACL_FLOAT, p->act);
                cast_buffer(out32.ptr, ACL_FLOAT, p->y->mem_ptr, dt, total);
            }
        } else if (!try_run_ascendc_tile_act(p32, up_ptr, p->y->mem_ptr, total, ACL_FLOAT, dt, p->act)) {
            out32.init(alloc, f32_bytes, "Dense.out32");
            if (up_ptr) {
                up32.init(alloc, f32_bytes, "Dense.up32");
                cast_buffer(up_ptr, dt, up32.ptr, ACL_FLOAT, total);
            }
            run_activation_op(p32, up32.ptr, out32.ptr, total, ACL_FLOAT, p->act);
            cast_buffer(out32.ptr, ACL_FLOAT, p->y->mem_ptr, dt, total);
        }
    }
}

void exec_acl_tile_contraction_act_bwd(Op *op) {
    auto *p = static_cast<TileContractionActBwdOp *>(op);
    const int64_t total = p->dpre->num;
    if (total <= 0) return;

    Allocator *alloc = runtime_executor().allocator;
    for (auto *in : p->inputs()) {
        ASSERT(in->mem_ptr || in->num == 0)
            << "tile_contraction_act_bwd(acl): input not allocated: " << in;
    }
    if (!p->dpre->mem_ptr) {
        INTERNAL_ASSERT(p->dpre->alloc(alloc))
            << "tile_contraction_act_bwd(acl): output allocation failed";
    }

    const NanoString dt_ns = p->upstream->dtype();
    const aclDataType dt = get_dtype(dt_ns);
    const size_t elem_bytes = dt_ns.dsize();

    ScopedDeviceScratch up_sc, saved_sc;
    void *up_ptr = ensure_contiguous(p->upstream, up_sc, alloc, "ActBwd.upstream");
    void *saved_ptr = ensure_contiguous(p->saved, saved_sc, alloc, "ActBwd.saved");

    if (p->act == Tile::Relu) {
        if (try_run_ascendc_relu_mask_bwd(saved_ptr, up_ptr, p->dpre->mem_ptr, total, dt)) {
            return;
        }
        run_relu_mask_bwd_aclnn(saved_ptr, up_ptr, p->dpre->mem_ptr, total, dt, elem_bytes, alloc);
        return;
    }

    // GELU / SiLU: saved is float32 preactivation, upstream/dpre are float32/float16/bfloat16.
    if (try_run_ascendc_tile_act(saved_ptr, up_ptr, p->dpre->mem_ptr, total, ACL_FLOAT, dt, p->act)) {
        return;
    }
    if (dt == ACL_FLOAT) {
        run_activation_op(saved_ptr, up_ptr, p->dpre->mem_ptr, total, ACL_FLOAT, p->act);
    } else {
        ScopedDeviceScratch up32, out32;
        const size_t f32_bytes = static_cast<size_t>(total) * sizeof(float);
        up32.init(alloc, f32_bytes, "ActBwd.up32");
        out32.init(alloc, f32_bytes, "ActBwd.out32");
        cast_buffer(up_ptr, dt, up32.ptr, ACL_FLOAT, total);
        run_activation_op(saved_ptr, up32.ptr, out32.ptr, total, ACL_FLOAT, p->act);
        cast_buffer(out32.ptr, ACL_FLOAT, p->dpre->mem_ptr, dt, total);
    }
}

} // namespace jittor
