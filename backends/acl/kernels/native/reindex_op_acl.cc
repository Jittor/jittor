// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <dlfcn.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/executor.h"
#include "core/op.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/reindex_op.h"
#include "ops/reindex_reduce_op.h"
#include "runtime/device_state.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "aclnn/aclnn.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_index_add.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_scatter.h>
#include <aclnnop/aclnn_s_where.h>
#include <aclnnop/aclnn_zero.h>
#include "aclops/utils.h"
#include "acl_fused_ascendc.h"
#include "aclops/reindex_op_acl.h"

namespace jittor {
namespace {

using AclExecFn = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

using SliceV2WsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, const aclIntArray *,
    const aclIntArray *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ConstantPadNdWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, const aclScalar *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using FlipWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using PermuteWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ExpandWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using InplaceCopyWsFn = aclnnStatus (*)(
    aclTensor *, const aclTensor *, uint64_t *, aclOpExecutor **);
using InplaceMaskedFillScalarWsFn = aclnnStatus (*)(
    aclTensor *, const aclTensor *, const aclScalar *,
    uint64_t *, aclOpExecutor **);
using GatherWsFn = aclnnStatus (*)(
    const aclTensor *, int64_t, const aclTensor *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using LtGeScalarWsFn = aclnnStatus (*)(
    const aclTensor *, const aclScalar *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using LogicalOrWsFn = aclnnStatus (*)(
    const aclTensor *, const aclTensor *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ScatterMaxMinWsFn = aclnnStatus (*)(
    aclTensor *, const aclTensor *, const aclTensor *, bool,
    uint64_t *, aclOpExecutor **);
using ArangeWsFn = aclnnStatus (*)(
    const aclScalar *, const aclScalar *, const aclScalar *, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ReduceSumWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, bool, aclDataType, aclTensor *,
    uint64_t *, aclOpExecutor **);
using AmaxAminWsFn = aclnnStatus (*)(
    const aclTensor *, const aclIntArray *, bool, aclTensor *,
    uint64_t *, aclOpExecutor **);
using ProdDimWsFn = aclnnStatus (*)(
    const aclTensor *, int64_t, bool, aclDataType, aclTensor *,
    uint64_t *, aclOpExecutor **);

struct ReindexAclSymbols {
    SliceV2WsFn slice_v2_ws = nullptr;
    AclExecFn slice_v2 = nullptr;
    ConstantPadNdWsFn pad_nd_ws = nullptr;
    AclExecFn pad_nd = nullptr;
    FlipWsFn flip_ws = nullptr;
    AclExecFn flip = nullptr;
    PermuteWsFn permute_ws = nullptr;
    AclExecFn permute = nullptr;
    ExpandWsFn expand_ws = nullptr;
    AclExecFn expand = nullptr;
    InplaceCopyWsFn copy_ws = nullptr;
    AclExecFn copy = nullptr;
    InplaceMaskedFillScalarWsFn masked_fill_ws = nullptr;
    AclExecFn masked_fill = nullptr;
    GatherWsFn gather_ws = nullptr;
    AclExecFn gather = nullptr;
    LtGeScalarWsFn lt_scalar_ws = nullptr;
    AclExecFn lt_scalar = nullptr;
    LtGeScalarWsFn ge_scalar_ws = nullptr;
    AclExecFn ge_scalar = nullptr;
    LogicalOrWsFn logical_or_ws = nullptr;
    AclExecFn logical_or = nullptr;
    ScatterMaxMinWsFn scatter_max_ws = nullptr;
    AclExecFn scatter_max = nullptr;
    ScatterMaxMinWsFn scatter_min_ws = nullptr;
    AclExecFn scatter_min = nullptr;
    ArangeWsFn arange_ws = nullptr;
    AclExecFn arange = nullptr;
    ReduceSumWsFn reduce_sum_ws = nullptr;
    AclExecFn reduce_sum = nullptr;
    AmaxAminWsFn amax_ws = nullptr;
    AclExecFn amax = nullptr;
    AmaxAminWsFn amin_ws = nullptr;
    AclExecFn amin = nullptr;
    ProdDimWsFn prod_dim_ws = nullptr;
    AclExecFn prod_dim = nullptr;

    ReindexAclSymbols() {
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
        slice_v2_ws    = reinterpret_cast<SliceV2WsFn>(load("aclnnSliceV2GetWorkspaceSize"));
        slice_v2       = reinterpret_cast<AclExecFn>(load("aclnnSliceV2"));
        pad_nd_ws      = reinterpret_cast<ConstantPadNdWsFn>(load("aclnnConstantPadNdGetWorkspaceSize"));
        pad_nd         = reinterpret_cast<AclExecFn>(load("aclnnConstantPadNd"));
        flip_ws        = reinterpret_cast<FlipWsFn>(load("aclnnFlipGetWorkspaceSize"));
        flip           = reinterpret_cast<AclExecFn>(load("aclnnFlip"));
        permute_ws     = reinterpret_cast<PermuteWsFn>(load("aclnnPermuteGetWorkspaceSize"));
        permute        = reinterpret_cast<AclExecFn>(load("aclnnPermute"));
        expand_ws      = reinterpret_cast<ExpandWsFn>(load("aclnnExpandGetWorkspaceSize"));
        expand         = reinterpret_cast<AclExecFn>(load("aclnnExpand"));
        copy_ws        = reinterpret_cast<InplaceCopyWsFn>(load("aclnnInplaceCopyGetWorkspaceSize"));
        copy           = reinterpret_cast<AclExecFn>(load("aclnnInplaceCopy"));
        masked_fill_ws = reinterpret_cast<InplaceMaskedFillScalarWsFn>(load("aclnnInplaceMaskedFillScalarGetWorkspaceSize"));
        masked_fill    = reinterpret_cast<AclExecFn>(load("aclnnInplaceMaskedFillScalar"));
        gather_ws      = reinterpret_cast<GatherWsFn>(load("aclnnGatherGetWorkspaceSize"));
        gather         = reinterpret_cast<AclExecFn>(load("aclnnGather"));
        lt_scalar_ws   = reinterpret_cast<LtGeScalarWsFn>(load("aclnnLtScalarGetWorkspaceSize"));
        lt_scalar      = reinterpret_cast<AclExecFn>(load("aclnnLtScalar"));
        ge_scalar_ws   = reinterpret_cast<LtGeScalarWsFn>(load("aclnnGeScalarGetWorkspaceSize"));
        ge_scalar      = reinterpret_cast<AclExecFn>(load("aclnnGeScalar"));
        logical_or_ws  = reinterpret_cast<LogicalOrWsFn>(load("aclnnLogicalOrGetWorkspaceSize"));
        logical_or     = reinterpret_cast<AclExecFn>(load("aclnnLogicalOr"));
        scatter_max_ws = reinterpret_cast<ScatterMaxMinWsFn>(load("aclnnScatterMaxGetWorkspaceSize"));
        scatter_max    = reinterpret_cast<AclExecFn>(load("aclnnScatterMax"));
        scatter_min_ws = reinterpret_cast<ScatterMaxMinWsFn>(load("aclnnScatterMinGetWorkspaceSize"));
        scatter_min    = reinterpret_cast<AclExecFn>(load("aclnnScatterMin"));
        arange_ws      = reinterpret_cast<ArangeWsFn>(load("aclnnArangeGetWorkspaceSize"));
        arange         = reinterpret_cast<AclExecFn>(load("aclnnArange"));
        reduce_sum_ws  = reinterpret_cast<ReduceSumWsFn>(load("aclnnReduceSumGetWorkspaceSize"));
        reduce_sum     = reinterpret_cast<AclExecFn>(load("aclnnReduceSum"));
        amax_ws        = reinterpret_cast<AmaxAminWsFn>(load("aclnnAmaxGetWorkspaceSize"));
        amax           = reinterpret_cast<AclExecFn>(load("aclnnAmax"));
        amin_ws        = reinterpret_cast<AmaxAminWsFn>(load("aclnnAminGetWorkspaceSize"));
        amin           = reinterpret_cast<AclExecFn>(load("aclnnAmin"));
        prod_dim_ws    = reinterpret_cast<ProdDimWsFn>(load("aclnnProdDimGetWorkspaceSize"));
        prod_dim       = reinterpret_cast<AclExecFn>(load("aclnnProdDim"));
    }
};

const ReindexAclSymbols &syms() {
    static ReindexAclSymbols s;
    return s;
}

struct TensorGuard {
    aclTensor *t = nullptr;
    TensorGuard() = default;
    explicit TensorGuard(aclTensor *ptr) : t(ptr) {}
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

// IEEE-754 float32 -> float16 bit-exact conversion (round-to-nearest-even).
uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u); // inf
        return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13)); // nan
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

// IEEE-754 float32 -> bfloat16 bit-exact conversion (round-to-nearest-even).
uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + rounding) >> 16);
}

aclScalar *make_value_scalar(NanoString dt, double val) {
    if (dt == ns_float32) {
        float v = static_cast<float>(val);
        return aclCreateScalar(&v, ACL_FLOAT);
    }
    if (dt == ns_float16) {
        uint16_t v = f32_to_f16_bits(static_cast<float>(val));
        return aclCreateScalar(&v, ACL_FLOAT16);
    }
    if (dt == ns_bfloat16) {
        uint16_t v = f32_to_bf16_bits(static_cast<float>(val));
        return aclCreateScalar(&v, ACL_BF16);
    }
    if (dt == ns_int64) {
        int64_t v = static_cast<int64_t>(val);
        return aclCreateScalar(&v, ACL_INT64);
    }
    if (dt == ns_int32) {
        int32_t v = static_cast<int32_t>(val);
        return aclCreateScalar(&v, ACL_INT32);
    }
    if (dt == ns_int16) {
        int16_t v = static_cast<int16_t>(val);
        return aclCreateScalar(&v, ACL_INT16);
    }
    if (dt == ns_int8) {
        int8_t v = static_cast<int8_t>(val);
        return aclCreateScalar(&v, ACL_INT8);
    }
    if (dt == ns_uint8) {
        uint8_t v = static_cast<uint8_t>(val);
        return aclCreateScalar(&v, ACL_UINT8);
    }
    if (dt == ns_bool) {
        bool v = (val != 0.0);
        return aclCreateScalar(&v, ACL_BOOL);
    }
    LOGf << "reindex(acl): unsupported scalar dtype " << dt;
    return nullptr;
}

// CANN SliceV2 supports BF16/FP16/FP32/INT64/INT32/INT8/UINT8/BOOL natively,
// but rejects INT16; reinterpreting INT16 as 2-byte FLOAT16 is a bit-exact copy.
aclDataType slice_acl_dtype(NanoString dt) {
    if (dt == ns_int16) return ACL_FLOAT16;
    return get_dtype(dt);
}

aclScalar *make_bitcopy_value_scalar(NanoString dt, double val) {
    return make_value_scalar(dt, val);
}

aclScalar *make_identity_scalar(NanoString dt, NanoString reduce_op, bool bitcopy = false) {
    if (reduce_op == ns_add)
        return bitcopy ? make_bitcopy_value_scalar(dt, 0.0) : make_value_scalar(dt, 0.0);
    if (reduce_op == ns_multiply)
        return bitcopy ? make_bitcopy_value_scalar(dt, 1.0) : make_value_scalar(dt, 1.0);
    const bool is_max = (reduce_op == ns_maximum);
    if (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16) {
        const double v = is_max ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity();
        return bitcopy ? make_bitcopy_value_scalar(dt, v) : make_value_scalar(dt, v);
    }
    if (dt == ns_int64) {
        int64_t v = is_max ? std::numeric_limits<int64_t>::lowest()
                           : std::numeric_limits<int64_t>::max();
        return aclCreateScalar(&v, ACL_INT64);
    }
    if (dt == ns_int32) {
        int32_t v = is_max ? std::numeric_limits<int32_t>::lowest()
                           : std::numeric_limits<int32_t>::max();
        return aclCreateScalar(&v, ACL_INT32);
    }
    if (dt == ns_int16) {
        int16_t v = is_max ? std::numeric_limits<int16_t>::lowest()
                           : std::numeric_limits<int16_t>::max();
        return aclCreateScalar(&v, ACL_INT16);
    }
    if (dt == ns_int8) {
        int8_t v = is_max ? std::numeric_limits<int8_t>::lowest()
                          : std::numeric_limits<int8_t>::max();
        return aclCreateScalar(&v, ACL_INT8);
    }
    if (dt == ns_uint8) {
        uint8_t v = is_max ? std::numeric_limits<uint8_t>::lowest()
                           : std::numeric_limits<uint8_t>::max();
        return aclCreateScalar(&v, ACL_UINT8);
    }
    LOGf << "reindex_reduce(acl): unsupported identity dtype " << dt;
    return nullptr;
}

aclScalar *make_int_scalar(aclDataType dt, int64_t val) {
    if (dt == ACL_INT32) {
        int32_t v = static_cast<int32_t>(val);
        return aclCreateScalar(&v, ACL_INT32);
    }
    return aclCreateScalar(&val, ACL_INT64);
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
    INTERNAL_ASSERT(t != nullptr) << "reindex(acl): aclCreateTensor failed";
    return t;
}

void exec_aclnn(aclnnStatus ws_ret, const uint64_t &ws_size, aclOpExecutor *const &exec,
                AclExecFn launcher, const char *ctx) {
    USER_CHECK(ws_ret == ACL_SUCCESS)
        << "reindex(acl): " << ctx << " GetWorkspaceSize failed: "
        << acl_error_to_string(ws_ret);
    void *ws = ws_size > 0 ? mallocWorkSpace(ws_size) : nullptr;
    aclnnStatus run_ret = launcher(ws, ws_size, exec, aclstream);
    USER_CHECK(run_ret == ACL_SUCCESS)
        << "reindex(acl): " << ctx << " launch failed: "
        << acl_error_to_string(run_ret);
}

void maybe_sync() {
    if (runtime_device_state().sync_run) {
        auto sret = aclrtSynchronizeStream(aclstream);
        USER_CHECK(sret == ACL_SUCCESS)
            << "reindex(acl): aclrtSynchronizeStream failed: "
            << acl_error_to_string(sret);
    }
}

void fill_tensor_scalar(void *ptr, const std::vector<int64_t> &shape,
                        aclDataType dt, aclScalar *scalar) {
    const int64_t n = numel_of(shape);
    if (n <= 0) return;
    std::vector<int64_t> flat{n};
    TensorGuard dst(make_contig_tensor(flat, ptr, dt));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(aclnnInplaceFillScalarGetWorkspaceSize(dst.t, scalar, &ws, &exec),
               ws, exec, aclnnInplaceFillScalar, "InplaceFillScalar");
}

void zero_tensor(void *ptr, int64_t numel, aclDataType /*dt*/, size_t bytes) {
    if (bytes == 0 || numel <= 0) return;
    if (bytes >= 4096) {
        const bool use_f32 = ((bytes & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u);
        const int64_t count = use_f32 ? static_cast<int64_t>(bytes >> 2) : static_cast<int64_t>(bytes);
        const aclDataType zdt = use_f32 ? ACL_FLOAT : ACL_UINT8;
        std::vector<int64_t> flat{count};
        TensorGuard dst(make_contig_tensor(flat, ptr, zdt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnInplaceZeroGetWorkspaceSize(dst.t, &ws, &exec),
                   ws, exec, aclnnInplaceZero, "InplaceZero");
    } else {
        auto mret = aclrtMemsetAsync(ptr, bytes, 0, bytes, aclstream);
        USER_CHECK(mret == ACL_SUCCESS)
            << "reindex(acl): aclrtMemsetAsync failed: " << acl_error_to_string(mret);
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
    USER_CHECK(cret == ACL_SUCCESS) << "reindex(acl): CreateAclTensor failed";
    TensorGuard src(src_raw);
    TensorGuard dst(make_contig_tensor(shape, scratch.ptr, get_dtype(v->dtype())));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(syms().copy_ws(dst.t, src.t, &ws, &exec), ws, exec, syms().copy, "InplaceCopy");
    return scratch.ptr;
}

void copy_var_to_contig(Var *src_var, void *dst_ptr, const std::vector<int64_t> &shape) {
    const int64_t n = numel_of(shape);
    if (n <= 0) return;
    if (src_var->is_contiguous() && src_var->storage_offset_bytes == 0) {
        if (src_var->mem_ptr == dst_ptr) return;
        const size_t bytes = static_cast<size_t>(n) * src_var->dtype().dsize();
        auto ret = aclrtMemcpyAsync(dst_ptr, bytes, src_var->mem_ptr, bytes,
                                    ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
        USER_CHECK(ret == ACL_SUCCESS)
            << "reindex(acl): aclrtMemcpyAsync failed: " << acl_error_to_string(ret);
        return;
    }
    std::vector<int64_t> src_shape(src_var->shape.size());
    for (size_t i = 0; i < src_shape.size(); ++i) src_shape[i] = src_var->shape[i];
    aclTensor *src_raw = nullptr;
    auto cret = CreateAclTensor(src_shape, src_var->mem_ptr, src_var->size,
                                get_dtype(src_var->dtype()), &src_raw, false, src_var);
    USER_CHECK(cret == ACL_SUCCESS) << "reindex(acl): CreateAclTensor failed";
    TensorGuard src(src_raw);
    TensorGuard dst(make_contig_tensor(src_shape, dst_ptr, get_dtype(src_var->dtype())));
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    exec_aclnn(syms().copy_ws(dst.t, src.t, &ws, &exec), ws, exec, syms().copy, "InplaceCopy");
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

bool supported_data_dtype(NanoString dt, bool allow_bool) {
    if (dt == ns_bfloat16) return acl_soc_supports_bfloat16();
    if (dt == ns_bool) return allow_bool;
    return dt == ns_float32 || dt == ns_float16
        || dt == ns_int64 || dt == ns_int32
        || dt == ns_int16 || dt == ns_int8 || dt == ns_uint8;
}

bool supported_index_dtype(NanoString dt) {
    return dt == ns_int32 || dt == ns_int64 || dt == ns_int16 || dt == ns_int8 || dt == ns_uint8;
}

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && a < 0) --q;
    return q;
}

int64_t ceil_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && a > 0) ++q;
    return q;
}

// =========================================================================
// Symbolic expression parser for affine index formulas:
//   coef * i_{axis} + constant
// supporting +, -, *, unary +/-, parentheses, integer literals,
// i0..i{n-1}, xshape0..xshape{m-1}, yshape0..yshape{n-1}, XDIM, YDIM.
// =========================================================================
struct AffineTerm {
    bool valid = false;
    int var_axis = -1;   // -1 => pure constant
    int64_t coef = 0;
    int64_t constant = 0;
};

struct AffineParser {
    const std::string &s;
    size_t pos = 0;
    const NanoVector &x_shape;
    const NanoVector &y_shape;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    static bool add_overflow(int64_t a, int64_t b, int64_t &out) {
        return __builtin_add_overflow(a, b, &out);
    }
    static bool sub_overflow(int64_t a, int64_t b, int64_t &out) {
        return __builtin_sub_overflow(a, b, &out);
    }
    static bool mul_overflow(int64_t a, int64_t b, int64_t &out) {
        return __builtin_mul_overflow(a, b, &out);
    }

    static AffineTerm combine_add(const AffineTerm &a, const AffineTerm &b, int sign) {
        AffineTerm r;
        if (!a.valid || !b.valid) return r;
        int64_t bc = 0, bk = 0;
        if (sign < 0) {
            if (sub_overflow(0, b.coef, bc) || sub_overflow(0, b.constant, bk)) return r;
        } else {
            bc = b.coef;
            bk = b.constant;
        }
        if (add_overflow(a.constant, bk, r.constant)) return r;
        if (a.coef == 0) {
            r.var_axis = (bc == 0) ? -1 : b.var_axis;
            r.coef = bc;
        } else if (bc == 0) {
            r.var_axis = a.var_axis;
            r.coef = a.coef;
        } else if (a.var_axis == b.var_axis) {
            if (add_overflow(a.coef, bc, r.coef)) return r;
            r.var_axis = (r.coef == 0) ? -1 : a.var_axis;
        } else {
            return r; // > 1 distinct loop variable
        }
        r.valid = true;
        return r;
    }

    static AffineTerm combine_mul(const AffineTerm &a, const AffineTerm &b) {
        AffineTerm r;
        if (!a.valid || !b.valid) return r;
        if (a.coef != 0 && b.coef != 0) return r; // nonlinear
        if (a.coef == 0) {
            if (mul_overflow(a.constant, b.coef, r.coef)
                || mul_overflow(a.constant, b.constant, r.constant))
                return r;
            r.var_axis = (r.coef == 0) ? -1 : b.var_axis;
        } else {
            if (mul_overflow(a.coef, b.constant, r.coef)
                || mul_overflow(a.constant, b.constant, r.constant))
                return r;
            r.var_axis = (r.coef == 0) ? -1 : a.var_axis;
        }
        r.valid = true;
        return r;
    }

    AffineTerm parse_expr() {
        AffineTerm lhs = parse_term();
        if (!lhs.valid) return lhs;
        while (true) {
            skip_ws();
            if (pos >= s.size()) break;
            char c = s[pos];
            if (c != '+' && c != '-') break;
            ++pos;
            AffineTerm rhs = parse_term();
            if (!rhs.valid) return AffineTerm{};
            lhs = combine_add(lhs, rhs, c == '+' ? 1 : -1);
            if (!lhs.valid) return lhs;
        }
        return lhs;
    }

    AffineTerm parse_term() {
        AffineTerm lhs = parse_unary();
        if (!lhs.valid) return lhs;
        while (true) {
            skip_ws();
            if (pos >= s.size() || s[pos] != '*') break;
            ++pos;
            AffineTerm rhs = parse_unary();
            if (!rhs.valid) return AffineTerm{};
            lhs = combine_mul(lhs, rhs);
            if (!lhs.valid) return lhs;
        }
        return lhs;
    }

    AffineTerm parse_unary() {
        skip_ws();
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
            char c = s[pos++];
            AffineTerm sub = parse_unary();
            if (!sub.valid) return sub;
            if (c == '-') {
                AffineTerm zero;
                zero.valid = true;
                return combine_add(zero, sub, -1);
            }
            return sub;
        }
        return parse_primary();
    }

    static bool parse_nonneg_int(const std::string &str, size_t start, size_t end, int64_t &val) {
        if (start >= end) return false;
        int64_t v = 0;
        for (size_t i = start; i < end; ++i) {
            if (!std::isdigit(static_cast<unsigned char>(str[i]))) return false;
            int d = str[i] - '0';
            if (v > (std::numeric_limits<int64_t>::max() - d) / 10) return false;
            v = v * 10 + d;
        }
        val = v;
        return true;
    }

    AffineTerm parse_primary() {
        skip_ws();
        if (pos >= s.size()) return AffineTerm{};
        if (s[pos] == '(') {
            ++pos;
            AffineTerm inner = parse_expr();
            skip_ws();
            if (!inner.valid || pos >= s.size() || s[pos] != ')') return AffineTerm{};
            ++pos;
            return inner;
        }
        if (std::isdigit(static_cast<unsigned char>(s[pos]))) {
            size_t start = pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            int64_t v = 0;
            if (!parse_nonneg_int(s, start, pos, v)) return AffineTerm{};
            AffineTerm r;
            r.valid = true;
            r.constant = v;
            return r;
        }
        if (std::isalpha(static_cast<unsigned char>(s[pos])) || s[pos] == '_') {
            size_t start = pos;
            while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_'))
                ++pos;
            std::string ident = s.substr(start, pos - start);
            AffineTerm r;
            if (ident == "XDIM") {
                r.valid = true;
                r.constant = static_cast<int64_t>(x_shape.size());
                return r;
            }
            if (ident == "YDIM") {
                r.valid = true;
                r.constant = static_cast<int64_t>(y_shape.size());
                return r;
            }
            if (ident.size() >= 2 && ident[0] == 'i') {
                int64_t idx = -1;
                if (parse_nonneg_int(ident, 1, ident.size(), idx)
                    && idx >= 0 && idx < static_cast<int64_t>(y_shape.size())) {
                    r.valid = true;
                    r.var_axis = static_cast<int>(idx);
                    r.coef = 1;
                    return r;
                }
            }
            if (ident.size() > 6 && ident.compare(0, 6, "xshape") == 0) {
                int64_t idx = -1;
                if (parse_nonneg_int(ident, 6, ident.size(), idx)
                    && idx >= 0 && idx < static_cast<int64_t>(x_shape.size())) {
                    r.valid = true;
                    r.constant = x_shape[static_cast<size_t>(idx)];
                    return r;
                }
            }
            if (ident.size() > 6 && ident.compare(0, 6, "yshape") == 0) {
                int64_t idx = -1;
                if (parse_nonneg_int(ident, 6, ident.size(), idx)
                    && idx >= 0 && idx < static_cast<int64_t>(y_shape.size())) {
                    r.valid = true;
                    r.constant = y_shape[static_cast<size_t>(idx)];
                    return r;
                }
            }
            return AffineTerm{};
        }
        return AffineTerm{};
    }
};

AffineTerm parse_affine(const std::string &expr, const NanoVector &x_shape, const NanoVector &y_shape) {
    AffineParser p{expr, 0, x_shape, y_shape};
    AffineTerm r = p.parse_expr();
    p.skip_ws();
    if (!r.valid || p.pos != expr.size()) return AffineTerm{};
    return r;
}

// Parse `@e0(arg0, arg1, ...)` where each arg is either an axis `i{k}` or a
// non-negative integer constant (e.g. `@e0(1, i0)` in sparse/coo.py).
struct ExtraCall {
    bool valid = false;
    struct Arg {
        bool is_axis = false;
        int64_t value = 0; // axis index if is_axis, else constant coordinate
    };
    std::vector<Arg> args;
};

ExtraCall parse_extra0_call(const std::string &raw, int y_ndim, const NanoVector &e0_shape) {
    ExtraCall out;
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) s.push_back(c);
    }
    while (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
        int depth = 0;
        bool wraps_all = true;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            if (s[i] == '(') ++depth;
            else if (s[i] == ')') {
                --depth;
                if (depth == 0) { wraps_all = false; break; }
            }
        }
        if (wraps_all) s = s.substr(1, s.size() - 2);
        else break;
    }
    if (s.size() < 5 || s.compare(0, 4, "@e0(") != 0 || s.back() != ')') return out;
    std::string body = s.substr(4, s.size() - 5);
    if (body.empty()) return out;

    size_t start = 0;
    while (start <= body.size()) {
        size_t comma = body.find(',', start);
        std::string tok = (comma == std::string::npos)
            ? body.substr(start) : body.substr(start, comma - start);
        if (tok.empty()) return ExtraCall{};
        ExtraCall::Arg arg;
        if (tok[0] == 'i' && tok.size() >= 2) {
            int64_t ax = -1;
            if (!AffineParser::parse_nonneg_int(tok, 1, tok.size(), ax)
                || ax < 0 || ax >= y_ndim)
                return ExtraCall{};
            arg.is_axis = true;
            arg.value = ax;
        } else {
            int64_t c = -1;
            if (!AffineParser::parse_nonneg_int(tok, 0, tok.size(), c))
                return ExtraCall{};
            arg.is_axis = false;
            arg.value = c;
        }
        out.args.push_back(arg);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (out.args.size() != e0_shape.size()) return ExtraCall{};
    for (size_t k = 0; k < out.args.size(); ++k) {
        if (!out.args[k].is_axis) {
            if (out.args[k].value < 0 || out.args[k].value >= e0_shape[k])
                return ExtraCall{};
        }
    }
    out.valid = true;
    return out;
}

// =========================================================================
// Plan structures for ReindexOp and ReindexReduceOp
// =========================================================================
enum class LowerKind {
    None,
    Affine,
    GatherSameRank,  // XDIM == YDIM, @e0(i0..i{n-1}) at target_dim
    GatherSelect,    // @e0(i_{d0}..i_{d0+r-1}) replacing target_dim
};

struct AffineAxisPlan {
    int64_t coef = 0;
    int64_t constant = 0;
    int y_axis = -1; // loop axis in y_shape (or -1 if constant)
    // Valid y range [i_min, i_max] (inclusive) where 0 <= coef*i + constant < x_len
    int64_t i_min = 0;
    int64_t i_max = -1;
    int64_t x_low = 0;
    int64_t x_high = 0;
    bool all_overflow = false;
};

struct ReindexPlan {
    LowerKind kind = LowerKind::None;
    bool all_overflow = false;
    // Affine
    std::vector<AffineAxisPlan> axes;
    bool has_slice = false;
    bool has_const_axis = false;
    bool has_flip = false;
    bool has_pad = false;
    bool has_permute = false;
    bool has_broadcast = false;
    std::vector<int64_t> perm;
    // Gather / Scatter
    int target_dim = -1;
    ExtraCall extra_call;
    bool needs_e0_slice = false; // true if extra_call has constant coords
    std::vector<int> e0_axis_dims; // which y axes appear in @e0(...)
};

bool analyze_affine_mapping(
    const NanoVector &x_shape,
    const NanoVector &y_shape,
    const std::vector<std::string> &indexes,
    bool wrap_neg,
    bool require_unit_stride,
    ReindexPlan &plan,
    std::string &reason
) {
    const int x_ndim = static_cast<int>(x_shape.size());
    const int y_ndim = static_cast<int>(y_shape.size());
    if (x_ndim <= 0 || x_ndim > 8 || y_ndim <= 0 || y_ndim > 8) {
        reason = "rank out of [1, 8] for ACL affine lowering";
        return false;
    }
    if (static_cast<int>(indexes.size()) != x_ndim) {
        reason = "indexes count mismatch";
        return false;
    }
    plan.axes.assign(x_ndim, AffineAxisPlan{});
    std::vector<int> y_axis_owner(y_ndim, -1);

    for (int d = 0; d < x_ndim; ++d) {
        AffineTerm term = parse_affine(indexes[d], x_shape, y_shape);
        if (!term.valid) {
            reason = "non-affine index expression: " + indexes[d];
            return false;
        }
        auto &ap = plan.axes[d];
        ap.coef = term.coef;
        ap.constant = term.constant;
        ap.y_axis = term.var_axis;
        const int64_t x_len = x_shape[d];
        if (x_len <= 0) {
            ap.all_overflow = true;
            plan.all_overflow = true;
            continue;
        }
        if (ap.coef == 0) {
            int64_t c = ap.constant;
            if (wrap_neg && c < 0) c += x_len;
            if (c < 0 || c >= x_len) {
                ap.all_overflow = true;
                plan.all_overflow = true;
            } else {
                ap.constant = c;
                ap.x_low = c;
                ap.x_high = c;
                plan.has_const_axis = true;
                if (x_len != 1) plan.has_slice = true;
            }
            continue;
        }
        if (y_axis_owner[ap.y_axis] != -1) {
            reason = "multiple input dims reference the same loop axis";
            return false;
        }
        y_axis_owner[ap.y_axis] = d;
        if (require_unit_stride && ap.coef != 1 && ap.coef != -1) {
            reason = "reindex_reduce affine lowering requires unit stride";
            return false;
        }
        const int64_t y_len = y_shape[ap.y_axis];
        if (y_len <= 0) {
            ap.all_overflow = true;
            plan.all_overflow = true;
            continue;
        }
        // Handle wrap_neg safely only when all values share a non-crossing sign.
        if (wrap_neg) {
            int64_t v0 = ap.constant;
            int64_t v1 = 0;
            if (__builtin_mul_overflow(ap.coef, y_len - 1, &v1)
                || __builtin_add_overflow(v1, ap.constant, &v1)) {
                reason = "affine index arithmetic overflow";
                return false;
            }
            int64_t vmin = std::min(v0, v1);
            int64_t vmax = std::max(v0, v1);
            if (vmax < 0) {
                if (__builtin_add_overflow(ap.constant, x_len, &ap.constant)) {
                    reason = "wrap_neg constant overflow";
                    return false;
                }
            } else if (vmin < 0) {
                reason = "wrap_neg affine expression crosses zero";
                return false;
            }
        }

        // Solve 0 <= coef * i + constant <= x_len - 1 for i in [0, y_len - 1]
        int64_t imin = 0;
        int64_t imax = y_len - 1;
        if (ap.coef > 0) {
            int64_t s = ap.coef;
            int64_t num_lo = 0, num_hi = 0;
            if (__builtin_sub_overflow(0, ap.constant, &num_lo)
                || __builtin_sub_overflow(x_len - 1, ap.constant, &num_hi)) {
                reason = "affine range overflow";
                return false;
            }
            imin = std::max<int64_t>(0, ceil_div(num_lo, s));
            imax = std::min<int64_t>(y_len - 1, floor_div(num_hi, s));
            if (imin > imax) {
                ap.all_overflow = true;
                plan.all_overflow = true;
            } else {
                ap.i_min = imin;
                ap.i_max = imax;
                ap.x_low = s * imin + ap.constant;
                ap.x_high = s * imax + ap.constant;
                if (ap.x_low != 0 || ap.x_high + 1 != x_len || s != 1)
                    plan.has_slice = true;
                if (imin > 0 || imax < y_len - 1)
                    plan.has_pad = true;
            }
        } else {
            int64_t s = -ap.coef; // s > 0
            int64_t num_lo = 0;
            if (__builtin_sub_overflow(ap.constant, x_len - 1, &num_lo)) {
                reason = "affine range overflow";
                return false;
            }
            imin = std::max<int64_t>(0, ceil_div(num_lo, s));
            imax = std::min<int64_t>(y_len - 1, floor_div(ap.constant, s));
            if (imin > imax) {
                ap.all_overflow = true;
                plan.all_overflow = true;
            } else {
                ap.i_min = imin;
                ap.i_max = imax;
                ap.x_high = ap.constant - s * imin;
                ap.x_low = ap.constant - s * imax;
                plan.has_flip = true;
                if (ap.x_low != 0 || ap.x_high + 1 != x_len || s != 1)
                    plan.has_slice = true;
                if (imin > 0 || imax < y_len - 1)
                    plan.has_pad = true;
            }
        }
    }

    // Check broadcast / unreferenced y axes and permutation order
    std::vector<int> kept_y_axes;
    for (int d = 0; d < x_ndim; ++d) {
        if (plan.axes[d].coef != 0) kept_y_axes.push_back(plan.axes[d].y_axis);
    }
    if (static_cast<int>(kept_y_axes.size()) < y_ndim)
        plan.has_broadcast = true;
    for (size_t k = 1; k < kept_y_axes.size(); ++k) {
        if (kept_y_axes[k] < kept_y_axes[k - 1]) {
            plan.has_permute = true;
            break;
        }
    }
    plan.kind = LowerKind::Affine;
    return true;
}

bool analyze_single_extra_mapping(
    const NanoVector &x_shape,
    const NanoVector &y_shape,
    const std::vector<std::string> &indexes,
    Var *e0,
    ReindexPlan &plan,
    std::string &reason
) {
    const int x_ndim = static_cast<int>(x_shape.size());
    const int y_ndim = static_cast<int>(y_shape.size());
    if (x_ndim <= 0 || x_ndim > 8 || y_ndim <= 0 || y_ndim > 8) {
        reason = "rank out of [1, 8] for ACL gather/scatter lowering";
        return false;
    }
    if (e0->shape.size() == 0 || e0->shape.size() > 8) {
        reason = "index extra rank out of [1, 8]";
        return false;
    }
    if (!supported_index_dtype(e0->dtype())) {
        reason = "unsupported index extra dtype: " + std::string(e0->dtype().to_cstring());
        return false;
    }

    int target_dim = -1;
    ExtraCall call;
    for (int d = 0; d < x_ndim; ++d) {
        ExtraCall c = parse_extra0_call(indexes[d], y_ndim, e0->shape);
        if (c.valid) {
            if (target_dim != -1) {
                reason = "multiple axes reference @e0";
                return false;
            }
            target_dim = d;
            call = std::move(c);
        }
    }
    if (target_dim == -1) {
        reason = "extra @e0 expression is not a direct gather/scatter pattern";
        return false;
    }

    // Collect loop axes referenced inside @e0(...)
    std::vector<int> e0_axes;
    bool has_const = false;
    for (size_t k = 0; k < call.args.size(); ++k) {
        if (call.args[k].is_axis) {
            int ax = static_cast<int>(call.args[k].value);
            if (y_shape[ax] != e0->shape[k]) {
                reason = "@e0 shape mismatch with output axis";
                return false;
            }
            e0_axes.push_back(ax);
        } else {
            has_const = true;
        }
    }
    if (e0_axes.empty()) {
        reason = "@e0 with only constant coords is not lowered";
        return false;
    }
    // Verify distinct axes in @e0(...)
    {
        std::vector<int> sorted = e0_axes;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            reason = "@e0 repeats a loop axis";
            return false;
        }
    }

    // Check Pattern G1: Rank-preserving gather/scatter
    //   XDIM == YDIM, @e0(i0, i1, ..., i{n-1}) (possibly with constant leading coords),
    //   indexes[d] == i_d and y_shape[d] == x_shape[d] for all d != target_dim.
    if (x_ndim == y_ndim && static_cast<int>(e0_axes.size()) == y_ndim) {
        bool is_g1 = true;
        for (int k = 0; k < y_ndim; ++k) {
            if (e0_axes[k] != k) { is_g1 = false; break; }
        }
        if (is_g1) {
            for (int d = 0; d < x_ndim; ++d) {
                if (d == target_dim) continue;
                AffineTerm t = parse_affine(indexes[d], x_shape, y_shape);
                if (!t.valid || t.coef != 1 || t.constant != 0 || t.var_axis != d
                    || y_shape[d] != x_shape[d]) {
                    is_g1 = false;
                    break;
                }
            }
        }
        if (is_g1) {
            plan.kind = LowerKind::GatherSameRank;
            plan.target_dim = target_dim;
            plan.extra_call = std::move(call);
            plan.needs_e0_slice = has_const;
            plan.e0_axis_dims = std::move(e0_axes);
            return true;
        }
    }

    // Check Pattern G2: Axis-replacing index_select / index_add
    //   e0_axes == [target_dim, target_dim+1, ..., target_dim+R-1]
    //   indexes[d] == i_d (d < target_dim), y_shape[d] == x_shape[d]
    //   indexes[d] == i_{d + R - 1} (d > target_dim), y_shape[d + R - 1] == x_shape[d]
    const int r = static_cast<int>(e0_axes.size());
    if (y_ndim == x_ndim + r - 1) {
        bool is_g2 = true;
        for (int k = 0; k < r; ++k) {
            if (e0_axes[k] != target_dim + k) { is_g2 = false; break; }
        }
        if (is_g2) {
            for (int d = 0; d < x_ndim; ++d) {
                if (d == target_dim) continue;
                int expected_y = (d < target_dim) ? d : (d + r - 1);
                AffineTerm t = parse_affine(indexes[d], x_shape, y_shape);
                if (!t.valid || t.coef != 1 || t.constant != 0
                    || t.var_axis != expected_y || y_shape[expected_y] != x_shape[d]) {
                    is_g2 = false;
                    break;
                }
            }
        }
        if (is_g2) {
            plan.kind = LowerKind::GatherSelect;
            plan.target_dim = target_dim;
            plan.extra_call = std::move(call);
            plan.needs_e0_slice = has_const;
            plan.e0_axis_dims = std::move(e0_axes);
            return true;
        }
    }

    reason = "single-extra index pattern is not a standard gather/index_select shape";
    return false;
}

// =========================================================================
// Shared device helpers for index extraction + wrap_neg + OOB mask + clamp
// =========================================================================
struct SanitizedIndex {
    ScopedDeviceScratch idx_storage;
    ScopedDeviceScratch oob_storage;
    void *safe_idx_ptr = nullptr;
    void *oob_ptr = nullptr; // ACL_BOOL buffer with same numel as idx_shape
    aclDataType idx_dt = ACL_INT64;
    std::vector<int64_t> idx_shape;
};

void prepare_sanitized_index(
    Var *e0,
    const ExtraCall &call,
    bool needs_e0_slice,
    int64_t dim_len,
    bool wrap_neg,
    Allocator *alloc,
    SanitizedIndex &out,
    bool widen
) {
    const auto &s = syms();
    ScopedDeviceScratch e0_contig_guard;
    void *e0_ptr = ensure_contiguous(e0, e0_contig_guard, alloc, "reindex_e0_contig");
    std::vector<int64_t> e0_full_shape(e0->shape.size());
    for (size_t i = 0; i < e0_full_shape.size(); ++i) e0_full_shape[i] = e0->shape[i];

    // Step 1: If @e0 had constant coordinates (e.g. @e0(1, i0)), slice them out.
    ScopedDeviceScratch sliced_guard;
    void *raw_ptr = e0_ptr;
    std::vector<int64_t> cur_shape;
    if (needs_e0_slice) {
        std::vector<int64_t> starts, ends, axes, steps, sliced_shape;
        for (size_t k = 0; k < call.args.size(); ++k) {
            if (!call.args[k].is_axis) {
                starts.push_back(call.args[k].value);
                ends.push_back(call.args[k].value + 1);
                axes.push_back(static_cast<int64_t>(k));
                steps.push_back(1);
                sliced_shape.push_back(1);
            } else {
                sliced_shape.push_back(e0_full_shape[k]);
                cur_shape.push_back(e0_full_shape[k]);
            }
        }
        const int64_t sliced_n = numel_of(cur_shape);
        sliced_guard.init(alloc, static_cast<size_t>(sliced_n) * e0->dtype().dsize(), "reindex_e0_slice");
        TensorGuard src(make_contig_tensor(e0_full_shape, e0_ptr, get_dtype(e0->dtype())));
        TensorGuard dst(make_contig_tensor(sliced_shape, sliced_guard.ptr, get_dtype(e0->dtype())));
        IntArrayGuard st_a(aclCreateIntArray(starts.data(), starts.size()));
        IntArrayGuard en_a(aclCreateIntArray(ends.data(), ends.size()));
        IntArrayGuard ax_a(aclCreateIntArray(axes.data(), axes.size()));
        IntArrayGuard sp_a(aclCreateIntArray(steps.data(), steps.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.slice_v2_ws(src.t, st_a.a, en_a.a, ax_a.a, sp_a.a, dst.t, &ws, &exec),
                   ws, exec, s.slice_v2, "SliceV2(e0)");
        raw_ptr = sliced_guard.ptr;
    } else {
        cur_shape = e0_full_shape;
    }

    out.idx_shape = cur_shape;
    const int64_t n = numel_of(cur_shape);
    std::vector<int64_t> flat{n};
    if (n <= 0) {
        out.idx_dt = (e0->dtype() == ns_int32 && !widen) ? ACL_INT32 : ACL_INT64;
        return;
    }

    // Step 2: Ensure index dtype is INT32 or INT64.
    ScopedDeviceScratch cast_guard;
    aclDataType idt = ACL_INT64;
    size_t elem_bytes = 8;
    void *idx_cur = raw_ptr;
    if (e0->dtype() == ns_int32 && !widen) {
        idt = ACL_INT32;
        elem_bytes = 4;
    } else if (e0->dtype() == ns_int64) {
        idt = ACL_INT64;
        elem_bytes = 8;
    } else {
        idt = ACL_INT64;
        elem_bytes = 8;
        cast_guard.init(alloc, static_cast<size_t>(n) * elem_bytes, "reindex_idx_cast");
        cast_buf(raw_ptr, get_dtype(e0->dtype()), cast_guard.ptr, ACL_INT64, flat);
        idx_cur = cast_guard.ptr;
    }
    out.idx_dt = idt;

    // Step 3: Optional wrap_neg (if idx < 0: idx += dim_len)
    ScopedDeviceScratch wrapped_guard;
    ScopedDeviceScratch neg_mask_guard;
    ScopedDeviceScratch added_guard;
    if (wrap_neg) {
        neg_mask_guard.init(alloc, static_cast<size_t>(n), "reindex_neg_mask");
        added_guard.init(alloc, static_cast<size_t>(n) * elem_bytes, "reindex_idx_added");
        wrapped_guard.init(alloc, static_cast<size_t>(n) * elem_bytes, "reindex_idx_wrapped");
        TensorGuard idx_t(make_contig_tensor(flat, idx_cur, idt));
        TensorGuard neg_t(make_contig_tensor(flat, neg_mask_guard.ptr, ACL_BOOL));
        TensorGuard add_t(make_contig_tensor(flat, added_guard.ptr, idt));
        TensorGuard wrp_t(make_contig_tensor(flat, wrapped_guard.ptr, idt));
        ScalarGuard zero_s(make_int_scalar(idt, 0));
        ScalarGuard one_s(make_int_scalar(idt, 1));
        ScalarGuard len_s(make_int_scalar(idt, dim_len));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.lt_scalar_ws(idx_t.t, zero_s.s, neg_t.t, &ws, &exec),
                   ws, exec, s.lt_scalar, "LtScalar(wrap_neg)");
        exec_aclnn(aclnnAddsGetWorkspaceSize(idx_t.t, len_s.s, one_s.s, add_t.t, &ws, &exec),
                   ws, exec, aclnnAdds, "Adds(wrap_neg)");
        exec_aclnn(aclnnSWhereGetWorkspaceSize(neg_t.t, add_t.t, idx_t.t, wrp_t.t, &ws, &exec),
                   ws, exec, aclnnSWhere, "SWhere(wrap_neg)");
        idx_cur = wrapped_guard.ptr;
    }

    // Step 4: Compute OOB mask = (idx < 0) | (idx >= dim_len)
    ScopedDeviceScratch lt0_guard;
    ScopedDeviceScratch geL_guard;
    lt0_guard.init(alloc, static_cast<size_t>(n), "reindex_lt0");
    geL_guard.init(alloc, static_cast<size_t>(n), "reindex_geL");
    out.oob_storage.init(alloc, static_cast<size_t>(n), "reindex_oob");
    out.oob_ptr = out.oob_storage.ptr;

    {
        TensorGuard idx_t(make_contig_tensor(flat, idx_cur, idt));
        TensorGuard lt0_t(make_contig_tensor(flat, lt0_guard.ptr, ACL_BOOL));
        TensorGuard geL_t(make_contig_tensor(flat, geL_guard.ptr, ACL_BOOL));
        TensorGuard oob_t(make_contig_tensor(flat, out.oob_ptr, ACL_BOOL));
        ScalarGuard zero_s(make_int_scalar(idt, 0));
        ScalarGuard len_s(make_int_scalar(idt, dim_len));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.lt_scalar_ws(idx_t.t, zero_s.s, lt0_t.t, &ws, &exec),
                   ws, exec, s.lt_scalar, "LtScalar(oob)");
        exec_aclnn(s.ge_scalar_ws(idx_t.t, len_s.s, geL_t.t, &ws, &exec),
                   ws, exec, s.ge_scalar, "GeScalar(oob)");
        exec_aclnn(s.logical_or_ws(lt0_t.t, geL_t.t, oob_t.t, &ws, &exec),
                   ws, exec, s.logical_or, "LogicalOr(oob)");
    }

    // Step 5: Clamp safe index to [0, dim_len - 1]
    out.idx_storage.init(alloc, static_cast<size_t>(n) * elem_bytes, "reindex_safe_idx");
    out.safe_idx_ptr = out.idx_storage.ptr;
    {
        TensorGuard idx_t(make_contig_tensor(flat, idx_cur, idt));
        TensorGuard safe_t(make_contig_tensor(flat, out.safe_idx_ptr, idt));
        ScalarGuard lo_s(make_int_scalar(idt, 0));
        ScalarGuard hi_s(make_int_scalar(idt, dim_len - 1));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnClampGetWorkspaceSize(idx_t.t, lo_s.s, hi_s.s, safe_t.t, &ws, &exec),
                   ws, exec, aclnnClamp, "Clamp(safe_idx)");
    }
}


// reindex_var generates one direct coordinate per input axis. Accept only
// that mapping: arbitrary symbolic expressions need their own bounds rules.
template <class OpT>
std::string plan_coordinate_select(const OpT *op, ReindexPlan &plan) {
    const auto &coords = op->extras;
    const auto &shape = op->y->shape;
    if (op->check_bounds || coords.size() != op->x->shape.size() ||
        coords.size() != op->indexes.size() || !shape.size())
        return "expected one unchecked reindex coordinate per input axis";
    const auto &s = syms();
    if (!s.lt_scalar_ws || !s.lt_scalar || !s.ge_scalar_ws || !s.ge_scalar ||
        !s.logical_or_ws || !s.logical_or || !s.masked_fill_ws || !s.masked_fill)
        return "required ACL indexing helper symbols unavailable";

    std::string args = "(";
    for (size_t d = 0; d < shape.size(); ++d)
        args += (d ? ",i" : "i") + std::to_string(d);
    args += ")";
    for (size_t d = 0; d < coords.size(); ++d) {
        if (!coords[d] || !supported_index_dtype(coords[d]->dtype()) ||
            coords[d]->shape != shape || op->indexes[d] != "@e" + std::to_string(d) + args)
            return "expected equal-shaped direct integer reindex coordinates";
    }
    plan.kind = LowerKind::GatherSelect;
    plan.target_dim = 0;
    return {};
}

// Flatten logical coordinates only after per-axis sanitization. For example,
// (i, -1) must not silently select the last element of the preceding row.
template <class OpT>
void prepare_gather_index(const OpT *op, const ReindexPlan &plan, Allocator *alloc,
                          std::vector<int64_t> &x_shape, SanitizedIndex &out) {
    const auto &coords = op->extras;
    SanitizedIndex temp;
    auto *src = &out, *dst = &temp;
    // Alternate the two scratch buffers so the last result is owned by out.
    if (coords.size() % 2 == 0) std::swap(src, dst);
    prepare_sanitized_index(coords[0], plan.extra_call, plan.needs_e0_slice,
                            x_shape[plan.target_dim], op->wrap_neg, alloc, *src,
                            coords.size() > 1);
    if (coords.size() == 1) return;

    const auto &s = syms();
    const int64_t n = op->y->num;
    const std::vector<int64_t> flat{n};
    dst->idx_shape = src->idx_shape;
    dst->idx_storage.init(alloc, n * sizeof(int64_t), "reindex_offset");
    dst->oob_storage.init(alloc, n, "reindex_any_oob");
    dst->safe_idx_ptr = dst->idx_storage.ptr;
    dst->oob_ptr = dst->oob_storage.ptr;
    for (size_t d = 1; d < coords.size(); ++d) {
        SanitizedIndex axis;
        prepare_sanitized_index(coords[d], plan.extra_call, false, x_shape[d],
                                op->wrap_neg, alloc, axis, true);
        // Row-major offset = coordinate[d] + width[d] * preceding offset.
        TensorGuard coord(make_contig_tensor(flat, axis.safe_idx_ptr, ACL_INT64));
        TensorGuard prev(make_contig_tensor(flat, src->safe_idx_ptr, ACL_INT64));
        TensorGuard next(make_contig_tensor(flat, dst->safe_idx_ptr, ACL_INT64));
        ScalarGuard width(make_int_scalar(ACL_INT64, x_shape[d]));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        auto ret = aclnnAddGetWorkspaceSize(coord.t, prev.t, width.s, next.t, &ws, &exec);
        exec_aclnn(ret, ws, exec, aclnnAdd, "Add(reindex offset)");

        TensorGuard bad(make_contig_tensor(flat, axis.oob_ptr, ACL_BOOL));
        TensorGuard old_mask(make_contig_tensor(flat, src->oob_ptr, ACL_BOOL));
        TensorGuard new_mask(make_contig_tensor(flat, dst->oob_ptr, ACL_BOOL));
        ret = s.logical_or_ws(bad.t, old_mask.t, new_mask.t, &ws, &exec);
        exec_aclnn(ret, ws, exec, s.logical_or, "LogicalOr(reindex bounds)");
        std::swap(src, dst);
    }
    x_shape.assign(1, op->x->num);
}

// =========================================================================
// Native Ascend C AIV Scatter Max / Min Kernels (CANN 9.1 aclnnScatterMax/Min
// are unconfigured for Ascend 910B and fail with EZ1009).
//
// Two race-free, UB-tiled kernels compiled once and cached via ccec:
//   - G1: out[M, L], idx[M, K] (int64), src[M, K] -> partitions (m, l_tile)
//   - G2: out[L, D], idx[K] (int64), src[K, D]    -> partitions (l_tile, d_tile),
//         256-bit SIMD AscendC::Max/Min across d_tile
// =========================================================================
using ScatterG1LaunchFn = void (*)(
    void *out_ptr, void *idx_ptr, void *src_ptr,
    uint32_t M, uint32_t L, uint32_t K,
    uint32_t init_bits, uint32_t bd, void *stream);

using ScatterG2LaunchFn = void (*)(
    void *out_ptr, void *idx_ptr, void *src_ptr,
    uint32_t L, uint32_t K, uint32_t D,
    uint32_t init_bits, uint32_t bd, void *stream);

std::string build_scatter_g1_ascendc_src(bool is_max, bool is_int32) {
    const char *CT = is_int32 ? "int32_t" : "float";
    const char *CMP = is_max ? ">" : "<";
    std::string src;
    src += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    src += "constexpr uint32_t LTILE = 8192;\n";
    src += "constexpr uint32_t KTILE = 1024;\n\n";
    src += "extern \"C\" __global__ __aicore__ void jt_scatter_g1_kernel(\n";
    src += "    GM_ADDR go, GM_ADDR gi, GM_ADDR gs,\n";
    src += "    uint32_t M, uint32_t L, uint32_t K, uint32_t init_bits)\n{\n";
    src += "    uint32_t blocks = GetBlockNum();\n";
    src += "    uint32_t bid = GetBlockIdx();\n";
    src += "    uint32_t n_l = (L + LTILE - 1) / LTILE;\n";
    src += "    uint32_t total_tiles = M * n_l;\n";
    src += "    if (bid >= total_tiles) return;\n";
    if (is_int32) {
        src += "    int32_t init_val = (int32_t)init_bits;\n";
    } else {
        src += "    union { uint32_t u; float f; } cvt; cvt.u = init_bits;\n";
        src += "    float init_val = cvt.f;\n";
    }
    src += "    TPipe pipe;\n";
    src += "    TBuf<QuePosition::VECCALC> b_acc, b_idx, b_src;\n";
    src += "    pipe.InitBuffer(b_acc, LTILE * 4);\n";
    src += "    pipe.InitBuffer(b_idx, KTILE * 8);\n";
    src += "    pipe.InitBuffer(b_src, KTILE * 4);\n";
    src += std::string("    LocalTensor<") + CT + "> acc = b_acc.Get<" + CT + ">();\n";
    src += "    LocalTensor<int64_t> idx_ub = b_idx.Get<int64_t>();\n";
    src += std::string("    LocalTensor<") + CT + "> src_ub = b_src.Get<" + CT + ">();\n";
    src += std::string("    GlobalTensor<") + CT + "> gm_o, gm_s;\n";
    src += "    GlobalTensor<int64_t> gm_i;\n";
    src += "    gm_o.SetGlobalBuffer((__gm__ " + std::string(CT) + "*)go);\n";
    src += "    gm_i.SetGlobalBuffer((__gm__ int64_t*)gi);\n";
    src += "    gm_s.SetGlobalBuffer((__gm__ " + std::string(CT) + "*)gs);\n\n";
    src += "    for (uint32_t tid = bid; tid < total_tiles; tid += blocks) {\n";
    src += "        uint32_t m = tid / n_l;\n";
    src += "        uint32_t lb = tid - m * n_l;\n";
    src += "        uint32_t l0 = lb * LTILE;\n";
    src += "        uint32_t lc = (L - l0) < LTILE ? (L - l0) : LTILE;\n";
    src += "        uint32_t lc_al = (lc + 7u) & ~7u;\n";
    src += "        Duplicate(acc, init_val, lc_al);\n";
    src += "        PipeBarrier<PIPE_ALL>();\n";
    src += "        uint64_t in_base = (uint64_t)m * (uint64_t)K;\n";
    src += "        for (uint32_t k0 = 0; k0 < K; k0 += KTILE) {\n";
    src += "            uint32_t kc = (K - k0) < KTILE ? (K - k0) : KTILE;\n";
    src += "            DataCopyExtParams ep_i{1, kc * 8u, 0, 0, 0};\n";
    src += "            DataCopyPadExtParams<int64_t> pp_i{false, 0, 0, 0};\n";
    src += "            DataCopyPad(idx_ub, gm_i[in_base + k0], ep_i, pp_i);\n";
    src += "            DataCopyExtParams ep_s{1, kc * 4u, 0, 0, 0};\n";
    src += std::string("            DataCopyPadExtParams<") + CT + "> pp_s{false, 0, 0, 0};\n";
    src += "            DataCopyPad(src_ub, gm_s[in_base + k0], ep_s, pp_s);\n";
    src += "            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);\n";
    src += "            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);\n";
    src += "            for (uint32_t j = 0; j < kc; ++j) {\n";
    src += "                int64_t dst = idx_ub.GetValue(j);\n";
    src += "                if (dst >= (int64_t)l0 && dst < (int64_t)(l0 + lc)) {\n";
    src += "                    uint32_t off = (uint32_t)(dst - (int64_t)l0);\n";
    src += std::string("                    ") + CT + " v = src_ub.GetValue(j);\n";
    src += std::string("                    ") + CT + " cur = acc.GetValue(off);\n";
    if (is_int32) {
        src += std::string("                    if (v ") + CMP + " cur) acc.SetValue(off, v);\n";
    } else {
        src += std::string("                    if (cur == cur && (v != v || v ") + CMP + " cur)) acc.SetValue(off, v);\n";
    }
    src += "                }\n";
    src += "            }\n";
    src += "            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);\n";
    src += "            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);\n";
    src += "        }\n";
    src += "        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);\n";
    src += "        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);\n";
    src += "        DataCopyExtParams ep_o{1, lc * 4u, 0, 0, 0};\n";
    src += "        DataCopyPad(gm_o[(uint64_t)m * (uint64_t)L + l0], acc, ep_o);\n";
    src += "        PipeBarrier<PIPE_ALL>();\n";
    src += "    }\n}\n\n";
    src += "extern \"C\" void jt_scatter_g1_launch(void* o, void* i, void* s, uint32_t M, uint32_t L, uint32_t K, uint32_t init_bits, uint32_t bd, void* stream)\n{\n";
    src += "    jt_scatter_g1_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)o, (GM_ADDR)i, (GM_ADDR)s, M, L, K, init_bits);\n}\n";
    return src;
}

std::string build_scatter_g2_ascendc_src(bool is_max, bool is_int32) {
    const char *CT = is_int32 ? "int32_t" : "float";
    const char *VEC_OP = is_max ? "Max" : "Min";
    std::string src;
    src += "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n";
    src += "constexpr uint32_t DTILE = 2048;\n";
    src += "constexpr uint32_t ACC_ELEMS = 16384;\n";
    src += "constexpr uint32_t KTILE = 1024;\n\n";
    src += "extern \"C\" __global__ __aicore__ void jt_scatter_g2_kernel(\n";
    src += "    GM_ADDR go, GM_ADDR gi, GM_ADDR gs,\n";
    src += "    uint32_t L, uint32_t K, uint32_t D, uint32_t init_bits)\n{\n";
    src += "    uint32_t blocks = GetBlockNum();\n";
    src += "    uint32_t bid = GetBlockIdx();\n";
    src += "    uint32_t n_d = (D + DTILE - 1) / DTILE;\n";
    src += "    uint32_t d_cap = D < DTILE ? D : DTILE;\n";
    src += "    uint32_t d_cap_al = (d_cap + 7u) & ~7u;\n";
    src += "    uint32_t l_tile = ACC_ELEMS / d_cap_al;\n";
    src += "    if (l_tile < 1u) l_tile = 1u;\n";
    src += "    if (l_tile > L) l_tile = L;\n";
    src += "    uint32_t n_l = (L + l_tile - 1) / l_tile;\n";
    src += "    uint32_t total_tiles = n_l * n_d;\n";
    src += "    if (bid >= total_tiles) return;\n";
    if (is_int32) {
        src += "    int32_t init_val = (int32_t)init_bits;\n";
    } else {
        src += "    union { uint32_t u; float f; } cvt; cvt.u = init_bits;\n";
        src += "    float init_val = cvt.f;\n";
    }
    src += "    TPipe pipe;\n";
    src += "    TBuf<QuePosition::VECCALC> b_acc, b_y, b_idx;\n";
    src += "    pipe.InitBuffer(b_acc, ACC_ELEMS * 4);\n";
    src += "    pipe.InitBuffer(b_y, DTILE * 4);\n";
    src += "    pipe.InitBuffer(b_idx, KTILE * 8);\n";
    src += std::string("    LocalTensor<") + CT + "> acc = b_acc.Get<" + CT + ">();\n";
    src += std::string("    LocalTensor<") + CT + "> y_ub = b_y.Get<" + CT + ">();\n";
    src += "    LocalTensor<int64_t> idx_ub = b_idx.Get<int64_t>();\n";
    src += std::string("    GlobalTensor<") + CT + "> gm_o, gm_s;\n";
    src += "    GlobalTensor<int64_t> gm_i;\n";
    src += "    gm_o.SetGlobalBuffer((__gm__ " + std::string(CT) + "*)go);\n";
    src += "    gm_i.SetGlobalBuffer((__gm__ int64_t*)gi);\n";
    src += "    gm_s.SetGlobalBuffer((__gm__ " + std::string(CT) + "*)gs);\n\n";
    src += "    for (uint32_t tid = bid; tid < total_tiles; tid += blocks) {\n";
    src += "        uint32_t lb = tid / n_d;\n";
    src += "        uint32_t db = tid - lb * n_d;\n";
    src += "        uint32_t l0 = lb * l_tile;\n";
    src += "        uint32_t lc = (L - l0) < l_tile ? (L - l0) : l_tile;\n";
    src += "        uint32_t d0 = db * DTILE;\n";
    src += "        uint32_t dc = (D - d0) < DTILE ? (D - d0) : DTILE;\n";
    src += "        uint32_t d_stride = (dc + 7u) & ~7u;\n";
    src += "        Duplicate(acc, init_val, lc * d_stride);\n";
    src += "        PipeBarrier<PIPE_ALL>();\n";
    src += "        for (uint32_t k0 = 0; k0 < K; k0 += KTILE) {\n";
    src += "            uint32_t kc = (K - k0) < KTILE ? (K - k0) : KTILE;\n";
    src += "            DataCopyExtParams ep_i{1, kc * 8u, 0, 0, 0};\n";
    src += "            DataCopyPadExtParams<int64_t> pp_i{false, 0, 0, 0};\n";
    src += "            DataCopyPad(idx_ub, gm_i[k0], ep_i, pp_i);\n";
    src += "            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);\n";
    src += "            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);\n";
    src += "            for (uint32_t j = 0; j < kc; ++j) {\n";
    src += "                int64_t dst = idx_ub.GetValue(j);\n";
    src += "                if (dst >= (int64_t)l0 && dst < (int64_t)(l0 + lc)) {\n";
    src += "                    uint32_t k = k0 + j;\n";
    src += "                    uint32_t row_off = (uint32_t)(dst - (int64_t)l0) * d_stride;\n";
    src += "                    DataCopyExtParams ep_y{1, dc * 4u, 0, 0, 0};\n";
    src += std::string("                    DataCopyPadExtParams<") + CT + "> pp_y{false, 0, 0, 0};\n";
    src += "                    DataCopyPad(y_ub, gm_s[(uint64_t)k * (uint64_t)D + d0], ep_y, pp_y);\n";
    src += "                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);\n";
    src += "                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);\n";
    src += std::string("                    ") + VEC_OP + "(acc[row_off], acc[row_off], y_ub, dc);\n";
    src += "                    PipeBarrier<PIPE_V>();\n";
    src += "                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);\n";
    src += "                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);\n";
    src += "                }\n";
    src += "            }\n";
    src += "            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);\n";
    src += "            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);\n";
    src += "        }\n";
    src += "        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
    src += "        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);\n";
    src += "        for (uint32_t r = 0; r < lc; ++r) {\n";
    src += "            DataCopyExtParams ep_o{1, dc * 4u, 0, 0, 0};\n";
    src += "            DataCopyPad(gm_o[(uint64_t)(l0 + r) * (uint64_t)D + d0], acc[r * d_stride], ep_o);\n";
    src += "        }\n";
    src += "        PipeBarrier<PIPE_ALL>();\n";
    src += "    }\n}\n\n";
    src += "extern \"C\" void jt_scatter_g2_launch(void* o, void* i, void* s, uint32_t L, uint32_t K, uint32_t D, uint32_t init_bits, uint32_t bd, void* stream)\n{\n";
    src += "    jt_scatter_g2_kernel<<<bd, nullptr, (aclrtStream)stream>>>((GM_ADDR)o, (GM_ADDR)i, (GM_ADDR)s, L, K, D, init_bits);\n}\n";
    return src;
}

ScatterG1LaunchFn get_scatter_g1_kernel(bool is_max, bool is_int32) {
    static ScatterG1LaunchFn cache[4] = {nullptr, nullptr, nullptr, nullptr};
    static bool tried[4] = {false, false, false, false};
    const int key = (is_max ? 1 : 0) | (is_int32 ? 2 : 0);
    if (!tried[key]) {
        tried[key] = true;
        std::string tag = std::string("acl_reindex_scat_g1_") + (is_max ? "max_" : "min_")
            + (is_int32 ? "i32" : "f32");
        cache[key] = reinterpret_cast<ScatterG1LaunchFn>(
            acl_compile_ascendc_kernel(tag, build_scatter_g1_ascendc_src(is_max, is_int32),
                                       "jt_scatter_g1_launch"));
    }
    return cache[key];
}

ScatterG2LaunchFn get_scatter_g2_kernel(bool is_max, bool is_int32) {
    static ScatterG2LaunchFn cache[4] = {nullptr, nullptr, nullptr, nullptr};
    static bool tried[4] = {false, false, false, false};
    const int key = (is_max ? 1 : 0) | (is_int32 ? 2 : 0);
    if (!tried[key]) {
        tried[key] = true;
        std::string tag = std::string("acl_reindex_scat_g2_") + (is_max ? "max_" : "min_")
            + (is_int32 ? "i32" : "f32");
        cache[key] = reinterpret_cast<ScatterG2LaunchFn>(
            acl_compile_ascendc_kernel(tag, build_scatter_g2_ascendc_src(is_max, is_int32),
                                       "jt_scatter_g2_launch"));
    }
    return cache[key];
}

// =========================================================================
// Plan builder for ReindexOp
// =========================================================================
std::string plan_reindex(ReindexOp *op, ReindexPlan &plan) {
    if (!op || !op->x || !op->y) return "null reindex operand";
    if (!op->overflow_conditions.empty())
        return "reindex overflow_conditions not lowered on ACL";
    if (!supported_data_dtype(op->x->dtype(), /*allow_bool=*/true))
        return "unsupported reindex dtype: " + std::string(op->x->dtype().to_cstring());
    if (op->x->dtype() != op->y->dtype())
        return "reindex dtype mismatch";
    const auto &s = syms();
    if (!s.copy_ws || !s.copy) return "aclnnInplaceCopy symbol unavailable";

    if (op->extras.empty()) {
        std::string reason;
        if (!analyze_affine_mapping(op->x->shape, op->y->shape, op->indexes,
                                    op->wrap_neg, /*require_unit_stride=*/false,
                                    plan, reason))
            return reason;
        if (!plan.all_overflow) {
            if (plan.has_slice && (!s.slice_v2_ws || !s.slice_v2))
                return "aclnnSliceV2 symbol unavailable";
            if (plan.has_flip && (!s.flip_ws || !s.flip))
                return "aclnnFlip symbol unavailable";
            if (plan.has_pad && (!s.pad_nd_ws || !s.pad_nd))
                return "aclnnConstantPadNd symbol unavailable";
            if (plan.has_permute && (!s.permute_ws || !s.permute))
                return "aclnnPermute symbol unavailable";
            if (plan.has_broadcast && (!s.expand_ws || !s.expand))
                return "aclnnExpand symbol unavailable";
        }
        return {};
    }

    if (op->extras.size() == 1) {
        if (!s.lt_scalar_ws || !s.lt_scalar || !s.ge_scalar_ws || !s.ge_scalar
            || !s.logical_or_ws || !s.logical_or || !s.masked_fill_ws || !s.masked_fill)
            return "required ACL indexing helper symbols unavailable";
        std::string reason;
        if (!analyze_single_extra_mapping(op->x->shape, op->y->shape, op->indexes,
                                          op->extras[0], plan, reason))
            return reason;
        if (plan.needs_e0_slice && (!s.slice_v2_ws || !s.slice_v2))
            return "aclnnSliceV2 symbol unavailable";
        if (plan.kind == LowerKind::GatherSameRank && (!s.gather_ws || !s.gather))
            return "aclnnGather symbol unavailable";
        return {};
    }

    return plan_coordinate_select(op, plan);
}

// =========================================================================
// Plan builder for ReindexReduceOp
// =========================================================================
std::string plan_reindex_reduce(ReindexReduceOp *op, ReindexPlan &plan) {
    if (!op || !op->x || !op->y) return "null reindex_reduce operand";
    if (!op->overflow_conditions.empty())
        return "reindex_reduce overflow_conditions not lowered on ACL";
    const NanoString rop = op->ns;
    if (rop != ns_add && rop != ns_multiply && rop != ns_maximum && rop != ns_minimum)
        return "unsupported reindex_reduce reduction op: " + std::string(rop.to_cstring());
    if (!supported_data_dtype(op->y->dtype(), /*allow_bool=*/false))
        return "unsupported reindex_reduce dtype: " + std::string(op->y->dtype().to_cstring());
    if (op->x->dtype() != op->y->dtype())
        return "reindex_reduce dtype mismatch";
    const auto &s = syms();
    if (!s.copy_ws || !s.copy) return "aclnnInplaceCopy symbol unavailable";

    if (op->extras.empty()) {
        std::string reason;
        if (!analyze_affine_mapping(op->x->shape, op->y->shape, op->indexes,
                                    op->wrap_neg, /*require_unit_stride=*/true,
                                    plan, reason))
            return reason;
        if (!plan.all_overflow) {
            if (plan.has_broadcast) {
                if (rop == ns_add && (!s.reduce_sum_ws || !s.reduce_sum))
                    return "aclnnReduceSum symbol unavailable";
                if (rop == ns_maximum && (!s.amax_ws || !s.amax))
                    return "aclnnAmax symbol unavailable";
                if (rop == ns_minimum && (!s.amin_ws || !s.amin))
                    return "aclnnAmin symbol unavailable";
                if (rop == ns_multiply && (!s.prod_dim_ws || !s.prod_dim))
                    return "aclnnProdDim symbol unavailable";
            }
            if ((plan.has_pad || plan.has_slice) && (!s.slice_v2_ws || !s.slice_v2))
                return "aclnnSliceV2 symbol unavailable";
            if (plan.has_flip && (!s.flip_ws || !s.flip))
                return "aclnnFlip symbol unavailable";
            if ((plan.has_slice || plan.has_const_axis) && (!s.pad_nd_ws || !s.pad_nd))
                return "aclnnConstantPadNd symbol unavailable";
            if (plan.has_permute && (!s.permute_ws || !s.permute))
                return "aclnnPermute symbol unavailable";
        }
        return {};
    }

    if (op->extras.size() == 1) {
        if (!s.lt_scalar_ws || !s.lt_scalar || !s.ge_scalar_ws || !s.ge_scalar
            || !s.logical_or_ws || !s.logical_or || !s.masked_fill_ws || !s.masked_fill)
            return "required ACL scatter helper symbols unavailable";
        std::string reason;
        if (!analyze_single_extra_mapping(op->x->shape, op->y->shape, op->indexes,
                                          op->extras[0], plan, reason))
            return reason;
        if (plan.needs_e0_slice && (!s.slice_v2_ws || !s.slice_v2))
            return "aclnnSliceV2 symbol unavailable";
        if (rop == ns_maximum || rop == ns_minimum) {
            const NanoString dt = op->y->dtype();
            if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16 && dt != ns_int32)
                return "reindex_reduce max/min scatter only lowered for fp32/fp16/bf16/int32";
            if (plan.kind == LowerKind::GatherSameRank) {
                if (plan.target_dim != static_cast<int>(op->x->shape.size()) - 1
                    && (!s.permute_ws || !s.permute))
                    return "aclnnPermute symbol unavailable for G1 scatter max/min";
                if (!get_scatter_g1_kernel(rop == ns_maximum, dt == ns_int32))
                    return "AscendC G1 scatter max/min kernel unavailable";
            } else {
                if (plan.target_dim != 0 && (!s.permute_ws || !s.permute))
                    return "aclnnPermute symbol unavailable for G2 scatter max/min";
                if (!get_scatter_g2_kernel(rop == ns_maximum, dt == ns_int32))
                    return "AscendC G2 scatter max/min kernel unavailable";
            }
        } else if (rop == ns_multiply && plan.kind == LowerKind::GatherSelect) {
            if (!s.expand_ws || !s.expand)
                return "aclnnExpand symbol unavailable for G2 multiply scatter";
        }
        return {};
    }

    if (rop != ns_add) return "only additive multi-coordinate scatter is lowered on ACL";
    return plan_coordinate_select(op, plan);
}

// =========================================================================
// Execution: Affine ReindexOp
// =========================================================================
void run_affine_reindex(ReindexOp *op, const ReindexPlan &plan) {
    const auto &s = syms();
    Allocator *alloc = runtime_executor().temp_allocator;
    const NanoString dt = op->x->dtype();
    const aclDataType acl_dt = get_dtype(dt);
    const aclDataType sl_dt = slice_acl_dtype(dt);
    const size_t dsize = dt.dsize();

    std::vector<int64_t> y_shape(op->y->shape.size());
    for (size_t i = 0; i < y_shape.size(); ++i) y_shape[i] = op->y->shape[i];
    if (op->y->num == 0) return;

    if (plan.all_overflow || op->x->num == 0) {
        ScalarGuard fill_s(make_value_scalar(dt, op->overflow_value));
        fill_tensor_scalar(op->y->mem_ptr, y_shape, acl_dt, fill_s.s);
        maybe_sync();
        return;
    }

    const int x_ndim = static_cast<int>(op->x->shape.size());
    const int y_ndim = static_cast<int>(op->y->shape.size());

    // Identity fast path
    if (!plan.has_slice && !plan.has_const_axis && !plan.has_flip
        && !plan.has_pad && !plan.has_permute && !plan.has_broadcast) {
        copy_var_to_contig(op->x, op->y->mem_ptr, y_shape);
        maybe_sync();
        return;
    }

    // Track stage chain; write directly into op->y->mem_ptr on the final stage.
    const bool do_slice = plan.has_slice;
    const bool do_flip = plan.has_flip;
    const bool do_pad = plan.has_pad;
    const bool do_permute = plan.has_permute;
    const bool do_expand = plan.has_broadcast;

    // Count active kernel stages (squeeze/unsqueeze are zero-copy shape edits).
    int last_stage = 0; // 1=slice, 2=flip, 3=pad, 4=permute, 5=expand
    if (do_slice) last_stage = 1;
    if (do_flip) last_stage = 2;
    if (do_pad) last_stage = 3;
    if (do_permute) last_stage = 4;
    if (do_expand) last_stage = 5;

    if (last_stage == 0) {
        // Only constant size-1 axes squeezed -> identical memory layout!
        copy_var_to_contig(op->x, op->y->mem_ptr, y_shape);
        maybe_sync();
        return;
    }

    ScopedDeviceScratch x_contig_guard;
    void *cur_ptr = ensure_contiguous(op->x, x_contig_guard, alloc, "reindex_x_contig");
    std::vector<int64_t> cur_shape(x_ndim);
    for (int d = 0; d < x_ndim; ++d) cur_shape[d] = op->x->shape[d];

    ScopedDeviceScratch buf1, buf2, buf3, buf4;
    auto alloc_stage_dst = [&](int stage, const std::vector<int64_t> &next_shape,
                               ScopedDeviceScratch &guard, const char *label) -> void * {
        if (stage == last_stage) return op->y->mem_ptr;
        guard.init(alloc, static_cast<size_t>(numel_of(next_shape)) * dsize, label);
        return guard.ptr;
    };

    // Stage 1: Slice (aclnnSliceV2)
    if (do_slice) {
        std::vector<int64_t> starts, ends, axes, steps;
        std::vector<int64_t> next_shape = cur_shape;
        for (int d = 0; d < x_ndim; ++d) {
            const auto &ap = plan.axes[d];
            if (ap.coef == 0) {
                if (cur_shape[d] != 1) {
                    starts.push_back(ap.x_low);
                    ends.push_back(ap.x_low + 1);
                    axes.push_back(d);
                    steps.push_back(1);
                    next_shape[d] = 1;
                }
            } else {
                const int64_t step = (ap.coef > 0) ? ap.coef : -ap.coef;
                if (ap.x_low != 0 || ap.x_high + 1 != cur_shape[d] || step != 1) {
                    starts.push_back(ap.x_low);
                    ends.push_back(ap.x_high + 1);
                    axes.push_back(d);
                    steps.push_back(step);
                    next_shape[d] = ap.i_max - ap.i_min + 1;
                }
            }
        }
        void *dst_ptr = alloc_stage_dst(1, next_shape, buf1, "reindex_slice");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, sl_dt));
        TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, sl_dt));
        IntArrayGuard st_a(aclCreateIntArray(starts.data(), starts.size()));
        IntArrayGuard en_a(aclCreateIntArray(ends.data(), ends.size()));
        IntArrayGuard ax_a(aclCreateIntArray(axes.data(), axes.size()));
        IntArrayGuard sp_a(aclCreateIntArray(steps.data(), steps.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.slice_v2_ws(src.t, st_a.a, en_a.a, ax_a.a, sp_a.a, dst.t, &ws, &exec),
                   ws, exec, s.slice_v2, "SliceV2");
        cur_ptr = dst_ptr;
        cur_shape = std::move(next_shape);
    }

    // Zero-copy squeeze of constant (coef == 0) axes
    std::vector<int> kept_x_dims;
    std::vector<int64_t> squeezed_shape;
    for (int d = 0; d < x_ndim; ++d) {
        if (plan.axes[d].coef != 0) {
            kept_x_dims.push_back(d);
            squeezed_shape.push_back(cur_shape[d]);
        }
    }
    cur_shape = std::move(squeezed_shape);

    // Stage 2: Flip (aclnnFlip)
    if (do_flip) {
        std::vector<int64_t> flip_dims;
        for (size_t k = 0; k < kept_x_dims.size(); ++k) {
            if (plan.axes[kept_x_dims[k]].coef < 0)
                flip_dims.push_back(static_cast<int64_t>(k));
        }
        void *dst_ptr = alloc_stage_dst(2, cur_shape, buf2, "reindex_flip");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(cur_shape, dst_ptr, acl_dt));
        IntArrayGuard dim_a(aclCreateIntArray(flip_dims.data(), flip_dims.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.flip_ws(src.t, dim_a.a, dst.t, &ws, &exec),
                   ws, exec, s.flip, "Flip");
        cur_ptr = dst_ptr;
    }

    // Stage 3: ConstantPadNd (aclnnConstantPadNd)
    if (do_pad) {
        const int r = static_cast<int>(kept_x_dims.size());
        std::vector<int64_t> next_shape = cur_shape;
        std::vector<int64_t> pads(static_cast<size_t>(2 * r), 0);
        for (int k = 0; k < r; ++k) {
            const auto &ap = plan.axes[kept_x_dims[k]];
            const int64_t y_len = y_shape[ap.y_axis];
            const int64_t pad_l = ap.i_min;
            const int64_t pad_r = (y_len - 1) - ap.i_max;
            // aclnnConstantPadNd pad order: [last_l, last_r, ..., first_l, first_r]
            const int rev = (r - 1 - k) * 2;
            pads[rev] = pad_l;
            pads[rev + 1] = pad_r;
            next_shape[k] = y_len;
        }
        void *dst_ptr = alloc_stage_dst(3, next_shape, buf3, "reindex_pad");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, acl_dt));
        IntArrayGuard pad_a(aclCreateIntArray(pads.data(), pads.size()));
        ScalarGuard val_s(make_bitcopy_value_scalar(dt, op->overflow_value));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.pad_nd_ws(src.t, pad_a.a, val_s.s, dst.t, &ws, &exec),
                   ws, exec, s.pad_nd, "ConstantPadNd");
        cur_ptr = dst_ptr;
        cur_shape = std::move(next_shape);
    }

    // Stage 4: Permute (aclnnPermute)
    if (do_permute) {
        const int r = static_cast<int>(kept_x_dims.size());
        std::vector<int> order(r);
        for (int k = 0; k < r; ++k) order[k] = k;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return plan.axes[kept_x_dims[a]].y_axis < plan.axes[kept_x_dims[b]].y_axis;
        });
        std::vector<int64_t> perm_dims(r);
        std::vector<int64_t> next_shape(r);
        std::vector<int> new_kept(r);
        for (int k = 0; k < r; ++k) {
            perm_dims[k] = order[k];
            next_shape[k] = cur_shape[order[k]];
            new_kept[k] = kept_x_dims[order[k]];
        }
        void *dst_ptr = alloc_stage_dst(4, next_shape, buf4, "reindex_permute");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, acl_dt));
        IntArrayGuard perm_a(aclCreateIntArray(perm_dims.data(), perm_dims.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.permute_ws(src.t, perm_a.a, dst.t, &ws, &exec),
                   ws, exec, s.permute, "Permute");
        cur_ptr = dst_ptr;
        cur_shape = std::move(next_shape);
        kept_x_dims = std::move(new_kept);
    }

    // Stage 5: Unsqueeze + Expand (aclnnExpand)
    if (do_expand) {
        std::vector<int64_t> unsqueezed_shape(y_ndim, 1);
        for (size_t k = 0; k < kept_x_dims.size(); ++k) {
            unsqueezed_shape[plan.axes[kept_x_dims[k]].y_axis] = cur_shape[k];
        }
        TensorGuard src(make_contig_tensor(unsqueezed_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(y_shape, op->y->mem_ptr, acl_dt));
        IntArrayGuard sz_a(aclCreateIntArray(y_shape.data(), y_shape.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.expand_ws(src.t, sz_a.a, dst.t, &ws, &exec),
                   ws, exec, s.expand, "Expand");
    }

    maybe_sync();
}

// =========================================================================
// Execution: Gather / IndexSelect ReindexOp
// =========================================================================
void run_gather_reindex(ReindexOp *op, const ReindexPlan &plan) {
    const auto &s = syms();
    Allocator *alloc = runtime_executor().temp_allocator;
    const NanoString dt = op->x->dtype();
    const aclDataType acl_dt = get_dtype(dt);

    std::vector<int64_t> x_shape(op->x->shape.size());
    for (size_t i = 0; i < x_shape.size(); ++i) x_shape[i] = op->x->shape[i];
    std::vector<int64_t> y_shape(op->y->shape.size());
    for (size_t i = 0; i < y_shape.size(); ++i) y_shape[i] = op->y->shape[i];

    if (op->y->num == 0) return;
    if (op->x->num == 0) {
        ScalarGuard fill_s(make_value_scalar(dt, op->overflow_value));
        fill_tensor_scalar(op->y->mem_ptr, y_shape, acl_dt, fill_s.s);
        maybe_sync();
        return;
    }

    const int dim = plan.target_dim;
    SanitizedIndex sidx;
    prepare_gather_index(op, plan, alloc, x_shape, sidx);

    ScopedDeviceScratch x_contig_guard;
    void *x_ptr = ensure_contiguous(op->x, x_contig_guard, alloc, "reindex_gather_x");

    if (plan.kind == LowerKind::GatherSameRank) {
        TensorGuard x_t(make_contig_tensor(x_shape, x_ptr, acl_dt));
        TensorGuard idx_t(make_contig_tensor(y_shape, sidx.safe_idx_ptr, sidx.idx_dt));
        TensorGuard y_t(make_contig_tensor(y_shape, op->y->mem_ptr, acl_dt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.gather_ws(x_t.t, dim, idx_t.t, y_t.t, &ws, &exec),
                   ws, exec, s.gather, "Gather");

        // Overwrite OOB slots with overflow_value
        TensorGuard oob_t(make_contig_tensor(y_shape, sidx.oob_ptr, ACL_BOOL));
        ScalarGuard fill_s(make_value_scalar(dt, op->overflow_value));
        exec_aclnn(s.masked_fill_ws(y_t.t, oob_t.t, fill_s.s, &ws, &exec),
                   ws, exec, s.masked_fill, "InplaceMaskedFillScalar(Gather)");
    } else {
        // GatherSelect: flatten e0 to 1D [K], view y as [x0, ..., K, ..., x_{m-1}]
        const int64_t k_len = numel_of(sidx.idx_shape);
        std::vector<int64_t> y_flat_shape = x_shape;
        y_flat_shape[dim] = k_len;
        std::vector<int64_t> idx_1d_shape{k_len};

        TensorGuard x_t(make_contig_tensor(x_shape, x_ptr, acl_dt));
        TensorGuard idx_t(make_contig_tensor(idx_1d_shape, sidx.safe_idx_ptr, sidx.idx_dt));
        TensorGuard y_t(make_contig_tensor(y_flat_shape, op->y->mem_ptr, acl_dt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnIndexSelectGetWorkspaceSize(x_t.t, dim, idx_t.t, y_t.t, &ws, &exec),
                   ws, exec, aclnnIndexSelect, "IndexSelect");

        // Broadcast OOB mask [1, ..., K, ..., 1] over y_flat_shape
        std::vector<int64_t> oob_bcast_shape(x_shape.size(), 1);
        oob_bcast_shape[dim] = k_len;
        TensorGuard oob_t(make_contig_tensor(oob_bcast_shape, sidx.oob_ptr, ACL_BOOL));
        ScalarGuard fill_s(make_value_scalar(dt, op->overflow_value));
        exec_aclnn(s.masked_fill_ws(y_t.t, oob_t.t, fill_s.s, &ws, &exec),
                   ws, exec, s.masked_fill, "InplaceMaskedFillScalar(IndexSelect)");
    }

    maybe_sync();
}

// =========================================================================
// Execution: Affine ReindexReduceOp
// =========================================================================
void run_affine_reindex_reduce(ReindexReduceOp *op, const ReindexPlan &plan) {
    const auto &s = syms();
    Allocator *alloc = runtime_executor().temp_allocator;
    const NanoString dt = op->y->dtype();
    const aclDataType acl_dt = get_dtype(dt);
    const aclDataType sl_dt = slice_acl_dtype(dt);
    const size_t dsize = dt.dsize();
    const NanoString rop = op->ns;

    std::vector<int64_t> x_shape(op->x->shape.size());
    for (size_t i = 0; i < x_shape.size(); ++i) x_shape[i] = op->x->shape[i];
    std::vector<int64_t> y_shape(op->y->shape.size());
    for (size_t i = 0; i < y_shape.size(); ++i) y_shape[i] = op->y->shape[i];
    const int x_ndim = static_cast<int>(x_shape.size());
    const int y_ndim = static_cast<int>(y_shape.size());

    if (op->x->num == 0) return;

    auto init_output_identity = [&]() {
        if (rop == ns_add) {
            zero_tensor(op->x->mem_ptr, op->x->num, acl_dt, static_cast<size_t>(op->x->size));
        } else {
            ScalarGuard id_s(make_identity_scalar(dt, rop, /*bitcopy=*/false));
            fill_tensor_scalar(op->x->mem_ptr, x_shape, acl_dt, id_s.s);
        }
    };

    if (plan.all_overflow || op->y->num == 0) {
        init_output_identity();
        maybe_sync();
        return;
    }

    // Identify unreferenced y axes (must be reduced first).
    std::vector<bool> y_used(y_ndim, false);
    for (int d = 0; d < x_ndim; ++d) {
        if (plan.axes[d].coef != 0) y_used[plan.axes[d].y_axis] = true;
    }
    std::vector<int64_t> reduce_axes;
    for (int a = 0; a < y_ndim; ++a) {
        if (!y_used[a]) reduce_axes.push_back(a);
    }

    // Check which post-reduce stages are needed:
    //   1. Reduce unreferenced y axes
    //   2. Slice y along referenced axes where [i_min, i_max] != [0, y_len - 1]
    //   3. Flip axes where coef == -1
    //   4. Permute axes into x's kept-axis order
    //   5. Unsqueeze constant x axes + ConstantPadNd to x_shape with identity
    bool do_reduce = !reduce_axes.empty();
    bool do_slice = false;
    bool do_flip = plan.has_flip;
    bool do_permute = plan.has_permute;
    bool do_pad = false;

    for (int d = 0; d < x_ndim; ++d) {
        const auto &ap = plan.axes[d];
        if (ap.coef == 0) {
            if (x_shape[d] > 1) do_pad = true;
            continue;
        }
        const int64_t y_len = y_shape[ap.y_axis];
        if (ap.i_min > 0 || ap.i_max < y_len - 1) do_slice = true;
        if (ap.x_low > 0 || ap.x_high + 1 < x_shape[d]) do_pad = true;
    }

    // Identity fast path
    if (!do_reduce && !do_slice && !do_flip && !do_permute && !do_pad) {
        copy_var_to_contig(op->y, op->x->mem_ptr, x_shape);
        maybe_sync();
        return;
    }

    int last_stage = 0; // 1=reduce, 2=slice, 3=flip, 4=permute, 5=pad
    if (do_reduce) last_stage = 1;
    if (do_slice) last_stage = 2;
    if (do_flip) last_stage = 3;
    if (do_permute) last_stage = 4;
    if (do_pad) last_stage = 5;

    ScopedDeviceScratch y_contig_guard;
    void *cur_ptr = ensure_contiguous(op->y, y_contig_guard, alloc, "rr_y_contig");
    std::vector<int64_t> cur_shape = y_shape;
    // Map each current axis k -> original y axis index
    std::vector<int> cur_orig_y(y_ndim);
    for (int a = 0; a < y_ndim; ++a) cur_orig_y[a] = a;

    ScopedDeviceScratch buf1, buf2, buf3, buf4;
    std::vector<ScopedDeviceScratch> prod_steps;
    auto alloc_stage_dst = [&](int stage, const std::vector<int64_t> &next_shape,
                               ScopedDeviceScratch &guard, const char *label) -> void * {
        if (stage == last_stage) return op->x->mem_ptr;
        guard.init(alloc, static_cast<size_t>(numel_of(next_shape)) * dsize, label);
        return guard.ptr;
    };

    // Stage 1: Reduce unreferenced y axes
    if (do_reduce) {
        const bool all_reduced = (static_cast<int>(reduce_axes.size()) == y_ndim);
        std::vector<int64_t> next_shape;
        std::vector<int> next_orig_y;
        if (all_reduced) {
            next_shape.assign(y_ndim, 1);
        } else {
            for (int a = 0; a < y_ndim; ++a) {
                if (y_used[a]) {
                    next_shape.push_back(cur_shape[a]);
                    next_orig_y.push_back(a);
                }
            }
        }
        if (rop == ns_multiply) {
            // aclnnProdDim reduces one axis at a time (descending order).
            std::vector<int64_t> rev_axes = reduce_axes;
            std::sort(rev_axes.begin(), rev_axes.end(), std::greater<int64_t>());
            for (size_t step = 0; step < rev_axes.size(); ++step) {
                const int64_t ax = rev_axes[step];
                const bool is_final = (step + 1 == rev_axes.size());
                const bool keep_d = all_reduced;
                std::vector<int64_t> step_shape;
                for (int k = 0; k < static_cast<int>(cur_shape.size()); ++k) {
                    if (k == ax) {
                        if (keep_d) step_shape.push_back(1);
                    } else {
                        step_shape.push_back(cur_shape[k]);
                    }
                }
                void *dst_ptr = nullptr;
                if (is_final) {
                    dst_ptr = alloc_stage_dst(1, step_shape, buf1, "rr_reduce_prod");
                } else {
                    prod_steps.emplace_back();
                    prod_steps.back().init(alloc, static_cast<size_t>(numel_of(step_shape)) * dsize, "rr_prod_step");
                    dst_ptr = prod_steps.back().ptr;
                }
                TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
                TensorGuard dst(make_contig_tensor(step_shape, dst_ptr, acl_dt));
                uint64_t ws = 0;
                aclOpExecutor *exec = nullptr;
                exec_aclnn(s.prod_dim_ws(src.t, ax, keep_d, acl_dt, dst.t, &ws, &exec),
                           ws, exec, s.prod_dim, "ProdDim");
                cur_ptr = dst_ptr;
                cur_shape = std::move(step_shape);
            }
        } else {
            void *dst_ptr = alloc_stage_dst(1, next_shape, buf1, "rr_reduce");
            TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
            TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, acl_dt));
            IntArrayGuard ax_a(aclCreateIntArray(reduce_axes.data(), reduce_axes.size()));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            if (rop == ns_add) {
                exec_aclnn(s.reduce_sum_ws(src.t, ax_a.a, all_reduced, acl_dt, dst.t, &ws, &exec),
                           ws, exec, s.reduce_sum, "ReduceSum");
            } else if (rop == ns_maximum) {
                exec_aclnn(s.amax_ws(src.t, ax_a.a, all_reduced, dst.t, &ws, &exec),
                           ws, exec, s.amax, "Amax");
            } else {
                exec_aclnn(s.amin_ws(src.t, ax_a.a, all_reduced, dst.t, &ws, &exec),
                           ws, exec, s.amin, "Amin");
            }
            cur_ptr = dst_ptr;
            cur_shape = std::move(next_shape);
        }
        cur_orig_y = std::move(next_orig_y);
        if (all_reduced) cur_shape.clear();
    }

    // Map original y axis -> current axis position
    auto find_cur_pos = [&](int orig_y_ax) -> int {
        for (size_t k = 0; k < cur_orig_y.size(); ++k) {
            if (cur_orig_y[k] == orig_y_ax) return static_cast<int>(k);
        }
        return -1;
    };

    // Stage 2: Slice y along referenced axes to [i_min, i_max + 1)
    if (do_slice) {
        std::vector<int64_t> starts, ends, axes, steps;
        std::vector<int64_t> next_shape = cur_shape;
        for (int d = 0; d < x_ndim; ++d) {
            const auto &ap = plan.axes[d];
            if (ap.coef == 0) continue;
            int pos = find_cur_pos(ap.y_axis);
            INTERNAL_ASSERT(pos >= 0);
            if (ap.i_min > 0 || ap.i_max + 1 < cur_shape[pos]) {
                starts.push_back(ap.i_min);
                ends.push_back(ap.i_max + 1);
                axes.push_back(pos);
                steps.push_back(1);
                next_shape[pos] = ap.i_max - ap.i_min + 1;
            }
        }
        void *dst_ptr = alloc_stage_dst(2, next_shape, buf2, "rr_slice");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, sl_dt));
        TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, sl_dt));
        IntArrayGuard st_a(aclCreateIntArray(starts.data(), starts.size()));
        IntArrayGuard en_a(aclCreateIntArray(ends.data(), ends.size()));
        IntArrayGuard ax_a(aclCreateIntArray(axes.data(), axes.size()));
        IntArrayGuard sp_a(aclCreateIntArray(steps.data(), steps.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.slice_v2_ws(src.t, st_a.a, en_a.a, ax_a.a, sp_a.a, dst.t, &ws, &exec),
                   ws, exec, s.slice_v2, "SliceV2(rr)");
        cur_ptr = dst_ptr;
        cur_shape = std::move(next_shape);
    }

    // Stage 3: Flip axes with coef == -1
    if (do_flip) {
        std::vector<int64_t> flip_dims;
        for (int d = 0; d < x_ndim; ++d) {
            if (plan.axes[d].coef < 0) {
                int pos = find_cur_pos(plan.axes[d].y_axis);
                INTERNAL_ASSERT(pos >= 0);
                flip_dims.push_back(pos);
            }
        }
        void *dst_ptr = alloc_stage_dst(3, cur_shape, buf3, "rr_flip");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(cur_shape, dst_ptr, acl_dt));
        IntArrayGuard dim_a(aclCreateIntArray(flip_dims.data(), flip_dims.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.flip_ws(src.t, dim_a.a, dst.t, &ws, &exec),
                   ws, exec, s.flip, "Flip(rr)");
        cur_ptr = dst_ptr;
    }

    // Stage 4: Permute kept axes into ascending x-dim order
    if (do_permute) {
        std::vector<int64_t> perm_dims;
        std::vector<int64_t> next_shape;
        std::vector<int> next_orig_y;
        for (int d = 0; d < x_ndim; ++d) {
            if (plan.axes[d].coef == 0) continue;
            int pos = find_cur_pos(plan.axes[d].y_axis);
            INTERNAL_ASSERT(pos >= 0);
            perm_dims.push_back(pos);
            next_shape.push_back(cur_shape[pos]);
            next_orig_y.push_back(plan.axes[d].y_axis);
        }
        void *dst_ptr = alloc_stage_dst(4, next_shape, buf4, "rr_permute");
        TensorGuard src(make_contig_tensor(cur_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(next_shape, dst_ptr, acl_dt));
        IntArrayGuard perm_a(aclCreateIntArray(perm_dims.data(), perm_dims.size()));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.permute_ws(src.t, perm_a.a, dst.t, &ws, &exec),
                   ws, exec, s.permute, "Permute(rr)");
        cur_ptr = dst_ptr;
        cur_shape = std::move(next_shape);
        cur_orig_y = std::move(next_orig_y);
    }

    // Stage 5: Unsqueeze constant x axes (zero-copy) + ConstantPadNd with identity
    if (do_pad) {
        std::vector<int64_t> pre_pad_shape(x_ndim, 1);
        std::vector<int64_t> pads(static_cast<size_t>(2 * x_ndim), 0);
        size_t kept_idx = 0;
        for (int d = 0; d < x_ndim; ++d) {
            const auto &ap = plan.axes[d];
            const int rev = (x_ndim - 1 - d) * 2;
            if (ap.coef == 0) {
                pre_pad_shape[d] = 1;
                pads[rev] = ap.x_low;
                pads[rev + 1] = (x_shape[d] - 1) - ap.x_low;
            } else {
                pre_pad_shape[d] = cur_shape[kept_idx++];
                pads[rev] = ap.x_low;
                pads[rev + 1] = (x_shape[d] - 1) - ap.x_high;
            }
        }
        TensorGuard src(make_contig_tensor(pre_pad_shape, cur_ptr, acl_dt));
        TensorGuard dst(make_contig_tensor(x_shape, op->x->mem_ptr, acl_dt));
        IntArrayGuard pad_a(aclCreateIntArray(pads.data(), pads.size()));
        ScalarGuard id_s(make_identity_scalar(dt, rop, /*bitcopy=*/true));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.pad_nd_ws(src.t, pad_a.a, id_s.s, dst.t, &ws, &exec),
                   ws, exec, s.pad_nd, "ConstantPadNd(rr)");
    }

    maybe_sync();
}

// =========================================================================
// Execution: Scatter ReindexReduceOp (add / mul / max / min)
// =========================================================================
void run_scatter_reindex_reduce(ReindexReduceOp *op, const ReindexPlan &plan) {
    const auto &s = syms();
    Allocator *alloc = runtime_executor().temp_allocator;
    const NanoString dt = op->y->dtype();
    const aclDataType acl_dt = get_dtype(dt);
    const size_t dsize = dt.dsize();
    const NanoString rop = op->ns;

    std::vector<int64_t> x_shape(op->x->shape.size());
    for (size_t i = 0; i < x_shape.size(); ++i) x_shape[i] = op->x->shape[i];
    std::vector<int64_t> y_shape(op->y->shape.size());
    for (size_t i = 0; i < y_shape.size(); ++i) y_shape[i] = op->y->shape[i];

    if (op->x->num == 0) return;

    auto init_buf_identity = [&](void *ptr, const std::vector<int64_t> &sh,
                                 NanoString vdt, aclDataType adt, size_t bytes) {
        if (rop == ns_add) {
            zero_tensor(ptr, numel_of(sh), adt, bytes);
        } else {
            ScalarGuard id_s(make_identity_scalar(vdt, rop, /*bitcopy=*/false));
            fill_tensor_scalar(ptr, sh, adt, id_s.s);
        }
    };

    if (op->y->num == 0) {
        init_buf_identity(op->x->mem_ptr, x_shape, dt, acl_dt, static_cast<size_t>(op->x->size));
        maybe_sync();
        return;
    }

    const int dim = plan.target_dim;
    SanitizedIndex sidx;
    prepare_gather_index(op, plan, alloc, x_shape, sidx);

    ScopedDeviceScratch y_contig_guard;
    void *y_raw_ptr = ensure_contiguous(op->y, y_contig_guard, alloc, "rr_scatter_y");

    // Mask OOB entries of y with reduction identity so clamped index 0 is a no-op.
    ScopedDeviceScratch masked_y_guard;
    masked_y_guard.init(alloc, static_cast<size_t>(op->y->num) * dsize, "rr_masked_y");
    {
        const size_t bytes = static_cast<size_t>(op->y->num) * dsize;
        auto mret = aclrtMemcpyAsync(masked_y_guard.ptr, bytes, y_raw_ptr, bytes,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
        USER_CHECK(mret == ACL_SUCCESS)
            << "reindex_reduce(acl): memcpy masked_y failed: " << acl_error_to_string(mret);
    }

    std::vector<int64_t> y_work_shape;
    std::vector<int64_t> oob_bcast_shape;
    if (plan.kind == LowerKind::GatherSameRank) {
        y_work_shape = y_shape;
        oob_bcast_shape = y_shape;
    } else {
        const int64_t k_len = numel_of(sidx.idx_shape);
        y_work_shape = x_shape;
        y_work_shape[dim] = k_len;
        oob_bcast_shape.assign(x_shape.size(), 1);
        oob_bcast_shape[dim] = k_len;
    }

    {
        TensorGuard my_t(make_contig_tensor(y_work_shape, masked_y_guard.ptr, acl_dt));
        TensorGuard oob_t(make_contig_tensor(oob_bcast_shape, sidx.oob_ptr, ACL_BOOL));
        ScalarGuard id_s(make_identity_scalar(dt, rop, /*bitcopy=*/false));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(s.masked_fill_ws(my_t.t, oob_t.t, id_s.s, &ws, &exec),
                   ws, exec, s.masked_fill, "InplaceMaskedFillScalar(rr_y)");
    }

    // ---------------------------------------------------------------------
    // Case 1: add / multiply
    // ---------------------------------------------------------------------
    if (rop == ns_add || rop == ns_multiply) {
        init_buf_identity(op->x->mem_ptr, x_shape, dt, acl_dt, static_cast<size_t>(op->x->size));

        if (plan.kind == LowerKind::GatherSelect && rop == ns_add) {
            const int64_t k_len = numel_of(sidx.idx_shape);
            std::vector<int64_t> idx_1d{k_len};
            TensorGuard x_t(make_contig_tensor(x_shape, op->x->mem_ptr, acl_dt));
            TensorGuard idx_t(make_contig_tensor(idx_1d, sidx.safe_idx_ptr, sidx.idx_dt));
            TensorGuard src_t(make_contig_tensor(y_work_shape, masked_y_guard.ptr, acl_dt));
            ScalarGuard alpha_s(make_value_scalar(dt, 1.0));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(aclnnIndexAddGetWorkspaceSize(x_t.t, dim, idx_t.t, src_t.t, alpha_s.s,
                                                     x_t.t, &ws, &exec),
                       ws, exec, aclnnIndexAdd, "IndexAdd");
            maybe_sync();
            return;
        }

        // GatherSameRank (add or mul) OR GatherSelect (mul): use aclnnScatter
        ScopedDeviceScratch exp_idx_guard;
        void *scatter_idx_ptr = sidx.safe_idx_ptr;
        if (plan.kind == LowerKind::GatherSelect) {
            // Expand [1, ..., K, ..., 1] -> y_work_shape
            const size_t idx_dsize = (sidx.idx_dt == ACL_INT32) ? 4 : 8;
            exp_idx_guard.init(alloc, static_cast<size_t>(numel_of(y_work_shape)) * idx_dsize,
                               "rr_exp_idx");
            TensorGuard idx_in(make_contig_tensor(oob_bcast_shape, sidx.safe_idx_ptr, sidx.idx_dt));
            TensorGuard idx_out(make_contig_tensor(y_work_shape, exp_idx_guard.ptr, sidx.idx_dt));
            IntArrayGuard sz_a(aclCreateIntArray(y_work_shape.data(), y_work_shape.size()));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(s.expand_ws(idx_in.t, sz_a.a, idx_out.t, &ws, &exec),
                       ws, exec, s.expand, "Expand(scatter_idx)");
            scatter_idx_ptr = exp_idx_guard.ptr;
        }

        const int64_t reduce_code = (rop == ns_add) ? 1 : 2;
        TensorGuard x_t(make_contig_tensor(x_shape, op->x->mem_ptr, acl_dt));
        TensorGuard idx_t(make_contig_tensor(y_work_shape, scatter_idx_ptr, sidx.idx_dt));
        TensorGuard src_t(make_contig_tensor(y_work_shape, masked_y_guard.ptr, acl_dt));
        uint64_t ws = 0;
        aclOpExecutor *exec = nullptr;
        exec_aclnn(aclnnScatterGetWorkspaceSize(x_t.t, dim, idx_t.t, src_t.t,
                                                reduce_code, x_t.t, &ws, &exec),
                   ws, exec, aclnnScatter, "Scatter");
        maybe_sync();
        return;
    }

    // ---------------------------------------------------------------------
    // Case 2: maximum / minimum via native Ascend C AIV kernels
    // Cast FP16/BF16 -> FP32 losslessly so one float32 AIV kernel handles all float dtypes.
    // ---------------------------------------------------------------------
    const bool is_max = (rop == ns_maximum);
    const bool is_int32 = (dt == ns_int32);
    const bool cast_to_f32 = (dt == ns_float16 || dt == ns_bfloat16);
    const aclDataType work_dt = is_int32 ? ACL_INT32 : ACL_FLOAT;
    const size_t work_dsize = 4;

    uint32_t init_bits = 0;
    if (is_int32) {
        int32_t iv = is_max ? std::numeric_limits<int32_t>::lowest()
                            : std::numeric_limits<int32_t>::max();
        std::memcpy(&init_bits, &iv, sizeof(init_bits));
    } else {
        float fv = is_max ? -std::numeric_limits<float>::infinity()
                          : std::numeric_limits<float>::infinity();
        std::memcpy(&init_bits, &fv, sizeof(init_bits));
    }

    ScopedDeviceScratch y_w_guard, x_w_guard;
    void *y_work_ptr = masked_y_guard.ptr;
    void *x_work_ptr = op->x->mem_ptr;
    if (cast_to_f32) {
        y_w_guard.init(alloc, static_cast<size_t>(op->y->num) * work_dsize, "rr_y_f32");
        cast_buf(masked_y_guard.ptr, acl_dt, y_w_guard.ptr, ACL_FLOAT, y_work_shape);
        y_work_ptr = y_w_guard.ptr;
        x_w_guard.init(alloc, static_cast<size_t>(op->x->num) * work_dsize, "rr_x_f32");
        x_work_ptr = x_w_guard.ptr;
    }

    const int ncores = std::max(1, acl_ascendc_vector_cores());

    if (plan.kind == LowerKind::GatherSelect) {
        const int64_t k_len = numel_of(sidx.idx_shape);
        const int64_t L = x_shape[dim];
        const int64_t D = op->x->num / L;
        ScopedDeviceScratch idx64_guard;
        void *idx64_ptr = sidx.safe_idx_ptr;
        if (sidx.idx_dt != ACL_INT64) {
            idx64_guard.init(alloc, static_cast<size_t>(k_len) * 8, "rr_g2_idx64");
            cast_buf(sidx.safe_idx_ptr, sidx.idx_dt, idx64_guard.ptr, ACL_INT64, {k_len});
            idx64_ptr = idx64_guard.ptr;
        }
        auto launch_g2 = get_scatter_g2_kernel(is_max, is_int32);
        INTERNAL_ASSERT(launch_g2 != nullptr);

        const uint32_t d_cap = static_cast<uint32_t>(std::min<int64_t>(D, 2048));
        const uint32_t d_cap_al = (d_cap + 7u) & ~7u;
        const uint32_t l_tile = std::max<uint32_t>(1u, std::min<uint32_t>(static_cast<uint32_t>(L), 16384u / d_cap_al));
        const uint32_t n_tiles = static_cast<uint32_t>(((L + l_tile - 1) / l_tile) * ((D + 2047) / 2048));
        const uint32_t bd = std::max<uint32_t>(1u, std::min<uint32_t>(static_cast<uint32_t>(ncores), n_tiles));

        if (dim == 0) {
            launch_g2(x_work_ptr, idx64_ptr, y_work_ptr,
                      static_cast<uint32_t>(L), static_cast<uint32_t>(k_len),
                      static_cast<uint32_t>(D), init_bits, bd, aclstream);
        } else {
            const int nd = static_cast<int>(x_shape.size());
            std::vector<int64_t> fwd_perm, inv_perm(nd);
            fwd_perm.push_back(dim);
            for (int d = 0; d < nd; ++d) if (d != dim) fwd_perm.push_back(d);
            for (int k = 0; k < nd; ++k) inv_perm[fwd_perm[k]] = k;
            std::vector<int64_t> x_perm_shape(nd), y_perm_shape(nd);
            for (int k = 0; k < nd; ++k) {
                x_perm_shape[k] = x_shape[fwd_perm[k]];
                y_perm_shape[k] = y_work_shape[fwd_perm[k]];
            }
            ScopedDeviceScratch xp_guard, yp_guard;
            xp_guard.init(alloc, static_cast<size_t>(op->x->num) * work_dsize, "rr_mm_xp");
            yp_guard.init(alloc, static_cast<size_t>(op->y->num) * work_dsize, "rr_mm_yp");
            {
                TensorGuard y_in(make_contig_tensor(y_work_shape, y_work_ptr, work_dt));
                TensorGuard y_out(make_contig_tensor(y_perm_shape, yp_guard.ptr, work_dt));
                IntArrayGuard p_a(aclCreateIntArray(fwd_perm.data(), fwd_perm.size()));
                uint64_t ws = 0;
                aclOpExecutor *exec = nullptr;
                exec_aclnn(s.permute_ws(y_in.t, p_a.a, y_out.t, &ws, &exec),
                           ws, exec, s.permute, "Permute(rr_mm_y)");
            }
            launch_g2(xp_guard.ptr, idx64_ptr, yp_guard.ptr,
                      static_cast<uint32_t>(L), static_cast<uint32_t>(k_len),
                      static_cast<uint32_t>(D), init_bits, bd, aclstream);
            {
                TensorGuard x_in(make_contig_tensor(x_perm_shape, xp_guard.ptr, work_dt));
                TensorGuard x_out(make_contig_tensor(x_shape, x_work_ptr, work_dt));
                IntArrayGuard ip_a(aclCreateIntArray(inv_perm.data(), inv_perm.size()));
                uint64_t ws = 0;
                aclOpExecutor *exec = nullptr;
                exec_aclnn(s.permute_ws(x_in.t, ip_a.a, x_out.t, &ws, &exec),
                           ws, exec, s.permute, "Permute(rr_mm_inv)");
            }
        }
    } else {
        const int nd = static_cast<int>(x_shape.size());
        const bool need_perm = (dim != nd - 1);
        std::vector<int64_t> fwd_perm, inv_perm(nd);
        for (int d = 0; d < nd; ++d) if (d != dim) fwd_perm.push_back(d);
        fwd_perm.push_back(dim);
        for (int k = 0; k < nd; ++k) inv_perm[fwd_perm[k]] = k;

        std::vector<int64_t> x_perm_shape(nd), y_perm_shape(nd);
        for (int k = 0; k < nd; ++k) {
            x_perm_shape[k] = x_shape[fwd_perm[k]];
            y_perm_shape[k] = y_work_shape[fwd_perm[k]];
        }
        const int64_t L = x_perm_shape.back();
        const int64_t K = y_perm_shape.back();
        const int64_t M = op->x->num / L;

        ScopedDeviceScratch xp_guard, yp_guard, idxp_guard, idx64_guard;
        void *xp_ptr = x_work_ptr;
        void *yp_ptr = y_work_ptr;
        void *idxp_ptr = sidx.safe_idx_ptr;

        if (need_perm) {
            xp_guard.init(alloc, static_cast<size_t>(op->x->num) * work_dsize, "rr_g1_xp");
            yp_guard.init(alloc, static_cast<size_t>(op->y->num) * work_dsize, "rr_g1_yp");
            const size_t idx_dsize = (sidx.idx_dt == ACL_INT32) ? 4 : 8;
            idxp_guard.init(alloc, static_cast<size_t>(op->y->num) * idx_dsize, "rr_g1_idxp");
            xp_ptr = xp_guard.ptr;
            yp_ptr = yp_guard.ptr;
            idxp_ptr = idxp_guard.ptr;

            IntArrayGuard p_a(aclCreateIntArray(fwd_perm.data(), fwd_perm.size()));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            {
                TensorGuard y_in(make_contig_tensor(y_work_shape, y_work_ptr, work_dt));
                TensorGuard y_out(make_contig_tensor(y_perm_shape, yp_ptr, work_dt));
                exec_aclnn(s.permute_ws(y_in.t, p_a.a, y_out.t, &ws, &exec),
                           ws, exec, s.permute, "Permute(g1_y)");
            }
            {
                TensorGuard i_in(make_contig_tensor(y_work_shape, sidx.safe_idx_ptr, sidx.idx_dt));
                TensorGuard i_out(make_contig_tensor(y_perm_shape, idxp_ptr, sidx.idx_dt));
                exec_aclnn(s.permute_ws(i_in.t, p_a.a, i_out.t, &ws, &exec),
                           ws, exec, s.permute, "Permute(g1_idx)");
            }
        }

        void *idx64_ptr = idxp_ptr;
        if (sidx.idx_dt != ACL_INT64) {
            idx64_guard.init(alloc, static_cast<size_t>(op->y->num) * 8, "rr_g1_idx64");
            cast_buf(idxp_ptr, sidx.idx_dt, idx64_guard.ptr, ACL_INT64, {M, K});
            idx64_ptr = idx64_guard.ptr;
        }

        auto launch_g1 = get_scatter_g1_kernel(is_max, is_int32);
        INTERNAL_ASSERT(launch_g1 != nullptr);
        const uint32_t n_tiles = static_cast<uint32_t>(M * ((L + 8191) / 8192));
        const uint32_t bd = std::max<uint32_t>(1u, std::min<uint32_t>(static_cast<uint32_t>(ncores), n_tiles));
        launch_g1(xp_ptr, idx64_ptr, yp_ptr,
                  static_cast<uint32_t>(M), static_cast<uint32_t>(L),
                  static_cast<uint32_t>(K), init_bits, bd, aclstream);

        if (need_perm) {
            TensorGuard x_in(make_contig_tensor(x_perm_shape, xp_ptr, work_dt));
            TensorGuard x_out(make_contig_tensor(x_shape, x_work_ptr, work_dt));
            IntArrayGuard ip_a(aclCreateIntArray(inv_perm.data(), inv_perm.size()));
            uint64_t ws = 0;
            aclOpExecutor *exec = nullptr;
            exec_aclnn(s.permute_ws(x_in.t, ip_a.a, x_out.t, &ws, &exec),
                       ws, exec, s.permute, "Permute(g1_inv)");
        }
    }

    if (cast_to_f32) {
        cast_buf(x_work_ptr, ACL_FLOAT, op->x->mem_ptr, acl_dt, x_shape);
    }

    maybe_sync();
}

} // namespace

std::string acl_reindex_unsupported_reason(Op *op) {
    ReindexPlan plan;
    return plan_reindex(static_cast<ReindexOp *>(op), plan);
}

void exec_acl_reindex(Op *base) {
    auto *op = static_cast<ReindexOp *>(base);
    ReindexPlan plan;
    std::string reason = plan_reindex(op, plan);
    USER_CHECK(reason.empty()) << "Unsupported ACL reindex: " << reason;
    if (!op->y->mem_ptr && op->y->size > 0)
        INTERNAL_ASSERT(op->y->alloc(runtime_executor().allocator))
            << "ACL reindex output allocation failed";
    if (plan.kind == LowerKind::Affine)
        run_affine_reindex(op, plan);
    else
        run_gather_reindex(op, plan);
}

std::string acl_reindex_reduce_unsupported_reason(Op *op) {
    ReindexPlan plan;
    return plan_reindex_reduce(static_cast<ReindexReduceOp *>(op), plan);
}

void exec_acl_reindex_reduce(Op *base) {
    auto *op = static_cast<ReindexReduceOp *>(base);
    ReindexPlan plan;
    std::string reason = plan_reindex_reduce(op, plan);
    USER_CHECK(reason.empty()) << "Unsupported ACL reindex_reduce: " << reason;
    if (!op->x->mem_ptr && op->x->size > 0)
        INTERNAL_ASSERT(op->x->alloc(runtime_executor().allocator))
            << "ACL reindex_reduce output allocation failed";
    if (plan.kind == LowerKind::Affine)
        run_affine_reindex_reduce(op, plan);
    else
        run_scatter_reindex_reduce(op, plan);
}

} // namespace jittor
