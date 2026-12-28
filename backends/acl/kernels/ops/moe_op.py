"""Ascend 910B native CANN MoE operators (BF16_NZ, W8A8_NZ, TopK routing, gated shared add).

All optional CANN 8.5+ MoE symbols are resolved dynamically via ``dlsym`` so the
module stays portable across CANN versions. All dimensions and flags are read at
runtime from tensor shapes or the CodeOp data channel (zero per-model recompiles).
"""

from pathlib import Path

import jittor as jt

from ._code import canonical_dtype_name
from .._soc import optional_aclnn_available, soc_name
from ...inference import fp8_e4m3_to_bf16

_ASCENDC_DIR = Path(__file__).resolve().parent.parent / "ascendc"


def _a512(n: int) -> int:
    return (n + 511) & ~511


_MOE_HDR = r"""
#include <dlfcn.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor {
namespace {

template <typename Fn>
static Fn jt_moe_resolve_opapi(const char* name) {
    void* sym = dlsym(RTLD_DEFAULT, name);
    if (!sym) {
        static void* opapi = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
        if (opapi) sym = dlsym(opapi, name);
    }
    CHECK(sym != nullptr) << "ACL MoE requires CANN symbol " << name;
    return reinterpret_cast<Fn>(sym);
}

using AclnnExecFn = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

using MoeGatingGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, int64_t, int64_t, bool,
    const aclTensor*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);

using MoeInitRoutingV2GetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, int64_t, int64_t, int64_t, int64_t, int64_t, bool,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);

using MoeInitRoutingQuantV2GetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);

using GmmWeightNzGetWsFn = aclnnStatus (*)(
    const aclTensorList*, const aclTensorList*, const aclTensorList*,
    const aclTensorList*, const aclTensorList*, const aclTensorList*,
    const aclTensorList*, const aclTensorList*, const aclTensor*,
    const aclTensorList*, const aclTensorList*, const aclTensorList*,
    int64_t, int64_t, int64_t, int64_t, aclIntArray*, int64_t,
    aclTensorList*, aclTensorList*, aclTensorList*, uint64_t*, aclOpExecutor**);

using GmmSwigluQuantNzGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*,
    aclTensor*, aclTensor*, aclTensor*, uint64_t*, aclOpExecutor**);

using SwiGluGetWsFn = aclnnStatus (*)(
    const aclTensor*, int64_t, const aclTensor*, uint64_t*, aclOpExecutor**);

using MoeUnpermuteGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclTensor*, const aclTensor*, bool,
    const aclIntArray*, aclTensor*, uint64_t*, aclOpExecutor**);

using CastGetWsFn = aclnnStatus (*)(
    const aclTensor*, const aclDataType, aclTensor*, uint64_t*, aclOpExecutor**);

}  // namespace
}  // namespace jittor
"""

_GATING_SRC = r"""
    static auto get_ws = jt_moe_resolve_opapi<MoeGatingGetWsFn>(
        "aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize");
    static auto exec_fn = jt_moe_resolve_opapi<AclnnExecFn>(
        "aclnnMoeGatingTopKSoftmaxV2");
    int64_t T = in0->shape[0], E = in0->shape[1], K = out0->shape[1];
    int64_t ren = static_cast<int64_t>(this->data.at("renormalize"));
    int64_t sx[2] = {T, E}, stx[2] = {E, 1};
    int64_t sy[2] = {T, K}, sty[2] = {K, 1};
    aclTensor* tx = aclCreateTensor(sx, 2, ACL_FLOAT, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
    aclTensor* ty = aclCreateTensor(sy, 2, ACL_FLOAT, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
    aclTensor* ti = aclCreateTensor(sy, 2, ACL_INT32, sty, 0, ACL_FORMAT_ND, sy, 2, out1_p);
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    auto st = get_ws(tx, nullptr, K, ren, false, ty, ti, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize failed: " << st;
    st = exec_fn(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
    CHECK(st == ACL_SUCCESS) << "aclnnMoeGatingTopKSoftmaxV2 failed: " << st;
    aclDestroyTensor(tx);
    aclDestroyTensor(ty);
    aclDestroyTensor(ti);
"""

_MOE_BF16_SRC = r"""
    static auto init_ws = jt_moe_resolve_opapi<MoeInitRoutingV2GetWsFn>(
        "aclnnMoeInitRoutingV2GetWorkspaceSize");
    static auto init_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnMoeInitRoutingV2");
    static auto cast_ws = jt_moe_resolve_opapi<CastGetWsFn>("aclnnCastGetWorkspaceSize");
    static auto cast_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnCast");
    static auto gmm_ws = jt_moe_resolve_opapi<GmmWeightNzGetWsFn>(
        "aclnnGroupedMatmulWeightNzGetWorkspaceSize");
    static auto gmm_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnGroupedMatmulWeightNz");
    static auto swi_ws = jt_moe_resolve_opapi<SwiGluGetWsFn>("aclnnSwiGluGetWorkspaceSize");
    static auto swi_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnSwiGlu");
    static auto unp_ws = jt_moe_resolve_opapi<MoeUnpermuteGetWsFn>(
        "aclnnMoeTokenUnpermuteGetWorkspaceSize");
    static auto unp_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnMoeTokenUnpermute");

    int64_t T = in0->shape[0], H = in0->shape[1], K = in1->shape[1];
    int64_t E = in3->shape[0], I2 = in3->shape[1] * 16, I = I2 / 2, TK = T * K;
    auto stream = acl_current_stream();
    auto a512 = [](size_t n) -> size_t { return (n + 511) & ~size_t(511); };
    uint8_t* base = reinterpret_cast<uint8_t*>(out1_p);
    size_t off = 0;
    void* ex_x_p   = base + off; off += a512(size_t(TK) * H * 2);
    void* ex_row_p = base + off; off += a512(size_t(TK) * 4);
    void* cnt32_p  = base + off; off += a512(size_t(E) * 4);
    void* cnt64_p  = base + off; off += a512(size_t(E) * 8);
    void* g1_p     = base + off; off += a512(size_t(TK) * I2 * 2);
    void* act_p    = base + off; off += a512(size_t(TK) * I * 2);
    void* g2_p     = ex_x_p;  // ex_x_p is dead after GMM1 finishes on this stream
    CHECK(off <= static_cast<size_t>(out1->num)) << "MoE BF16 scratch too small";

    int64_t sy[2] = {T, H}, sty[2] = {H, 1};
    int64_t si[2] = {T, K}, sti[2] = {K, 1};
    int64_t sx[2] = {TK, H}, stx[2] = {H, 1};
    int64_t ser[1] = {TK}, ster[1] = {1};
    int64_t sgl[1] = {E}, stgl[1] = {1};
    int64_t sw1[3] = {E, H, I2}, stw1[3] = {H * I2, I2, 1};
    int64_t sw1s[5] = {in3->shape[0], in3->shape[1], in3->shape[2], in3->shape[3], in3->shape[4]};
    int64_t sg1[2] = {TK, I2}, stg1[2] = {I2, 1};
    int64_t sac[2] = {TK, I}, stac[2] = {I, 1};
    int64_t sw2[3] = {E, I, H}, stw2[3] = {I * H, H, 1};
    int64_t sw2s[5] = {in4->shape[0], in4->shape[1], in4->shape[2], in4->shape[3], in4->shape[4]};

    aclTensor* tx = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, in0_p);
    aclTensor* ti = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
    aclTensor* tex = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, ex_x_p);
    aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, ex_row_p);
    aclTensor* tec = aclCreateTensor(sgl, 1, ACL_INT32, stgl, 0, ACL_FORMAT_ND, sgl, 1, cnt32_p);
    uint64_t ws = 0; aclOpExecutor* ex = nullptr;
    auto st = init_ws(tx, ti, TK, 0, E, 0, 2, false, tex, ter, tec, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "InitRoutingV2GetWS failed: " << st;
    st = init_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "InitRoutingV2 failed: " << st;
    aclDestroyTensor(tx); aclDestroyTensor(ti);

    aclTensor* tgl = aclCreateTensor(sgl, 1, ACL_INT64, stgl, 0, ACL_FORMAT_ND, sgl, 1, cnt64_p);
    ws = 0; ex = nullptr;
    st = cast_ws(tec, ACL_INT64, tgl, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE CastGetWS failed: " << st;
    st = cast_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE Cast failed: " << st;
    aclDestroyTensor(tec);

    aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_BF16, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in3_p);
    aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, g1_p);
    aclTensor* x1a[1] = {tex}; aclTensor* w1a[1] = {tw1}; aclTensor* o1a[1] = {tg1};
    aclTensorList* xl1 = aclCreateTensorList(x1a, 1);
    aclTensorList* wl1 = aclCreateTensorList(w1a, 1);
    aclTensorList* ol1 = aclCreateTensorList(o1a, 1);
    ws = 0; ex = nullptr;
    st = gmm_ws(
        xl1, wl1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol1, nullptr, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 GetWS failed: " << st;
    st = gmm_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 failed: " << st;
    aclDestroyTensorList(xl1); aclDestroyTensorList(wl1); aclDestroyTensorList(ol1);

    aclTensor* tg1_s = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, g1_p);
    aclTensor* tac = aclCreateTensor(sac, 2, ACL_BF16, stac, 0, ACL_FORMAT_ND, sac, 2, act_p);
    ws = 0; ex = nullptr;
    st = swi_ws(tg1_s, -1, tac, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE SwiGlu GetWS failed: " << st;
    st = swi_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE SwiGlu failed: " << st;
    aclDestroyTensor(tg1_s);

    aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_BF16, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in4_p);
    aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, g2_p);
    aclTensor* x2a[1] = {tac}; aclTensor* w2a[1] = {tw2}; aclTensor* o2a[1] = {tg2};
    aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
    aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
    aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
    ws = 0; ex = nullptr;
    st = gmm_ws(
        xl2, wl2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 GetWS failed: " << st;
    st = gmm_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 failed: " << st;
    aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(ol2);
    aclDestroyTensor(tgl);

    aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, g2_p);
    aclTensor* tpr = aclCreateTensor(si, 2, ACL_BF16, sti, 0, ACL_FORMAT_ND, si, 2, in2_p);
    aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
    ws = 0; ex = nullptr;
    st = unp_ws(tg2_u, ter, tpr, false, nullptr, ty, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE Unpermute GetWS failed: " << st;
    st = unp_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE Unpermute failed: " << st;
    aclDestroyTensor(tg2_u); aclDestroyTensor(ter); aclDestroyTensor(tpr); aclDestroyTensor(ty);
"""

_MOE_W8A8_SRC = r"""
    static auto initq_ws = jt_moe_resolve_opapi<MoeInitRoutingQuantV2GetWsFn>(
        "aclnnMoeInitRoutingQuantV2GetWorkspaceSize");
    static auto initq_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnMoeInitRoutingQuantV2");
    static auto cast_ws = jt_moe_resolve_opapi<CastGetWsFn>("aclnnCastGetWorkspaceSize");
    static auto cast_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnCast");
    static auto swiq_ws = jt_moe_resolve_opapi<GmmSwigluQuantNzGetWsFn>(
        "aclnnGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize");
    static auto swiq_ex = jt_moe_resolve_opapi<AclnnExecFn>(
        "aclnnGroupedMatmulSwigluQuantWeightNZ");
    static auto gmm_ws = jt_moe_resolve_opapi<GmmWeightNzGetWsFn>(
        "aclnnGroupedMatmulWeightNzGetWorkspaceSize");
    static auto gmm_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnGroupedMatmulWeightNz");
    static auto unp_ws = jt_moe_resolve_opapi<MoeUnpermuteGetWsFn>(
        "aclnnMoeTokenUnpermuteGetWorkspaceSize");
    static auto unp_ex = jt_moe_resolve_opapi<AclnnExecFn>("aclnnMoeTokenUnpermute");

    int64_t T = in0->shape[0], H = in0->shape[1], K = in1->shape[1];
    int64_t E = in3->shape[0], I2 = in3->shape[1] * 32, I = I2 / 2, M = T * K;
    auto stream = acl_current_stream();
    auto a512 = [](size_t n) -> size_t { return (n + 511) & ~size_t(511); };
    uint8_t* base = reinterpret_cast<uint8_t*>(out1_p);
    size_t off = 0;
    void* exp_x_p    = base + off; off += a512(size_t(M) * H);
    void* row_idx_p  = base + off; off += a512(size_t(M) * 4);
    void* cnt_i32_p  = base + off; off += a512(size_t(E) * 4);
    void* cnt_i64_p  = base + off; off += a512(size_t(E) * 8);
    void* dyn_sc1_p  = base + off; off += a512(size_t(M) * 4);
    void* gmm1_out_p = base + off; off += a512(size_t(M) * I);
    void* gmm1_sc_p  = base + off; off += a512(size_t(M) * 4);
    void* gmm2_out_p = base + off; off += a512(size_t(M) * H * 2);
    CHECK(off <= static_cast<size_t>(out1->num)) << "MoE W8A8 scratch too small";

    int64_t sy[2] = {T, H}, sty[2] = {H, 1};
    int64_t si[2] = {T, K}, sti[2] = {K, 1};
    int64_t sx[2] = {M, H}, stx[2] = {H, 1};
    int64_t sm[1] = {M}, stm[1] = {1};
    int64_t se[1] = {E}, ste[1] = {1};
    aclTensor* tx = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, in0_p);
    aclTensor* tidx = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
    aclTensor* tex = aclCreateTensor(sx, 2, ACL_INT8, stx, 0, ACL_FORMAT_ND, sx, 2, exp_x_p);
    aclTensor* trow = aclCreateTensor(sm, 1, ACL_INT32, stm, 0, ACL_FORMAT_ND, sm, 1, row_idx_p);
    aclTensor* tcnt32 = aclCreateTensor(se, 1, ACL_INT32, ste, 0, ACL_FORMAT_ND, se, 1, cnt_i32_p);
    aclTensor* tdyn1 = aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, dyn_sc1_p);
    uint64_t ws = 0; aclOpExecutor* ex = nullptr;
    auto st = initq_ws(
        tx, tidx, nullptr, nullptr, M, 0, E, 0, 1, false, 1,
        tex, trow, tcnt32, nullptr, tdyn1, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2GetWS failed: " << st;
    st = initq_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2 failed: " << st;
    aclDestroyTensor(tx); aclDestroyTensor(tidx);

    aclTensor* tcnt64 = aclCreateTensor(se, 1, ACL_INT64, ste, 0, ACL_FORMAT_ND, se, 1, cnt_i64_p);
    ws = 0; ex = nullptr;
    st = cast_ws(tcnt32, ACL_INT64, tcnt64, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 Cast GetWS failed: " << st;
    st = cast_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 Cast failed: " << st;
    aclDestroyTensor(tcnt32);

    int64_t sw1[3] = {E, H, I2}, stw1[3] = {H * I2, I2, 1};
    int64_t sw1s[5] = {in3->shape[0], in3->shape[1], in3->shape[2], in3->shape[3], in3->shape[4]};
    int64_t ssc1[2] = {E, I2}, stsc1[2] = {I2, 1};
    int64_t sg1[2] = {M, I}, stg1[2] = {I, 1};
    aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_INT8, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in3_p);
    aclTensor* tw1s = aclCreateTensor(ssc1, 2, ACL_FLOAT, stsc1, 0, ACL_FORMAT_ND, ssc1, 2, in4_p);
    aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_INT8, stg1, 0, ACL_FORMAT_ND, sg1, 2, gmm1_out_p);
    aclTensor* tg1s = aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, gmm1_sc_p);
    ws = 0; ex = nullptr;
    st = swiq_ws(tex, tw1, nullptr, nullptr, tw1s, tdyn1, tcnt64, tg1, tg1s, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE SwigluQuantWeightNZ GetWS failed: " << st;
    st = swiq_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE SwigluQuantWeightNZ failed: " << st;
    aclDestroyTensor(tex); aclDestroyTensor(tw1); aclDestroyTensor(tw1s); aclDestroyTensor(tdyn1);

    int64_t sw2[3] = {E, I, H}, stw2[3] = {I * H, H, 1};
    int64_t sw2s[5] = {in5->shape[0], in5->shape[1], in5->shape[2], in5->shape[3], in5->shape[4]};
    int64_t ssc2[2] = {E, H}, stsc2[2] = {H, 1};
    aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_INT8, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in5_p);
    aclTensor* tw2s = aclCreateTensor(ssc2, 2, ACL_BF16, stsc2, 0, ACL_FORMAT_ND, ssc2, 2, in6_p);
    aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, gmm2_out_p);
    aclTensor* x2a[1] = {tg1}; aclTensor* w2a[1] = {tw2}; aclTensor* s2a[1] = {tw2s};
    aclTensor* xs2a[1] = {tg1s}; aclTensor* o2a[1] = {tg2};
    aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
    aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
    aclTensorList* sl2 = aclCreateTensorList(s2a, 1);
    aclTensorList* xsl2 = aclCreateTensorList(xs2a, 1);
    aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
    ws = 0; ex = nullptr;
    st = gmm_ws(
        xl2, wl2, nullptr, sl2, nullptr, nullptr, nullptr, xsl2,
        tcnt64, nullptr, nullptr, nullptr, 3, 0, 0, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 GetWS failed: " << st;
    st = gmm_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 failed: " << st;
    aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(sl2);
    aclDestroyTensorList(xsl2); aclDestroyTensorList(ol2); aclDestroyTensor(tcnt64);

    aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, gmm2_out_p);
    aclTensor* tpr = aclCreateTensor(si, 2, ACL_BF16, sti, 0, ACL_FORMAT_ND, si, 2, in2_p);
    aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
    ws = 0; ex = nullptr;
    st = unp_ws(tg2_u, trow, tpr, false, nullptr, ty, &ws, &ex);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 Unpermute GetWS failed: " << st;
    st = unp_ex(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
    CHECK(st == ACL_SUCCESS) << "MoE W8A8 Unpermute failed: " << st;
    aclDestroyTensor(tg2_u); aclDestroyTensor(trow); aclDestroyTensor(tpr); aclDestroyTensor(ty);
"""

_GATED_SHARED_PATH = str(_ASCENDC_DIR / "moe_gated_shared.cpp").replace("\\", "/")
_MOE_GATED_HDR = f"""
#include <fstream>
#include <sstream>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor {{ namespace {{
using MoeGatedSharedFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, uint32_t, void*);
static const string& jt_moe_gated_src() {{
    static const string s = []() -> string {{
        std::ifstream ifs(R"JTPATH({_GATED_SHARED_PATH})JTPATH");
        CHECK(ifs.good()) << "Cannot open AscendC kernel source: " << R"JTPATH({_GATED_SHARED_PATH})JTPATH";
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }}();
    return s;
}}
static MoeGatedSharedFn jt_moe_gated_fn() {{
    static MoeGatedSharedFn fn = reinterpret_cast<MoeGatedSharedFn>(
        acl_compile_ascendc_kernel("acl_asc_moe_gated_v1c", jt_moe_gated_src(), "acl_moe_add_gated_shared_launch"));
    return fn;
}}
static inline uint32_t jt_moe_gated_nblk(int32_t total) {{
    int32_t cores = acl_ascendc_vector_cores();
    int32_t n = total < cores ? total : cores;
    return static_cast<uint32_t>(n > 0 ? n : 1);
}}
}}}}
"""

_MOE_GATED_SRC = r"""
    auto fn = jt_moe_gated_fn();
    CHECK(fn != nullptr) << "acl_moe_add_gated_shared compile failed";
    int32_t N = static_cast<int32_t>(in1->shape[0]);
    int32_t H = static_cast<int32_t>(in1->shape[1]);
    int32_t cores = acl_ascendc_vector_cores();
    int32_t nt = (H <= 2048 && N >= cores) ? 1 : ((H + 1023) / 1024);
    fn(in0_p, in1_p, in2_p, out0_p, N, H, nt,
       jt_moe_gated_nblk(N * nt), acl_current_stream());
    acl_ascendc_maybe_sync();
"""


def _moe_op_pair_available(op_name: str) -> bool:
    return (
        optional_aclnn_available(f"{op_name}GetWorkspaceSize")
        and optional_aclnn_available(op_name)
    )


def has_acl_moe() -> bool:
    """Return whether Ascend 910B CANN MoE BF16_NZ operators are available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return (
        soc_name().startswith("Ascend910B")
        and _moe_op_pair_available("aclnnMoeGatingTopKSoftmaxV2")
        and _moe_op_pair_available("aclnnMoeInitRoutingV2")
        and _moe_op_pair_available("aclnnGroupedMatmulWeightNz")
        and _moe_op_pair_available("aclnnSwiGlu")
        and _moe_op_pair_available("aclnnMoeTokenUnpermute")
        and _moe_op_pair_available("aclnnCast")
    )


def has_acl_moe_w8a8() -> bool:
    """Return whether Ascend 910B CANN MoE W8A8_NZ operators are available."""
    if not getattr(jt.compiler, "has_acl", False):
        return False
    return (
        soc_name().startswith("Ascend910B")
        and _moe_op_pair_available("aclnnMoeGatingTopKSoftmaxV2")
        and _moe_op_pair_available("aclnnMoeInitRoutingQuantV2")
        and _moe_op_pair_available("aclnnGroupedMatmulSwigluQuantWeightNZ")
        and _moe_op_pair_available("aclnnGroupedMatmulWeightNz")
        and _moe_op_pair_available("aclnnMoeTokenUnpermute")
        and _moe_op_pair_available("aclnnCast")
    )


def acl_moe_gating_topk_softmax(logits, top_k, renormalize=True):
    """Fused softmax + top-k + optional renormalization via CANN MoeGatingTopKSoftmaxV2."""
    if canonical_dtype_name(logits.dtype) != "float32":
        logits = logits.float32()
    logits = logits.contiguous()
    if len(logits.shape) != 2:
        raise ValueError(f"acl_moe_gating_topk_softmax expects 2D logits, got {tuple(logits.shape)}")
    t_dim, e_dim = int(logits.shape[0]), int(logits.shape[1])
    k_val = int(top_k)
    if k_val <= 0 or k_val > e_dim:
        raise ValueError(f"acl_moe_gating_topk_softmax invalid top_k={k_val} for num_experts={e_dim}")
    if t_dim == 0:
        return jt.empty((0, k_val), dtype="float32"), jt.empty((0, k_val), dtype="int32")
    return jt.code(
        [(t_dim, k_val), (t_dim, k_val)],
        ["float32", "int32"],
        [logits],
        cuda_header=_MOE_HDR,
        cuda_src=_GATING_SRC,
        data={"renormalize": 1.0 if renormalize else 0.0},
        backend="acl",
    )


def _to_nz_3d_bf16_from_enk(w_enk):
    e_dim, n_dim, k_dim = int(w_enk.shape[0]), int(w_enk.shape[1]), int(w_enk.shape[2])
    return w_enk.reshape(e_dim, n_dim // 16, 16, k_dim // 16, 16).permute(0, 1, 3, 4, 2).contiguous()


def _to_nz_3d_int8_from_enk(w_enk):
    e_dim, n_dim, k_dim = int(w_enk.shape[0]), int(w_enk.shape[1]), int(w_enk.shape[2])
    return w_enk.reshape(e_dim, n_dim // 32, 32, k_dim // 16, 16).permute(0, 1, 3, 4, 2).contiguous()


def _quant_bf16_chunk_to_int8_nz(bf_enk, sc_dt):
    bf_f32 = bf_enk.float32()
    max_res = jt.abs(bf_f32).max(dim=2)
    amax = jt.maximum(max_res[0] if isinstance(max_res, tuple) else max_res, 1e-8)
    sc = amax / 127.0
    q_enk = jt.clamp(jt.round(bf_f32 / sc.unsqueeze(2)), -127.0, 127.0).int8()
    q_nz = _to_nz_3d_int8_from_enk(q_enk)
    sc_out = sc if sc_dt == "float32" else sc.bfloat16()
    return q_nz, sc_out


def acl_unpack_bf16_moe_weights_nz(w_nz, num_experts, out_features, in_features):
    """Exact bit-for-bit inverse of ``acl_pack_moe_weights_nz(..., mode='bf16_nz')``."""
    with jt.no_grad():
        return w_nz.permute(0, 1, 4, 2, 3).reshape((int(num_experts), int(out_features), int(in_features))).contiguous()


def acl_pack_moe_weights_nz(w_bf_enk, mode="bf16_nz", chunk_experts=64, scale_dtype="bfloat16"):
    """Pack native BF16 expert weights ``[E, N, K]`` to 5D FRACTAL_NZ on device."""
    if isinstance(chunk_experts, bool) or not isinstance(chunk_experts, int) or chunk_experts <= 0:
        raise ValueError(f"chunk_experts must be a positive integer, got {chunk_experts!r}")
    if len(w_bf_enk.shape) != 3:
        raise NotImplementedError(f"ACL MoE NZ packing requires 3D weights [E, N, K], got {tuple(w_bf_enk.shape)}")
    if canonical_dtype_name(w_bf_enk.dtype) != "bfloat16":
        raise NotImplementedError(f"ACL native MoE NZ packing requires bfloat16 weights, got {w_bf_enk.dtype}")
    if mode not in ("bf16_nz", "w8a8_nz"):
        raise ValueError(f"Unsupported ACL MoE packing mode: {mode!r}")
    if scale_dtype not in ("float32", "bfloat16"):
        raise ValueError(f"Unsupported ACL MoE scale_dtype: {scale_dtype!r}")
    e_dim, n_dim, k_dim = int(w_bf_enk.shape[0]), int(w_bf_enk.shape[1]), int(w_bf_enk.shape[2])
    c0 = 16 if mode == "bf16_nz" else 32
    if k_dim % 16 != 0 or n_dim % c0 != 0:
        raise NotImplementedError(f"ACL MoE NZ requires aligned N/K, got N={n_dim}, K={k_dim}, mode={mode}")
    with jt.no_grad():
        if mode == "bf16_nz":
            if e_dim * n_dim * k_dim * 2 <= 512 * 1024 * 1024:
                out_nz = _to_nz_3d_bf16_from_enk(w_bf_enk).stop_grad()
                jt.sync([out_nz])
                return out_nz, None
            out_nz = jt.empty((e_dim, n_dim // 16, k_dim // 16, 16, 16), dtype="bfloat16").stop_grad()
            for s in range(0, e_dim, chunk_experts):
                e = min(e_dim, s + chunk_experts)
                out_nz[s:e] = _to_nz_3d_bf16_from_enk(w_bf_enk[s:e])
                jt.sync([out_nz])
            return out_nz, None
        sc_dt = "float32" if scale_dtype == "float32" else "bfloat16"
        out_nz = jt.empty((e_dim, n_dim // 32, k_dim // 16, 16, 32), dtype="int8").stop_grad()
        out_sc = jt.empty((e_dim, n_dim), dtype=sc_dt).stop_grad()
        for s in range(0, e_dim, chunk_experts):
            e = min(e_dim, s + chunk_experts)
            q_nz, sc_c = _quant_bf16_chunk_to_int8_nz(w_bf_enk[s:e], sc_dt)
            out_nz[s:e] = q_nz
            out_sc[s:e] = sc_c
            jt.sync([out_nz, out_sc])
        return out_nz, out_sc


def acl_pack_fp8_moe_weights_nz(
    w_u8_enk,
    scale_inv,
    mode="bf16_nz",
    block_size=(128, 128),
    chunk_experts=32,
    scale_dtype="bfloat16",
):
    """Convert block-FP8 expert weights ``[E, N, K]`` to 5D FRACTAL_NZ on device."""
    if isinstance(chunk_experts, bool) or not isinstance(chunk_experts, int) or chunk_experts <= 0:
        raise ValueError(f"chunk_experts must be a positive integer, got {chunk_experts!r}")
    if len(block_size) != 2:
        raise ValueError(f"block_size must be a 2-tuple (bn, bk), got {block_size!r}")
    bn, bk = int(block_size[0]), int(block_size[1])
    if bn <= 0 or bk <= 0:
        raise ValueError(f"block_size dimensions must be positive, got {(bn, bk)}")
    if len(w_u8_enk.shape) != 3 or len(scale_inv.shape) != 3:
        raise NotImplementedError(
            f"ACL MoE NZ packing only supports 3D block-FP8 weights and scales, "
            f"got w={tuple(w_u8_enk.shape)} scale={tuple(scale_inv.shape)}"
        )
    if mode not in ("bf16_nz", "w8a8_nz"):
        raise ValueError(f"Unsupported ACL MoE packing mode: {mode!r}")
    if scale_dtype not in ("float32", "bfloat16"):
        raise ValueError(f"Unsupported ACL MoE scale_dtype: {scale_dtype!r}")
    e_dim, n_dim, k_dim = int(w_u8_enk.shape[0]), int(w_u8_enk.shape[1]), int(w_u8_enk.shape[2])
    if (int(scale_inv.shape[0]) != e_dim
            or int(scale_inv.shape[1]) != (n_dim + bn - 1) // bn
            or int(scale_inv.shape[2]) != (k_dim + bk - 1) // bk):
        raise NotImplementedError(
            f"ACL MoE scale shape mismatch: w={tuple(w_u8_enk.shape)} "
            f"scale={tuple(scale_inv.shape)} block_size={(bn, bk)}"
        )
    if e_dim > 1 and n_dim % bn != 0:
        raise NotImplementedError(
            f"ACL MoE batched FP8 dequant requires N % bn == 0, got N={n_dim}, bn={bn}"
        )
    c0 = 16 if mode == "bf16_nz" else 32
    if k_dim % 32 != 0 or n_dim % c0 != 0:
        raise NotImplementedError(f"ACL MoE NZ requires aligned N/K, got N={n_dim}, K={k_dim}, mode={mode}")
    with jt.no_grad():
        if mode == "bf16_nz":
            out_nz = jt.empty((e_dim, n_dim // 16, k_dim // 16, 16, 16), dtype="bfloat16").stop_grad()
            for s in range(0, e_dim, chunk_experts):
                e = min(e_dim, s + chunk_experts)
                c = e - s
                w2d = w_u8_enk[s:e].reshape(c * n_dim, k_dim)
                sc2d = scale_inv[s:e].reshape(c * int(scale_inv.shape[1]), int(scale_inv.shape[2]))
                bf = fp8_e4m3_to_bf16(w2d, sc2d, block_size=(bn, bk)).reshape(c, n_dim, k_dim)
                out_nz[s:e] = _to_nz_3d_bf16_from_enk(bf)
                jt.sync([out_nz])
            return out_nz, None
        sc_dt = "float32" if scale_dtype == "float32" else "bfloat16"
        out_nz = jt.empty((e_dim, n_dim // 32, k_dim // 16, 16, 32), dtype="int8").stop_grad()
        out_sc = jt.empty((e_dim, n_dim), dtype=sc_dt).stop_grad()
        for s in range(0, e_dim, chunk_experts):
            e = min(e_dim, s + chunk_experts)
            c = e - s
            w2d = w_u8_enk[s:e].reshape(c * n_dim, k_dim)
            sc2d = scale_inv[s:e].reshape(c * int(scale_inv.shape[1]), int(scale_inv.shape[2]))
            bf = fp8_e4m3_to_bf16(w2d, sc2d, block_size=(bn, bk)).reshape(c, n_dim, k_dim)
            q_nz, sc_c = _quant_bf16_chunk_to_int8_nz(bf, sc_dt)
            out_nz[s:e] = q_nz
            out_sc[s:e] = sc_c
            jt.sync([out_nz, out_sc])
        return out_nz, out_sc


def _prepare_acl_moe_inputs(
    x, w13_nz, w2_nz, topk_weights, topk_ids, num_experts, intermediate_size, expected_w_dtype, label
):
    if canonical_dtype_name(x.dtype) != "bfloat16" or len(x.shape) != 2:
        raise TypeError(f"{label} requires 2D bfloat16 x, got {x.dtype} {tuple(x.shape)}")
    t_dim, h_dim = int(x.shape[0]), int(x.shape[1])
    e_dim = int(num_experts)
    i_dim = int(intermediate_size)
    c0 = 16 if expected_w_dtype == "bfloat16" else 32
    if (e_dim <= 0 or h_dim <= 0 or i_dim <= 0
            or (h_dim % 16) != 0 or (h_dim % c0) != 0
            or (i_dim % 16) != 0 or ((2 * i_dim) % c0) != 0):
        raise ValueError(
            f"{label} requires aligned positive dims (E>0, H%{c0}==0, I%16==0, 2I%{c0}==0), "
            f"got E={e_dim} H={h_dim} I={i_dim}"
        )
    exp_w13 = (e_dim, (2 * i_dim) // c0, h_dim // 16, 16, c0)
    exp_w2 = (e_dim, h_dim // c0, i_dim // 16, 16, c0)
    if (len(w13_nz.shape) != 5 or len(w2_nz.shape) != 5
            or canonical_dtype_name(w13_nz.dtype) != expected_w_dtype
            or canonical_dtype_name(w2_nz.dtype) != expected_w_dtype
            or tuple(int(d) for d in w13_nz.shape) != exp_w13
            or tuple(int(d) for d in w2_nz.shape) != exp_w2):
        raise TypeError(
            f"{label} weight mismatch: expected {expected_w_dtype} {exp_w13}/{exp_w2}, "
            f"got {w13_nz.dtype}{tuple(w13_nz.shape)}/{w2_nz.dtype}{tuple(w2_nz.shape)}"
        )
    if len(topk_ids.shape) != 2 or int(topk_ids.shape[0]) != t_dim or int(topk_ids.shape[1]) <= 0:
        raise ValueError(f"ACL MoE routing ids shape mismatch: x={tuple(x.shape)} ids={tuple(topk_ids.shape)}")
    k_val = int(topk_ids.shape[1])
    if len(topk_weights.shape) != 2 or tuple(int(d) for d in topk_weights.shape) != (t_dim, k_val):
        raise ValueError(f"ACL MoE routing weights shape mismatch: x={tuple(x.shape)} probs={tuple(topk_weights.shape)}")
    x = x.contiguous()
    if canonical_dtype_name(topk_ids.dtype) != "int32":
        topk_ids = topk_ids.int32()
    topk_ids = topk_ids.contiguous()
    probs_bf16 = (
        topk_weights.bfloat16()
        if canonical_dtype_name(topk_weights.dtype) != "bfloat16"
        else topk_weights
    ).contiguous()
    return x, topk_ids, probs_bf16, t_dim, h_dim, k_val, e_dim, i_dim


def acl_fused_moe_bf16_nz(x, w13_nz, w2_nz, topk_weights, topk_ids, num_experts, intermediate_size):
    """Single-dispatch CANN BF16_NZ MoE: InitRoutingV2 -> GMM1 -> SwiGlu -> GMM2 -> Unpermute."""
    x, topk_ids, probs_bf16, t_dim, h_dim, k_val, e_dim, i_dim = _prepare_acl_moe_inputs(
        x, w13_nz, w2_nz, topk_weights, topk_ids,
        num_experts, intermediate_size, "bfloat16", "acl_fused_moe_bf16_nz",
    )
    if t_dim == 0:
        return jt.empty((0, h_dim), dtype="bfloat16")
    tk = t_dim * k_val
    sc_bytes = (
        _a512(tk * h_dim * 2) + _a512(tk * 4) + _a512(e_dim * 4) + _a512(e_dim * 8)
        + _a512(tk * (2 * i_dim) * 2) + _a512(tk * i_dim * 2)
    )
    y, _ = jt.code(
        [(t_dim, h_dim), (sc_bytes,)],
        ["bfloat16", "uint8"],
        [x, topk_ids, probs_bf16, w13_nz, w2_nz],
        cuda_header=_MOE_HDR,
        cuda_src=_MOE_BF16_SRC,
        backend="acl",
    )
    return y


def acl_fused_moe_w8a8_nz(
    x, w13_i8_nz, w13_sc, w2_i8_nz, w2_sc_bf16, topk_weights, topk_ids, num_experts, intermediate_size
):
    """Single-dispatch CANN W8A8_NZ MoE: InitRoutingQuantV2 -> SwigluQuantWeightNZ -> GMM2 -> Unpermute."""
    x, topk_ids, probs_bf16, t_dim, h_dim, k_val, e_dim, i_dim = _prepare_acl_moe_inputs(
        x, w13_i8_nz, w2_i8_nz, topk_weights, topk_ids,
        num_experts, intermediate_size, "int8", "acl_fused_moe_w8a8_nz",
    )
    if tuple(int(d) for d in w13_sc.shape) != (e_dim, 2 * i_dim) or tuple(int(d) for d in w2_sc_bf16.shape) != (e_dim, h_dim):
        raise ValueError(
            f"ACL MoE W8A8 scale shape mismatch: w13_sc={tuple(w13_sc.shape)}, w2_sc={tuple(w2_sc_bf16.shape)}"
        )
    w13_sc_f32 = (w13_sc.float32() if canonical_dtype_name(w13_sc.dtype) != "float32" else w13_sc).contiguous()
    w2_sc_bf = (w2_sc_bf16.bfloat16() if canonical_dtype_name(w2_sc_bf16.dtype) != "bfloat16" else w2_sc_bf16).contiguous()
    if t_dim == 0:
        return jt.empty((0, h_dim), dtype="bfloat16")
    tk = t_dim * k_val
    sc_bytes = (
        _a512(tk * h_dim) + _a512(tk * 4) + _a512(e_dim * 4) + _a512(e_dim * 8)
        + _a512(tk * 4) + _a512(tk * i_dim) + _a512(tk * 4) + _a512(tk * h_dim * 2)
    )
    y, _ = jt.code(
        [(t_dim, h_dim), (sc_bytes,)],
        ["bfloat16", "uint8"],
        [x, topk_ids, probs_bf16, w13_i8_nz, w13_sc_f32, w2_i8_nz, w2_sc_bf],
        cuda_header=_MOE_HDR,
        cuda_src=_MOE_W8A8_SRC,
        backend="acl",
    )
    return y


def acl_moe_add_gated_shared(routed, shared, gate_logit):
    """Fused BF16 ``routed + sigmoid(gate_logit) * shared`` in one AscendC kernel."""
    if (len(routed.shape) != 2 or len(shared.shape) != 2
            or tuple(int(d) for d in routed.shape) != tuple(int(d) for d in shared.shape)):
        raise ValueError(
            f"acl_moe_add_gated_shared requires matching 2D routed/shared, "
            f"got {tuple(routed.shape)} vs {tuple(shared.shape)}"
        )
    if (canonical_dtype_name(routed.dtype) != "bfloat16"
            or canonical_dtype_name(shared.dtype) != "bfloat16"
            or canonical_dtype_name(gate_logit.dtype) != "bfloat16"):
        raise TypeError(
            f"acl_moe_add_gated_shared requires bfloat16 inputs, "
            f"got {routed.dtype}, {shared.dtype}, {gate_logit.dtype}"
        )
    n_rows, h_dim = int(shared.shape[0]), int(shared.shape[1])
    g_shape = tuple(int(d) for d in gate_logit.shape)
    if g_shape not in ((n_rows,), (n_rows, 1)):
        raise ValueError(
            f"acl_moe_add_gated_shared requires gate_logit shape ({n_rows},) or ({n_rows}, 1), got {g_shape}"
        )
    if n_rows == 0:
        return jt.empty((0, h_dim), dtype="bfloat16")
    if not routed._storage_is_contiguous():
        routed = routed.contiguous()
    if not shared._storage_is_contiguous():
        shared = shared.contiguous()
    if not gate_logit._storage_is_contiguous():
        gate_logit = gate_logit.contiguous()
    return jt.code(
        [(n_rows, h_dim)],
        ["bfloat16"],
        [routed, shared, gate_logit],
        cuda_header=_MOE_GATED_HDR,
        cuda_src=_MOE_GATED_SRC,
        backend="acl",
    )[0]
