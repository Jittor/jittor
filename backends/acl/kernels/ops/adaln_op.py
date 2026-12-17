"""General-purpose Ascend C fused AdaLN / indexed gated-RMSNorm kernels for ACL."""

import math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
from .._soc import soc_name


_ELEM_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
}

_ADALN_HEADER = r'''
#include <cstdint>
#include <cstring>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"

namespace jittor {
namespace {

using JtAdalnGateFn = void (*)(
    const void*, const void*, const void*, const void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);

using JtAdalnRmsFn = void (*)(
    const void*, const void*, const void*, const void*, const void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);

using JtAdalnGateRmsFn = void (*)(
    const void*, const void*, const void*, const void*, const void*, const void*, const void*,
    void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);

static const string& jt_adaln_ascendc_src() {
    static const string src =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <acl/acl.h>\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(
using namespace AscendC;

__aicore__ inline int64_t jt_read_idx(GM_ADDR idx_ptr, uint32_t r, uint32_t T, uint32_t idx_is_i64) {
    if (T <= 1u) return 0;
    int64_t v = idx_is_i64
        ? reinterpret_cast<const __gm__ int64_t*>(idx_ptr)[r]
        : static_cast<int64_t>(reinterpret_cast<const __gm__ int32_t*>(idx_ptr)[r]);
    if (v < 0) v = 0;
    if (static_cast<uint64_t>(v) >= static_cast<uint64_t>(T)) v = static_cast<int64_t>(T - 1u);
    return v;
}

template <typename T>
__aicore__ inline void jt_load_row_to_f32(
    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t row_off, uint32_t H)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base) + row_off, H);
    LocalTensor<T> l = q.AllocTensor<T>();
    DataCopy(l, g, H);
    q.EnQue(l);
    l = q.DeQue<T>();
    Cast(dst, l, RoundMode::CAST_NONE, H);
    q.FreeTensor(l);
}

template <>
__aicore__ inline void jt_load_row_to_f32<float>(
    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t row_off, uint32_t H)
{
    GlobalTensor<float> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base) + row_off, H);
    LocalTensor<float> l = q.AllocTensor<float>();
    DataCopy(l, g, H);
    q.EnQue(l);
    l = q.DeQue<float>();
    Muls(dst, l, 1.0f, H);
    q.FreeTensor(l);
}

__aicore__ inline float jt_row_rsqrt(
    LocalTensor<float>& sq, LocalTensor<float>& red,
    LocalTensor<float>& t1, LocalTensor<float>& t2,
    uint32_t H, float inv_h, float eps, event_t ev_v_s)
{
    const uint32_t full64 = H >> 6;
    const uint32_t tail = H & 63u;
    if (full64 > 0u) {
        WholeReduceSum<float>(red, sq, 64, static_cast<int32_t>(full64), 1, 1, 8);
        if (full64 <= 64u) {
            WholeReduceSum<float>(t2, red, static_cast<int32_t>(full64), 1, 1, 1, 8);
        } else {
            const uint32_t f2 = full64 >> 6;
            const uint32_t r2 = full64 & 63u;
            WholeReduceSum<float>(t1, red, 64, static_cast<int32_t>(f2), 1, 1, 8);
            WholeReduceSum<float>(t2, t1, static_cast<int32_t>(f2), 1, 1, 1, 8);
            if (r2 > 0u) {
                WholeReduceSum<float>(t1, red[f2 << 6], static_cast<int32_t>(r2), 1, 1, 1, 8);
                Add(t2, t2, t1, 8);
            }
        }
    }
    if (tail > 0u) {
        WholeReduceSum<float>(t1, sq[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8);
        if (full64 > 0u) {
            Add(t2, t2, t1, 8);
        } else {
            Muls(t2, t1, 1.0f, 8);
        }
    }
    Muls(t2, t2, inv_h, 8);
    Adds(t2, t2, eps, 8);
    Sqrt(t2, t2, 8);
    SetFlag<HardEvent::V_S>(ev_v_s);
    WaitFlag<HardEvent::V_S>(ev_v_s);
    return 1.0f / t2.GetValue(0);
}

template <typename T>
__aicore__ inline void jt_adaln_gate_impl(
    GM_ADDR x_ptr, GM_ADDR g_ptr, GM_ADDR o_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t idx_is_i64)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t bid = GetBlockIdx();
    const uint32_t r_base = R / blocks;
    const uint32_t r_rem = R % blocks;
    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);
    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);
    if (r_begin >= r_end) return;

    const uint32_t elem_bytes = sizeof(T);
    const uint32_t qdepth = (H * elem_bytes <= 8192u) ? 2u : 1u;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qx, qo;
    TQue<QuePosition::VECIN, 1> qg;
    TQue<QuePosition::VECOUT, 2> qy;
    TBuf<QuePosition::VECCALC> bgf, bxf, bof;
    pipe.InitBuffer(qx, qdepth, H * elem_bytes);
    pipe.InitBuffer(qo, qdepth, H * elem_bytes);
    pipe.InitBuffer(qg, 1, H * elem_bytes);
    pipe.InitBuffer(qy, qdepth, H * elem_bytes);
    pipe.InitBuffer(bgf, H * 4u);
    pipe.InitBuffer(bxf, H * 4u);
    pipe.InitBuffer(bof, H * 4u);

    LocalTensor<float> gf = bgf.Get<float>();
    LocalTensor<float> xf = bxf.Get<float>();
    LocalTensor<float> of = bof.Get<float>();
    int64_t last_idx = -1;

    for (uint32_t r = r_begin; r < r_end; ++r) {
        const int64_t idx = jt_read_idx(idx_ptr, r, T_g, idx_is_i64);
        if (idx != last_idx) {
            jt_load_row_to_f32<T>(qg, gf, g_ptr, idx * static_cast<int64_t>(H), H);
            last_idx = idx;
        }
        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);
        GlobalTensor<T> gx, go, gy;
        gx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_ptr) + off, H);
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(o_ptr) + off, H);
        gy.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_ptr) + off, H);

        LocalTensor<T> lx = qx.AllocTensor<T>();
        LocalTensor<T> lo = qo.AllocTensor<T>();
        DataCopy(lx, gx, H);
        DataCopy(lo, go, H);
        qx.EnQue(lx);
        qo.EnQue(lo);

        lx = qx.DeQue<T>();
        lo = qo.DeQue<T>();
        LocalTensor<T> ly = qy.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Mul(of, gf, lo, H);
            Add(ly, lx, of, H);
        } else {
            Cast(xf, lx, RoundMode::CAST_NONE, H);
            Cast(of, lo, RoundMode::CAST_NONE, H);
            Mul(of, gf, of, H);
            Add(xf, xf, of, H);
            Cast(ly, xf, RoundMode::CAST_RINT, H);
        }
        qx.FreeTensor(lx);
        qo.FreeTensor(lo);
        qy.EnQue(ly);

        ly = qy.DeQue<T>();
        DataCopy(gy, ly, H);
        qy.FreeTensor(ly);
    }
}

template <typename T>
__aicore__ inline void jt_adaln_rms_impl(
    GM_ADDR x_ptr, GM_ADDR w_ptr, GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,
    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps, uint32_t idx_is_i64)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t bid = GetBlockIdx();
    const uint32_t r_base = R / blocks;
    const uint32_t r_rem = R % blocks;
    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);
    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);
    if (r_begin >= r_end) return;

    const uint32_t elem_bytes = sizeof(T);
    const uint32_t qdepth = (H * elem_bytes <= 8192u) ? 2u : 1u;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qx;
    TQue<QuePosition::VECIN, 1> qaux;
    TQue<QuePosition::VECOUT, 2> qy;
    TBuf<QuePosition::VECCALC> bwf, bscf, bshf, bxf, bsq, bred, bt1, bt2;
    pipe.InitBuffer(qx, qdepth, H * elem_bytes);
    pipe.InitBuffer(qaux, 1, H * elem_bytes);
    pipe.InitBuffer(qy, qdepth, H * elem_bytes);
    pipe.InitBuffer(bwf, H * 4u);
    pipe.InitBuffer(bscf, H * 4u);
    pipe.InitBuffer(bshf, H * 4u);
    pipe.InitBuffer(bxf, H * 4u);
    pipe.InitBuffer(bsq, H * 4u);
    pipe.InitBuffer(bred, 256u * 4u);
    pipe.InitBuffer(bt1, 64u * 4u);
    pipe.InitBuffer(bt2, 64u * 4u);

    LocalTensor<float> wf = bwf.Get<float>();
    LocalTensor<float> scf = bscf.Get<float>();
    LocalTensor<float> shf = bshf.Get<float>();
    LocalTensor<float> xf = bxf.Get<float>();
    LocalTensor<float> sq = bsq.Get<float>();
    LocalTensor<float> red = bred.Get<float>();
    LocalTensor<float> t1 = bt1.Get<float>();
    LocalTensor<float> t2 = bt2.Get<float>();

    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    const float inv_h = 1.0f / static_cast<float>(static_cast<int32_t>(H));

    jt_load_row_to_f32<T>(qaux, wf, w_ptr, 0, H);
    int64_t last_sc = -1;
    int64_t last_sh = -1;

    for (uint32_t r = r_begin; r < r_end; ++r) {
        const int64_t isc = jt_read_idx(idx_ptr, r, T_sc, idx_is_i64);
        if (isc != last_sc) {
            jt_load_row_to_f32<T>(qaux, scf, sc_ptr, isc * static_cast<int64_t>(H), H);
            Adds(scf, scf, 1.0f, H);
            Mul(scf, scf, wf, H);
            last_sc = isc;
        }
        const int64_t ish = jt_read_idx(idx_ptr, r, T_sh, idx_is_i64);
        if (ish != last_sh) {
            jt_load_row_to_f32<T>(qaux, shf, sh_ptr, ish * static_cast<int64_t>(H), H);
            last_sh = ish;
        }

        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);
        GlobalTensor<T> gx, gy;
        gx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_ptr) + off, H);
        gy.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_ptr) + off, H);

        LocalTensor<T> lx = qx.AllocTensor<T>();
        DataCopy(lx, gx, H);
        qx.EnQue(lx);

        lx = qx.DeQue<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(xf, lx, 1.0f, H);
        } else {
            Cast(xf, lx, RoundMode::CAST_NONE, H);
        }
        qx.FreeTensor(lx);

        Mul(sq, xf, xf, H);
        const float rstd = jt_row_rsqrt(sq, red, t1, t2, H, inv_h, eps, ev_v_s);

        Muls(xf, xf, rstd, H);
        Mul(xf, xf, scf, H);
        Add(xf, xf, shf, H);

        LocalTensor<T> ly = qy.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(ly, xf, 1.0f, H);
        } else {
            Cast(ly, xf, RoundMode::CAST_RINT, H);
        }
        qy.EnQue(ly);

        ly = qy.DeQue<T>();
        DataCopy(gy, ly, H);
        qy.FreeTensor(ly);
    }
}

template <typename T>
__aicore__ inline void jt_adaln_gate_rms_impl(
    GM_ADDR res_ptr, GM_ADDR g_ptr, GM_ADDR br_ptr, GM_ADDR w_ptr,
    GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr,
    GM_ADDR res_out_ptr, GM_ADDR mod_out_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc,
    float eps, uint32_t idx_is_i64)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t bid = GetBlockIdx();
    const uint32_t r_base = R / blocks;
    const uint32_t r_rem = R % blocks;
    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);
    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);
    if (r_begin >= r_end) return;

    const uint32_t elem_bytes = sizeof(T);
    const uint32_t qdepth = (H * elem_bytes <= 6144u) ? 2u : 1u;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> qr, qb;
    TQue<QuePosition::VECIN, 1> qaux;
    TQue<QuePosition::VECOUT, 2> qro, qmo;
    TBuf<QuePosition::VECCALC> bgf, bscf, bshf, bxf, bbf, bred, bt1, bt2;
    pipe.InitBuffer(qr, qdepth, H * elem_bytes);
    pipe.InitBuffer(qb, qdepth, H * elem_bytes);
    pipe.InitBuffer(qaux, 1, H * elem_bytes);
    pipe.InitBuffer(qro, qdepth, H * elem_bytes);
    pipe.InitBuffer(qmo, qdepth, H * elem_bytes);
    pipe.InitBuffer(bgf, H * 4u);
    pipe.InitBuffer(bscf, H * 4u);
    pipe.InitBuffer(bshf, H * 4u);
    pipe.InitBuffer(bxf, H * 4u);
    pipe.InitBuffer(bbf, H * 4u);
    pipe.InitBuffer(bred, 256u * 4u);
    pipe.InitBuffer(bt1, 64u * 4u);
    pipe.InitBuffer(bt2, 64u * 4u);

    LocalTensor<float> gf = bgf.Get<float>();
    LocalTensor<float> scf = bscf.Get<float>();
    LocalTensor<float> shf = bshf.Get<float>();
    LocalTensor<float> xf = bxf.Get<float>();
    LocalTensor<float> bf = bbf.Get<float>();
    LocalTensor<float> red = bred.Get<float>();
    LocalTensor<float> t1 = bt1.Get<float>();
    LocalTensor<float> t2 = bt2.Get<float>();

    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    const float inv_h = 1.0f / static_cast<float>(static_cast<int32_t>(H));

    int64_t last_g = -1;
    int64_t last_sc = -1;
    int64_t last_sh = -1;

    for (uint32_t r = r_begin; r < r_end; ++r) {
        const int64_t ig = jt_read_idx(idx_ptr, r, T_g, idx_is_i64);
        if (ig != last_g) {
            jt_load_row_to_f32<T>(qaux, gf, g_ptr, ig * static_cast<int64_t>(H), H);
            last_g = ig;
        }
        const int64_t isc = jt_read_idx(idx_ptr, r, T_sc, idx_is_i64);
        if (isc != last_sc) {
            jt_load_row_to_f32<T>(qaux, scf, sc_ptr, isc * static_cast<int64_t>(H), H);
            jt_load_row_to_f32<T>(qaux, bf, w_ptr, 0, H);
            Adds(scf, scf, 1.0f, H);
            Mul(scf, scf, bf, H);
            last_sc = isc;
        }
        const int64_t ish = jt_read_idx(idx_ptr, r, T_sh, idx_is_i64);
        if (ish != last_sh) {
            jt_load_row_to_f32<T>(qaux, shf, sh_ptr, ish * static_cast<int64_t>(H), H);
            last_sh = ish;
        }

        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);
        GlobalTensor<T> gr, gb, gro, gmo;
        gr.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(res_ptr) + off, H);
        gb.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(br_ptr) + off, H);
        gro.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(res_out_ptr) + off, H);
        gmo.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mod_out_ptr) + off, H);

        LocalTensor<T> lr = qr.AllocTensor<T>();
        LocalTensor<T> lb = qb.AllocTensor<T>();
        DataCopy(lr, gr, H);
        DataCopy(lb, gb, H);
        qr.EnQue(lr);
        qb.EnQue(lb);

        lr = qr.DeQue<T>();
        lb = qb.DeQue<T>();
        if constexpr (sizeof(T) == 4) {
            Mul(bf, gf, lb, H);
            Add(xf, lr, bf, H);
        } else {
            Cast(xf, lr, RoundMode::CAST_NONE, H);
            Cast(bf, lb, RoundMode::CAST_NONE, H);
            Mul(bf, gf, bf, H);
            Add(xf, xf, bf, H);
        }
        qr.FreeTensor(lr);
        qb.FreeTensor(lb);

        LocalTensor<T> lro = qro.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(lro, xf, 1.0f, H);
        } else {
            Cast(lro, xf, RoundMode::CAST_RINT, H);
            Cast(xf, lro, RoundMode::CAST_NONE, H);
        }
        qro.EnQue(lro);

        Mul(bf, xf, xf, H);
        const float rstd = jt_row_rsqrt(bf, red, t1, t2, H, inv_h, eps, ev_v_s);

        Muls(xf, xf, rstd, H);
        Mul(xf, xf, scf, H);
        Add(xf, xf, shf, H);

        LocalTensor<T> lmo = qmo.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Muls(lmo, xf, 1.0f, H);
        } else {
            Cast(lmo, xf, RoundMode::CAST_RINT, H);
        }
        qmo.EnQue(lmo);

        lro = qro.DeQue<T>();
        lmo = qmo.DeQue<T>();
        DataCopy(gro, lro, H);
        DataCopy(gmo, lmo, H);
        qro.FreeTensor(lro);
        qmo.FreeTensor(lmo);
    }
}

extern "C" __global__ __aicore__ void jt_adaln_indexed_gate_kernel(
    GM_ADDR x_ptr, GM_ADDR g_ptr, GM_ADDR o_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t dtype_code, uint32_t idx_is_i64)
{
    if (dtype_code == 2u) {
        jt_adaln_gate_impl<bfloat16_t>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);
    } else if (dtype_code == 1u) {
        jt_adaln_gate_impl<half>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);
    } else {
        jt_adaln_gate_impl<float>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);
    }
}

extern "C" __global__ __aicore__ void jt_adaln_rms_scale_shift_kernel(
    GM_ADDR x_ptr, GM_ADDR w_ptr, GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,
    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps, uint32_t dtype_code, uint32_t idx_is_i64)
{
    if (dtype_code == 2u) {
        jt_adaln_rms_impl<bfloat16_t>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);
    } else if (dtype_code == 1u) {
        jt_adaln_rms_impl<half>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);
    } else {
        jt_adaln_rms_impl<float>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);
    }
}

extern "C" __global__ __aicore__ void jt_adaln_gate_rms_scale_shift_kernel(
    GM_ADDR res_ptr, GM_ADDR g_ptr, GM_ADDR br_ptr, GM_ADDR w_ptr,
    GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr,
    GM_ADDR res_out_ptr, GM_ADDR mod_out_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc,
    float eps, uint32_t dtype_code, uint32_t idx_is_i64)
{
    if (dtype_code == 2u) {
        jt_adaln_gate_rms_impl<bfloat16_t>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);
    } else if (dtype_code == 1u) {
        jt_adaln_gate_rms_impl<half>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);
    } else {
        jt_adaln_gate_rms_impl<float>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);
    }
}

extern "C" void jt_adaln_indexed_gate_launch(
    const void* x_ptr, const void* g_ptr, const void* o_ptr, const void* idx_ptr, void* y_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t dtype_code, uint32_t idx_is_i64,
    uint32_t bd, void* stream)
{
    jt_adaln_indexed_gate_kernel<<<bd, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)x_ptr, (GM_ADDR)g_ptr, (GM_ADDR)o_ptr, (GM_ADDR)idx_ptr, (GM_ADDR)y_ptr,
        R, H, T_g, dtype_code, idx_is_i64);
}

extern "C" void jt_adaln_rms_scale_shift_launch(
    const void* x_ptr, const void* w_ptr, const void* sh_ptr, const void* sc_ptr,
    const void* idx_ptr, void* y_ptr,
    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps,
    uint32_t dtype_code, uint32_t idx_is_i64, uint32_t bd, void* stream)
{
    jt_adaln_rms_scale_shift_kernel<<<bd, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)x_ptr, (GM_ADDR)w_ptr, (GM_ADDR)sh_ptr, (GM_ADDR)sc_ptr,
        (GM_ADDR)idx_ptr, (GM_ADDR)y_ptr,
        R, H, T_sh, T_sc, eps, dtype_code, idx_is_i64);
}

extern "C" void jt_adaln_gate_rms_scale_shift_launch(
    const void* res_ptr, const void* g_ptr, const void* br_ptr, const void* w_ptr,
    const void* sh_ptr, const void* sc_ptr, const void* idx_ptr,
    void* res_out_ptr, void* mod_out_ptr,
    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc, float eps,
    uint32_t dtype_code, uint32_t idx_is_i64, uint32_t bd, void* stream)
{
    jt_adaln_gate_rms_scale_shift_kernel<<<bd, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)res_ptr, (GM_ADDR)g_ptr, (GM_ADDR)br_ptr, (GM_ADDR)w_ptr,
        (GM_ADDR)sh_ptr, (GM_ADDR)sc_ptr, (GM_ADDR)idx_ptr,
        (GM_ADDR)res_out_ptr, (GM_ADDR)mod_out_ptr,
        R, H, T_g, T_sh, T_sc, eps, dtype_code, idx_is_i64);
}
)ASCENDC";
    return src;
}

static JtAdalnGateFn jt_get_adaln_gate_fn() {
    static JtAdalnGateFn fn = reinterpret_cast<JtAdalnGateFn>(
        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_indexed_gate_launch"));
    return fn;
}

static JtAdalnRmsFn jt_get_adaln_rms_fn() {
    static JtAdalnRmsFn fn = reinterpret_cast<JtAdalnRmsFn>(
        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_rms_scale_shift_launch"));
    return fn;
}

static JtAdalnGateRmsFn jt_get_adaln_gate_rms_fn() {
    static JtAdalnGateRmsFn fn = reinterpret_cast<JtAdalnGateRmsFn>(
        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_gate_rms_scale_shift_launch"));
    return fn;
}

} // namespace
} // namespace jittor
'''

_GATE_SRC = r'''
    auto fn = jt_get_adaln_gate_fn();
    CHECK(fn != nullptr) << "AscendC adaln indexed_gate compile failed";
    uint32_t R = static_cast<uint32_t>(in0->shape[0]);
    uint32_t H = static_cast<uint32_t>(in0->shape[1]);
    uint32_t T_g = static_cast<uint32_t>(in1->shape[0]);
    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);
    uint32_t idx_i64 = (in3->dtype() == ns_int64) ? 1u : 0u;
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t bd = (R < cores) ? R : cores;
    fn(in0_p, in1_p, in2_p, in3_p, out0_p, R, H, T_g, dt_code, idx_i64, bd, acl_current_stream());
    acl_ascendc_maybe_sync();
'''

_RMS_SRC_TMPL = r'''
    auto fn = jt_get_adaln_rms_fn();
    CHECK(fn != nullptr) << "AscendC adaln rms_scale_shift compile failed";
    uint32_t R = static_cast<uint32_t>(in0->shape[0]);
    uint32_t H = static_cast<uint32_t>(in0->shape[1]);
    uint32_t T_sh = static_cast<uint32_t>(in2->shape[0]);
    uint32_t T_sc = static_cast<uint32_t>(in3->shape[0]);
    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);
    uint32_t idx_i64 = (in4->dtype() == ns_int64) ? 1u : 0u;
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t bd = (R < cores) ? R : cores;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, R, H, T_sh, T_sc, {eps_lit}f, dt_code, idx_i64, bd, acl_current_stream());
    acl_ascendc_maybe_sync();
'''

_GATE_RMS_SRC_TMPL = r'''
    auto fn = jt_get_adaln_gate_rms_fn();
    CHECK(fn != nullptr) << "AscendC adaln gate_rms_scale_shift compile failed";
    uint32_t R = static_cast<uint32_t>(in0->shape[0]);
    uint32_t H = static_cast<uint32_t>(in0->shape[1]);
    uint32_t T_g = static_cast<uint32_t>(in1->shape[0]);
    uint32_t T_sh = static_cast<uint32_t>(in4->shape[0]);
    uint32_t T_sc = static_cast<uint32_t>(in5->shape[0]);
    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);
    uint32_t idx_i64 = (in6->dtype() == ns_int64) ? 1u : 0u;
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t bd = (R < cores) ? R : cores;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, out0_p, out1_p,
       R, H, T_g, T_sh, T_sc, {eps_lit}f, dt_code, idx_i64, bd, acl_current_stream());
    acl_ascendc_maybe_sync();
'''

_RMS_SRCS = {}
_GATE_RMS_SRCS = {}


def _eligible_2d_acl(x, *tables, indices=None):
    if soc_name().startswith("Ascend310"):
        return False
    def _on_acl(v):
        pb = getattr(v, "placement_backend", 0)
        return pb == 2 or (pb == -1 and bool(jt.flags.use_cuda))
    if not isinstance(x, jt.Var) or not _on_acl(x):
        return False
    if len(x.shape) != 2:
        return False
    R, H = int(x.shape[0]), int(x.shape[1])
    if R <= 0 or H <= 0:
        return False
    dt = _jittor_dtype_name(x.dtype)
    eb = _ELEM_BYTES.get(dt)
    if eb is None or ((H * eb) & 31) != 0:
        return False
    max_h = 6144 if eb == 2 else 4096
    if H > max_h:
        return False
    for t in tables:
        if not isinstance(t, jt.Var) or not _on_acl(t):
            return False
    if indices is not None:
        if not isinstance(indices, jt.Var) or not _on_acl(indices):
            return False
        if len(indices.shape) != 1 or int(indices.shape[0]) != R:
            return False
        if _jittor_dtype_name(indices.dtype) not in ("int32", "int64"):
            return False
    if not (bool(getattr(jt.flags, "no_grad", 0)) or all(v.is_stop_grad() for v in (x, *tables))):
        return False
    return True


def _cast_contig(t, dt):
    if _jittor_dtype_name(t.dtype) != dt:
        t = t.cast(dt)
    return t.contiguous()


def indexed_gate_acl(x, gate, other, indices):
    if not _eligible_2d_acl(x, gate, other, indices=indices):
        return None
    if len(gate.shape) != 2 or len(other.shape) != 2:
        return None
    if int(gate.shape[0]) <= 0 or int(gate.shape[1]) != int(x.shape[1]) or tuple(other.shape) != tuple(x.shape):
        return None
    dt = _jittor_dtype_name(x.dtype)
    xc = x.contiguous()
    gc = _cast_contig(gate, dt)
    oc = _cast_contig(other, dt)
    ic = indices.contiguous()
    return jt.code(
        shapes=[xc.shape],
        dtypes=[xc.dtype],
        inputs=[xc, gc, oc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=_GATE_SRC,
        backend="acl",
    )[0]


def rms_norm_indexed_scale_shift_acl(x, weight, shift, scale, indices, eps):
    if not _eligible_2d_acl(x, weight, shift, scale, indices=indices):
        return None
    H = int(x.shape[1])
    if len(weight.shape) != 1 or int(weight.shape[0]) != H:
        return None
    if len(shift.shape) != 2 or int(shift.shape[0]) <= 0 or int(shift.shape[1]) != H:
        return None
    if len(scale.shape) != 2 or int(scale.shape[0]) <= 0 or int(scale.shape[1]) != H:
        return None
    dt = _jittor_dtype_name(x.dtype)
    xc = x.contiguous()
    wc = _cast_contig(weight, dt)
    shc = _cast_contig(shift, dt)
    scc = _cast_contig(scale, dt)
    ic = indices.contiguous()
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None
    src = _RMS_SRCS.get(eps_f)
    if src is None:
        src = _RMS_SRC_TMPL.format(eps_lit=f"{eps_f:.9e}")
        _RMS_SRCS[eps_f] = src
    return jt.code(
        shapes=[xc.shape],
        dtypes=[xc.dtype],
        inputs=[xc, wc, shc, scc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=src,
        backend="acl",
    )[0]


def indexed_gate_rms_norm_scale_shift_acl(
    residual, gate, branch, weight, shift, scale, indices, eps
):
    if not _eligible_2d_acl(residual, gate, branch, weight, shift, scale, indices=indices):
        return None
    H = int(residual.shape[1])
    if len(weight.shape) != 1 or int(weight.shape[0]) != H:
        return None
    if len(gate.shape) != 2 or int(gate.shape[0]) <= 0 or int(gate.shape[1]) != H:
        return None
    if len(branch.shape) != 2 or tuple(branch.shape) != tuple(residual.shape):
        return None
    if len(shift.shape) != 2 or int(shift.shape[0]) <= 0 or int(shift.shape[1]) != H:
        return None
    if len(scale.shape) != 2 or int(scale.shape[0]) <= 0 or int(scale.shape[1]) != H:
        return None
    dt = _jittor_dtype_name(residual.dtype)
    rc = residual.contiguous()
    gc = _cast_contig(gate, dt)
    bc = _cast_contig(branch, dt)
    wc = _cast_contig(weight, dt)
    shc = _cast_contig(shift, dt)
    scc = _cast_contig(scale, dt)
    ic = indices.contiguous()
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None
    src = _GATE_RMS_SRCS.get(eps_f)
    if src is None:
        src = _GATE_RMS_SRC_TMPL.format(eps_lit=f"{eps_f:.9e}")
        _GATE_RMS_SRCS[eps_f] = src
    out = jt.code(
        shapes=[rc.shape, rc.shape],
        dtypes=[rc.dtype, rc.dtype],
        inputs=[rc, gc, bc, wc, shc, scc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=src,
        backend="acl",
    )
    return out[0], out[1]


__all__ = [
    "indexed_gate_acl",
    "rms_norm_indexed_scale_shift_acl",
    "indexed_gate_rms_norm_scale_shift_acl",
]
