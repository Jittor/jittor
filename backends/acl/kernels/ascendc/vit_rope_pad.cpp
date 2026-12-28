#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Fused tiled non-interleaved Rotary Position Embedding + optional zero-padding on last dim.
// Handles arbitrary even rotary dim R <= D <= 256 (including ViT head_dim=72) using 2D
// DataCopyPad transfers (up to 64 rows per UB tile) so non-32B-aligned rows never read/write
// OOB while saturating Ascend 910B vector pipelines and HBM bandwidth.
//
// Input  x:   [B, S, H, D]     contiguous
// Input  cos: [S, half_dim]    contiguous (half_dim = R / 2)
// Input  sin: [S, half_dim]    contiguous
// Output out: [B, S, H, out_D] contiguous (out_D >= D, tail [D:out_D] zero-filled)
template <typename T>
__aicore__ inline void vit_rope_pad_impl(
    GM_ADDR x_gm,
    GM_ADDR cos_gm,
    GM_ADDR sin_gm,
    GM_ADDR out_gm,
    int32_t B,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t half_dim,
    int32_t out_D
) {
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int64_t total_bs = (int64_t)B * (int64_t)S;
    int64_t per = (total_bs + nblk - 1) / nblk;
    int64_t bs_start = (int64_t)bid * per;
    int64_t bs_end = bs_start + per;
    if (bs_end > total_bs) bs_end = total_bs;
    if (bs_start >= bs_end) return;

    int32_t half_pad = ((half_dim + 15) / 16) * 16;
    if (half_pad < 16) half_pad = 16;
    int32_t tail_len = D - 2 * half_dim;
    int32_t tail_pad = tail_len > 0 ? ((tail_len + 15) / 16) * 16 : 16;
    int32_t pad_tail = out_D - D;
    int32_t pad_tail_buf = pad_tail > 0 ? ((pad_tail + 15) / 16) * 16 : 16;

    // Fit all UB buffers comfortably under 192 KB across all D <= 256.
    int32_t max_rows = (half_pad <= 48) ? 48 : ((half_pad <= 64) ? 32 : 16);
    if (tail_pad > 64 || pad_tail_buf > 64) {
        if (max_rows > 24) max_rows = 24;
    }

    GlobalTensor<T> gx, gcos, gsin, gout;
    gx.SetGlobalBuffer((__gm__ T*)x_gm);
    gcos.SetGlobalBuffer((__gm__ T*)cos_gm);
    gsin.SetGlobalBuffer((__gm__ T*)sin_gm);
    gout.SetGlobalBuffer((__gm__ T*)out_gm);

    int32_t tile_elems = max_rows * half_pad;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_x0, ub_x1, ub_c, ub_s, ub_xt, ub_o0, ub_o1, ub_z;
    TBuf<TPosition::VECCALC> ub_x0f, ub_x1f, ub_cf, ub_sf, ub_cf_raw, ub_sf_raw, ub_t0, ub_t1;

    pipe.InitBuffer(ub_x0, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_x1, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_c, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_s, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_xt, (tail_len > 0 ? max_rows * tail_pad : 16) * sizeof(T));
    pipe.InitBuffer(ub_o0, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_o1, tile_elems * sizeof(T));
    pipe.InitBuffer(ub_z, (pad_tail > 0 ? max_rows * pad_tail_buf : 16) * sizeof(T));

    pipe.InitBuffer(ub_x0f, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_x1f, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_cf, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_sf, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_cf_raw, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_sf_raw, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_t0, tile_elems * sizeof(float));
    pipe.InitBuffer(ub_t1, tile_elems * sizeof(float));

    LocalTensor<T> lx0 = ub_x0.Get<T>();
    LocalTensor<T> lx1 = ub_x1.Get<T>();
    LocalTensor<T> lc = ub_c.Get<T>();
    LocalTensor<T> ls = ub_s.Get<T>();
    LocalTensor<T> lxt = ub_xt.Get<T>();
    LocalTensor<T> lo0 = ub_o0.Get<T>();
    LocalTensor<T> lo1 = ub_o1.Get<T>();
    LocalTensor<T> lz = ub_z.Get<T>();

    LocalTensor<float> lx0f = ub_x0f.Get<float>();
    LocalTensor<float> lx1f = ub_x1f.Get<float>();
    LocalTensor<float> lcf = ub_cf.Get<float>();
    LocalTensor<float> lsf = ub_sf.Get<float>();
    LocalTensor<float> lcf_raw = ub_cf_raw.Get<float>();
    LocalTensor<float> lsf_raw = ub_sf_raw.Get<float>();
    LocalTensor<float> lt0 = ub_t0.Get<float>();
    LocalTensor<float> lt1 = ub_t1.Get<float>();

    const uint8_t rpad_half = (uint8_t)(half_pad - half_dim);
    const uint8_t rpad_tail = (uint8_t)(tail_len > 0 ? (tail_pad - tail_len) : 0);
    const DataCopyPadExtParams<T> pad_half{rpad_half > 0, 0, rpad_half, (T)0};
    const DataCopyPadExtParams<T> pad_tail_in{rpad_tail > 0, 0, rpad_tail, (T)0};

    if (pad_tail > 0) {
        int32_t z_elems = max_rows * pad_tail_buf;
        // Use lt0 as temporary float zero buffer (fits up to tile_elems floats).
        int32_t z_done = 0;
        while (z_done < z_elems) {
            int32_t chunk = z_elems - z_done;
            if (chunk > tile_elems) chunk = tile_elems;
            Duplicate(lt0, 0.0f, chunk);
            PipeBarrier<PIPE_V>();
            Cast(lz[z_done], lt0, RoundMode::CAST_RINT, chunk);
            PipeBarrier<PIPE_V>();
            z_done += chunk;
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    }

    int32_t max_pos_tile = (H <= max_rows) ? (max_rows / H) : 1;
    if (max_pos_tile < 1) max_pos_tile = 1;

    int64_t bs = bs_start;
    while (bs < bs_end) {
        int32_t s0 = (int32_t)(bs % (int64_t)S);
        int64_t rem_bs = bs_end - bs;
        int64_t rem_s = (int64_t)(S - s0);
        int32_t n_pos = (int32_t)((rem_bs < rem_s) ? rem_bs : rem_s);
        if (n_pos > max_pos_tile) n_pos = max_pos_tile;

        int64_t h_step = (H <= max_rows) ? (int64_t)H : (int64_t)max_rows;
        for (int64_t h0 = 0; h0 < (int64_t)H; h0 += h_step) {
            int64_t rem_h = (int64_t)H - h0;
            int32_t chunk_h = (int32_t)((rem_h < h_step) ? rem_h : h_step);
            int32_t n_rows = n_pos * chunk_h;
            int32_t n_elems = n_rows * half_pad;
            int64_t r0 = bs * (int64_t)H + h0;

            // Load cos/sin for n_pos contiguous positions (once for all chunk_h heads)
            if (h0 == 0) {
                DataCopyExtParams cp_cs{(uint16_t)n_pos, (uint32_t)(half_dim * sizeof(T)), 0, 0, 0};
                int64_t cs_off = (int64_t)s0 * (int64_t)half_dim;
                DataCopyPad(lc, gcos[cs_off], cp_cs, pad_half);
                DataCopyPad(ls, gsin[cs_off], cp_cs, pad_half);
            }

            // Load n_rows of x0, x1 (and optional tail) in single 2D DataCopyPad calls
            DataCopyExtParams cp_x_half{
                (uint16_t)n_rows,
                (uint32_t)(half_dim * sizeof(T)),
                (uint32_t)((D - half_dim) * sizeof(T)),
                0,
                0
            };
            DataCopyPad(lx0, gx[r0 * (int64_t)D], cp_x_half, pad_half);
            DataCopyPad(lx1, gx[r0 * (int64_t)D + half_dim], cp_x_half, pad_half);
            if (tail_len > 0) {
                DataCopyExtParams cp_x_tail{
                    (uint16_t)n_rows,
                    (uint32_t)(tail_len * sizeof(T)),
                    (uint32_t)((D - tail_len) * sizeof(T)),
                    0,
                    0
                };
                DataCopyPad(lxt, gx[r0 * (int64_t)D + 2 * half_dim], cp_x_tail, pad_tail_in);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (h0 == 0) {
                Cast(lcf_raw, lc, RoundMode::CAST_NONE, n_pos * half_pad);
                Cast(lsf_raw, ls, RoundMode::CAST_NONE, n_pos * half_pad);
                PipeBarrier<PIPE_V>();
            }
            if (chunk_h == 1) {
                // Direct use without broadcast copy
                Adds(lcf, lcf_raw, 0.0f, n_elems);
                Adds(lsf, lsf_raw, 0.0f, n_elems);
            } else {
                for (int32_t p = 0; p < n_pos; ++p) {
                    int32_t src_off = p * half_pad;
                    for (int32_t hh = 0; hh < chunk_h; ++hh) {
                        int32_t dst_off = (p * chunk_h + hh) * half_pad;
                        Adds(lcf[dst_off], lcf_raw[src_off], 0.0f, half_pad);
                        Adds(lsf[dst_off], lsf_raw[src_off], 0.0f, half_pad);
                    }
                }
            }

            Cast(lx0f, lx0, RoundMode::CAST_NONE, n_elems);
            Cast(lx1f, lx1, RoundMode::CAST_NONE, n_elems);
            PipeBarrier<PIPE_V>();

            // o0 = x0 * cos - x1 * sin
            Mul(lt0, lx0f, lcf, n_elems);
            Mul(lt1, lx1f, lsf, n_elems);
            PipeBarrier<PIPE_V>();
            Sub(lt0, lt0, lt1, n_elems);
            PipeBarrier<PIPE_V>();
            Cast(lo0, lt0, RoundMode::CAST_RINT, n_elems);
            PipeBarrier<PIPE_V>();

            // o1 = x1 * cos + x0 * sin
            Mul(lt0, lx1f, lcf, n_elems);
            Mul(lt1, lx0f, lsf, n_elems);
            PipeBarrier<PIPE_V>();
            Add(lt0, lt0, lt1, n_elems);
            PipeBarrier<PIPE_V>();
            Cast(lo1, lt0, RoundMode::CAST_RINT, n_elems);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);

            // Store n_rows of o0, o1, optional tail, optional zero-padding in 2D DataCopyPad calls
            DataCopyExtParams cp_o_half{
                (uint16_t)n_rows,
                (uint32_t)(half_dim * sizeof(T)),
                0,
                (uint32_t)((out_D - half_dim) * sizeof(T)),
                0
            };
            DataCopyPad(gout[r0 * (int64_t)out_D], lo0, cp_o_half);
            DataCopyPad(gout[r0 * (int64_t)out_D + half_dim], lo1, cp_o_half);
            if (tail_len > 0) {
                DataCopyExtParams cp_o_tail{
                    (uint16_t)n_rows,
                    (uint32_t)(tail_len * sizeof(T)),
                    0,
                    (uint32_t)((out_D - tail_len) * sizeof(T)),
                    0
                };
                DataCopyPad(gout[r0 * (int64_t)out_D + 2 * half_dim], lxt, cp_o_tail);
            }
            if (pad_tail > 0) {
                DataCopyExtParams cp_o_pad{
                    (uint16_t)n_rows,
                    (uint32_t)(pad_tail * sizeof(T)),
                    0,
                    (uint32_t)((out_D - pad_tail) * sizeof(T)),
                    0
                };
                DataCopyPad(gout[r0 * (int64_t)out_D + D], lz, cp_o_pad);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        }
        bs += n_pos;
    }
}

extern "C" __global__ __aicore__ void acl_vit_rope_pad_bf16_kernel(
    GM_ADDR x_gm, GM_ADDR cos_gm, GM_ADDR sin_gm, GM_ADDR out_gm,
    int32_t B, int32_t S, int32_t H, int32_t D, int32_t half_dim, int32_t out_D
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    vit_rope_pad_impl<bfloat16_t>(x_gm, cos_gm, sin_gm, out_gm, B, S, H, D, half_dim, out_D);
}

extern "C" __global__ __aicore__ void acl_vit_rope_pad_fp16_kernel(
    GM_ADDR x_gm, GM_ADDR cos_gm, GM_ADDR sin_gm, GM_ADDR out_gm,
    int32_t B, int32_t S, int32_t H, int32_t D, int32_t half_dim, int32_t out_D
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    vit_rope_pad_impl<half>(x_gm, cos_gm, sin_gm, out_gm, B, S, H, D, half_dim, out_D);
}

extern "C" void acl_vit_rope_pad_bf16_launch(
    void* x_gm, void* cos_gm, void* sin_gm, void* out_gm,
    int32_t B, int32_t S, int32_t H, int32_t D, int32_t half_dim, int32_t out_D,
    uint32_t block_dim, void* stream
) {
    acl_vit_rope_pad_bf16_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)cos_gm, (GM_ADDR)sin_gm, (GM_ADDR)out_gm,
        B, S, H, D, half_dim, out_D);
}

extern "C" void acl_vit_rope_pad_fp16_launch(
    void* x_gm, void* cos_gm, void* sin_gm, void* out_gm,
    int32_t B, int32_t S, int32_t H, int32_t D, int32_t half_dim, int32_t out_D,
    uint32_t block_dim, void* stream
) {
    acl_vit_rope_pad_fp16_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)x_gm, (GM_ADDR)cos_gm, (GM_ADDR)sin_gm, (GM_ADDR)out_gm,
        B, S, H, D, half_dim, out_D);
}
