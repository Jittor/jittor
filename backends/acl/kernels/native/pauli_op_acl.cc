#include <algorithm>
#include <cstdint>
#include <acl/acl.h>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "pauli_op_acl.h"

namespace jittor
{
    namespace
    {
        const char *kPauliAscendCSource = R"ASCENDC(
#include "kernel_operator.h"
#include <acl/acl.h>
using namespace AscendC;

__aicore__ inline uint32_t popcount32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
}

// Neumaier compensated float-float sum (~48-bit effective mantissa) so large
// opposite-sign Pauli terms cancel cleanly without double hardware support.
struct Float2 {
    float hi = 0.0f;
    float lo = 0.0f;
    __aicore__ inline void add(float x) {
        float t = hi + x;
        float abs_hi = hi >= 0.0f ? hi : -hi;
        float abs_x = x >= 0.0f ? x : -x;
        if (abs_hi >= abs_x) {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    __aicore__ inline float value() const { return hi + lo; }
};

constexpr uint32_t TILE_C64 = 128;
constexpr uint32_t TILE_F32 = 256;

extern "C" __global__ __aicore__ void jt_pauli_product_kernel(
    GM_ADDR state_gm, GM_ADDR masks_gm, GM_ADDR coeff_gm, GM_ADDR out_gm,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t coeff_batch)
{
    uint32_t total = batch * size;
    uint32_t bnum = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    uint32_t chunk = ((total + bnum - 1u) / bnum + 3u) & ~3u;
    uint32_t start = bid * chunk;
    if (start >= total) return;
    uint32_t end = start + chunk;
    if (end > total) end = total;

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> qout;
    pipe.InitBuffer(qout, 1, TILE_C64 * 2u * sizeof(float));

    GlobalTensor<float> st, cf, out;
    GlobalTensor<int32_t> mk;
    st.SetGlobalBuffer((__gm__ float *)state_gm, (uint64_t)total * 2u);
    cf.SetGlobalBuffer((__gm__ float *)coeff_gm, (uint64_t)coeff_batch * terms * 2u);
    out.SetGlobalBuffer((__gm__ float *)out_gm, (uint64_t)total * 2u);
    mk.SetGlobalBuffer((__gm__ int32_t *)masks_gm, (uint64_t)terms * 2u);

    for (uint32_t base_idx = start; base_idx < end; base_idx += TILE_C64) {
        uint32_t n = end - base_idx;
        if (n > TILE_C64) n = TILE_C64;
        LocalTensor<float> loc = qout.AllocTensor<float>();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t idx = base_idx + k;
            uint32_t b = idx / size;
            uint32_t i = idx % size;
            uint32_t sbase = b * size;
            uint32_t cbase = (coeff_batch == 1u ? 0u : (b % coeff_batch)) * terms;
            Float2 re_sum, im_sum;
            for (uint32_t t = 0; t < terms; ++t) {
                uint32_t flip = (uint32_t)mk.GetValue(t * 2u);
                uint32_t sign_mask = (uint32_t)mk.GetValue(t * 2u + 1u);
                uint32_t j = i ^ flip;
                float sr = st.GetValue((uint64_t)(sbase + j) * 2u);
                float si = st.GetValue((uint64_t)(sbase + j) * 2u + 1u);
                float cr = cf.GetValue((uint64_t)(cbase + t) * 2u);
                float ci = cf.GetValue((uint64_t)(cbase + t) * 2u + 1u);
                float pr = sr * cr - si * ci;
                float pi = sr * ci + si * cr;
                if (popcount32(i & sign_mask) & 1u) {
                    re_sum.add(-pr);
                    im_sum.add(-pi);
                } else {
                    re_sum.add(pr);
                    im_sum.add(pi);
                }
            }
            loc.SetValue(k * 2u, re_sum.value());
            loc.SetValue(k * 2u + 1u, im_sum.value());
        }
        qout.EnQue(loc);
        LocalTensor<float> ready = qout.DeQue<float>();
        DataCopyExtParams copyParams{1, (uint32_t)(n * 2u * sizeof(float)), 0, 0, 0};
        DataCopyPad(out[(uint64_t)base_idx * 2u], ready, copyParams);
        qout.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void jt_pauli_fixed_expectation_kernel(
    GM_ADDR state_gm, GM_ADDR masks_gm, GM_ADDR coeff_gm, GM_ADDR out_gm,
    uint32_t batch, uint32_t size, uint32_t terms)
{
    uint32_t bnum = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    uint32_t chunk = ((batch + bnum - 1u) / bnum + 7u) & ~7u;
    uint32_t start = bid * chunk;
    if (start >= batch) return;
    uint32_t end = start + chunk;
    if (end > batch) end = batch;

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> qout;
    pipe.InitBuffer(qout, 1, TILE_F32 * sizeof(float));

    GlobalTensor<float> st, cf, out;
    GlobalTensor<int32_t> mk;
    st.SetGlobalBuffer((__gm__ float *)state_gm, (uint64_t)batch * size * 2u);
    cf.SetGlobalBuffer((__gm__ float *)coeff_gm, (uint64_t)terms * 2u);
    out.SetGlobalBuffer((__gm__ float *)out_gm, (uint64_t)batch);
    mk.SetGlobalBuffer((__gm__ int32_t *)masks_gm, (uint64_t)terms * 2u);

    for (uint32_t base_b = start; base_b < end; base_b += TILE_F32) {
        uint32_t n = end - base_b;
        if (n > TILE_F32) n = TILE_F32;
        LocalTensor<float> loc = qout.AllocTensor<float>();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t b = base_b + k;
            uint32_t sbase = b * size;
            Float2 acc;
            for (uint32_t t = 0; t < terms; ++t) {
                uint32_t flip = (uint32_t)mk.GetValue(t * 2u);
                uint32_t sign_mask = (uint32_t)mk.GetValue(t * 2u + 1u);
                float cr = cf.GetValue(t * 2u);
                float ci = cf.GetValue(t * 2u + 1u);
                for (uint32_t i = 0; i < size; ++i) {
                    uint32_t j = i ^ flip;
                    float ar = st.GetValue((uint64_t)(sbase + i) * 2u);
                    float ai = st.GetValue((uint64_t)(sbase + i) * 2u + 1u);
                    float br = st.GetValue((uint64_t)(sbase + j) * 2u);
                    float bi = st.GetValue((uint64_t)(sbase + j) * 2u + 1u);
                    float pr = br * cr - bi * ci;
                    float pi = br * ci + bi * cr;
                    float dot = ar * pr + ai * pi;
                    if (popcount32(i & sign_mask) & 1u) acc.add(-dot);
                    else acc.add(dot);
                }
            }
            loc.SetValue(k, acc.value());
        }
        qout.EnQue(loc);
        LocalTensor<float> ready = qout.DeQue<float>();
        DataCopyExtParams copyParams{1, (uint32_t)(n * sizeof(float)), 0, 0, 0};
        DataCopyPad(out[base_b], ready, copyParams);
        qout.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void jt_pauli_overlaps_kernel(
    GM_ADDR left_gm, GM_ADDR right_gm, GM_ADDR masks_gm, GM_ADDR phases_gm, GM_ADDR out_gm,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t real_only)
{
    uint32_t total = batch * terms;
    uint32_t bnum = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    uint32_t align = real_only ? 8u : 4u;
    uint32_t chunk = ((total + bnum - 1u) / bnum + (align - 1u)) & ~(align - 1u);
    uint32_t start = bid * chunk;
    if (start >= total) return;
    uint32_t end = start + chunk;
    if (end > total) end = total;

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> qout;
    uint32_t tile = real_only ? TILE_F32 : TILE_C64;
    pipe.InitBuffer(qout, 1, tile * (real_only ? 1u : 2u) * sizeof(float));

    GlobalTensor<float> lf, rt, ph, out;
    GlobalTensor<int32_t> mk;
    lf.SetGlobalBuffer((__gm__ float *)left_gm, (uint64_t)batch * size * 2u);
    rt.SetGlobalBuffer((__gm__ float *)right_gm, (uint64_t)batch * size * 2u);
    ph.SetGlobalBuffer((__gm__ float *)phases_gm, (uint64_t)terms * 2u);
    out.SetGlobalBuffer((__gm__ float *)out_gm, (uint64_t)total * (real_only ? 1u : 2u));
    mk.SetGlobalBuffer((__gm__ int32_t *)masks_gm, (uint64_t)terms * 2u);

    for (uint32_t base_idx = start; base_idx < end; base_idx += tile) {
        uint32_t n = end - base_idx;
        if (n > tile) n = tile;
        LocalTensor<float> loc = qout.AllocTensor<float>();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t idx = base_idx + k;
            uint32_t b = idx / terms;
            uint32_t t = idx % terms;
            uint32_t sbase = b * size;
            uint32_t flip = (uint32_t)mk.GetValue(t * 2u);
            uint32_t sign_mask = (uint32_t)mk.GetValue(t * 2u + 1u);
            float phr = ph.GetValue(t * 2u);
            float phi = ph.GetValue(t * 2u + 1u);
            Float2 re_sum, im_sum;
            for (uint32_t i = 0; i < size; ++i) {
                uint32_t j = i ^ flip;
                // conj(left[b, i]) * right[b, j] * phase[t] * sign
                float lr = lf.GetValue((uint64_t)(sbase + i) * 2u);
                float li = lf.GetValue((uint64_t)(sbase + i) * 2u + 1u);
                float rr = rt.GetValue((uint64_t)(sbase + j) * 2u);
                float ri = rt.GetValue((uint64_t)(sbase + j) * 2u + 1u);
                float ov_r = lr * rr + li * ri;
                float ov_i = lr * ri - li * rr;
                float pr = ov_r * phr - ov_i * phi;
                float pi = ov_r * phi + ov_i * phr;
                if (popcount32(i & sign_mask) & 1u) {
                    re_sum.add(-pr);
                    if (!real_only) im_sum.add(-pi);
                } else {
                    re_sum.add(pr);
                    if (!real_only) im_sum.add(pi);
                }
            }
            if (real_only) {
                loc.SetValue(k, re_sum.value());
            } else {
                loc.SetValue(k * 2u, re_sum.value());
                loc.SetValue(k * 2u + 1u, im_sum.value());
            }
        }
        qout.EnQue(loc);
        LocalTensor<float> ready = qout.DeQue<float>();
        uint32_t elem_f32 = real_only ? 1u : 2u;
        DataCopyExtParams copyParams{1, (uint32_t)(n * elem_f32 * sizeof(float)), 0, 0, 0};
        DataCopyPad(out[(uint64_t)base_idx * elem_f32], ready, copyParams);
        qout.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void jt_pauli_dm_expectation_kernel(
    GM_ADDR rho_gm, GM_ADDR masks_gm, GM_ADDR coeff_gm, GM_ADDR weights_gm, GM_ADDR out_gm,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t cols,
    uint32_t has_weights, uint32_t w_batch, uint32_t real_only)
{
    uint32_t total = batch * cols;
    uint32_t bnum = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    uint32_t align = real_only ? 8u : 4u;
    uint32_t chunk = ((total + bnum - 1u) / bnum + (align - 1u)) & ~(align - 1u);
    uint32_t start = bid * chunk;
    if (start >= total) return;
    uint32_t end = start + chunk;
    if (end > total) end = total;

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> qout;
    uint32_t tile = real_only ? TILE_F32 : TILE_C64;
    pipe.InitBuffer(qout, 1, tile * (real_only ? 1u : 2u) * sizeof(float));

    GlobalTensor<float> rho, cf, wt, out;
    GlobalTensor<int32_t> mk;
    rho.SetGlobalBuffer((__gm__ float *)rho_gm, (uint64_t)batch * size * size * 2u);
    cf.SetGlobalBuffer((__gm__ float *)coeff_gm, (uint64_t)terms * 2u);
    if (has_weights) {
        wt.SetGlobalBuffer((__gm__ float *)weights_gm, (uint64_t)w_batch * terms * 2u);
    }
    out.SetGlobalBuffer((__gm__ float *)out_gm, (uint64_t)total * (real_only ? 1u : 2u));
    mk.SetGlobalBuffer((__gm__ int32_t *)masks_gm, (uint64_t)terms * 2u);

    for (uint32_t base_idx = start; base_idx < end; base_idx += tile) {
        uint32_t n = end - base_idx;
        if (n > tile) n = tile;
        LocalTensor<float> loc = qout.AllocTensor<float>();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t idx = base_idx + k;
            uint32_t b = idx / cols;
            uint32_t col = idx % cols;
            uint32_t t_end = (cols == 1u) ? terms : (col + 1u);
            uint64_t rbase = (uint64_t)b * size * size;
            uint32_t wb = has_weights ? (b % w_batch) : 0u;
            Float2 re_sum, im_sum;
            for (uint32_t t = col; t < t_end; ++t) {
                uint32_t flip = (uint32_t)mk.GetValue(t * 2u);
                uint32_t sign_mask = (uint32_t)mk.GetValue(t * 2u + 1u);
                float cr = cf.GetValue(t * 2u);
                float ci = cf.GetValue(t * 2u + 1u);
                if (has_weights) {
                    float wr = wt.GetValue((uint64_t)(wb * terms + t) * 2u);
                    float wi = wt.GetValue((uint64_t)(wb * terms + t) * 2u + 1u);
                    float nr = cr * wr - ci * wi;
                    float ni = cr * wi + ci * wr;
                    cr = nr;
                    ci = ni;
                }
                for (uint32_t i = 0; i < size; ++i) {
                    uint32_t j = i ^ flip;
                    uint64_t pos = (rbase + (uint64_t)j * size + i) * 2u;
                    float zr = rho.GetValue(pos);
                    float zi = rho.GetValue(pos + 1u);
                    float pr = cr * zr - ci * zi;
                    float pi = cr * zi + ci * zr;
                    if (popcount32(i & sign_mask) & 1u) {
                        re_sum.add(-pr);
                        if (!real_only) im_sum.add(-pi);
                    } else {
                        re_sum.add(pr);
                        if (!real_only) im_sum.add(pi);
                    }
                }
            }
            if (real_only) {
                loc.SetValue(k, re_sum.value());
            } else {
                loc.SetValue(k * 2u, re_sum.value());
                loc.SetValue(k * 2u + 1u, im_sum.value());
            }
        }
        qout.EnQue(loc);
        LocalTensor<float> ready = qout.DeQue<float>();
        uint32_t elem_f32 = real_only ? 1u : 2u;
        DataCopyExtParams copyParams{1, (uint32_t)(n * elem_f32 * sizeof(float)), 0, 0, 0};
        DataCopyPad(out[(uint64_t)base_idx * elem_f32], ready, copyParams);
        qout.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void jt_pauli_dm_scatter_kernel(
    GM_ADDR g_gm, GM_ADDR masks_gm, GM_ADDR coeff_gm, GM_ADDR out_gm,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t g_cols, uint32_t real_g)
{
    uint32_t total = batch * size * size;
    uint32_t bnum = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    uint32_t chunk = ((total + bnum - 1u) / bnum + 3u) & ~3u;
    uint32_t start = bid * chunk;
    if (start >= total) return;
    uint32_t end = start + chunk;
    if (end > total) end = total;

    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> qout;
    pipe.InitBuffer(qout, 1, TILE_C64 * 2u * sizeof(float));

    GlobalTensor<float> g, cf, out;
    GlobalTensor<int32_t> mk;
    g.SetGlobalBuffer((__gm__ float *)g_gm, (uint64_t)batch * g_cols * (real_g ? 1u : 2u));
    cf.SetGlobalBuffer((__gm__ float *)coeff_gm, (uint64_t)terms * 2u);
    out.SetGlobalBuffer((__gm__ float *)out_gm, (uint64_t)total * 2u);
    mk.SetGlobalBuffer((__gm__ int32_t *)masks_gm, (uint64_t)terms * 2u);

    uint32_t mat_elems = size * size;
    for (uint32_t base_idx = start; base_idx < end; base_idx += TILE_C64) {
        uint32_t n = end - base_idx;
        if (n > TILE_C64) n = TILE_C64;
        LocalTensor<float> loc = qout.AllocTensor<float>();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t idx = base_idx + k;
            uint32_t b = idx / mat_elems;
            uint32_t rem = idx % mat_elems;
            uint32_t j = rem / size;
            uint32_t i = rem % size;
            Float2 re_sum, im_sum;
            for (uint32_t t = 0; t < terms; ++t) {
                uint32_t flip = (uint32_t)mk.GetValue(t * 2u);
                if ((i ^ flip) != j) continue;
                uint32_t sign_mask = (uint32_t)mk.GetValue(t * 2u + 1u);
                uint32_t col = (g_cols == 1u) ? 0u : t;
                float gr, gi;
                if (real_g) {
                    gr = g.GetValue((uint64_t)b * g_cols + col);
                    gi = 0.0f;
                } else {
                    gr = g.GetValue(((uint64_t)b * g_cols + col) * 2u);
                    gi = g.GetValue(((uint64_t)b * g_cols + col) * 2u + 1u);
                }
                float cr = cf.GetValue(t * 2u);
                float ci = cf.GetValue(t * 2u + 1u);
                // g * conj(c) = (gr + i*gi) * (cr - i*ci)
                float pr = gr * cr + gi * ci;
                float pi = gi * cr - gr * ci;
                if (popcount32(i & sign_mask) & 1u) {
                    re_sum.add(-pr);
                    im_sum.add(-pi);
                } else {
                    re_sum.add(pr);
                    im_sum.add(pi);
                }
            }
            loc.SetValue(k * 2u, re_sum.value());
            loc.SetValue(k * 2u + 1u, im_sum.value());
        }
        qout.EnQue(loc);
        LocalTensor<float> ready = qout.DeQue<float>();
        DataCopyExtParams copyParams{1, (uint32_t)(n * 2u * sizeof(float)), 0, 0, 0};
        DataCopyPad(out[(uint64_t)base_idx * 2u], ready, copyParams);
        qout.FreeTensor(ready);
    }
}

extern "C" void jt_launch_pauli_product(
    void *state, void *masks, void *coeff, void *out,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t coeff_batch,
    uint32_t blocks, void *stream)
{
    jt_pauli_product_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)state, (GM_ADDR)masks, (GM_ADDR)coeff, (GM_ADDR)out,
        batch, size, terms, coeff_batch);
}

extern "C" void jt_launch_pauli_fixed_expectation(
    void *state, void *masks, void *coeff, void *out,
    uint32_t batch, uint32_t size, uint32_t terms,
    uint32_t blocks, void *stream)
{
    jt_pauli_fixed_expectation_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)state, (GM_ADDR)masks, (GM_ADDR)coeff, (GM_ADDR)out,
        batch, size, terms);
}

extern "C" void jt_launch_pauli_overlaps(
    void *left, void *right, void *masks, void *phases, void *out,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t real_only,
    uint32_t blocks, void *stream)
{
    jt_pauli_overlaps_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)left, (GM_ADDR)right, (GM_ADDR)masks, (GM_ADDR)phases, (GM_ADDR)out,
        batch, size, terms, real_only);
}

extern "C" void jt_launch_pauli_dm_expectation(
    void *rho, void *masks, void *coeff, void *weights, void *out,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t cols,
    uint32_t has_weights, uint32_t w_batch, uint32_t real_only,
    uint32_t blocks, void *stream)
{
    jt_pauli_dm_expectation_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)rho, (GM_ADDR)masks, (GM_ADDR)coeff, (GM_ADDR)weights, (GM_ADDR)out,
        batch, size, terms, cols, has_weights, w_batch, real_only);
}

extern "C" void jt_launch_pauli_dm_scatter(
    void *g, void *masks, void *coeff, void *out,
    uint32_t batch, uint32_t size, uint32_t terms, uint32_t g_cols, uint32_t real_g,
    uint32_t blocks, void *stream)
{
    jt_pauli_dm_scatter_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)g, (GM_ADDR)masks, (GM_ADDR)coeff, (GM_ADDR)out,
        batch, size, terms, g_cols, real_g);
}
)ASCENDC";

        static uint32_t choose_blocks(uint64_t total_items, uint32_t align)
        {
            uint64_t chunks = (total_items + align - 1u) / align;
            uint32_t max_cores = static_cast<uint32_t>(std::max(1, acl_ascendc_vector_cores()));
            return static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(chunks, max_cores)));
        }

        template <typename Fn>
        static Fn resolve_pauli_launcher(const char *symbol)
        {
            void *sym = acl_compile_ascendc_kernel("acl_pauli", kPauliAscendCSource, symbol);
            CHECK(sym != nullptr) << "Failed to compile/load AscendC Pauli kernel symbol: " << symbol;
            return reinterpret_cast<Fn>(sym);
        }
    } // namespace

    void PauliProductOpRunner::run()
    {
        if (out_[0]->num == 0) return;
        using Fn = void (*)(void *, void *, void *, void *,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void *);
        static Fn launcher = resolve_pauli_launcher<Fn>("jt_launch_pauli_product");
        const uint32_t batch = static_cast<uint32_t>(in_[0]->shape[0]);
        const uint32_t size = static_cast<uint32_t>(in_[0]->shape[1]);
        const uint32_t terms = static_cast<uint32_t>(in_[1]->shape[0]);
        const uint32_t coeff_batch = in_[2]->shape.size() == 2
            ? static_cast<uint32_t>(in_[2]->shape[0]) : 1u;
        const uint32_t blocks = choose_blocks(static_cast<uint64_t>(batch) * size, 4u);
        launcher(in_[0]->mem_ptr, in_[1]->mem_ptr, in_[2]->mem_ptr, out_[0]->mem_ptr,
                 batch, size, terms, coeff_batch, blocks, aclstream);
        acl_ascendc_maybe_sync();
    }

    void PauliFixedExpectationOpRunner::run()
    {
        if (out_[0]->num == 0) return;
        using Fn = void (*)(void *, void *, void *, void *,
                            uint32_t, uint32_t, uint32_t, uint32_t, void *);
        static Fn launcher = resolve_pauli_launcher<Fn>("jt_launch_pauli_fixed_expectation");
        const uint32_t batch = static_cast<uint32_t>(in_[0]->shape[0]);
        const uint32_t size = static_cast<uint32_t>(in_[0]->shape[1]);
        const uint32_t terms = static_cast<uint32_t>(in_[1]->shape[0]);
        const uint32_t blocks = choose_blocks(batch, 8u);
        launcher(in_[0]->mem_ptr, in_[1]->mem_ptr, in_[2]->mem_ptr, out_[0]->mem_ptr,
                 batch, size, terms, blocks, aclstream);
        acl_ascendc_maybe_sync();
    }

    void PauliOverlapsOpRunner::run()
    {
        if (out_[0]->num == 0) return;
        using Fn = void (*)(void *, void *, void *, void *, void *,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void *);
        static Fn launcher = resolve_pauli_launcher<Fn>("jt_launch_pauli_overlaps");
        const uint32_t batch = static_cast<uint32_t>(in_[0]->shape[0]);
        const uint32_t size = static_cast<uint32_t>(in_[0]->shape[1]);
        const uint32_t terms = static_cast<uint32_t>(in_[2]->shape[0]);
        const uint32_t real_only = (out_[0]->dtype() == ns_float32) ? 1u : 0u;
        const uint32_t blocks = choose_blocks(static_cast<uint64_t>(batch) * terms, real_only ? 8u : 4u);
        launcher(in_[0]->mem_ptr, in_[1]->mem_ptr, in_[2]->mem_ptr, in_[3]->mem_ptr, out_[0]->mem_ptr,
                 batch, size, terms, real_only, blocks, aclstream);
        acl_ascendc_maybe_sync();
    }

    void PauliDMExpectationOpRunner::run()
    {
        if (out_[0]->num == 0) return;
        using Fn = void (*)(void *, void *, void *, void *, void *,
                            uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, uint32_t, void *);
        static Fn launcher = resolve_pauli_launcher<Fn>("jt_launch_pauli_dm_expectation");
        const uint32_t batch = static_cast<uint32_t>(in_[0]->shape[0]);
        const uint32_t size = static_cast<uint32_t>(in_[0]->shape[1]);
        const uint32_t terms = static_cast<uint32_t>(in_[1]->shape[0]);
        const uint32_t cols = static_cast<uint32_t>(out_[0]->shape[1]);
        const uint32_t has_weights = (in_.size() >= 4) ? 1u : 0u;
        const uint32_t w_batch = has_weights ? static_cast<uint32_t>(in_[3]->shape[0]) : 1u;
        void *w_ptr = has_weights ? in_[3]->mem_ptr : nullptr;
        const uint32_t real_only = (out_[0]->dtype() == ns_float32) ? 1u : 0u;
        const uint32_t blocks = choose_blocks(static_cast<uint64_t>(batch) * cols, real_only ? 8u : 4u);
        launcher(in_[0]->mem_ptr, in_[1]->mem_ptr, in_[2]->mem_ptr, w_ptr, out_[0]->mem_ptr,
                 batch, size, terms, cols, has_weights, w_batch, real_only, blocks, aclstream);
        acl_ascendc_maybe_sync();
    }

    void PauliDMScatterOpRunner::run()
    {
        if (out_[0]->num == 0) return;
        using Fn = void (*)(void *, void *, void *, void *,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void *);
        static Fn launcher = resolve_pauli_launcher<Fn>("jt_launch_pauli_dm_scatter");
        const uint32_t batch = static_cast<uint32_t>(out_[0]->shape[0]);
        const uint32_t size = static_cast<uint32_t>(out_[0]->shape[1]);
        const uint32_t terms = static_cast<uint32_t>(in_[1]->shape[0]);
        const uint32_t g_cols = static_cast<uint32_t>(in_[0]->shape[1]);
        const uint32_t real_g = (in_[0]->dtype() == ns_float32) ? 1u : 0u;
        const uint32_t blocks = choose_blocks(static_cast<uint64_t>(batch) * size * size, 4u);
        launcher(in_[0]->mem_ptr, in_[1]->mem_ptr, in_[2]->mem_ptr, out_[0]->mem_ptr,
                 batch, size, terms, g_cols, real_g, blocks, aclstream);
        acl_ascendc_maybe_sync();
    }
}
