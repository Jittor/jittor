#include "ops/composite/fused_adamw_op.h"
#include "core/var.h"
#ifndef JIT
#include "runtime/tensor_access.h"
#endif
#ifdef JIT_cuda
#include "ops/composite/adamw_lerp.h"
#endif
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace jittor {

#ifndef JIT
FusedAdamwOp::FusedAdamwOp(
    vector<Var*>&& parameters, vector<Var*>&& moments,
    vector<Var*>&& variances, vector<Var*>&& gradients, Var* step,
    float64 lr, float64 beta1, float64 beta2,
    float64 weight_decay, float64 eps, bool torch_bf16_rounds, bool torch_foreach, bool scalar_recip)
    : parameters(parameters), moments(moments), variances(variances),
      gradients(gradients), step(step), lr(lr), beta1(beta1), beta2(beta2),
      weight_decay(weight_decay), eps(eps), torch_bf16_rounds(torch_bf16_rounds),
      torch_foreach(torch_foreach), scalar_recip(scalar_recip) {
    USER_CHECKop(parameters.size(),>,0);
    USER_CHECKop(parameters.size(),==,moments.size());
    USER_CHECKop(parameters.size(),==,variances.size());
    USER_CHECKop(parameters.size(),==,gradients.size());
    USER_CHECK(step->num >= 1 && (step->dtype() == ns_float32 || step->dtype() == ns_float64))
        << "fused_adamw step metadata must contain float32 or float64 scalars";
    if (torch_bf16_rounds) {
        USER_CHECK(step->num == 8 && step->dtype() == ns_float32 && parameters[0]->dtype() == ns_bfloat16)
            << "staged BF16 fused_adamw requires an 8-element float32 header and bfloat16 parameters";
    }
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    const auto param_dtype = parameters[0]->dtype();
    USER_CHECK(param_dtype == ns_float32 || param_dtype == ns_float16
               || param_dtype == ns_bfloat16 || param_dtype == ns_float64)
        << "fused_adamw supports float32, float16, bfloat16, and float64 parameters, got" << param_dtype;
    for (uint i=0; i<parameters.size(); ++i) {
        USER_CHECK(parameters[i]->dtype() == param_dtype)
            << "fused_adamw requires all parameters to share dtype" << param_dtype << "at index" << i;
        USER_CHECK(parameters[i]->shape == moments[i]->shape) << "fused_adamw parameters and moments must have matching shape" << "at index" << i;
        USER_CHECK(parameters[i]->shape == variances[i]->shape) << "fused_adamw parameters and variances must have matching shape" << "at index" << i;
        USER_CHECK(parameters[i]->shape == gradients[i]->shape) << "fused_adamw parameters and gradients must have matching shape" << "at index" << i;
        USER_CHECK(parameters[i]->dtype() == moments[i]->dtype()) << "fused_adamw parameters and moments must have matching dtype" << "at index" << i;
        USER_CHECK(parameters[i]->dtype() == variances[i]->dtype()) << "fused_adamw parameters and variances must have matching dtype" << "at index" << i;
        USER_CHECK(parameters[i]->dtype() == gradients[i]->dtype()) << "fused_adamw parameters and gradients must have matching dtype" << "at index" << i;
    }
    for (auto value : parameters)
        new_parameters.push_back(create_output(nullptr, value->dtype()));
    for (auto value : moments)
        new_moments.push_back(create_output(nullptr, value->dtype()));
    for (auto value : variances)
        new_variances.push_back(create_output(nullptr, value->dtype()));
}

VarPtr FusedAdamwOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return nullptr;
}

void FusedAdamwOp::infer_shape() {
    for (uint i=0; i<parameters.size(); ++i) {
        new_parameters[i]->set_shape(parameters[i]->shape);
        new_moments[i]->set_shape(moments[i]->shape);
        new_variances[i]->set_shape(variances[i]->shape);
        new_parameters[i]->share_with(parameters[i]);
        new_moments[i]->share_with(moments[i]);
        new_variances[i]->share_with(variances[i]);
    }
    if (!ordered) {
        ordered = true;
        vector<Var*> written(parameters);
        written.insert(written.end(), moments.begin(), moments.end());
        written.insert(written.end(), variances.begin(), variances.end());
        order_after_readers(this, written);
    }
}

bool FusedAdamwOp::requires_ordered_updates() const {
    // DLPack imports can alias even when every Var and starting pointer is
    // distinct. Inspect the actual buffers after allocation, including live
    // step metadata and any output that was not bound in place.
    vector<TensorAccess> spans;
    spans.reserve(1 + 4 * parameters.size());
    auto read = [&](Var* v) { spans.emplace_back(v->mem_ptr, v->size, 1, false); };
    auto update = [&](Var* input, Var* output) {
        if (input->mem_ptr != output->mem_ptr) read(input);
        spans.emplace_back(output->mem_ptr, output->size, 1, true);
    };
    auto row = [&](size_t i) {
        update(parameters[i], new_parameters[i]);
        update(moments[i], new_moments[i]);
        update(variances[i], new_variances[i]);
        read(gradients[i]);
    };
    read(step);
    for (size_t i = 0; i < parameters.size(); ++i) row(i);
    if (!has_overlapping_writes(spans.data(), spans.size())) return false;

    // Ordering rows cannot resolve a conflict inside one update. Validate
    // every row before the first launch so a later error cannot partially
    // update an earlier parameter.
    for (size_t i = 0; i < parameters.size(); ++i) {
        spans.clear();
        read(step);
        row(i);
        USER_CHECK(!has_overlapping_writes(spans.data(), spans.size()))
            << "overlapping storage within fused_adamw update" << i;
    }
    return true;
}

void FusedAdamwOp::jit_prepare(JK& jk) {
    add_jit_define(jk, "T", parameters[0]->dtype());
    add_jit_define(jk, "StepT", step->dtype());
    if (torch_foreach && parameters[0]->dtype() == ns_float32) jk << "«TORCH_FOREACH=1";
    if (scalar_recip && parameters[0]->dtype() == ns_float32) jk << "«SCALAR_RECIP=1";
    if (torch_bf16_rounds) jk << "«BF16_STAGED=1";
}

#else // JIT
#ifdef JIT_cuda
// Every parameter of a group in a handful of launches, the way torch's
// multi_tensor_apply does it. The per-parameter formulation it replaces built
// about ten graph nodes per parameter -- 4500 for a 450-tensor UNet, rebuilt in
// Python every step, which is where most of an AdamW step's host time went.
//
// The tensors of one launch travel in the kernel's arguments: pointers, sizes,
// and the first block of each, so a block finds its tensor by a short scan.
// The arithmetic is the decoupled-weight-decay form the torch front end uses:
//   p = p * (1 - lr * wd)
//   m = b1 * m + (1 - b1) * g
//   v = b2 * v + (1 - b2) * g * g
//   p = p - m * (lr / (1 - b1^t)) / (sqrt(v) / sqrt(1 - b2^t) + eps)
// computed in float and stored in the parameter's type. The outputs share the
// inputs' storage (see infer_shape), so the update is in place.
namespace {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
constexpr int kTensors = 256;
#else
constexpr int kTensors = 64;
#endif
#if defined(IS_ROCM) && defined(BF16_STAGED)
// Staged narrow updates have many live intermediates from the mandatory
// per-expression rounding. Use four wave64s per workgroup.
constexpr int kThreads = 256;
#else
constexpr int kThreads = 512;
#endif
constexpr int kPerThread = (sizeof(T) == 2 ? 8 : 4);
#if defined(IS_ROCM) && defined(BF16_STAGED)
constexpr int64 kPerBlock = (int64)kThreads * kPerThread;
#elif defined(IS_ROCM)
constexpr int kGfx928FP32Threads = 128;
#endif

struct AdamwLaunch {
    T* p[kTensors];
    T* m[kTensors];
    T* v[kTensors];
    const T* g[kTensors];
    int64 numel[kTensors];
    int first_block[kTensors + 1];
    // 0: scalar, 1: 128-bit (float4 for fp32, uint4 for fp16/bf16),
    // 2: 64-bit (2x uint2 for fp16/bf16 when 8-byte aligned & numel%4==0).
    // ROCm staged BF16 uses 2 for a coalesced 32-bit pair.
    uint8_t vec_mode[kTensors];
    bool skip_zero_moments[kTensors];
    int count;
};

using AccT = typename std::conditional<sizeof(T) == 8, double, float>::type;

struct AdamwStep {
    AccT step_size, correction, decay, beta1, beta2, one_minus_beta1, one_minus_beta2, eps;
    AccT inv_correction = AccT(1);
};

#if !defined(IS_ROCM) || !defined(BF16_STAGED)
template <typename Vec>
__device__ __forceinline__ Vec adamw_ld(const Vec* ptr) {
    return *ptr;
}

template <typename Vec>
__device__ __forceinline__ void adamw_st(Vec* ptr, Vec val) {
    *ptr = val;
    return;
}

__device__ __forceinline__ bool positive_zero(float4 value) {
    return (__float_as_uint(value.x) | __float_as_uint(value.y)
            | __float_as_uint(value.z) | __float_as_uint(value.w)) == 0;
}

__device__ __forceinline__ bool positive_zero(uint4 value) {
    return (value.x | value.y | value.z | value.w) == 0u;
}

// One element. The casts round through the parameter's type exactly where the
// per-parameter path stores and reloads, so the two agree bit for bit.
template <typename ElemT>
__device__ __forceinline__ void adamw_element(const AdamwStep& s, ElemT grad, ElemT& p,
                                              ElemT& m, ElemT& v) {
#ifdef SCALAR_RECIP
    adamw_foreach_element<true>(s, grad, p, m, v);
#elif defined(TORCH_FOREACH)
    adamw_foreach_element<false>(s, grad, p, m, v);
#else
    const AccT param = AccT(T(AccT(p) * s.decay));
    const AccT moment = s.beta1 * AccT(m) + s.one_minus_beta1 * AccT(grad);
    const AccT variance = s.beta2 * AccT(v) + s.one_minus_beta2 * AccT(grad) * AccT(grad);
    const AccT m_r = AccT(T(moment));
    const AccT v_r = AccT(T(variance));
    m = ElemT(m_r);
    v = ElemT(v_r);
    AccT denom;
    if constexpr (sizeof(AccT) == 8) {
        denom = sqrt(v_r) / s.correction + s.eps;
    } else {
        denom = sqrtf(v_r) / s.correction + s.eps;
    }
    p = ElemT(param - m_r * s.step_size / denom);
#endif
}

__device__ __forceinline__ void adamw_element_half(const AdamwStep& s, T gt, T& pt, T& mt, T& vt) {
#ifdef BF16_STAGED
    // Match the Torch frontend BF16 update's exact rounding boundaries:
    // grad_sq = grad * grad (in bf16), then Python-scalar products promote
    // to FP32 and narrow back; bias-correction scalar and eps narrow to bf16.
    const float grad = float(gt);
    const T m_new = T(float(mt) * s.beta1) + T(grad * s.one_minus_beta1);
    const T grad_sq = gt * gt;
    const T v_new = T(float(vt) * s.beta2) + T(float(grad_sq) * s.one_minus_beta2);
    const T den = T(T(sqrtf(float(v_new))) / T(s.correction)) + T(s.eps);
    const T delta = T(float(m_new) * s.step_size) / den;
    mt = m_new;
    vt = v_new;
    pt = T(float(pt) * s.decay) - delta;
#else
    const float grad = float(gt);
    const float param = float(T(float(pt) * s.decay));
    const T m_new = T(s.beta1 * float(mt) + s.one_minus_beta1 * grad);
    const T v_new = T(s.beta2 * float(vt) + s.one_minus_beta2 * grad * grad);
    const float mf = float(m_new);
    const float vf = float(v_new);
    mt = m_new;
    vt = v_new;
    pt = T(param - mf * s.step_size / (sqrtf(vf) / s.correction + s.eps));
#endif
    return;
}

#ifdef IS_ROCM
// Avoid addressable memcpy temporaries, which can end up in private memory.
template <typename ElemT>
__device__ __forceinline__ ElemT adamw_unpack16(uint16_t bits) {
    if constexpr (std::is_same<ElemT, __half>::value) return __ushort_as_half(bits);
    else {
        ElemT value;
        value.data = bits;
        return value;
    }
}

template <typename ElemT>
__device__ __forceinline__ uint16_t adamw_bits16(ElemT value) {
    if constexpr (std::is_same<ElemT, __half>::value) return __half_as_ushort(value);
    else return value.data;
}

template <typename ElemT>
__device__ __forceinline__ uint32_t adamw_pack16(ElemT lo, ElemT hi) {
    return uint32_t(adamw_bits16(lo)) | (uint32_t(adamw_bits16(hi)) << 16);
}
#endif

template <typename ElemT>
__device__ __forceinline__ void adamw_pair_half(
    const AdamwStep& s, uint32_t g2, uint32_t& p2, uint32_t& m2, uint32_t& v2) {
    static_assert(sizeof(ElemT) == 2, "half pair helper requires 16-bit element type");
#ifdef IS_ROCM
    ElemT pl = adamw_unpack16<ElemT>(p2), ph = adamw_unpack16<ElemT>(p2 >> 16);
    ElemT ml = adamw_unpack16<ElemT>(m2), mh = adamw_unpack16<ElemT>(m2 >> 16);
    ElemT vl = adamw_unpack16<ElemT>(v2), vh = adamw_unpack16<ElemT>(v2 >> 16);
    adamw_element_half(s, adamw_unpack16<ElemT>(g2), pl, ml, vl);
    adamw_element_half(s, adamw_unpack16<ElemT>(g2 >> 16), ph, mh, vh);
    p2 = adamw_pack16(pl, ph);
    m2 = adamw_pack16(ml, mh);
    v2 = adamw_pack16(vl, vh);
#else
    struct Pair { ElemT lo, hi; };
    Pair gp, pp, mp, vp;
    memcpy(&gp, &g2, sizeof(Pair));
    memcpy(&pp, &p2, sizeof(Pair));
    memcpy(&mp, &m2, sizeof(Pair));
    memcpy(&vp, &v2, sizeof(Pair));
    adamw_element_half(s, gp.lo, pp.lo, mp.lo, vp.lo);
    adamw_element_half(s, gp.hi, pp.hi, mp.hi, vp.hi);
    memcpy(&p2, &pp, sizeof(Pair));
    memcpy(&m2, &mp, sizeof(Pair));
    memcpy(&v2, &vp, sizeof(Pair));
#endif
    return;
}

template <typename ElemT>
__device__ __forceinline__ void adamw_decay_pair_half(float decay, uint32_t& p2) {
    static_assert(sizeof(ElemT) == 2, "half pair helper requires 16-bit element type");
#ifdef IS_ROCM
    const ElemT lo = ElemT(float(adamw_unpack16<ElemT>(p2)) * decay);
    const ElemT hi = ElemT(float(adamw_unpack16<ElemT>(p2 >> 16)) * decay);
    p2 = adamw_pack16(lo, hi);
#else
    struct Pair { ElemT lo, hi; };
    Pair pp;
    memcpy(&pp, &p2, sizeof(Pair));
    pp.lo = ElemT(float(pp.lo) * decay);
    pp.hi = ElemT(float(pp.hi) * decay);
    memcpy(&p2, &pp, sizeof(Pair));
#endif
    return;
}

#endif

#if defined(IS_ROCM) && defined(BF16_STAGED)
__device__ __forceinline__ uint16_t bf16_rne(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    // Select a quiet NaN by bits so neither infinities nor signed zeros
    // require a special branch, even under the HIP fast-math modes.
    return (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : rounded;
}

__device__ __forceinline__ float bf16_float(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

__device__ __forceinline__ float bf16_round(float value) {
    return bf16_float(bf16_rne(value));
}

struct StagedUpdate { uint16_t p, m, v; };

__device__ __forceinline__ StagedUpdate adamw_staged_element(
        AdamwStep s, float correction, float eps, uint16_t g, uint16_t p,
        uint16_t m, uint16_t v) {
    // All arithmetic is FP32, but narrow at each store in the unfused
    // Torch expression, including the BF16 bias correction and epsilon.
    const float grad = bf16_float(g);
    const float grad_sq = bf16_round(grad * grad);
    const uint16_t next_m = bf16_rne(bf16_round(bf16_float(m) * s.beta1)
                                  + bf16_round(grad * s.one_minus_beta1));
    const uint16_t next_v = bf16_rne(bf16_round(bf16_float(v) * s.beta2)
                                  + bf16_round(grad_sq * s.one_minus_beta2));
    const float denom = bf16_round(bf16_round(bf16_round(sqrtf(bf16_float(next_v)))
                                             / correction) + eps);
    const float delta = bf16_round(bf16_round(bf16_float(next_m) * s.step_size) / denom);
    return {bf16_rne(bf16_round(bf16_float(p) * s.decay) - delta), next_m, next_v};
}

__device__ __forceinline__ void adamw_staged_pair(AdamwStep s, float correction, float eps,
        uint32_t g, uint32_t& p, uint32_t& m, uint32_t& v) {
    const auto lo = adamw_staged_element(s, correction, eps, g, p, m, v);
    const auto hi = adamw_staged_element(s, correction, eps, g >> 16, p >> 16, m >> 16, v >> 16);
    p = uint32_t(lo.p) | (uint32_t(hi.p) << 16);
    m = uint32_t(lo.m) | (uint32_t(hi.m) << 16);
    v = uint32_t(lo.v) | (uint32_t(hi.v) << 16);
    return;
}

__global__ void __launch_bounds__(kThreads) fused_adamw_staged_kernel(
        const AdamwLaunch launch, const StepT* step) {
    // Leave the launch table in read-only kernarg storage. Only the active
    // tensor's addresses are needed, not a thread-local copy of the table.
    const AdamwStep s{step[5], step[6], step[4], step[0], step[2], step[1], step[3], step[7]};
    const float correction = bf16_round(s.correction), eps = bf16_round(s.eps);
    const int total = launch.first_block[launch.count];
    int t = 0;
    for (int block = blockIdx.x; block < total; block += gridDim.x) {
        for (int lo = t, hi = launch.count - 1; ; ) {
            if (lo >= hi) { t = lo; break; }
            const int mid = (lo + hi + 1) >> 1;
            if (launch.first_block[mid] <= block) lo = mid; else hi = mid - 1;
        }
        const int64 base = (int64)(block - launch.first_block[t]) * kPerBlock;
        const int64 size = launch.numel[t];
        auto* p = launch.p[t];
        auto* m = launch.m[t];
        auto* v = launch.v[t];
        const auto* g = launch.g[t];
        int64 scalar_base = base;
        if (launch.vec_mode[t] == 1) {
            const int64 i = base / 8 + threadIdx.x;
            if (i < size / 8) {
                const uint4 gp = reinterpret_cast<const uint4*>(g)[i];
                uint4 pp = reinterpret_cast<const uint4*>(p)[i];
                uint4 mp = reinterpret_cast<const uint4*>(m)[i];
                uint4 vp = reinterpret_cast<const uint4*>(v)[i];
                adamw_staged_pair(s, correction, eps, gp.x, pp.x, mp.x, vp.x);
                adamw_staged_pair(s, correction, eps, gp.y, pp.y, mp.y, vp.y);
                adamw_staged_pair(s, correction, eps, gp.z, pp.z, mp.z, vp.z);
                adamw_staged_pair(s, correction, eps, gp.w, pp.w, mp.w, vp.w);
                reinterpret_cast<uint4*>(p)[i] = pp;
                reinterpret_cast<uint4*>(m)[i] = mp;
                reinterpret_cast<uint4*>(v)[i] = vp;
            }
            // Only the last block can contain this scalar remainder.
            scalar_base = size / 8 * 8;
        } else if (launch.vec_mode[t] == 2) {
            auto* p2 = reinterpret_cast<uint32_t*>(p);
            auto* m2 = reinterpret_cast<uint32_t*>(m);
            auto* v2 = reinterpret_cast<uint32_t*>(v);
            const auto* g2 = reinterpret_cast<const uint32_t*>(g);
            #pragma unroll 1
            for (int k = 0; k < kPerThread / 2; ++k) {
                const int64 i = base / 2 + k * kThreads + threadIdx.x;
                if (i >= size / 2) break;
                uint32_t pp = p2[i], mp = m2[i], vp = v2[i];
                adamw_staged_pair(s, correction, eps, g2[i], pp, mp, vp);
                p2[i] = pp;
                m2[i] = mp;
                v2[i] = vp;
            }
            scalar_base = size / 2 * 2;
        }
        if (scalar_base >= base + kPerBlock) continue;
        #pragma unroll 1
        for (int64 i = scalar_base + threadIdx.x; i < size && i < base + kPerBlock; i += kThreads) {
            const auto update = adamw_staged_element(s, correction, eps, g[i].data,
                                                     p[i].data, m[i].data, v[i].data);
            p[i].data = update.p;
            m[i].data = update.m;
            v[i].data = update.v;
        }
    }
    return;
}
#else
template <int Threads>
__global__ void __launch_bounds__(Threads) fused_adamw_kernel(
    const AdamwLaunch launch, const StepT* step, double lr,
    bool lr_in_step, bool skip_in_step, bool hyper_in_step,
    bool correction_in_step, bool complement_in_step, double beta1,
    double beta2, double one_minus_beta1, double one_minus_beta2,
    float log_beta1, float log_beta2, double weight_decay, double eps) {
    // The step's scalars, once per block. Every thread used to compute them,
    // and in double: two `pow`s per thread, 1.5e8 of them for a 0.6B-parameter
    // model, on parts where double runs at 1/64 the float rate -- the update
    // took 46 ms where its memory traffic needs 18.
#ifdef BF16_STAGED
    const AdamwStep scalars{
        AccT(step[5]), AccT(step[6]), AccT(step[4]),
        AccT(step[0]), AccT(step[2]), AccT(step[1]), AccT(step[3]), AccT(step[7])};
    const bool shared_zero_update = false;
#else
    __shared__ AdamwStep shared_scalars;
    __shared__ bool shared_skip, shared_zero_update;
    if (threadIdx.x == 0) {
        // A two-element step carries the learning rate as well: a captured
        // step is replayed without the optimizer running, so whatever changes
        // between steps has to be read on the device rather than baked into
        // the launch.
        const double rate = lr_in_step ? step[1] : lr;
        // [step, lr, found_inf, beta1, beta2, weight_decay, eps] keeps an
        // external scheduler's values live across whole-step recordings.
        const double b1 = hyper_in_step ? step[3] : beta1;
        const double b2 = hyper_in_step ? step[4] : beta2;
        const double decay = hyper_in_step ? step[5] : weight_decay;
        shared_scalars.eps = hyper_in_step ? step[6] : eps;
        // A third element is a gradient scaler's found-inf: the step is
        // skipped on the device, parameters and moments untouched, as the
        // scaler would skip it on the host.
        shared_skip = skip_in_step && step[2] != 0.f;
        // Preserve the precision of the configured betas until after
        // computing their complements and bias corrections.
        const double one_minus_b1 = complement_in_step ? double(step[9])
            : (hyper_in_step ? (1.0 - b1) : one_minus_beta1);
        const double one_minus_b2 = complement_in_step ? double(step[10])
            : (hyper_in_step ? (1.0 - b2) : one_minus_beta2);
        if (correction_in_step) {
            shared_scalars.step_size = step[7];
            shared_scalars.correction = step[8];
            shared_scalars.inv_correction = AccT(1) / shared_scalars.correction;
        } else {
#ifdef IS_ROCM
            // Some ROCm devices do not implement FP64 arithmetic. The normal
            // ROCm provider supplies host-computed corrections; direct dynamic
            // calls use expm1f with host-FP64 log(beta) (or log1pf(-one_minus_b)
            // for live headers) so near-1 betas never round to 1.0f before logf.
            const float lb1 = hyper_in_step
                ? ((b1 > 0.0 && b1 < 1.0) ? log1pf(-float(one_minus_b1)) : logf(float(b1)))
                : log_beta1;
            const float lb2 = hyper_in_step
                ? ((b2 > 0.0 && b2 < 1.0) ? log1pf(-float(one_minus_b2)) : logf(float(b2)))
                : log_beta2;
            shared_scalars.step_size = float(rate) / -expm1f(float(*step) * lb1);
            shared_scalars.correction = sqrtf(-expm1f(float(*step) * lb2));
            shared_scalars.inv_correction = AccT(1) / shared_scalars.correction;
#else
            (void)log_beta1;
            (void)log_beta2;
            const double n = *step;
            shared_scalars.step_size = rate / (1.0 - ::pow(b1, n));
            const double bc2_sqrt = sqrt(1.0 - ::pow(b2, n));
            shared_scalars.correction = bc2_sqrt;
            shared_scalars.inv_correction = 1.0 / bc2_sqrt;
#endif
        }
        shared_scalars.decay = 1.0 - rate * decay;
        shared_scalars.beta1 = b1;
        shared_scalars.beta2 = b2;
        shared_scalars.one_minus_beta1 = one_minus_b1;
        shared_scalars.one_minus_beta2 = one_minus_b2;
        constexpr AccT kMinPos = (sizeof(AccT) == 8) ? AccT(DBL_MIN) : AccT(FLT_MIN);
        shared_zero_update = shared_scalars.beta1 >= AccT(0) && shared_scalars.beta1 <= AccT(1)
            && shared_scalars.beta2 >= AccT(0) && shared_scalars.beta2 <= AccT(1)
            && isfinite(shared_scalars.step_size) && !signbit(shared_scalars.step_size)
            && isfinite(shared_scalars.correction) && shared_scalars.correction >= kMinPos
            && isfinite(shared_scalars.eps) && shared_scalars.eps >= kMinPos;
    }
    __syncthreads();
    if (shared_skip) return;
    const AdamwStep scalars = shared_scalars;
#endif
    // A block per kPerBlock consecutive elements of one tensor, the whole
    // launch's worth of them at once. A grid of eight blocks per SM walking
    // them moved 771 GB/s of the update's traffic on a 4090, this 805 -- what
    // a device-to-device copy gets -- the per-block scalars above included.
    const int total = launch.first_block[launch.count];
    int t = 0;
    for (int block = blockIdx.x; block < total; block += gridDim.x) {
        // The tensor whose blocks hold this one: the last that starts at or
        // before it. `block` increases monotonically across loop iterations,
        // so start the search from the previous tensor `t`.
        for (int lo = t, hi = launch.count - 1; ; ) {
            if (lo >= hi) { t = lo; break; }
            int mid = (lo + hi + 1) >> 1;
            if (launch.first_block[mid] <= block) lo = mid; else hi = mid - 1;
        }
        const int64 base = (int64)(block - launch.first_block[t]) * Threads * kPerThread;
        T* p = launch.p[t];
        T* m = launch.m[t];
        T* v = launch.v[t];
        const T* g = launch.g[t];
        const int64 size = launch.numel[t];
#if defined(IS_ROCM)
        // On HIP the last block can run vector I/O for its aligned prefix
        // and use the scalar loop below only for the remaining elements.
        int64 scalar_base = base;
        if (launch.vec_mode[t]) {
            const int lanes = launch.vec_mode[t] == 1 ? kPerThread : 4;
            scalar_base = size / lanes * lanes;
        }
#else
        const int64 scalar_base = base;
#endif
        if constexpr (sizeof(T) == 4) {
            if (launch.vec_mode[t] == 1) {
                // kPerThread is four: the block's elements as one float4 a thread.
                const int64 i = base / 4 + threadIdx.x;
                if (i < size / 4) {
                    float4 gv = adamw_ld(reinterpret_cast<const float4*>(g) + i);
                    float4 mv = adamw_ld(reinterpret_cast<const float4*>(m) + i);
                    float4 vv = adamw_ld(reinterpret_cast<const float4*>(v) + i);
                    // Untouched regions with +0 moments only need decay.
                    if (launch.skip_zero_moments[t] && shared_zero_update &&
                        positive_zero(gv) && positive_zero(mv) && positive_zero(vv)) {
                        if (scalars.decay != 1.0f) {
                            float4 pv = reinterpret_cast<const float4*>(p)[i];
                            reinterpret_cast<float4*>(p)[i] = make_float4(
                                pv.x * scalars.decay, pv.y * scalars.decay,
                                pv.z * scalars.decay, pv.w * scalars.decay);
                        }
                    } else {
                        float4 pv = reinterpret_cast<const float4*>(p)[i];
                        adamw_element(scalars, gv.x, pv.x, mv.x, vv.x);
                        adamw_element(scalars, gv.y, pv.y, mv.y, vv.y);
                        adamw_element(scalars, gv.z, pv.z, mv.z, vv.z);
                        adamw_element(scalars, gv.w, pv.w, mv.w, vv.w);
                        reinterpret_cast<float4*>(p)[i] = pv;
                        adamw_st(reinterpret_cast<float4*>(m) + i, mv);
                        adamw_st(reinterpret_cast<float4*>(v) + i, vv);
                    }
                }
#ifndef IS_ROCM
                continue;
#endif
            }
        }
        if constexpr (sizeof(T) == 2) {
            if (launch.vec_mode[t] == 1) {
                // Vectorize 16-bit (fp16/bf16) parameters as 8-element uint4 (128-bit) loads/stores.
                const int64 i = base / 8 + threadIdx.x;
                if (i < size / 8) {
                    uint4 gr = adamw_ld(reinterpret_cast<const uint4*>(g) + i);
                    uint4 mr = adamw_ld(reinterpret_cast<const uint4*>(m) + i);
                    uint4 vr = adamw_ld(reinterpret_cast<const uint4*>(v) + i);
                    if (launch.skip_zero_moments[t] && shared_zero_update &&
                        positive_zero(gr) && positive_zero(mr) && positive_zero(vr)) {
                        if (scalars.decay != 1.0f) {
                            uint4 pr = reinterpret_cast<const uint4*>(p)[i];
                            adamw_decay_pair_half<T>(scalars.decay, pr.x);
                            adamw_decay_pair_half<T>(scalars.decay, pr.y);
                            adamw_decay_pair_half<T>(scalars.decay, pr.z);
                            adamw_decay_pair_half<T>(scalars.decay, pr.w);
                            reinterpret_cast<uint4*>(p)[i] = pr;
                        }
                    } else {
                        uint4 pr = reinterpret_cast<const uint4*>(p)[i];
                        adamw_pair_half<T>(scalars, gr.x, pr.x, mr.x, vr.x);
                        adamw_pair_half<T>(scalars, gr.y, pr.y, mr.y, vr.y);
                        adamw_pair_half<T>(scalars, gr.z, pr.z, mr.z, vr.z);
                        adamw_pair_half<T>(scalars, gr.w, pr.w, mr.w, vr.w);
                        reinterpret_cast<uint4*>(p)[i] = pr;
                        adamw_st(reinterpret_cast<uint4*>(m) + i, mr);
                        adamw_st(reinterpret_cast<uint4*>(v) + i, vr);
                    }
                }
#ifndef IS_ROCM
                continue;
#endif
            }
            if (launch.vec_mode[t] == 2) {
                // For 8-byte aligned tensors, two coalesced 64-bit passes
                // cover the full packs in the block.
                const int64 base4 = base / 4;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int64 i = base4 + (int64)s * Threads + threadIdx.x;
                    if (i >= size / 4) break;
                    uint2 gr = adamw_ld(reinterpret_cast<const uint2*>(g) + i);
                    uint2 pr = reinterpret_cast<const uint2*>(p)[i];
                    uint2 mr = adamw_ld(reinterpret_cast<const uint2*>(m) + i);
                    uint2 vr = adamw_ld(reinterpret_cast<const uint2*>(v) + i);
                    adamw_pair_half<T>(scalars, gr.x, pr.x, mr.x, vr.x);
                    adamw_pair_half<T>(scalars, gr.y, pr.y, mr.y, vr.y);
                    reinterpret_cast<uint2*>(p)[i] = pr;
                    adamw_st(reinterpret_cast<uint2*>(m) + i, mr);
                    adamw_st(reinterpret_cast<uint2*>(v) + i, vr);
                }
#ifndef IS_ROCM
                continue;
#endif
            }
        }
        const int64 block_end = base + int64(Threads) * kPerThread;
        const int64 scalar_end = size < block_end ? size : block_end;
        for (int64 i = scalar_base + threadIdx.x; i < scalar_end; i += Threads) {
            if constexpr (sizeof(T) == 2) {
                T pt = p[i], mt = m[i], vt = v[i];
                adamw_element_half(scalars, g[i], pt, mt, vt);
                p[i] = pt;
                m[i] = mt;
                v[i] = vt;
            } else {
                AccT param = AccT(p[i]), moment = AccT(m[i]), variance = AccT(v[i]);
                adamw_element(scalars, AccT(g[i]), param, moment, variance);
                m[i] = T(moment);
                v[i] = T(variance);
                p[i] = T(param);
            }
        }
    }
    return;
}
#endif
} // namespace

void FusedAdamwOp::jit_run() {
    const bool serial = requires_ordered_updates();
    const StepT* step_ptr = step->ptr<StepT>();
#if !defined(IS_ROCM) || !defined(BF16_STAGED)
    const bool lr_in_step = step->num >= 2;
    const bool skip_in_step = step->num >= 3;
    const bool complement_in_step = step->num == 11;
    const bool correction_in_step = step->num == 9 || complement_in_step;
    const bool hyper_in_step = step->num == 7 || correction_in_step;
    const double host_one_minus_b1 = 1.0 - beta1;
    const double host_one_minus_b2 = 1.0 - beta2;
    const float host_log_b1 = (beta1 > 0.0 && beta1 < 1.0)
        ? static_cast<float>(std::log1p(-host_one_minus_b1))
        : static_cast<float>(std::log(beta1));
    const float host_log_b2 = (beta2 > 0.0 && beta2 < 1.0)
        ? static_cast<float>(std::log1p(-host_one_minus_b2))
        : static_cast<float>(std::log(beta2));
#endif
    AdamwLaunch launch;
    launch.count = 0;
    int blocks = 0;
    int block_limit = 1 << 30;
    int threads = kThreads;
    {
        int device = 0;
#ifdef IS_ROCM
        CHECK(hipGetDevice(&device) == hipSuccess) << "Unable to read the AdamW device";
#else
        CHECK(cudaGetDevice(&device) == cudaSuccess) << "Unable to read the AdamW device";
#endif
        static thread_local int cached_sm[64] = {0};
        int multiprocessors = (device >= 0 && device < 64) ? cached_sm[device] : 0;
#if defined(IS_ROCM) && !defined(BF16_STAGED)
        if constexpr (sizeof(T) == sizeof(float)) {
            static thread_local bool gfx928[64] = {};
            if (!multiprocessors && device >= 0 && device < 64) {
                hipDeviceProp_t props{};
                CHECK(hipGetDeviceProperties(&props, device) == hipSuccess)
                    << "Unable to read the AdamW device properties";
                multiprocessors = cached_sm[device] = props.multiProcessorCount;
                gfx928[device] = std::strncmp(props.gcnArchName, "gfx928", 6) == 0
                    && (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
            }
            // Two waves per workgroup improve scheduling of the FP32
            // vector update on gfx928; keep the original plan elsewhere.
            if (device >= 0 && device < 64 && gfx928[device]) threads = kGfx928FP32Threads;
        }
#endif
        if (multiprocessors <= 0) {
#ifdef IS_ROCM
            CHECK(hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device) == hipSuccess)
                << "Unable to read the AdamW device's multiprocessor count";
#else
            CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) == cudaSuccess)
                << "Unable to read the AdamW device's multiprocessor count";
#endif
            if (device >= 0 && device < 64) cached_sm[device] = multiprocessors;
        }
        if (step->loop_options && step->loop_options.data().count("adamw_collective_overlap")) {
            // Host-staged collectives and AdamW share device bandwidth. A small
            // grid lets the update progress without holding up the NCCL kernels.
            threads = kThreads;
            block_limit = std::max(1, multiprocessors / 8);
        } else {
            // Launch one block per contiguous tile (no artificial 4096-block cap)
            // so adjacent CTAs stream sequentially through DRAM row buffers and
            // execute the tensor binary search once.
            block_limit = 1 << 30;
        }
    }
    const int64 elements_per_block = int64(threads) * kPerThread;
    auto flush = [&]() {
        if (!launch.count) return;
        launch.first_block[launch.count] = blocks;
        const int grid = std::min(blocks, block_limit);
#if defined(IS_ROCM) && defined(BF16_STAGED)
        fused_adamw_staged_kernel<<<grid, kThreads>>>(launch, step_ptr);
#else
        auto submit = [&](auto block_size) {
            constexpr int block_threads = decltype(block_size)::value;
            fused_adamw_kernel<block_threads><<<grid, block_threads>>>(launch, step_ptr, lr,
                lr_in_step, skip_in_step, hyper_in_step, correction_in_step,
                complement_in_step, beta1, beta2, host_one_minus_b1, host_one_minus_b2,
                host_log_b1, host_log_b2, weight_decay, eps);
        };
#ifdef IS_ROCM
        if constexpr (sizeof(T) == sizeof(float)) {
            if (threads == kGfx928FP32Threads)
                submit(std::integral_constant<int, kGfx928FP32Threads>{});
            else
                submit(std::integral_constant<int, kThreads>{});
        } else
#endif
        submit(std::integral_constant<int, kThreads>{});
#endif
        launch.count = 0;
        blocks = 0;
    };
    for (uint i = 0; i < parameters.size(); ++i) {
        const int64 numel = parameters[i]->num;
        if (!numel) continue;
        const int64 need = (numel + elements_per_block - 1) / elements_per_block;
        // One launch's grid stays within int range and the table stays full.
        if (serial || launch.count == kTensors || blocks + need > (int64)(1 << 30)) flush();
        int c = launch.count++;
        launch.p[c] = new_parameters[i]->ptr<T>();
        launch.m[c] = new_moments[i]->ptr<T>();
        launch.v[c] = new_variances[i]->ptr<T>();
        launch.g[c] = gradients[i]->ptr<T>();
        launch.numel[c] = numel;
        const size_t ptr_bits = (size_t)launch.p[c] | (size_t)launch.m[c]
            | (size_t)launch.v[c] | (size_t)launch.g[c];
#if defined(IS_ROCM) && defined(BF16_STAGED)
        launch.vec_mode[c] = !(ptr_bits & 15u) ? 1 : !(ptr_bits & 3u) ? 2 : 0;
#else
#ifdef IS_ROCM
        const auto packable = [numel](int lanes) { return numel >= lanes; };
#else
        const auto packable = [numel](int lanes) { return numel % lanes == 0; };
#endif
        if (sizeof(T) == 4) {
            launch.vec_mode[c] = (packable(4) && (ptr_bits & 15u) == 0) ? 1 : 0;
        } else if (sizeof(T) == 2) {
            if (packable(8) && (ptr_bits & 15u) == 0) {
                launch.vec_mode[c] = 1;
            } else if (packable(4) && (ptr_bits & 7u) == 0) {
                launch.vec_mode[c] = 2;
            } else {
                launch.vec_mode[c] = 0;
            }
        } else {
            launch.vec_mode[c] = 0;
        }
        auto disjoint = [numel](T* a, T* b) {
            auto lhs = reinterpret_cast<uintptr_t>(a), rhs = reinterpret_cast<uintptr_t>(b);
            const auto distance = lhs > rhs ? lhs - rhs : rhs - lhs;
            return distance / sizeof(T) >= static_cast<uint64_t>(numel);
        };
        launch.skip_zero_moments[c] = (sizeof(T) == 4 || sizeof(T) == 2)
            && launch.vec_mode[c] == 1 && numel >= (1 << 18)
            && disjoint(launch.p[c], launch.m[c]) && disjoint(launch.p[c], launch.v[c]);
#endif
        launch.first_block[c] = blocks;
        blocks += (int)need;
    }
    flush();
}
#else
void FusedAdamwOp::jit_run() {
    USER_ERROR << "fused_adamw is only available through a mapped backend";
}
#endif // JIT_cuda
#endif // JIT

} // jittor
