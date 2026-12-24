#include "ops/composite/fused_sgd_op.h"
#include "core/var.h"
#include <algorithm>
#include <cmath>

namespace jittor {

#ifndef JIT
FusedSgdOp::FusedSgdOp(
    vector<Var*>&& parameters, vector<Var*>&& velocities, vector<Var*>&& gradients,
    float64 lr, float64 momentum, float64 weight_decay, float64 dampening,
    bool nesterov, bool maximize, bool first_step, vector<Var*>&& rate)
    : parameters(parameters), velocities(velocities), gradients(gradients), rate(rate),
      lr(lr), momentum(momentum), weight_decay(weight_decay), dampening(dampening),
      nesterov(nesterov), maximize(maximize), first_step(first_step) {
    USER_CHECKop(parameters.size(),>,0);
    USER_CHECKop(parameters.size(),==,velocities.size());
    USER_CHECKop(parameters.size(),==,gradients.size());
    USER_CHECKop(rate.size(),<=,1);
    for (auto value : rate)
        USER_CHECK(value->dtype() == ns_float32 && value->num == 1)
            << "fused_sgd takes its device learning rate as one float32 element";
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    for (uint i=0; i<parameters.size(); ++i) {
        USER_CHECK(parameters[i]->shape == velocities[i]->shape) << "fused_sgd parameters and velocities must have matching shape" << "at index" << i;
        USER_CHECK(parameters[i]->shape == gradients[i]->shape) << "fused_sgd parameters and gradients must have matching shape" << "at index" << i;
        USER_CHECK(parameters[i]->dtype() == velocities[i]->dtype()) << "fused_sgd parameters and velocities must have matching dtype" << "at index" << i;
        USER_CHECK(parameters[i]->dtype() == gradients[i]->dtype()) << "fused_sgd parameters and gradients must have matching dtype" << "at index" << i;
    }
    for (auto value : parameters)
        new_parameters.push_back(create_output(nullptr, value->dtype()));
    for (auto value : velocities)
        new_velocities.push_back(create_output(nullptr, value->dtype()));
}

VarPtr FusedSgdOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return nullptr;
}

void FusedSgdOp::infer_shape() {
    for (uint i=0; i<parameters.size(); ++i) {
        new_parameters[i]->set_shape(parameters[i]->shape);
        new_velocities[i]->set_shape(velocities[i]->shape);
        new_parameters[i]->share_with(parameters[i]);
        new_velocities[i]->share_with(velocities[i]);
    }
    if (!ordered) {
        ordered = true;
        vector<Var*> written(parameters);
        written.insert(written.end(), velocities.begin(), velocities.end());
        order_after_readers(this, written);
    }
}

void FusedSgdOp::jit_prepare(JK& jk) {
    if (execution_backend() == BackendId::Cpu)
        return;
    jk << "«N=" << parameters.size();
    add_jit_define(jk, "T", parameters[0]->dtype());
}

namespace {

template <typename T>
static void run_fused_sgd_cpu_one(
    Var* param,
    Var* new_param,
    Var* vel,
    Var* new_vel,
    Var* grad,
    T lr,
    T momentum,
    T weight_decay,
    double dampening,
    bool plain,
    bool has_weight_decay,
    bool nesterov,
    bool maximize,
    bool first_step
) {
    const int64 numel = new_param->num;
    if (numel <= 0) return;
    const T* p_in = param->ptr<T>();
    T* p_out = new_param->ptr<T>();
    const T* g = grad->ptr<T>();
    if (plain) {
        if (!has_weight_decay && !maximize) {
            #pragma omp parallel for if(numel >= 65536)
            for (int64 j = 0; j < numel; ++j)
                p_out[j] = p_in[j] - g[j] * lr;
        } else {
            #pragma omp parallel for if(numel >= 65536)
            for (int64 j = 0; j < numel; ++j) {
                T pj = p_in[j];
                T gj = maximize ? -g[j] : g[j];
                T dp = has_weight_decay ? (gj + pj * weight_decay) : gj;
                p_out[j] = pj - dp * lr;
            }
        }
        return;
    }
    // Portable maximize computes 1 - dampening in Python before the dtype cast.
    const T one_minus_damp = maximize ? T(1.0 - dampening) : T(1) - T(dampening);
    const T* v_in = vel->ptr<T>();
    T* v_out = new_vel->ptr<T>();
    #pragma omp parallel for if(numel >= 65536)
    for (int64 j = 0; j < numel; ++j) {
        T pj = p_in[j];
        T gj = maximize ? -g[j] : g[j];
        T dp = has_weight_decay ? (gj + pj * weight_decay) : gj;
        T vj = dp;
        if (!first_step) {
            // With a single use of the negated gradient, the CPU expression
            // rounds the momentum product before accumulating the gradient.
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
            if (maximize && !has_weight_decay && !nesterov)
                vj = std::fma(dp, one_minus_damp, v_in[j] * momentum);
            else
#endif
                vj = v_in[j] * momentum + dp * one_minus_damp;
        }
        v_out[j] = vj;
        T upd = nesterov ? (dp + vj * momentum) : vj;
        p_out[j] = pj - upd * lr;
    }
}

} // namespace

void FusedSgdOp::run() {
    const double eff_lr = rate.size() ? (double)rate[0]->ptr<float>()[0] : lr;
    // A nonzero coefficient may round to zero in the parameter dtype.
    const bool plain = momentum == 0.0;
    const bool has_weight_decay = weight_decay != 0.0;
    for (uint i = 0; i < new_parameters.size(); ++i) {
        const NanoString dt = new_parameters[i]->dtype();
        if (dt == ns_float32) {
            run_fused_sgd_cpu_one<float>(
                parameters[i], new_parameters[i], velocities[i], new_velocities[i], gradients[i],
                (float)eff_lr, (float)momentum, (float)weight_decay, dampening,
                plain, has_weight_decay, nesterov, maximize, first_step);
        } else if (dt == ns_float64) {
            run_fused_sgd_cpu_one<double>(
                parameters[i], new_parameters[i], velocities[i], new_velocities[i], gradients[i],
                eff_lr, momentum, weight_decay, dampening,
                plain, has_weight_decay, nesterov, maximize, first_step);
        } else {
            USER_ERROR << "fused_sgd CPU path supports float32/float64, got " << dt;
        }
    }
}

#else // JIT
#ifdef JIT_cuda
// Every parameter of the list in a handful of launches, the way torch's
// foreach SGD does it, updating the parameters and velocities in place: the
// outputs share the inputs' storage (see infer_shape). A captured step then
// has nothing to copy back -- the update used to land in fresh buffers, and
// every replay of a ResNet-50 step copied 320 of them into the parameters,
// running statistics included, as 320 separate copies.
//
// The arithmetic is the one the per-parameter path and PyTorch use:
//   dp = g + wd * p
//   v  = first_step ? dp : momentum * v + (1 - dampening) * dp
//   p  = p - lr * (nesterov ? dp + momentum * v : v)
// and without momentum, p = p - lr * dp with v untouched.
namespace {
constexpr int kTensors = 48;
constexpr int kThreads = 256;
constexpr int kPerThread = 4;
constexpr int64 kPerBlock = (int64)kThreads * kPerThread;

struct SgdLaunch {
    T* p[kTensors];
    T* v[kTensors];
    const T* g[kTensors];
    int64 numel[kTensors];
    int first_block[kTensors + 1];
    // float tensors whose pointers are 16-byte aligned and whose size is a
    // multiple of four: a thread moves a float4 of each at once.
    bool vector[kTensors];
    int count;
};

struct SgdStep {
    float lr, momentum, weight_decay, one_minus_damp;
    bool nesterov, maximize, plain, first_step, has_weight_decay;
};

// The formerly portable maximize path rounds the product before addition
// in strict mode. Keep the existing fused rounding for minimization.
__device__ __forceinline__ float sgd_madd(const SgdStep& s, float a, float b, float c) {
    return s.maximize ? a * b + c : fmaf(a, b, c);
}

__device__ __forceinline__ void sgd_element(const SgdStep& s, float grad, float& p, float& v) {
    float g = s.maximize ? -grad : grad;
    float dp = s.has_weight_decay ? sgd_madd(s, p, s.weight_decay, g) : g;
    if (s.plain) {
        p = p - dp * s.lr;
        return;
    }
    // The first update seeds the buffer with the undampened dp.
    v = s.first_step ? dp : sgd_madd(s, s.momentum, v, dp * s.one_minus_damp);
    p = p - (s.nesterov ? sgd_madd(s, s.momentum, v, dp) : v) * s.lr;
}

__global__ void fused_sgd_kernel(SgdLaunch launch, const float* rate, SgdStep s) {
    if (rate) s.lr = *rate;
    const int total = launch.first_block[launch.count];
    int t = 0;
    for (int block = blockIdx.x; block < total; block += gridDim.x) {
        // The tensor whose blocks hold this one: the last that starts at or
        // before it.
        for (int lo = 0, hi = launch.count - 1; ; ) {
            if (lo >= hi) { t = lo; break; }
            int mid = (lo + hi + 1) >> 1;
            if (launch.first_block[mid] <= block) lo = mid; else hi = mid - 1;
        }
        const int64 base = (int64)(block - launch.first_block[t]) * kPerBlock;
        T* p = launch.p[t];
        T* v = launch.v[t];
        const T* g = launch.g[t];
        if (sizeof(T) == 4 && launch.vector[t]) {
            const int64 i = base / 4 + threadIdx.x;
            if (i * 4 >= launch.numel[t]) continue;
            float4 gv = reinterpret_cast<const float4*>(g)[i];
            float4 pv = reinterpret_cast<float4*>(p)[i];
            float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (!s.plain) vv = reinterpret_cast<float4*>(v)[i];
            sgd_element(s, gv.x, pv.x, vv.x);
            sgd_element(s, gv.y, pv.y, vv.y);
            sgd_element(s, gv.z, pv.z, vv.z);
            sgd_element(s, gv.w, pv.w, vv.w);
            reinterpret_cast<float4*>(p)[i] = pv;
            if (!s.plain) reinterpret_cast<float4*>(v)[i] = vv;
            continue;
        }
        for (int k = 0; k < kPerThread; k++) {
            const int64 i = base + (int64)k * kThreads + threadIdx.x;
            if (i >= launch.numel[t]) break;
            float param = float(p[i]), velocity = s.plain ? 0.f : float(v[i]);
            sgd_element(s, float(g[i]), param, velocity);
            if (!s.plain) v[i] = T(velocity);
            p[i] = T(param);
        }
    }
}
} // namespace

void FusedSgdOp::jit_run() {
    const float* rate_ptr = rate.size() ? rate[0]->ptr<float>() : nullptr;
    SgdStep s;
    s.lr = (float)lr;
    s.momentum = (float)momentum;
    s.weight_decay = (float)weight_decay;
    s.has_weight_decay = weight_decay != 0.0;
    s.one_minus_damp = maximize ? float(1.0 - dampening) : 1.0f - float(dampening);
    s.nesterov = nesterov;
    s.maximize = maximize;
    // torch.optim.SGD touches the buffer only while momentum is on: with it
    // off, dampening and Nesterov do nothing either.
    s.plain = momentum == 0;
    s.first_step = first_step;
    SgdLaunch launch;
    launch.count = 0;
    int blocks = 0;
    auto flush = [&]() {
        if (!launch.count) return;
        launch.first_block[launch.count] = blocks;
        fused_sgd_kernel<<<blocks, kThreads>>>(launch, rate_ptr, s);
        launch.count = 0;
        blocks = 0;
    };
    for (uint i = 0; i < parameters.size(); ++i) {
        const int64 numel = parameters[i]->num;
        if (!numel) continue;
        const int64 need = (numel + kPerBlock - 1) / kPerBlock;
        if (launch.count == kTensors || blocks + need > (int64)(1 << 30)) flush();
        int c = launch.count++;
        launch.p[c] = new_parameters[i]->ptr<T>();
        launch.v[c] = new_velocities[i]->ptr<T>();
        launch.g[c] = gradients[i]->ptr<T>();
        launch.numel[c] = numel;
        launch.vector[c] = sizeof(T) == 4 && numel % 4 == 0
            && (((size_t)launch.p[c] | (size_t)launch.v[c] | (size_t)launch.g[c]) & 15) == 0;
        launch.first_block[c] = blocks;
        blocks += (int)need;
    }
    flush();
}
#else
void FusedSgdOp::jit_run() {
    USER_ERROR << "fused_sgd is only available through a mapped backend";
}
#endif // JIT_cuda
#endif // JIT

} // jittor
