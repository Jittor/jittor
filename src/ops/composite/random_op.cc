// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <random>

#include "core/var.h"
#include "runtime/init.h"
#include "ops/composite/random_op.h"
#include "runtime/device.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/rng_state.h"
#include "runtime/torch_cpu_normal.h"

namespace jittor {

#ifndef JIT
RandomOp::RandomOp(NanoVector shape, NanoString dtype, NanoString type,
                   RandomGenerator* generator, bool torch_normal) : torch_normal(torch_normal) {
    note_rng_op_enqueued();
    const auto backend = construction_target_backend();
    if (generator && (backend == BackendId::Acl || generator->state->backend == BackendId::Acl)) {
        USER_CHECK(backend == BackendId::Acl && generator->state->backend == BackendId::Acl)
            << "random: generator backend must match the ACL output backend";
        USER_CHECK(dtype == ns_float32 && type == ns_uniform && !torch_normal)
            << "Private ACL generators support float32 uniform draws only";
        #ifdef HAS_ACCELERATOR
        USER_CHECK(backend_runs_op_natively(BackendId::Acl, "random"))
            << "Private ACL random requires the native ACL random launcher";
        #else
        USER_CHECK(false) << "Private ACL random requires an ACL-enabled runtime";
        #endif
    }
    if (torch_normal)
        USER_CHECK(backend == BackendId::Cpu && type == ns_normal
                   && (dtype == ns_float32 || dtype == ns_float64))
            << "Torch CPU normal generation requires a CPU float32 or float64 output";
    #ifdef HAS_ACCELERATOR
    if (backend != BackendId::Cpu && !(generator && backend == BackendId::Acl)) {
        auto accelerated_random = find_op_capability<VarPtr, NanoVector, NanoString, NanoString, RandomGenerator*>(
            backend, OpCapability::Random, shape, dtype, type, generator);
        if (accelerated_random) {
            auto var = accelerated_random(shape, dtype, type, generator);
            forward(var);
            return;
        }
    }
    #endif
    output = create_output(shape, dtype);
    this->type = type;
    if (generator) this->gen = generator->state;
    else rematerialization_preserve_rng = rematerialization_preserves_rng();
    USER_CHECK(type == ns_normal || type == ns_uniform);
    if (gen && backend == BackendId::Acl) {
        USER_CHECK(output->device_id == gen->device_id)
            << "random: private ACL generator device must match the output device";
        const auto span = gen->reserve_acl(output->num);
        from_acl_generator = true;
        acl_seed = span.seed;
        acl_offset = span.offset;
        acl_span = output->num;
    }
    #ifdef HAS_ACCELERATOR
    // No capability op, but the backend may run `random` itself -- ACL does,
    // through its own launcher. Without this flag the executor treats the op
    // as CPU-only and reports a backend fallback for every weight
    // initialisation, dropout mask and sampled tensor.
    if (backend != BackendId::Cpu && backend_runs_op_natively(backend, "random"))
        set_flag(OpFlags::_cuda);
    #endif
}

void RandomOp::jit_prepare(JK& jk) {
    jk << "«T:" << output->dtype();
    jk << "«R:" << type;
}

#else // JIT
#ifdef JIT_cpu
void RandomOp::jit_run() {
    USER_CHECK(!gen || gen->backend != BackendId::Acl)
        << "Private ACL random cannot execute through a CPU fallback";
    std::unique_lock<std::mutex> owner_lock;
    if (gen) owner_lock = std::unique_lock<std::mutex>(gen->mutex);
    if (torch_normal) {
        if (!output->num) return;
        auto& owner = runtime_rng_state();
        auto& normal = gen ? gen->cpu_torch_normal : owner.host_torch_normal;
        const uint64 seed = gen ? uint64(gen->seed_) : owner.host_seed;
        if (rematerialization_preserve_rng && rematerialization_torch_rng) {
            auto replay = *rematerialization_torch_rng;
            fill_torch_normal(replay, output->ptr<T>(), output->num);
        } else {
            if (!normal) normal = std::make_shared<TorchCpuNormal>(seed);
            if (rematerialization_preserve_rng)
                rematerialization_torch_rng = std::make_shared<TorchCpuNormal>(*normal);
            fill_torch_normal(*normal, output->ptr<T>(), output->num);
        }
        return;
    }
    auto* generator = gen ? &gen->cpu_engine : get_random_engine();
    std::default_random_engine replay_engine;
    if (rematerialization_preserve_rng) {
        if (rematerialization_rng) {
            replay_engine = *rematerialization_rng;
            generator = &replay_engine;
        } else rematerialization_rng = std::make_shared<std::default_random_engine>(*generator);
    }
    @if(@strcmp(@R,uniform)==0,
        std::uniform_real_distribution<T> distribution(0.0,1.0);,
        std::normal_distribution<T> distribution(0.0,1.0);
    )
    auto* __restrict__ x = output->ptr<T>();
    index_t num = output->num;
    // On pre-P0952 libstdc++ a float uniform draw consumes strictly one
    // minstd_rand0 step. Verify that at the top-of-range preimage so toolchains
    // using P0952R2 rejection sampling (GCC 16+) fall back to serial draws.
#if defined(_OPENMP) && defined(__GLIBCXX__)
    if (type == ns_uniform && std::is_same<T, float>::value
            && std::is_same<std::default_random_engine, std::minstd_rand0>::value
            && num >= 262144) {
        static const bool single_step_draw =
            minstd_float_draw_is_single_step<std::uniform_real_distribution<float>>();
        if (single_step_draw) {
            constexpr int64 chunk = 65536;
            const auto initial = *generator;
            auto probe = initial;
            const uint64 first = probe();
            #pragma omp parallel for schedule(static) firstprivate(distribution)
            for (int64 begin = 0; begin < num; begin += chunk) {
                auto local = initial;
                if (begin) {
                    // The probe is already one step ahead of the initial state.
                    uint64 state = first, factor = std::minstd_rand0::multiplier;
                    constexpr uint64 modulus = std::minstd_rand0::modulus;
                    for (int64 n = begin - 1; n; n >>= 1) {
                        if (n & 1) state = state * factor % modulus;
                        factor = factor * factor % modulus;
                    }
                    local.seed(state);
                }
                const int64 end = std::min<int64>(num, begin + chunk);
                for (int64 i = begin; i < end; ++i)
                    x[i] = distribution(local);
                if (end == num) *generator = local;
            }
            return;
        }
    }
#endif
    for (index_t i=0; i<num; i++)
        x[i] = distribution(*generator);
}
#else // JIT_cuda
void RandomOp::jit_run() {
    // cuda device code
}
#endif // JIT_cpu
#endif // JIT

} // jittor
