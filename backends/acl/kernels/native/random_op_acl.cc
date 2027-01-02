#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "random_op_acl.h"
#include "acl_fused_ascendc.h"
#include "runtime/rng_state.h"

namespace jittor
{
    // Uniform binary64 needs 53 random bits. Keep the draw and the IEEE
    // encoding on the device even where CANN has no double arithmetic.
    void exec_acl_uniform64(Var *out)
    {
        const int64 count = out->numel();
        if (!count) return;
        USER_CHECK(count > 0 && out->mem_ptr && out->is_contiguous())
            << "ACL float64 uniform requires a materialized contiguous output";

        static const char source[] = R"JIT(
#include "kernel_operator.h"
#include <acl/acl.h>
using namespace AscendC;

// SplitMix64 at a fixed position in the device stream. Independent of
// grid dimensions, tile tails, and the boundaries between adjacent draws.
__aicore__ inline uint64_t mix_uint64(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__aicore__ inline uint64_t uniform_bits(uint64_t key, uint64_t position)
{
    uint64_t n = mix_uint64(key + (position + 1) * 0x9e3779b97f4a7c15ULL) >> 11;
    if (!n) return 0;
    // Encode n * 2^-53 exactly. All nonzero values are normal numbers.
    const uint64_t leading = 1ULL << 52;
    uint64_t exponent = 1022;
    while (n < leading) {
        n <<= 1;
        --exponent;
    }
    return (exponent << 52) | (n - leading);
}

extern "C" __global__ __aicore__ void jt_acl_uniform64_kernel(
    GM_ADDR output, uint64_t count, uint64_t seed, uint64_t offset)
{
    // Mix the stream seed once per block before adding successive counters.
    const uint64_t key = mix_uint64(seed);
    constexpr uint32_t tile = 256;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tile * 8);
    LocalTensor<uint32_t> bits = buffer.Get<uint32_t>();
    GlobalTensor<uint32_t> dst;
    dst.SetGlobalBuffer((__gm__ uint32_t *)output);
    for (uint64_t base = GetBlockIdx() * tile; base < count; base += GetBlockNum() * tile) {
        const uint32_t size = count - base < tile ? (uint32_t)(count - base) : tile;
        for (uint32_t i = 0; i < size; ++i) {
            const uint64_t sample = uniform_bits(key, offset + base + i);
            bits.SetValue(2 * i, (uint32_t)sample);
            bits.SetValue(2 * i + 1, (uint32_t)(sample >> 32));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copy{1, size * 8u, 0, 0, 0};
        DataCopyPad(dst[base * 2], bits, copy);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void jt_acl_uniform64_launch(void *output, uint64_t count,
    uint64_t seed, uint64_t offset, uint32_t blocks, void *stream)
{
    jt_acl_uniform64_kernel<<<blocks, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)output, count, seed, offset);
}
)JIT";
        using Launch = void (*)(void *, uint64_t, uint64_t, uint64_t, uint32_t, void *);
        static const auto launch = reinterpret_cast<Launch>(acl_compile_ascendc_kernel(
            "jt_acl_uniform64", source, "jt_acl_uniform64_launch"));
        USER_CHECK(launch) << "ACL float64 uniform requires the AscendC compiler";
        const uint32_t blocks = static_cast<uint32_t>(std::min<int64>(
            (count - 1) / 256 + 1, std::max(1, acl_ascendc_vector_cores())));
        const auto rng = reserve_acl_random(out->device_id, count);
        launch(out->mem_ptr, count, static_cast<uint64_t>(rng.seed), rng.offset, blocks, aclstream);
        const auto error = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        USER_CHECK(error == ACL_SUCCESS)
            << "ACL float64 uniform: AscendC kernel launch failed, error" << error;
        acl_ascendc_maybe_sync();
    }

    RandomOpRunner::RandomOpRunner() : BaseOpRunner("RandomUniform")
    {
        name = "RandomUniform";
    }

    RandomOpRunner::RandomOpRunner(const string &_name) : BaseOpRunner(_name)
    {
        name = _name;
    }

    void RandomOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<RandomAttr *>(op_attr.get());
        AclExecuteLauncher launcher = nullptr;
        if (name == "RandomUniform")
        {
            ret = aclnnInplaceUniformGetWorkspaceSize(outputTensors[0], 0.0, 1.0, attr->seed, attr->offset, &workspaceSize, &executor);

            launcher = aclnnInplaceUniform;
        }
        else if (name == "RandomNormal")
        {
            ret = aclnnInplaceNormalGetWorkspaceSize(outputTensors[0], 0.0, 1.0, attr->seed, attr->offset, &workspaceSize, &executor);

            launcher = aclnnInplaceNormal;
        }
        else
        {
            LOGf << "Not supported random type : " << name;
        }
        launch(ret, launcher, true);
        return;
    }
}
