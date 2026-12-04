#include <algorithm>
#include <vector>
#include <cstring>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_mul.h>
#include "acl_fused_ascendc.h"
#include "fused_sgd_ascendc.h"

#include "acl_jittor.h"
#include "core/var.h"
#include "fused_sgd_op_acl.h"

namespace jittor
{
    namespace {
    // Foreach issues separate passes. Concurrent tile updates have the same
    // dependencies when destinations are disjoint from all other operands.
    struct Range { uintptr_t begin, end; bool written; };

    bool launch_sgd(const FusedSgdAttr& attr, const vector<Var*>& inputs,
                    const vector<Var*>& outputs, Var* rate) {
        if (!attr.momentum && !attr.weightDecay && !rate) return false;
        if (std::strncmp(acl_soc_name(), "Ascend910B", 10) != 0) return false;
        std::vector<Range> ranges;
        const size_t count = attr.tensorCount;
        ranges.reserve(3 * count + 1);
        auto add_range = [&](Var* value, bool written) {
            if (value->dtype() != ns_float32 || !value->is_contiguous()) return false;
            if (!value->num) return true;
            auto begin = reinterpret_cast<uintptr_t>(value->mem_ptr);
            if (!begin || begin % alignof(float)) return false;
            ranges.push_back({begin, begin + value->size, written});
            return true;
        };
        for (size_t i = 0; i < count; ++i) {
            if (!add_range(outputs[i], true) ||
                !add_range(outputs[count + i], attr.momentum != 0) ||
                !add_range(inputs[2 * count + i], false)) return false;
        }
        if (rate && !add_range(rate, false)) return false;
        std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
            return a.begin < b.begin;
        });
        uintptr_t read_end = 0, write_end = 0;
        for (const auto& range : ranges) {
            if (range.begin < write_end || (range.written && range.begin < read_end)) return false;
            if (range.written) write_end = range.end;
            else read_end = std::max(read_end, range.end);
        }

        static const auto launch = acl_ascendc_kernel(fused_sgd_source);
        if (!launch) return false;
        const float retained = attr.isFirstStep ? 1.f : float(1.0 - attr.dampening);
        const float sign = attr.maximize ? -1.f : 1.f;
        SgdStep step{attr.lr, attr.momentum, attr.weightDecay, retained, sign,
                     1.f - attr.lr * attr.weightDecay, -attr.lr * sign,
                     attr.nesterov ? -attr.lr * attr.momentum : -attr.lr,
                     retained * attr.weightDecay, attr.momentum != 0,
                     attr.weightDecay != 0, attr.isFirstStep, attr.nesterov};
        SgdBatch batch;
        constexpr size_t capacity = sizeof(batch.tensors) / sizeof(SgdSegment);
        static const int cores = acl_vector_cores();
        for (size_t base = 0; base < count; base += capacity) {
            size_t span = std::min(capacity, count - base);
            for (size_t i = 0; i < span; ++i) {
                const size_t slot = base + i;
                batch.tensors[i] = {uintptr_t(outputs[slot]->mem_ptr),
                            uintptr_t(outputs[count + slot]->mem_ptr),
                            uintptr_t(inputs[2 * count + slot]->mem_ptr),
                            uint64_t(outputs[slot]->num)};
            }
            void* args[]{batch.tensors, &step, rate ? rate->mem_ptr : nullptr};
            launch(args, span, cores, aclstream);
            auto status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (status != ACL_SUCCESS)
                throw std::runtime_error("AscendC SGD launch failed: " + acl_error_to_string(status));
        }
        return true;
    }
    } // namespace

    // Foreach reads coefficients from device tensors. With a live rate,
    // multiply the rate-dependent suffix on the same stream. The optional
    // parameter decay coefficient is affine: 1 - lr * weight_decay.
    void FusedSgdOpRunner::stageRateCoefficients(const std::vector<float>& values,
                                                size_t rate_begin, bool add_one) {
        stageCoefficients(values);
        if (!rate) return;
        int64_t one = 1;
        std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> device_rate(
            aclCreateTensor(&one, 1, ACL_FLOAT, &one, 0, ACL_FORMAT_ND, &one, 1, rate->mem_ptr),
            aclDestroyTensor);
        CHECK(device_rate != nullptr);
        for (size_t i = rate_begin; i < values.size(); ++i) {
            auto* dest = coefficient(i);
            ret = aclnnInplaceMulGetWorkspaceSize(dest, device_rate.get(), &workspaceSize, &executor);
            launch(ret, aclnnInplaceMul, false);
        }
        if (add_one) {
            float value = 1.f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar(
                aclCreateScalar(&value, ACL_FLOAT), aclDestroyScalar);
            CHECK(scalar != nullptr);
            ret = aclnnInplaceAddsGetWorkspaceSize(coefficient(rate_begin), scalar.get(),
                                                   scalar.get(), &workspaceSize, &executor);
            launch(ret, aclnnInplaceAdds, false);
        }
    }

    FusedSgdOpRunner::FusedSgdOpRunner() : ForeachOpRunner("FusedSgd")
    {
    }

    bool FusedSgdOpRunner::tryInplaceUpdate(const FusedSgdAttr& attr)
    {
        const size_t count = attr.tensorCount;
        CHECK(count && in_.size() == 3 * count && out_.size() == 2 * count);
        for (size_t i = 0; i < out_.size(); ++i) {
            CHECK(in_[i]->size == out_[i]->size);
            if (in_[i]->mem_ptr != out_[i]->mem_ptr) return false;
        }
        // The AscendC launcher consumes raw buffers. Only the ACLNN path
        // needs to construct tensor descriptors for the five lists.
        if (!launch_sgd(attr, in_, out_, rate)) return false;
        syncRun();
        return true;
    }

    void FusedSgdOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<FusedSgdAttr *>(op_attr.get());
        CHECK(attr != nullptr);
        const int64_t count = attr->tensorCount;
        CHECK(count > 0);
        // inputs: parameters, velocities, gradients; outputs: new parameters,
        // new velocities. The outputs share storage with their inputs, so the
        // copies below are normally skipped.
        CHECK(inputTensors.size() == size_t(count * 3));
        CHECK(outputTensors.size() == size_t(count * 2));

        for (int64_t slot = 0; slot < count * 2; ++slot)
        {
            CHECK(in_[slot]->size == out_[slot]->size);
            if (in_[slot]->mem_ptr == out_[slot]->mem_ptr)
                continue;
            ret = aclrtMemcpyAsync(out_[slot]->mem_ptr, out_[slot]->size,
                                   in_[slot]->mem_ptr, in_[slot]->size,
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error("fused SGD D2D copy failed: " + acl_error_to_string(ret));
        }

        if (launch_sgd(*attr, in_, out_, rate)) {
            syncRun();
            return;
        }


        // The portable update is
        //     dp = sign * grad + weight_decay * param
        //     v  = first_step ? dp : momentum * v + (1 - dampening) * dp
        //     p  = p - lr * (nesterov ? dp + momentum * v : v)
        // and every coefficient below is one term of it folded so that no
        // temporary the size of the parameter list is needed: `dp` never
        // materialises, its two halves are accumulated into `v` (and, for
        // Nesterov, into `p`) separately.
        //
        // On the velocity buffer's first real touch (jittor-core-gaps.md
        // §3.3) it must be SEEDED from the raw, undampened dp rather than
        // folded via the recurrence into whatever the zero-initialized
        // buffer already held -- expressed here by zeroing only the v <-
        // momentum*v term's own coefficient and un-damping dp's own
        // contribution to v. The Nesterov correction (`-lr*momentum` below)
        // always uses the REAL momentum, first step or not: PyTorch's own
        // `d_p.add(buf, alpha=momentum)` does not special-case it, since by
        // that point `buf` already holds the correct (seeded-or-recurred) v.
        const float sign = attr->maximize ? -1.0f : 1.0f;
        const float lr = rate ? 1.0f : attr->lr;
        if (attr->momentum == 0)
        {
            // Without momentum the velocity buffer is not part of the update,
            // and torch.optim.SGD leaves it as it is (Nesterov and dampening
            // included: both act through the buffer). It was seeded from dp
            // here (a momentum-free step goes as a "first step"), so pausing
            // momentum and resuming it continued from the last gradient
            // instead of the buffer the earlier steps built:
            //     p = p * (1 - lr * weight_decay) - lr * sign * grad
            std::vector<float> coefficients;
            if (attr->weightDecay != 0)
                coefficients.push_back(rate ? -attr->weightDecay : 1.0f - lr * attr->weightDecay);
            coefficients.push_back(-lr * sign);
            stageRateCoefficients(coefficients, 0, attr->weightDecay != 0);
            for (int64_t base = 0; base < count; base += list_limit)
            {
                const int64_t span = std::min(list_limit, count - base);
                const bool last = base + span >= count;
                const aclTensorList *parameters = outputList(base, span);
                const aclTensorList *gradients = inputList(count * 2 + base, span);
                size_t next = 0;
                if (attr->weightDecay != 0)
                    foreachMulScalar(parameters, coefficient(next++), parameters, false);
                foreachAddList(parameters, gradients, coefficient(next++), parameters, last);
            }
            return;
        }
        const float retained = attr->isFirstStep ? 1.0f : float(1.0 - attr->dampening);
        const float momentum = float(attr->momentum);
        const float momentum_for_v = attr->isFirstStep ? 0.0f : momentum;
        const bool decays = attr->weightDecay != 0;

        std::vector<float> coefficients;
        coefficients.push_back(momentum_for_v);                         // v <- momentum * v
        coefficients.push_back(retained * sign);                       // v += . * grad
        if (decays)
            coefficients.push_back(retained * float(attr->weightDecay)); // v += . * param
        const size_t rate_begin = coefficients.size();
        if (!attr->nesterov)
        {
            coefficients.push_back(-lr);                               // p += . * v
        }
        else
        {
            if (decays)
                coefficients.push_back(rate ? -attr->weightDecay : 1.0f - lr * attr->weightDecay);
            coefficients.push_back(-lr * sign);                        // p += . * grad
            coefficients.push_back(-lr * momentum);                    // p += . * v
        }
        stageRateCoefficients(coefficients, rate_begin, attr->nesterov && decays);

        // The coefficients are the same for every slice of the parameter list,
        // so they are staged once and read again per slice.
        for (int64_t base = 0; base < count; base += list_limit)
        {
            const int64_t span = std::min(list_limit, count - base);
            const bool last = base + span >= count;
            const aclTensorList *parameters = outputList(base, span);
            const aclTensorList *velocities = outputList(count + base, span);
            const aclTensorList *gradients = inputList(count * 2 + base, span);

            size_t next = 0;
            foreachMulScalar(velocities, coefficient(next++), velocities, false);
            foreachAddList(velocities, gradients, coefficient(next++), velocities, false);
            if (decays)
                foreachAddList(velocities, parameters, coefficient(next++), velocities, false);
            if (!attr->nesterov)
            {
                foreachAddList(parameters, velocities, coefficient(next++), parameters, last);
            }
            else
            {
                if (decays)
                    foreachMulScalar(parameters, coefficient(next++), parameters, false);
                foreachAddList(parameters, gradients, coefficient(next++), parameters, false);
                foreachAddList(parameters, velocities, coefficient(next++), parameters, last);
            }
        }
    }
}
