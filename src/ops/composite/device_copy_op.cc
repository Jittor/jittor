// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/composite/device_copy_op.h"
#include "runtime/graph_capture.h"
#include "ops/composite/contiguous_op.h"
#include "ops/op_register.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "mem/swap.h"
#ifdef IS_ACL
#include "core/var_holder.h"
#include "runtime/async_exec.h"
#include "runtime/executor_entry.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/runtime.h"
#include "acl_runtime.h"
#endif

namespace jittor {

// Resolved on first use rather than at static-init time: the order in which
// the op registry is filled across translation units is not defined.
static VarPtr make_device_copy(Var* x, int device) {
    static auto ctor = op_constructor<VarPtr, Var*, int>("device_copy");
    return ctor(x, device);
}

DeviceCopyOp::DeviceCopyOp(Var* x, int device) : x(x), device(device) {
    x->require_storage("copy from meta to a real device");
    if (device >= 0 && !x->is_contiguous()) {
        forward(make_device_copy(contiguous_storage(x), device));
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    // This is the one op whose output device is not its input's, so
    // Op::init must leave the placement alone.
    set_flag(OpFlags::_manual_device);
    int count = get_device_count();
    USER_CHECK(device >= -1 && (device < 0 || device < count))
        << "Invalid CUDA device index" << device >> ", visible device count is" << count;
    y = create_output(nullptr, x->dtype());
    y->set_flag(VarFlags::_is_scalar, x->flag(VarFlags::_is_scalar));
    y->set_flag(VarFlags::_is_constant, x->flag(VarFlags::_is_constant));
    y->set_flag(VarFlags::_placement_published);
    int host_affinity = x->placement.explicit_backend
        ? (x->placement.device.backend == BackendId::Cpu ? x->device_id : x->placement.device.index)
        : x->device_id;
    if (device < 0) {
        y->set_flag(VarFlags::_host_resident);
        y->placement = TensorPlacement({BackendId::Cpu, 0});
        // Under an explicit CPU construction scope (e.g. Torch Tensor.cpu()),
        // clear device_id to -1. Native Var.cpu() keeps the source accelerator
        // affinity on `device_id` so `x.cuda(3).cpu().cuda()` returns to card 3
        // while `placement` pins operations on the host copy to CPU even under `use_cuda=1`.
        TensorPlacement scoped = current_tensor_placement();
        y->device_id = (scoped.explicit_backend && scoped.device.backend == BackendId::Cpu)
            ? -1 : host_affinity;
    } else {
        y->placement = TensorPlacement({accelerator_backend_id(), device});
        y->device_id = device;
    }
    if (x->name.ptr)
        y->name = x->name;
}

VarPtr DeviceCopyOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // The gradient of a move is a move back to the source's logical placement.
    // Unplaced native Vars follow the runtime backend even if temporarily
    // staged on the host via migrate_to_cpu().
    bool source_is_cpu = x->placement.explicit_backend
        ? x->placement.device.backend == BackendId::Cpu
        : (x->flag(VarFlags::_host_resident) || !runtime_use_cuda());
    int target_dev = source_is_cpu
        ? -1
        : (x->placement.explicit_backend ? x->placement.device.index : x->device_id);
    if (source_is_cpu && x->placement.explicit_backend && x->device_id < 0) {
        // Preserve explicit Torch CPU affinity (device_id == -1) on the
        // backward copy so gradient hooks comparing logical/raw CPU placement
        // do not see the forward accelerator's card index.
        TensorPlacementScope cpu_scope(TensorPlacement({BackendId::Cpu, 0}));
        return make_device_copy(dout, -1);
    }
    return make_device_copy(dout, target_dev);
}

void DeviceCopyOp::infer_shape() {
    y->set_shape(x->shape);
    if (device < 0) {
        if (y->device_id >= 0) {
            y->device_id = x->placement.explicit_backend
                ? (x->placement.device.backend == BackendId::Cpu ? x->device_id : x->placement.device.index)
                : x->device_id;
        }
    } else {
        y->device_id = device;
    }
}

void DeviceCopyOp::jit_prepare(JK& jk) {
    // No generated kernel: run() issues the copy itself.
}

// Read wide contiguous rows directly into their final host positions. A
// blocking copy per row is worthwhile only when it skips substantial gaps.
static bool try_copy_cuda_blocks(void* out, const Var* x, Device source, int64 span_bytes) {
    const int64 dense_bytes = x->size;
    if (source.backend != BackendId::Cuda || !out || !x->mem_ptr || x->num <= 0
            || dense_bytes <= 0 || dense_bytes > span_bytes / 2
            || x->storage_strides.size() != x->shape.size())
        return false;

    const int64 item = x->dsize();
    if (item <= 0 || dense_bytes / item != x->num || dense_bytes % item)
        return false;
    int split = -1;
    int64 elements = 1, inner = 1;
    for (int d = int(x->shape.size()) - 1; d >= 0; --d) {
        const int64 extent = x->shape[d];
        if (extent == 1) continue;
        const int64 stride = x->storage_strides[d];
        if (stride <= 0 || extent <= 0 || elements > x->num / extent)
            return false;
        elements *= extent;
        if (split < 0) {
            if (stride == inner) inner = elements;
            else split = d;
        }
    }
    if (elements != x->num) return false;
    const int64 inner_bytes = inner * item;
    const int64 blocks = elements / inner;
    if (inner_bytes < 64 * 1024 || blocks < 2 || blocks > 512
            || span_bytes - dense_bytes < blocks * 256 * 1024)
        return false;

    // mem_ptr already starts at the view offset. storage_span_bytes() checked
    // the sum of (extent - 1) * stride and its byte conversion for overflow.
    // Each coordinate is bounded by that extent, so even permuted rows end
    // within the span. Only the destination blocks need to be disjoint.
    for (int64 block = 0; block < blocks; ++block) {
        int64 index = block, offset = 0;
        for (int d = split; d >= 0; --d) {
            const int64 extent = x->shape[d];
            offset += (index % extent) * x->storage_strides[d];
            index /= extent;
        }
        backend_copy(static_cast<char*>(out) + block * inner_bytes, {},
                     static_cast<const char*>(x->mem_ptr) + offset * item, source, inner_bytes);
    }
    return true;
}

static void copy_to_host(void* out, Var* x, Device source) {
    if (x->is_contiguous()) {
        backend_copy(out, {}, x->mem_ptr, source, x->size);
        return;
    }
    const int64 span_bytes = x->storage_span_bytes();
    if (try_copy_cuda_blocks(out, x, source, span_bytes)) return;
    Allocation span(cpu_allocator, span_bytes);
    backend_copy(span.ptr, {}, x->mem_ptr, source, span_bytes);
    pack_strided_cpu(x, span.ptr, out);
}

void DeviceCopyOp::run() {
    auto source = allocation_device(x->allocator);
    if (device < 0) {
        if (!y->allocator->is_cuda()) {
            // ACL DMA benefits from page-locked host storage. The ordinary
            // output allocator is intentionally pageable, so replace it before
            // the copy when the shared pinned allocator is available. This
            // covers lazy DeviceCopyOp results as well as the direct fast path.
            if (source.backend == BackendId::Acl) {
                Allocator* pinned = get_pinned_host_allocator();
                if (pinned && !is_explicit_pinned_host_allocator(y->allocator)) {
                    Allocation host(pinned, y->size);
                    copy_to_host(host.ptr, x, source);
                    if (save_mem) {
                        free_with_swap(y);
                        adopt_var_allocation(y, host);
                        registe_swap(y);
                    } else {
                        replace_var_allocation(y, host);
                    }
                    return;
                }
            }
            copy_to_host(y->mem_ptr, x, source);
            return;
        }
        Allocation host(cpu_allocator, y->size);
        copy_to_host(host.ptr, x, source);

        // The executor allocates outputs on the op's device before run(). A
        // host copy is the exception: replace that temporary device block
        // with the independently allocated host block after the D2H copy.
        if (save_mem) {
            free_with_swap(y);
            adopt_var_allocation(y, host);
            registe_swap(y);
        } else {
            replace_var_allocation(y, host);
        }
        return;
    }
    auto target = allocation_device(y->allocator);
    // Ordered backend copies retain the source until the transfer completes
    // and make the destination compute stream wait before consuming it.
    ScopedCaptureH2DSourceVar capture_h2d_guard(
        source.backend == BackendId::Cpu ? x : nullptr);
    backend_copy(y->mem_ptr, target, x->mem_ptr, source, x->size, true);
}

#ifdef IS_ACL
DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);

// Finished, explicitly placed inputs need no graph traversal to perform a
// blocking host transfer. Allocate the final destination directly, especially
// for D2H where DeviceCopyOp may otherwise replace a temporary device buffer.
static VarPtr try_acl_host_copy(Var* x, int device) {
    if (!runtime_flag_no_grad() || !runtime_use_cuda() || keep_graph || save_mem ||
            profiler_enable || step_trace_active() || graph_capture_active() ||
            state_capture_active() || async_exec_inflight.load(std::memory_order_acquire) ||
            accelerator_backend_id() != BackendId::Acl || device < -1 ||
            !x->is_finished() || !x->mem_ptr || !x->allocator || x->num <= 0 ||
            !x->is_contiguous() || x->is_meta ||
            x->flag(VarFlags::_execution_failed) || x->borrowed_storage)
        return {};
    const bool to_host = device == -1;
    const auto src = allocation_device(x->allocator);
    const auto dst = to_host ? Device{BackendId::Cpu, 0} : Device{BackendId::Acl, device};
    if (src.backend != (to_host ? BackendId::Acl : BackendId::Cpu)
            || (to_host && (!x->placement.explicit_backend
                || x->placement.device.backend != src.backend
                || x->placement.device.index != src.index))
            || (!to_host && x->placement.explicit_backend
                && x->placement.device.backend != src.backend)
            || (to_host ? src.index : device) != current_device())
        return {};
    ExecutorEntryScope entry{ExecutorEntryScope::NonBlocking{}};
    if (!entry.owns) return {};

    VarPtr source(x);  // The blocking backend copy may release the GIL.
    VarPtr result(x->shape, x->dtype());
    // Device-to-host reads are often followed by scalar inspection or a host
    // consumer. Use page-locked storage when available so ACL can complete the
    // DMA directly into the returned tensor. Keep pageable memory as a fallback
    // for builds where the pinned allocator is unavailable.
    Allocator* host_allocator = to_host ? get_pinned_host_allocator() : nullptr;
    if (to_host && !host_allocator) host_allocator = cpu_allocator;
    Allocation buf(to_host ? host_allocator : get_allocator(dst, false), x->size);
    adopt_var_allocation(result.ptr, buf);
    result->placement = TensorPlacement(dst);
    const auto scoped = current_tensor_placement();
    result->device_id = to_host
        ? (scoped.explicit_backend && scoped.device.backend == BackendId::Cpu ? -1 : src.index)
        : device;
    result->set_flag(VarFlags::_host_resident, to_host);
    result->set_flag(VarFlags::_placement_published);
    result->set_flag(VarFlags::_is_scalar, x->flag(VarFlags::_is_scalar));
    result->set_flag(VarFlags::_is_constant, x->flag(VarFlags::_is_constant));
    if (x->name.ptr) result->name = x->name;
    result->set_stop_grad();
    // backend_copy synchronizes the ACL compute stream after a D2H enqueue.
    // A full device wait is needed only after an auxiliary or user stream has
    // existed, because that stream is not ordered by the compute-stream wait.
    // Keeping this state in the ACL backend preserves the safe fallback while
    // avoiding a duplicate device+stream synchronization on the common path.
    if (to_host && acl_has_external_streams(src.index))
        backend_synchronize(src);
    backend_copy(result->mem_ptr, dst, source->mem_ptr, src, result->size, !to_host);
    result->finish_pending_liveness();
    return result;
}
#endif

VarPtr device_copy(Var* x, int device) {
#ifdef IS_ACL
    if (auto result = try_acl_host_copy(x, device)) return result;
#endif
    return make_device_copy(x, device);
}

void adapt_cpu_scalar_operands(const PlacementInputs& inputs, vector<VarPtr>& owners) {
    for (auto* slot : inputs)
        if (*slot && (*slot)->is_meta) return;
    auto is_cpu_zero_dim_scalar = [](Var* value) {
        if (!value || value->shape.size() != 0) return false;
        if (value->placement.explicit_backend)
            return value->placement.device.backend == BackendId::Cpu;
        return value->flag(VarFlags::_host_resident) || !runtime_use_cuda();
    };
    auto format_placement = [](TensorPlacement p) -> string {
        if (p.device.backend == BackendId::Cpu) return "cpu";
        const char* name = backend_ops(p.device.backend).name;
        string label = (name && name[0]) ? string(name) : string("accelerator");
        if (p.device.index >= 0) label += ":" + S(p.device.index);
        return label;
    };
    auto backend_title = [](BackendId b) -> const char* {
        switch (b) {
            case BackendId::Cpu: return "CPU";
            case BackendId::Cuda: return "CUDA";
            case BackendId::Acl: return "ACL";
            case BackendId::Rocm: return "ROCm";
            case BackendId::Corex: return "CoreX";
            default: return "accelerator";
        }
    };
    TensorPlacement target;
    for (auto* slot : inputs) {
        auto* value = *slot;
        if (!value || !value->placement.explicit_backend) continue;
        if (!value->flag(VarFlags::_placement_published) && !value->is_finished()
                && (value->flag(VarFlags::_is_scalar)
                    || value->flag(VarFlags::_is_constant))) continue;
        if (is_cpu_zero_dim_scalar(value)) continue;
        USER_CHECK(!target.explicit_backend || target == value->placement)
            << "Expected all tensor inputs on the same backend and device, but found "
            >> format_placement(target) << "and " >> format_placement(value->placement)
            >> ((target.device.backend == value->placement.device.backend
                    && target.device.backend != BackendId::Cpu)
                ? (string(" (expected all inputs to be on the same ")
                   + backend_title(target.device.backend)
                   + " device). Move one side with .to(\""
                   + format_placement(target) + "\") / .to_device() first.")
                : (string(" (mixing CPU and accelerator tensors requires an explicit device copy, e.g. .to(\"")
                   + format_placement(target) + "\") or .cpu())."));
        target = value->placement;
    }
    if (!target.explicit_backend || target.device.backend == BackendId::Cpu) return;
    for (auto* slot : inputs) {
        auto* value = *slot;
        if (!is_cpu_zero_dim_scalar(value)) continue;
        // Replace the constructor argument before typed members, broadcasting
        // subgraphs and Node edges are created. The source Var never moves.
        owners.emplace_back(device_copy(value, target.device.index));
        *slot = owners.back().ptr;
    }
}

} // jittor
