// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/composite/device_copy_op.h"
#include "ops/op_register.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "mem/swap.h"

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

// `x`'s elements in order into dense host memory at `out`. A strided `x`
// -- a channels-last activation, a weight read through permuted strides -- is
// brought over as the span of storage it covers and put in order here, so
// reading it costs no dense copy on the device.
static void copy_to_host(void* out, Var* x, Device source) {
    if (x->is_contiguous()) {
        backend_copy(out, {}, x->mem_ptr, source, x->size);
        return;
    }
    Allocation span(cpu_allocator, x->storage_span_bytes());
    backend_copy(span.ptr, {}, x->mem_ptr, source, x->storage_span_bytes());
    const int n = x->shape.size();
    const int64 dsize = x->dsize();
    vector<int64> index(n, 0);
    const char* from = (const char*)span.ptr;
    char* to = (char*)out;
    int64 offset = 0;
    for (int64 i=0; i<x->num; ++i) {
        std::memcpy(to + i*dsize, from + offset*dsize, dsize);
        for (int d=n-1; d>=0; --d) {
            if (++index[d] < x->shape[d]) { offset += x->storage_stride(d); break; }
            offset -= (x->shape[d]-1) * x->storage_stride(d);
            index[d] = 0;
        }
    }
}

void DeviceCopyOp::run() {
    auto source = allocation_device(x->allocator);
    if (device < 0) {
        if (!y->allocator->is_cuda()) {
            copy_to_host(y->mem_ptr, x, source);
            return;
        }
        Allocation host(cpu_allocator, y->size);
        copy_to_host(host.ptr, x, source);

        // The executor allocates outputs on the op's device before run(). A
        // host copy is the exception: replace that temporary device block
        // with the independently allocated host block after the D2H copy.
        if (save_mem)
            free_with_swap(y);
        else
            y->allocator->free(y->mem_ptr, y->size, y->allocation);
        y->mem_ptr = host.ptr;
        y->allocation = host.allocation;
        y->allocator = host.allocator;
        host.ptr = nullptr;
        if (save_mem) registe_swap(y);
        return;
    }
    auto target = allocation_device(y->allocator);
    // Ordered backend copies retain the source until the transfer completes
    // and make the destination compute stream wait before consuming it.
    backend_copy(y->mem_ptr, target, x->mem_ptr, source, x->size, true);
}

VarPtr device_copy(Var* x, int device) {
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
