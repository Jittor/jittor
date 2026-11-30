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
    USER_CHECK(device >= -1 && (device < 0 || count == 0 || device < count))
        << "Invalid CUDA device index" << device >> ", visible device count is" << count;
    y = create_output(nullptr, x->dtype());
    y->set_flag(VarFlags::_is_scalar, x->flag(VarFlags::_is_scalar));
    y->set_flag(VarFlags::_is_constant, x->flag(VarFlags::_is_constant));
    // `_is_scalar` is carried for dtype promotion -- `x.cuda(1) * 2` must keep
    // promoting like `x * 2`. It must NOT also make the result a *movable*
    // pending scalar: `Op::propagate_device` retargets one of those, and the
    // pending subgraph behind it, onto whatever device the other operand is
    // on, which silently undoes the copy the caller just asked for. Measured
    // before this line existed, with 8 visible devices:
    //
    //     a = jt.ones(3).cuda(1); b = jt.ones(3).cuda(2)   # neither synced
    //     (a + b).sync()      -> ran on cuda:1, and b.device read "cuda:1"
    //
    // i.e. an explicit `.cuda(2)` became cuda:1 with no error, while the same
    // expression with the operands synced raises. `.cpu()` lost the same way:
    // `jt.ones(3).cpu() + jt.ones(3).cuda(2)` put everything on cuda:0.
    // `_placement_published` is exactly "this Var's device is a published
    // fact", and it is what `is_pending_scalar` already tests. The accepted
    // edge of docs/notes/device-placement.md section 3 -- an unsynced
    // `jt.ones(n)` following its operand -- is untouched: that Var has no
    // device_copy behind it and so never reaches this constructor.
    y->set_flag(VarFlags::_placement_published);
    // The host copy is placed in host memory directly. The executor used to
    // allocate every output on the op's device and this one then threw that
    // block away after the D2H transfer, so `x.cpu()` transiently held twice
    // the tensor on the device and raised `cudaMalloc failed` for anything
    // over half the card -- failing precisely when freeing device memory is
    // the point. `run()` keeps its fallback for the swap path.
    if (device < 0)
        y->set_flag(VarFlags::_host_resident);
    if (x->placement.explicit_backend || y->placement.explicit_backend) {
        y->placement = TensorPlacement({device < 0 ? BackendId::Cpu : accelerator_backend_id(),
                                       device < 0 ? 0 : device});
        y->device_id = device;
    } else {
        y->device_id = device < 0 ? x->device_id : device;
    }
    if (x->name.ptr)
        y->name = x->name;
}

VarPtr DeviceCopyOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // The gradient of a move is a move back.
    return make_device_copy(dout, x->placement.explicit_backend &&
        x->placement.device.backend == BackendId::Cpu ? -1 : x->device_id);
}

void DeviceCopyOp::infer_shape() {
    y->set_shape(x->shape);
    y->device_id = y->placement.explicit_backend ? device : (device < 0 ? x->device_id : device);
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
    TensorPlacement target;
    for (auto* slot : inputs) {
        auto* value = *slot;
        if (!value || !value->placement.explicit_backend) continue;
        if (!value->flag(VarFlags::_placement_published) && !value->is_finished()
                && (value->flag(VarFlags::_is_scalar)
                    || value->flag(VarFlags::_is_constant))) continue;
        if (value->placement.device.backend == BackendId::Cpu && value->shape.size() == 0) continue;
        USER_CHECK(!target.explicit_backend || target == value->placement)
            << "Expected all tensor inputs on the same backend and device";
        target = value->placement;
    }
    if (!target.explicit_backend || target.device.backend == BackendId::Cpu) return;
    for (auto* slot : inputs) {
        auto* value = *slot;
        if (!value || !value->placement.explicit_backend || value->shape.size() != 0
                || value->placement.device.backend != BackendId::Cpu) continue;
        // Replace the constructor argument before typed members, broadcasting
        // subgraphs and Node edges are created. The source Var never moves.
        owners.emplace_back(device_copy(value, target.device.index));
        *slot = owners.back().ptr;
    }
}

} // jittor
