#include "runtime/dispatch_context.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "core/op.h"
#include "core/var.h"
#include "mem/allocator.h"

namespace jittor {
namespace {

bool pending_scalar(Var* value) {
    return !value->is_finished()
        && (value->flag(VarFlags::_is_scalar)
            || value->flag(VarFlags::_is_constant))
        && !value->flag(VarFlags::_placement_published);
}

static inline BackendId effective_implicit_backend(Var* value) {
    // Unplaced native Vars follow the runtime backend even when temporarily
    // staged on the host via migrate_to_cpu().
    if (value->flag(VarFlags::_host_resident))
        return BackendId::Cpu;
    return runtime_use_cuda() ? accelerator_backend_id() : BackendId::Cpu;
}

// Read-only counterpart of Op::propagate_device's bounded scalar retargeting.
bool can_retarget_pending(Var* value, int device, TensorPlacement placement = {}) {
    if (value->device_id == device
            && (!placement.explicit_backend || value->placement == placement)) return true;
    if (value->is_finished()) return false;
    vector<Var*> pending;
    vector<Node*> queue{value};
    for (size_t index = 0; index < queue.size(); ++index) {
        auto* node = queue[index];
        if (!node->is_var()) {
            if (node->op()->flag(OpFlags::_manual_device)) return false;
        } else {
            auto* var = node->var();
            if (var->flag(VarFlags::_placement_published)) {
                if (placement.explicit_backend) {
                    if (var->placement.explicit_backend) {
                        if (var->placement != placement) return false;
                    } else if (effective_implicit_backend(var) != placement.device.backend
                            || (device >= 0 && var->device_id >= 0 && var->device_id != device)) {
                        return false;
                    }
                } else {
                    if (var->placement.explicit_backend && var->placement.device.backend == BackendId::Cpu)
                        return false;
                    if (var->device_id != device) return false;
                }
                continue;
            }
            if (var->is_finished()) {
                if (placement.explicit_backend) {
                    if (var->placement.explicit_backend) {
                        if (var->placement != placement) return false;
                    } else if (effective_implicit_backend(var) != placement.device.backend
                            || (device >= 0 && var->device_id >= 0 && var->device_id != device)) {
                        return false;
                    }
                } else if (var->device_id != device) {
                    return false;
                }
                continue;
            }
            pending.push_back(var);
        }
        if (pending.size() > 32) return false;
        for (const auto& edge : node->_inputs) {
            bool duplicate = false;
            for (auto* queued : queue)
                if (queued == edge.node) { duplicate = true; break; }
            if (!duplicate) queue.push_back(edge.node);
        }
    }
    // Mirror Op::propagate_device: a shared pending constant that already has
    // another consumer outside this subgraph cannot be retargeted in place.
    for (Var* var : pending) {
        for (const auto& edge : var->_outputs) {
            bool in_subgraph = false;
            for (auto* queued : queue)
                if (queued == edge.node) { in_subgraph = true; break; }
            if (!in_subgraph) return false;
        }
    }
    return true;
}

template<class Inputs>
DispatchContext query_dispatch(const Inputs& inputs) {
    TensorPlacement target;
    for (auto* value : inputs) {
        USER_CHECK(value) << "dispatch_context requires non-null tensor inputs";
        if (!value->placement.explicit_backend || pending_scalar(value)) continue;
        if (value->placement.device.backend == BackendId::Cpu && value->shape.size() == 0) continue;
        // Name both placements: "different devices" is unactionable without
        // them, and the mixed case is reachable from compatibility layers that
        // place individual inputs explicitly.
        USER_CHECK(!target.explicit_backend || target == value->placement)
            << "Expected all tensor inputs on the same backend and device in dispatch_context"
            << ", first input backend=" << (int)target.device.backend
            << " index=" << target.device.index
            << " but another input has backend=" << (int)value->placement.device.backend
            << " index=" << value->placement.device.index
            << " shape=" << value->shape << " dtype=" << value->dtype();
        target = value->placement;
    }
    if (!target.explicit_backend)
        for (auto* value : inputs)
            if (value->placement.explicit_backend) { target = value->placement; break; }
    if (!target.explicit_backend) target = current_tensor_placement();
    if (target.explicit_backend) {
        int index = target.device.backend == BackendId::Cpu ? -1 : target.device.index;
        for (auto* value : inputs) {
            if (value->placement == target) continue;
            if (!value->placement.explicit_backend) {
                BackendId v_backend = effective_implicit_backend(value);
                if (v_backend != target.device.backend) {
                    if (target.device.backend != BackendId::Cpu && v_backend == BackendId::Cpu
                            && value->shape.size() == 0) continue;
                    USER_CHECK(pending_scalar(value) && can_retarget_pending(value, index, target))
                        << "Expected all tensor inputs on the same backend and device in dispatch_context";
                    continue;
                }
                if (index < 0 || value->device_id < 0 || value->device_id == index) continue;
                USER_CHECK(pending_scalar(value) && can_retarget_pending(value, index, target))
                    << "Expected all inputs to be on the same device, but found"
                    << index << "and" << value->device_id << "in dispatch_context";
                continue;
            }
            if (target.device.backend != BackendId::Cpu && value->placement.device.backend == BackendId::Cpu
                    && value->shape.size() == 0) continue; // constructor inserts a differentiable local copy
            USER_CHECK(pending_scalar(value) && can_retarget_pending(value, index, target))
                << "Expected all tensor inputs on the same backend and device in dispatch_context";
        }
        return {backend_ops(target.device.backend).name, index};
    }
    int device = -1;
    for (auto* value : inputs) {
        USER_CHECK(value) << "dispatch_context requires non-null tensor inputs";
        if (value->device_id < 0 || pending_scalar(value)) continue;
        if (device < 0) device = value->device_id;
        USER_CHECK(device == value->device_id)
            << "Expected all inputs to be on the same device, but found"
            << device << "and" << value->device_id << "in dispatch_context";
    }
    if (device < 0)
        for (auto* value : inputs)
            if (value->device_id >= 0) { device = value->device_id; break; }
    for (auto* value : inputs) {
        if (value->device_id < 0 || value->device_id == device) continue;
        USER_CHECK(pending_scalar(value) && can_retarget_pending(value, device))
            << "Expected all inputs to be on the same device, but found"
            << device << "and" << value->device_id << "in dispatch_context";
    }
    // Like Op::execution_backend for dual-source ops, runtime policy selects
    // the implementation even when an input is pending or staged on the host.
    if (!runtime_use_cuda()) return {backend_ops(BackendId::Cpu).name, -1};
    if (device < 0) {
        const int isolated_dev = thread_execution_device_override();
        device = isolated_dev >= 0 ? isolated_dev : runtime_device_state().current_device;
    }
    USER_CHECK(device >= 0)
        << "Accelerator dispatch requires an initialized current device";
    return {backend_ops(accelerator_backend_id()).name, device};
}

} // namespace

DispatchContext query_dispatch_context(const vector<Var*>& inputs) {
    return query_dispatch(inputs);
}

DispatchContext query_dispatch_context(Var* const* inputs, size_t count) {
    struct Inputs {
        Var* const* first;
        Var* const* last;
        auto begin() const { return first; }
        auto end() const { return last; }
    };
    return query_dispatch(Inputs{inputs, inputs + count});
}

} // namespace jittor
