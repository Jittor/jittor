"""Participation and graph-task queries for post-accumulate integrations.

The queries are available while post-accumulate hooks run. They report actual
native optional-gradient results for this backward, including disconnected
parameters, plus the torch-shaped graph-task id and per-node execution query
DeepSpeed's ZeRO hook accounting reads. The accumulator objects they answer
with are shim-side identities, not PyTorch worker graph nodes.
"""
from contextlib import contextmanager
import threading

_local = threading.local()
_next_graph_task_id = 0


@contextmanager
def _participation_scope(parameters, gradients):
    global _next_graph_task_id
    previous = getattr(_local, "participants", None)
    previous_task_id = getattr(_local, "graph_task_id", -1)
    _next_graph_task_id += 1
    _local.graph_task_id = _next_graph_task_id
    _local.participants = {id(parameter): parameter for parameter in parameters
                           if id(parameter) in gradients}
    try:
        yield
    finally:
        _local.participants = previous
        _local.graph_task_id = previous_task_id


def current_graph_task_id():
    """The active backward's id while post-accumulate hooks run, else ``-1``.

    torch's engine keeps an id for the whole graph task; the shim's matching
    window is the post-accumulate phase, which is where torch code (DeepSpeed's
    ZeRO hook accounting, checkpoint reentrancy probes) observes it.
    """
    return getattr(_local, "graph_task_id", -1)


def will_engine_execute_node(node):
    """Whether an autograd node participates in the active backward.

    DeepSpeed's ``count_used_parameters_in_backward`` passes the objects
    returned by ``torch.autograd.graph._get_grad_fn_or_grad_acc`` (leaf
    accumulators) and sums this query. Outside the post-accumulate phase no
    node is known to execute, so the answer is 0.
    """
    participants = getattr(_local, "participants", None)
    if participants is None:
        return 0
    variable = getattr(node, "variable", None)
    if variable is None:
        return 0
    return 1 if id(variable) in participants else 0


@contextmanager
def leaf_gradient_layout_scope(resolver):
    """Temporarily resolve changed leaf layouts for an owning integration.

    The resolver receives the leaf and the gradient computed for its original
    graph. It must return a matching gradient tensor or None to keep the
    ordinary Torch path. Scope is thread-local and restores correctly on error.
    """
    if not callable(resolver):
        raise TypeError("leaf gradient layout resolver must be callable")
    previous = getattr(_local, "leaf_gradient_layout_resolver", None)
    _local.leaf_gradient_layout_resolver = resolver
    try:
        yield
    finally:
        _local.leaf_gradient_layout_resolver = previous


@contextmanager
def partitioned_parameter_backward_scope(logical_shape, gradient_layout):
    """Preserve managed parameter holders in checkpoint hooks and backward.

    The integration supplies its own logical shape and gradient layout
    resolvers. The engine's forward hook materializes each managed parameter.
    """
    from jittor.autograd._checkpoint_capture import parameter_materialization_scope

    with parameter_materialization_scope(logical_shape), leaf_gradient_layout_scope(gradient_layout):
        yield


def _resolve_leaf_gradient_layout(parameter, gradient):
    resolver = getattr(_local, "leaf_gradient_layout_resolver", None)
    return None if resolver is None else resolver(parameter, gradient)


def participating_tensors(tensors):
    """Return distinct requested tensors receiving a gradient this backward.

    Only post-accumulate observers may query the result. Stale ``.grad`` values
    from earlier backward calls do not count, and the returned order follows
    the caller's iterable. Calls outside that phase raise ``RuntimeError``.
    """
    participants = getattr(_local, "participants", None)
    if participants is None:
        raise RuntimeError("participating_tensors requires a post-accumulate backward hook")
    found = set()
    result = []
    for tensor in tensors:
        key = id(tensor)
        if key in participants and participants[key] is tensor and key not in found:
            found.add(key)
            result.append(tensor)
    return tuple(result)
