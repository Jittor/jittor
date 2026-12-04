"""Execute the bounded inference compiler as an actual opcheck consumer."""
from .aot_inference import compile_operator


def check(op, args, kwargs, torch, *, dynamic, atol=None, rtol=None):
    from .opcheck import _copy_inputs, _test_faketensor
    # Build first: unsupported CPU/autograd/schema/effect cases fail before any
    # real kernel, and the captured graph contains no example Tensor values.
    compiled = compile_operator(op, args, kwargs, dynamic=dynamic)
    # AOT is a fake-metadata superset, even when it is the only selector.
    _test_faketensor(op, args, kwargs, torch)
    eager_args, eager_kwargs = _copy_inputs(args, kwargs, torch)
    graph_args, graph_kwargs = _copy_inputs(args, kwargs, torch)
    eager_output = op(*eager_args, **eager_kwargs)
    # Complete the eager reference as one lazy execution before running the
    # compiled artifact or reading individual mutated outputs for comparison.
    from .opcheck import _map
    import jittor as jt
    eager_tensors = []
    def collect(value):
        if isinstance(value, torch.Tensor):
            eager_tensors.append(value)
        return value
    _map((eager_output, eager_args, eager_kwargs), collect)
    jt.sync(eager_tensors, False, False)
    graph_output = compiled(*graph_args, **graph_kwargs)
    tolerances = {} if atol is None else {"atol": atol, "rtol": rtol}

    def compare(actual, expected):
        if isinstance(expected, torch.Tensor):
            if not isinstance(actual, torch.Tensor):
                raise AssertionError("AOT graph changed output Tensor type")
            if (tuple(actual.shape), tuple(actual.stride()), actual.dtype, str(actual.device)) != (
                    tuple(expected.shape), tuple(expected.stride()), expected.dtype, str(expected.device)):
                raise AssertionError("AOT graph metadata differs from eager")
            torch.testing.assert_close(actual, expected, **tolerances)
        elif isinstance(expected, (tuple, list)):
            if type(actual) is not type(expected) or len(actual) != len(expected):
                raise AssertionError("AOT graph changed output structure")
            for left, right in zip(actual, expected):
                compare(left, right)
        elif isinstance(expected, dict):
            if type(actual) is not dict or actual.keys() != expected.keys():
                raise AssertionError("AOT graph changed keyword structure")
            for key in expected:
                compare(actual[key], expected[key])
        elif type(actual) is not type(expected) or actual != expected:
            raise AssertionError("AOT graph changed a non-Tensor value")

    compare(graph_output, eager_output)
    # In particular, a void op cannot pass by comparing None to None. Observe
    # every actual argument after execution, including its declared mutations.
    compare(graph_args, eager_args)
    compare(graph_kwargs, eager_kwargs)
