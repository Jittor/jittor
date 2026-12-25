"""Keyword aliases for Torch operations backed by native positional inputs."""


def normalize_input(operation, args, kwargs):
    """Normalize a call's private keyword dictionary before native dispatch."""
    if operation == "unsqueeze" and "axis" in kwargs:
        if "dim" in kwargs or len(args) > 1:
            raise TypeError("unsqueeze received dim more than once")
        kwargs["dim"] = kwargs.pop("axis")
    if "input" in kwargs:
        if args or "x" in kwargs:
            raise TypeError("%s received input more than once" % operation)
        return (kwargs.pop("input"),)
    return args
