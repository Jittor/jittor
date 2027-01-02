"""Regression tests for torch.nn.functional fast-path and non-fast-path __torch_function__ contracts."""

import gc
import inspect
import re
import warnings
import weakref
import pytest
import torch
import torch.nn.functional as F


def _plain(shape=(2, 3), dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype)


def test_fast_functional_public_metadata_no_internal_tuple_leak():
    for name in ("relu", "silu", "softmax", "log_softmax", "layer_norm", "rms_norm", "dropout"):
        fn = getattr(F, name)
        assert fn.__name__ == name
        assert fn.__qualname__ == name
        assert fn.__module__ == "torch.nn.functional"
        assert getattr(fn, "__self__", None) is None
        assert "tuple" not in repr(fn)
        assert "jittor" not in repr(fn)
        assert bool(getattr(fn, "__doc__", None))

    for name in ("gelu", "linear"):
        fn = getattr(F, name)
        assert fn.__name__ == name
        assert fn.__qualname__ == name
        assert fn.__module__ == "torch._C._nn"
        assert "tuple" not in repr(fn)
        assert "jittor" not in repr(fn)
        self_obj = getattr(fn, "__self__", None)
        assert self_obj is None or type(self_obj).__name__ == "module"

    for name in ("conv1d", "conv2d"):
        fn = getattr(F, name)
        assert fn.__name__ == name
        assert fn.__module__ == "torch"
        assert fn.__qualname__ == f"_VariableFunctionsClass.{name}"
        assert "tuple" not in repr(fn)
        assert "jittor" not in repr(fn)

    assert F.relu_.__name__ == "relu_"
    assert bool(getattr(F.relu_, "__doc__", None))
    assert "tuple" not in repr(F.relu_)


def test_fast_functional_delegating_callback_normalization_and_types():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types, args, dict(kwargs or {})))
            return super().__torch_function__(func, types, args, kwargs)

    def sub(shape=(2, 3), dtype=torch.float32):
        return _plain(shape, dtype).as_subclass(Rec)

    w = _plain((4,))
    b = _plain((4,))
    x = _plain((2, 3))
    wlin = _plain((4, 3))
    wconv1 = _plain((3, 2, 3))
    wconv2 = _plain((3, 2, 3, 3))

    cases = [
        ("relu", lambda: F.relu(sub()), (Rec,), 1, {"inplace": False}),
        ("relu", lambda: F.relu(input=sub()), (Rec,), 1, {"inplace": False}),
        ("relu", lambda: F.relu(sub(), True), (Rec,), 1, {"inplace": True}),
        ("silu", lambda: F.silu(sub()), (Rec,), 1, {"inplace": False}),
        ("silu", lambda: F.silu(sub(), True), (Rec,), 1, {"inplace": True}),
        ("gelu", lambda: F.gelu(sub()), (Rec,), 1, {}),
        ("gelu", lambda: F.gelu(sub(), approximate="tanh"), (Rec,), 1, {"approximate": "tanh"}),
        ("softmax", lambda: F.softmax(sub(), dim=1), (Rec,), 1, {"dim": 1, "_stacklevel": 3, "dtype": None}),
        ("softmax", lambda: F.softmax(sub(), 1), (Rec,), 1, {"dim": 1, "_stacklevel": 3, "dtype": None}),
        ("softmax", lambda: F.softmax(sub(), dim=1, dtype=torch.float32), (Rec,), 1,
         {"dim": 1, "_stacklevel": 3, "dtype": torch.float32}),
        ("log_softmax", lambda: F.log_softmax(sub(), dim=1), (Rec,), 1,
         {"dim": 1, "_stacklevel": 3, "dtype": None}),
        ("log_softmax", lambda: F.log_softmax(sub(), 1), (Rec,), 1,
         {"dim": 1, "_stacklevel": 3, "dtype": None}),
        ("layer_norm", lambda: F.layer_norm(sub((2, 4)), (4,)), (Rec,), 2,
         {"weight": None, "bias": None, "eps": 1e-5}),
        ("layer_norm", lambda: F.layer_norm(sub((2, 4)), (4,), weight=w, bias=b), (Rec, torch.Tensor), 2,
         {"weight": w, "bias": b, "eps": 1e-5}),
        ("layer_norm", lambda: F.layer_norm(sub((2, 4)), (4,), w, b, 1e-5), (Rec, torch.Tensor), 2,
         {"weight": w, "bias": b, "eps": 1e-5}),
        ("rms_norm", lambda: F.rms_norm(sub((2, 4)), (4,)), (Rec,), 2, {"weight": None, "eps": None}),
        ("rms_norm", lambda: F.rms_norm(sub((2, 4)), (4,), w), (Rec, torch.Tensor), 2,
         {"weight": w, "eps": None}),
        ("rms_norm", lambda: F.rms_norm(sub((2, 4)), (4,), w, 1e-5), (Rec, torch.Tensor), 2,
         {"weight": w, "eps": 1e-5}),
        ("dropout", lambda: F.dropout(sub()), (Rec,), 1, {"p": 0.5, "training": True, "inplace": False}),
        ("dropout", lambda: F.dropout(sub(), 0.25, False, True), (Rec,), 1,
         {"p": 0.25, "training": False, "inplace": True}),
        ("linear", lambda: F.linear(sub(), wlin), (Rec,), 2, {}),
        ("linear", lambda: F.linear(x, _plain((4, 3)).as_subclass(Rec)), (Rec,), 2, {}),
        ("conv1d", lambda: F.conv1d(sub((1, 2, 5)), wconv1), (Rec,), 2, {}),
        ("conv2d", lambda: F.conv2d(sub((1, 2, 5, 5)), wconv2), (Rec,), 2, {}),
    ]

    for fn_name, call, exp_types, exp_nargs, exp_kwargs in cases:
        events.clear()
        out = call()
        ev = list(events)
        assert type(out) is Rec, f"{fn_name}: expected Rec, got {type(out).__name__}"
        assert len(ev) == 1, f"{fn_name}: expected 1 event, got {len(ev)}: {ev}"
        assert ev[0][0] is getattr(F, fn_name), f"{fn_name}: func mismatch {ev[0][0]!r}"
        assert ev[0][1] == exp_types, f"{fn_name}: types {ev[0][1]} != {exp_types}"
        assert len(ev[0][2]) == exp_nargs, f"{fn_name}: args len {len(ev[0][2])} != {exp_nargs}"
        assert set(ev[0][3].keys()) == set(exp_kwargs.keys()), f"{fn_name}: kwargs {ev[0][3]} != {exp_kwargs}"
        for k, v in exp_kwargs.items():
            actual = ev[0][3][k]
            if isinstance(v, torch.Tensor):
                assert actual is v
            else:
                assert actual == v, f"{fn_name}[{k}]: {actual!r} != {v!r}"


def test_fast_functional_not_implemented_error_uses_public_name():
    class Reject(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    rej = _plain((2, 3)).as_subclass(Reject)
    for call, expected_substr in [
        (lambda: F.relu(rej), "torch.nn.functional.relu"),
        (lambda: F.softmax(rej, dim=1), "torch.nn.functional.softmax"),
    ]:
        with pytest.raises(TypeError) as exc_info:
            call()
        msg = str(exc_info.value)
        assert expected_substr in msg, msg
        assert "tuple" not in msg, msg
        assert not re.search(r"0x[0-9a-fA-F]+", msg), msg

    with pytest.raises(TypeError) as exc_info:
        F.linear(rej, _plain((4, 3)))
    msg = str(exc_info.value)
    assert "tuple" not in msg and not re.search(r"0x[0-9a-fA-F]+", msg), msg


def _non_fast_functional_cases(sub):
    I64 = torch.int64
    return [
        # activations
        ("hardtanh", lambda: F.hardtanh(sub(), -1.0, 1.0), {"min_val": -1.0, "max_val": 1.0, "inplace": False}),
        ("relu6", lambda: F.relu6(sub()), {"inplace": False}),
        ("elu", lambda: F.elu(sub()), {"alpha": 1.0, "inplace": False}),
        ("selu", lambda: F.selu(sub()), {"inplace": False}),
        ("celu", lambda: F.celu(sub()), {"alpha": 1.0, "inplace": False}),
        ("leaky_relu", lambda: F.leaky_relu(sub()), {"negative_slope": 0.01, "inplace": False}),
        ("mish", lambda: F.mish(sub()), {"inplace": False}),
        ("hardswish", lambda: F.hardswish(sub()), {"inplace": False}),
        ("hardsigmoid", lambda: F.hardsigmoid(sub()), {"inplace": False}),
        ("softplus", lambda: F.softplus(sub()), {}),
        ("softsign", lambda: F.softsign(sub()), {}),
        ("softmin", lambda: F.softmin(sub(), dim=1), {"dim": 1, "_stacklevel": 3, "dtype": None}),
        ("glu", lambda: F.glu(sub((2, 6)), dim=1), {"dim": 1}),
        ("threshold", lambda: F.threshold(sub(), 0.5, 1.0), {"inplace": False}),
        ("tanhshrink", lambda: F.tanhshrink(sub()), {}),
        # losses
        ("cross_entropy", lambda: F.cross_entropy(sub((2, 3)), _plain((2,), I64)),
         {"weight": None, "size_average": None, "ignore_index": -100, "reduce": None,
          "reduction": "mean", "label_smoothing": 0.0}),
        ("nll_loss", lambda: F.nll_loss(sub((2, 3)), _plain((2,), I64)),
         {"weight": None, "size_average": None, "ignore_index": -100, "reduce": None, "reduction": "mean"}),
        ("mse_loss", lambda: F.mse_loss(sub(), _plain()),
         {"size_average": None, "reduce": None, "reduction": "mean", "weight": None}),
        ("l1_loss", lambda: F.l1_loss(sub(), _plain()),
         {"size_average": None, "reduce": None, "reduction": "mean"}),
        ("smooth_l1_loss", lambda: F.smooth_l1_loss(sub(), _plain()),
         {"size_average": None, "reduce": None, "reduction": "mean", "beta": 1.0}),
        ("huber_loss", lambda: F.huber_loss(sub(), _plain()),
         {"reduction": "mean", "delta": 1.0, "weight": None}),
        ("binary_cross_entropy", lambda: F.binary_cross_entropy(sub(), _plain()),
         {"weight": None, "size_average": None, "reduce": None, "reduction": "mean"}),
        ("binary_cross_entropy_with_logits", lambda: F.binary_cross_entropy_with_logits(sub(), _plain()),
         {"weight": None, "size_average": None, "reduce": None, "reduction": "mean", "pos_weight": None}),
        ("kl_div", lambda: F.kl_div(sub(), _plain()),
         {"size_average": None, "reduce": None, "reduction": "mean", "log_target": False}),
        ("cosine_embedding_loss", lambda: F.cosine_embedding_loss(sub(), _plain(), _plain((2,))),
         {"margin": 0, "size_average": None, "reduce": None, "reduction": "mean"}),
        ("margin_ranking_loss", lambda: F.margin_ranking_loss(sub(), _plain(), _plain((2, 3))),
         {"margin": 0, "size_average": None, "reduce": None, "reduction": "mean"}),
        ("triplet_margin_loss", lambda: F.triplet_margin_loss(sub(), _plain(), _plain()),
         {"margin": 1.0, "p": 2, "eps": 1e-6, "swap": False, "size_average": None,
          "reduce": None, "reduction": "mean"}),
        # norms / distances
        ("group_norm", lambda: F.group_norm(sub((2, 4, 2, 2)), 2),
         {"weight": None, "bias": None, "eps": 1e-5}),
        ("batch_norm", lambda: F.batch_norm(sub((2, 3, 2, 2)), _plain((3,)), _plain((3,)), training=False),
         {"weight": None, "bias": None, "training": False, "momentum": 0.1, "eps": 1e-5}),
        ("instance_norm", lambda: F.instance_norm(sub((2, 3, 2, 2))),
         {"running_mean": None, "running_var": None, "weight": None, "bias": None,
          "use_input_stats": True, "momentum": 0.1, "eps": 1e-5}),
        ("local_response_norm", lambda: F.local_response_norm(sub((1, 3, 2, 2)), 3),
         {"alpha": 1e-4, "beta": 0.75, "k": 1.0}),
        ("normalize", lambda: F.normalize(sub()), {"p": 2.0, "dim": 1, "eps": 1e-12, "out": None}),
        ("cosine_similarity", lambda: F.cosine_similarity(sub(), _plain()), {}),
        ("pairwise_distance", lambda: F.pairwise_distance(sub(), _plain()), {}),
        ("pdist", lambda: F.pdist(sub()), {}),
        # pooling / vision / shape / bilinear
        ("max_pool2d", lambda: F.max_pool2d(sub((1, 2, 4, 4)), 2),
         {"stride": None, "padding": 0, "dilation": 1, "ceil_mode": False, "return_indices": False}),
        ("avg_pool2d", lambda: F.avg_pool2d(sub((1, 2, 4, 4)), 2), {}),
        ("adaptive_avg_pool2d", lambda: F.adaptive_avg_pool2d(sub((1, 2, 4, 4)), (2, 2)), {}),
        ("adaptive_max_pool2d", lambda: F.adaptive_max_pool2d(sub((1, 2, 4, 4)), (2, 2)),
         {"return_indices": False}),
        ("max_unpool2d", lambda: F.max_unpool2d(sub((1, 2, 2, 2)), _plain((1, 2, 2, 2), I64), 2),
         {"stride": None, "padding": 0, "output_size": None}),
        ("interpolate", lambda: F.interpolate(sub((1, 2, 4, 4)), size=(8, 8), mode="bilinear", align_corners=False),
         {"size": (8, 8), "scale_factor": None, "mode": "bilinear", "align_corners": False,
          "recompute_scale_factor": None, "antialias": False}),
        ("grid_sample", lambda: F.grid_sample(sub((1, 2, 4, 4)), _plain((1, 2, 2, 2))),
         {"mode": "bilinear", "padding_mode": "zeros", "align_corners": None}),
        ("affine_grid", lambda: F.affine_grid(sub((1, 2, 3)), (1, 1, 4, 4)),
         {"align_corners": None}),
        ("pad", lambda: F.pad(sub(), (1, 1)), {"mode": "constant", "value": None}),
        ("fold", lambda: F.fold(sub((1, 4, 16)), (5, 5), (2, 2)), {"dilation": 1, "padding": 0, "stride": 1}),
        ("unfold", lambda: F.unfold(sub((1, 2, 5, 5)), (2, 2)), {"dilation": 1, "padding": 0, "stride": 1}),
        ("bilinear", lambda: F.bilinear(sub((2, 3)), _plain((2, 4)), _plain((5, 3, 4))), {}),
        # dropout
        ("dropout1d", lambda: F.dropout1d(sub((2, 3, 5))), {"p": 0.5, "training": True, "inplace": False}),
        ("dropout2d", lambda: F.dropout2d(sub((1, 2, 3, 3))), {"p": 0.5, "training": True, "inplace": False}),
        ("dropout3d", lambda: F.dropout3d(sub((1, 2, 3, 3, 3))), {"p": 0.5, "training": True, "inplace": False}),
        ("alpha_dropout", lambda: F.alpha_dropout(sub()), {"p": 0.5, "training": False, "inplace": False}),
    ]


def test_non_fast_functional_51_ops_single_public_event_and_subclass_preservation():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types, args, dict(kwargs or {})))
            return super().__torch_function__(func, types, args, kwargs)

    def sub(shape=(2, 3), dtype=torch.float32):
        return _plain(shape, dtype).as_subclass(Rec)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn_name, call, exp_kwargs in _non_fast_functional_cases(sub):
            events.clear()
            out = call()
            ev = list(events)
            assert type(out) is Rec, f"F.{fn_name} lost subclass: got {type(out).__name__}"
            assert len(ev) == 1, f"F.{fn_name} fired {len(ev)} events: {[e[0] for e in ev[:4]]}"
            assert ev[0][0] is getattr(F, fn_name), f"F.{fn_name} dispatched {ev[0][0]!r}"
            assert ev[0][3] == exp_kwargs, f"F.{fn_name} kwargs {ev[0][3]!r} != {exp_kwargs!r}"


def test_non_fast_functional_custom_subclass_no_early_return_or_metadata_read():
    events = []

    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", None) == "__get__":
                raise AssertionError("metadata __get__ fired before public F.* dispatch")
            events.append(func)
            return "custom:" + getattr(func, "__name__", "?")

    def sub(shape=(2, 3), dtype=torch.float32):
        return _plain(shape, dtype).as_subclass(Custom)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn_name, call, _ in _non_fast_functional_cases(sub):
            events.clear()
            out = call()
            assert isinstance(out, str) and out.startswith("custom:"), f"F.{fn_name}: got {out!r}"
            assert len(events) == 1 and events[0] is getattr(F, fn_name), f"F.{fn_name}: {events}"


def test_fast_functional_inspect_signature_and_gc_cycle_collection():
    expected_params = {
        "relu": ("input", "inplace"),
        "silu": ("input", "inplace"),
        "dropout": ("input", "p", "training", "inplace"),
        "softmax": ("input", "dim", "_stacklevel", "dtype"),
        "log_softmax": ("input", "dim", "_stacklevel", "dtype"),
        "layer_norm": ("input", "normalized_shape", "weight", "bias", "eps"),
        "rms_norm": ("input", "normalized_shape", "weight", "eps"),
        "embedding": (
            "input", "weight", "padding_idx", "max_norm",
            "norm_type", "scale_grad_by_freq", "sparse",
        ),
    }
    for name, params in expected_params.items():
        sig = inspect.signature(getattr(F, name))
        assert tuple(sig.parameters.keys()) == params, f"F.{name}: {sig}"

    if hasattr(torch.Tensor, "_frontend_backend"):
        # Verify __signature__ attribute exists directly (Python 3.10 inspect.signature compat)
        assert isinstance(F.relu.__signature__, inspect.Signature)
        assert isinstance(F.dropout.__signature__, inspect.Signature)
        assert isinstance(F.linear.__signature__, inspect.Signature)

        # Verify PyjtFastFuncObject participates in GC and collects reference cycles
        jt = torch.Tensor._frontend_backend
        make_fn = getattr(jt.core, "_make_fast_functional_dispatch", None)
        assert make_fn is not None
        holder = []

        def _cyclic_fallback(*args, **kwargs):
            return holder[0]

        fast_obj = make_fn("relu", _cyclic_fallback, torch.Tensor, torch.nn.Parameter, [], None)
        holder.append(fast_obj)
        ref = weakref.ref(fast_obj)
        del fast_obj, holder, _cyclic_fallback
        gc.collect()
        assert ref() is None, "PyjtFastFuncObject reference cycle leaked after gc.collect()"


def test_non_fast_functional_preserves_custom_attributes():
    if hasattr(torch.Tensor, "_frontend_backend"):
        assert getattr(F.scaled_dot_product_attention, "_supports_causal_alignment", False) is True
        assert getattr(F.scaled_dot_product_attention, "_torch_tf_functional_wrapped", False) is True
