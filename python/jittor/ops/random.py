"""Random tensor operations."""

import numpy as np
import time
from jittor_core import Var
from .._core.dtypes import dtype_name as _dtype_name

def bernoulli(input, generator=None):
    import jittor as jt
    return (input > jt.random(input.shape, input.dtype, generator=generator)).cast(input.dtype)


def _philox_shape(shape):
    if isinstance(shape, int):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _philox_u64(value):
    return int(value) & 0xFFFFFFFFFFFFFFFF


def philox_rand(shape, seed=0, offset=0, dtype="float32"):
    """Stateless Philox4x32-10 uniform random tensor in [0, 1).

    ``seed`` and ``offset`` are runtime arguments omitted from the JIT key so
    varying them never triggers recompilation.
    """
    import jittor as jt
    return jt.ops.philox(
        _philox_shape(shape),
        _philox_u64(seed),
        _philox_u64(offset),
        0,
        _dtype_name(dtype),
        0.5,
    )


def philox_randn(shape, seed=0, offset=0, dtype="float32"):
    """Stateless Philox4x32-10 standard normal N(0, 1) tensor via Box-Muller."""
    import jittor as jt
    return jt.ops.philox(
        _philox_shape(shape),
        _philox_u64(seed),
        _philox_u64(offset),
        1,
        _dtype_name(dtype),
        0.5,
    )


def philox_bernoulli(shape, p=0.5, seed=0, offset=0, dtype="float32"):
    """Stateless Philox4x32-10 Bernoulli(p) tensor (1 with probability ``p``)."""
    import jittor as jt
    return jt.ops.philox(
        _philox_shape(shape),
        _philox_u64(seed),
        _philox_u64(offset),
        2,
        _dtype_name(dtype),
        float(p),
    )


def philox_dropout(x, p=0.5, seed=0, offset=0, training=True):
    """Fused stateless dropout backed by Philox4x32-10.

    Drops elements with probability ``p`` and scales surviving elements by
    ``1 / (1 - p)`` in a single fusible elementwise graph with zero global-memory
    RNG roundtrip and full differentiability w.r.t. ``x``.
    """
    p_val = float(p)
    if p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p_val}")
    if not training or p_val == 0.0:
        return x
    import jittor as jt
    from .._core.var import device_scope_like
    dtype = _dtype_name(x.dtype)
    with device_scope_like(x):
        if p_val == 1.0:
            zero = jt.array(0.0, dtype=dtype).stop_grad()
            return x * zero
        keep_p = 1.0 - p_val
        mask = philox_bernoulli(x.shape, p=keep_p, seed=seed, offset=offset, dtype="bool")
        scale = jt.array(1.0 / keep_p, dtype=dtype).stop_grad()
        zero = jt.array(0.0, dtype=dtype).stop_grad()
        return jt.ternary(mask, x * scale, zero)


_JT_MOD = None


def arange(start=0, end=None, step=1,dtype=None):
    global _JT_MOD
    jt = _JT_MOD
    if jt is None:
        import jittor as jt
        _JT_MOD = jt
    if end is None and step == 1 and type(start) is int and start >= 0 and dtype == "int64":
        return jt.index((start,), 0, dtype="int64")
    if isinstance(start, Var): start = start.item()
    if isinstance(end, Var): end = end.item()
    if isinstance(step, Var): step = step.item()
    if end is None:
        end,start = start,0
    l = round((end-start)//step)+1
    last = (l-1)*step+start
    if (step > 0 and last >= end) or (step < 0 and last <= end):
        l-=1
    # Integer ranges can be born in their requested dtype. A temporary int32
    # index plus casts adds nodes and frontend calls to every position range.
    # Floating bounds retain their existing intermediate arithmetic below.
    direct_integer_index = (dtype is not None and _dtype_name(dtype) == "int64"
                            and all(type(value) is int for value in (start, end, step)))
    x = jt.index((l,), 0, dtype="int64" if direct_integer_index else "int32")
    # A float bound or step makes a floating range (torch and numpy both): do
    # the arithmetic in floating point before any requested cast. `index` is
    # int32, and with only `end` fractional -- `arange(1.5)` -- the integer
    # product made an int32 range; a fractional step that reached the integer
    # path through a frontend's scalar conversion collapsed to zero.
    if dtype is not None and _dtype_name(dtype) == "float64":
        # A Python scalar operand is folded as a float32 constant; keep
        # start and step in double for a double range, as torch does.
        x = x.float64()
        if step != 1:
            step = jt.array(float(step), dtype="float64")
        if start != 0:
            start = jt.array(float(start), dtype="float64")
    elif (dtype is not None and _dtype_name(dtype) in ("float16", "bfloat16", "float32")) or any(
            isinstance(value, (float, np.floating)) for value in (start, end, step)):
        x = x.float32()
        step = float(step)
        start = float(start)
    elif dtype is not None and _dtype_name(dtype) == "int64":
        # Cast before integer arithmetic. Casting after an int32 add wraps
        # large starts or steps before the requested int64 result exists.
        if not direct_integer_index:
            x = x.int64()
        if step != 1:
            step = jt.array(step, dtype="int64")
        if start != 0:
            start = jt.array(start, dtype="int64")
    # The index already is the zero-based unit range. Avoid constructing
    # scalar tensors and arithmetic nodes for those identity operations.
    if not isinstance(step, (int, float, np.number)) or step != 1:
        x = x*step
    if not isinstance(start, (int, float, np.number)) or start != 0:
        x = x+start
    if dtype is not None and not direct_integer_index:
        x= x.cast(dtype)
    return x


def linspace(start, end, steps):
    """``steps`` values evenly spaced from ``start`` to ``end``, endpoint included.

    The last value is ``end`` exactly, which is what numpy's and torch's
    ``linspace`` promise and what callers compare against. The arithmetic
    series alone does not give it: ``i * (end - start) / (steps - 1) + start``
    accumulates one rounding step on the final point, and on the CPU placement
    ``linspace(1, 0, 4)`` ended at ``-2.98e-08`` -- *below* ``end``.

    MiniMax-H3 builds its sigma schedule as
    ``linspace(1.0, 0.0, num_inference_steps)`` and validates that no sigma is
    negative, so every step count from 4 up died with ``sigma_next must be
    non-negative``. It only showed on the CPU placement because the CUDA path
    happened to round that point to exactly 0.
    """
    import jittor as jt
    if isinstance(steps, Var):
        steps = int(steps.item())
    if steps <= 0:
        if steps < 0:
            raise RuntimeError(f"number of steps must be non-negative, got {steps}")
        return jt.zeros((0,), dtype="float32")
    if steps > 1:
        indices = jt.index((steps,), 0)
        res = indices * float((end - start) / (steps - 1)) + start
        # Pin the endpoint in the same elementwise graph.
        res = jt.ternary(indices == steps - 1, jt.array(end, dtype=res.dtype), res)
    else:
        if isinstance(start, complex) or isinstance(end, complex):
            res = jt.array([start], dtype="complex64")
        else:
            res = jt.array([float(start)], dtype="float32")
    return res


def _logspace_bound(name, value):
    if isinstance(value, Var):
        if value.ndim != 0:
            raise RuntimeError(
                f"logspace only supports 0-dimensional start and end tensors, "
                f"but got {name} with {value.ndim} dimension(s)."
            )
        return value.item()
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise RuntimeError(
                f"logspace only supports 0-dimensional start and end tensors, "
                f"but got {name} with {value.ndim} dimension(s)."
            )
        return value.item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _checked_int_logspace_value(value, dtype_name):
    info = np.iinfo(np.dtype(dtype_name))
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value < info.min or value > info.max:
            raise RuntimeError(
                f"value cannot be converted to type {dtype_name} without overflow"
            )
        return int(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv < info.min or iv > info.max:
            raise RuntimeError(
                f"value cannot be converted to type {dtype_name} without overflow"
            )
        return iv
    return int(value)


def logspace(start, end, steps, base=10.0, dtype="float32"):
    """Generate base**exponent on the active device, including both endpoints."""
    import operator
    import jittor as jt
    steps = operator.index(steps)
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    selected = _dtype_name(dtype)
    if selected == "bool" or selected.startswith("complex"):
        raise NotImplementedError(f"logspace is not implemented for {selected}")
    start = _logspace_bound("start", start)
    end = _logspace_bound("end", end)
    if isinstance(base, Var):
        if base.ndim != 0:
            raise TypeError("logspace(): base must be a scalar")
        base = base.item()
    elif isinstance(base, np.ndarray):
        if base.ndim != 0:
            raise TypeError("logspace(): base must be a scalar")
        base = base.item()
    elif isinstance(base, np.generic):
        base = base.item()
    if steps == 0:
        return jt.empty((0,), dtype=selected)
    if selected.startswith(("int", "uint")):
        if steps == 1:
            try:
                val = float(base) ** float(start)
            except OverflowError as exc:
                raise RuntimeError(
                    f"value cannot be converted to type {selected} without overflow"
                ) from exc
            if isinstance(val, complex):
                raise RuntimeError(
                    f"value cannot be converted to type {selected} without overflow"
                )
            _checked_int_logspace_value(val, selected)
        else:
            start = _checked_int_logspace_value(start, selected)
            end = _checked_int_logspace_value(end, selected)
    compute = "float32" if selected in ("float16", "bfloat16", "float32") else "float64"
    first = jt.array(start, dtype=compute)
    last = jt.array(end, dtype=compute)
    radix = jt.array(base, dtype=compute)
    if steps == 1:
        exponents = first.reshape((1,))
    else:
        index = jt.index((steps,), 0)
        delta = (last - first) / (steps - 1)
        exponents = jt.where(index < steps // 2,
                             first + index.cast(compute) * delta,
                             last - (steps - 1 - index).cast(compute) * delta)
    return jt.pow(radix, exponents).cast(selected)


def randperm(n, dtype="int64", generator=None):
    ''' A random permutation of ``range(n)``, int64 like ``torch.randperm``.

    int64 because a permutation *is* an index: int32 stops naming an element at
    2**31, and Jittor promotes by byte width, so an int32 permutation kept any
    arithmetic done with it (a flat offset, say) in int32 too.
    '''
    import jittor as jt
    key = jt.random((n,), generator=generator)
    res = jt.argsort(key)
    # jt.argsort may return either the index Var directly or a
    # (index, value) tuple depending on the build; handle both.
    index = res[0] if isinstance(res, (tuple, list)) else res
    return index.cast(dtype)


def set_global_seed(seed, different_seed_for_mpi=True):
    ''' Sets the seeds of the random number generators of Python, numpy and jittor,
    simultaneously.

    This reaches outside jittor on purpose -- it reseeds Python's ``random``,
    numpy's global RNG and (when installed) cupy's. Call it deliberately; it is
    NOT called for you at import. Use :func:`jittor.set_seed` to seed jittor
    alone.

    .. note::
    Jittor also gurantees each worker of jittor.dataset.Dataset to hold a different seed,
    also gurantees each process hold a different seed which using mpi,
    which is (global_seed ^ (worker_id*1167)) ^ 1234 + jt.rank * 2591
    '''
    import jittor as jt
    if (different_seed_for_mpi):
        seed = seed + jt.rank * 2591
    import random
    random.seed(seed)
    jt.set_seed(seed)
    np.random.seed(seed)
    try:
        import cupy
    except ImportError:
        return
    try:
        cupy.random.seed(seed)
    except Exception as error:
        # Installed but unusable here, e.g. no CUDA device: the caller still
        # gets every other RNG seeded, and is told this one was not.
        import warnings
        warnings.warn(f"set_global_seed: cupy is installed but could not be "
                      f"seeded ({type(error).__name__}: {error}); its random "
                      f"numbers will not be reproducible.", stacklevel=2)


def _seed_jittor_at_import():
    """Give jittor's own RNG a per-process seed, and touch nothing else.

    This line used to call ``set_global_seed``, so merely importing jittor
    reseeded Python's ``random``, numpy's global RNG and cupy's::

        import numpy as np
        np.random.seed(0)          # the caller's reproducible stream
        import jittor              # ...silently thrown away here

    Nothing was printed and nothing failed; the caller's numpy stream just
    stopped being the one they asked for, and differed on every run because
    the seed jittor substituted came from the wall clock. It also runs at
    ``import jittor`` -- not at first use -- so a library that imports jittor
    somewhere down its own import chain reseeded its user's numpy too.

    jittor does need a per-process seed of its own; it has no business
    reseeding three libraries it does not own. Callers who want all four
    seeded together still say so, with ``jt.set_global_seed(...)``.
    """
    import jittor as jt
    jt.set_seed(int(time.time() * 1000000) % 100000007 + jt.rank * 2591)


def multinomial(weights: Var, num_samples: int, replacement: bool=False, generator=None) -> Var:
    ''' Returns a var where each row contains num_samples indices sampled from the multinomial probability distribution located in the corresponding row of input weights.

    :param weights: the input probability.
    :param num_samples: number of samples.
    :param replacement: whether to draw with replacement or not.


    Example::

        weights = jt.float32([0, 10, 3, 0])
        x = jt.multinomial(weights, 2)
        assert jt.all_equal(x, [1, 2]) or jt.all_equal(x, [2, 1])
        x = jt.multinomial(weights, 4, replacement=True)
        assert x.shape == (4, )

        weights = jt.float32([[0,0,2],[0,1,0], [0.5,0,0]])
        x = jt.multinomial(weights, 1)
        assert jt.all_equal(x, [[2],[1],[0]])

    '''
    import jittor as jt
    from .._core.var import device_scope_like
    with device_scope_like(weights):
        if replacement:
            cum_probs = jt.cumsum(weights)[..., None, :]
            cum_probs_l = cum_probs[..., :-1]
            cum_probs_r = cum_probs[..., 1:]
            shape = weights.shape[:-1] + (num_samples, 1)
            rand = jt.random(shape, generator=generator) * cum_probs[..., :1, -1:]
            one_hot = jt.logical_and(cum_probs_l < rand, rand <= cum_probs_r)
            index = one_hot.index(one_hot.ndim - 1) + 1
            return (one_hot * index).sum(-1)
        else:
            # A backend's own sampler for a single draw -- CANN's on ACL, which
            # keeps the device generator's stream as torch_npu does; None leaves
            # it to the A-Res sampler below.
            if num_samples == 1 and generator is None:
                from .._runtime.dispatch import try_dispatch
                drawn = try_dispatch("random.multinomial", weights, num_samples, replacement)
                if drawn is not None:
                    return drawn
            # A-Res algorithm
            # Pavlos S. Efraimidis and Paul G. Spirakis, 2006, Weighted random sampling with a reservoir
            if num_samples > weights.shape[-1]:
                raise ValueError("multinomial: num_samples larger than the input")
            # Gumbel-top-k (log-space A-Res): ranking log(w) - log(-log(U)) is
            # mathematically equivalent to U ** (1 / w) without underflowing small
            # positive weights (e.g. 1e-40 vs 1e-300 in float64) to ties.
            from .._core.dtypes import dtype_name as _dtype_name
            use_f64 = _dtype_name(weights.dtype) == "float64"
            u_dtype = "float64" if use_f64 else "float32"
            eps = 1e-12 if use_f64 else 1e-7
            u = jt.random(weights.shape, generator=generator, dtype=u_dtype).clamp(eps, 1.0 - eps)
            exp1 = -jt.log(u)
            pos = weights > 0
            w_cast = weights.cast(u_dtype)
            safe_w = jt.ternary(pos, w_cast, jt.ones_like(w_cast))
            log_w = jt.log(safe_w)
            rand = log_w - jt.log(exp1)
            finite_flag = (rand == rand).cast(rand.dtype)
            neg_inf = (finite_flag - finite_flag) - float("inf")
            rand = jt.ternary(pos, rand, neg_inf)
            _, indices = jt.topk(rand, num_samples)
            return indices


_CUDA_EAGER_HISTC = None
_HISTC_BOUND = False


def histc(input, bins, min=0., max=0.):
    ''' Return the histogram of the input N-d array.

    :param input: the input array.
    :param bins: number of bins.
    :param min: min of the range.
    :param max: max of the range.

    Example::

        inputs = jt.randn((40,40))
        joup = jt.histc(x, bins=10)

    '''
    global _JT_MOD, _CUDA_EAGER_HISTC, _HISTC_BOUND
    if not _HISTC_BOUND:
        if _JT_MOD is None:
            import jittor as jt
            _JT_MOD = jt
        _CUDA_EAGER_HISTC = getattr(_JT_MOD.core, "_cuda_eager_histc", None)
        _HISTC_BOUND = True
    jt = _JT_MOD
    if bins <= 0:
        raise RuntimeError(f"bins must be > 0, but got {bins}")
    min_f = float(min)
    max_f = float(max)
    if min_f == max_f:
        if input.numel() > 0:
            min_f = float(input.min().item())
            max_f = float(input.max().item())
        if min_f == max_f:
            min_f = min_f - 1.0
            max_f = max_f + 1.0
    if min_f >= max_f:
        raise ValueError("histc: min must be less than max")
    if _CUDA_EAGER_HISTC is not None:
        eager = _CUDA_EAGER_HISTC(input, int(bins), min_f, max_f)
        if eager is not None:
            return eager
    from .._runtime.dispatch import try_dispatch
    fast_histc = try_dispatch("tensor.histc", input, int(bins), min_f, max_f)
    if fast_histc is not None:
        return fast_histc
    from .._core.var import device_scope_like
    with device_scope_like(input):
        bin_length = (max_f - min_f) / bins
        histc = jt.floor((input[jt.logical_and(input >= min_f, input < max_f)] - min_f) / bin_length).int().reshape(-1)
        ones = histc.cast(input.dtype) * 0.0 + 1.0
        hist = ones.reindex_reduce("add", [bins,], ["@e0(i0)"], extras=[histc])
        hist[-1] += input[input == max_f].shape[0]
        return hist
