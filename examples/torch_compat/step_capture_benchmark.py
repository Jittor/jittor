"""Jittor-internal eager vs torch.compile(mode='reduce-overhead') parity & steady-state benchmark.

Compares Jittor eager (auto_graph_replay=0) against Jittor StepCapture on the same
model (not a Jittor-vs-PyTorch benchmark). Separates cold compile/warmup from
steady-state median latency, flushes the cache pool before resetting CUDA peak
stats, rotates inputs across a 4-batch pool, and checks numerical parity in a
dedicated untimed pass outside the measurement loop. Import-side-effect-free.
"""

from __future__ import print_function

import argparse
import statistics
import time


def _build_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = _build_args(argv)
    if args.iters < 1 or args.warmup < 1:
        raise SystemExit("--iters and --warmup must be >= 1")

    import numpy as np
    import jittor as jt
    from jittor.compat.shim import activate

    if args.device == "cuda":
        if not jt.has_cuda:
            raise SystemExit("CUDA requested (--device cuda) but jt.has_cuda is False")
        jt.flags.use_cuda = 1
    else:
        jt.flags.use_cuda = 0

    activate()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    class FeedForwardBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.w1 = nn.Linear(dim, dim * 4)
            self.w2 = nn.Linear(dim * 4, dim)

        def forward(self, x):
            return x + self.w2(F.gelu(self.w1(self.norm(x))))

    model = nn.Sequential(*[FeedForwardBlock(args.dim) for _ in range(args.layers)])
    model.eval()
    if args.device == "cuda":
        model = model.cuda()

    pool = []
    for _ in range(4):
        arr = rng.normal(0.0, 1.0, size=(args.batch_size, args.seq_len, args.dim)).astype(np.float32)
        t = torch.from_numpy(arr)
        if args.device == "cuda":
            t = t.cuda()
        pool.append(t)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
        else:
            jt.sync_all()

    def measure(label, fn, use_mark_step=False, disable_auto_replay=False):
        sync()
        if args.device == "cuda":
            jt.gc()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        flag_ctx = (
            jt.flag_scope(auto_graph_replay=0)
            if disable_auto_replay
            else jt.flag_scope()
        )
        t_warm = time.perf_counter()
        with flag_ctx, torch.no_grad():
            for i in range(args.warmup):
                if use_mark_step:
                    torch.compiler.cudagraph_mark_step_begin()
                _ = fn(pool[i % len(pool)])
            sync()
        warmup_ms = (time.perf_counter() - t_warm) * 1000.0

        samples = []
        with flag_ctx, torch.no_grad():
            for i in range(args.iters):
                t0 = time.perf_counter()
                if use_mark_step:
                    torch.compiler.cudagraph_mark_step_begin()
                _ = fn(pool[i % len(pool)])
                sync()
                samples.append((time.perf_counter() - t0) * 1000.0)

        med = statistics.median(samples)
        low = min(samples)
        vram = ""
        if args.device == "cuda":
            alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            res_mb = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
            vram = " | peak_alloc={:.1f} MiB peak_reserved={:.1f} MiB".format(alloc_mb, res_mb)
        print(
            "[{:18s}] warmup={:7.1f} ms | median={:6.3f} ms (min={:6.3f} ms){}".format(
                label, warmup_ms, med, low, vram
            )
        )
        return med

    print(
        "jittor-internal benchmark: jittor={} torch_api={} device={} shape=({},{},{}) layers={}".format(
            jt.__version__,
            getattr(torch, "__torch_version__", "unknown"),
            args.device,
            args.batch_size,
            args.seq_len,
            args.dim,
            args.layers,
        )
    )

    # Dedicated untimed reference pass outside the timing loop.
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        eager_ref = model(pool[0]).detach().cpu().numpy()

    eager_ms = measure(
        "eager (no replay)", model, use_mark_step=False, disable_auto_replay=True
    )

    if args.device == "cuda":
        # Wrapping a step function returns a StepCapture runner exposing `.stats`
        # and `.invalidate()`; wrapping an nn.Module directly returns an
        # OptimizedModule (matching PyTorch's attribute delegation).
        def infer_step(x):
            return model(x)

        compiled = torch.compile(infer_step, mode="reduce-overhead")
        comp_ms = measure("reduce-overhead", compiled, use_mark_step=True)
        # Dedicated untimed parity pass on pool[0] outside the timing loop.
        with torch.no_grad():
            torch.compiler.cudagraph_mark_step_begin()
            comp_out = compiled(pool[0]).detach().cpu().numpy()
        max_diff = float(np.max(np.abs(eager_ref - comp_out)))
        print(
            "parity max_abs_diff={:.3e} | jittor-internal speedup={:.2f}x | stats={}".format(
                max_diff, eager_ms / max(comp_ms, 1e-9), getattr(compiled, "stats", None)
            )
        )
        compiled.invalidate()
        del compiled
        jt.gc()
        if max_diff > 1e-4:
            raise SystemExit("eager vs compiled mismatch: max_abs_diff={}".format(max_diff))
    else:
        print("CPU run complete (pass --device cuda to benchmark CUDA Graph StepCapture).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
