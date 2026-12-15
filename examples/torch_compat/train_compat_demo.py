"""Minimal standalone Jittor 2.0 Torch-compat training example (CPU/CUDA, optional torch.compile).

Import-side-effect-free: all framework imports happen inside ``main()``.
"""

from __future__ import print_function

import argparse
import statistics
import time


def _build_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Wrap the training step with torch.compile(mode='reduce-overhead') on CUDA.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _build_args(argv)
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")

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

    use_compile = bool(args.compile and args.device == "cuda")
    print(
        "jittor={} torch_api={} device={} compile={}".format(
            jt.__version__,
            getattr(torch, "__torch_version__", "unknown"),
            args.device,
            use_compile,
        )
    )
    if args.compile and not use_compile:
        print("note: --compile CUDA graph capture is only active on --device cuda; running eager on CPU.")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    class ResidualMLP(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.in_proj = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)
            self.head = nn.Linear(dim, 1)

        def forward(self, x):
            h = self.in_proj(x)
            h = h + self.fc2(F.gelu(self.fc1(self.norm(h))))
            return self.head(h)

    model = ResidualMLP(args.hidden)
    if args.device == "cuda":
        model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Rotate across 4 deterministic batches so captured graphs see fresh inputs.
    w_true = rng.normal(0.0, 1.0 / (args.hidden ** 0.5), size=(args.hidden, 1)).astype(np.float32)
    pool = []
    for _ in range(4):
        x_np = rng.normal(0.0, 1.0, size=(args.batch_size, args.hidden)).astype(np.float32)
        y_np = (np.tanh(x_np @ w_true) + 0.25 * (x_np @ w_true)).astype(np.float32)
        xt = torch.from_numpy(x_np)
        yt = torch.from_numpy(y_np)
        if args.device == "cuda":
            xt = xt.cuda()
            yt = yt.cuda()
        pool.append((xt, yt))

    def train_step(xb, yb):
        optimizer.zero_grad()
        pred = model(xb)
        loss = F.mse_loss(pred, yb)
        loss.backward()
        optimizer.step()
        return loss.detach()

    runner = train_step
    compiled_runner = None
    if use_compile:
        compiled_runner = torch.compile(train_step, mode="reduce-overhead")
        runner = compiled_runner

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
        else:
            jt.sync_all()

    def run_one(idx):
        xb, yb = pool[idx % len(pool)]
        if compiled_runner is not None:
            torch.compiler.cudagraph_mark_step_begin()
        return runner(xb, yb)

    # Cold compile + warmup (excluded from steady-state timing; respects --warmup 0)
    t_warm0 = time.perf_counter()
    first_loss = None
    for i in range(args.warmup):
        lv = run_one(i)
        if first_loss is None:
            first_loss = float(lv.item())
    if args.warmup > 0:
        sync()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    step_times_ms = []
    last_loss = first_loss
    for i in range(args.steps):
        t0 = time.perf_counter()
        lv = run_one(i + args.warmup)
        sync()
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if first_loss is None:
            first_loss = float(lv.item())
        if i == args.steps - 1:
            last_loss = float(lv.item())

    med_ms = statistics.median(step_times_ms)
    print(
        "loss: {:.6f} -> {:.6f} | warmup={:.1f} ms | steady median={:.3f} ms/step".format(
            first_loss, last_loss, warmup_ms, med_ms
        )
    )
    if compiled_runner is not None:
        print("compile stats:", getattr(compiled_runner, "stats", None))
        compiled_runner.invalidate()
        jt.gc()

    if not np.isfinite(last_loss) or last_loss >= first_loss:
        raise SystemExit(
            "expected loss to decrease cleanly: first={} last={}".format(first_loss, last_loss)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
