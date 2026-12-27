"""Single-owner structure gate for unified CUDA operators and frontend dispatch."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]


def test_core_composite_ops_contain_no_cuda_fast_ops():
    composite = ROOT / "src/ops/composite"
    leaked = sorted(p.name for p in composite.glob("fast_*_op.*"))
    assert leaked == [], (
        "CUDA-specific fast_*_op sources must live under backends/cuda/ops/, "
        f"found in src/ops/composite/: {leaked}"
    )


def test_frontends_do_not_reference_cuda_fast_ops_directly():
    forbidden = re.compile(r"\b(?:cuda_fast_ops|cuda_fast_fp)\b|ops\.fast_|['\"]fast_[a-z0-9_]+['\"]")
    roots = (
        ROOT / "python/jittor/_core",
        ROOT / "python/jittor/linalg",
        ROOT / "python/jittor/nn",
        ROOT / "python/jittor/ops",
        ROOT / "compat/torch",
    )
    violations = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for idx, line in enumerate(text.splitlines(), 1):
                if forbidden.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{idx}: {line.strip()}")
    assert violations == [], (
        "Frontends must dispatch via backend_op(...) instead of naming CUDA fast_* ops:\n"
        + "\n".join(violations)
    )


def test_every_cuda_forward_op_is_registered_once_in_backend_dispatcher():
    ops_root = ROOT / "backends/cuda/ops"
    forward_ops = sorted(
        p.stem[:-3]
        for p in ops_root.rglob("fast_*_op.cc")
        if not p.name.endswith("_bwd_op.cc")
    )
    assert len(forward_ops) >= 38, f"unexpected forward op count: {len(forward_ops)}"

    dispatch_files = [ops_root / "cuda_ops_dispatch.cc", *sorted(ops_root.glob("*/*_dispatch.cc"))]
    reg_re = re.compile(
        r'RegisterBackendOp\s+\w+\s*\(\s*BackendId::Cuda\s*,\s*BackendOpSlot::(\w+)\s*,\s*(\w+)\s*,\s*"(fast_[a-z0-9_]+)"'
    )
    entries = []
    by_domain = {}
    for dispatch_path in dispatch_files:
        if not dispatch_path.is_file():
            continue
        found = reg_re.findall(dispatch_path.read_text(encoding="utf-8"))
        entries.extend(found)
        if dispatch_path.parent != ops_root:
            domain = dispatch_path.parent.name
            assert dispatch_path.name == f"{domain}_dispatch.cc", (
                f"expected unique basename {domain}_dispatch.cc, got {dispatch_path.name}"
            )
            by_domain[domain] = sorted(impl for _, _, impl in found)

    slots = [slot for slot, _, _ in entries]
    handlers = [handler for _, handler, _ in entries]
    registered = [impl for _, _, impl in entries]

    assert len(slots) == len(set(slots)), "duplicate CUDA BackendOpSlot registration"
    assert len(handlers) == len(set(handlers)), "duplicate CUDA dispatcher handler registration"
    assert len(registered) == len(set(registered)), "duplicate CUDA dispatcher impl registration"
    assert sorted(registered) == forward_ops, (
        f"mismatch between backends/cuda/ops/ and CUDA dispatch files: "
        f"missing={sorted(set(forward_ops) - set(registered))}, "
        f"extra={sorted(set(registered) - set(forward_ops))}"
    )

    # Verify each slot name corresponds consistently to its handler and impl name.
    for slot, handler, impl in entries:
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", slot).lower()
        assert impl == f"fast_{snake}", f"slot/impl mismatch: BackendOpSlot::{slot} -> {impl}"
        assert handler == f"cuda_dispatch_{snake}", f"slot/handler mismatch: BackendOpSlot::{slot} -> {handler}"

    expected_by_domain = {}
    for p in ops_root.rglob("fast_*_op.cc"):
        if not p.name.endswith("_bwd_op.cc"):
            expected_by_domain.setdefault(p.parent.name, []).append(p.stem[:-3])
    expected_by_domain = {k: sorted(v) for k, v in expected_by_domain.items()}
    assert by_domain == expected_by_domain, (
        f"domain *_dispatch.cc ownership mismatch: got={by_domain}, expected={expected_by_domain}"
    )


def test_cuda_python_kernels_do_not_call_core_ops_fast_directly():
    forbidden = re.compile(
        r"getattr\s*\(\s*jt\.core\.ops\s*,\s*['\"]fast_[a-z0-9_]+['\"]"
        r"|\bjt\.core\.ops\.fast_[a-z0-9_]+"
    )
    kernels_root = ROOT / "backends/cuda/kernels"
    violations = []
    for path in sorted(kernels_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            if forbidden.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{idx}: {line.strip()}")
    assert violations == [], (
        "backends/cuda/kernels/ must dispatch precompiled ops via backend_op(...):\n"
        + "\n".join(violations)
    )


def test_cuda_grad_norm_has_one_order_aware_binding():
    """The ACL translation unit must not carry an obsolete CUDA overload."""
    bindings = ROOT / "src/bindings/pyjt"
    definition = re.compile(r"\bPyObject\s*\*\s*try_cuda_eager_clip_grad_norm\s*\(([^)]*)\)\s*\{")
    signatures = [
        args for path in bindings.rglob("*.cc")
        for args in definition.findall(path.read_text(encoding="utf-8"))
    ]
    assert len(signatures) == 1
    assert re.search(r",\s*double\s+order\s*$", signatures[0])
