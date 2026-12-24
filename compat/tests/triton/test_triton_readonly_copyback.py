"""Guarded eager Triton launches must preserve every possible write."""
from contextlib import ExitStack
from unittest import mock

import numpy as np
import pytest

from _helpers import capability


@pytest.mark.parametrize("operation", [
    "tt.store %dst, %v",
    "%old = tt.atomic_rmw add, relaxed, gpu, %dst, %v",
    "%old = tt.atomic_cas acq_rel, gpu, %dst, %v, %v",
    "tt.descriptor_store %dst[%i], %v",
    "tt.experimental_descriptor_store %dst[%i], %v",
    "tt.descriptor_reduce add, %dst[%i], %v",
    "tt.descriptor_scatter %dst[%i], %v",
    "tt.descriptor_atomic_add %dst[%i], %v",
    "tt.experimental_descriptor_atomic_max %dst[%i], %v",
])
def test_written_slots(operation):
    from jittor.compat.triton import backend

    dst_type = "!tt.tensordesc<16xi32>" if "descriptor" in operation else "!tt.ptr<i32>"
    source = f"""tt.func public @k(%src: !tt.ptr<i32>, %i: i32, %dst: {dst_type}) {{
        %v = tt.load %src : !tt.ptr<i32>
        {operation}
        tt.return
    }}"""
    info = {"ttir": source}
    assert backend._written_param_indices(info, 3) == {2}
    assert backend._written_param_indices(info, 2) is None


@pytest.mark.parametrize("body", [
    "tt.call @callee(%x)",
    '"tt.call"(%x) : (!tt.ptr<i32>) -> ()',
    "%p = tt.int_to_ptr %i",
    "llvm.inline_asm",
    "scf.if %flag {\n} tt.store %x, %i : !tt.ptr<i32>",
    "scf.if %flag {\n} garbage",
    "scf.while (%p = %x) {\nscf.condition(%flag) %p\n} do {\n"
    "^bb0(%arg: !tt.ptr<i32>): tt.store %arg, %i\n}",
    "%v = tt.load %x : !tt.ptr<i32> %p = tt.addptr %x, %i : !tt.ptr<i32>, i32\n"
    "tt.store %p, %i : !tt.ptr<i32>",
    "%v = tt.load %x : !tt.ptr<i32> tt.opaque %dst",
    "tt.store %undef, %i",
    "tt.store %undef, %x",
    "%v = tt.atomic_rmw add, relaxed, gpu, %undef, %i",
    "tt.descriptor_store %undef[%i], %i",
    "tt.opaque %undef : !tt.ptr<i32>",
    "%v = tt.opaque %undef : !tt.ptr<i32>",
    "%v = tt.load %x tt.store %x, %v",
    "%v = tt.load %x %old = tt.atomic_rmw add, relaxed, gpu, %x, %v",
    "%v = tt.load %x tt.descriptor_atomic_add %dst[%i], %v",
    "%v = tt.load %x tt.experimental_descriptor_atomic_max %dst[%i], %v",
    "%v = tt.load %x tt.descriptor_reduce add, %dst[%i], %v",
    "%v = tt.load %x tt.descriptor_scatter %dst[%i], %v",
])
def test_unknown_writes(body):
    from jittor.compat.triton import backend

    source = ("tt.func public @k(%x: !tt.ptr<i32>, %dst: !tt.tensordesc<16xi32>, %i: i32) {\n"
              + body + "\n    tt.return\n}")
    assert backend._written_param_indices({"ttir": source}, 3) is None


@pytest.mark.parametrize("body", [
    "tt.store %x, %v\n}",                     # Missing terminator
    "tt.store %x, %v\ntt.return",             # Truncated function
    "scf.if %flag {\ntt.store %x, %v\ntt.return\n}",  # Unclosed region
])
def test_incomplete_body(body):
    from jittor.compat.triton import backend

    source = "tt.func public @k(%x: !tt.ptr<i32>) {\n" + body
    assert backend._analyze_ttir_written_params(source, 1) is None


def test_aliased_pointer_type():
    from jittor.compat.triton import backend

    source = """!p = !tt.ptr<i32>
    tt.func public @k(%x: !tt.ptr<i32>, %y: !p, %i: i32) {
        tt.store %y, %i : !p
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(source, 3) is None


def test_missing_ttir():
    from jittor.compat.triton import backend

    assert backend._written_param_indices({}, 1) is None


def test_pointer_selection_and_first_result_provenance():
    from jittor.compat.triton import backend

    # `%y#0` aliases `%y`, and an implicit first-result reference `%r` aliases `%r#0`.
    sel_hash0 = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %p = arith.select %flag, %y#0, %x : !tt.ptr<i32>
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(sel_hash0, 4) == frozenset((0, 1))

    sel_partial = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %p = arith.select %flag, %undef, %x : !tt.ptr<i32>
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(sel_partial, 4) is None

    if_multi_first = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %r:2 = scf.if %flag -> (!tt.ptr<i32>, i32) {
            scf.yield %x, %v : !tt.ptr<i32>, i32
        } else {
            scf.yield %y#0, %v : !tt.ptr<i32>, i32
        }
        tt.store %r, %v : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(if_multi_first, 4) == frozenset((0, 1))

    if_partial = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %flag: i1, %v: i32) {
        %r:2 = scf.if %flag -> (!tt.ptr<i32>, i32) {
            scf.yield %x, %v : !tt.ptr<i32>, i32
        } else {
            scf.yield %undef, %v : !tt.ptr<i32>, i32
        }
        tt.store %r, %v : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(if_partial, 4) is None

    for_partial = """tt.func public @k(%x: !tt.ptr<i32>, %c0: i32, %c1: i32, %c2: i32, %v: i32) {
        %p = scf.for %i = %c0 to %c2 step %c1 iter_args(%cur = %x) -> (!tt.ptr<i32>) {
            scf.yield %undef : !tt.ptr<i32>
        }
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(for_partial, 5) is None

    for_attr_yield = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %n: i32) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %end = arith.index_cast %n : i32 to index
        %r = scf.for %iv = %c0 to %end step %c1 iter_args(%p = %x) -> (!tt.ptr<i32>) {
            scf.yield {tag = 1 : i32} %y : !tt.ptr<i32>
        }
        tt.store %r, %n : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(for_attr_yield, 3) is None

    while_attr_yield = """tt.func public @k(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %flag: i1, %n: i32) {
        %r = scf.while (%p = %x) : (!tt.ptr<i32>) -> !tt.ptr<i32> {
            scf.condition(%flag) %p : !tt.ptr<i32>
        } do {
        ^bb0(%arg: !tt.ptr<i32>):
            scf.yield {tag = 1 : i32} %y : !tt.ptr<i32>
        }
        tt.store %r, %n : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(while_attr_yield, 4) is None

    for_missing_yield = """tt.func public @k(%x: !tt.ptr<i32>, %n: i32) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %end = arith.index_cast %n : i32 to index
        %r = scf.for %iv = %c0 to %end step %c1 iter_args(%p = %x) -> (!tt.ptr<i32>) {
        }
        tt.store %r, %n : !tt.ptr<i32>
        tt.return
    }"""
    assert backend._analyze_ttir_written_params(for_missing_yield, 2) is None


@pytest.mark.parametrize("case,override,copy_back_slots", [
    ("store", None, [1]),
    ("inplace", None, [0]),
    ("alias", None, []),
    ("overlap", None, []),
    ("unknown", None, [0, 1]),
    ("store", "1", [0, 1]),
    ("store", "0", []),
    ("host", "0", [1]),
])
def test_guard_copyback(monkeypatch, case, override, copy_back_slots):
    import jittor as jt
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA required")
    triton = pytest.importorskip("triton")
    global tl
    import triton.language as tl
    from jittor.compat.triton import backend

    if backend.real_triton() is None:
        pytest.skip("upstream Triton required")

    @triton.jit
    def update(x_ptr, optional, n, INPLACE: tl.constexpr, c_ptr):
        i = tl.arange(0, 64)
        v = tl.load(x_ptr + i, mask=i < n, other=0) + 1
        if INPLACE:
            tl.store(x_ptr + i, v, mask=i < n)
        else:
            tl.store(c_ptr + i, v, mask=i < n)

    monkeypatch.setenv("JITTOR_TRITON_GUARD_ENABLE", "1")
    monkeypatch.delenv("JITTOR_TRITON_GUARD_MAX_PAYLOAD", raising=False)
    flag = "JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK"
    if override is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, override)

    data = np.arange(53, dtype=np.float32)
    with jt.runtime.scope(use_cuda=1), jt.no_grad():
        if case == "overlap":
            # Overlap the views by one element, outside the masked input
            # reads, so there is no race between GPU lanes.
            base = jt.array(np.pad(data, (0, len(data)))).cuda().sync()
            x, c = base[:len(data) + 1], base[len(data):]
            jt.sync([x, c], True)
            assert backend._tensor_ptr(c) == backend._tensor_ptr(x) + data.nbytes
        else:
            x = jt.array(data).cuda()
            if case == "host":
                c = jt.zeros(data.shape, dtype="float32").cpu()
                c.sync(True)
                assert c.location() == "cpu" and not backend._tensor_is_cuda(c)
            else:
                c = x if case == "alias" else jt.zeros(data.shape, dtype="float32").cuda()

        drv = backend._Driver.get()
        with ExitStack() as stack:
            def spy(obj, name):
                return stack.enter_context(mock.patch.object(obj, name, wraps=getattr(obj, name)))

            copy = spy(drv, "copy_dtod_async")
            acquire = spy(drv, "guard_acquire")
            release = spy(drv, "guard_release")
            writes = spy(backend, "_written_param_indices")
            if case == "unknown":
                writes.return_value = None
            # None and the constexpr disappear from the ABI. The scalar stays
            # at runtime slot 1 and c_ptr is slot 2, the second tensor.
            backend._run(update, (x, None, len(data), case == "inplace", c), {}, (1,))
            writes.assert_called_once()
            assert writes.call_args.args[1] == 3
        calls = [call.args for call in copy.call_args_list]
        count = 0 if case in ("alias", "overlap") else 2
        assert acquire.call_count == release.call_count == count
        assert len(calls) == count + len(copy_back_slots)
        assert calls[count:] == [(calls[i][1], calls[i][0], data.nbytes)
                                 for i in copy_back_slots]
        expected = data + 1
        np.testing.assert_array_equal(x.numpy()[:len(data)], expected if case in ("alias", "inplace") else data)
        untouched = case == "inplace" or (case == "store" and override == "0")
        np.testing.assert_array_equal(c.numpy(), np.zeros_like(data) if untouched else expected)
