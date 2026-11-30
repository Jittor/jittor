"""Coordinate counts used by Python must be guarded before replay."""
import ctypes

import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator


@pytest.mark.cuda
def test_boolean_index_from_basic_views_replays_with_live_coordinates():
    require_accelerator("cuda")

    def forward(coordinates):
        keep = coordinates[0] != coordinates[1]
        return coordinates[:, keep].sum(dim=0)

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for index in range(8):
            row = np.arange(32, dtype=np.int64)
            other = row + ((row + index) % 2)
            coordinates = torch.tensor(np.stack([row, other]), device="cuda")
            actual = compiled(coordinates)
            assert actual.is_cuda
            np.testing.assert_array_equal(actual.cpu().numpy(), (row + other)[row != other])

        assert compiled.refused is None
        assert compiled.stats["graph"], compiled.graph_refused

        row = np.arange(32, dtype=np.int64)
        changed = torch.tensor(np.stack([row, row + 1]), device="cuda")
        np.testing.assert_array_equal(compiled(changed).cpu().numpy(), row * 2 + 1)
        assert "dynamic prefix changed" in compiled.last_invalidated


@pytest.mark.cuda
@pytest.mark.parametrize("exported", [False, True])
def test_capture_guards_nonzero_coordinates_used_by_python(exported):
    require_accelerator("cuda")
    tags = torch.tensor([[0, 4, 0, 4]], device="cuda")
    pointer = tags.data_ptr() if exported else None

    def forward(source):
        coordinates = torch.nonzero(tags == 4)
        if coordinates.shape[0] == 0:
            return source - 1
        column = coordinates[0, 1].item()
        return source + column

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for value in range(8):
            source = torch.full((64,), float(value), device="cuda")
            result = compiled(source)
            assert result.is_cuda
            np.testing.assert_array_equal(result.cpu().numpy(), np.full(64, value + 1))
        assert compiled.stats["graph"], compiled.refused or compiled.graph_refused

        # A different set of coordinates can have the same extent.
        if exported:
            write = ctypes.CDLL("libcuda.so.1").cuMemcpyHtoD_v2
            write.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
            write.restype = ctypes.c_int
            updated = np.array([[0, 0, 4, 4]], dtype=np.int64)
            stamp = tags._saved_storage_version()
            assert write(pointer, updated.ctypes.data, updated.nbytes) == 0
            assert tags._saved_storage_version() == stamp
        else:
            tags[0, 1] = 0
            tags[0, 2] = 4
        np.testing.assert_array_equal(compiled(source).cpu().numpy(), np.full(64, value + 2))
        tags.zero_()
        np.testing.assert_array_equal(compiled(source).cpu().numpy(), np.full(64, value - 1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_integer_shape_reads_guard_the_source_storage(device):
    if device == "cuda":
        require_accelerator("cuda")
    widths = torch.tensor([1, 2], device=device)

    def forward(source):
        width = (widths[0] + widths[1]) // 2
        if width > 1:
            source = source * 2
        return torch.nn.functional.pad(source, (width, 0))

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for number in range(8):
            source = torch.full((2,), float(number), device=device)
            np.testing.assert_array_equal(compiled(source).cpu().numpy(), [0, number, number])
        assert compiled.refused is None
        assert compiled.stats["replayed"]
        if device == "cuda":
            assert compiled.stats["graph"], compiled.graph_refused

        widths[0].add_(2)
        source = torch.full((2,), 3.0, device=device)
        np.testing.assert_array_equal(compiled(source).cpu().numpy(), [0, 0, 6, 6])
        assert "scalar dependency" in compiled.last_invalidated


def test_read_of_private_argument_remains_dynamic():
    def forward(source, width):
        return torch.nn.functional.pad(source, (width[0], 0))

    with torch.no_grad():
        compiled = torch.compile(forward, mode="reduce-overhead")
        for width in (1, 1, 2):
            result = compiled(torch.ones(2, device="cpu"), torch.tensor([width], device="cpu"))
            np.testing.assert_array_equal(result.numpy(), [0] * width + [1, 1])
        assert "read a value back to the host" in compiled.refused
        assert compiled.stats["replayed"] == 0


@pytest.mark.cuda
def test_trace_local_shape_tensor_drives_cuda_arange():
    require_accelerator("cuda")

    def forward(source):
        shape = torch.tensor([source.shape[-2:]], device=source.device)
        h = torch.arange(shape[0, 0], device=source.device)
        w = torch.arange(shape[0, 1], device=source.device)
        return source + h[:, None] + w[None, :]

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for height, width in ((3, 5),) * 6 + ((4, 2),) * 6:
            source = torch.full((height, width), 2.0, device="cuda")
            expected = 2 + np.arange(height)[:, None] + np.arange(width)
            np.testing.assert_array_equal(compiled(source).cpu().numpy(), expected)
        assert compiled.refused is None
        assert compiled.stats["graph"], compiled.graph_refused


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_linspace_guarded_float_endpoint_tracks_source_changes(device):
    if device == "cuda":
        require_accelerator("cuda")
    start = torch.tensor([-0.5], device=device)

    def forward(source):
        extent = torch.tensor([source.shape[-1]], device=device)[0]
        return source + torch.linspace(start[0], extent - 0.5, extent, device=device)

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for size in (1, 16):
            source = torch.ones(size, device=device)
            expected = 1 + np.linspace(-0.5, size - 0.5, size)
            for _ in range(8):
                actual = compiled(source)
                assert actual.device.type == device
                np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=2e-6)
            assert compiled.refused is None
            assert compiled.stats["replayed"]
            if device == "cuda":
                assert compiled.stats["graph"], compiled.graph_refused

        start.add_(2)
        np.testing.assert_allclose(compiled(source).cpu().numpy(),
                                   1 + np.linspace(1.5, size - 0.5, size), atol=2e-6)
        assert "scalar dependency" in compiled.last_invalidated


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_trace_local_slice_offset_tracks_lazy_inplace_addition(device):
    if device == "cuda":
        require_accelerator("cuda")

    def forward(source):
        shapes = torch.as_tensor([(2, 3), (3, 2), (1, 4)], device=source.device)
        offset = 0
        sections = []
        for height, width in shapes:
            section = source[:, offset:offset + height * width].view(1, height, width)
            sections.append(section.sum())
            offset += height * width
        return torch.stack(sections)

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for index in range(8):
            source = (torch.arange(16, device=device) + index).reshape(1, 16)
            output = compiled(source)
            assert output.device.type == device
            np.testing.assert_array_equal(output.cpu().numpy(),
                                          np.array([15, 51, 54]) + index * np.array([6, 6, 4]))
        if device == "cuda":
            assert compiled.refused is None
            assert compiled.stats["replayed"]
            assert compiled.stats["graph"], compiled.graph_refused


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_ready_output_does_not_invalidate_captured_work(device):
    if device == "cuda":
        require_accelerator("cuda")
    bias = torch.tensor([1.0, 3.0], device=device)
    bias.sync()

    def forward(source):
        return source + bias, bias

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        for index in range(8):
            source = torch.full((2,), float(index), device=device)
            result, ready = compiled(source)
            assert result.device.type == ready.device.type == device
            np.testing.assert_array_equal(result.cpu().numpy(), [index + 1, index + 3])
        assert compiled.stats["replayed"]
        if device == "cuda":
            assert compiled.stats["graph"], compiled.graph_refused

        bias.add_(2)
        result, updated = compiled(source)
        np.testing.assert_array_equal(result.cpu().numpy(), [index + 3, index + 5])
        np.testing.assert_array_equal(updated.cpu().numpy(), [3, 5])
        np.testing.assert_array_equal(ready.cpu().numpy(), [1, 3])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_output_used_by_a_folded_consumer_stays_replayable(device):
    if device == "cuda":
        require_accelerator("cuda")
    data = np.arange(24, dtype=np.float32).reshape(3, 8)
    signal = torch.tensor(data, device=device)
    signal.sync()

    def forward(feed):
        center = signal.mean(dim=-1, keepdim=True)
        return (signal - center) * feed, center

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        expected_center = data.mean(axis=-1, keepdims=True)
        for factor in range(1, 8):
            feed = torch.full(data.shape, float(factor), device=device)
            result, center = compiled(feed)
            assert result.device.type == center.device.type == device
            np.testing.assert_array_equal(result.cpu().numpy(), (data - expected_center) * factor)
            np.testing.assert_array_equal(center.cpu().numpy(), expected_center)
        assert compiled.stats["captured"] == 1, compiled.last_invalidated
        assert compiled.stats["replayed"]
        if device == "cuda":
            assert compiled.stats["graph"], compiled.graph_refused

        signal.mul_(2)
        result, updated_center = compiled(feed)
        np.testing.assert_array_equal(result.cpu().numpy(), 2 * (data - expected_center) * factor)
        np.testing.assert_array_equal(updated_center.cpu().numpy(), 2 * expected_center)
        np.testing.assert_array_equal(center.cpu().numpy(), expected_center)


@pytest.mark.cuda
def test_trace_predicate_guards_a_closed_over_tensor():
    require_accelerator("cuda")
    mask = torch.tensor([True, True], device="cuda")

    def forward(source):
        return source * 2 if mask.all().item() else source + 1

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        compiled = torch.compile(forward, mode="reduce-overhead")
        source = torch.full((3,), 4.0, device="cuda")
        for _ in range(5):
            np.testing.assert_array_equal(compiled(source).cpu().numpy(), [8] * 3)
        assert compiled.stats["graph"], compiled.graph_refused
        mask[0] = False
        np.testing.assert_array_equal(compiled(source).cpu().numpy(), [5] * 3)
        assert "scalar dependency" in compiled.last_invalidated


@pytest.mark.cuda
def test_integer_shape_reads_from_migrated_module_buffers():
    require_accelerator("cuda")

    class Padding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("kernel", torch.tensor(5, device="cpu"))
            self.register_buffer("stride", torch.tensor(2, device="cpu"))
            self.register_buffer("padding", self.kernel - self.stride)

        def forward(self, source):
            length = source.shape[-1]
            frames = ((length - self.kernel + self.padding) / self.stride).ceil().long()
            extra = frames * self.stride + self.kernel - self.padding - length
            if extra > self.padding:
                source = source * 2
            return torch.nn.functional.pad(source, (self.padding, extra))

    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        module = Padding().to("cuda").eval()
        compiled = torch.compile(module.forward, mode="reduce-overhead")
        for number in range(7):
            source = torch.full((5,), float(number), device="cuda")
            actual = compiled(source)
            assert actual.is_cuda
            np.testing.assert_array_equal(actual.cpu().numpy(), [0] * 3 + [number] * 5 + [0])
        assert compiled.refused is None
        assert compiled.stats["graph"], compiled.graph_refused


def test_read_of_foreign_storage_remains_dynamic():
    array = np.array([1], dtype=np.int64)
    width = torch.from_numpy(array)

    def forward(source):
        return torch.nn.functional.pad(source, (width[0], 0))

    with torch.no_grad():
        compiled = torch.compile(forward, mode="reduce-overhead")
        source = torch.ones(2, device="cpu")
        for number in (1, 1, 2):
            array[0] = number
            np.testing.assert_array_equal(compiled(source).numpy(), [0] * number + [1, 1])
        assert "read a value back to the host" in compiled.refused


def test_eval_module_with_inplace_op_promotes_to_step_capture():
    class InplaceEvalModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor(2.0))

        def forward(self, x):
            y = x.clone()
            y.sync()
            y.add_(self.scale)
            return y

    module = InplaceEvalModule().eval()
    compiled = torch.compile(module, mode="reduce-overhead")
    with torch.no_grad():
        for number in range(6):
            out = compiled(torch.full((4,), float(number), device="cpu"))
            np.testing.assert_allclose(out.numpy(), np.full((4,), float(number) + 2.0))
    replay = compiled.__dict__["_replay"]
    assert type(replay).__name__ == "StepCapture"
    assert replay.refused is None
    assert replay.stats["replayed"] >= 1


@pytest.mark.cuda
@pytest.mark.parametrize("record", [False, True])
def test_unique_count_and_masked_pooling_guard_optimizer_replay(record):
    require_accelerator("cuda")

    def make_step(weight, optimizer):
        def step(tokens, values):
            eos = tokens == 1
            if len(torch.unique_consecutive(eos.sum(1))) > 1:
                raise ValueError("Unequal EOS counts")
            pooled = (values * weight)[eos, :].view(tokens.shape[0], -1, 2)[:, -1, :]
            loss = pooled.square().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            return loss.detach()
        return step

    reference_weight = torch.nn.Parameter(torch.tensor([1., 2.], device="cuda"))
    candidate_weight = torch.nn.Parameter(reference_weight.detach().clone())
    reference_opt = torch.optim.AdamW([reference_weight], lr=.001)
    candidate_opt = torch.optim.AdamW([candidate_weight], lr=.001)
    eager = make_step(reference_weight, reference_opt)
    captured = jt.capture_step(make_step(candidate_weight, candidate_opt), record=record)
    values = torch.arange(48, dtype=torch.float32, device="cuda").reshape(3, 8, 2) / 48

    def feed(rows):
        return torch.tensor(rows, dtype=torch.int64, device="cuda")

    def compare(tokens):
        expected, actual = eager(tokens, values), captured(tokens, values)
        np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=2e-6)
        np.testing.assert_allclose(candidate_weight.detach().cpu().numpy(),
                                   reference_weight.detach().cpu().numpy(), rtol=2e-6)

    with jt.flag_scope(backend_fallback="error"):
        for i in range(8):
            compare(feed([[int(j == (i + row) % 8) for j in range(8)] for row in range(3)]))
        assert captured.refused is None
        assert captured.stats["replayed"]
        if record:
            assert captured.stats["graph"], captured.graph_refused

        # The total stays at three so only the count-of-runs guard, rather
        # than the compaction size for masked indexing, sees this change.
        invalid = feed([[1, 1, 0, 0, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0]])
        before = candidate_weight.detach().cpu().numpy().copy()
        with pytest.raises(ValueError, match="Unequal EOS counts"):
            captured(invalid, values)
        np.testing.assert_array_equal(candidate_weight.detach().cpu().numpy(), before)

        # The step can continue with a new valid number of positions.
        for i in range(8):
            compare(feed([[int((j + i + row) % 8 < 2) for j in range(8)] for row in range(3)]))
        opt_state = candidate_opt.state[candidate_weight]
        assert opt_state["step"].item() == 16
