"""Check the numerical examples shown under every documented operator spelling."""

import csv
import json
import re
import runpy
from pathlib import Path

import jittor as jt
import numpy as np
import pytest

from _helpers.child_process import run_python_child


def _examples():
    table = Path(__file__).resolve().parents[2] / "docs" / "api" / "elementwise.tsv"
    with table.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            inputs, output = json.loads(row["inputs"]), json.loads(row["output"])
            for name in row["names"].split():
                yield pytest.param(name, inputs, output, id=name)


@pytest.mark.cpu
@pytest.mark.parametrize("name,inputs,expected", list(_examples()))
def test_elementwise_reference(name, inputs, expected):
    with jt.runtime.scope(use_cuda=0):
        args = [jt.array(values, dtype="float32") for values in inputs]
        for owner, operands in ((jt, args), (jt.ops, args), (args[0], args[1:])):
            actual = getattr(owner, name)(*operands).sync()
            assert actual.location() == "cpu"
            assert str(actual.dtype) == ("bool" if isinstance(expected[0], bool) else "float32")
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)


_REFERENCE = Path(__file__).resolve().parents[2] / "docs/api/reference"


_CUDA_TRITON = "<!-- example-device: cuda-triton -->"


def _reference_pages():
    for path in sorted(_REFERENCE.glob("*.md")):
        if path.name.endswith(".en.md"):
            continue
        cuda = _CUDA_TRITON in path.read_text(encoding="utf-8")
        marker = pytest.mark.cuda if cuda else pytest.mark.cpu
        yield pytest.param(path.stem, cuda, marks=marker, id=path.stem)


@pytest.mark.manual
@pytest.mark.parametrize("page,cuda", _reference_pages())
def test_standalone_api_example(page, cuda, tmp_path):
    """Use fresh processes: Torch activation changes the current interpreter."""
    def blocks(suffix):
        text = (_REFERENCE / (page + suffix)).read_text(encoding="utf-8")
        assert (_CUDA_TRITON in text) == cuda
        return re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)

    examples = blocks(".md")
    assert examples and examples == blocks(".en.md")
    if cuda:
        from _helpers.capability import require_accelerator

        require_accelerator("cuda")
        pytest.importorskip("triton")
    for index, source in enumerate(examples):
        path = tmp_path / ("example_%d.py" % index)
        path.write_text(source, encoding="utf-8")
        run = run_python_child([path], cwd=tmp_path, text=True, merge_stderr=True, timeout=300)
        assert run.returncode == 0, "{}: {}".format(page, run.stdout)


@pytest.mark.cpu
@pytest.mark.manual
def test_torch_elementwise_references():
    """Activate the compatibility layer only in a fresh process."""
    table = _REFERENCE.parent / "elementwise.tsv"
    check = r"""
import csv
import json
import sys

import numpy as np
from jittor.compat.shim import activate

activate()
import torch

with open(sys.argv[1], encoding="utf-8") as stream:
    for row in csv.DictReader(stream, delimiter="\t"):
        inputs, output = json.loads(row["inputs"]), json.loads(row["output"])
        expected_dtype = torch.bool if isinstance(output[0], bool) else torch.float32
        for name in row["torch_names"].split():
            for method in (False, True):
                args = [torch.tensor(v, dtype=torch.float32, device="cpu") for v in inputs]
                owner = args.pop(0) if method else torch
                result = getattr(owner, name)(*args).sync()
                assert result.location() == "cpu" and result.dtype == expected_dtype, (name, method)
                assert tuple(result.shape) == np.shape(output), (name, method)
                np.testing.assert_allclose(result.numpy(), output, rtol=1e-5, atol=1e-6, err_msg=name)
"""
    run = run_python_child(["-c", check, table], text=True, merge_stderr=True, timeout=300)
    assert run.returncode == 0, run.stdout


@pytest.mark.cpu
@pytest.mark.manual
@pytest.mark.parametrize("frontend", ["jittor", "torch"])
def test_functional_reference_examples(frontend, tmp_path):
    """Run every published call in an isolated interpreter per frontend."""
    path = _REFERENCE.parents[1] / "_functional_examples.py"
    examples = runpy.run_path(str(path))["EXAMPLES"]
    script = ["import numpy as np"]
    for name, example in examples.items():
        if not name.startswith(frontend + "."):
            continue
        expected = example["expected"]
        script.extend([
            "print({!r}, flush=True)".format(name),
            example["code"],
            "assert result.sync().location() == 'cpu'",
            "assert str(result.dtype).split('.')[-1] == 'float32'",
            "assert tuple(result.shape) == np.shape({!r})".format(expected),
            "np.testing.assert_allclose(result.numpy(), {!r}, rtol=1e-5, atol=1e-6)".format(expected),
        ])
    assert len(script) > 1
    source = tmp_path / "functional_examples.py"
    source.write_text("\n".join(script) + "\n", encoding="utf-8")
    run = run_python_child([source], cwd=tmp_path, text=True, merge_stderr=True, timeout=600)
    assert run.returncode == 0, run.stdout
