"""Check the numerical examples shown under every documented operator spelling."""

import csv
import json
import re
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


@pytest.mark.cpu
@pytest.mark.manual
@pytest.mark.parametrize("page", sorted(
    p.stem for p in _REFERENCE.glob("*.md") if not p.name.endswith(".en.md")
))
def test_standalone_api_example(page, tmp_path):
    """Use fresh processes: Torch activation changes the current interpreter."""
    def blocks(suffix):
        text = (_REFERENCE / (page + suffix)).read_text(encoding="utf-8")
        return re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)

    examples = blocks(".md")
    assert examples and examples == blocks(".en.md")
    for index, source in enumerate(examples):
        path = tmp_path / ("example_%d.py" % index)
        path.write_text(source, encoding="utf-8")
        run = run_python_child([path], cwd=tmp_path, text=True, merge_stderr=True, timeout=300)
        assert run.returncode == 0, "{}: {}".format(page, run.stdout)
