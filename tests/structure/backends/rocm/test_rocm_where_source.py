"""The public where operator gets a native HIP template in a ROCm build."""
import json
from pathlib import Path

from _helpers.op_registration_generator import load_op_registration_generator

ROOT = Path(__file__).resolve().parents[4]


def test_where_chooses_hip_without_changing_host_or_cuda_source(tmp_path):
    generator = load_op_registration_generator(tmp_path)
    header = str(ROOT / 'src/ops/composite/where_op.h')
    cpu = str(ROOT / 'src/ops/composite/where_op.cc')
    cuda = str(ROOT / 'backends/cuda/kernels/core/where_op.cc')
    hip = str(ROOT / 'backends/rocm/kernels/core/where_op.cc')
    before = generator([header])
    assert f'R"({cpu})"' in before
    assert json.dumps(cuda) in before
    generator.__globals__['has_rocm'] = True
    after = generator([header])
    assert f'R"({cpu})"' in after
    assert json.dumps(hip) in after
    assert json.dumps(cuda) not in after
    assert '#include <hip/hip_runtime.h>' in Path(hip).read_text()
    assert 'cuda_runtime.h' not in Path(hip).read_text()
