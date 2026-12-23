"""Floor remainder must have a typed device launcher, separate from fmod."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]


def test_mod_dispatch_reaches_floor_remainder_launcher():
    dispatch = (ROOT / "backends/acl/src/acl_op_exec.cc").read_text()
    registry = (ROOT / "backends/acl/src/acl_jittor.cc").read_text()
    declarations = (ROOT / "backends/acl/include/aclnn/aclnn.h").read_text()
    assert re.search(r'\{ns_mod,\s*"Mod"\}', dispatch)
    assert re.search(
        r'\{"Mod",\s*AclOpFunctions::binary\(\s*'
        r'aclnnRemainderTensorTensorGetWorkspaceSize,\s*'
        r'aclnnRemainderTensorTensor\)\}', registry)
    assert '#include "aclnnop/aclnn_remainder.h"' in declarations
