# Port a LibTorch-style C++ extension

[Contents](index.en.md) · [中文](cpp-extensions.md)

For Python programs building C++ or CUDA operators with `torch.utils.cpp_extension`, locate the extension sources first. Jittor provides compatibility headers for subsets of `torch`, `at` and `c10`. After recompilation `torch::Tensor` wraps a Jittor tensor and operations use Jittor’s runtime.

| Starting point | Support | Approach |
| --- | --- | --- |
| `load` / `load_inline` | Partial | Rebuild from source and check each method and type. |
| `torch.ops.load_library` + `libtorch.so` | Direct reuse unsupported | Libraries tied to the PyTorch ABI require a source port. |
| Standalone LibTorch application | Direct linking unsupported | If embedding Python is an option, see [C++ console](../guides/cpp-console.en.md). |

## Compile an extension that returns the row count

Install the [compatibility package](torch-shim.en.md), a C++ compiler, pybind11 headers and the CUDA toolkit. The bridge compiles CUDA sources even though this example only reads the shape.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.cpp_extension import load_inline

ext = load_inline(
    name="jt_doc_rows",
    cpp_sources="""
#include <torch/extension.h>
int64_t rows(torch::Tensor x) { return x.size(0); }
""",
    functions=["rows"],
)
x = torch.ones((3, 4), device="cuda")
assert x.is_cuda and ext.rows(x) == 3
print(ext.rows(x))
```

`name` identifies the compiled module, `cpp_sources` supplies the source and `functions` generates Python bindings. Avoid generating bindings twice if the extension defines its own. For missing headers or symbols check the compatibility declarations and consider a [Triton or TileLang](../notes/runtime/external-kernels.en.md) kernel.
