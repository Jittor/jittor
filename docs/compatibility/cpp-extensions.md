# 迁移 LibTorch 风格的 C++ 扩展

[返回目录](index.md) · [English](cpp-extensions.en.md)

如果 Python 程序通过 `torch.utils.cpp_extension` 编译 C++ 或 CUDA 算子，先找到扩展的源文件。Jittor 提供部分 `torch`、`at` 和 `c10` 接口的兼容头文件。重新编译后，`torch::Tensor` 包装 Jittor 张量，运算使用 Jittor 的运行时。

| 已有代码 | 支持程度 | 迁移方法 |
| --- | --- | --- |
| `load` / `load_inline` | 部分支持 | 用兼容头文件重新编译源码，检查所用方法和类型。 |
| `torch.ops.load_library` + `libtorch.so` | 不支持直接复用 | 依赖 PyTorch 二进制接口的动态库需要源码移植。 |
| 独立 LibTorch 应用 | 不支持直接链接 | 若可以嵌入 Python，参考 [C++ 控制台](../guides/cpp-console.md)。 |

## 编译一个返回行数的扩展

需要[兼容包](torch-shim.md)、C++ 编译器、pybind11 头文件与 CUDA 工具链。即使下面的函数只读取形状，构建兼容层也会编译 CUDA 源文件。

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

`name` 是编译模块名，`cpp_sources` 是源码，`functions` 生成 Python 绑定。若扩展已提供自己的绑定，避免重复生成。遇到头文件或符号缺失，先检查该接口在兼容头文件中的声明，再决定能否改写为 [Triton 或 TileLang](../notes/runtime/external-kernels.md) 内核。
