# 在 C++ 中运行 Jittor 模型

[返回目录](index.md) · [English](cpp-console.en.md)

如果主程序是 C++，模型用 Python 编写，可以在同一个进程中创建 `jittor::Console`。它持有一个 Python 解释器。下面把 C++ 的 2 × 3 数组传给 Jittor，逐元素平方，再把结果读回 C++。如果主程序是 Python，想调用已有的 C++ 算子，请看 [Torch 扩展](../compatibility/cpp-extensions.md)。

## 编译和运行

准备 Linux、g++、Python 开发头文件和共享库。在已安装 Jittor 的环境中运行下面一段命令。它在当前目录创建 `square.cc` 和 `square`。

```bash
cat > square.cc <<'CPP'
#include <bindings/pyjt/pyjt_console.h>
#include <iostream>

int main() {
    jittor::Console console;
    jittor::array<int, 2> x({2, 3}, {1, 2, 3, 4, 5, 6});
    console.set_array("x", x);
    console.run("y = x ** 2");
    auto y = console.get_array<int, 2>("y");
    std::cout << y(1, 2) << std::endl;
    return y(1, 2) == 36 ? 0 : 1;
}
CPP
g++ square.cc $(python -m jittor_utils.config --include-flags --libs-flags --cxx-flags) -o square
./square
```

输出应为 `36`。`set_array` 的名字是 Python 变量名。`get_array<int, 2>` 的模板参数指定元素类型和维数，需要与结果匹配。`set` 和 `get` 可交换标量、字符串和标准容器。多次推理请复用同一个控制台，在循环外加载模型。

找不到 `Python.h` 时检查 Python 开发包。出现 `Python dynamic library not found` 时确认当前 Python 提供共享库。编译参数由当前解释器生成，更换环境后需要重新编译。
